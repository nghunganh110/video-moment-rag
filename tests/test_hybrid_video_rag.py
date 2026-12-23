"""Tests for Hybrid Multimodal Video-RAG: structured metadata, temporal retrieval, clip grounding & eval."""

from __future__ import annotations

import shutil
import subprocess
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from video_moment_rag import config, storage
from video_moment_rag.api import auth
from video_moment_rag.app import app
from video_moment_rag.ingest.frames import Frame
from video_moment_rag.ingest.metadata import align_metadata_to_frames, normalize_entity_id
from video_moment_rag.rag import query_split, search, vector_store
from video_moment_rag.rag.citations import _clip_url
from video_moment_rag.rag.fusion import _fuse


def test_structured_metadata_alignment_and_entity_normalization() -> None:
    assert normalize_entity_id("Person #102") == "person_102"
    assert normalize_entity_id("vehicle 204") == "vehicle_204"
    assert normalize_entity_id("G-000007") == "g-000007"

    frames = [Frame(ms=10_000, jpeg=b""), Frame(ms=30_000, jpeg=b""), Frame(ms=60_000, jpeg=b"")]
    tracker_export = {
        "camera_id": "cam_north",
        "tracks": [
            {
                "global_id": "G-000007",
                "t_start": 9.5,
                "t_end": 12.0,
                "vehicle_type": "car",
                "attributes": ["red car"],
                "confirmed_plate": "30A-123.45",
                "event_tags": ["arrival"],
                "semantic_caption": "Red car arriving at north gate",
            },
            {
                "entity_id": "person #102",
                "t_start": 59.0,
                "t_end": 62.0,
                "objects": ["bag"],
                "attributes": ["red bag"],
            },
        ],
    }
    aligned = align_metadata_to_frames(frames, tracker_export)
    assert aligned[0]["camera_id"] == "cam_north"
    assert aligned[0]["entity_ids"] == ["g-000007"]
    assert "red car" in aligned[0]["attributes"]
    assert "30a-123.45" in aligned[0]["attributes"]
    assert aligned[0]["event_tags"] == ["arrival"]
    assert aligned[1] == {"camera_id": "cam_north"}
    assert aligned[2]["entity_ids"] == ["person_102"]
    assert aligned[2]["attributes"] == ["red bag"]


def test_structured_query_parser_all_patterns() -> None:
    q_ent = query_split.parse_structured_query("all appearances of person #102 on cam_lobby")
    assert q_ent.query_type == "entity"
    assert q_ent.entity_ids == ["person_102"]
    assert q_ent.camera_id == "cam_lobby"
    assert q_ent.chronological is True

    q_gid = query_split.parse_structured_query("track G-000007 across cameras")
    assert q_gid.query_type == "entity"
    assert q_gid.entity_ids == ["g-000007"]
    assert q_gid.camera_id is None

    q_attr = query_split.parse_structured_query("the person carrying a red bag")
    assert q_attr.query_type == "attribute_semantic"
    assert "red bag" in q_attr.attributes
    assert "bag" in q_attr.objects

    q_after = query_split.parse_structured_query("events after the payment")
    assert q_after.query_type == "temporal"
    assert q_after.temporal_relation == "after"
    assert q_after.anchor_query == "the payment"
    assert q_after.target_query is None

    q_before = query_split.parse_structured_query("what happened before the red car arrived")
    assert q_before.query_type == "temporal"
    assert q_before.temporal_relation == "before"
    assert q_before.anchor_query == "the red car arrived"

    q_win = query_split.parse_structured_query("within 20 seconds after the alarm triggered")
    assert q_win.query_type == "temporal"
    assert q_win.temporal_window_s == 20.0

    # Audio quote lookup must stay plain semantic (no false temporal trigger)
    q_audio = query_split.parse_structured_query(
        "When is this mentioned in the audio? maintenance starts after the morning service"
    )
    assert q_audio.query_type == "semantic"


def test_hybrid_qdrant_entity_attribute_and_temporal_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    qdrant = pytest.importorskip("qdrant_client")

    # Simple 4-dim orthogonal basis: [payment, red_bag, car_arrival, post_event]
    basis = {
        "payment": np.array([1, 0, 0, 0], dtype=np.float32),
        "red_bag": np.array([0, 1, 0, 0], dtype=np.float32),
        "car": np.array([0, 0, 1, 0], dtype=np.float32),
        "post": np.array([0, 0, 0, 1], dtype=np.float32),
    }

    def _fake_embed(q: str) -> np.ndarray:
        ql = q.lower()
        if "payment" in ql or "checkout" in ql:
            return basis["payment"]
        if "red bag" in ql:
            return basis["red_bag"]
        if "red car" in ql or "arrived" in ql:
            return basis["car"]
        return basis["post"]

    monkeypatch.setattr(config, "ENABLE_TRANSCRIPT", False)
    monkeypatch.setattr(config, "ENABLE_OCR", False)
    monkeypatch.setattr(config, "ENABLE_RERANK", False)
    monkeypatch.setattr(search, "embed_text", _fake_embed)
    monkeypatch.setattr(search, "embed_query", _fake_embed)
    monkeypatch.setattr(search.db, "videos_by_ids", lambda ids: {v: {"id": v, "title": v} for v in ids})
    monkeypatch.setattr(search.storage, "presign_capable", lambda: False)
    monkeypatch.setattr(vector_store, "QDRANT_QUANTIZATION", False)
    monkeypatch.setattr(vector_store, "image_dim", lambda: 4)
    monkeypatch.setattr(vector_store, "text_dim", lambda: 4)

    with closing(qdrant.QdrantClient(":memory:")) as qclient:
        monkeypatch.setattr(vector_store, "_client", qclient)
        vector_store.ensure_collection()
        vector_store.ensure_caption_collection()

        # Index moments across two cameras for tenant_x
        cam1_payloads = [
            {
                "user_id": "tenant_x", "video_id": "vid_cam1", "camera_id": "cam_lobby",
                "ms": 10_000, "idx": 0, "t_start": 10.0, "t_end": 10.0,
                "entity_ids": ["person_102"], "objects": ["bag"], "attributes": ["red bag"],
                "event_tags": ["entry"], "semantic_caption": "person 102 carrying a red bag",
            },
            {
                "user_id": "tenant_x", "video_id": "vid_cam1", "camera_id": "cam_lobby",
                "ms": 40_000, "idx": 1, "t_start": 40.0, "t_end": 40.0,
                "entity_ids": ["person_102"], "objects": ["bag"], "attributes": ["red bag"],
                "event_tags": ["payment"], "semantic_caption": "person 102 completes payment",
            },
            {
                "user_id": "tenant_x", "video_id": "vid_cam1", "camera_id": "cam_lobby",
                "ms": 58_000, "idx": 2, "t_start": 58.0, "t_end": 58.0,
                "entity_ids": ["person_102"], "objects": ["receipt"], "attributes": ["red bag"],
                "event_tags": ["departure"], "semantic_caption": "person 102 exits with receipt",
            },
        ]
        vector_store.upsert_frames(
            "tenant_x", "vid_cam1", [0, 1, 2],
            np.stack([basis["red_bag"], basis["payment"], basis["post"]]),
            cam1_payloads,
        )
        vector_store.upsert_captions(
            "tenant_x", "vid_cam1",
            np.stack([basis["red_bag"], basis["payment"], basis["post"]]),
            [{**p, "text": p["semantic_caption"]} for p in cam1_payloads],
        )

        cam2_payloads = [
            {
                "user_id": "tenant_x", "video_id": "vid_cam2", "camera_id": "cam_gate",
                "ms": 15_000, "idx": 0, "t_start": 15.0, "t_end": 15.0,
                "entity_ids": ["person_102"], "objects": ["bag"], "attributes": ["red bag"],
                "event_tags": ["entry"], "semantic_caption": "person 102 enters gate area",
            },
            {
                "user_id": "tenant_x", "video_id": "vid_cam2", "camera_id": "cam_gate",
                "ms": 50_000, "idx": 1, "t_start": 50.0, "t_end": 50.0,
                "entity_ids": ["vehicle_204"], "objects": ["car"], "attributes": ["red car"],
                "event_tags": ["arrival"], "semantic_caption": "red car arrived at gate",
            },
        ]
        vector_store.upsert_frames(
            "tenant_x", "vid_cam2", [0, 1],
            np.stack([basis["red_bag"], basis["car"]]),
            cam2_payloads,
        )

        # (a) Entity query returns chronological intervals across cameras with clip_url
        res_ent = search.retrieve("all appearances of person #102", "tenant_x", include_samples=False)
        assert res_ent["query_type"] == "entity"
        assert res_ent["structured_matched"] is True
        assert len(res_ent["citations"]) == 4  # 1 on cam_gate + 3 spaced >15s on cam_lobby
        assert res_ent["citations"][0]["clip_url"].startswith("/api/videos/")
        assert all("person_102" in c["entity_ids"] for c in res_ent["citations"])

        # Tenant isolation holds for entity scroll
        res_other = search.retrieve("all appearances of person #102", "tenant_other", include_samples=False)
        assert res_other["citations"] == []

        # (b) Object/Attribute + Semantic query
        res_attr = search.retrieve("the person carrying a red bag", "tenant_x", include_samples=False)
        assert res_attr["query_type"] == "attribute_semantic"
        assert res_attr["citations"]
        assert "red bag" in res_attr["citations"][0]["attributes"]

        # (c) Event-anchored relative temporal queries (after payment -> t=58s; before red car -> t=15s)
        res_after = search.retrieve("events after the payment", "tenant_x", include_samples=False)
        assert res_after["query_type"] == "temporal"
        assert res_after["temporal_relation"] == "after"
        assert res_after["citations"][0]["video_id"] == "vid_cam1"
        assert res_after["citations"][0]["t_start"] == 58.0
        assert res_after["citations"][0]["anchor_ms"] == 40_000

        res_before = search.retrieve("what happened before the red car arrived", "tenant_x", include_samples=False)
        assert res_before["query_type"] == "temporal"
        assert res_before["temporal_relation"] == "before"
        assert res_before["citations"][0]["video_id"] == "vid_cam2"
        assert res_before["citations"][0]["t_start"] == 15.0
        assert res_before["citations"][0]["anchor_ms"] == 50_000


def test_fusion_metadata_boost_promotes_matching_attribute() -> None:
    vhits = [
        {"video_id": "v1", "user_id": "u1", "ms": 10_000, "score": 0.30, "attributes": ["blue bag"]},
        {"video_id": "v1", "user_id": "u1", "ms": 40_000, "score": 0.29, "attributes": ["red bag"]},
    ]
    boosted = _fuse(vhits, [], metadata_boost_terms={"red bag"})
    assert boosted[0]["t"] == 40.0
    assert boosted[0]["metadata_match"] == 1.0


def test_clip_endpoint_real_ffmpeg_caching_validation_and_jwt_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg unavailable")

    # Create a real 6-second synthetic MP4 under temporary local storage
    monkeypatch.setattr(storage, "DATA", tmp_path)
    monkeypatch.setattr(storage, "STORAGE_PROVIDER", "local")
    monkeypatch.setattr(config, "MAX_CLIP_DURATION_S", 10.0)
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("JWT_SECRET", "clip-test-secret")

    owner = "tenant_clip"
    video_id = "up_testclip1"
    src_key = storage.upload_key(owner, video_id, ".mp4")
    src_path = storage.local_path(src_key)
    src_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=6:r=10",
            "-pix_fmt", "yuv420p", str(src_path),
        ],
        check=True,
    )

    fake_row = {"id": video_id, "user_id": owner, "source": "upload", "storage_key": src_key}
    from video_moment_rag.api import videos as videos_api

    monkeypatch.setattr(videos_api.db, "get_video", lambda vid: fake_row if vid == video_id else None)

    client = TestClient(app)

    # 1. Unauthenticated rejected with 401 in JWT mode
    assert client.get(f"/api/videos/{video_id}/clip?start=1&end=3").status_code == 401

    # 2. Wrong tenant rejected with 404 (no cross-tenant leakage)
    other_tok = auth.issue_token("tenant_other")
    assert (
        client.get(
            f"/api/videos/{video_id}/clip?start=1&end=3",
            headers={"Authorization": f"Bearer {other_tok}"},
        ).status_code
        == 404
    )

    owner_tok = auth.issue_token(owner)
    headers = {"Authorization": f"Bearer {owner_tok}"}

    # 3. Validation errors -> 400
    assert client.get(f"/api/videos/{video_id}/clip?start=-1&end=2", headers=headers).status_code == 400
    assert client.get(f"/api/videos/{video_id}/clip?start=4&end=2", headers=headers).status_code == 400
    assert client.get(f"/api/videos/{video_id}/clip?start=0&end=25", headers=headers).status_code == 400

    # 4. Valid clip extraction -> 200 MP4 (MISS then HIT from cache)
    clip_url = _clip_url(video_id, 2.0, 4.0, pad_s=0.5)
    assert clip_url == f"/api/videos/{video_id}/clip?start=1.50&end=4.50"

    r1 = client.get(clip_url, headers=headers)
    assert r1.status_code == 200
    assert r1.headers["content-type"] == "video/mp4"
    assert r1.headers["x-clip-cache"] == "MISS"
    assert b"ftyp" in r1.content[:64]

    r2 = client.get(clip_url, headers=headers)
    assert r2.status_code == 200
    assert r2.headers["x-clip-cache"] == "HIT"
    assert r2.content == r1.content
