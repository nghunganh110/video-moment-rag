"""Unit and integration tests for video-moment-rag: dedup, transcript, OCR branch, 3-way fusion, confidence gate, multi-tenant JWT auth, and eval."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from video_moment_rag.api import auth
from video_moment_rag.ingest.dedup import dedup
from video_moment_rag.ingest.frames import Frame
from video_moment_rag.ingest.ocr import extract_ocr_segments
from video_moment_rag.ingest.transcript import _parse_json3, chunk_cues
from video_moment_rag.providers import registry, status as provider_status

ROOT = Path(__file__).resolve().parent.parent


def _jpeg_bytes(rgb: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), rgb).save(buf, format="JPEG")
    return buf.getvalue()


def test_perceptual_frame_dedup_drops_near_duplicates() -> None:
    frames = [
        Frame(ms=0, jpeg=_jpeg_bytes((15, 15, 15))),
        Frame(ms=2000, jpeg=_jpeg_bytes((17, 17, 17))),
        Frame(ms=4000, jpeg=_jpeg_bytes((240, 240, 240))),
    ]
    kept = dedup(frames)
    assert [f.ms for f in kept] == [0, 4000]


def test_transcript_json3_parse_and_chunk_cues(tmp_path: Path) -> None:
    json3 = tmp_path / "sample.en.json3"
    json3.write_text(
        json.dumps(
            {
                "events": [
                    {"tStartMs": 0, "dDurationMs": 12000, "segs": [{"utf8": "First cue."}]},
                    {"tStartMs": 12000, "dDurationMs": 10000, "segs": [{"utf8": "Second cue."}]},
                    {"tStartMs": 25000, "dDurationMs": 8000, "segs": [{"utf8": "Next window."}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    cues = _parse_json3(json3)
    assert len(cues) == 3
    assert cues[0]["t_start"] == 0.0 and cues[0]["t_end"] == 12.0

    chunks = chunk_cues(cues, chunk_seconds=20.0)
    assert len(chunks) == 2
    assert "First cue." in chunks[0]["text"] and "Second cue." in chunks[0]["text"]
    assert "Next window." in chunks[1]["text"]


def test_provider_registry_and_status_diagnostics() -> None:
    assert registry.is_known_image_embed("clip") is True
    assert registry.is_known_llm("openai") is True
    assert registry.is_known_llm("gemini") is True

    cat = provider_status.catalog()
    assert {"llm", "image_embed", "text_embed", "active"} <= set(cat)
    visual = cat["active"]["embeddings"]["image"]
    assert visual["provider"] == "clip"
    assert visual["ready"] is True


def test_ocr_extraction_filters_low_conf_and_merges_static_slides() -> None:
    f1 = Frame(ms=10_000, jpeg=b"slide_a_1")
    f2 = Frame(ms=14_000, jpeg=b"slide_a_2")
    f3 = Frame(ms=30_000, jpeg=b"slide_b")
    f4 = Frame(ms=40_000, jpeg=b"junk_1")
    f5 = Frame(ms=44_000, jpeg=b"junk_2")

    fake_reads = {
        b"slide_a_1": [("trtexec --fp16", 0.92), ("noise", 0.20)],
        b"slide_a_2": [("trtexec --fp16", 0.95)],
        b"slide_b": [("30A-123.45", 0.88)],
        b"junk_1": [("= re", 0.85)],
        b"junk_2": [("= ~ j/ Tt 1 — 7", 0.80)],
    }
    segs = extract_ocr_segments([f1, f2, f3, f4, f5], backend=lambda b: fake_reads[b], min_conf=0.5)
    assert len(segs) == 2
    assert segs[0].t_start == 10.0 and segs[0].t_end == 14.0
    assert "trtexec --fp16" in segs[0].text and "noise" not in segs[0].text
    assert segs[1].text == "30A-123.45"


def test_3way_rrf_fusion_ocr_and_confidence_gate() -> None:
    from video_moment_rag.rag.citations import _deeplink, _seconds
    from video_moment_rag.rag.fusion import _fuse, _gate_ok

    assert _seconds(125_000) == "02:05"
    assert (
        _deeplink({"source": "youtube", "url": "https://youtu.be/abc"}, "abc", 65_000)
        == "https://youtu.be/abc?t=65"
    )

    # 2-way backward-compatible call
    visual_hits = [
        {"video_id": "v1", "ms": 10_000, "score": 0.31},
        {"video_id": "v1", "ms": 90_000, "score": 0.29},
    ]
    text_hits = [
        {"video_id": "v1", "t_start": 12.0, "text": "explains transformer", "score": 0.72},
        {"video_id": "v1", "t_start": 200.0, "text": "unrelated", "score": 0.65},
    ]
    windows_2 = _fuse(visual_hits, text_hits)
    assert windows_2[0]["modalities"] == {"frame", "text"}
    assert windows_2[0]["rrf"] > windows_2[1]["rrf"]

    # 3-way fusion with on-screen OCR agreement boosts even higher
    ocr_hits = [{"video_id": "v1", "ms": 11_000, "text": "Attention(Q,K,V)", "score": 0.89}]
    windows_3 = _fuse(visual_hits, text_hits, ocr_hits)
    assert windows_3[0]["modalities"] == {"frame", "text", "ocr"}
    assert windows_3[0]["rrf"] > windows_2[0]["rrf"]

    # Confidence gate: passes on strong OCR alone, abstains when all branches weak
    assert _gate_ok(
        {"best_visual": 0.12, "best_text": 0.20, "best_ocr": 0.85},
        visual_threshold=0.27,
        text_threshold=0.55,
        ocr_threshold=0.50,
    ) is True
    assert _gate_ok(
        {"best_visual": 0.15, "best_text": 0.30, "best_ocr": 0.20},
        visual_threshold=0.27,
        text_threshold=0.55,
        ocr_threshold=0.50,
    ) is False


def test_multitenant_jwt_auth_and_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret-key")
    monkeypatch.setenv("ADMIN_TOKEN", "admin-mint-secret")
    monkeypatch.setenv("AUTH_MODE", "jwt")

    test_app = FastAPI()
    test_app.include_router(auth.router)
    client = TestClient(test_app)

    # Without bearer token -> 401 in jwt mode
    assert client.get("/api/auth/me").status_code == 401

    # Mint tokens for two distinct tenants
    assert client.post("/api/auth/token", json={"user_id": "tenant_a"}).status_code == 401
    r_a = client.post(
        "/api/auth/token",
        headers={"X-Admin-Token": "admin-mint-secret"},
        json={"user_id": "tenant_a", "name": "Alice"},
    )
    r_b = client.post(
        "/api/auth/token",
        headers={"X-Admin-Token": "admin-mint-secret"},
        json={"user_id": "tenant_b", "name": "Bob"},
    )
    assert r_a.status_code == 200 and r_b.status_code == 200
    tok_a = r_a.json()["access_token"]
    tok_b = r_b.json()["access_token"]

    me_a = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_a}"}).json()
    me_b = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok_b}"}).json()
    assert me_a["user_id"] == "tenant_a" and me_a["auth_mode"] == "jwt"
    assert me_b["user_id"] == "tenant_b" and me_b["name"] == "Bob"

    # Tampered signature rejected
    tampered = tok_a[:-4] + "AAAA"
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code == 401

    # Expired token rejected
    with pytest.raises(HTTPException) as exc:
        expired = auth.issue_token("tenant_c", ttl_seconds=1, secret="unit-test-secret-key")
        with monkeypatch.context() as m:
            import time as _time

            future_ts = _time.time() + 1000
            m.setattr(_time, "time", lambda: future_ts)
            auth.verify_token(expired, secret="unit-test-secret-key")
    assert exc.value.status_code == 401


def test_rag_evaluation_corpus_split_and_saved_neural_report() -> None:
    sys.path.insert(0, str(ROOT))
    from eval.eval_rag import ABLATIONS, make_split

    dev, dev_queries = make_split("dev")
    test, test_queries = make_split("test")
    for field in ("video_id", "sign", "transcript", "color"):
        assert {getattr(scene, field) for scene in dev}.isdisjoint(getattr(scene, field) for scene in test)
    assert {q["q"] for q in dev_queries}.isdisjoint(q["q"] for q in test_queries)
    for scenes, queries in ((dev, dev_queries), (test, test_queries)):
        moments = {(scene.video_id, scene.timestamp) for scene in scenes}
        assert {tuple(q["gt"]) for q in queries if q["gt"]} == moments

    report = json.loads((ROOT / "eval" / "results" / "report.json").read_text())
    rows = {row["config"]: row for row in report["test_ablations"]}
    assert rows.keys() == ABLATIONS.keys()
    assert rows["text_only"]["status"] == "complete"
    assert rows["ocr_only"]["status"] == "complete"
    for row in rows.values():
        if row["status"] == "complete":
            assert 0 <= row["hit_at_1"] <= row["hit_at_3"] <= row["recall_at_5"] <= 1
            assert 0 < row["latency"]["total"]["p50_ms"] <= row["latency"]["total"]["p95_ms"]
        else:
            assert row["missing"] and "hit_at_1" not in row and "latency" not in row


def test_citation_validator_strips_hallucinated_references() -> None:
    from video_moment_rag.rag.citations import _validate_citations

    cleaned = _validate_citations("Shown in [1], [2, 99], and [7].", n_frames=3)
    assert "[1]" in cleaned and "[2]" in cleaned
    assert "99" not in cleaned and "[7]" not in cleaned


def test_agent_plan_parallel_retrieval_rewrite_and_stage_sequence() -> None:
    from video_moment_rag.rag.agent import plan_query, retrieve_plan, temporal_evidence

    plan = plan_query("Compare the red truck and the on-screen entrance sign")
    assert plan.parts == ["the red truck", "the on-screen entrance sign"]
    temporal = plan_query("the red truck before the barrier opens")
    assert temporal.relation == "before"
    pair = temporal_evidence(temporal, [
        {"citations": [{"video_id": "v1", "ms": 8000}, {"video_id": "v2", "ms": 1000}]},
        {"citations": [{"video_id": "v1", "ms": 7000}, {"video_id": "v1", "ms": 9000}]},
    ], [0, 1])
    assert [(citation["ms"], citation["parts"]) for citation in pair] == [(8000, [1]), (9000, [2])]
    assert temporal_evidence(temporal, [
        {"citations": [{"video_id": "v1", "ms": 8000}]},
        {"citations": [{"video_id": "v1", "ms": 7000}]},
    ], [0, 1]) is None
    assert len(plan_query("Show the bus").parts) == 1
    stages = []
    calls = []

    def retrieve(part):
        calls.append(part)
        return {"citations": [{"n": 1}]} if "visible on-screen text" in part or "red truck" in part else {}

    _, found, rewrites = retrieve_plan(plan, retrieve, lambda result: bool(result["citations"]),
                                       lambda stage, *_: stages.append(stage))
    assert stages == ["retrieving", "verifying"]
    assert found == [0, 1] and len(rewrites) == 1 and len(calls) == 3


def test_real_tesseract_frame_segment(monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import ImageDraw, ImageFont
    from video_moment_rag import config

    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable unavailable")
    monkeypatch.setattr(config, "OCR_ENGINE", "tesseract")
    image = Image.new("RGB", (500, 240), "white")
    ImageDraw.Draw(image).text((30, 30), "GATE-307", fill="black", font=ImageFont.load_default(size=70))
    encoded = io.BytesIO()
    image.save(encoded, "JPEG")
    segments = extract_ocr_segments([Frame(ms=2400, jpeg=encoded.getvalue())])
    assert segments and segments[0].ms == 2400
    assert "GATE" in segments[0].text and "307" in segments[0].text
    assert .5 <= segments[0].confidence <= 1


def test_clip_embeddings_have_shared_normalized_space() -> None:
    import os

    checkpoint = os.environ.get("RAG_TEST_CLIP_MODEL")
    if not checkpoint:
        pytest.skip("Set RAG_TEST_CLIP_MODEL to a pretrained CLIP checkpoint")
    from video_moment_rag.providers.embed.base import EmbedConfig
    from video_moment_rag.providers.embed.clip_local import embed_images, embed_text

    config = EmbedConfig(branch="image", provider="clip", model=checkpoint, dim=512)
    images = embed_images([_jpeg_bytes((255, 0, 0)), _jpeg_bytes((0, 0, 255))], config)
    query = embed_text("a red image", config)
    assert images.shape == (2, 512) and query.shape == (512,)
    assert np.allclose(np.linalg.norm(images, axis=1), 1.0)
    assert np.linalg.norm(query) == pytest.approx(1.0)
    assert images[0] @ query > images[1] @ query


def test_qdrant_ocr_ingestion_three_way_search_and_jwt(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import closing

    qdrant = pytest.importorskip("qdrant_client")
    pytest.importorskip("prefect")
    pytest.importorskip("psycopg_pool")
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable unavailable")
    from PIL import ImageDraw, ImageFont
    from video_moment_rag import config
    from video_moment_rag.app import app
    from video_moment_rag.ingest.pipeline import t_ocr
    from video_moment_rag.rag import embeddings, search, vector_store

    monkeypatch.setattr(config, "ENABLE_TRANSCRIPT", True)
    monkeypatch.setattr(config, "ENABLE_OCR", True)
    monkeypatch.setattr(config, "ENABLE_RERANK", False)
    monkeypatch.setattr(config, "OCR_ENGINE", "tesseract")
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret")
    monkeypatch.setenv("ADMIN_TOKEN", "unit-test-admin")
    vector = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    monkeypatch.setattr(search, "embed_text", lambda _: vector)
    monkeypatch.setattr(search, "embed_query", lambda _: vector)
    monkeypatch.setattr(embeddings, "embed_docs", lambda docs: np.stack([vector for _ in docs]))
    monkeypatch.setattr(search, "resolve_llm", lambda _: (None, ""))
    monkeypatch.setattr(search.db, "videos_by_ids", lambda _: {})
    monkeypatch.setattr(search.storage, "presign_capable", lambda: False)
    monkeypatch.setattr(vector_store, "QDRANT_QUANTIZATION", False)
    monkeypatch.setattr(vector_store, "image_dim", lambda: 3)
    monkeypatch.setattr(vector_store, "text_dim", lambda: 3)
    image = Image.new("RGB", (500, 240), "white")
    ImageDraw.Draw(image).text((30, 30), "GATE-307", fill="black", font=ImageFont.load_default(size=70))
    encoded = io.BytesIO()
    image.save(encoded, "JPEG")
    frames = [Frame(ms=1000, jpeg=encoded.getvalue())]

    with closing(qdrant.QdrantClient(":memory:")) as qclient:
        monkeypatch.setattr(vector_store, "_client", qclient)
        vector_store.ensure_collection()
        vector_store.ensure_text_collection()
        payload = {"user_id": "tenant_a", "video_id": "v_gate", "ms": 1000, "idx": 0}
        vector_store.upsert_frames("tenant_a", "v_gate", [0], np.stack([vector]), [payload])
        vector_store.upsert_chunks("tenant_a", "v_gate", np.stack([vector]), [
            {**payload, "t_start": 1, "t_end": 3, "text": "The crossing is now open."},
        ])
        assert t_ocr.fn("v_gate", "tenant_a", frames) == 1
        assert vector_store.search_ocr(vector, "tenant_b", top_k=5) == []

        client = TestClient(app)
        assert client.get("/signin").status_code == 200
        assert "Access token" in client.get("/signin").text
        assert "Authorization" in client.get("/ui/common.js").text
        assert client.post("/api/ask", json={"question": "Where is GATE-307?"}).status_code == 401
        token = auth.issue_token("tenant_a")
        headers = {"Authorization": f"Bearer {token}", "X-Request-ID": "rag-test"}
        auth_response = client.post("/api/auth/media-session", headers=headers)
        assert auth_response.status_code == 200 and "HttpOnly" in auth_response.headers["Set-Cookie"]
        result = client.post("/api/ask", json={"question": "Where is GATE-307?"}, headers=headers)
        assert result.status_code == 200
        assert result.headers["X-Request-ID"] == "rag-test"
        citation = result.json()["citations"][0]
        assert set(citation["modalities"]) == {"frame", "text", "ocr"}
        assert "307" in citation["ocr_text"]
        stream = client.post("/api/ask", json={"question": "Find GATE-307", "agentic": True},
                             headers={**headers, "Accept": "text/event-stream"})
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert [e["stage"] for e in events if e["type"] == "stage"] == [
            "planning", "retrieving", "verifying", "answering",
        ]
        assert "[1]" in events[-1]["result"]["answer"]
        metrics = client.get("/metrics")
        assert 'video_rag_retrieval_duration_seconds_count{branch="ocr"}' in metrics.text
        vector_store.delete_video("tenant_a", "v_gate")
        assert vector_store.search_ocr(vector, "tenant_a", top_k=5) == []


def test_browser_authorization_header_against_jwt_api(monkeypatch: pytest.MonkeyPatch) -> None:
    if not shutil.which("node"):
        pytest.skip("Node.js unavailable for browser script contract check")
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("JWT_SECRET", "unit-test-secret")
    app = FastAPI()
    app.include_router(auth.router)

    @app.get("/api/test-media")
    def identify_media(uid: str = Depends(auth.media_user)):
        return {"user_id": uid}

    token = auth.issue_token("camera-team")
    js = """
const fs = require("node:fs");
const vm = require("node:vm");
const token = process.argv[1];
const context = vm.createContext({
  URL, Headers,
  window: {matchMedia: () => ({matches:false}), MS_AUTH_REQUIRED: true},
  location: new URL("https://momentsearch.example/app"),
  document: {getElementById: () => null},
  sessionStorage: {getItem: () => token},
  fetch: async (_path, options) => {
    console.log(JSON.stringify(Object.fromEntries(options.headers)));
    return {status: 200};
  }
});
vm.runInContext(fs.readFileSync("ui/common.js", "utf8"), context);
Promise.all([
  vm.runInContext('api("/api/auth/me")', context),
  vm.runInContext('api("https://bucket.example/object")', context),
]).catch(error => { console.error(error); process.exitCode=1; });
"""
    browser_run = subprocess.run(["node", "-e", js, token], cwd=ROOT, text=True,
                                 capture_output=True, check=True)
    header, external = map(json.loads, browser_run.stdout.splitlines())
    assert external == {}
    client = TestClient(app, base_url="https://testserver")
    assert client.get("/api/auth/me", headers=header).json()["user_id"] == "camera-team"
    assert client.get("/api/test-media").status_code == 401
    login = client.post("/api/auth/media-session", headers=header)
    assert login.status_code == 200
    assert all(flag in login.headers["set-cookie"] for flag in ("HttpOnly", "Secure", "SameSite=strict"))
    assert client.get("/api/test-media").json()["user_id"] == "camera-team"
    assert client.get("/api/auth/me").status_code == 401
    assert client.delete("/api/auth/media-session").status_code == 200
    assert client.get("/api/test-media").status_code == 401


def test_prefect_readiness_for_self_hosted_and_cloud(monkeypatch: pytest.MonkeyPatch) -> None:
    from video_moment_rag import setup_check

    monkeypatch.delenv("PREFECT_API_KEY", raising=False)
    monkeypatch.setenv("PREFECT_API_URL", "http://prefect:4200/api")
    assert setup_check._prefect_ok()
    monkeypatch.setenv("PREFECT_API_URL", "https://api.prefect.cloud/api/accounts/example/workspaces/example")
    assert not setup_check._prefect_ok()
    monkeypatch.setenv("PREFECT_API_KEY", "test-token")
    assert setup_check._prefect_ok()
