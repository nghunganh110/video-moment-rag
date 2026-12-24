"""Regressions for silent uploads, scene alignment and temporal evidence."""
from __future__ import annotations

import io
from contextlib import closing
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from qdrant_client import QdrantClient

from video_moment_rag import config, storage
from video_moment_rag.api import search as search_api
from video_moment_rag.api import sessions
from video_moment_rag.ingest.dedup import dedup
from video_moment_rag.ingest.frames import Frame
from video_moment_rag.ingest.ocr import _prepare_tesseract_image, extract_ocr_segments
from video_moment_rag.providers.llm import base
from video_moment_rag.rag import search, vector_store
from video_moment_rag.rag.fusion import _fuse


def test_citations_keep_scene_text_frames_and_clips_aligned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(search.db, "videos_by_ids", lambda ids: {})
    monkeypatch.setattr(search.storage, "presign_capable", lambda: False)
    monkeypatch.setattr(vector_store, "frame_times", lambda *_: [(1, 8_000)])
    scene = {"video_id": "upload", "user_id": "owner", "score": 0.8}
    frame = {**scene, "ms": 8_000, "idx": 1, "t_start": 8.0, "t_end": 8.0}
    ocr = {**scene, "ms": 0, "t_start": 0.0, "t_end": 2.0, "text": "ENTRANCE LOBBY"}
    nearby_caption = {**scene, "ms": 7_000, "idx": 0, "t_start": 7.0, "text": "Checkout"}
    transcript = {**scene, "t_start": 0.0, "t_end": 15.0, "text": "Narration"}
    fused = _fuse([frame], [transcript], [ocr], caption_hits=[nearby_caption])

    citations = search._format_citations(fused, "owner")
    lobby, checkout, exit_scene = sorted(citations, key=lambda c: c["ms"])
    assert (lobby["ms"], lobby["timestamp"], lobby["t_start"], lobby["t_end"]) == (0, "00:00", 0, 2)
    assert lobby["ocr_text"] == "ENTRANCE LOBBY"
    assert lobby["thumbnail"] == lobby["preview"]
    assert (lobby["frame_ms"], lobby["frame_timestamp"]) == (8_000, "00:08")
    assert parse_qs(urlparse(lobby["clip_url"]).query) == {"start": ["0.00"], "end": ["2.00"]}
    assert checkout["semantic_caption"] == "Checkout"
    assert exit_scene["ocr_text"] is None
    assert exit_scene["thumbnail"].endswith("000001.jpg?u=owner")
    assert (exit_scene["ms"], exit_scene["timestamp"], exit_scene["t_start"], exit_scene["t_end"]) == (
        8_000, "00:08", 8, 8,
    )
    assert parse_qs(urlparse(exit_scene["clip_url"]).query) == {"start": ["8.00"], "end": ["9.00"]}
    assert len(search._merge_parts([{"citations": [lobby]}, {"citations": [exit_scene]}], [0, 1])) == 2


@pytest.mark.parametrize(("modality", "stored_idx", "expected_frame"), [
    ("ocr", True, (0, 4_000)),
    ("ocr", False, (2, 3_000)),
    ("ocr+text", True, (0, 4_000)),
    ("text", False, (2, 3_000)),
    ("text", False, None),
])
def test_text_and_ocr_citations_supply_uploaded_frames(
    monkeypatch: pytest.MonkeyPatch, modality: str, stored_idx: bool,
    expected_frame: tuple[int, int] | None,
) -> None:
    monkeypatch.setattr(search.db, "videos_by_ids", lambda ids: {})
    monkeypatch.setattr(storage, "presign_capable", lambda: False)
    monkeypatch.setattr(config, "CONTEXT_PAD_S", 0)
    row = {"video_id": "shared_video", "user_id": "original_owner", "score": 0.9, "t_start": 4, "t_end": 5}
    ocr = {**row, "text": "ENV PORT=8060"}
    if stored_idx:
        ocr.update(idx=0, frame_ms=4_000)

    def frame_times(owner, vid):
        assert not stored_idx
        assert (owner, vid) == ("original_owner", "shared_video")
        return [(3, 5_000), (2, 3_000)] if expected_frame else []

    monkeypatch.setattr(vector_store, "frame_times", frame_times)
    frame_reads = []

    def get_bytes(key):
        frame_reads.append(key)
        return b"uploaded JPEG"

    monkeypatch.setattr(storage, "get_bytes", get_bytes)
    fused = _fuse(
        [], [{**row, "text": "It takes a port number"}] if "text" in modality else [],
        [ocr] if "ocr" in modality else [],
    )
    (citation,) = search._format_citations(fused, "searcher")
    (moment,) = search._build_moments("searcher", [citation])
    assert (citation["ms"], citation["timestamp"], citation["t_end"]) == (4_000, "00:04", 5)
    if expected_frame is None:
        assert citation["idx"] is citation["thumbnail"] is moment["image"] is None
        assert not frame_reads
    else:
        idx, frame_ms = expected_frame
        assert (citation["idx"], citation["frame_ms"]) == expected_frame
        assert citation["thumbnail"].endswith(f"{idx:06d}.jpg?u=original_owner")
        assert moment["image"] == b"uploaded JPEG"
        assert frame_reads == [storage.frame_key("original_owner", "shared_video", idx)]
        assert moment.get("nearby_frame_s") == (frame_ms / 1000 if frame_ms != 4_000 else None)


def test_ocr_ingest_indexes_nearest_uploaded_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    from video_moment_rag.ingest import ocr, pipeline
    from video_moment_rag.rag import embeddings

    monkeypatch.setattr(config, "ENABLE_OCR", True)
    monkeypatch.setattr(ocr, "default_ocr_backend", lambda: lambda jpeg: [(jpeg.decode(), 0.95)])
    monkeypatch.setattr(embeddings, "embed_docs", lambda texts: np.ones((len(texts), 1)))
    monkeypatch.setattr(vector_store, "ensure_ocr_collection", lambda: None)
    payloads = []
    monkeypatch.setattr(vector_store, "upsert_ocr", lambda _, __, ___, rows: payloads.extend(rows))
    frames = [Frame(ms=ms, jpeg=text) for ms, text in [
        (0, b"DOCKER LOGO"), (2_000, b"ENV PORT=8080"), (4_000, b"RUN npm install"),
    ]]
    assert pipeline.t_ocr.fn("video", "owner", frames, [(0, 0), (1, 4_000)]) == 3
    assert [(p["ms"], p["idx"], p["frame_ms"]) for p in payloads] == [
        (0, 0, 0), (2_000, 0, 0), (4_000, 1, 4_000),
    ]


@pytest.mark.parametrize("branch", ["ocr", "caption"])
def test_match_uses_reranker_for_on_screen_evidence(branch: str) -> None:
    hit = {"score": 0.98, "text": "_ docker |"}
    assert search._match_pct({branch: hit, "rerank": 0.36}) == 68
    assert search._match_pct({branch: hit, "frame": {"score": 0.99}, "rerank": 0.36}) == 68


def test_unreranked_single_token_ocr_does_not_saturate() -> None:
    logo = {"score": 0.97, "text": "_ docker |"}
    code = {"score": 0.97, "text": "ENV PORT=8080"}
    assert search._match_pct({"ocr": logo}) < search._match_pct({"ocr": code})


@pytest.mark.parametrize("dark", [True, False])
def test_tesseract_prepares_only_dark_frames(dark: bool) -> None:
    image = Image.new("RGB", (160, 80), "#1a212c" if dark else "#fff4e8")
    ImageDraw.Draw(image).rectangle((48, 24, 112, 56), fill="#f1f5f9" if dark else "#161616")
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG")
    raw = jpeg.getvalue()
    prepared = _prepare_tesseract_image(raw)
    if dark:
        with Image.open(io.BytesIO(prepared)) as normalized:
            assert normalized.mode == "L"
            assert normalized.size == (320, 160)
            assert normalized.getpixel((5, 5)) > 200
            assert normalized.getpixel((160, 80)) < 55
    else:
        assert prepared == raw


def test_session_answer_persists_the_streamed_pipeline_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sessions, "_require", lambda *_: {})
    monkeypatch.setattr(sessions.db, "session_videos", lambda _: [{"id": "video", "status": "indexed"}])
    monkeypatch.setattr(sessions.db, "touch_session", lambda _: None)
    monkeypatch.setattr(sessions.db, "add_message", lambda _, role, content, **fields: {
        "id": 1, "role": role, "content": content, "created_at": None, **fields,
    })

    def ask(*_, on_stage, **_scope):
        on_stage("searching", "Looking for OCR")
        on_stage("answering")
        return {"answer": "The port is 8080 [1]."}

    monkeypatch.setattr(search, "ask", ask)
    events = []
    msg = sessions._answer_turn(
        "session", sessions.Ask(question="What is the port?"), "owner",
        on_stage=lambda stage, detail: events.append((stage, detail)),
    )
    assert events == [("searching", "Looking for OCR"), ("answering", "")]
    assert [(s["stage"], s["detail"]) for s in msg["meta"]["stages"]] == events
    assert all(s["ms"] >= 0 for s in msg["meta"]["stages"])


def test_equal_luma_slides_keep_distinct_rgb_frames() -> None:
    def slide(ms: int, color: tuple[int, int, int]) -> Frame:
        image = Image.new("RGB", (180, 100), color)
        image.paste("white", (50, 45, 130, 55))
        buf = io.BytesIO()
        image.save(buf, "JPEG")
        return Frame(ms=ms, jpeg=buf.getvalue())

    blue, red, green = (0, 0, 245), (95, 0, 0), (0, 48, 0)
    frames = [slide(ms, color) for ms, color in (
        (0, blue), (2_000, blue), (4_000, red), (6_000, red), (8_000, green),
    )]
    assert [frame.ms for frame in dedup(frames)] == [0, 4_000, 8_000]


def test_ocr_keeps_changed_slide_numbers() -> None:
    frames = [Frame(0, b"1"), Frame(2_000, b"1"), Frame(4_000, b"2")]
    segments = extract_ocr_segments(
        frames,
        backend=lambda data: [(f"SCENE {data.decode()} MAIN ENTRANCE GATE LOBBY PAYMENT DESK OPEN", 0.95)],
    )
    assert [(seg.t_start, seg.t_end) for seg in segments] == [(0, 2), (4, 4)]
    assert segments[1].text.startswith("SCENE 2")


def test_relative_query_anchors_on_ocr_in_plain_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "ENABLE_OCR", True)
    monkeypatch.setattr(config, "ENABLE_RERANK", False)
    monkeypatch.setattr(config, "ENABLE_AGENTIC_QUERY", False)
    monkeypatch.setattr(search.db, "videos_by_ids", lambda ids: {})
    monkeypatch.setattr(search.storage, "presign_capable", lambda: False)
    monkeypatch.setattr(search, "resolve_llm", lambda _: (None, "none"))
    monkeypatch.setattr(vector_store, "QDRANT_QUANTIZATION", False)
    monkeypatch.setattr(vector_store, "image_dim", lambda: 3)
    monkeypatch.setattr(vector_store, "text_dim", lambda: 3)
    lobby, payment, exit_scene = np.eye(3, dtype=np.float32)
    monkeypatch.setattr(search, "embed_text", lambda _: lobby)
    monkeypatch.setattr(search, "embed_query", lambda _: payment)
    vid, uid = "up_silent_slides", "owner"
    row = {"video_id": vid, "user_id": uid, "modality": "frame"}

    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(vector_store, "_client", client)
        vector_store.ensure_collection()
        vector_store.ensure_ocr_collection()
        vector_store.upsert_frames(uid, vid, [0, 1, 2], np.stack([lobby, lobby, exit_scene]), [
            {**row, "idx": idx, "ms": t * 1000, "t_start": t, "t_end": t}
            for idx, t in enumerate([0, 6, 8])
        ])
        vector_store.upsert_ocr(uid, vid, np.stack([lobby, payment, exit_scene]), [
            {"ms": 0, "t_start": 0, "t_end": 2, "text": "ENTRANCE LOBBY"},
            {"ms": 4_000, "t_start": 4, "t_end": 6, "text": "CHECKOUT PAYMENT DESK"},
            {"ms": 8_000, "t_start": 8, "t_end": 10, "text": "PARKING EXIT BARRIER"},
        ])
        result = search.ask("what happened after the payment?", uid, video_id=vid)
        assert len(result["citations"]) == 1
        citation = result["citations"][0]
        assert (citation["anchor_ms"], citation["ms"]) == (4_000, 8_000)
        assert citation["ocr_text"] == "PARKING EXIT BARRIER"
        assert "after the event at 00:04" in result["answer"]
        before = search.retrieve("what happened before the payment?", uid, video_id=vid)
        assert [c["ms"] for c in before["citations"]] == [0]


@pytest.mark.parametrize(
    ("query", "evidence", "grounded"),
    [
        ("checkout payment desk", {"ocr_text": "SCENE 2 - CHECKOUT PAYMENT DESK"}, True),
        ("the person carrying a red bag", {"semantic_caption": "A person carrying a red bag"}, True),
        ("all appearances of person #102", {"entity_ids": ["person_102"]}, True),
        ("checkout payment desk", {"ocr_text": "SCENE 1 - ENTRANCE LOBBY"}, False),
        ("https://example.com/video", {"ocr_text": "https://example.com/video"}, False),
    ],
)
def test_keyword_query_keeps_direct_evidence_if_answer_model_abstains(
    monkeypatch: pytest.MonkeyPatch, query: str, evidence: dict, grounded: bool,
) -> None:
    cfg = base.LLMConfig(provider="gemini_openai", model="gemini-3.8-flash")
    monkeypatch.setattr(config, "MULTI_QUERY", False)
    monkeypatch.setattr(search, "resolve_llm", lambda _: (cfg, "server"))
    monkeypatch.setattr(search, "_build_moments", lambda _, citations: list(citations))
    moments = [
        {"n": 1, "ms": 0, "timestamp": "00:00", "title": "Scene test", "ocr_text": "ENTRANCE LOBBY"},
        {"n": 2, "ms": 4_000, "timestamp": "00:04", "title": "Scene test", **evidence},
    ]
    monkeypatch.setattr(search, "retrieve", lambda *_args, **_kwargs: {
        "best_visual": 0.95, "citations": moments,
    })

    def abstain(question, supplied, llm_config, *, opts):
        assert question == query
        assert llm_config is cfg
        assert "KEYWORDS, NOUN PHRASES, AND ENTITY SEARCHES" in base.SYSTEM
        assert "all matching moments" in base.intro(question, supplied)
        return "I couldn't find an answer to your question in the video."

    monkeypatch.setattr(search.llm, "answer", abstain)
    result = search.ask(query, "owner", agentic=False)
    assert result["llm_used"] is True
    if grounded:
        assert not result.get("abstained")
        assert [(c["n"], c["ms"]) for c in result["citations"]] == [(1, 4_000)]
        assert "00:04 in Scene test [1]" in result["answer"]
        assert "couldn't find" not in result["answer"]
    else:
        assert result["abstained"] is True
        assert result["citations"] == []


def test_transcript_endpoint_returns_empty_for_silent_video(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(storage, "STORAGE_PROVIDER", "local")
    monkeypatch.setattr(storage, "DATA", tmp_path)
    rows = {"silent": {"user_id": "owner"}, "spoken": {"user_id": "owner"},
            "private": {"user_id": "other"}}
    monkeypatch.setattr(search_api.db, "get_video", rows.get)
    storage.put_bytes(storage.transcript_key("owner", "spoken"), b'[{"text":"Hello","t_start":0,"t_end":1}]')
    app = FastAPI()
    app.include_router(search_api.router)
    app.dependency_overrides[search_api.user_id_dep] = lambda: "owner"
    client = TestClient(app)

    silent = client.get("/api/transcript/silent")
    assert silent.status_code == 200
    assert silent.json()["chunks"] == []
    assert silent.json()["has_transcript"] is False
    spoken = client.get("/api/transcript/spoken")
    assert spoken.json()["has_transcript"] is True
    assert spoken.json()["chunks"][0]["text"] == "Hello"
    assert client.get("/api/transcript/private").status_code == 403
    assert client.get("/api/transcript/missing").status_code == 404
