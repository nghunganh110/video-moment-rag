"""Read path: question -> retrieve -> gate -> cited answer (or honest abstain).

Retrieval is milliseconds; the multimodal LLM call is seconds and dominates
cost. So the shape is a confidence funnel: fetch KNN_K candidates, collapse
temporal near-duplicates, trim to TOP_K, and — Gate 1 — if even the best
score is below CONFIDENCE_THRESHOLD, abstain WITHOUT calling the LLM. That
one free check kills most hallucination risk. Generated answers get their
[n] citations validated; invented references are stripped.

Three refinements sit on that spine (all env-tunable, see config.py):
  - per-moment pruning after the rerank (FRAME_SCORE_RATIO / TEXT_RERANK_FLOOR),
    off by default — measured not to help with the default CLIP + MiniLM stack;
  - the model also reads the speech AROUND each moment (CONTEXT_PAD_S);
  - a multi-part question is split (query_split.py) and each part retrieved in
    parallel — the split check runs alongside the plain retrieval, so a
    single-part question pays no extra time.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .. import config, db, llm, storage
from ..config import BRANCH_TOP_K, FUSION_WINDOW_S, TOP_K
from ..ingest.frames import nearest_frame
from ..observability import branch_duration, branch_errors
from . import agent, query_split, vector_store
from .citations import _CITE_RE, _clip_url, _deeplink, _seconds, _validate_citations
from .embeddings import embed_query, embed_text
from .fusion import _fuse, _gate_ok, _hit_end, _hit_time

logger = logging.getLogger(__name__)

ABSTAIN = ("I couldn't find that in your videos — nothing indexed looks "
           "related to the question (neither what's on screen nor what's said).")


def _thumb_url(user_id: str, video_id: str, idx: int) -> str:
    """Browser-facing thumbnail URL. Presigned GET straight to the bucket when
    the provider supports it (an <img> tag can't send auth headers); the API
    serves the bytes itself only in local-dev mode."""
    if storage.presign_capable():
        return storage.presign_get(storage.frame_key(user_id, video_id, idx))
    return f"/api/frame/{video_id}/{idx:06d}.jpg?u={user_id}"


def _media_url(video: dict | None, user_id: str, video_id: str) -> str | None:
    """Playback URL for uploaded videos (YouTube plays via its own URL)."""
    if not video or video.get("source") != "upload" or not video.get("storage_key"):
        return None
    if storage.presign_capable():
        return storage.presign_get(video["storage_key"])
    return f"/api/video/{video_id}?u={user_id}"


def _match_pct(w: dict) -> int:
    """Use the reranker's relevance when available, else calibrated branch scores."""
    if "rerank" in w and any(w.get(mod) for mod in ("text", "ocr", "caption")):
        return round(50 + 50 * w["rerank"])

    def _norm(v: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 1.0 if v >= hi else 0.0
        return max(0.0, min(1.0, (v - lo) / (hi - lo)))

    strengths = []
    fr = w.get("frame")
    if fr:
        strengths.append(_norm(fr.get("score", 0.0),
                               config.CONFIDENCE_THRESHOLD, config.VISUAL_STRONG))
    tx = w.get("text")
    if tx:
        strengths.append(_norm(tx.get("score", 0.0),
                               config.TEXT_CONFIDENCE_THRESHOLD, config.TEXT_STRONG))
    oc = w.get("ocr")
    if oc:
        strength = _norm(oc.get("score", 0.0), config.OCR_CONFIDENCE_THRESHOLD, config.OCR_STRONG)
        # A lone OCR token can retrieve a logo or title even on a specific query.
        if len(re.findall(r"[^\W_]+", oc.get("text") or "")) <= 1:
            strength = min(strength, 0.8)
        strengths.append(strength)
    cp = w.get("caption")
    if cp:
        strengths.append(_norm(cp.get("score", 0.0),
                               config.CAPTION_CONFIDENCE_THRESHOLD, config.CAPTION_STRONG))
    if not strengths and w.get("structured_match"):
        strengths.append(1.0)
    s = max(strengths) if strengths else 0.0
    BASE = 50   # a just-cleared moment reads ~50%, a clearly-strong one ~100%
    return int(round(BASE + s * (100 - BASE)))


def _rerank(question: str, windows: list[dict]) -> list[dict]:
    """Cross-encoder rerank of the text-bearing moments — RRF is rank-blind, this
    restores real relevance (src/rag/rerank.py).

    Judges each (question, transcript) pair, squashes the score to 0-1, and blends
    it with the moment's NORMALIZED RRF standing (RERANK_WEIGHT): truly relevant
    text moments rise, spurious ones sink. Frame-only moments carry no transcript,
    so they keep their RRF standing untouched — visual results aren't disturbed.
    Each judged/kept window gets a `blend` score (0-1, what the list is sorted by);
    unreranked runs leave it unset and the citation falls back to the raw rrf.
    Best-effort: any reranker failure logs and returns the order unchanged."""
    if not config.ENABLE_RERANK or len(windows) < 2:
        return windows
    import math

    from . import rerank as reranker
    evidence = {
        i: "\n".join(
            hit["text"]
            for hit in (w.get("text"), w.get("ocr"), w.get("caption"))
            if hit and hit.get("text")
        )
        for i, w in enumerate(windows)
    }
    cand = [i for i, text in evidence.items() if text]
    cand = cand[:config.RERANK_TOP_K]
    if len(cand) < 2:
        return windows
    try:
        raw = reranker.score(question, [evidence[i] for i in cand])
    except Exception as exc:
        print(f"[rerank] skipped ({type(exc).__name__}: {exc})")
        return windows

    max_rrf = max((w["rrf"] for w in windows), default=0.0) or 1.0
    wt = config.RERANK_WEIGHT
    lo, hi = config.CONFIDENCE_THRESHOLD, config.VISUAL_STRONG
    rel = {i: 1.0 / (1.0 + math.exp(-s)) for i, s in zip(cand, raw)}
    for i, w in enumerate(windows):
        rr = w["rrf"] / max_rrf
        if i in rel:
            w["rerank"] = round(rel[i], 4)
            w["blend"] = wt * rel[i] + (1.0 - wt) * rr
        else:
            # Frame-only / unjudged: weight its RRF standing by HOW STRONG the raw
            # visual match is. A talking-head frame that barely cleared the gate
            # must not outrank a clearly-relevant transcript moment; a real visual
            # answer (a slide/diagram) still can. conf: 0 at the gate → 1 at STRONG.
            vis = (w.get("frame") or {}).get("score", 0.0)
            conf = 1.0 if hi <= lo else max(0.0, min(1.0, (vis - lo) / (hi - lo)))
            w["blend"] = rr * conf
    windows.sort(key=lambda w: w["blend"], reverse=True)
    return windows


def _prune(windows: list[dict], best_visual: float) -> list[dict]:
    """Per-moment quality floor — the gate in ask() is per QUESTION (on the two
    branch bests) and lets a weak tail ride in behind one strong hit; this judges
    each moment on its own, after the rerank, before the trim to TOP_K.

    Frames: CLIP cosine isn't calibrated, so the rule is relative — a frame is
    "good" at >= FRAME_SCORE_RATIO of the best frame's score. Text: the
    cross-encoder's 0-1 relevance is calibrated, so an absolute TEXT_RERANK_FLOOR
    (only for moments the reranker actually judged; with the reranker off, text
    is never pruned). A moment stays if EITHER branch is good — a weak transcript
    under a strong frame, or the reverse, is still evidence. Dropped moments free
    their slots for the next-best, so this usually changes WHICH six show, not
    how many; fewer than TOP_K only when the library has nothing better.

    Both knobs default to 0 (off) — see config.py for the measurement: with the
    default CLIP + MiniLM stack the ratio never fires and the floor removes
    correct transcript moments. The machinery stays for other embedders/rerankers."""
    ratio, floor = config.FRAME_SCORE_RATIO, config.TEXT_RERANK_FLOOR
    if not ratio and not floor:
        return windows
    vis_floor = ratio * best_visual if ratio else 0.0

    def frame_ok(w: dict) -> bool:
        fr = w.get("frame")
        return bool(fr) and fr.get("score", 0.0) >= vis_floor

    def text_ok(w: dict) -> bool:
        if not w.get("text") and not w.get("ocr") and not w.get("caption"):
            return False
        return not floor or "rerank" not in w or w["rerank"] >= floor

    return [w for w in windows if frame_ok(w) or text_ok(w)]


def _noop_stage(stage: str, detail: str = "") -> None:
    """Default progress sink. Callers that want to show what the pipeline is
    doing (the UI's streaming ask) pass their own on_stage; everyone else pays
    nothing. Stages are emitted at REAL boundaries — never on a timer — so the
    label on screen is always what the server is actually busy with."""


def _format_citations(
    windows: list[dict[str, Any]],
    user_id: str,
) -> list[dict[str, Any]]:
    """Convert fused or chronologically grouped moment windows into API citations."""
    videos = db.videos_by_ids(sorted({w["video_id"] for w in windows}))
    _frames: dict[tuple[str, str], list[tuple[int, int]]] = {}

    def _nearest(owner: str, vid: str, ms: int) -> tuple[int, int] | None:
        key = (owner, vid)
        if key not in _frames:
            _frames[key] = vector_store.frame_times(owner, vid)
        return nearest_frame(_frames[key], ms)

    citations: list[dict[str, Any]] = []
    for i, w in enumerate(windows, 1):
        vid = w["video_id"]
        meta = videos.get(vid)
        fr, tx, ocr, cap = w.get("frame"), w.get("text"), w.get("ocr"), w.get("caption")
        point = fr or cap or ocr
        anchor = point or tx
        t = _hit_time(anchor) if anchor else w["t"]
        ms = round(t * 1000)
        modalities = set(w["modalities"])
        if ocr and not _hit_time(ocr) <= t <= _hit_end(ocr):
            ocr = None
            modalities.discard("ocr")
        if cap and _hit_time(cap) != t:
            cap = None
            modalities.discard("caption")
        if tx and not _hit_time(tx) <= t <= _hit_end(tx):
            tx = None
            modalities.discard("text")
        owner = w.get("owner") or user_id
        frame_hit = next(
            (hit for hit in (fr, cap, ocr) if hit and hit.get("idx") is not None), None,
        )
        frame = (
            (int(frame_hit["idx"]), frame_hit.get("frame_ms", frame_hit.get("ms", ms)))
            if frame_hit else _nearest(owner, vid, ms)
        )
        idx, frame_ms = frame if frame is not None else (None, None)
        thumbnail = _thumb_url(owner, vid, idx) if idx is not None else None
        t_start = ms / 1000.0
        span = ocr or (tx if point is None else point)
        t_end = round(max(t_start, w.get("t_end", _hit_end(span) if span else t_start)), 3)
        citation: dict[str, Any] = {
            "n": i,
            "video_id": vid,
            "owner": owner,
            "title": (meta or {}).get("title") or vid,
            "url": (meta or {}).get("url"),
            "source": (meta or {}).get("source"),
            "ms": ms,
            "timestamp": _seconds(ms),
            "t_start": t_start,
            "t_end": t_end,
            "idx": idx,
            "thumbnail": thumbnail,
            "preview": thumbnail if frame_hit is None or frame_hit is ocr else None,
            "frame_ms": frame_ms,
            "frame_timestamp": _seconds(frame_ms) if frame_ms is not None else None,
            "media_url": _media_url(meta, owner, vid),
            "clip_url": _clip_url(vid, t_start, t_end, pad_s=0),
            "deeplink": _deeplink(meta, vid, ms) if (meta or {}).get("source") == "youtube" else None,
            "score": round(float(w.get("blend", w.get("rrf", 1.0))), 4),
            "match": _match_pct(w),
            "transcript": (tx or {}).get("text"),
            "ocr_text": (ocr or {}).get("text"),
            "ocr_confidence": (ocr or {}).get("ocr_confidence"),
            "speaker": (tx or {}).get("speaker"),
            "modalities": sorted(modalities),
        }
        # Optional structured metadata fields (additive, backward-compatible)
        if w.get("camera_id"):
            citation["camera_id"] = w["camera_id"]
        if w.get("entity_ids"):
            citation["entity_ids"] = list(w["entity_ids"])
        if w.get("objects"):
            citation["objects"] = list(w["objects"])
        if w.get("attributes"):
            citation["attributes"] = list(w["attributes"])
        if w.get("event_tags"):
            citation["event_tags"] = list(w["event_tags"])
        semantic_cap = (fr or {}).get("semantic_caption") or (
            (cap or {}).get("semantic_caption") or (cap or {}).get("text")
        )
        if w.get("structured_match") and not w.get("temporal_relation"):
            semantic_cap = w.get("semantic_caption") or semantic_cap
        if semantic_cap:
            citation["semantic_caption"] = semantic_cap
        if w.get("temporal_relation"):
            citation["temporal_relation"] = w["temporal_relation"]
            citation["anchor_ms"] = w.get("anchor_ms")
            citation["anchor_timestamp"] = _seconds(int(w["anchor_ms"])) if w.get("anchor_ms") is not None else None
            citation["anchor_evidence"] = w.get("anchor_evidence")
        citations.append(citation)
    return citations


def _collapse_chronological_intervals(
    hits: list[dict[str, Any]],
    *,
    gap_s: float | None = None,
) -> list[dict[str, Any]]:
    """Collapse consecutive payload-matched frames in the same video into chronological intervals."""
    max_gap = FUSION_WINDOW_S if gap_s is None else gap_s
    ordered = sorted(
        hits,
        key=lambda h: (
            str(h.get("camera_id") or ""),
            str(h.get("video_id") or ""),
            float(h.get("t_start", h.get("ms", 0) / 1000.0)),
        ),
    )
    intervals: list[dict[str, Any]] = []
    for h in ordered:
        t0 = float(h.get("t_start", h.get("ms", 0) / 1000.0))
        t1 = float(h.get("t_end", t0))
        if (
            intervals
            and intervals[-1]["video_id"] == h["video_id"]
            and intervals[-1].get("owner") == h.get("user_id")
            and (t0 - intervals[-1]["t_end"]) <= max_gap
        ):
            cur = intervals[-1]
            cur["t_end"] = max(cur["t_end"], t1)
            for key in ("entity_ids", "objects", "attributes", "event_tags"):
                for val in h.get(key) or []:
                    if val not in cur.setdefault(key, []):
                        cur[key].append(val)
            if h.get("semantic_caption") and not cur.get("semantic_caption"):
                cur["semantic_caption"] = h["semantic_caption"]
            continue

        win: dict[str, Any] = {
            "video_id": h["video_id"],
            "owner": h.get("user_id"),
            "t": t0,
            "t_start": t0,
            "t_end": t1,
            "rrf": 1.0,
            "blend": 1.0,
            "structured_match": True,
            "modalities": {"frame", "metadata"},
            "frame": h,
            "text": None,
            "ocr": None,
            "caption": None,
        }
        for key in ("camera_id", "entity_ids", "objects", "attributes", "event_tags", "semantic_caption"):
            if h.get(key):
                win[key] = list(h[key]) if isinstance(h[key], list) else h[key]
        intervals.append(win)
    return intervals


def _run_dense_branches(
    query_text: str,
    user_id: str,
    *,
    scope: dict[str, Any],
    include_captions: bool = True,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Run CLIP visual, transcript, OCR, and optional semantic caption branches in parallel."""

    def visual() -> list[dict]:
        with branch_duration.labels("visual").time():
            return vector_store.search(embed_text(query_text), user_id, **scope)

    def language(search_branch, branch: str, embedding) -> list[dict]:
        with branch_duration.labels(branch).time():
            return search_branch(embedding.result(), user_id, **scope)

    need_lang = config.ENABLE_TRANSCRIPT or config.ENABLE_OCR or include_captions
    with ThreadPoolExecutor(max_workers=5) as executor:
        visual_future = executor.submit(visual)
        language_future = executor.submit(embed_query, query_text) if need_lang else None
        pending = {"visual": visual_future}
        if config.ENABLE_TRANSCRIPT:
            pending["transcript"] = executor.submit(language, vector_store.search_text, "transcript", language_future)
        if config.ENABLE_OCR:
            pending["ocr"] = executor.submit(language, vector_store.search_ocr, "ocr", language_future)
        if include_captions and language_future is not None:
            pending["caption"] = executor.submit(language, vector_store.search_captions, "caption", language_future)

        results: dict[str, list[dict]] = {}
        errors: dict[str, Exception] = {}
        for branch, future in pending.items():
            try:
                results[branch] = future.result()
            except Exception as exc:
                errors[branch] = exc
                branch_errors.labels(branch).inc()
                logger.warning("retrieval_branch_failed", extra={"branch": branch, "error_type": type(exc).__name__})
        if "visual" in errors and not any(results.values()):
            raise errors["visual"]

    return (
        results.get("visual", []),
        results.get("transcript", []),
        results.get("ocr", []),
        results.get("caption", []),
    )


def _retrieve_entity(
    parsed: query_split.StructuredQuery,
    user_id: str,
    *,
    k: int,
    video_id: str | None,
    video_ids: list[str] | None,
    include_samples: bool,
    on_stage,
) -> dict[str, Any]:
    """Pattern (a): exact Qdrant entity_ids payload filter + chronological interval grouping."""
    on_stage("searching", f"Filtering entity {', '.join(parsed.entity_ids)}")
    hits = vector_store.scroll_moments(
        user_id,
        video_id=video_id,
        video_ids=video_ids,
        include_samples=include_samples,
        camera_id=parsed.camera_id,
        entity_ids=parsed.entity_ids,
    )
    intervals = _collapse_chronological_intervals(hits)
    on_stage("ranking", f"{len(intervals)} chronological appearances")
    citations = _format_citations(intervals[: max(k, len(intervals))], user_id)[:k]
    return {
        "citations": citations,
        "best_visual": 1.0 if citations else 0.0,
        "best_text": 0.0,
        "best_ocr": 0.0,
        "best_caption": 0.0,
        "candidates": len(intervals),
        "query_type": "entity",
        "structured_matched": bool(citations),
        "parsed_query": {
            "query_type": parsed.query_type,
            "entity_ids": parsed.entity_ids,
            "camera_id": parsed.camera_id,
        },
    }


def _retrieve_temporal(
    parsed: query_split.StructuredQuery,
    user_id: str,
    *,
    k: int,
    video_id: str | None,
    video_ids: list[str] | None,
    include_samples: bool,
    on_stage,
) -> dict[str, Any]:
    """Pattern (c): 2-stage event-anchored relative temporal retrieval (before/after + window)."""
    anchor_q = parsed.anchor_query or parsed.raw_query
    rel = parsed.temporal_relation or "after"
    win_s = parsed.temporal_window_s if parsed.temporal_window_s is not None else config.TEMPORAL_WINDOW_S

    on_stage("searching", f"Stage 1: locating anchor '{anchor_q}'")
    base_scope = dict(
        top_k=BRANCH_TOP_K,
        video_id=video_id,
        video_ids=video_ids,
        include_samples=include_samples,
        camera_id=parsed.camera_id,
    )
    av, at, ao, ac = _run_dense_branches(anchor_q, user_id, scope=base_scope, include_captions=True)

    # Also check exact event_tags on anchor_query (e.g. "payment", "arrival", "alarm")
    anchor_tags = query_split.extract_event_tags(anchor_q)
    anchor_tag_hits = (
        vector_store.scroll_moments(
            user_id,
            video_id=video_id,
            video_ids=video_ids,
            include_samples=include_samples,
            camera_id=parsed.camera_id,
            event_tags=anchor_tags,
        )
        if anchor_tags
        else []
    )
    anchor_boost = set(anchor_tags) | set(query_split.parse_structured_query(anchor_q).attributes)
    anchor_windows = _fuse(
        av,
        at,
        ao,
        caption_hits=ac + anchor_tag_hits,
        metadata_boost_terms=anchor_boost or None,
        fusion_window_s=min(FUSION_WINDOW_S, 6.0),
    )
    if not anchor_windows:
        return {
            "citations": [],
            "best_visual": 0.0,
            "best_text": 0.0,
            "best_ocr": 0.0,
            "best_caption": 0.0,
            "candidates": 0,
            "query_type": "temporal",
            "structured_matched": False,
        }

    # Anchor on the actual evidence. A high RRF alone can just mean several
    # unrelated branches had hits at the same time.
    thresholds = {
        "frame": (config.CONFIDENCE_THRESHOLD, config.VISUAL_STRONG),
        "text": (config.TEXT_CONFIDENCE_THRESHOLD, config.TEXT_STRONG),
        "ocr": (config.OCR_CONFIDENCE_THRESHOLD, config.OCR_STRONG),
        "caption": (config.CAPTION_CONFIDENCE_THRESHOLD, config.CAPTION_STRONG),
    }
    anchor_terms = set(re.findall(r"\w+", anchor_q.casefold())) - {"a", "an", "the"}
    candidates = []
    for w in anchor_windows:
        for mod, (floor, strong) in thresholds.items():
            hit = w.get(mod)
            if not hit:
                continue
            tagged = set(anchor_tags).intersection(hit.get("event_tags") or [])
            words = set(re.findall(r"\w+", (hit.get("text") or "").casefold()))
            exact_ocr = mod == "ocr" and bool(anchor_terms) and anchor_terms <= words
            score = float(hit.get("score", 0.0))
            if not tagged and not exact_ocr and score < floor:
                continue
            strength = (score - floor) / max(strong - floor, 0.01)
            priority = (bool(tagged), exact_ocr, strength, w["rrf"])
            candidates.append((priority, w["video_id"], hit))

    anchors_by_video: dict[str, tuple[dict, float]] = {}
    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    for (tagged, exact_ocr, strength, _), vid, hit in candidates:
        if vid in anchors_by_video:
            continue
        weight = 1.0 + max(0.0, min(strength, 1.0)) + int(tagged) + int(exact_ocr)
        anchors_by_video[vid] = (hit, weight)
        if len(anchors_by_video) >= 3:
            break

    on_stage("ranking", f"Stage 2: retrieving moments {rel} anchor (window={win_s:.0f}s)")
    stage2_windows: list[dict[str, Any]] = []
    best_v = best_t = best_o = best_c = 0.0

    max_weight = max((weight for _, weight in anchors_by_video.values()), default=1.0)
    for vid, (anchor, weight) in anchors_by_video.items():
        anchor_weight = weight / max_weight
        t_anchor = _hit_time(anchor)
        edge = _hit_end(anchor) if rel == "after" else t_anchor
        if rel == "after":
            t_min, t_max = edge, edge + win_s
        else:
            t_min, t_max = max(0.0, edge - win_s), edge

        scope = dict(
            video_id=vid,
            include_samples=include_samples,
            camera_id=parsed.camera_id,
            entity_ids=parsed.entity_ids or None,
            # Older indexes stored rounded t_start alongside the exact ms.
            t_min=max(0.0, t_min - 0.01),
            t_max=t_max + 0.01,
        )

        if parsed.target_query:
            tv, tt, to, tc = _run_dense_branches(
                parsed.target_query, user_id, scope=dict(scope, top_k=BRANCH_TOP_K),
            )
            target_parsed = query_split.parse_structured_query(parsed.target_query)
            boost_terms = set(target_parsed.attributes) | set(target_parsed.objects) | set(target_parsed.event_tags)
        else:
            # Fetch the evidence available in the time range, including OCR-only
            # moments whose corresponding frame may have been deduplicated.
            tv = vector_store.scroll_moments(user_id, **scope)
            tt = vector_store.scroll_moments(
                user_id, collection=vector_store.TEXT_COLLECTION, **scope,
            ) if config.ENABLE_TRANSCRIPT else []
            to = vector_store.scroll_moments(
                user_id, collection=vector_store.OCR_COLLECTION, **scope,
            ) if config.ENABLE_OCR else []
            tc = vector_store.scroll_moments(user_id, collection=vector_store.CAPTION_COLLECTION, **scope)
            boost_terms = set()

        def in_range(hits: list[dict], modality: str) -> list[dict]:
            scoped = [{**h, "modality": modality} for h in hits]
            if rel == "after":
                return [h for h in scoped if edge < _hit_time(h) <= t_max]
            return [h for h in scoped if t_min <= _hit_time(h) <= _hit_end(h) < edge]

        tv, tt, to, tc = (in_range(hits, mod) for hits, mod in zip(
            (tv, tt, to, tc), ("frame", "text", "ocr", "caption"), strict=True,
        ))
        best_v = max(best_v, tv[0]["score"] if tv else 0.0)
        best_t = max(best_t, tt[0]["score"] if tt else 0.0)
        best_o = max(best_o, to[0]["score"] if to else 0.0)
        best_c = max(best_c, tc[0]["score"] if tc else 0.0)
        for w in _fuse(
            tv, tt, to, caption_hits=tc, metadata_boost_terms=boost_terms,
            fusion_window_s=min(FUSION_WINDOW_S, 6.0),
        ):
            w.update(
                temporal_relation=rel, anchor_ms=round(t_anchor * 1000), structured_match=True,
                anchor_evidence=anchor.get("text") or anchor.get("semantic_caption")
                or ", ".join(anchor.get("event_tags") or []),
            )
            w["modalities"].add("temporal")
            w["rrf"] *= anchor_weight
            if not parsed.target_query:
                distance = abs(w["t"] - edge)
                w["blend"] = anchor_weight / (1.0 + distance / max(1.0, win_s))
            stage2_windows.append(w)

    stage2_windows.sort(key=lambda w: float(w.get("blend", w.get("rrf", 0.0))), reverse=True)

    citations = _format_citations(stage2_windows[:k], user_id)
    return {
        "citations": citations,
        "best_visual": max(best_v, 1.0 if citations else 0.0),
        "best_text": best_t,
        "best_ocr": best_o,
        "best_caption": best_c,
        "candidates": len(stage2_windows),
        "query_type": "temporal",
        "structured_matched": bool(citations),
        "anchor_timestamps": {vid: _hit_time(hit) for vid, (hit, _) in anchors_by_video.items()},
        "temporal_relation": rel,
        "temporal_window_s": win_s,
    }


def retrieve(question: str, user_id: str, *, top_k: int | None = None,
             video_id: str | None = None,
             video_ids: list[str] | None = None,
             include_samples: bool = True,
             on_stage=_noop_stage) -> dict[str, Any]:
    """Hybrid Multimodal retrieve supporting:
      - Entity/Identity queries (exact Qdrant entity_ids filter + chronological ordering)
      - Event-anchored relative temporal queries (2-stage anchor -> before/after window)
      - Object/Attribute + Semantic queries (CLIP + Transcript + OCR + Caption RRF + metadata boost)
      - Standard 3-branch semantic queries (exact existing behavior preserved)
    """
    k = top_k or TOP_K
    parsed = query_split.parse_structured_query(question)

    if parsed.query_type == "entity":
        return _retrieve_entity(
            parsed, user_id, k=k, video_id=video_id, video_ids=video_ids,
            include_samples=include_samples, on_stage=on_stage,
        )

    if parsed.query_type == "temporal":
        return _retrieve_temporal(
            parsed, user_id, k=k, video_id=video_id, video_ids=video_ids,
            include_samples=include_samples, on_stage=on_stage,
        )

    on_stage("embedding")
    scope = dict(
        top_k=BRANCH_TOP_K,
        video_id=video_id,
        video_ids=video_ids,
        include_samples=include_samples,
        camera_id=parsed.camera_id,
    )

    on_stage("searching")
    vhits, thits, ohits, chits = _run_dense_branches(
        question, user_id, scope=scope, include_captions=True,
    )

    # For object/attribute queries, also pull exact structured payload hits (attributes/objects)
    # so fine-grained visual attributes indexed by VLM/detectors get guaranteed recall & RRF boost.
    boost_terms: set[str] | None = None
    structured_hits: list[dict] = []
    if parsed.query_type == "attribute_semantic":
        boost_terms = set(parsed.attributes) | set(parsed.objects) | set(parsed.event_tags)
        if parsed.attributes:
            structured_hits = vector_store.scroll_moments(
                user_id,
                video_id=video_id,
                video_ids=video_ids,
                include_samples=include_samples,
                camera_id=parsed.camera_id,
                attributes=parsed.attributes,
                limit=BRANCH_TOP_K,
            )
        if not structured_hits and parsed.objects:
            structured_hits = vector_store.scroll_moments(
                user_id,
                video_id=video_id,
                video_ids=video_ids,
                include_samples=include_samples,
                camera_id=parsed.camera_id,
                objects=parsed.objects,
                limit=BRANCH_TOP_K,
            )

    best_visual = vhits[0]["score"] if vhits else 0.0
    best_text = thits[0]["score"] if thits else 0.0
    best_ocr = ohits[0]["score"] if ohits else 0.0
    best_caption = chits[0]["score"] if chits else 0.0

    # Combine dense caption hits with exact structured attribute hits (preserving dense order first)
    combined_caption_hits = list(chits)
    seen_cap_keys = {(h.get("video_id"), h.get("ms")) for h in combined_caption_hits}
    for sh in structured_hits:
        key = (sh.get("video_id"), sh.get("ms"))
        if key not in seen_cap_keys:
            seen_cap_keys.add(key)
            combined_caption_hits.append(sh)

    fused = _fuse(
        vhits,
        thits,
        ohits,
        caption_hits=combined_caption_hits or None,
        metadata_boost_terms=boost_terms,
    )
    on_stage("ranking", f"{len(fused)} candidate moments")
    windows = _prune(_rerank(question, fused), best_visual)[:k]
    citations = _format_citations(windows, user_id)
    return {
        "citations": citations,
        "best_visual": best_visual,
        "best_text": best_text,
        "best_ocr": best_ocr,
        "best_caption": best_caption,
        "candidates": len(fused),
        "query_type": parsed.query_type,
        "structured_matched": bool(structured_hits),
    }


def _fallback_answer(citations: list[dict[str, Any]]) -> str:
    """No-LLM summary: rank the visually-closest moments. Honest about being
    similarity, not synthesis."""
    top = citations[0]
    where = f"{top['title']} at {top['timestamp']}" if top.get("title") else top["timestamp"]
    others = ", ".join(f"{c['timestamp']} [{c['n']}]" for c in citations[1:4])
    rel = top.get("temporal_relation")
    msg = (
        f"Closest moment {rel} the event at {top['anchor_timestamp']}: {where} [{top['n']}]."
        if rel else f"Closest moment: {where} [{top['n']}] (similarity {top['score']})."
    )
    if top.get("ocr_text"):
        extract = top["ocr_text"][:240].replace("[", "(").replace("]", ")")
        msg += f' On screen: "{extract}" [{top["n"]}].'
    if others:
        msg += f" Other relevant moments: {others}."
    return msg


def _transcript_chunks(owner: str, video_id: str) -> list[dict]:
    """The video's stored timed transcript (`[{text,t_start,t_end,speaker?}]`,
    written at ingest) — one GET, best-effort: a video with no transcript, or a
    copy that predates transcript-to-storage, simply yields no context."""
    try:
        chunks = json.loads(storage.get_bytes(storage.transcript_key(owner, video_id)))
        return chunks if isinstance(chunks, list) else []
    except Exception:
        return []


def _context(chunks: list[dict], c: dict, pad: float) -> list[tuple[str, str]]:
    """What was said around a moment, as (where, text) pairs for the prompt.

    A matched transcript chunk already spans ~TRANSCRIPT_CHUNK_SECONDS, so the
    pad reaches from the chunk's EDGES (t_start - pad, t_end + pad): padding only
    around the anchor time would fetch the chunk before and miss the one after,
    where an answer usually continues. A frame-only moment has no span, so it is
    simply the speech within `pad` seconds either side of the frame — including
    the chunk playing while it was on screen, which today's frame-only moment
    never showed the model at all. The matched chunk itself is left out (it is
    already the moment's transcript)."""
    t0 = float(c.get("t_start", c["ms"] / 1000.0))
    t1 = float(c.get("t_end", t0))
    lo, hi = t0 - pad, t1 + pad
    matched = c.get("transcript")
    before: list[str] = []
    during: list[str] = []
    after: list[str] = []
    for ch in chunks:
        cs = float(ch.get("t_start", 0.0))
        ce = float(ch.get("t_end", cs))
        if ce <= lo or cs >= hi:
            continue
        text = (ch.get("text") or "").strip()
        if not text or text == matched:
            continue
        if ch.get("speaker"):
            text = f"{ch['speaker']}: {text}"
        (before if ce <= t0 else after if cs >= t1 else during).append(text)
    out: list[tuple[str, str]] = []
    if before:
        out.append(("said just before", " ".join(before)))
    if during:
        out.append(("said while this frame was on screen", " ".join(during)))
    if after:
        out.append(("said just after", " ".join(after)))
    return out


def _build_moments(user_id: str, citations: list[dict[str, Any]]) -> list[dict]:
    """Turn citations into what the LLM sees: each moment carries its frame
    image (if any), its transcript excerpt (if any) and — CONTEXT_PAD_S — the
    speech around it, numbered to match.

    Everything remote goes through ONE thread pool: a frame GET per moment plus
    a transcript GET per distinct video, all at once, so the context adds no
    round-trip to the clock."""
    pad = config.CONTEXT_PAD_S

    def owner_of(c: dict) -> str:
        # c["owner"], not the asker: a shared sample's frames and transcript sit
        # under the tenant that ingested it.
        return c.get("owner") or user_id

    def frame_bytes(c: dict):
        if c.get("idx") is None:
            return None
        try:
            return storage.get_bytes(storage.frame_key(owner_of(c), c["video_id"], c["idx"]))
        except Exception:
            return None

    videos = sorted({(owner_of(c), c["video_id"]) for c in citations}) if pad > 0 else []
    with ThreadPoolExecutor(max_workers=max(1, min(16, len(citations) + len(videos)))) as ex:
        f_images = [ex.submit(frame_bytes, c) for c in citations]
        f_chunks = {key: ex.submit(_transcript_chunks, *key) for key in videos}
        images = [f.result() for f in f_images]
        chunks = {key: f.result() for key, f in f_chunks.items()}

    moments = []
    for img, c in zip(images, citations):
        m: dict[str, Any] = {"image": img, "transcript": c.get("transcript"),
                             "speaker": c.get("speaker"), "timestamp": c["timestamp"],
                             "ocr_text": c.get("ocr_text")}
        if img and c.get("frame_ms") is not None and c["frame_ms"] != c["ms"]:
            m["nearby_frame_s"] = c["frame_ms"] / 1000.0
        for key in ("semantic_caption", "entity_ids", "temporal_relation", "anchor_timestamp", "anchor_evidence"):
            if c.get(key):
                m[key] = c[key]
        if c.get("parts"):                  # multi-part: which sub-question found it
            m["parts"] = c["parts"]
        if pad > 0:
            ctx = _context(chunks.get((owner_of(c), c["video_id"]), []), c, pad)
            if ctx:
                m["context"] = ctx
        moments.append(m)
    return moments


def resolve_llm(user_id: str) -> tuple[llm.LLMConfig | None, str]:
    """Which model answers for this tenant: their own hosted endpoint
    (ms_user_llms — e.g. a vLLM server) first, the server-wide LLM_* env
    config as fallback. Returns (config, source) with source in
    {"user", "server", "none"}."""
    row = db.get_user_llm(user_id)
    if row and row.get("model"):
        return llm.from_row(row), "user"
    cfg = llm.env_config()
    return (cfg, "server") if cfg else (None, "none")


def _merge_parts(results: list[dict[str, Any]], found: list[int]) -> list[dict]:
    """Reuse a citation when multiple parts found the same grounded moment."""
    out: list[dict] = []
    for pi in found:
        for c in results[pi]["citations"]:
            dup = next((o for o in out if o["video_id"] == c["video_id"]
                        and o.get("owner") == c.get("owner") and o["ms"] == c["ms"]
                        and o.get("ocr_text") == c.get("ocr_text")
                        and o.get("t_end") == c.get("t_end")), None)
            if dup is not None:
                if pi + 1 not in dup["parts"]:
                    dup["parts"].append(pi + 1)
                continue
            out.append({**c, "parts": [pi + 1]})
    for i, c in enumerate(out, 1):
        c["n"] = i
    return out


def _direct_search_matches(question: str, citations: list[dict]) -> list[tuple[dict, str]]:
    """Verify literal phrase and entity matches without relying on similarity alone."""
    if re.fullmatch(r"(?:https?://|www\.)\S+", question.strip(), re.IGNORECASE):
        return []
    parsed = query_split.parse_structured_query(question)
    if parsed.query_type == "temporal":
        return []
    entities = set(parsed.entity_ids) if parsed.query_type == "entity" else set()
    phrase = re.sub(r"^(?:the|an?)\s+", "", question.casefold().strip())
    if re.match(
        r"^(?:who|what|where|when|why|how|which|is|are|was|were|do|does|did|can|could|"
        r"should|will|would|has|have)\b", phrase,
    ):
        return []
    phrase = " ".join(re.findall(r"\w+", phrase))
    if not phrase:
        return []
    matches = []
    for citation in citations:
        if entities:
            found = entities.intersection(citation.get("entity_ids") or [])
            if found and (not parsed.camera_id or citation.get("camera_id") == parsed.camera_id):
                matches.append((citation, "Indexed entity · " + ", ".join(sorted(found))))
            continue
        for field, label in (("ocr_text", "OCR detected"), ("semantic_caption", "Scene caption")):
            evidence = citation.get(field) or ""
            words = " ".join(re.findall(r"\w+", evidence.casefold()))
            if f" {phrase} " in f" {words} ":
                matches.append((citation, f"{label} · {evidence}"))
                break
    return matches


def _answer(result: dict[str, Any], user_id: str, cfg: llm.LLMConfig | None,
            source: str, on_stage, opts: dict | None = None) -> dict[str, Any]:
    """The shared tail of ask(): the retrieved moments passed the gate — read
    them, call the model, validate what it cited."""
    citations = result["citations"]
    if cfg is None:
        # No generative model — summarize the best matches instead of inventing.
        result.update(answer=_fallback_answer(citations), llm_used=False,
                      note=("Retrieval-only results. Connect your own model "
                            "(vLLM/Ollama/API) in settings, or set LLM_API_KEY "
                            "on the server, for a synthesized, grounded answer."))
        return result

    # Pulling the matched frames (and the transcript around each moment) out of
    # object storage is its own wait, so it gets its own stage rather than hiding
    # inside "answering".
    on_stage("reading", f"{len(citations)} moment{'' if len(citations) == 1 else 's'}")
    moments = _build_moments(user_id, citations)
    # A local runtime (Ollama & co) serves a 4096-token window by default, which a
    # full six-frame request overruns — trim to fit rather than 500. No-op for
    # hosted providers. The note tells the user what was left out and how to lift
    # the cap; citations still list everything retrieved, so nothing is hidden.
    moments, trim_note = llm.fit_local_context(cfg, moments)
    if trim_note:
        result["note"] = trim_note
    frames = sum(1 for m in moments if m.get("image"))
    on_stage("answering", f"{cfg.model} reading {frames} frame{'' if frames == 1 else 's'}")
    # Bound the citation validator by what the model was actually SHOWN: after a
    # trim it only knows moments 1..len(moments), so a [5] from a 3-moment prompt
    # is an invention and gets stripped.
    answer = _validate_citations(
        llm.answer(result["question"], moments, cfg, opts=opts), len(moments))
    cited = {int(n) for group in _CITE_RE.findall(answer) for n in group.split(",")}
    if len((opts or {}).get("parts") or []) < 2:
        uncited_matches = [
            (c, evidence) for c, evidence in _direct_search_matches(result["question"], citations)
            if c["n"] not in cited
        ]
        if uncited_matches:
            if not cited:
                uncited_matches = [
                    ({**c, "n": n}, evidence) for n, (c, evidence) in enumerate(uncited_matches, 1)
                ]
                result["citations"] = [c for c, _ in uncited_matches]
                answer = "Matching moments"
            else:
                answer += "\n\nOther matching moments"
            for c, evidence in uncited_matches:
                title = (c.get("title") or c["video_id"]).replace("[", "(").replace("]", ")")
                evidence = evidence.replace("[", "(").replace("]", ")")
                answer += f'\n- {c["timestamp"]} in {title} [{c["n"]}] · {evidence}'
    result["answer"] = answer
    result["llm_used"] = True
    result["llm_source"] = source          # "user" = their own hosted model
    result["llm_model"] = cfg.model
    # A refusal ("couldn't find it in your videos") cites no moment — a real
    # answer always cites [n]. When nothing is cited, hide the cards so the reply
    # doesn't sit above a grid of moments that look like results. Use _CITE_RE
    # (not a bare \[\d+\]) so a COMBINED cite like [2, 6] still counts.
    if not _CITE_RE.search(answer):
        result["citations"] = []
        result["abstained"] = True
    return result


def _ask_multi(question: str, parts: list[str], user_id: str,
               cfg: llm.LLMConfig, source: str, *, top_k: int | None,
               on_stage, **scope) -> dict[str, Any]:
    """A multi-part question: retrieve every part IN PARALLEL, gate each on its
    own, merge, and answer the ORIGINAL question once from all the moments.

    Per-part k is MULTI_QUERY_TOTAL_K shared out (6+6, or 4+4+4), so the model
    reads about as many moments as one deep single retrieval. The sub-retrievals
    report no stages (they would interleave); one stage names the parts, which
    is also what the UI shows the user as "searched as"."""
    n = len(parts)
    per_k = top_k or max(3, config.MULTI_QUERY_TOTAL_K // n)
    on_stage("parts", f"{n} parts · " + " · ".join(parts))
    with ThreadPoolExecutor(max_workers=n) as ex:
        results = list(ex.map(
            lambda p: retrieve(p, user_id, top_k=per_k, on_stage=_noop_stage, **scope),
            parts))
    found = [i for i, r in enumerate(results) if r["citations"] and _gate_ok(r)]
    missing = [i for i in range(n) if i not in found]
    result: dict[str, Any] = {"question": question, "parts": parts}
    if not found:
        result.update(answer=ABSTAIN, citations=[], llm_used=False, abstained=True)
        return result
    result["citations"] = _merge_parts(results, found)
    return _answer(result, user_id, cfg, source, on_stage,
                   opts={"parts": parts, "missing": missing})


def ask(question: str, user_id: str, *, top_k: int | None = None,
        video_id: str | None = None,
        video_ids: list[str] | None = None,
        on_stage=_noop_stage, agentic: bool | None = None) -> dict[str, Any]:
    scope = {"video_id": video_id, "video_ids": video_ids}
    agentic_enabled = config.ENABLE_AGENTIC_QUERY if agentic is None else agentic
    if agentic_enabled:
        return _ask_agentic(question, user_id, top_k=top_k, on_stage=on_stage, **scope)

    # Retrieval starts FIRST, on a worker; everything else this path needs up
    # front overlaps it instead of preceding it. The model lookup is a DB
    # round-trip (~0.5s to a hosted Postgres) and the multi-part check is an LLM
    # round-trip (~1-2s) — both used to sit on the clock, now both are hidden
    # behind the ~2s retrieval. A single-part question (most of them) pays
    # nothing extra; a multi-part one only wastes the plain retrieval it would
    # have thrown away anyway.
    parts = [question]
    with ThreadPoolExecutor(max_workers=1) as ex:
        f_ret = ex.submit(retrieve, question, user_id, top_k=top_k,
                          on_stage=on_stage, **scope)
        cfg, source = resolve_llm(user_id)
        f_split = (ex.submit(query_split.split, question, cfg)
                   if config.MULTI_QUERY and cfg is not None else None)
        r = f_ret.result()
        if f_split is not None:
            if not f_split.done():
                on_stage("splitting", "checking whether the question has several parts")
            parts = f_split.result()
    if len(parts) > 1:
        return _ask_multi(question, parts, user_id, cfg, source,
                          top_k=top_k, on_stage=on_stage, **scope)

    citations = r["citations"]
    result: dict[str, Any] = {"question": question, "citations": citations}
    if not citations:
        # An empty library and "every candidate was too weak to show" are
        # different situations and get different replies.
        result.update(answer=(ABSTAIN if r.get("candidates") else
                              "I couldn't find anything relevant in your videos. "
                              "Try adding a video first."),
                      llm_used=False, abstained=True)
        return result
    if not _gate_ok(r):
        # Hide the moment cards too — a "couldn't find it" reply sitting above a
        # grid of moments reads as a contradiction (they look like results).
        result.update(answer=ABSTAIN, citations=[], llm_used=False, abstained=True)
        return result
    return _answer(result, user_id, cfg, source, on_stage)


def _ask_agentic(question: str, user_id: str, *, top_k: int | None, on_stage, **scope) -> dict[str, Any]:
    on_stage("planning", "Identifying the events to retrieve")
    plan = agent.plan_query(question)
    per_k = top_k or (TOP_K if len(plan.parts) == 1 else max(2, config.MULTI_QUERY_TOTAL_K // len(plan.parts)))
    results, found, rewrites = agent.retrieve_plan(
        plan, lambda part: retrieve(part, user_id, top_k=per_k, **scope), _gate_ok, on_stage,
    )
    temporal = plan.relation in {"before", "after", "followed by", "then"}
    pair = agent.temporal_evidence(plan, results, found) if temporal else None
    citations = pair or _merge_parts(results, found)
    if temporal:
        citations.sort(key=lambda c: (c["video_id"], c["ms"]))
        for index, citation in enumerate(citations, 1):
            citation["n"] = index
    result = {"question": question, "citations": citations, "parts": plan.parts,
              "agentic": True, "rewrites": rewrites}
    on_stage("answering", "Summarizing verified moments")
    if not citations:
        return {**result, "answer": ABSTAIN, "llm_used": False, "abstained": True}
    missing = [i for i in range(len(plan.parts)) if i not in found]
    cfg, source = resolve_llm(user_id)
    if cfg is not None and (not temporal or pair):
        try:
            response = _answer(dict(result), user_id, cfg, source, _noop_stage,
                               opts={"parts": plan.parts, "missing": missing})
            if not response.get("abstained"):
                return response
        except Exception:
            logger.warning("agent_answer_unavailable", extra={"provider": cfg.provider})
    # One evidence line per retrieved event, using only returned citation IDs.
    lines = []
    if temporal and pair is None:
        lines.append("The retrieved moments could not verify that order in the same video.")
    for i, part in enumerate(plan.parts, 1):
        matches = [c for c in citations if i in c["parts"]]
        label = part.replace("[", "(").replace("]", ")")
        if matches:
            match = min(matches, key=lambda c: c["n"]) if plan.relation else matches[0]
            excerpt = (match.get("ocr_text") or match.get("transcript") or "")[:200]
            excerpt = excerpt.replace("[", "(").replace("]", ")")
            lines.append(f"- {label}: {match['timestamp']} [{match['n']}]" + (f' · “{excerpt}”' if excerpt else ""))
        else:
            lines.append(f"- {label}: no confident evidence")
    return {**result, "citations": citations, "answer": "\n".join(lines), "llm_used": False,
            "abstained": False}
