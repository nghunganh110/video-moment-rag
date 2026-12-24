"""Shared pure ranking, hybrid RRF fusion, structured metadata boosting, and confidence gating."""
from __future__ import annotations

from typing import Any

from .. import config
from ..config import (
    CONFIDENCE_THRESHOLD,
    CROSS_MODAL_BOOST,
    FUSION_WINDOW_S,
    RRF_K,
    TEXT_CONFIDENCE_THRESHOLD,
)

_POINT_MODALITIES = ("frame", "ocr", "caption")
_POINT_TOLERANCE_S = 2.0


def _hit_time(hit: dict) -> float:
    if hit.get("modality") in (*_POINT_MODALITIES, "metadata") and "ms" in hit:
        return hit["ms"] / 1000.0
    return float(hit.get("t_start", hit.get("ms", 0) / 1000.0))


def _hit_end(hit: dict) -> float:
    return max(_hit_time(hit), float(hit.get("t_end", _hit_time(hit))))


def _point_aligned(a: dict, b: dict, tolerance: float) -> bool:
    ta, tb = _hit_time(a), _hit_time(b)
    if ta == tb:
        return True
    if a["modality"] == b["modality"] or abs(ta - tb) > tolerance:
        return False
    # OCR spans are backed by repeated reads of the same text. Frames and
    # captions with indexed timestamps are otherwise only joined at the same point.
    if a["modality"] == "ocr" and ta <= tb <= _hit_end(a):
        return True
    if b["modality"] == "ocr" and tb <= ta <= _hit_end(b):
        return True
    # Older callers may supply bare point hits without any indexed span.
    return "t_start" not in a and "t_start" not in b


def _merge_structured_metadata(window: dict[str, Any], hit: dict[str, Any]) -> None:
    """Propagate optional structured metadata fields from any branch hit onto the fused window."""
    if hit.get("camera_id") and not window.get("camera_id"):
        window["camera_id"] = hit["camera_id"]
    for key in ("entity_ids", "objects", "attributes", "event_tags"):
        vals = hit.get(key)
        if vals:
            existing = window.setdefault(key, [])
            for v in vals:
                if v not in existing:
                    existing.append(v)
    cap = hit.get("semantic_caption") or (hit.get("text") if hit.get("modality") == "caption" else None)
    if cap and not window.get("semantic_caption"):
        window["semantic_caption"] = cap


def _metadata_match_ratio(window: dict[str, Any], boost_terms: set[str]) -> float:
    if not boost_terms:
        return 0.0
    haystack_tokens = set(window.get("objects") or []) | set(window.get("attributes") or []) | set(
        window.get("event_tags") or []
    )
    caption_lower = str(window.get("semantic_caption") or "").lower()
    hits = 0
    for term in boost_terms:
        t = term.lower()
        if t in haystack_tokens or (caption_lower and t in caption_lower):
            hits += 1
    return hits / len(boost_terms)


def _fuse(
    visual_hits: list[dict],
    text_hits: list[dict],
    ocr_hits: list[dict] | None = None,
    *,
    caption_hits: list[dict] | None = None,
    metadata_boost_terms: set[str] | None = None,
    metadata_boost_weight: float = 0.35,
    cross_modal_boost: float | None = None,
    rrf_k: int | None = None,
    fusion_window_s: float | None = None,
) -> list[dict]:
    """Fuse point evidence first so a long transcript cannot join distinct scenes."""
    k = RRF_K if rrf_k is None else rrf_k
    win_s = FUSION_WINDOW_S if fusion_window_s is None else fusion_window_s
    boost = CROSS_MODAL_BOOST if cross_modal_boost is None else cross_modal_boost

    def ranked(hits: list[dict], modality: str) -> list[dict]:
        out = []
        for rank, h in enumerate(hits):
            hit = {**h, "modality": modality, "rrf": 1.0 / (k + rank)}
            out.append({**hit, "t": _hit_time(hit)})
        return out

    point_hits = ranked(visual_hits, "frame") + ranked(ocr_hits or [], "ocr")
    point_hits += ranked(caption_hits or [], "caption")

    def aligned(w: dict, h: dict) -> bool:
        if h["modality"] != "text":
            return all(
                _point_aligned(p, h, min(win_s, _POINT_TOLERANCE_S))
                for mod in _POINT_MODALITIES if (p := w[mod])
            )
        if any(w[mod] for mod in _POINT_MODALITIES):
            return h["t"] <= w["t"] <= _hit_end(h) or (
                "t_end" not in h and abs(w["t"] - h["t"]) <= win_s
            )
        return abs(w["t"] - h["t"]) <= win_s

    windows: list[dict] = []
    for h in point_hits + ranked(text_hits, "text"):
        w = min(
            (w for w in windows
             if w["video_id"] == h["video_id"] and w["owner"] == h.get("user_id")
             and aligned(w, h)),
            key=lambda w: abs(w["t"] - h["t"]),
            default=None,
        )
        if w is None:
            w = {
                "video_id": h["video_id"],
                "owner": h.get("user_id"),
                "t": h["t"],
                "rrf": 0.0,
                "modalities": set(),
                "frame": None,
                "text": None,
                "ocr": None,
                "caption": None,
            }
            windows.append(w)
        mod = h["modality"]
        w["modalities"].add(mod)
        if w[mod] is None:
            w[mod] = h
        _merge_structured_metadata(w, h)

    for w in windows:
        w["rrf"] = (
            (w["frame"]["rrf"] if w["frame"] else 0.0)
            + (w["text"]["rrf"] if w["text"] else 0.0)
            + (w["ocr"]["rrf"] if w["ocr"] else 0.0)
            + (w["caption"]["rrf"] if w["caption"] else 0.0)
        )
        n_mod = len(w["modalities"])
        if n_mod >= 2:
            w["rrf"] *= boost * (1.15 if n_mod >= 3 else 1.0)
        if metadata_boost_terms:
            ratio = _metadata_match_ratio(w, metadata_boost_terms)
            if ratio > 0.0:
                w["metadata_match"] = round(ratio, 4)
                w["rrf"] *= 1.0 + metadata_boost_weight * ratio

    def _branch_strength(w: dict) -> float:
        def _norm(v: float, lo: float, hi: float) -> float:
            if hi <= lo:
                return 1.0 if v >= hi else 0.0
            return (v - lo) / (hi - lo)

        vals = []
        if w["frame"]:
            vals.append(_norm(float(w["frame"].get("score", 0.0)), config.CONFIDENCE_THRESHOLD, config.VISUAL_STRONG))
        if w["text"]:
            vals.append(_norm(float(w["text"].get("score", 0.0)), config.TEXT_CONFIDENCE_THRESHOLD, config.TEXT_STRONG))
        if w["ocr"]:
            vals.append(_norm(float(w["ocr"].get("score", 0.0)), config.OCR_CONFIDENCE_THRESHOLD, config.OCR_STRONG))
        if w["caption"]:
            vals.append(_norm(float(w["caption"].get("score", 0.0)), config.CAPTION_CONFIDENCE_THRESHOLD, config.CAPTION_STRONG))
        return max(vals) if vals else 0.0

    windows.sort(key=lambda w: (round(w["rrf"], 8), _branch_strength(w)), reverse=True)
    return windows


def _gate_ok(
    r: dict[str, Any],
    *,
    visual_threshold: float | None = None,
    text_threshold: float | None = None,
    ocr_threshold: float | None = None,
    caption_threshold: float | None = None,
) -> bool:
    """Gate 1 — confidence on the RAW per-branch bests (not the RRF score).

    Passes when ANY enabled branch clears its calibrated threshold, or when an exact
    structured filter match (`structured_matched=True`) already verified the hits.
    """
    if r.get("structured_matched"):
        return bool(r.get("citations"))
    v_th = CONFIDENCE_THRESHOLD if visual_threshold is None else visual_threshold
    t_th = TEXT_CONFIDENCE_THRESHOLD if text_threshold is None else text_threshold
    o_th = config.OCR_CONFIDENCE_THRESHOLD if ocr_threshold is None else ocr_threshold
    c_th = config.CAPTION_CONFIDENCE_THRESHOLD if caption_threshold is None else caption_threshold
    if not v_th and not t_th and not o_th:
        return True
    return (
        (v_th > 0 and r.get("best_visual", 0.0) >= v_th)
        or (t_th > 0 and r.get("best_text", 0.0) >= t_th)
        or (o_th > 0 and r.get("best_ocr", 0.0) >= o_th)
        or (c_th > 0 and r.get("best_caption", 0.0) >= c_th)
    )
