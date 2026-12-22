"""Shared pure ranking and confidence-gating functions."""
from __future__ import annotations

from .. import config
from ..config import (CONFIDENCE_THRESHOLD, CROSS_MODAL_BOOST, FUSION_WINDOW_S,
                      RRF_K, TEXT_CONFIDENCE_THRESHOLD)


def _fuse(
    visual_hits: list[dict],
    text_hits: list[dict],
    ocr_hits: list[dict] | None = None,
    *,
    cross_modal_boost: float | None = None,
    rrf_k: int | None = None,
    fusion_window_s: float | None = None,
) -> list[dict]:
    """Reciprocal-Rank-Fusion of up to three branches (frame, transcript, on-screen OCR).

    Raw scores are incomparable across branches (CLIP ~0.3 vs text ~0.7 vs OCR ~0.6),
    so each branch is ranked independently: `rrf = 1 / (k + rank)`. Hits within
    `fusion_window_s` of the same video merge into one moment window, keeping only the
    best hit per modality (preventing burst inflation). Windows where 2+ independent
    modalities agree receive `cross_modal_boost` (and an extra 1.15x when all 3 agree).
    """
    k = RRF_K if rrf_k is None else rrf_k
    win_s = FUSION_WINDOW_S if fusion_window_s is None else fusion_window_s
    boost = CROSS_MODAL_BOOST if cross_modal_boost is None else cross_modal_boost

    def ranked(hits: list[dict], modality: str) -> list[dict]:
        out = []
        for rank, h in enumerate(hits):
            t = float(h.get("t_start", h.get("ms", 0) / 1000.0))
            out.append({**h, "modality": modality, "rrf": 1.0 / (k + rank), "t": t})
        return out

    all_hits = ranked(visual_hits, "frame") + ranked(text_hits, "text")
    if ocr_hits:
        all_hits.extend(ranked(ocr_hits, "ocr"))

    windows: list[dict] = []
    # Hits arrive best-first (rrf desc), so the first hit landing in a window for
    # a given modality is that modality's best hit there.
    for h in sorted(all_hits, key=lambda x: x["rrf"], reverse=True):
        w = next(
            (
                w
                for w in windows
                if w["video_id"] == h["video_id"] and w["owner"] == h.get("user_id")
                and abs(w["t"] - h["t"]) <= win_s
            ),
            None,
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
            }
            windows.append(w)
        mod = h["modality"]
        w["modalities"].add(mod)
        if w[mod] is None:
            w[mod] = h

    for w in windows:
        w["rrf"] = (
            (w["frame"]["rrf"] if w["frame"] else 0.0)
            + (w["text"]["rrf"] if w["text"] else 0.0)
            + (w["ocr"]["rrf"] if w["ocr"] else 0.0)
        )
        n_mod = len(w["modalities"])
        if n_mod >= 2:
            w["rrf"] *= boost * (1.15 if n_mod >= 3 else 1.0)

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
        return max(vals) if vals else 0.0

    # Primary sort by RRF; break ties using calibrated branch strength so a strong
    # transcript or OCR rank-0 hit beats a weak visual rank-0 distractor.
    windows.sort(key=lambda w: (round(w["rrf"], 8), _branch_strength(w)), reverse=True)
    return windows


def _gate_ok(
    r: dict[str, Any],
    *,
    visual_threshold: float | None = None,
    text_threshold: float | None = None,
    ocr_threshold: float | None = None,
) -> bool:
    """Gate 1 — confidence on the RAW per-branch bests (not the RRF score).
    Passes when ANY enabled branch (visual, spoken transcript, or on-screen OCR)
    clears its calibrated threshold; abstains only when none does."""
    v_th = CONFIDENCE_THRESHOLD if visual_threshold is None else visual_threshold
    t_th = TEXT_CONFIDENCE_THRESHOLD if text_threshold is None else text_threshold
    o_th = config.OCR_CONFIDENCE_THRESHOLD if ocr_threshold is None else ocr_threshold
    if not v_th and not t_th and not o_th:
        return True
    return (
        (v_th > 0 and r.get("best_visual", 0.0) >= v_th)
        or (t_th > 0 and r.get("best_text", 0.0) >= t_th)
        or (o_th > 0 and r.get("best_ocr", 0.0) >= o_th)
    )


