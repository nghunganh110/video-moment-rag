"""Formatting and bounds checks for timestamped video citations and clip URLs."""
from __future__ import annotations

import re

from .. import config

_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def _seconds(ms: int) -> str:
    s = ms // 1000
    return f"{s // 60:02d}:{s % 60:02d}"


def _deeplink(video: dict | None, video_id: str, ms: int) -> str:
    secs = ms // 1000
    if video and video.get("source") == "youtube" and video.get("url"):
        sep = "&" if "?" in video["url"] else "?"
        return f"{video['url']}{sep}t={secs}"
    return f"/api/video/{video_id}#t={secs}"


def _clip_url(
    video_id: str,
    t_start: float,
    t_end: float,
    *,
    pad_s: float | None = None,
    max_duration_s: float | None = None,
) -> str:
    """Build a bounded, playable supporting clip URL `/api/videos/{id}/clip?start=...&end=...`."""
    pad = config.CLIP_DEFAULT_PAD_S if pad_s is None else max(0.0, float(pad_s))
    cap = config.MAX_CLIP_DURATION_S if max_duration_s is None else max(1.0, float(max_duration_s))
    s = max(0.0, float(t_start) - pad)
    e = max(s + 1.0, float(t_end) + pad)
    if (e - s) > cap:
        e = s + cap
    return f"/api/videos/{video_id}/clip?start={s:.2f}&end={e:.2f}"


def _validate_citations(answer: str, n_frames: int) -> str:
    """Strip invented [n] references the model has no frame for."""
    def fix(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
        valid = [str(x) for x in nums if 1 <= x <= n_frames]
        return f"[{', '.join(valid)}]" if valid else ""
    return _CITE_RE.sub(fix, answer)
