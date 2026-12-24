"""Perceptual-hash dedup — drop visually-identical frames before spending
compute on them (CLIP) and storage on their thumbnails.

dHash compares grayscale edges. A small RGB image also checks for color
changes and local details that disappear in the 9x8 hash.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from ..config import DEDUP_ENABLED, DEDUP_MAX_DISTANCE
from .frames import Frame


# Gradient hashes are blind to flat color (any uniform frame hashes the same),
# so a mean-luminance delta larger than this also counts as "changed".
_LUMA_DELTA = 10
_RGB_MEAN_DELTA = 8
_LOCAL_RGB_DELTA = 12


def _signature(jpeg: bytes) -> tuple[int, float, np.ndarray]:
    with Image.open(io.BytesIO(jpeg)) as image:
        rgb = image.convert("RGB")
    gray = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    px = np.asarray(gray, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    color = np.asarray(rgb.resize((96, 96), Image.Resampling.BOX), dtype=np.int16)
    return int.from_bytes(np.packbits(bits).tobytes(), "big"), float(px.mean()), color


def _same(a: tuple[int, float, np.ndarray], b: tuple[int, float, np.ndarray]) -> bool:
    if (a[0] ^ b[0]).bit_count() > DEDUP_MAX_DISTANCE or abs(a[1] - b[1]) > _LUMA_DELTA:
        return False
    delta = a[2] - b[2]
    if np.abs(delta.mean(axis=(0, 1))).max() > _RGB_MEAN_DELTA:
        return False
    # Compare 8x8 tiles so a changed word can survive even on a mostly static slide.
    tiles = np.abs(delta).reshape(12, 8, 12, 8, 3)
    return bool(tiles.mean(axis=(1, 3, 4)).max() <= _LOCAL_RGB_DELTA)


def dedup(frames: list[Frame]) -> list[Frame]:
    """Sequentially drop frames too similar to the last kept one."""
    if not DEDUP_ENABLED or len(frames) < 2:
        return frames
    kept: list[Frame] = [frames[0]]
    last = _signature(frames[0].jpeg)
    for f in frames[1:]:
        h = _signature(f.jpeg)
        if not _same(h, last):
            kept.append(f)
            last = h
    return kept
