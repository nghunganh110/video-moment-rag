"""On-screen OCR ingestion branch (3rd modality alongside CLIP frames and ASR transcript).

Extracts dense on-screen text (slides, CLI commands, error codes, formulas, signs,
license plates) that is never spoken aloud and too fine-grained for CLIP embeddings.
Consecutive frames displaying the same static slide are collapsed into timed
`OCRSegment` spans when their normalized readings match.
"""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from PIL import Image, ImageOps, ImageStat

from .. import config
from .frames import Frame

OCRBox = tuple[str, float]  # (text, confidence in [0, 1])


class OCRBackend(Protocol):
    def __call__(self, jpeg_bytes: bytes) -> list[OCRBox]: ...


@dataclass(frozen=True)
class OCRSegment:
    """Timed span of deduplicated on-screen text."""

    t_start: float
    t_end: float
    ms: int
    text: str
    confidence: float


def _clean_ocr_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned


def _is_meaningful_ocr(text: str, *, min_alnum: int = 3) -> bool:
    """Reject punctuation-heavy OCR artifacts (e.g. '= re', '= ~ j/ Tt 1 — 7')."""
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return False
    alnum = [char for char in compact if char.isalnum()]
    if len(alnum) < min_alnum:
        return False
    if len(alnum) / len(compact) < 0.55:
        return False
    tokens = re.findall(r"[^\W_]+", text)
    if not any(len(tok) >= 2 for tok in tokens) and text.isascii():
        return False
    # Reject strings dominated by disconnected 1-character fragments
    if len(tokens) >= 3 and sum(len(tok) == 1 for tok in tokens) / len(tokens) > 0.5:
        return False
    return True


def _prepare_tesseract_image(jpeg_bytes: bytes) -> bytes:
    """Prepare light-on-dark text for Tesseract while preserving light frames."""
    with Image.open(io.BytesIO(jpeg_bytes)) as image:
        gray = image.convert("L")
    if ImageStat.Stat(gray).mean[0] >= 105:
        return jpeg_bytes
    prepared = ImageOps.autocontrast(ImageOps.invert(gray))
    if max(prepared.size) <= 960:
        prepared = prepared.resize((prepared.width * 2, prepared.height * 2), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    prepared.save(output, format="PNG")
    return output.getvalue()


def default_ocr_backend() -> Callable[[bytes], list[OCRBox]] | None:
    """Auto-detect an installed local OCR engine (RapidOCR or Tesseract), or return None."""
    engine_name = config.OCR_ENGINE
    if engine_name not in {"auto", "rapidocr", "tesseract"}:
        raise ValueError("OCR_ENGINE must be auto, rapidocr or tesseract")
    if engine_name in {"auto", "rapidocr"}:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            if engine_name == "rapidocr":
                return None
        else:
            engine = RapidOCR()

            def rapid(jpeg_bytes: bytes) -> list[OCRBox]:
                results, _ = engine(jpeg_bytes)
                return [(str(item[1]), float(item[2])) for item in results or [] if len(item) >= 3]

            return rapid
    if not shutil.which("tesseract"):
        return None

    def tesseract(jpeg_bytes: bytes) -> list[OCRBox]:
        prepared = _prepare_tesseract_image(jpeg_bytes)
        for mode in ("11", "6"):
            result = subprocess.run(
                ["tesseract", "stdin", "stdout", "-l", config.OCR_TESSERACT_LANG, "--psm", mode, "tsv"],
                input=prepared, capture_output=True, check=True, timeout=10,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            )
            lines = defaultdict(list)
            for row in csv.DictReader(io.StringIO(result.stdout.decode("utf-8")), delimiter="\t"):
                if row.get("text", "").strip() and float(row["conf"]) >= 0:
                    key = (row["block_num"], row["par_num"], row["line_num"])
                    lines[key].append((row["text"].strip(), float(row["conf"]) / 100))
            reading = [
                (" ".join(text for text, _ in words), sum(conf for _, conf in words) / len(words))
                for words in lines.values()
            ]
            if reading and (mode == "6" or max(conf for _, conf in reading) >= 0.5):
                return reading
        return []

    return tesseract


def extract_ocr_segments(
    frames: Iterable[Frame],
    *,
    backend: Callable[[bytes], list[OCRBox]] | None = None,
    min_conf: float = 0.5,
    min_chars: int = 3,
) -> list[OCRSegment]:
    """Run OCR on sampled video frames and merge consecutive duplicate slides into spans."""
    reader = backend or default_ocr_backend()
    if reader is None:
        return []

    segments: list[OCRSegment] = []
    previous_read = False
    for frame in frames:
        raw_boxes = reader(frame.jpeg)
        kept_texts: list[str] = []
        kept_confs: list[float] = []
        for text, conf in raw_boxes:
            c = _clean_ocr_text(text)
            if c and float(conf) >= min_conf:
                kept_texts.append(c)
                kept_confs.append(float(conf))

        joined = _clean_ocr_text(" ".join(kept_texts))
        if len(joined) < min_chars or not _is_meaningful_ocr(joined, min_alnum=min(3, min_chars)):
            previous_read = False
            continue
        avg_conf = sum(kept_confs) / len(kept_confs)
        t_sec = frame.ms / 1000.0

        if previous_read and segments and segments[-1].text.casefold() == joined.casefold():
            prev = segments[-1]
            segments[-1] = OCRSegment(
                t_start=prev.t_start,
                t_end=max(prev.t_end, t_sec),
                ms=prev.ms,
                text=prev.text,
                confidence=round(max(prev.confidence, avg_conf), 4),
            )
        else:
            segments.append(
                OCRSegment(
                    t_start=t_sec,
                    t_end=t_sec,
                    ms=int(frame.ms),
                    text=joined,
                    confidence=round(avg_conf, 4),
                )
            )
        previous_read = True
    return segments
