"""Held-out retrieval ablations with real image CLIP, text embeddings and Tesseract."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from qdrant_client import QdrantClient

from video_moment_rag import config as rag_config
from video_moment_rag.ingest.frames import Frame
from video_moment_rag.ingest.ocr import default_ocr_backend, extract_ocr_segments
from video_moment_rag.providers.embed.clip_local import load_clip
from video_moment_rag.rag import search as rag_search
from video_moment_rag.rag import vector_store
from video_moment_rag.rag.fusion import _fuse, _gate_ok

OUT_DIR = Path(__file__).parent / "results"
CLIP = "sentence-transformers/clip-ViT-B-32"
BGE = "BAAI/bge-small-en-v1.5"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BRANCHES = ("visual", "text", "ocr")
ABLATIONS = {
    "visual_only": ("visual",),
    "text_only": ("text",),
    "ocr_only": ("ocr",),
    "2way_visual_text": ("visual", "text"),
    "3way_rrf_gated": BRANCHES,
    "3way_rrf_rerank_gated": BRANCHES,
}
COLORS = {"red": "#be302b", "blue": "#2464ac", "orange": "#e68131", "purple": "#7452aa",
          "yellow": "#f3cb52", "green": "#40844e"}
SCENES = ["bus", "truck", "bicycle", "barrier"]
TRANSCRIPTS = {
    "dev": [
        "Maintenance starts after the morning service", "Replace the primary air filter",
        "A temporary diversion is open eastbound", "The loading bay operates on weekdays",
        "The dispatcher requests a safety walkthrough", "All parking permits expire in June",
        "The south bridge has a lane closure", "Ice is expected early tomorrow",
        "The emergency gate closes remotely", "A record was added to the asset register",
        "The service crew checks the brakes", "We are testing an auxiliary power supply",
    ],
    "test": [
        "Inspect the elevated pedestrian walkway", "Tighten the left front wheel bolts",
        "There is roadwork near the railway depot", "The secondary power cell needs charging",
        "Pedestrian access continues via an underpass", "The emergency phone is working",
        "Drivers need to take the second exit", "The street cleaning schedule changes on Sunday",
        "The roadside camera needs a new enclosure", "Hail is forecast late in the evening",
        "The West Gate parking area is full", "The footpath is reopening after inspection",
    ],
}


@dataclass(frozen=True)
class Scene:
    video_id: str
    timestamp: int
    shape: str
    color: str
    sign: str
    transcript: str


def make_split(split: str) -> tuple[list[Scene], list[dict[str, Any]]]:
    colors = ("red", "blue", "purple") if split == "dev" else ("yellow", "green", "orange")
    scenes = [
        Scene(f"{split}_clip_{i // 3}", 20 + (i % 3) * 24, shape, color,
              f"{'DEPOT' if split == 'dev' else 'GATE'}-{23 + i * 7}", TRANSCRIPTS[split][i])
        for i, (shape, color) in enumerate(product(SCENES, colors))
    ]
    queries = []
    for i, scene in enumerate(scenes):
        gt = [scene.video_id, scene.timestamp]
        base = [
            ("visual", f"Find the {scene.color} {scene.shape} on the road"),
            ("text", f"When is this mentioned in the audio? {scene.transcript.lower()}"),
            ("ocr", f"Which frame displays the sign {scene.sign}?"),
        ]
        if i % 3 == 0:
            base.append(("cross_modal", f"Show the {scene.color} {scene.shape} next to the {scene.sign} sign"))
        queries.extend({"q": question, "category": category, "gt": gt} for category, question in base)
    distractors = (
        ("A snowplow clearing the hospital car park", "Sign saying EXIT TUNNEL",
         "The river ferry departs at midnight", "A white crane behind the construction site") if split == "dev" else
        ("A red helicopter landing at a hospital", "The sign BAY-204 flashes twice",
         "The airport announces a delayed international flight", "A blue boat passes a lighthouse")
    )
    queries.extend({"q": query, "category": "unanswerable", "gt": None} for query in distractors)
    return scenes, queries


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def render(scene: Scene) -> Image.Image:
    image = Image.new("RGB", (540, 360), "#c8dbe4")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 205, 540, 360), fill="#515865")
    draw.rectangle((0, 183, 540, 205), fill="#abbca4")
    for x in range(10, 540, 85):
        draw.rectangle((x, 324, x + 38, 328), fill="#e9dcbd")
    draw.rectangle((413, 116, 421, 200), fill="#656b71")
    draw.rounded_rectangle((328, 60, 526, 118), radius=6, fill="white", outline="#292f36", width=3)
    draw.text((427, 89), scene.sign, anchor="mm", font=_font(26), fill="#14161a")
    color = COLORS[scene.color]

    if scene.shape == "bus":
        draw.rounded_rectangle((65, 136, 365, 276), radius=20, fill=color, outline="#23313d", width=4)
        for x in range(82, 330, 57):
            draw.rounded_rectangle((x, 153, x + 42, 210), radius=5, fill="#e0e9eb")
        draw.rectangle((307, 220, 350, 269), outline="#23313d", width=3)
    elif scene.shape == "truck":
        draw.rectangle((55, 155, 250, 270), fill=color, outline="#23313d", width=4)
        draw.polygon([(260, 177), (320, 177), (360, 223), (360, 270), (260, 270)], fill=color)
        draw.polygon([(278, 192), (313, 192), (337, 224), (278, 224)], fill="#e0e9eb")
    elif scene.shape == "bicycle":
        draw.line([(110, 270), (179, 194), (219, 270), (110, 270)], fill=color, width=12)
        draw.line([(179, 194), (260, 200), (219, 270), (288, 270), (260, 200), (251, 168),
                   (278, 160)], fill=color, width=11)
        draw.line((156, 180, 191, 180), fill="#222630", width=8)
    else:
        draw.polygon([(80, 280), (91, 166), (117, 166), (127, 280)], fill=color)
        draw.polygon([(297, 280), (308, 166), (334, 166), (344, 280)], fill=color)
        draw.rectangle((78, 192, 345, 245), fill=color, outline="#222630", width=3)
        for x in (110, 170, 230, 290):
            draw.line((x, 242, x + 34, 194), fill="#f0ecde", width=10)

    if scene.shape in {"bus", "truck"}:
        for x in (118, 309):
            draw.ellipse((x - 22, 249, x + 22, 293), fill="#242730")
            draw.ellipse((x - 9, 262, x + 9, 280), fill="#bac1c4")
    elif scene.shape == "bicycle":
        for x in (110, 288):
            draw.ellipse((x - 42, 228, x + 42, 312), outline="#252932", width=6)
    return image


def ocr_frames(images: list[Image.Image], scenes: list[Scene]) -> tuple[list[str], float]:
    reader = default_ocr_backend()
    if reader is None:
        raise RuntimeError("Tesseract or RapidOCR is required for OCR evaluation")

    def extract(pair: tuple[Image.Image, Scene]) -> str:
        image, scene = pair
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=93)
        segments = extract_ocr_segments([Frame(ms=scene.timestamp * 1000, jpeg=buffer.getvalue())], backend=reader)
        return " ".join(segment.text for segment in segments)

    start = time.perf_counter()
    # RapidOCR may own mutable runtimes. Use sequential engine calls for both choices.
    extracted = [extract(pair) for pair in zip(images, scenes, strict=True)]
    return extracted, (time.perf_counter() - start) * 1000


@dataclass
class DenseBranch:
    scenes: list[Scene]
    rows: list[str]
    vectors: np.ndarray
    encode_query: Callable[[list[str]], np.ndarray]
    prefix: str = ""

    def search(self, question: str, *, top_k: int = 12) -> tuple[list[dict], float]:
        start = time.perf_counter()
        query = self.encode_query([self.prefix + question])[0]
        scores = self.vectors @ query
        hits = [
            {"video_id": self.scenes[i].video_id, "t_start": self.scenes[i].timestamp,
             "text": self.rows[i], "score": float(scores[i])}
            for i in np.argsort(-scores, kind="stable")[:top_k]
        ]
        return hits, (time.perf_counter() - start) * 1000


def index_branches(scenes: list[Scene], models: dict, ocr_text: list[str]) -> dict[str, DenseBranch]:
    indexes = {}
    for name in BRANCHES:
        model = models.get(name)
        if model is None:
            continue
        if name == "visual":
            inputs = [render(scene) for scene in scenes]
            vectors = model.images(inputs)
            indexes[name] = DenseBranch(scenes, [""] * len(scenes), vectors, model.texts)
        else:
            text = [scene.transcript for scene in scenes] if name == "text" else ocr_text
            rows = [(scene, content) for scene, content in zip(scenes, text, strict=True) if content]
            if rows:
                branch_scenes, inputs = map(list, zip(*rows))
                vectors = model.encode(inputs, normalize_embeddings=True, show_progress_bar=False)
                def encode_text(queries, encoder=model):
                    return encoder.encode(queries, normalize_embeddings=True, show_progress_bar=False)

                indexes[name] = DenseBranch(branch_scenes, inputs, vectors, encode_text,
                                            prefix="Represent this sentence for searching relevant passages: ")
    return indexes


def _top(hits: list[dict]) -> float:
    return hits[0]["score"] if hits else 0.0


def _calibrate(dev: list[tuple[dict, dict]], branches: dict[str, DenseBranch]) -> dict[str, float]:
    thresholds = {branch: 0.0 for branch in BRANCHES}
    for branch in branches:
        # Cross-modal queries pair visual scene + on-screen sign (no transcript terms),
        # so only visual and ocr branches treat them as positive examples.
        positives = {branch} | ({"cross_modal"} if branch in {"visual", "ocr"} else set())
        # Calibrate on modality-targeted answerable queries and labeled unanswerable ones.
        samples = [
            (_top(result[branch]), q["gt"] is not None)
            for q, result in dev if q["category"] in positives or q["gt"] is None
        ]
        candidates = {1.001, *(score for score, _ in samples if score > 0)}

        def utility(threshold: float) -> tuple[float, float]:
            tp = sum(label and score >= threshold for score, label in samples)
            fp = sum(not label and score >= threshold for score, label in samples)
            fn = sum(label and score < threshold for score, label in samples)
            return 2 * tp / max(1, 2 * tp + fp + fn), threshold

        thresholds[branch] = max(candidates, key=utility)
    return thresholds


def _rerank(question: str, windows: list[dict], model) -> list[dict]:
    indices = []
    pairs = []
    for i, window in enumerate(windows[:12]):
        text = "\n".join(hit["text"] for hit in (window["text"], window["ocr"]) if hit)
        if text:
            indices.append(i)
            pairs.append((question, text))
    if not pairs:
        return windows
    scores = model.predict(pairs, show_progress_bar=False)
    relevance = dict(zip(indices, (1 / (1 + math.exp(-max(-50.0, float(s)))) for s in scores), strict=True))
    max_rrf = max(window["rrf"] for window in windows)
    return [window for i, window in sorted(enumerate(windows),
            key=lambda pair: 0.5 * pair[1]["rrf"] / max_rrf + 0.5 * relevance.get(pair[0], 0.0),
            reverse=True)]


def _timing(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {"p50_ms": float(np.percentile(values, 50)), "p95_ms": float(np.percentile(values, 95))}


def evaluate_config(name: str, selected: tuple[str, ...], queries: list[dict], indexes: dict,
                    thresholds: dict[str, float], reranker) -> dict:
    missing = [branch for branch in selected if branch not in indexes]
    if name.endswith("rerank_gated") and reranker is None:
        missing.append("reranker")
    if missing:
        return {"config": name, "status": "unavailable", "missing": missing}

    first = top3 = top5 = reciprocal = rejected = false_abstentions = 0
    errors: list[dict] = []
    latencies: dict[str, list[float]] = {k: [] for k in (*selected, "fusion", "rerank", "total")}
    with ThreadPoolExecutor(max_workers=len(selected)) as executor:
        for query in queries:
            start = time.perf_counter()
            jobs = {branch: executor.submit(indexes[branch].search, query["q"]) for branch in selected}
            hits = {}
            for branch, future in jobs.items():
                hits[branch], duration = future.result()
                latencies[branch].append(duration)
            t = time.perf_counter()
            windows = _fuse(*(hits.get(branch, []) for branch in BRANCHES))
            accepted = bool(windows) and _gate_ok(
                {f"best_{branch}": _top(hits.get(branch, [])) for branch in BRANCHES},
                **{f"{branch}_threshold": thresholds[branch] if branch in selected else 0
                   for branch in BRANCHES},
            )
            latencies["fusion"].append((time.perf_counter() - t) * 1000)
            if accepted and name.endswith("rerank_gated"):
                t = time.perf_counter()
                windows = _rerank(query["q"], windows, reranker)
                latencies["rerank"].append((time.perf_counter() - t) * 1000)
            latencies["total"].append((time.perf_counter() - start) * 1000)
            gt = query["gt"]
            if gt is None:
                rejected += not accepted
                correct = not accepted
            else:
                false_abstentions += not accepted
                rank = next((i for i, window in enumerate(windows[:5], 1)
                             if window["video_id"] == gt[0] and abs(window["t"] - gt[1]) <= 4), None) if accepted else None
                first += rank == 1
                top3 += rank is not None and rank <= 3
                top5 += rank is not None
                reciprocal += 1 / rank if rank else 0
                correct = rank == 1
            if not correct:
                top = windows[0] if windows and accepted else None
                errors.append({**query, "observed": [top["video_id"], top["t"]] if top else None,
                               "underlying_ocr": (top.get("ocr") or {}).get("text") if top else None})
    answerable = sum(q["gt"] is not None for q in queries)
    return {
        "config": name, "status": "complete", "hit_at_1": first / answerable, "hit_at_3": top3 / answerable,
        "recall_at_5": top5 / answerable, "mrr_at_5": reciprocal / answerable,
        "citation_grounding_at_1": first / answerable, "false_abstention_rate": false_abstentions / answerable,
        "unanswerable_block_rate": rejected / (len(queries) - answerable),
        "latency": {key: _timing(value) for key, value in latencies.items()}, "errors": errors,
    }


# ---------------------------------------------------------------------------
# Hybrid Structured + Relative Temporal Evaluation Slice (Real Qdrant + Neural)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HybridMoment:
    video_id: str
    camera_id: str
    timestamp: int
    entity_ids: tuple[str, ...]
    objects: tuple[str, ...]
    attributes: tuple[str, ...]
    event_tags: tuple[str, ...]
    semantic_caption: str
    transcript: str
    ocr_text: str
    bg_hex: str
    fg_hex: str


def build_hybrid_temporal_fixture() -> tuple[list[HybridMoment], list[dict[str, Any]]]:
    """Multi-camera retail + gate corpus for identity, object/attribute, and before/after queries."""
    moments = [
        # cam_lobby (video_lobby)
        HybridMoment(
            "video_lobby", "cam_lobby", 10, ("person_102",), ("person", "bag"),
            ("red bag",), ("entry",),
            "Person 102 enters the main lobby carrying a bright red bag near the glass door",
            "Welcome to the building lobby please check in at reception",
            "LOBBY ENTRANCE A", "#d8e0e8", "#c8322b",
        ),
        HybridMoment(
            "video_lobby", "cam_lobby", 32, ("person_105",), ("person", "box"),
            ("orange box", "box"), ("delivery",),
            "Courier person 105 carries an orange box across the lobby floor toward reception",
            "Parcel delivery for the third floor operations desk",
            "DELIVERY DESK 03", "#d8e0e8", "#e68131",
        ),
        HybridMoment(
            "video_lobby", "cam_lobby", 58, ("person_108",), ("person", "vest"),
            ("green vest", "vest"), ("inspection",),
            "Security guard wearing a green vest inspects the badge turnstile",
            "Routine security badge sweep completed at north turnstile",
            "SECURITY CHECK", "#d4dce2", "#3b8a4e",
        ),
        HybridMoment(
            "video_lobby", "cam_lobby", 84, ("person_102", "person_105"), ("person", "bag"),
            ("red bag",), ("handoff",),
            "Person 102 hands a small envelope to person 105 beside the elevator bank",
            "Sign the receipt before taking the parcel upstairs",
            "ELEVATOR BANK B", "#d0d8e0", "#c8322b",
        ),
        HybridMoment(
            "video_lobby", "cam_lobby", 108, ("person_102",), ("person", "bag"),
            ("red bag",), ("departure",),
            "Person 102 exits the lobby holding the red bag through the east door",
            "East exit door unlocked for outgoing visitors",
            "EAST EXIT", "#cbd4dc", "#c8322b",
        ),
        # cam_checkout (video_checkout)
        HybridMoment(
            "video_checkout", "cam_checkout", 14, ("person_109",), ("person", "backpack"),
            ("blue backpack", "backpack"), ("entry",),
            "Customer with a blue backpack walks up to checkout lane two",
            "Next customer please step forward to register two",
            "LANE 02 OPEN", "#e2dfd5", "#2464ac",
        ),
        HybridMoment(
            "video_checkout", "cam_checkout", 36, ("person_102",), ("person", "bag"),
            ("red bag",), ("payment",),
            "Person 102 completes a contactless payment at the checkout counter register",
            "Payment approved thank you for tapping your card at the register",
            "PAID 450000 VND", "#e2dfd5", "#c8322b",
        ),
        HybridMoment(
            "video_checkout", "cam_checkout", 52, ("person_102",), ("person", "bag", "receipt"),
            ("red bag", "receipt"), ("handoff",),
            "Cashier hands the paper receipt and packed red bag to person 102 after checkout",
            "Here is your printed receipt and shopping bag",
            "RECEIPT #8841", "#e2dfd5", "#c8322b",
        ),
        HybridMoment(
            "video_checkout", "cam_checkout", 78, ("person_109",), ("person", "backpack"),
            ("blue backpack", "backpack"), ("alarm",),
            "Security alarm light flashes red by the exit gate as a tag triggers the sensor",
            "Alert exit sensor alarm triggered please pause for verification",
            "ALARM SENSOR 04", "#e0d8d2", "#b82424",
        ),
        HybridMoment(
            "video_checkout", "cam_checkout", 94, ("person_108",), ("person", "vest"),
            ("green vest", "vest"), ("inspection",),
            "Security guard in a green vest walks over to inspect the shopping bag and clear the alarm",
            "Alarm cleared false tag deactivated by security staff",
            "ALARM CLEARED", "#dcd8d2", "#3b8a4e",
        ),
        # cam_gate (video_gate)
        HybridMoment(
            "video_gate", "cam_gate", 12, ("person_111",), ("person", "helmet"),
            ("yellow helmet", "helmet"), ("inspection",),
            "Dock worker wearing a yellow helmet checks the loading gate clearance",
            "Loading dock bay one is clear for incoming vehicles",
            "DOCK BAY 01", "#cfdce3", "#f0c432",
        ),
        HybridMoment(
            "video_gate", "cam_gate", 38, ("vehicle_204", "g-000007"), ("car",),
            ("red car",), ("arrival",),
            "A bright red car arrives at the south security barrier gate",
            "Red sedan approaching the south entry barrier",
            "PLATE 30A-123.45", "#c8d6de", "#c8322b",
        ),
        HybridMoment(
            "video_gate", "cam_gate", 60, ("vehicle_204", "g-000007"), ("car", "barrier"),
            ("red car",), ("entry",),
            "The barrier arm rises and the red car drives through into the courtyard",
            "Barrier opened vehicle cleared into zone alpha",
            "ZONE ALPHA ENTRY", "#c4d2da", "#c8322b",
        ),
        HybridMoment(
            "video_gate", "cam_gate", 92, ("vehicle_209",), ("truck",),
            ("blue truck",), ("delivery",),
            "A blue delivery truck backs into loading bay two near the warehouse",
            "Blue freight truck reversing into bay two for unloading",
            "BAY 02 UNLOAD", "#c0ced6", "#2464ac",
        ),
    ]

    queries: list[dict[str, Any]] = [
        # 1. Identity / Entity queries (exact Qdrant entity_ids filter + chronological order)
        {"q": "all appearances of person #102", "category": "identity", "gt": ("video_checkout", 36),
         "valid_gts": [("video_checkout", 36), ("video_lobby", 10), ("video_lobby", 84)]},
        {"q": "show entity person_102 on cam_lobby", "category": "identity", "gt": ("video_lobby", 10),
         "valid_gts": [("video_lobby", 10), ("video_lobby", 84), ("video_lobby", 108)]},
        {"q": "all appearances of person #105", "category": "identity", "gt": ("video_lobby", 32),
         "valid_gts": [("video_lobby", 32), ("video_lobby", 84)]},
        {"q": "all appearances of vehicle #204", "category": "identity", "gt": ("video_gate", 38),
         "valid_gts": [("video_gate", 38), ("video_gate", 60)]},
        {"q": "track G-000007 across cameras", "category": "identity", "gt": ("video_gate", 38),
         "valid_gts": [("video_gate", 38), ("video_gate", 60)]},
        {"q": "show entity person_109 on cam_checkout", "category": "identity", "gt": ("video_checkout", 14),
         "valid_gts": [("video_checkout", 14), ("video_checkout", 78)]},
        # 2. Object/Attribute + Semantic queries (CLIP + Caption + OCR + structured boost)
        {"q": "the person carrying a red bag on cam_lobby", "category": "object_attribute", "gt": ("video_lobby", 10),
         "valid_gts": [("video_lobby", 10), ("video_lobby", 84), ("video_lobby", 108)]},
        {"q": "worker wearing a yellow helmet near the dock", "category": "object_attribute", "gt": ("video_gate", 12),
         "valid_gts": [("video_gate", 12)]},
        {"q": "customer with a blue backpack at checkout", "category": "object_attribute", "gt": ("video_checkout", 14),
         "valid_gts": [("video_checkout", 14), ("video_checkout", 78)]},
        {"q": "person holding an orange box in the lobby", "category": "object_attribute", "gt": ("video_lobby", 32),
         "valid_gts": [("video_lobby", 32)]},
        {"q": "security guard wearing a green vest on cam_lobby", "category": "object_attribute", "gt": ("video_lobby", 58),
         "valid_gts": [("video_lobby", 58)]},
        {"q": "blue truck reversing into loading bay", "category": "object_attribute", "gt": ("video_gate", 92),
         "valid_gts": [("video_gate", 92)]},
        # 3. Event-anchored relative temporal queries (2-stage anchor -> before/after window)
        {"q": "events after the payment", "category": "relative_temporal", "gt": ("video_checkout", 52),
         "valid_gts": [("video_checkout", 52), ("video_checkout", 78)]},
        {"q": "what happened before the red car arrived", "category": "relative_temporal", "gt": ("video_gate", 12),
         "valid_gts": [("video_gate", 12)]},
        {"q": "within 25 seconds after the alarm triggered", "category": "relative_temporal", "gt": ("video_checkout", 94),
         "valid_gts": [("video_checkout", 94)]},
        {"q": "events after the red car arrived", "category": "relative_temporal", "gt": ("video_gate", 60),
         "valid_gts": [("video_gate", 60), ("video_gate", 92)]},
        {"q": "events before the handoff on cam_lobby", "category": "relative_temporal", "gt": ("video_lobby", 58),
         "valid_gts": [("video_lobby", 58), ("video_lobby", 32)]},
        {"q": "person with a receipt after the payment", "category": "relative_temporal", "gt": ("video_checkout", 52),
         "valid_gts": [("video_checkout", 52)]},
    ]
    return moments, queries


def _render_hybrid_moment(m: HybridMoment) -> Image.Image:
    img = Image.new("RGB", (320, 220), m.bg_hex)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 145, 320, 220), fill="#58606c")
    draw.rounded_rectangle((70, 75, 250, 175), radius=12, fill=m.fg_hex, outline="#22262e", width=3)
    draw.rectangle((14, 14, 306, 52), fill="white", outline="#22262e", width=2)
    draw.text((22, 24), m.ocr_text[:28], font=_font(16), fill="#14161a")
    return img


def evaluate_hybrid_temporal_slice(models: dict[str, Any], *, tolerance_s: float = 4.0) -> dict[str, Any]:
    """Evaluate identity, object/attribute, and before/after relative temporal queries on real Qdrant."""
    clip_model = models.get("visual")
    text_model = models.get("text")
    if clip_model is None or text_model is None:
        return {"status": "unavailable", "missing": [k for k in ("visual", "text") if models.get(k) is None]}

    moments, queries = build_hybrid_temporal_fixture()
    images = [_render_hybrid_moment(m) for m in moments]
    img_vecs = clip_model.images(images)
    text_vecs = text_model.encode([m.transcript for m in moments], normalize_embeddings=True, show_progress_bar=False)
    ocr_vecs = text_model.encode([m.ocr_text for m in moments], normalize_embeddings=True, show_progress_bar=False)
    cap_texts = [
        f"{m.semantic_caption} {' '.join(m.objects)} {' '.join(m.attributes)} {' '.join(m.event_tags)}"
        for m in moments
    ]
    cap_vecs = text_model.encode(cap_texts, normalize_embeddings=True, show_progress_bar=False)

    user_id = "eval_hybrid_tenant"
    orig_client = vector_store._client
    orig_quant = vector_store.QDRANT_QUANTIZATION
    orig_img_dim = vector_store.image_dim
    orig_txt_dim = vector_store.text_dim
    orig_embed_text = rag_search.embed_text
    orig_embed_query = rag_search.embed_query
    orig_videos_by_ids = rag_search.db.videos_by_ids
    orig_presign = rag_search.storage.presign_capable
    orig_rerank = rag_config.ENABLE_RERANK

    def _encode_q(q: str) -> np.ndarray:
        return text_model.encode(
            ["Represent this sentence for searching relevant passages: " + q],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]

    def _encode_clip(q: str) -> np.ndarray:
        return clip_model.texts([q])[0]

    def _match_rank(citations: list[dict[str, Any]], valid_gts: list[tuple[str, int]]) -> int | None:
        for rank, c in enumerate(citations[:5], 1):
            t_c = float(c.get("t_start", c.get("ms", 0) / 1000.0))
            if any(c["video_id"] == vid and abs(t_c - ts) <= tolerance_s for vid, ts in valid_gts):
                return rank
        return None

    with closing(QdrantClient(":memory:")) as qclient:
        try:
            vector_store._client = qclient
            vector_store.QDRANT_QUANTIZATION = False
            vector_store.image_dim = lambda: int(img_vecs.shape[1])
            vector_store.text_dim = lambda: int(text_vecs.shape[1])
            rag_search.embed_text = _encode_clip
            rag_search.embed_query = _encode_q
            rag_search.db.videos_by_ids = lambda ids: {
                vid: {"id": vid, "title": vid, "source": "upload", "storage_key": f"{user_id}/{vid}/source.mp4"}
                for vid in ids
            }
            rag_search.storage.presign_capable = lambda: False
            rag_config.ENABLE_RERANK = False

            vector_store.ensure_collection()
            vector_store.ensure_text_collection()
            vector_store.ensure_ocr_collection()
            vector_store.ensure_caption_collection()

            # Group by video_id to upsert cleanly
            by_video: dict[str, list[tuple[int, HybridMoment]]] = {}
            for i, m in enumerate(moments):
                by_video.setdefault(m.video_id, []).append((i, m))

            for vid, items in by_video.items():
                idxs = [i for i, _ in items]
                frame_payloads = [
                    {
                        "user_id": user_id,
                        "video_id": m.video_id,
                        "camera_id": m.camera_id,
                        "ms": m.timestamp * 1000,
                        "idx": local_i,
                        "t_start": float(m.timestamp),
                        "t_end": float(m.timestamp),
                        "entity_ids": list(m.entity_ids),
                        "objects": list(m.objects),
                        "attributes": list(m.attributes),
                        "event_tags": list(m.event_tags),
                        "semantic_caption": m.semantic_caption,
                        "modality": "frame",
                    }
                    for local_i, (_, m) in enumerate(items)
                ]
                vector_store.upsert_frames(user_id, vid, range(len(items)), img_vecs[idxs], frame_payloads)
                vector_store.upsert_chunks(
                    user_id,
                    vid,
                    text_vecs[idxs],
                    [
                        {
                            "user_id": user_id,
                            "video_id": m.video_id,
                            "camera_id": m.camera_id,
                            "ms": m.timestamp * 1000,
                            "t_start": float(m.timestamp),
                            "t_end": float(m.timestamp + 4),
                            "text": m.transcript,
                            "modality": "text",
                        }
                        for _, m in items
                    ],
                )
                vector_store.upsert_ocr(
                    user_id,
                    vid,
                    ocr_vecs[idxs],
                    [
                        {
                            "camera_id": m.camera_id,
                            "ms": m.timestamp * 1000,
                            "t_start": float(m.timestamp),
                            "t_end": float(m.timestamp),
                            "text": m.ocr_text,
                            "ocr_confidence": 0.95,
                        }
                        for _, m in items
                    ],
                )
                vector_store.upsert_captions(
                    user_id,
                    vid,
                    cap_vecs[idxs],
                    [
                        {
                            "idx": local_i,
                            "camera_id": m.camera_id,
                            "ms": m.timestamp * 1000,
                            "t_start": float(m.timestamp),
                            "t_end": float(m.timestamp),
                            "text": cap_texts[global_i],
                            "entity_ids": list(m.entity_ids),
                            "objects": list(m.objects),
                            "attributes": list(m.attributes),
                            "event_tags": list(m.event_tags),
                            "semantic_caption": m.semantic_caption,
                        }
                        for local_i, (global_i, m) in enumerate(items)
                    ],
                )

            def _eval_runner(mode: str) -> dict[str, Any]:
                by_cat: dict[str, list[dict[str, Any]]] = {"identity": [], "object_attribute": [], "relative_temporal": []}
                all_lat: list[float] = []
                for q in queries:
                    t0 = time.perf_counter()
                    if mode == "plain_semantic":
                        scope = dict(top_k=12, video_id=None, video_ids=None, include_samples=False)
                        vh, th, oh, ch = rag_search._run_dense_branches(q["q"], user_id, scope=scope, include_captions=True)
                        fused = _fuse(vh, th, oh, caption_hits=ch)
                        cits = rag_search._format_citations(fused[:6], user_id)
                    else:
                        res = rag_search.retrieve(q["q"], user_id, top_k=6, include_samples=False)
                        cits = res["citations"]
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    all_lat.append(elapsed_ms)
                    rank = _match_rank(cits, q["valid_gts"])
                    grounded = bool(
                        rank == 1 and cits and cits[0].get("clip_url", "").startswith("/api/videos/")
                    )
                    by_cat[q["category"]].append(
                        {
                            "q": q["q"],
                            "hit1": rank == 1,
                            "rec5": rank is not None,
                            "grounded_at_1": grounded,
                            "latency_ms": elapsed_ms,
                            "top_observed": (cits[0]["video_id"], cits[0]["t_start"]) if cits else None,
                        }
                    )

                def _summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
                    n = max(1, len(items))
                    lats = [x["latency_ms"] for x in items]
                    return {
                        "queries": len(items),
                        "hit_at_1": round(sum(x["hit1"] for x in items) / n, 4),
                        "recall_at_5": round(sum(x["rec5"] for x in items) / n, 4),
                        "timestamp_grounding_at_1": round(sum(x["grounded_at_1"] for x in items) / n, 4),
                        "latency": _timing(lats),
                    }

                flat = [row for grp in by_cat.values() for row in grp]
                return {
                    "overall": _summarize(flat),
                    "by_category": {cat: _summarize(rows) for cat, rows in by_cat.items()},
                }

            baseline = _eval_runner("plain_semantic")
            hybrid = _eval_runner("hybrid_temporal")
        finally:
            vector_store._client = orig_client
            vector_store.QDRANT_QUANTIZATION = orig_quant
            vector_store.image_dim = orig_img_dim
            vector_store.text_dim = orig_txt_dim
            rag_search.embed_text = orig_embed_text
            rag_search.embed_query = orig_embed_query
            rag_search.db.videos_by_ids = orig_videos_by_ids
            rag_search.storage.presign_capable = orig_presign
            rag_config.ENABLE_RERANK = orig_rerank

    return {
        "status": "complete",
        "moments_indexed": len(moments),
        "cameras": sorted({m.camera_id for m in moments}),
        "total_queries": len(queries),
        "tolerance_seconds": tolerance_s,
        "plain_semantic_baseline": baseline,
        "hybrid_structured_temporal": hybrid,
    }


def format_report(report: dict) -> str:
    lines = [
        "# Multimodal retrieval evaluation", "",
        f"Run at `{report['timestamp_utc']}` on **{report['hardware']}** using `{report['device']}`.", "",
        "The benchmark renders labeled pixel frames with vehicles, roadside objects and signs. "
        "Timed transcripts are authored text fixtures. On-screen text is extracted from JPEGs by "
        "the configured OCR engine. Video IDs, sign text, transcripts and queries are disjoint between splits. "
        "Thresholds are selected on Dev. Held-out matching allows a four-second timestamp tolerance. "
        "Citation grounding compares the top retrieved moment with the labeled timestamp.", "",
        f"Dev: {report['dev_frames']} frames, {report['dev_queries']} queries. "
        f"Held-out: {report['test_frames']} frames, {report['test_queries']} queries.", "",
        f"Held-out OCR engine `{report['ocr_engine']}` read the labeled sign in "
        f"{report['ocr_sign_matches']}/{report['test_frames']} frames.", "",
        "| Ablation | Hit@1 | Hit@3 | Recall@5 | MRR@5 | Unanswerable block | False abstention | Total p50 / p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["test_ablations"]:
        if row["status"] != "complete":
            lines.append(f"| {row['config']} | Unavailable ({', '.join(row['missing'])}) | — | — | — | — | — | — |")
            continue
        duration = row["latency"]["total"]
        lines.append(f"| {row['config']} | {row['hit_at_1']:.1%} | {row['hit_at_3']:.1%} | "
                     f"{row['recall_at_5']:.1%} | {row['mrr_at_5']:.3f} | {row['unanswerable_block_rate']:.1%} | "
                     f"{row['false_abstention_rate']:.1%} | {duration['p50_ms']:.2f} / {duration['p95_ms']:.2f} |")
    lines += ["", "| Ablation | Timed stage | p50 (ms) | p95 (ms) |", "|---|---|---:|---:|"]
    for row in report["test_ablations"]:
        for stage, duration in row.get("latency", {}).items():
            if duration and stage != "total":
                lines.append(f"| {row['config']} | {stage} | {duration['p50_ms']:.2f} | {duration['p95_ms']:.2f} |")

    ht = report.get("hybrid_temporal_eval")
    if ht and ht.get("status") == "complete":
        lines += [
            "",
            "## Hybrid Structured + Relative Temporal Evaluation Slice",
            "",
            f"Evaluated on in-memory Qdrant across `{len(ht['cameras'])}` cameras "
            f"(`{', '.join(ht['cameras'])}`), `{ht['moments_indexed']}` structured moments, "
            f"and `{ht['total_queries']}` queries (identity, object/attribute, and before/after "
            f"relative temporal) with `±{ht['tolerance_seconds']:.0f}s` timestamp grounding tolerance.",
            "",
            "| Retrieval Mode | Category | Queries | Hit@1 | Recall@5 | Timestamp Grounding@1 | p50 / p95 (ms) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for label, block in (
            ("plain_semantic_baseline", ht["plain_semantic_baseline"]),
            ("hybrid_structured_temporal", ht["hybrid_structured_temporal"]),
        ):
            for cat in ("identity", "object_attribute", "relative_temporal"):
                r = block["by_category"][cat]
                lat = r["latency"]
                lines.append(
                    f"| `{label}` | `{cat}` | {r['queries']} | {r['hit_at_1']:.1%} | "
                    f"{r['recall_at_5']:.1%} | {r['timestamp_grounding_at_1']:.1%} | "
                    f"{lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} |"
                )
            ov = block["overall"]
            lat = ov["latency"]
            lines.append(
                f"| **`{label}`** | **overall** | **{ov['queries']}** | **{ov['hit_at_1']:.1%}** | "
                f"**{ov['recall_at_5']:.1%}** | **{ov['timestamp_grounding_at_1']:.1%}** | "
                f"{lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} |"
            )

    lines += ["", "## Error analysis", ""]
    for name, reason in report["unavailable_models"].items():
        lines.append(f"- {name} checkpoint unavailable ({reason}).")
    for row in report["test_ablations"]:
        for miss in row.get("errors", [])[:3]:
            lines.append(f"- **{row['config']} / {miss['category']}** · {miss['q']} · "
                         f"expected {miss['gt'] or 'abstention'}, observed {miss['observed'] or 'abstention'}.")
    lines += ["", "This exercise tests retrieval against authored labels. Field footage requires evaluation "
              "on independently annotated videos, realistic time intervals and actual ASR transcripts.", ""]
    return "\n".join(lines)


def run_eval(out_dir: Path = OUT_DIR, *, allow_partial: bool = False, clip_model: str = CLIP) -> dict:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from huggingface_hub import snapshot_download

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models: dict = {}
    unavailable = {}
    for key, name in (("visual", clip_model), ("text", BGE), ("reranker", RERANKER)):
        try:
            offline = allow_partial or os.environ.get("HF_HUB_OFFLINE") == "1"
            if key == "visual":
                models[key] = load_clip(name, device=device, local_files_only=offline)
                continue
            constructor = CrossEncoder if key == "reranker" else SentenceTransformer
            source = snapshot_download(name, local_files_only=True) if offline and not Path(name).is_dir() else name
            models[key] = constructor(source, device=device, local_files_only=offline)
        except (OSError, RuntimeError, ValueError) as exc:
            if not allow_partial:
                raise
            unavailable[key] = f"{name}, {type(exc).__name__}"
    models["ocr"] = models.get("text")
    dev_scenes, dev_queries = make_split("dev")
    test_scenes, test_queries = make_split("test")
    assert {scene.video_id for scene in dev_scenes}.isdisjoint(scene.video_id for scene in test_scenes)
    assert {q["q"] for q in dev_queries}.isdisjoint(q["q"] for q in test_queries)
    dev_text, dev_ocr_ms = ocr_frames([render(scene) for scene in dev_scenes], dev_scenes)
    test_text, test_ocr_ms = ocr_frames([render(scene) for scene in test_scenes], test_scenes)
    dev_indexes = index_branches(dev_scenes, models, dev_text)
    test_indexes = index_branches(test_scenes, models, test_text)
    dev_runs = [(query, {branch: index.search(query["q"])[0] for branch, index in dev_indexes.items()})
                for query in dev_queries]
    thresholds = _calibrate(dev_runs, dev_indexes)
    rows = [evaluate_config(name, branches, test_queries, test_indexes, thresholds, models.get("reranker"))
            for name, branches in ABLATIONS.items()]
    if not any(row["status"] == "complete" for row in rows):
        raise RuntimeError("No retrieval ablation completed")
    hybrid_eval = evaluate_hybrid_temporal_slice(models)

    cpuinfo = Path("/proc/cpuinfo")
    cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                if line.startswith("model name")), platform.processor()) if cpuinfo.exists() else platform.processor()
    from video_moment_rag import config
    version = subprocess.check_output(["tesseract", "--version"], text=True).splitlines()[0]
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device, "hardware": torch.cuda.get_device_name(0) if device == "cuda" else cpu,
        "models": {"visual": clip_model, "text_and_ocr": BGE, "reranker": RERANKER},
        "unavailable_models": unavailable, "ocr_engine": f"{config.OCR_ENGINE} ({version} installed)",
        "dev_frames": len(dev_scenes), "test_frames": len(test_scenes), "dev_queries": len(dev_queries),
        "test_queries": len(test_queries), "dev_thresholds": thresholds,
        "ocr_sign_matches": sum(scene.sign in read.upper().replace(" ", "") for scene, read
                                in zip(test_scenes, test_text, strict=True)),
        "dev_ocr_ms": dev_ocr_ms, "test_ocr_ms": test_ocr_ms, "test_ablations": rows,
        "hybrid_temporal_eval": hybrid_eval,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(format_report(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true", help="Report only ablations with locally cached models.")
    parser.add_argument("--clip-model", default=CLIP, help="Pretrained sentence-transformers CLIP model or local path.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    options = parser.parse_args()
    print(format_report(run_eval(options.out_dir, allow_partial=options.allow_partial, clip_model=options.clip_model)))
