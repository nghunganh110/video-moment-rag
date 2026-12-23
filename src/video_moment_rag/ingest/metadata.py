"""Structured track/event metadata ingestion & optional VLM frame captioning.

Provides a clean, backward-compatible hook to attach multi-camera tracker exports
(e.g., `traffic-alpr-vision` track/ReID history JSON, person/vehicle tracklets,
object/attribute detections, and event tags) and optional VLM semantic captions
onto sampled video frames before Qdrant indexing.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .. import config, llm, storage
from .frames import Frame

logger = logging.getLogger(__name__)

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")
_WS_RE = re.compile(r"\s+")

_CAPTION_SYSTEM = (
    "You are a concise video frame indexer for multimodal search. "
    "Describe the visible scene, people, vehicles, carried objects, colors/attributes, "
    "and observable events. Return ONLY valid JSON with keys: "
    '{"semantic_caption": string, "objects": [string], "attributes": [string], "event_tags": [string]}.'
)


def normalize_token(value: str) -> str:
    """Normalize a structured metadata token for reliable exact Qdrant filtering."""
    return _WS_RE.sub(" ", str(value or "").strip().lower())


def normalize_entity_id(value: str) -> str:
    """Canonicalize entity/identity identifiers (e.g. 'Person #102' -> 'person_102')."""
    raw = str(value or "").strip().lower()
    if not raw:
        return ""
    raw = re.sub(r"^(?:person|pedestrian|subject)\s*#?\s*(\d+)$", r"person_\1", raw)
    raw = re.sub(r"^(?:vehicle|car|truck|bus)\s*#?\s*(\d+)$", r"vehicle_\1", raw)
    raw = re.sub(r"^(?:entity|track|id)\s*#?\s*(\d+)$", r"entity_\1", raw)
    raw = re.sub(r"\s+", "_", raw)
    return raw


def _unique_clean(items: Any, *, normalizer=normalize_token) -> list[str]:
    if not items:
        return []
    if isinstance(items, str):
        items = [items]
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        norm = normalizer(str(item))
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


@dataclass
class MomentAnnotation:
    """Normalized structured metadata span for a video segment."""

    t_start: float
    t_end: float
    camera_id: str | None = None
    entity_ids: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    attributes: list[str] = field(default_factory=list)
    event_tags: list[str] = field(default_factory=list)
    semantic_caption: str | None = None


def parse_metadata_bundle(raw: dict[str, Any] | list[dict[str, Any]] | None) -> tuple[str | None, list[MomentAnnotation]]:
    """Parse flexible structured track/event JSON into normalized `MomentAnnotation` spans.

    Accepts:
      - `{"camera_id": "cam_1", "moments": [...]}` or `{"camera_id": "cam_1", "events": [...]}`
      - `{"camera_id": "cam_1", "tracks": [...]}` (multi-camera tracker / ReID export)
      - Direct list of moment/track dicts (including `traffic-alpr-vision` `/history` event shape)
    """
    if not raw:
        return None, []

    default_camera: str | None = None
    entries: list[dict[str, Any]] = []
    if isinstance(raw, list):
        entries = [e for e in raw if isinstance(e, dict)]
    elif isinstance(raw, dict):
        if raw.get("camera_id"):
            default_camera = normalize_token(str(raw["camera_id"]))
        for key in ("moments", "events", "tracks", "annotations"):
            val = raw.get(key)
            if isinstance(val, list):
                entries.extend(e for e in val if isinstance(e, dict))

    annotations: list[MomentAnnotation] = []
    for item in entries:
        t_start = item.get("t_start")
        if t_start is None:
            if item.get("ms") is not None:
                t_start = float(item["ms"]) / 1000.0
            elif item.get("t") is not None:
                t_start = float(item["t"])
            elif item.get("timestamp_s") is not None:
                t_start = float(item["timestamp_s"])
            else:
                t_start = 0.0
        else:
            t_start = float(t_start)
        t_end = max(float(item.get("t_end", t_start)), t_start)

        cam = normalize_token(str(item["camera_id"])) if item.get("camera_id") else default_camera

        raw_entities: list[str] = []
        if item.get("entity_ids"):
            raw_entities.extend(item["entity_ids"] if isinstance(item["entity_ids"], list) else [item["entity_ids"]])
        for single_key in ("entity_id", "global_id", "person_id"):
            if item.get(single_key):
                raw_entities.append(str(item[single_key]))
        if not raw_entities and item.get("track_id") is not None:
            prefix = str(item.get("entity_type") or item.get("vehicle_type") or "track").strip().lower()
            raw_entities.append(f"{prefix}_{item['track_id']}")

        raw_objects = list(item.get("objects") or [])
        if item.get("vehicle_type"):
            raw_objects.append(str(item["vehicle_type"]))
        raw_attrs = list(item.get("attributes") or [])
        if item.get("license_plate") and str(item["license_plate"]).lower() not in {"nan", "unknown"}:
            raw_attrs.append(str(item["license_plate"]))
        if item.get("confirmed_plate"):
            raw_attrs.append(str(item["confirmed_plate"]))

        raw_tags = list(item.get("event_tags") or [])
        if item.get("event_tag"):
            raw_tags.append(str(item["event_tag"]))
        if item.get("event"):
            raw_tags.append(str(item["event"]))

        caption = str(item["semantic_caption"]).strip() if item.get("semantic_caption") else None
        if not caption and item.get("caption"):
            caption = str(item["caption"]).strip() or None

        annotations.append(
            MomentAnnotation(
                t_start=t_start,
                t_end=t_end,
                camera_id=cam,
                entity_ids=_unique_clean(raw_entities, normalizer=normalize_entity_id),
                objects=_unique_clean(raw_objects),
                attributes=_unique_clean(raw_attrs),
                event_tags=_unique_clean(raw_tags),
                semantic_caption=caption,
            )
        )
    return default_camera, annotations


def align_metadata_to_frames(
    frames: list[Frame],
    raw_metadata: dict[str, Any] | list[dict[str, Any]] | None,
    *,
    tolerance_s: float = 1.5,
) -> list[dict[str, Any]]:
    """Align structured track/event annotations onto sampled frames by timestamp overlap."""
    default_camera, annotations = parse_metadata_bundle(raw_metadata)
    aligned: list[dict[str, Any]] = []
    for frame in frames:
        t = frame.ms / 1000.0
        camera_id = default_camera
        entities: list[str] = []
        objects: list[str] = []
        attributes: list[str] = []
        event_tags: list[str] = []
        captions: list[str] = []

        for ann in annotations:
            if (ann.t_start - tolerance_s) <= t <= (ann.t_end + tolerance_s):
                if ann.camera_id:
                    camera_id = ann.camera_id
                entities.extend(ann.entity_ids)
                objects.extend(ann.objects)
                attributes.extend(ann.attributes)
                event_tags.extend(ann.event_tags)
                if ann.semantic_caption and ann.semantic_caption not in captions:
                    captions.append(ann.semantic_caption)

        entry: dict[str, Any] = {}
        if camera_id:
            entry["camera_id"] = camera_id
        clean_entities = _unique_clean(entities, normalizer=normalize_entity_id)
        clean_objects = _unique_clean(objects)
        clean_attrs = _unique_clean(attributes)
        clean_tags = _unique_clean(event_tags)
        if clean_entities:
            entry["entity_ids"] = clean_entities
        if clean_objects:
            entry["objects"] = clean_objects
        if clean_attrs:
            entry["attributes"] = clean_attrs
        if clean_tags:
            entry["event_tags"] = clean_tags
        if captions:
            entry["semantic_caption"] = " ".join(captions)
        aligned.append(entry)
    return aligned


def caption_frames_vlm(
    frames: list[Frame],
    cfg: llm.LLMConfig | None,
    *,
    enabled: bool | None = None,
    max_workers: int = 4,
) -> list[dict[str, Any]]:
    """Optional VLM frame captioner behind `ENABLE_VLM_CAPTION` feature flag.

    Fail-safe: returns empty dicts when disabled, unconfigured, or on per-frame error.
    """
    is_enabled = config.ENABLE_VLM_CAPTION if enabled is None else enabled
    if not is_enabled or cfg is None or not frames:
        return [{} for _ in frames]

    def _caption_one(frame: Frame) -> dict[str, Any]:
        try:
            moment = [{"image": frame.jpeg, "timestamp": f"{frame.ms // 1000}s"}]
            raw = llm.answer(_CAPTION_SYSTEM, moment, cfg)
            m = _JSON_OBJ_RE.search(raw or "")
            if not m:
                return {"semantic_caption": raw.strip()} if (raw and raw.strip()) else {}
            parsed = json.loads(m.group(0))
            if not isinstance(parsed, dict):
                return {}
            out: dict[str, Any] = {}
            if parsed.get("semantic_caption"):
                out["semantic_caption"] = str(parsed["semantic_caption"]).strip()
            for key in ("objects", "attributes", "event_tags"):
                cleaned = _unique_clean(parsed.get(key))
                if cleaned:
                    out[key] = cleaned
            return out
        except Exception as exc:  # noqa: BLE001
            logger.warning("vlm_frame_caption_failed", extra={"ms": frame.ms, "error": type(exc).__name__})
            return {}

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(frames)))) as ex:
        return list(ex.map(_caption_one, frames))


def merge_frame_metadata(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """Merge imported structured track metadata with optional VLM-generated metadata."""
    merged: dict[str, Any] = {}
    cam = base.get("camera_id") or extra.get("camera_id")
    if cam:
        merged["camera_id"] = cam
    for key, norm in (
        ("entity_ids", normalize_entity_id),
        ("objects", normalize_token),
        ("attributes", normalize_token),
        ("event_tags", normalize_token),
    ):
        vals = _unique_clean(list(base.get(key) or []) + list(extra.get(key) or []), normalizer=norm)
        if vals:
            merged[key] = vals
    caps = [c for c in (base.get("semantic_caption"), extra.get("semantic_caption")) if c]
    if caps:
        merged["semantic_caption"] = " ".join(dict.fromkeys(caps))
    return merged


def load_stored_metadata(user_id: str, video_id: str) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Load optional structured metadata JSON persisted alongside an uploaded video."""
    try:
        raw = storage.get_bytes(storage.metadata_key(user_id, video_id))
        parsed = json.loads(raw.decode("utf-8"))
        return parsed if isinstance(parsed, (dict, list)) else None
    except Exception:  # noqa: BLE001
        return None
