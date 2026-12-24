"""Qdrant — one shared multi-tenant collection, one point per kept frame.

Multi-tenancy: every point carries user_id; the field has a tenant payload
index and every search / upsert / delete is user_id-filtered. NOT
collection-per-user (collection explosion); a huge tenant can graduate to a
dedicated collection later.

Memory profile (the frame-scale levers, all env flags, default ON):
  QDRANT_ON_DISK        original float vectors live on disk
  QDRANT_QUANTIZATION   int8 copies pinned in RAM (~4x smaller) do the search;
                        queries rescore the top candidates from the originals
  QDRANT_HNSW_ON_DISK   the HNSW graph lives on disk too

Point IDs are uuid5 of "{video_id}:{frame_idx}" — deterministic, so re-runs
overwrite instead of duplicating. Payloads are trimmed to filter/display
fields (user_id, video_id, ms, idx, embed_version); titles and URLs live in
Postgres and are joined at answer time.
"""
from __future__ import annotations

import threading
import uuid
from typing import Any, Iterable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from ..config import (
    CAPTION_COLLECTION,
    DEFAULT_USER_ID,
    QDRANT_API_KEY,
    IMAGE_COLLECTION,
    OCR_COLLECTION,
    QDRANT_HNSW_ON_DISK,
    QDRANT_LOCAL_PATH,
    QDRANT_ON_DISK,
    QDRANT_QUANTIZATION,
    QDRANT_URL,
    TEXT_COLLECTION,
)
from ..providers.embed import image_dim, text_dim
from ..samples import SAMPLE_IDS

_client: QdrantClient | None = None
_client_lock = threading.Lock()


def client() -> QdrantClient:
    global _client
    with _client_lock:
        if _client is None:
            if QDRANT_URL:
                _client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None,
                                       timeout=60)
            else:
                _client = QdrantClient(path=QDRANT_LOCAL_PATH, force_disable_check_same_thread=True)
    return _client


def point_id(video_id: str, frame_idx: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}:{frame_idx}"))


def _missing_collection(exc: Exception, collection: str) -> bool:
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code == 404
    return isinstance(exc, ValueError) and str(exc) == f"Collection {collection} not found"


def _structured_conditions(
    *,
    camera_id: str | None = None,
    entity_ids: list[str] | None = None,
    objects: list[str] | None = None,
    attributes: list[str] | None = None,
    event_tags: list[str] | None = None,
    t_min: float | None = None,
    t_max: float | None = None,
) -> list[qm.FieldCondition]:
    conds: list[qm.FieldCondition] = []
    if camera_id:
        conds.append(qm.FieldCondition(key="camera_id", match=qm.MatchValue(value=camera_id)))
    if entity_ids:
        conds.append(qm.FieldCondition(key="entity_ids", match=qm.MatchAny(any=entity_ids)))
    if objects:
        conds.append(qm.FieldCondition(key="objects", match=qm.MatchAny(any=objects)))
    if attributes:
        conds.append(qm.FieldCondition(key="attributes", match=qm.MatchAny(any=attributes)))
    if event_tags:
        conds.append(qm.FieldCondition(key="event_tags", match=qm.MatchAny(any=event_tags)))
    if t_min is not None or t_max is not None:
        conds.append(qm.FieldCondition(key="t_start", range=qm.Range(gte=t_min, lte=t_max)))
    return conds


def _user_filter(user_id: str, video_id: str | None = None,
                 video_ids: list[str] | None = None,
                 include_samples: bool = False,
                 *,
                 camera_id: str | None = None,
                 entity_ids: list[str] | None = None,
                 objects: list[str] | None = None,
                 attributes: list[str] | None = None,
                 event_tags: list[str] | None = None,
                 t_min: float | None = None,
                 t_max: float | None = None) -> qm.Filter:
    """Tenant scope for a search/delete, optionally widened to the shared samples
    and intersected with structured metadata / temporal range predicates.
    """
    extra = _structured_conditions(
        camera_id=camera_id,
        entity_ids=entity_ids,
        objects=objects,
        attributes=attributes,
        event_tags=event_tags,
        t_min=t_min,
        t_max=t_max,
    )

    def scope() -> list[qm.FieldCondition]:
        if video_id:  # single-video scope (kept for /transcript-style calls)
            return [qm.FieldCondition(key="video_id", match=qm.MatchValue(value=video_id))]
        if video_ids:  # multi-select scope — query only the chosen videos
            return [qm.FieldCondition(key="video_id", match=qm.MatchAny(any=video_ids))]
        return []

    mine = [qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id))] + scope() + extra
    # The default tenant OWNS the samples, so its plain filter already covers them.
    if not include_samples or user_id == DEFAULT_USER_ID:
        return qm.Filter(must=mine)

    shared = sorted(SAMPLE_IDS)
    if video_id:                       # scoped to one video: is it a sample?
        shared = [video_id] if video_id in SAMPLE_IDS else []
    elif video_ids:                    # scoped to a set: keep the samples in it
        chosen = set(video_ids)
        shared = [v for v in shared if v in chosen]
    if not shared:                     # nothing shared in scope — plain tenant filter
        return qm.Filter(must=mine)
    return qm.Filter(should=[
        qm.Filter(must=mine),
        qm.Filter(must=[
            qm.FieldCondition(key="user_id", match=qm.MatchValue(value=DEFAULT_USER_ID)),
            qm.FieldCondition(key="video_id", match=qm.MatchAny(any=shared)),
        ] + extra),
    ])


def _existing_dim(collection: str) -> int | None:
    """Vector size of an existing collection, or None if it can't be read."""
    try:
        params = client().get_collection(collection).config.params.vectors
        return int(getattr(params, "size", 0)) or None
    except Exception:
        return None


def _ensure(collection: str, dim: int) -> None:
    """Create a collection (low-RAM profile) + tenant/video payload indexes.

    If the collection already exists with a DIFFERENT vector size, stop. That
    only happens when someone switched embedding provider or model over an
    existing index, and the two failure modes are both bad: Qdrant rejects the
    upsert mid-ingest, or — worse, if the sizes happen to match — search
    silently compares vectors from two unrelated spaces and returns nonsense.
    """
    c = client()
    if c.collection_exists(collection):
        found = _existing_dim(collection)
        if found and found != dim:
            raise RuntimeError(
                f"Qdrant collection '{collection}' holds {found}-dim vectors but "
                f"the configured embedder produces {dim}. Embeddings must match "
                f"between indexing and querying. Either restore the previous "
                f"provider/model, or re-index this branch: delete the collection "
                f"and re-ingest (python -m video_moment_rag.providers shows what's configured)."
            )
    if not c.collection_exists(collection):
        c.create_collection(
            collection_name=collection,
            vectors_config=qm.VectorParams(
                size=dim,
                distance=qm.Distance.COSINE,
                on_disk=QDRANT_ON_DISK,
            ),
            hnsw_config=qm.HnswConfigDiff(on_disk=QDRANT_HNSW_ON_DISK),
            quantization_config=(
                qm.ScalarQuantization(scalar=qm.ScalarQuantizationConfig(
                    type=qm.ScalarType.INT8, always_ram=True))
                if QDRANT_QUANTIZATION else None
            ),
        )
    # Tenant index on user_id: co-locates a tenant's points so per-user
    # searches touch a small slice of the index. video_id for delete/filter.
    try:
        c.create_payload_index(
            collection_name=collection, field_name="user_id",
            field_schema=qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD,
                                               is_tenant=True))
    except Exception:  # older server without is_tenant, or index already exists
        try:
            c.create_payload_index(collection_name=collection, field_name="user_id",
                                   field_schema=qm.PayloadSchemaType.KEYWORD)
        except Exception:
            pass
    for field_name in ("video_id", "camera_id", "entity_ids", "objects", "attributes", "event_tags"):
        try:
            c.create_payload_index(collection_name=collection, field_name=field_name,
                                   field_schema=qm.PayloadSchemaType.KEYWORD)
        except Exception:
            pass
    try:
        c.create_payload_index(collection_name=collection, field_name="t_start",
                               field_schema=qm.PayloadSchemaType.FLOAT)
    except Exception:
        pass


def ensure_collection() -> None:
    """Visual (frame) collection — dimension comes from IMAGE_EMBED_PROVIDER."""
    _ensure(IMAGE_COLLECTION, image_dim())


def ensure_text_collection() -> None:
    """Transcript collection — dimension comes from TEXT_EMBED_PROVIDER."""
    _ensure(TEXT_COLLECTION, text_dim())


def ensure_ocr_collection() -> None:
    _ensure(OCR_COLLECTION, text_dim())


def ensure_caption_collection() -> None:
    """Semantic VLM/metadata caption collection — dimension comes from TEXT_EMBED_PROVIDER."""
    _ensure(CAPTION_COLLECTION, text_dim())


def upsert_captions(user_id: str, video_id: str, vectors: np.ndarray,
                    payloads: list[dict[str, Any]]) -> None:
    """Upsert semantic moment captions (VLM or structured event captions) into CAPTION_COLLECTION."""
    points = [
        qm.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user_id}:{video_id}:caption:{i}")),
            vector=vec.tolist(),
            payload={**payload, "user_id": user_id, "video_id": video_id, "modality": "caption"},
        )
        for i, (vec, payload) in enumerate(zip(vectors, payloads, strict=True))
    ]
    if points:
        client().upsert(collection_name=CAPTION_COLLECTION, points=points, wait=True)


def upsert_ocr(user_id: str, video_id: str, vectors: np.ndarray,
               payloads: list[dict[str, Any]]) -> None:
    points = [
        qm.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user_id}:{video_id}:ocr:{i}")),
            vector=vec.tolist(),
            payload={**payload, "user_id": user_id, "video_id": video_id, "modality": "ocr"},
        )
        for i, (vec, payload) in enumerate(zip(vectors, payloads, strict=True))
    ]
    if points:
        client().upsert(collection_name=OCR_COLLECTION, points=points, wait=True)


def upsert_frames(user_id: str, video_id: str, ids: Iterable[int],
                  vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
    points = [
        qm.PointStruct(id=point_id(video_id, idx), vector=vec.tolist(), payload=payload)
        for idx, vec, payload in zip(ids, vectors, payloads)
    ]
    if points:
        client().upsert(collection_name=IMAGE_COLLECTION, points=points, wait=True)


def search(vector: np.ndarray, user_id: str, *, top_k: int,
           video_id: str | None = None,
           video_ids: list[str] | None = None,
           include_samples: bool = False,
           camera_id: str | None = None,
           entity_ids: list[str] | None = None,
           objects: list[str] | None = None,
           attributes: list[str] | None = None,
           event_tags: list[str] | None = None,
           t_min: float | None = None,
           t_max: float | None = None) -> list[dict[str, Any]]:
    try:
        hits = client().query_points(
            collection_name=IMAGE_COLLECTION,
            query=vector.tolist(),
            limit=top_k,
            query_filter=_user_filter(
                user_id, video_id, video_ids, include_samples,
                camera_id=camera_id, entity_ids=entity_ids, objects=objects,
                attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
            ),
            with_payload=True,
            search_params=qm.SearchParams(
                # Quantized search is lossy; rescore re-reads the full-precision
                # vectors from disk for the top candidates.
                quantization=qm.QuantizationSearchParams(rescore=True)
                if QDRANT_QUANTIZATION else None,
            ),
        ).points
    except Exception as exc:
        # Empty deployment (collection not created yet) is a "no results"
        # situation, not a 500 — the UI shows "no moments found".
        if _missing_collection(exc, IMAGE_COLLECTION):
            return []
        raise
    return [{"score": float(h.score), **(h.payload or {})} for h in hits]


# ── Transcript (text), OCR, and Semantic Caption branches ────────────────────

def upsert_chunks(user_id: str, video_id: str, vectors: np.ndarray,
                  payloads: list[dict[str, Any]]) -> None:
    """Transcript chunks into the text collection. IDs are uuid5 of
    '<video_id>:text:<i>' so re-runs overwrite, and never collide with frame ids."""
    points = [
        qm.PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_id}:text:{i}")),
                       vector=vec.tolist(), payload=payload)
        for i, (vec, payload) in enumerate(zip(vectors, payloads))
    ]
    if points:
        client().upsert(collection_name=TEXT_COLLECTION, points=points, wait=True)


def search_text(vector: np.ndarray, user_id: str, *, top_k: int,
                video_id: str | None = None,
                video_ids: list[str] | None = None,
                include_samples: bool = False,
                camera_id: str | None = None,
                entity_ids: list[str] | None = None,
                objects: list[str] | None = None,
                attributes: list[str] | None = None,
                event_tags: list[str] | None = None,
                t_min: float | None = None,
                t_max: float | None = None) -> list[dict[str, Any]]:
    return _search_language(
        TEXT_COLLECTION, vector, user_id, top_k=top_k, video_id=video_id,
        video_ids=video_ids, include_samples=include_samples,
        camera_id=camera_id, entity_ids=entity_ids, objects=objects,
        attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
    )


def search_ocr(vector: np.ndarray, user_id: str, *, top_k: int,
               video_id: str | None = None, video_ids: list[str] | None = None,
               include_samples: bool = False,
               camera_id: str | None = None,
               entity_ids: list[str] | None = None,
               objects: list[str] | None = None,
               attributes: list[str] | None = None,
               event_tags: list[str] | None = None,
               t_min: float | None = None,
               t_max: float | None = None) -> list[dict[str, Any]]:
    return _search_language(
        OCR_COLLECTION, vector, user_id, top_k=top_k, video_id=video_id,
        video_ids=video_ids, include_samples=include_samples,
        camera_id=camera_id, entity_ids=entity_ids, objects=objects,
        attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
    )


def search_captions(vector: np.ndarray, user_id: str, *, top_k: int,
                    video_id: str | None = None, video_ids: list[str] | None = None,
                    include_samples: bool = False,
                    camera_id: str | None = None,
                    entity_ids: list[str] | None = None,
                    objects: list[str] | None = None,
                    attributes: list[str] | None = None,
                    event_tags: list[str] | None = None,
                    t_min: float | None = None,
                    t_max: float | None = None) -> list[dict[str, Any]]:
    return _search_language(
        CAPTION_COLLECTION, vector, user_id, top_k=top_k, video_id=video_id,
        video_ids=video_ids, include_samples=include_samples,
        camera_id=camera_id, entity_ids=entity_ids, objects=objects,
        attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
    )


def _search_language(collection: str, vector: np.ndarray, user_id: str, *, top_k: int,
                     video_id: str | None, video_ids: list[str] | None,
                     include_samples: bool,
                     camera_id: str | None = None,
                     entity_ids: list[str] | None = None,
                     objects: list[str] | None = None,
                     attributes: list[str] | None = None,
                     event_tags: list[str] | None = None,
                     t_min: float | None = None,
                     t_max: float | None = None) -> list[dict[str, Any]]:
    try:
        hits = client().query_points(
            collection_name=collection,
            query=vector.tolist(),
            limit=top_k,
            query_filter=_user_filter(
                user_id, video_id, video_ids, include_samples,
                camera_id=camera_id, entity_ids=entity_ids, objects=objects,
                attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
            ),
            with_payload=True,
            search_params=qm.SearchParams(
                quantization=qm.QuantizationSearchParams(rescore=True)
                if QDRANT_QUANTIZATION else None,
            ),
        ).points
    except Exception as exc:
        if _missing_collection(exc, collection):
            return []
        raise
    return [{"score": float(h.score), **(h.payload or {})} for h in hits]


def scroll_moments(
    user_id: str,
    *,
    collection: str = IMAGE_COLLECTION,
    video_id: str | None = None,
    video_ids: list[str] | None = None,
    include_samples: bool = False,
    camera_id: str | None = None,
    entity_ids: list[str] | None = None,
    objects: list[str] | None = None,
    attributes: list[str] | None = None,
    event_tags: list[str] | None = None,
    t_min: float | None = None,
    t_max: float | None = None,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Exact payload-filtered scroll returning moments ordered chronologically."""
    try:
        points, _ = client().scroll(
            collection_name=collection,
            scroll_filter=_user_filter(
                user_id, video_id, video_ids, include_samples,
                camera_id=camera_id, entity_ids=entity_ids, objects=objects,
                attributes=attributes, event_tags=event_tags, t_min=t_min, t_max=t_max,
            ),
            with_payload=True,
            with_vectors=False,
            limit=limit,
        )
    except Exception as exc:
        if _missing_collection(exc, collection):
            return []
        raise
    out = [{"score": 1.0, **(p.payload or {})} for p in points if p.payload]
    out.sort(key=lambda item: (str(item.get("video_id", "")), float(item.get("t_start", item.get("ms", 0) / 1000.0))))
    return out


def set_frame_metadata(user_id: str, video_id: str, idx: int, metadata: dict[str, Any]) -> None:
    """Attach structured metadata fields onto an already-indexed frame point."""
    if not metadata:
        return
    client().set_payload(
        collection_name=IMAGE_COLLECTION,
        payload=metadata,
        points=[point_id(video_id, idx)],
        wait=True,
    )


def fetch_chunks(user_id: str, video_id: str) -> list[dict[str, Any]]:
    """Every transcript chunk for a video, sorted by time — `[{text, t_start,
    t_end}]`. Used to backfill the durable GCP transcript copy for videos indexed
    before transcript-to-storage existed (no YouTube re-fetch needed)."""
    try:
        points, _ = client().scroll(
            collection_name=TEXT_COLLECTION,
            scroll_filter=qm.Filter(must=[
                qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)),
                qm.FieldCondition(key="video_id", match=qm.MatchValue(value=video_id)),
            ]),
            with_payload=True, with_vectors=False, limit=10000,
        )
    except Exception:
        return []
    out = [{"text": p.payload.get("text", ""),
            "t_start": float(p.payload.get("t_start", 0.0)),
            "t_end": float(p.payload.get("t_end", 0.0)),
            # who said it (diarization), when present — lets the synced transcript
            # panel show speakers and keeps it in the durable transcript copy.
            **({"speaker": p.payload["speaker"]} if p.payload.get("speaker") else {})}
           for p in points if p.payload and p.payload.get("text")]
    out.sort(key=lambda c: c["t_start"])
    return out


def frame_times(user_id: str, video_id: str) -> list[tuple[int, int]]:
    """Return the indices and timestamps of stored frames for citation previews."""
    try:
        points, _ = client().scroll(
            collection_name=IMAGE_COLLECTION,
            scroll_filter=qm.Filter(must=[
                qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id)),
                qm.FieldCondition(key="video_id", match=qm.MatchValue(value=video_id)),
            ]),
            with_payload=["idx", "ms"], with_vectors=False, limit=10000,
        )
    except Exception:
        return []
    out = []
    for p in points:
        pay = p.payload or {}
        if "idx" in pay:
            out.append((int(pay["idx"]), int(pay.get("ms", 0))))
    return out


def delete_video(user_id: str, video_id: str) -> None:
    """Purge a video from all modality collections."""
    sel = qm.FilterSelector(filter=_user_filter(user_id, video_id))
    for coll in (IMAGE_COLLECTION, TEXT_COLLECTION, OCR_COLLECTION, CAPTION_COLLECTION):
        try:
            client().delete(collection_name=coll, points_selector=sel, wait=True)
        except Exception:
            pass  # optional collection may not exist if branch is disabled


def collection_ready() -> bool:
    try:
        return client().collection_exists(IMAGE_COLLECTION)
    except Exception:
        return False
