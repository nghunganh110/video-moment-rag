# video-moment-rag

Hybrid Multimodal Video-RAG combining **CLIP visual frames**, **ASR/captions transcript**,
**on-screen OCR**, **VLM semantic captions**, **structured entity/object/event metadata**,
and **2-stage relative temporal retrieval** with timestamped playable video clip grounding.

```mermaid
flowchart LR
    input[Video upload / URL + optional track/event JSON] --> worker[Prefect ingestion]
    worker --> frames[Sampled video frames]
    worker --> captions[Captions or ASR]
    worker --> meta[Track/event aligner + optional VLM captioner]
    frames --> clip[CLIP image embeddings]
    frames --> ocr[Tesseract or RapidOCR spans]
    clip --> qv[(Qdrant visual + structured payloads)]
    captions --> qt[(Qdrant transcript)]
    ocr --> qo[(Qdrant OCR)]
    meta --> qv
    meta --> qc[(Qdrant semantic captions)]
    user[Question] --> parse[Structured & Temporal Query Parser]
    parse -->|Entity / Identity| qv
    parse -->|Object/Attribute + Semantic| fuse[Hybrid RRF + Metadata Boost + Rerank]
    parse -->|Before/After Anchor| stage2[2-Stage Anchor -> Temporal Window]
    qv --> fuse
    qt --> fuse
    qo --> fuse
    qc --> fuse
    stage2 --> gate[Confidence gate & citations]
    fuse --> gate
    gate --> clipapi[GET /api/videos/id/clip cached ffmpeg MP4]
    gate --> answer[Cited answer + timestamps + clip_url]
```

## Quickstart

Copy [.env.local.example](.env.local.example) to `.env` and configure the
Prefect endpoint. The Compose stack includes local Postgres, Qdrant, object
storage, and the CLIP service when using that example.

```bash
docker compose up --build
```

Open the workspace at `http://localhost:8000/app`.

### Hybrid Metadata, Temporal Queries & Clip Grounding

1. **Attach Structured Track / Event Metadata (e.g., from a multi-camera tracker):**
   Pass optional `camera_id` / `metadata` on `POST /api/videos` or enrich an indexed video directly via `PUT /api/videos/{video_id}/metadata`:
   ```bash
   curl -X PUT http://localhost:8000/api/videos/up_cam1/metadata \
     -H "Content-Type: application/json" \
     -d '{
       "camera_id": "cam_lobby",
       "tracks": [
         {"entity_id": "person_102", "t_start": 10.0, "t_end": 14.0,
          "objects": ["bag"], "attributes": ["red bag"], "event_tags": ["entry"],
          "semantic_caption": "Person 102 enters lobby carrying a red bag"},
         {"entity_id": "person_102", "t_start": 36.0, "t_end": 40.0,
          "event_tags": ["payment"], "semantic_caption": "Person 102 completes payment at register"}
       ]
     }'
   ```
   Set `ENABLE_VLM_CAPTION=true` to also generate VLM frame captions/attributes/tags automatically during ingestion (off by default).

2. **Query Patterns Supported by `POST /api/ask`:**
   - **Entity / Identity queries** (`"all appearances of person #102"`, `"track G-000007 across cameras"`): exact Qdrant `entity_ids` payload filtering returning chronologically ordered intervals across videos/cameras.
   - **Object / Attribute + Semantic queries** (`"the person carrying a red bag"`): hybrid CLIP + VLM caption + transcript + OCR RRF fusion with structured attribute/object boosts.
   - **Event-anchored Relative Temporal queries** (`"events after the payment"`, `"what happened before the red car arrived"`, `"within 25 seconds after the alarm triggered"`): 2-stage retrieval that locates anchor timestamp(s) `t_anchor`, then filters and ranks moments within the relative temporal window (`TEMPORAL_WINDOW_S`, default `60s`).

3. **Supporting Video Clip Grounding (`GET /api/videos/{video_id}/clip`):**
   Every retrieved citation includes a grounded `clip_url` (`/api/videos/{video_id}/clip?start=<sec>&end=<sec>`). The endpoint enforces tenant/JWT ownership, validates finite bounds (`0 <= start < end`), caps maximum clip length (`MAX_CLIP_DURATION_S`, default `30s`), and extracts playable MP4 clips via `ffmpeg` with on-disk / object-storage caching (`X-Clip-Cache: HIT|MISS`).

   ```bash
   curl -H "Authorization: Bearer $TOKEN" \
     "http://localhost:8000/api/videos/up_cam1/clip?start=33.0&end=43.0" -o evidence.mp4
   ```

   **Example Grounded `POST /api/ask` Citation Payload:**
   ```json
   {
     "answer": "Person #102 appears entering the lobby with a red bag [1] and later completes payment at the checkout counter [2].",
     "citations": [
       {
         "n": 1,
         "video_id": "up_cam1",
         "timestamp": "00:10",
         "t_start": 10.0,
         "t_end": 14.0,
         "clip_url": "/api/videos/up_cam1/clip?start=8.00&end=16.00",
         "camera_id": "cam_lobby",
         "entity_ids": ["person_102"],
         "objects": ["bag"],
         "attributes": ["red bag"],
         "event_tags": ["entry"],
         "modalities": ["visual", "caption"]
       }
     ]
   }
   ```

   **Cross-Repo Multi-Camera Integration (`traffic-alpr-vision` -> `video-moment-rag`):**
   `ingest/metadata.py` natively accepts `traffic-alpr-vision`'s `/history` track/ReID JSON (`global_id`, `track_id`, `vehicle_type`, `confirmed_plate`, `camera_id`), so edge multi-camera tracker outputs can be indexed directly for cross-camera semantic & temporal search:
   ```bash
   curl -s 'http://localhost:7862/history?camera_id=cam_north' \
     | curl -X PUT http://localhost:8000/api/videos/up_cam_north/metadata \
         -H "Content-Type: application/json" -d @-
   ```

4. **Security, Agentic Streaming & Observability:**
   - Set `AUTH_MODE=jwt`, `JWT_SECRET`, and `ADMIN_TOKEN` for multi-tenant Bearer JWT isolation across search, metadata import, media, and clip extraction.
   - Send `"agentic": true` to `POST /api/ask` (with `Accept: text/event-stream` or `POST /api/ask_stream`) for staged SSE updates.
   - Prometheus scrapes `GET /metrics`; responses include `X-Request-ID`.

## Held-Out Retrieval & Hybrid/Temporal Evaluation

![video-moment-rag Retrieval Evaluation](eval/results/retrieval_eval.png)

Measured locally on **NVIDIA GeForce RTX 4060 Laptop GPU** (`cuda`) with `clip-ViT-B-32`, `BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, `tesseract 5.2.0`, and in-memory Qdrant.

### 1. Three-Branch Modality Ablation (44 Held-Out Queries, ±4s Tolerance)

Tesseract read the labeled on-screen sign in 10 of 12 rendered frames. All configurations blocked **100.0%** of held-out unanswerable queries.

| Ablation | Hit@1 | Recall@5 | Unanswerable block | False abstention | Retrieval p50 / p95 |
|---|---:|---:|---:|---:|---:|
| `visual_only` | 40.0% | 50.0% | 100.0% | 25.0% | 2.92 / 3.76 ms |
| `text_only` | 25.0% | 25.0% | 100.0% | 75.0% | 4.03 / 4.75 ms |
| `ocr_only` | 32.5% | 32.5% | 100.0% | 60.0% | 4.07 / 4.71 ms |
| `2way_visual_text` | 20.0% | 67.5% | 100.0% | 5.0% | 6.78 / 8.42 ms |
| `3way_rrf_gated` | 25.0% | 70.0% | 100.0% | 5.0% | 11.71 / 14.93 ms |
| `3way_rrf_rerank_gated` | **60.0%** | **82.5%** | **100.0%** | **5.0%** | 16.43 / 23.95 ms |

### 2. Hybrid Structured + Relative Temporal Slice (18 Queries, 3 Cameras, ±4s Grounding Tolerance)

Compares plain dense semantic retrieval (`plain_semantic_baseline`) against structured entity filtering, attribute-boosted hybrid RRF, and 2-stage anchor-based temporal retrieval (`hybrid_structured_temporal`) on the exact same Qdrant index and neural embeddings:

| Retrieval Mode | Category | Queries | Hit@1 | Recall@5 | Timestamp Grounding@1 | Retrieval p50 / p95 |
|---|---|---:|---:|---:|---:|---:|
| `plain_semantic_baseline` | `identity` | 6 | 33.3% | 100.0% | 33.3% | 17.97 / 27.92 ms |
| `plain_semantic_baseline` | `object_attribute` | 6 | 83.3% | 100.0% | 83.3% | 26.65 / 29.77 ms |
| `plain_semantic_baseline` | `relative_temporal` | 6 | 33.3% | 66.7% | 33.3% | 25.79 / 27.61 ms |
| **`plain_semantic_baseline`** | **overall** | **18** | **50.0%** | **88.9%** | **50.0%** | 24.51 / 29.47 ms |
| `hybrid_structured_temporal` | `identity` | 6 | **100.0%** | **100.0%** | **100.0%** | **0.60 / 2.09 ms** |
| `hybrid_structured_temporal` | `object_attribute` | 6 | **100.0%** | **100.0%** | **100.0%** | 24.52 / 30.16 ms |
| `hybrid_structured_temporal` | `relative_temporal` | 6 | **100.0%** | **100.0%** | **100.0%** | 26.24 / 76.29 ms |
| **`hybrid_structured_temporal`** | **overall** | **18** | **100.0%** | **100.0%** | **100.0%** | 23.31 / 40.55 ms |

Reproduce all tests and evaluations locally:

```bash
PYTHONPATH=src python -m pytest -v
PYTHONPATH=src python eval/eval_rag.py
```

Use `--allow-partial` for an offline run limited to locally cached checkpoints. Full stage timings and error analysis are in [eval/results/report.md](eval/results/report.md).

## Known Limitations & Future Work

- **Controlled Evaluation Corpora:** Both the 3-way ablation (rendered road scenes + authored transcripts) and the 3-camera hybrid/temporal slice (14 structured moments, 18 queries) validate retrieval mechanics and grounding behavior on controlled data. Real-world accuracy requires independently annotated multi-camera footage, noisy ASR, and imperfect upstream tracker IDs.
- **Deterministic Structured Query Parsing:** `parse_structured_query` uses fast regex/keyword rules (<1 ms, zero LLM cost) for entity IDs, camera scopes, color+object attributes, and `before`/`after` temporal anchors. Free-form paraphrases or multi-hop temporal chains across unsynchronized camera clocks will still benefit from an LLM-assisted structured query planner.
- **Upstream Structured Metadata Quality:** Identity and attribute filtering rely on either imported tracker/detector metadata (`PUT /api/videos/{id}/metadata`) or opt-in VLM captioning (`ENABLE_VLM_CAPTION=true`). Missing or noisy tracker IDs/captions degrade structured recall back toward dense visual/transcript similarity.
- **Clip Extraction Scope:** `GET /api/videos/{id}/clip` operates on stored uploaded videos; YouTube-linked videos without a locally retained source file return `404` and fall back to timestamped `deeplink` URLs.
- **OCR Sampling Granularity:** OCR runs on sampled frames only, so brief on-screen text or small signage can be missed between sample intervals.
