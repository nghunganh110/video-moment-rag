# video-moment-rag

Video search and cited answers over what appears on screen, what was said, and
what text is visible in each video. The API, worker and browser UI run on the
same retrieval contract.

```mermaid
flowchart LR
    input[Video upload or URL] --> worker[Prefect ingestion]
    worker --> frames[Sampled video frames]
    worker --> captions[Captions or ASR]
    frames --> clip[CLIP image embeddings]
    frames --> ocr[Tesseract or RapidOCR spans]
    clip --> qv[(Qdrant visual)]
    captions --> qt[(Qdrant transcript)]
    ocr --> qo[(Qdrant OCR)]
    qv --> fuse[Parallel retrieval and temporal RRF]
    qt --> fuse
    qo --> fuse
    user[Question] --> agent[Optional query refinement]
    agent --> fuse
    fuse --> gate[Confidence gate and reranking]
    gate --> citations[Timestamped answer and evidence]
```

## Quickstart

Copy [.env.local.example](.env.local.example) to `.env` and configure the
Prefect endpoint. The Compose stack includes local Postgres, Qdrant, object
storage and the CLIP service when using that example.

```bash
docker compose up --build
```

Open the workspace at `http://localhost:8000/app`. When `ENABLE_OCR=true`,
the worker extracts timed text from sampled frames, embeds it with the text
encoder, and upserts it into `OCR_COLLECTION` (default `moments_ocr`).
Re-ingest existing videos to populate their OCR points. In the UI, moment
cards show **Visual**, **Transcript**, and **OCR** badges with matching OCR
excerpts when available.

Set `AUTH_MODE=jwt`, `JWT_SECRET`, and `ADMIN_TOKEN` for multi-tenant access.
An administrator issues a workspace token with `POST /api/auth/token` using
`X-Admin-Token`. Enter the issued token on `/signin`. Browser API calls send
`Authorization: Bearer <token>`. JWT mode also validates tenant ownership
for local media requests. Use HTTPS for deployments that enable JWT.

Send `"agentic": true` to `POST /api/ask` to use the refinement flow, or set
`ENABLE_AGENTIC_QUERY=true` for the deployment. Add
`Accept: text/event-stream` or use `POST /api/ask_stream` to receive
`planning`, `retrieving`, `verifying`, and `answering` events. The
response preserves ranked citations with moment timestamps and modality tags.

Prometheus scrapes `GET /metrics` for request counts, route latency and
retrieval duration and errors by branch. API responses include
`X-Request-ID` for correlation with structured logs.

## Held-out retrieval evaluation

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** (`cuda`). The held-out split has 44 queries. Tesseract read the labeled sign in 10 of 12 rendered frames.

| Ablation | Hit@1 | Recall@5 | Unanswerable block | False abstention | Retrieval p50 / p95 |
|---|---:|---:|---:|---:|---:|
| `visual_only` | 40.0% | 50.0% | 100.0% | 25.0% | 3.04 / 3.66 ms |
| `text_only` | 25.0% | 25.0% | 100.0% | 75.0% | 4.29 / 5.79 ms |
| `ocr_only` | 32.5% | 32.5% | 100.0% | 60.0% | 4.51 / 7.11 ms |
| `2way_visual_text` | 20.0% | 67.5% | 100.0% | 5.0% | 6.80 / 11.35 ms |
| `3way_rrf_gated` | 25.0% | 70.0% | 100.0% | 5.0% | 12.79 / 17.86 ms |
| `3way_rrf_rerank_gated` | **60.0%** | **82.5%** | **100.0%** | **5.0%** | 16.66 / 23.42 ms |

All configurations blocked **100.0%** of held-out unanswerable queries after calibrating each branch strictly on its modality-relevant dev positives.

Reproduce the full evaluation with a pretrained CLIP checkpoint, BGE,
the cross-encoder, and Tesseract or RapidOCR installed.

```bash
PYTHONPATH=src python -m pytest
PYTHONPATH=src python eval/eval_rag.py
```

Use `--allow-partial` for an offline report limited to cached checkpoints.
Full timings, unavailable configurations, and example misses are in the
[evaluation report](eval/results/report.md).

## Known Limitations & Future Work

- Rendered road scenes and authored transcripts exercise split isolation and
  retrieval behavior. Independent camera videos and real ASR transcripts are
  needed for field accuracy measurements.
- OCR only sees sampled frames. Short-lived signs or small lettering can be
  missed, and repeated signs can land in the same temporal window.
- The query planner uses bounded rules and one rewrite per weak sub-query.
  Complex temporal joins across cameras need stronger event identity and
  explicit relationships between clips.
