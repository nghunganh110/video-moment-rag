# Multimodal retrieval evaluation

Run at `2026-12-23T03:19:43.798516+00:00` on **NVIDIA GeForce RTX 4060 Laptop GPU** using `cuda`.

The benchmark renders labeled pixel frames with vehicles, roadside objects and signs. Timed transcripts are authored text fixtures. On-screen text is extracted from JPEGs by the configured OCR engine. Video IDs, sign text, transcripts and queries are disjoint between splits. Thresholds are selected on Dev. Held-out matching allows a four-second timestamp tolerance. Citation grounding compares the top retrieved moment with the labeled timestamp.

Dev: 12 frames, 44 queries. Held-out: 12 frames, 44 queries.

Held-out OCR engine `auto (tesseract 5.2.0 installed)` read the labeled sign in 10/12 frames.

| Ablation | Hit@1 | Hit@3 | Recall@5 | MRR@5 | Unanswerable block | False abstention | Total p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| visual_only | 40.0% | 47.5% | 50.0% | 0.438 | 100.0% | 25.0% | 2.92 / 3.76 |
| text_only | 25.0% | 25.0% | 25.0% | 0.250 | 100.0% | 75.0% | 4.03 / 4.75 |
| ocr_only | 32.5% | 32.5% | 32.5% | 0.325 | 100.0% | 60.0% | 4.07 / 4.71 |
| 2way_visual_text | 20.0% | 52.5% | 67.5% | 0.391 | 100.0% | 5.0% | 6.78 / 8.42 |
| 3way_rrf_gated | 25.0% | 62.5% | 70.0% | 0.430 | 100.0% | 5.0% | 11.71 / 14.93 |
| 3way_rrf_rerank_gated | 60.0% | 77.5% | 82.5% | 0.686 | 100.0% | 5.0% | 16.43 / 23.95 |

| Ablation | Timed stage | p50 (ms) | p95 (ms) |
|---|---|---:|---:|
| visual_only | visual | 2.68 | 3.55 |
| visual_only | fusion | 0.06 | 0.10 |
| text_only | text | 3.86 | 4.49 |
| text_only | fusion | 0.06 | 0.12 |
| ocr_only | ocr | 3.88 | 4.44 |
| ocr_only | fusion | 0.06 | 0.10 |
| 2way_visual_text | visual | 6.48 | 8.07 |
| 2way_visual_text | text | 6.04 | 7.62 |
| 2way_visual_text | fusion | 0.08 | 0.11 |
| 3way_rrf_gated | visual | 11.19 | 13.20 |
| 3way_rrf_gated | text | 10.45 | 13.32 |
| 3way_rrf_gated | ocr | 10.55 | 13.96 |
| 3way_rrf_gated | fusion | 0.10 | 0.16 |
| 3way_rrf_rerank_gated | visual | 11.07 | 17.44 |
| 3way_rrf_rerank_gated | text | 10.64 | 17.98 |
| 3way_rrf_rerank_gated | ocr | 10.50 | 17.92 |
| 3way_rrf_rerank_gated | fusion | 0.11 | 0.16 |
| 3way_rrf_rerank_gated | rerank | 4.71 | 6.88 |

## Hybrid Structured + Relative Temporal Evaluation Slice

Evaluated on in-memory Qdrant across `3` cameras (`cam_checkout, cam_gate, cam_lobby`), `14` structured moments, and `18` queries (identity, object/attribute, and before/after relative temporal) with `±4s` timestamp grounding tolerance.

| Retrieval Mode | Category | Queries | Hit@1 | Recall@5 | Timestamp Grounding@1 | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|
| `plain_semantic_baseline` | `identity` | 6 | 33.3% | 100.0% | 33.3% | 17.97 / 27.92 |
| `plain_semantic_baseline` | `object_attribute` | 6 | 83.3% | 100.0% | 83.3% | 26.65 / 29.77 |
| `plain_semantic_baseline` | `relative_temporal` | 6 | 33.3% | 66.7% | 33.3% | 25.79 / 27.61 |
| **`plain_semantic_baseline`** | **overall** | **18** | **50.0%** | **88.9%** | **50.0%** | 24.51 / 29.47 |
| `hybrid_structured_temporal` | `identity` | 6 | 100.0% | 100.0% | 100.0% | 0.60 / 2.09 |
| `hybrid_structured_temporal` | `object_attribute` | 6 | 100.0% | 100.0% | 100.0% | 24.52 / 30.16 |
| `hybrid_structured_temporal` | `relative_temporal` | 6 | 100.0% | 100.0% | 100.0% | 26.24 / 76.29 |
| **`hybrid_structured_temporal`** | **overall** | **18** | **100.0%** | **100.0%** | **100.0%** | 23.31 / 40.55 |

## Error analysis

- **visual_only / text** · When is this mentioned in the audio? inspect the elevated pedestrian walkway · expected ['test_clip_0', 20], observed abstention.
- **visual_only / ocr** · Which frame displays the sign GATE-23? · expected ['test_clip_0', 20], observed ['test_clip_2', 68.0].
- **visual_only / text** · When is this mentioned in the audio? tighten the left front wheel bolts · expected ['test_clip_0', 44], observed abstention.
- **text_only / visual** · Find the yellow bus on the road · expected ['test_clip_0', 20], observed abstention.
- **text_only / ocr** · Which frame displays the sign GATE-23? · expected ['test_clip_0', 20], observed abstention.
- **text_only / cross_modal** · Show the yellow bus next to the GATE-23 sign · expected ['test_clip_0', 20], observed abstention.
- **ocr_only / visual** · Find the yellow bus on the road · expected ['test_clip_0', 20], observed abstention.
- **ocr_only / text** · When is this mentioned in the audio? inspect the elevated pedestrian walkway · expected ['test_clip_0', 20], observed abstention.
- **ocr_only / visual** · Find the green bus on the road · expected ['test_clip_0', 44], observed abstention.
- **2way_visual_text / visual** · Find the yellow bus on the road · expected ['test_clip_0', 20], observed ['test_clip_0', 68.0].
- **2way_visual_text / text** · When is this mentioned in the audio? inspect the elevated pedestrian walkway · expected ['test_clip_0', 20], observed ['test_clip_3', 68.0].
- **2way_visual_text / ocr** · Which frame displays the sign GATE-23? · expected ['test_clip_0', 20], observed ['test_clip_2', 68.0].
- **3way_rrf_gated / text** · When is this mentioned in the audio? inspect the elevated pedestrian walkway · expected ['test_clip_0', 20], observed ['test_clip_3', 68.0].
- **3way_rrf_gated / ocr** · Which frame displays the sign GATE-23? · expected ['test_clip_0', 20], observed ['test_clip_3', 44.0].
- **3way_rrf_gated / visual** · Find the green bus on the road · expected ['test_clip_0', 44], observed ['test_clip_0', 68.0].
- **3way_rrf_rerank_gated / visual** · Find the green bus on the road · expected ['test_clip_0', 44], observed ['test_clip_0', 68.0].
- **3way_rrf_rerank_gated / visual** · Find the orange bus on the road · expected ['test_clip_0', 68], observed ['test_clip_0', 20.0].
- **3way_rrf_rerank_gated / visual** · Find the yellow truck on the road · expected ['test_clip_1', 20], observed abstention.

This exercise tests retrieval against authored labels. Field footage requires evaluation on independently annotated videos, realistic time intervals and actual ASR transcripts.
