# Multimodal retrieval evaluation

Run at `2026-12-22T13:53:13.510691+00:00` on **NVIDIA GeForce RTX 4060 Laptop GPU** using `cuda`.

The benchmark renders labeled pixel frames with vehicles, roadside objects and signs. Timed transcripts are authored text fixtures. On-screen text is extracted from JPEGs by the configured OCR engine. Video IDs, sign text, transcripts and queries are disjoint between splits. Thresholds are selected on Dev. Held-out matching allows a four-second timestamp tolerance. Citation grounding compares the top retrieved moment with the labeled timestamp.

Dev: 12 frames, 44 queries. Held-out: 12 frames, 44 queries.

Held-out OCR engine `auto (tesseract 5.2.0 installed)` read the labeled sign in 10/12 frames.

| Ablation | Hit@1 | Hit@3 | Recall@5 | MRR@5 | Unanswerable block | False abstention | Total p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| visual_only | 40.0% | 47.5% | 50.0% | 0.438 | 100.0% | 25.0% | 3.04 / 3.66 |
| text_only | 25.0% | 25.0% | 25.0% | 0.250 | 100.0% | 75.0% | 4.29 / 5.79 |
| ocr_only | 32.5% | 32.5% | 32.5% | 0.325 | 100.0% | 60.0% | 4.51 / 7.11 |
| 2way_visual_text | 20.0% | 52.5% | 67.5% | 0.391 | 100.0% | 5.0% | 6.80 / 11.35 |
| 3way_rrf_gated | 25.0% | 62.5% | 70.0% | 0.430 | 100.0% | 5.0% | 12.79 / 17.86 |
| 3way_rrf_rerank_gated | 60.0% | 77.5% | 82.5% | 0.686 | 100.0% | 5.0% | 16.66 / 23.42 |

| Ablation | Timed stage | p50 (ms) | p95 (ms) |
|---|---|---:|---:|
| visual_only | visual | 2.77 | 3.48 |
| visual_only | fusion | 0.07 | 0.11 |
| text_only | text | 4.08 | 5.49 |
| text_only | fusion | 0.05 | 0.08 |
| ocr_only | ocr | 4.29 | 6.85 |
| ocr_only | fusion | 0.06 | 0.11 |
| 2way_visual_text | visual | 6.54 | 9.80 |
| 2way_visual_text | text | 6.04 | 10.19 |
| 2way_visual_text | fusion | 0.08 | 0.13 |
| 3way_rrf_gated | visual | 12.55 | 16.43 |
| 3way_rrf_gated | text | 11.68 | 15.46 |
| 3way_rrf_gated | ocr | 11.76 | 16.38 |
| 3way_rrf_gated | fusion | 0.11 | 0.16 |
| 3way_rrf_rerank_gated | visual | 11.44 | 17.10 |
| 3way_rrf_rerank_gated | text | 11.03 | 17.10 |
| 3way_rrf_rerank_gated | ocr | 10.68 | 17.45 |
| 3way_rrf_rerank_gated | fusion | 0.09 | 0.17 |
| 3way_rrf_rerank_gated | rerank | 4.55 | 7.95 |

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
