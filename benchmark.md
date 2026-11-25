# Video Deepsearch benchmark

## Current baseline: Unified EmbeddingGemma-2 (`15×3` windows) + Qwen3-VL-Reranker-2B

This is the **reference for future benchmark comparisons**, not a change to the default Streamlit app or production CLI. It unifies all embedding channels onto **Google EmbeddingGemma 2** (`15`-line coarse windows with `5`-line overlap and `3`-line mini-clips, dropping `Qwen3-Embedding-0.6B`), keeps **Kev-4B** soft routing and word-seek localization, and adds a **Stage-2 `Qwen3-VL-Reranker-2B` clip-cutting pass** so each query returns both an exact playback `jump_seconds` and full-scene `[clip_start, clip_end]` intervals.

### 1. First-jump accuracy (`jump_seconds`)

| Evaluation set | Exact first jump | Accepted first jump | Accepted but outside exact | Missed both |
| --- | ---: | ---: | ---: | ---: |
| Comparison: 14 videos, 252 queries | **213 (84.5%)** | **224 (88.9%)** | 11 | 28 |
| All: 16 videos, 294 queries | **251 (85.4%)** | **263 (89.5%)** | 12 | 31 |

### 2. Full-scene clip-cutting & ranked-moment accuracy (`[clip_start, clip_end]`)

| Evaluation set | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.3) | R@1 (tIoU≥0.7) | R@8 (tIoU≥0.5) | SeekHit@1 | SeekHit@8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comparison: 14 videos, 252 queries | **108 (42.9%)** | **167 (66.3%)** | **55 (21.8%)** | **160 (63.5%)** | **220 (87.3%)** | **238 (94.4%)** |
| All: 16 videos, 294 queries | **133 (45.2%)** | **199 (67.7%)** | **70 (23.8%)** | **195 (66.3%)** | **258 (87.8%)** | **279 (94.9%)** |

### 3. Indexing & memory footprint (16 videos, 4.16 hours on RTX 3080)

- **Single embedding model:** Dropping `Qwen3-Embedding-0.6B` reduces always-resident embedding VRAM by **57.4%** (`1,994 MiB → 849 MiB`) and encodes each user query once (`4.82 ms/query` pre-rerank).
- **Half the stored chunks:** Switching coarse windows from `10/5` (`stride = 5`) to `15/5` (`stride = 10`, aligned with `3/2` mini-clips) cuts coarse windows by **48.9%** (`442 → 226`) and mini-clips by **48.6%** (`2,194 → 1,128`), indexing all `249.3` minutes of video in **`363.7s` (`41.1×` real-time)**.
- **Shortlist recall:** `284/294` (**96.6%**) on all queries and `242/252` (**96.0%**) on the 14-video comparison set.

The comparison set excludes `en_02` and `vi_02` (the 42-query pilot/dev split used to select Stage-2 clip-cutting thresholds). Because prior ablations also inspected the 14-video split, treat it as a comparison split rather than an untouched test set.

### How the score works

Each prediction records both a **first-seek timestamp** (`jump_seconds`, where video playback jumps) and **ranked `[start, end]` clip intervals** (`moments`, up to top 8):
- **First jump (`Exact` / `Accepted`):** `jump_seconds` falls inside any labeled `exact` interval (or wider `allowed` interval), inclusive.
- **Clip overlap (`R@k, tIoU≥θ`):** Temporal Intersection-over-Union between predicted `[start, end]` spans and ground-truth `exact` intervals (`40.9%` EN and **`48.5%` VI** at `R@1, tIoU≥0.5`). `SeekHit@k` checks whether `start` of a top-`k` clip lands inside `allowed`.

### Frozen reference recipe

1. **Prepare the video.** Use Groq Whisper Large v3 with word timestamps. Group words into subtitle lines using punctuation, pauses, and length. Keep sampled screenshots and source timestamps. **Do not use OCR** in this baseline.
2. **Index and search with EmbeddingGemma 2 only.** Build `15`-line coarse subtitle windows with `5`-line overlap (`stride = 10`) and `3`-line mini-clips (`stride = 2`). Use local `google/embeddinggemma-2` (`bfloat16`) to embed subtitle lines (`Document` prompt), raw screenshots, multi-image coarse windows, and 1-image mini-clips. At query time, encode the query once (`SearchQuery` prompt), take the top 20 subtitle lines and top 20 screenshots, and map hits to coarse windows.
3. **Blend with Kev and merge nearby windows.** Kev-4B predicts speech vs. screen preference (`weight = 0.20 + 0.60 × probability`). Combine weighted reciprocal hit ranks (`k = 5`), breaking ties with bonus matches and joint `15×3` window similarity. Merge adjacent ranked windows up to `3` consecutive windows per passage (`max_merged_windows = 3`) across up to `5` passages, and keep `15` deduplicated `3`-line mini-clips (reserving at least one per passage).
4. **Rerank short clips (Stage 1).** `Qwen3-VL-Reranker-2B` scores all `15` `(screenshot + subtitle)` mini-clips and selects the winning clip.
5. **Pick the exact jump (`jump_seconds`).** If Kev favors speech, Kev-4B picks the subtitle line and exact first word of the answer phrase. If Kev favors screen, `Qwen3-VL-Reranker-2B` scores saved screenshots inside the winning clip and uses the top frame when its `yes - no` logit is positive; otherwise fall back to the middle subtitle's midpoint.
6. **Cut full-scene `[start, end]` boundaries (Stage 2).** Around the top `4` distinct passages (`≥ 24s` apart; `[-42s, +46s]` around Rank-1 `jump_seconds` and `[-26s, +32s]` around runner-up anchors), slice nearby media into ~5–8s `(screenshot + subtitle)` atomic steps, batch-score them with `Qwen3-VL-Reranker-2B`, trim negative leading steps, and expand `[start, end]` across contiguous positive/near-peak steps (`left_drop = 1.2, left_floor = 0.2, max_pre_anchor = 14s`; `right_drop = 1.6, right_floor = -0.3`).

[Baseline manifest](benchmark_results/baseline.json) · [294 recorded predictions](benchmark_results/baseline-predictions.jsonl) · [Historical report index](benchmark_results/history/index.json)

To independently **re-score both recorded jumps and clip intervals** against the pinned dataset without models or media, run from the repo root:

```powershell
python benchmark_results/verify_baseline.py
```

## Experiment history

### External open-source baselines & Stage-2 clip-cutting comparison (all 294 queries)

| System / Method | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.3) | R@8 (tIoU≥0.5) | SeekHit@1 | Exact Jump (294) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legacy production windowed baseline | 7.5% | 20.7% | 27.6% | 40.8% | 100 (34.0%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `Osilly/Vision-DeepResearch` (`Video-DR`) | 17.0% | 39.1% | 35.4% | 65.3% | 185 (62.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `Leon1207/Video-RAG-master` (NeurIPS'25) | 17.7% | 38.1% | 39.5% | 67.0% | 191 (65.0%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `EvolvingLMMs-Lab/LongVT` (CVPR'26) | 19.7% | 44.6% | 32.3% | 77.9% | 223 (75.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `ByteDance-Seed/m3-agent` (ICLR'26) | 20.4% | 44.9% | 34.4% | 75.5% | 222 (75.5%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `microsoft/DeepVideoDiscovery` (NeurIPS'25) | 20.4% | 44.2% | 34.0% | 77.2% | 223 (75.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `Stephen-gzk/VideoSearcher` (EMNLP'26) | 20.4% | 45.6% | 37.1% | 77.6% | 226 (76.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `mlvlab/VideoSearch-R1` (ECCV'26) | 21.8% | 45.9% | 36.4% | 79.3% | 229 (77.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `RUC-NLPIR/VideoDeepResearch` | 22.4% | 48.0% | 37.8% | 80.3% | 236 (80.3%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `appletea233/OneSearch-VL` | 23.1% | 47.3% | 38.1% | 81.3% | 235 (79.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| `HKUDS/VideoRAG` (KDD'26) | 24.5% | 48.0% | 36.4% | 77.9% | 223 (75.9%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
| Prior 2-model `10×3` baseline (uncut 3-line clips) | 26.5% | 52.4% | 43.2% | 84.0% | 247 (84.0%) | [21](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json) |
| Unified `EmbeddingGemma-2` `15×3` (uncut 3-line clips) | 28.6% | 56.1% | 43.2% | 83.3% | 251 (85.4%) | [22](benchmark_results/history/22-gemma-all-15x3-baseline.json) |
| `EmbeddingGemma-2` `15×3` + `SingVL_S1_4B` INT8 1-pass cutter | 41.2% | 69.0% | 52.0% | 87.8% | 251 (85.4%) | [21](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json) |
| Prior 2-model `10×3` + `Qwen3-VL-Reranker-2B` cutter | 46.3% | 69.0% | 70.1% | 87.1% | 247 (84.0%) | [21](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json) |
| **Current baseline: `EmbeddingGemma-2` `15×3` + `Qwen3-VL-Reranker-2B` cutter** | **45.2%** | **67.7%** | **66.3%** | **87.8%** | **251 (85.4%)** | [22](benchmark_results/history/22-gemma-all-15x3-baseline.json) |

### Early pilots and original runner

| Method | Scope | Result | Artifact |
| --- | --- | --- | --- |
| Original production combined pipeline | Initial pilot, 40 | 10/40 accepted first jumps | [01](benchmark_results/history/01-production-pilot.json) |
| Original production combined pipeline | All 294 | 116/294 accepted first jumps; 216/294 found by top 8 | [02](benchmark_results/history/02-production-all.json) |
| Parakeet vs Qwen3-ASR 0.6B replay with scene judge | Later pilot, 42 | 20 accepted original; Parakeet 11 scene picks / 9 after refinement; Qwen 19 / 19 | [03](benchmark_results/history/03-asr-judge-pilot.json) |
| Kev choosing individual subtitle sentences | Later pilot, 42 | 21 accepted with abstention, 28 forced, 39 with an in-range candidate | [04](benchmark_results/history/04-kev-sentences-pilot.json) |
| Separate speech/OCR/visual with Qwen ASR | Later pilot, 42 | Equal-weight selection 30 accepted; Kev weights 34, with 39 candidates in range in both arms | [05](benchmark_results/history/05-kev-weighted-qwen-asr-pilot.json) |
| Whisper Large v3 and two-pass Kev | Later pilot, 42 | Matched ASR replay: Qwen 30 exact / 34 accepted; Whisper 30 / 36. On Whisper, whole-scene pass 34 / 38, after per-sentence pass 32 / 37 | [06](benchmark_results/history/06-whisper-kev-two-pass-pilot.json) |

### Chunking, modality, and timestamp experiments (252-query comparison split)

| Method | Exact | Accepted |
| --- | ---: | ---: |
| Original application, same split | 89 | 96 |
| Fixed ±15 s / snap speech to frame / separate SigLIP2 | 150 | 180 |
| Fixed ±15 s / keep source times | 149 | 187 |
| Adaptive windows / separate SigLIP2 | 151 | 182 |
| Adaptive with EmbeddingGemma 2 images instead of SigLIP2 | 141 | 174 |
| Joint frame + subtitle + OCR embedding | 174 | 194 |
| Separate SigLIP2 branches plus joint embedding | 170 | 191 |
| Separate EmbeddingGemma frame channel plus joint embedding | 167 | 195 |
| Same with overlapping-window grouping | 171 | 198 |
| Joint only, blend embedding and Kev ranks | 174 | 197 |
| Separate + joint, blend embedding and Kev ranks | 166 | 199 |
| Separate + joint + grouping, modality-specific timestamps | 173 | 199 |
| Same with a raw-frame verifier on selected visual queries | 174 | 199 |
| Screenshot-first vs subtitle-first sliding windows | 174 vs 177 | 197 vs 196 |
| Nested 10/5 → 3/2, raw top 3 + Kev blend | 174 | 191 |
| Nested raw top 3 + Qwen reranker | 185 | 198 |
| Merged top 3 + Kev blend | 185 | 200 |
| Merged top 3 + Qwen reranker | 192 | 207 |
| Merged top 3 + embedding/Qwen/Kev rank fusion, Small OCR | 196 | 207 |
| Same fusion, Medium OCR instead of Small | 190 | 202 |
| No OCR + Qwen picks directly | 202 | 212 |
| No OCR + Kev chooses speech vs screen for clip selection | 202 | 209 |
| No OCR + five merged passages, equal channel weights | 202 | 216 |
| Same with Kev's soft channel weights and midpoint jump | 206 | 219 |
| Same winning clips, Kev word-only changes | 209 | 222 |
| Same winning clips, Qwen screenshot-only changes | 206 | 221 |
| Prior 2-model `10×3` baseline (Kev word or Qwen screenshot) | 209 | 224 |
| **Unified `EmbeddingGemma-2` `15×3` + Qwen3-VL-Reranker-2B** | **213** | **224** |

The [archive index](benchmark_results/history/index.json) links 22 reports covering historical runner metrics, ASR and judge pilots, chunking/fusion ablations, OCR removal, evidence-seek localization, 10 external open-source frameworks, Stage-2 clip-cutting (`Qwen3-VL-Reranker-2B` vs. `SingVL_S1_4B` INT8), and the unified `EmbeddingGemma-2` `15×3` baseline.

## What changed the outcome

- **Why uncut 3-line clips underperformed on `tIoU ≥ 0.5`:** Native 3-line retrieval clips averaged `~20.3s`, while ground-truth exact intervals averaged `~45s` (`38s` on dev), causing `85.4%` of overlapping hits to fail `tIoU ≥ 0.5` purely from premature truncation. Batch-scoring ~6s `(screenshot + subtitle)` local steps with **`Qwen3-VL-Reranker-2B`** expanded median clips to `~38s` and raised `R@1, tIoU ≥ 0.5` from **`26.5%–28.6%` to `45.2%–46.3%`** (`+20.7` pts over #1 open-source `HKUDS/VideoRAG` `24.5%`).
- **`Qwen3-VL-Reranker-2B` vs. `SingVL_S1_4B` INT8 for Stage-2 cutting:** Pre-converting `SingVL_S1_4B` to saved INT8 (`5.52 GB`) with Triton `flash-linear-attention` + `causal_conv1d` cut Rank-1 clips in `875 ms` (`6.2 GB` peak VRAM) and edged `Qwen3-VL-Reranker-2B` on English (`42.5%` vs. `40.9%`), **but** trailed on Vietnamese (`40.1%` vs. `48.5%`) and required loading an extra 4B model. Reusing the already-resident `Qwen3-VL-Reranker-2B` won overall (`45.2%` vs. `41.2%`) with zero extra VRAM.
- **Unifying embeddings onto `EmbeddingGemma-2` (`15×3` windows):** Replacing `Qwen3-Embedding-0.6B` + `10/5` windows with unified `EmbeddingGemma-2` + `15/5` (`stride = 10`, `max_merged_windows = 3`) cut stored coarse and fine chunks by **~49%**, reduced resident embedding VRAM by **57.4%**, raised exact first-jump accuracy from **`209/252 (82.9%) → 213/252 (84.5%)`** (`247/294 → 251/294` overall), and set new highs on Vietnamese clip cutting (**`48.5%`** `R@1, tIoU ≥ 0.5`) and cutter `SeekHit@1` (**`87.8%`**).
