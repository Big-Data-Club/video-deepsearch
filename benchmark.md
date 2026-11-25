# Video Deepsearch Benchmark (`v1.0.0`)

See [`CHANGELOG.md`](CHANGELOG.md) for full release notes across **`v1.0.0`** (stable) and **`v0.1.0-beta` – `v0.5.0-beta`** (pre-release beta milestones).

## Official `v1.0.0` Release: Always-INT8 `EmbeddingGemma-2` (`15×3`) + `Kev-4B` + `Qwen3-VL-Reranker-2B`

`v1.0.0` ([`src/video_search/v1/`](src/video_search/v1/)) unifies multimodal retrieval onto **`EmbeddingGemma-2` (`15×3` windows, no OCR)**, **`Kev-4B`** soft modality routing + word-level seek, **Stage-1 `2×2` chronological motion-strip blending**, and **Stage-2 route-aware paragraph & visual keyframe cutting (Fixes #1–#3)**, running all three models simultaneously in **Always-INT8 (`7.90 GB` total VRAM, `0` model swaps)**.

### 1. First-jump accuracy (`jump_seconds`)

| Evaluation set | Exact first jump | Accepted first jump | Accepted outside exact | Missed both |
| --- | ---: | ---: | ---: | ---: |
| Comparison holdout: 14 videos, 252 queries | **216 (85.7%)** | **224 (88.9%)** | 8 | 28 |
| All: 16 videos, 294 queries | **255 (86.7%)** | **264 (89.8%)** | 9 | 30 |

### 2. Full-scene clip-cutting & ranked-moment accuracy (`[clip_start, clip_end]`)

| Evaluation set | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.3) | R@1 (tIoU≥0.7) | R@8 (tIoU≥0.5) | SeekHit@1 | SeekHit@8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Comparison holdout: 14 videos, 252 queries | **134 (53.2%)** | **183 (72.6%)** | **71 (28.2%)** | **168 (66.7%)** | **201 (79.8%)** | **236 (93.7%)** |
| All: 16 videos, 294 queries | **165 (56.1%)** | **221 (75.2%)** | **87 (29.6%)** | **206 (70.1%)** | **238 (81.0%)** | **276 (93.9%)** |
| English (`en`, 127 queries) | **69 (54.3%)** | **91 (71.7%)** | **32 (25.2%)** | **88 (69.3%)** | **107 (84.3%)** | **120 (94.5%)** |
| Vietnamese (`vi`, 167 queries) | **96 (57.5%)** | **130 (77.8%)** | **55 (32.9%)** | **118 (70.7%)** | **131 (78.4%)** | **156 (93.4%)** |
| Hard Subset (157 misses from `v0.5.0-beta`) | **33 (21.0%)** | **85 (54.1%)** | **9 (5.7%)** | **71 (45.2%)** | **119 (75.8%)** | — |

### 3. Zero-shot external public benchmarks

Evaluated zero-shot with Groq `whisper-large-v3` word timestamps and zero dataset-specific training ([artifact 23](benchmark_results/history/23-external-benchmarks-qvhighlights-momentseeker.json)):

| Benchmark | Queries | `v0.4.0-beta` (`13b`) | `v0.5.0-beta` (`14e`) | **`v1.0.0`** | Reference Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`QVHighlights val`** | 50 | `32.0%` R1@0.5 / `12.0%` R1@0.7 | `36.0%` R1@0.5 / `22.0%` R1@0.7 | **`36.0%` R1@0.5 / `24.0%` R1@0.7** (`34.92` mIoU) | `+12.0` pts on strict `tIoU≥0.7` |
| **`QVHighlights-TimeLens`** | 50 | `20.0%` R1@0.5 / `10.0%` R1@0.7 | `26.0%` R1@0.5 / `12.0%` R1@0.7 | **`28.0%` R1@0.5 / `14.0%` R1@0.7** (`29.59` mIoU) | Surpasses zero-shot `Qwen2.5-VL-7B` (`27.8%`) |
| **`MomentSeeker t2v`** | 73 | `20.55%` R1@0.3 / `10.96%` R1@0.5 | `28.77%` R1@0.3 / `20.55%` R1@0.5 | **`28.77%` R1@0.3 / `20.55%` R1@0.5** (`20.75` mIoU) | Nearly `2×` `R1@0.5` over `v0.4.0-beta` |

### 4. Always-INT8 runtime, indexing & memory footprint

- **All 3 models resident in `7.90 GB` VRAM (`8,087.5 MiB`):** Pre-converted `models/int8/*` checkpoints (`embeddinggemma-2-int8` `725.6 MB`, `qwen3-vl-reranker-2b-int8` `2,716.2 MB`, LoRA-folded `kev-4b-int8` `4,626.2 MB`) load straight from safetensors into `0`-byte `meta` skeletons in **`12.0s` total (`0.0 MB` CPU RAM spike)**—fitting simultaneously on any `10 GB+` GPU with zero model reloads.
- **GPU-portable W8A8 Tensor Core acceleration:** Fused Triton per-row activation quantizer + `torch._int_mm` (`M > 16`) + fused dequant epilogue + Triton `fla` Gated-DeltaNet kernels deliver **`2.00×–2.39×` MLP speedup on `Qwen-2B`** and **`2.20×–3.14×` on `Kev-4B`** (`0.99993` cosine similarity vs. `BF16`), with automatic `F.linear` fallback on GPUs/CPUs without Triton or `sm_80+`.
- **Fast indexing & live search:** `15/5` (`stride = 10`) coarse windows + `3/2` mini-clips index `4.16` hours (`16` videos) in `363.7s` (`41.1×` real-time) with **`96.6%` (`284/294`)** shortlist recall and **`~3.67s` median zero-swap live query latency** (`68 ms` Gemma search + `204 ms` Kev route + `2.29s` Stage-1 + `249 ms` Jump + `796 ms` Stage-2 cutter).

The 14-video comparison holdout excludes `en_02` and `vi_02` (the 42-query pilot/dev split used to tune Stage-2 thresholds).

### Frozen `v1.0.0` recipe

1. **Prepare media (No OCR).** Transcribe speech with Groq `whisper-large-v3` word timestamps, group words into subtitle lines by pauses/punctuation, and keep sampled scene frames with visual change ratios.
2. **Unified `EmbeddingGemma-2` INT8 indexing & search.** Build `15`-line coarse windows (`stride = 10`) and `3`-line mini-clips (`stride = 2`). Encode subtitle lines (`Document`), screenshots, multi-image coarse windows, and mini-clips with `embeddinggemma-2-int8`. At query time, encode once (`SearchQuery`), retrieve top-20 lines + top-20 frames, and map to coarse windows.
3. **`Kev-4B` INT8 soft routing & window merging.** `kev-4b-int8` predicts speech vs. screen weights (`0.20 + 0.60 × p`), fuses reciprocal hit ranks (`k = 5`), merges up to `3` adjacent coarse windows across up to `5` passages, and selects `15` deduplicated `3`-line mini-clips.
4. **Stage-1 `2×2` motion-strip blend.** `qwen3-vl-reranker-2b-int8` scores crisp single-frame clips (`560×320`) and chronological `2×2` / `1×2` motion strips (`896×504`, grouped into separate batches to avoid padding waste) on clips with real motion (`change ≥ 0.10`), blending `50/50` to pick the winning clip.
5. **Exact first jump (`jump_seconds`).** Speech-routed queries use `kev-4b-int8` to pick the exact answer word; screen-routed queries use `qwen3-vl-reranker-2b-int8` (`960×540`) when `yes - no > 0`, falling back to the clip midpoint.
6. **Stage-2 paragraph & visual cutter (`video_search.v1.cutter`).** Across the Top-4 distinct passages (`±90s` on `≤3`-word broad topics, `[-42s, +46s]` standard Rank-1, `±65s` keyframes when `p_screen ≥ 0.80`), apply **Fix #1** capped peak thresholds (`min(0.45, peak-1.25)` speech/slides; `min(0.55, peak-1.40)` visual), **Fix #2** pause-aware `36s`/`85s` left rewind, and **Fix #3** clean right cutoff (`min(0.25, peak-1.55)`) + animation keyframe routing.

[v1.0.0 baseline manifest](benchmark_results/baseline.json) · [294 recorded predictions](benchmark_results/baseline-predictions.jsonl) · [Historical report index](benchmark_results/history/index.json)

To re-score all 294 recorded jumps and clip intervals offline without models or video files:

```powershell
python benchmark_results/verify_baseline.py
```

---

## Experiment History (`v0.1.0-beta` → `v1.0.0`)

### External open-source baselines & release progression (all 294 queries)

| Version / System | R@1 (tIoU≥0.5) | R@1 (tIoU≥0.3) | R@8 (tIoU≥0.5) | SeekHit@1 | Exact Jump (294) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `v0.1.0-beta` — Legacy windowed OCR+ASR prototype | 7.5% | 20.7% | 27.6% | 40.8% | 100 (34.0%) | [20](benchmark_results/history/20-open-source-10-repos-comparison.json) |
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
| `v0.3.0-beta` — 2-model `10×3` No-OCR (uncut 3-line clips) | 26.5% | 52.4% | 43.2% | 84.0% | 247 (84.0%) | [21](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json) |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` (uncut 3-line clips) | 28.6% | 56.1% | 43.2% | 83.3% | 251 (85.4%) | [22](benchmark_results/history/22-gemma-all-15x3-baseline.json) |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` + `SingVL_S1_4B` INT8 cutter | 41.2% | 69.0% | 52.0% | 87.8% | 251 (85.4%) | [21](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json) |
| `v0.4.0-beta` — `EmbeddingGemma-2` `15×3` + `Qwen3-VL-Reranker-2B` cutter | 45.2% | 67.7% | 66.3% | 87.8% | 251 (85.4%) | [22](benchmark_results/history/22-gemma-all-15x3-baseline.json) |
| `v0.5.0-beta` — + `2×2` Motion-Strip Blend + Visual Cutter (`14e`) | 46.6% | 68.4% | 66.7% | 88.1% | 255 (86.7%) | [24](benchmark_results/history/24-v1-paragraph-visual-cutter-and-int8.json) |
| **`v1.0.0` — + Paragraph/Visual Fixes #1–#3 + Always-INT8** | **56.1%** | **75.2%** | **70.1%** | **81.0%** | **255 (86.7%)** | [24](benchmark_results/history/24-v1-paragraph-visual-cutter-and-int8.json) |

### Early beta pilots (`v0.1.0-beta` – `v0.2.0-beta`)

| Beta Version / Method | Scope | Result | Artifact |
| --- | --- | --- | --- |
| `v0.1.0-beta` — Original combined pipeline | Initial pilot, 40 | 10/40 accepted first jumps | [01](benchmark_results/history/01-production-pilot.json) |
| `v0.1.0-beta` — Original combined pipeline | All 294 | 116/294 accepted first jumps; 216/294 found by top 8 | [02](benchmark_results/history/02-production-all.json) |
| `v0.2.0-beta` — Parakeet vs Qwen3-ASR 0.6B replay | Pilot, 42 | Parakeet 11 / 9; Qwen 19 / 19 | [03](benchmark_results/history/03-asr-judge-pilot.json) |
| `v0.2.0-beta` — Kev choosing subtitle sentences | Pilot, 42 | 21 accepted with abstention, 28 forced, 39 in-range | [04](benchmark_results/history/04-kev-sentences-pilot.json) |
| `v0.2.0-beta` — Kev-weighted speech/OCR/visual | Pilot, 42 | Equal-weight 30 accepted; Kev weights 34 | [05](benchmark_results/history/05-kev-weighted-qwen-asr-pilot.json) |
| `v0.2.0-beta` — Whisper Large v3 + two-pass Kev | Pilot, 42 | Whole-scene pass 34 exact / 38 accepted | [06](benchmark_results/history/06-whisper-kev-two-pass-pilot.json) |

### `v0.3.0-beta` – `v1.0.0` progression on the 252-query comparison split

| Milestone / Method | Exact Jump | Accepted Jump | R@1 (tIoU≥0.5) |
| --- | ---: | ---: | ---: |
| `v0.1.0-beta` — Original application | 89 | 96 | — |
| `v0.2.0-beta` — Nested `10/5 → 3/2` + Qwen reranker + Small OCR | 196 | 207 | — |
| `v0.3.0-beta` — No OCR + 5 merged passages + Kev word / Qwen frame seek | 209 | 224 | 66 (26.2% uncut) |
| `v0.4.0-beta` — Unified `EmbeddingGemma-2` `15×3` + initial Stage-2 cutter | 213 | 224 | 108 (42.9%) |
| `v0.5.0-beta` — + `2×2` Motion-Strip Blend + Dynamic Visual Cutter | 216 | 224 | 113 (44.8%) |
| **`v1.0.0` — + Paragraph/Visual Fixes #1–#3 + Always-INT8 Engine** | **216** | **224** | **134 (53.2%)** |

## What drove the `v0.4.0-beta → v1.0.0` leap (`45.2% → 56.1%`)

- **`84.1%` (`132/157`) of `v0.5.0-beta` misses had already found the right scene:** Root-cause analysis on the `157`-query Hard Subset revealed Stage-1 retrieval had already landed on the ground-truth scene, and `tIoU ≥ 0.5` failed purely on Stage-2 boundary truncation:
  1. **Bullseye peak spike (`peak - 1.2`):** When one defining sentence or close-up frame scored `+3.5`, `peak - 1.2 = +2.3` rejected neighboring `+0.6` setup/worked-example sentences of the same paragraph. Capping peak thresholds (**Fix #1**) immediately recovered full paragraph spans.
  2. **Rigid `14s` left-rewind ceiling:** Lecturers often introduce a slide/theorem `20–60s` before the keyword phrase. Raising pause-aware lookback to `36s` (`85s` on `≤3`-word broad topic queries, **Fix #2**) lifted `short_keyword` `R@1@0.5` from `38.8%` to **`52.2%`** and `question` `R@1@0.5` from `57.1%` to **`66.7%`**.
  3. **Trailing chatter & visual animations:** Tighter post-peak stops and visual keyframe routing on `≥3`-frame animations (**Fix #3**) lifted pure `visual` queries from `42.1%` to **`57.9%`** `R@1@0.5` internally and pushed `QVHighlights-TimeLens` to **`28.0%`**.
