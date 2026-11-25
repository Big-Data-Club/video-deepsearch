# Changelog

All notable changes to **Video Deepsearch** are documented in this file.
Versions prior to `1.0.0` are experimental pre-release **beta** milestones recorded in [`benchmark_results/history/`](benchmark_results/history/index.json).

---

## [1.0.0] - 2026-11-25

First stable release of **Video Deepsearch**: a unified, OCR-free multimodal retrieval, exact-seek, and full-scene clip-cutting stack running **Always-INT8** across GPUs.

### Added
- **GPU-Portable Always-INT8 3-Model Resident Engine (`src/video_search/v1/`):**
  - Pre-converted INT8 checkpoint pipeline ([`scripts/convert_models_int8.py`](scripts/convert_models_int8.py)) producing `models/int8/embeddinggemma-2-int8` (`725.6 MB`, unused audio tower stripped), `models/int8/qwen3-vl-reranker-2b-int8` (`2,716.2 MB`, `yes_minus_no.pt` readout), and `models/int8/kev-4b-int8` (`4,626.2 MB`, all `248` LoRA modules folded in `fp32`, unused visual tower stripped).
  - [`triton_int8_ops.py`](src/video_search/v1/triton_int8_ops.py): fused Triton per-row activation quantizer + `torch._int_mm` INT8 Tensor Cores (`M > 16`) + fused Triton dequant/bias epilogue (`2.00×–2.39×` faster on `Qwen-2B` MLP, `2.20×–3.14×` faster on `Kev-4B` MLP, `0.99993` cosine similarity vs. `BF16`) + fused Triton `fla` Gated-DeltaNet binder, with automatic portable fallback on GPUs/CPUs without Triton or `sm_80+`.
  - [`int8_engine.py`](src/video_search/v1/int8_engine.py): `UnifiedInt8Stack` loading all 3 models simultaneously onto GPU via `0`-byte `meta` skeletons in **`12.0s`** with **`7.90 GB` (`8,087.5 MiB`) total resident VRAM**, **`0.0 MB` host RAM spike**, zero model swapping (`~3.67s` median 5-stage live query), and resolution-grouped batch scoring.
- **Stage-2 Paragraph & Visual Scene Cutter (`src/video_search/v1/cutter.py`):**
  - **Fix #1 (Capped Peak Threshold):** Caps relative peak-drop thresholds (`min(0.45, peak - 1.25)` on speech/slides; `min(0.55, peak - 1.40)` on visual keyframes) so `+3.5` bullseye sentences/frames no longer prematurely chop `+0.60` neighboring context.
  - **Fix #2 (Topic-Aware Left Rewind):** Expands pre-anchor lookback from `14s` to `36s` on standard queries and `85s` (`±90s` window) on `≤ 3`-word broad topic queries (`short_keyword`), respecting speaker pauses (`gap < 1.8s–2.5s`).
  - **Fix #3 (Cleaner Right Cutoff & Animation Visual Routing):** Tightens post-peak trailing stops (`min(0.25, peak - 1.55)`) and enables crisp visual keyframe cutting on `≥ 3`-frame animations (`p_screen ≥ 0.85`).
- **Official v1.0.0 Recorded Baseline & Offline Verifier (`benchmark_results/`):**
  - Updated [`baseline.json`](benchmark_results/baseline.json), [`baseline-predictions.jsonl`](benchmark_results/baseline-predictions.jsonl), and history artifacts [`23`](benchmark_results/history/23-external-benchmarks-qvhighlights-momentseeker.json)–[`24`](benchmark_results/history/24-v1-paragraph-visual-cutter-and-int8.json).

### Verified Benchmark Highlights (`v1.0.0`)
- **Internal 16-Video / 294-Query Bilingual Benchmark:**
  - **All (`294` queries):** **`56.1%` `R@1 (tIoU≥0.5)`** (`165/294`), **`75.2%` `R@1 (tIoU≥0.3)`**, **`70.1%` `R@8 (tIoU≥0.5)`**, **`86.7%` Exact Jump** (`255/294`), **`89.8%` Accepted Jump** (`264/294`).
  - **Comparison Holdout (`252` queries):** **`53.2%` `R@1 (tIoU≥0.5)`** (`134/252`), **`72.6%` `R@1 (tIoU≥0.3)`**, **`85.7%` Exact Jump** (`216/252`).
  - **Hard Subset (`157` prior misses):** **`21.0%` `R@1 (tIoU≥0.5)`** (`33/157` recovered; `54.1%` `R@1@0.3`).
- **Zero-Shot External Public Benchmarks:**
  - **`QVHighlights-TimeLens` (`50` videos):** **`28.0%` `R1@0.5`**, **`14.0%` `R1@0.7`**, `29.59` mIoU (surpassing zero-shot `Qwen2.5-VL-7B-Instruct` at `27.8%`).
  - **`QVHighlights val` (`50` videos):** **`36.0%` `R1@0.5`**, **`24.0%` `R1@0.7`**, `34.92` mIoU.
  - **`MomentSeeker t2v` (`73` queries):** **`28.8%` `R1@0.3`**, **`20.6%` `R1@0.5`**, `20.75` mIoU.

---

## [0.5.0-beta] - 2026-11-25

Pre-release beta introducing multi-frame motion strips, visual scene cutting, and external benchmark evaluation.

### Changed
- **Stage-1 `2×2` Chronological Motion-Strip Blend:** Added `896×504` (`2×2`) and `896×280` (`1×2`) motion strips on clips with visual motion (`change ≥ 0.10`), blended `50/50` with single-frame scores on lecture videos (`45.2% → 46.6%` internal `R@1@0.5`).
- **Route-Aware Visual Keyframe Cutter:** Added `Kev-4B` visual routing to cut silent/action clips on sampled keyframes instead of subtitle boundaries (`QVHighlights-TimeLens` `R1@0.5`: `20.0% → 26.0%`; `MomentSeeker` `R1@0.3`: `20.6% → 28.8%`; artifact [`23`](benchmark_results/history/23-external-benchmarks-qvhighlights-momentseeker.json)).

---

## [0.4.0-beta] - 2026-11-25

Pre-release beta (`b8c5443`) unifying retrieval embeddings and introducing Stage-2 clip cutting.

### Changed
- **Unified `EmbeddingGemma-2` (`15×3` Windows):** Replaced dual `Qwen3-Embedding-0.6B` + `EmbeddingGemma-2` (`10×3`) indexing with single-model `google/embeddinggemma-2` (`15`-line coarse windows, `stride = 10`; `3`-line fine clips, `stride = 2`), cutting stored chunks by `~49%` and resident embedding VRAM by `57.4%` (`849 MiB`).
- **Stage-2 `Qwen3-VL-Reranker-2B` Local Step Cutter:** Expanded winning 3-line clips into full-scene `[start, end]` spans across Top-4 passages, lifting internal `R@1 (tIoU≥0.5)` from `28.6%` (uncut) to **`45.2%`** (`251/294` = `85.4%` Exact Jump; artifact [`22`](benchmark_results/history/22-gemma-all-15x3-baseline.json)).
- **Open-Source & `SingVL_S1_4B` Benchmarks:** Benchmarked 10 open-source VideoRAG/Video-DeepSearch repositories (`17.0%–24.5%` `R@1@0.5`; artifact [`20`](benchmark_results/history/20-open-source-10-repos-comparison.json)) and ablated `SingVL_S1_4B` INT8 1-pass cutting (`41.2%`; artifact [`21`](benchmark_results/history/21-clip-cutter-qwen-reranker-vs-singvl-int8.json)).

---

## [0.3.0-beta] - 2026-11-25

Pre-release beta (`ea5a19b`) establishing OCR-free multimodal retrieval and evidence-seek timestamping.

### Changed
- **OCR-Free Architecture:** Removed `PP-OCRv6` / `PaddleOCR-VL` from the retrieval index after controlled ablations showed raw screenshot embeddings + `Qwen3-VL-Reranker-2B` outperformed Small and Medium OCR (`202` vs. `196`/`190` Exact Jump on the 252-query split; artifacts [`15`](benchmark_results/history/15-ocr-small-vs-medium.json)–[`16`](benchmark_results/history/16-no-ocr.json)).
- **`Kev-4B` Soft Routing & Exact `jump_seconds`:** Added `Kev-4B` modality weights (`0.20 + 0.60 × p`), bounded 5-passage window merging, and exact word-level (`Kev-4B`) / screenshot-level (`Qwen3-VL-Reranker-2B`) first-jump selection (`247/294` = `84.0%` Exact Jump, `26.5%` uncut `R@1@0.5`; artifacts [`07`](benchmark_results/history/07-chunk-fusion.json)–[`19`](benchmark_results/history/19-no-ocr-miss-and-budget-audit.json)).

---

## [0.2.0-beta] - 2026-11-24

Pre-release beta (`a85e610`) introducing the bilingual benchmark dataset and early ASR/reranker pilots.

### Added
- **16-Video / 294-Query Bilingual Benchmark (`video_deepsearch_benchmark/`):** Curated `8` English + `8` Vietnamese lecture/tutorial videos (`4h09m`, `364` ground-truth intervals across `5` query styles and `31` paraphrase pairs) with offline `tIoU`, `SeekHit`, `MTGS@8`, and `OccurrenceRecall@8` scoring.
- **ASR & Judge Pilots:** Evaluated `Parakeet-TDT-0.6B-v2`, `Qwen3-ASR-0.6B`, Groq `whisper-large-v3` word timestamps, and two-pass `Kev-4B` sentence selection (artifacts [`01`](benchmark_results/history/01-production-pilot.json)–[`06`](benchmark_results/history/06-whisper-kev-two-pass-pilot.json)).

---

## [0.1.0-beta] - 2026-11-23

Initial prototype beta (`e181fc7`) migrated from the group's earlier OCR/ASR experiments.

### Added
- Initial Streamlit UI (`app.py`), CLI (`video-search`), fixed sliding-window chunker, FAISS + BM25 hybrid retrieval, `SigLIP 2` frame search, `PP-OCRv6` / `PaddleOCR-VL` workers, and `Parakeet` local English ASR (`7.5%` `R@1@0.5`, `34.0%` Exact Jump on all 294 queries).
