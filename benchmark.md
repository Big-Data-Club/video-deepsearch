# Video Deepsearch benchmark

## Current baseline: Kev for speech, Qwen for screenshots

This is the **reference for future benchmark comparisons**, not a change to the Streamlit app or the production benchmark CLI.

| Evaluation set | Exact first jump | Accepted first jump | Accepted but outside exact | Missed both |
| --- | ---: | ---: | ---: | ---: |
| Comparison: 14 videos, 252 queries | **209 (82.9%)** | **224 (88.9%)** | 15 | 28 |
| All: 16 videos, 294 queries | **247 (84.0%)** | **265 (90.1%)** | 18 | 29 |

The comparison set excludes `en_02` and `vi_02`, previously used for the 42-query pilots. It has been reused during model selection; it is not a fresh test set.

### How the score works

The system returns one jump time in a known video. **Exact** means that time is inside any labeled answer interval, inclusive. **Accepted** also includes the wider allowed interval. For example, if exact is 0:32–0:45 and allowed is 0:25–0:50, a jump to 0:40.3 is exact and a jump to 0:47 is accepted only. There is no single target second and no rounding requirement. This measures where playback starts, not written answer quality or clip overlap. **Shortlist coverage** means at least one timestamp on the shortlist landed in range; it does not prove that candidate contained the answer. The original production runner also reports interval-overlap metrics; those are not interchangeable with first-jump accuracy.

### Frozen reference recipe

1. **Prepare the video.** Use Groq Whisper Large v3 with word timestamps. Group words into subtitle lines using punctuation, pauses, and length. Keep the sampled screenshots and their original timestamps. **Do not use OCR** in this baseline.
2. **Search two channels.** Use 10 subtitle lines per big window with a 5-line stride. Rank individual subtitle lines with Qwen3-Embedding-0.6B and screenshots with local Google EmbeddingGemma 2, keeping the top 20 from each. Map hits to the big windows; a hit outside the subtitle windows maps to the nearest one. Bonus ranks break ties; the old joint no-OCR score breaks remaining ties.
3. **Blend with Kev and merge nearby windows.** Kev-4B gives a speech and a screen preference. Turn each probability into a weight with `0.20 + 0.60 × probability`. Each channel stays active. Combine weighted reciprocal hit ranks (`k = 5`). Neighboring ranked windows can share a slot, with at most three consecutive windows per passage. Keep up to five distinct passages.
4. **Rerank short clips.** Inside those passages, use 3 subtitle lines with a 2-line stride and the saved scene screenshot. Keep up to 15 deduplicated candidates, reserving at least one per passage. Qwen3-VL-Reranker-2B sees the screenshots and subtitles and chooses the winning clip. A second comparison across its top three is **not** part of this measured baseline.
5. **Pick the jump within the winner.** If Kev favors speech, it chooses a subtitle line and then an individually timestamped word at the start of the answer phrase. If it favors the screen, Qwen scores the actual saved frames within the winning clip; use the highest-scoring frame if the model favors “yes” over “no.” When the chosen path finds no evidence, use the middle subtitle's midpoint. Kev's route is a prediction, not a ground-truth label.

[Baseline manifest](benchmark_results/baseline.json) · [294 recorded jumps](benchmark_results/baseline-predictions.jsonl) · [Historical report index](benchmark_results/history/index.json)

To independently **re-score the recorded predictions** against the pinned dataset, run from the repo root:

```powershell
python benchmark_results/verify_baseline.py
```

This does not run inference or need models, video files, or credentials. The report index identifies the original local results for each experiment; those are not required to verify the saved baseline.

## Experiment history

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
| **Kev word or Qwen screenshot, depending on route** | **209** | **224** |

The [archive index](benchmark_results/history/index.json) links 19 reports: historical runner metrics, ASR and judge pilots, fixed/adaptive chunking, thumbnail/line/midpoint policies, score fusion and merge controls, raw visual verification, OCR ablation, passage budgets, and final word/frame selection. These include method variants not separately listed in the table.

## What changed the outcome

- The saved no-OCR ranks were replayed at different budgets without rerunning the reranker. With 15 short clips, expanding three passages to five raised exact candidate coverage from **228 to 239**; five passages with 25 clips reached **243**. Among the original 50 exact misses, 24 had no in-range option shortlisted, 11 had an in-range option in another shortlisted chunk, and 15 had an alternate timestamp associated with the winner. [Coverage audit](benchmark_results/history/19-no-ocr-miss-and-budget-audit.json)
- With the same Qwen reranker, merging the early top-three passages changed **185/198 → 192/207** (exact/accepted). In the five-passage Kev-weighted setup, the merge control raised shortlist coverage **228 → 238** at the same 15-clip budget. The latter is a retrieval result, not an exact-jump comparison.
- PaddleOCR Small and Medium read the same **1,882** images. Medium extracted more lines (**24,495 vs 21,423**), but the same three-way reranker dropped from **196 to 190 exact**. Removing OCR and letting Qwen read the screenshots performed better overall. On the nine questions tagged as screen text without speech, the old OCR setup scored **7**, versus **6** for Qwen without OCR; this subset is small.
- Switching equal to Kev weights, after merging, changed **202/216 → 206/219**. Selecting evidence times, with the winning clip held fixed, changed **206/219 → 209/224**. The latter fixed six exact misses and introduced three new ones. A sentence-start jump alone scored **199/223**, so the specific-word result should not be confused with a generic sentence-start rule.
- **Next benchmark:** Keep this manifest frozen. Test whether Qwen comparing its three best clips for the exact requested evidence improves clip selection before changing retrieval or timestamp rules again. Review label-boundary misses (e.g. valid spoken evidence just outside an annotated window) and confirm improvements on fresh videos.
