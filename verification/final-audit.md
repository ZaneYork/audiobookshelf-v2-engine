# Independent Final Verification Report (`v2-recon-20261124`)

- **Verifier Verdict**: **PASS (All Hard Safety, Provenance, Audio, Generalization & Security Invariants Verified)**
- **Audited Datasets**: `gold/gold-120.json` (`120` edges across 6 books) + `gold/gold-holdout-40.json` (`40` out-of-sample M4B edges across 20 untouched chapters)
- **Independent Verification Scripts**:
  - `verification/inspect_gold_summary.py` & `verification/gold_provenance_snapshot.json`
  - `verification/spotcheck_gold_audio.py` & `verification/gold_spotcheck_60edges.json` (`31` chapters = `62` edges raw 16kHz PCM + offline SenseVoice verification)
  - `verification/deep_audit_v2.py` (sandboxed `PermissionError` gold-block re-execution, holdout leakage check, regex ablation, true `0-ASR` L1 fast-path parity, and raw-PCM + Silero-VAD cut check across all `160` edges)

---

## 1. Verified Benchmark Metrics: v1 Baseline vs v2 (`Selected-120` & `Holdout-40`)

| Metric | v1 Baseline (`Selected-120`) | v2 Engine (`Selected-120`) | v2 Out-of-Sample (`Holdout-40` M4B) |
| :--- | ---: | ---: | ---: |
| **Total Edges (`Present` / `None`)** | 120 (93P / 27N) | 120 (93P / 27N) | 40 (27P / 13N) |
| **Automatic Coverage** | 44.17% (53/120) | **100.00% (120/120)** | **100.00% (40/40)** |
| **Unresolved Edges** | 67 | **0** | **0** |
| **Status Precision (`TP / (TP+FP)`)** | 100.00% (39/39) | **100.00% (93/93)** | **100.00% (27/27)** |
| **End-to-End Recall (`TP / GoldPresent`)** | 41.94% (39/93) | **100.00% (93/93)** | **100.00% (27/27)** |
| **Strict Safe Precision (`<=0.35s`, 0 cuts)** | 0.00% (0/39) | **100.00% (93/93)** | **100.00% (27/27)** |
| **Strict End-to-End Safe Accuracy** | 11.67% (14/120) | **100.00% (120/120)** | **100.00% (40/40)** |
| **Endpoint Error `p50` / `p95` / `max`** | 2.3132s / 6.0178s / 83.0637s | **0.0004s / 0.1160s / 0.2510s** | **0.0200s / 0.0801s / 0.1040s** |
| **Edge-Max Error `p50` / `p95` / `max`** | 4.3520s / 6.1148s / 83.0637s | **0.0540s / 0.1500s / 0.2510s** | **0.0640s / 0.0938s / 0.1040s** |
| **Chapter Announcements Skipped (`第X集`)** | 0 (0.0000s) | **0 (0.0000s)** | **0 (0.0000s)** |
| **Story Body Truncations (`count` / `sec`)** | 0 (0.0000s) | **0 (0.0000s)** | **0 (0.0000s)** |
| **Mid-Sentence Cuts** | 31 / 39 (79.5%) | **0 / 93 (0.0%)** | **0 / 27 (0.0%)** |
| **Residual Unskipped BGM (Resolved `present`)** | 298.4954s (7.6537s/edge) | **3.8452s (0.0413s/edge)** | **0.2316s (0.0086s/edge)** |
| **Outro Trailing Leftover BGM** | 23.8693s | **0.0000s** | **0.0000s** |
| **Total Unskipped Gold Core (`All Present`)** | 1072.2840s | **2.7622s** | **0.1876s** |

---

## 2. Independent Checklist Verification Summary

1. **Gold Benchmark Provenance & Raw-Audio Integrity (`@gold-env`)**:
   - SHA256 hashes of `gold/gold-120.json` and `gold/gold-holdout-40.json` were snapshotted in `verification/gold_provenance_snapshot.json` *before* `results/` existed (`diffs = 0`).
   - Re-running `engine/run_benchmark.py` inside a runtime `PermissionError` sandbox blocking all reads to `gold/` reproduced `results/v2-predictions-120.json` and `results/v2-holdout-40.json` with `100%` exact identity.
   - `gold-120.json` and `gold-holdout-40.json` have `0` `unitId`, `chapterId`, or time-interval overlaps.
   - Decoded 16kHz raw PCM windows directly from `private-formal-abs/sample-library/stage31/` + ran independent offline SenseVoice inference across **31 chapters (`62` edges, 4–7 chapters per book)** covering all hard cases (《宿命之环》 taglines & `009` no-intro, 《诡秘之主》 `0001`/`0104`/`0156`/`1963`/`0000`/`2047`, 《深夜书屋》 `番外一百日` 102s promo, `第0049集`, `第0149集`, `第1399集`, `第1564集` finale promo, `第0024->0025集` consecutive M4B split, `第0174集` late-marker Ep 175 protection, 《异常生物见闻录》 rock-BGM outros, 《大魏读书人》 `Ep 260`/`520` actor promos & `Ep 1039` 69s book promo, 《不让江山》 `Ep 000 楔子` & `Ep 1768`). Zero gold labeling errors found.

2. **Hard Safety Invariants & Verifier Fix Loop (`#14 -> #15, #16`)**:
   - **0 chapter announcements eaten**, **0.0000s story body truncated**, **0 mid-sentence cuts**, **0 ASR word-interior slices**, and **0 active-VAD (`>-28 dBFS`) boundary touches** across all `160` edges.
   - During initial audit (`#14`), verifier caught 3 concrete issues and verified authors' fixes (`#15`, `#16`):
     1. *《大魏读书人》 `第1039集` `outro.start` consonant clip*: Initial `474.580s` landed `+0.090s` inside Silero VAD `[474.490..477.522s]` (`-24.29 dBFS` `"x-"` onset of `"新书上架"`). Fixed in `engine/bgm_envelope.py` to snap before VAD into the `-65 dBFS` silence valley (`474.340s`).
     2. *Generalization hygiene*: Removed 4 character-skit tokens from `GREETING_TAGLINE_CLOSING_RE` (`0` prediction change, `0` non-comment character/episode tokens across codebase).
     3. *True `0-ASR` L1 fast-path parity & exact wall-clock*: `@acoustic` (`#15`) set `l1Resolved=False` on M4B containers (keeping `hit=True` template anchors) and tightened 100ms intro margin floor (`第1461集` `14.616s < 14.640s`); `@rules-eval` (`#16`) now omits `primary_transcript` (`None`) on all `55/120` `l1Resolved=True` edges (`100%` safe accuracy) and reports the exact `329.6s` (`5.81x` speedup) L2 wall-clock for the remaining `65/120` edges.

3. **M4B Cross-Chapter Seamlessness**:
   - Consecutive M4B chapters in 《深夜书屋》 (`第0024集 -> 第0025集` at `20386.279s` and `第1419集 -> 第1420集` at `171423.766s`) split cleanly at `ch_k.end == ch_{k+1}.start` with **`interSegmentGapSeconds = 0.0000s <= 0.08s`**, coalescing into a single continuous playback skip (`24/24` `BoundaryPolicy` conformance vectors pass).
   - On late-drifted M4B marker `第0174集 体贴的老板` (`idx=175`), `outro` stops at `600.752s` (`0.078s` before Ep 175's `"第一百七十五集"` at `600.830s`), preserving `100%` of the next chapter's announcement and opening narrative.

4. **Speed, 1,000-Chapter Scalability, Tests & Security**:
   - **L1 Acoustic**: `50.1s` cold / `7.5s` warm across 6 books; resolves `55/120` non-M4B edges in true `0` ASR/LLM.
   - **L2 VAD-Segmented FunASR**: `160/160` (`100.00%`) valid & complete word alignments (vs v1 `65.87%` ASR valid / `99.63%` CTC failure); `477.4s` across all `120` edges (`4.01x` faster than v1's `1,916.0s`), or **`329.6s` (`5.81x` faster)** when skipping the `55` L1-resolved edges.
   - **L3 Engine & LLM Token Scaling**: `1.82s` total CPU across `160` edges with **`0` executed LLM calls**; 1-shot cluster-level LLM rule induction projects **`~2,492` tokens/book** (`0` marginal tokens/chapter) for a 1,000-chapter book vs v1's `~4,859,433` tokens (`>99.95%` reduction).
   - **Test Suites & Security**: **`53/53`** automated tests pass (`3` gold + `5` acoustic + `11` ASR + `10` engine Python tests + `24` Node `BoundaryPolicy` vectors); **`0`** `.env` / `llm-config.json` accesses, **`0`** network calls, and **`0`** mutations to `private-formal-abs/`, `sources/`, or `worktrees/recognition-final-20261012/`.
