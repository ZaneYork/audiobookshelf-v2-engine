# L2 VAD-Segmented Local ASR & Timestamp Pipeline (`asr/`)

Offline CPU FunASR v2 pipeline (`local-asr-v2.0`) fixing all three fatal v1 recognition bugs:
1. **Bug 1 Fixed (VAD Segmentation `<= 22s`)**: Replaces unsegmented 60–180s BGM-heavy inference with 16kHz Silero VAD (`silero_vad==6.3` offline PyTorch JIT + pure-DSP speech-band fallback) that strips pure BGM bridges and splits speech at natural pauses into `<= 22.0s` chunks before `SenseVoiceSmall` / `Paraformer-zh`.
2. **Bug 2 Fixed (Benign CIF Frame Overhang Clamping)**: Installs verified `(alphas, peaks)` CIF fix (`cif_alignment.py`) and clamps benign LFR6 frame overhang `start in [-0.15, 0) -> 0.0` and `end in (dur, dur + 0.15] -> dur` instead of deleting token 0 (`"欢"` in `"欢迎收听"`) or marking `alignmentComplete = false`.
3. **Bug 3 Fixed (Zero Cross-Model Greedy CTC Veto)**: Eliminates `local-ctc-align.py` (which failed on `270/271` = `99.63%` of runs by requiring SenseVoice's greedy `argmax` to emit Paraformer's tokens). Uses native chunk-local CTC/CIF timestamps mapped to exact book, chapter, and window seconds.

## Deterministic Cache Layout (`asr/cache/`)

- `asr/cache/selected-120-index.json` — Consolidated bundle of all **120 edges** across the 60 selected chapters of the 6 books (`edgesByKey["<unitId>:<kind>"]` and `edges` list).
- `asr/cache/holdout-40-index.json` — Consolidated bundle of all **40 edges** across the 20 untouched holdout M4B chapters (`edgesByKey["<unitId>:<kind>"]` and `edges` list).
- `asr/cache/edges/<unitId>_<kind>.json` — Individual per-edge deterministic cache files (`intro` / `outro`).
- `asr/cache/benchmark-summary.json` — Quantitative v1 vs v2 benchmark comparison (`alignmentValidRate`, wall-clock seconds, RTF, escalation rate, spotlight fixed transcripts).

## Coordinate System (Explicit & Unambiguous)

Every item in `record["words"]` and `record["vadSegments"]` carries **three** explicit timestamp pairs in seconds:
- `start`, `end` — **Book-absolute seconds** (matching ABS chapter/manifest timeline `[chapterStart, chapterEnd]`).
- `chapterStart`, `chapterEnd` — **Chapter-relative seconds** (`bookSec - record["chapterStart"]`). Note: on M4B cross-chapter boundary windows (`record["isCrossChapterWindow"] == True`), pre-`chapter.start` words/VAD segments have `chapterStart < 0.0`, and post-`chapter.end` words/VAD segments have `start > record["chapterEnd"]`.
- `windowStart`, `windowEnd` — **Window-relative seconds** (`0.0 .. record["duration"]`).

Each `vadSegments[i]` entry also provides `{speechProb, maxSpeechProb, rms, dbfs, speechBandRatio}` for BGM envelope snapping and cold-open / post-outro speech protection.

## Usage

```bash
# Run unit + cache integrity tests
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/asr/test_asr_v2.py

# Re-run or incrementally update all 160 cached edges (120 selected + 40 holdout)
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/asr/transcribe_books.py --threads 4
```
