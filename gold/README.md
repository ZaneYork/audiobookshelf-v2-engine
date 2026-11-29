# Ground-Truth Benchmarks & Evaluator (`gold/`)

## Files
- `gold-120.json`: 120 edges (6 sample books × 10 selected chapters × `intro`/`outro`) matching `formal-readback.json` / `frozen-predictions.json`. (`93` `present`, `27` `none`).
- `gold-holdout-40.json`: 40 out-of-sample edges across 20 untouched chapters (`10` from 《诡秘之主》 original M4B + `10` from 《深夜书屋》 original M4B, disjoint from `gold-120.json`; `27` `present`, `13` `none`, including 2 consecutive M4B chapter boundary pairs for playback coalescing verification).
- `evaluate.py`: Standalone benchmark evaluator scoring coverage, status precision/recall, strict safe precision/recall (`<= 0.35s` boundary tolerance with zero body overlap and zero mid-sentence cuts), boundary error `p50`/`p95`/`max`, body & chapter-announcement truncation count/seconds, mid-sentence cut count, residual unskipped BGM seconds, and intra-container M4B cross-chapter boundary coalescing.
- `baseline-audit.json`: Full evaluation of predecessor `recognition-final-20261012/evidence/frozen-predictions.json` + `formal-readback.json` against `gold-120.json`.
- `test_evaluate.py`: Unit & benchmark self-consistency test suite.

## Coordinate Convention
- Primary fields (`chapterStart`, `chapterEnd`, `coreRange`, `fullRange`, `bodyProtectedZone`, `protectedIntervals`, `chapterAnnouncementSpan`, `utteranceSpans`) are in **global book seconds** `[chapterStart .. chapterEnd]`, matching `formal-readback.json` and `frozen-predictions.json`.
- Chapter-relative convenience fields (`coreRangeRel`, `fullRangeRel`, `bodyProtectedZoneRel`, `chapterAnnouncementSpanRel`, `utteranceSpansRel`) are also included on every edge.
- Note on 《深夜书屋》 Volume 2 (`002-original-44443.m4b`): ABS SQLite `books` table uses Volume 1 duration `157607.195374s` (not container `ffprobe` duration `157639.339s`) as Volume 2's global offset.

## Product Rules Encoded in Gold Labels
1. **Chapter announcements preserved**: Spoken chapter numbers/titles (e.g. `"第1集"`, `"第一百零四集"`, `"番外一百日"`, `"最终章"`) belong to `bodyProtectedZone` (with `~0.15s` pre-speech safety margin) and `chapterAnnouncementSpan`.
2. **`coreRange` vs `fullRange`**: When a variable post-intro character greeting or voice-actor/new-book promo exists before chapter/story onset (or narrator series-finale talk before an outro ad), `coreRange` bounds the core studio intro/outro + its BGM, while `fullRange` bounds the complete intro + tagline/promo envelope. Either is accepted within `0.35s` tolerance **only if** there is zero body overlap and zero mid-sentence cut.
3. **Full BGM envelope**: Standard intros with no preceding speech start at `chapterStart` (`rel = 0.0s`) and extend through intro BGM up to speech onset; standard outros with no following coda extend to `chapterEnd` (`0.0s` residual outro BGM).
4. **M4B drifted chapter markers**: Inter-chapter transitions spanning `ch_k.end == ch_{k+1}.start` split cleanly at the chapter marker (`outro [A, ch_k.end]` + `intro [ch_{k+1}.start, B]`). In holdout `深夜书屋 idx=175 第0174集`, where a late-drifted M4B marker places Ep 175's `"第一百七十五集"` (`600.83..602.60s`) before `chapterEnd` (`604.880s`), `protectedIntervals` protects both `[0..561.60s]` and `[600.83..604.880s]`.

## CLI Usage
```bash
# Score predictions against gold-120
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/evaluate.py \
  <predictions.json> \
  --gold /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/gold-120.json \
  --out <report.json> --summary-only

# Score predictions against 40-edge M4B holdout
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/evaluate.py \
  <holdout-predictions.json> \
  --gold /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/gold-holdout-40.json \
  --out <holdout-report.json> --summary-only

# Run evaluator & gold self-consistency tests
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  -m unittest /Users/apple/Documents/abk/worktrees/v2-recon-20261124/gold/test_evaluate.py
```

### Supported Input Prediction Schemas
`evaluate.py` accepts `{"rows": [...]}` (same as `frozen-predictions.json`), `{"predictions": [...]}`, or `[...]` where each item has:
- `unitId`: string (required)
- `kind`: `"intro"` | `"outro"` (required)
- `status`: `"present"` | `"none"` | `"unresolved"`
- `range`: `[start, end]` or `{"start": float, "end": float}` in global book seconds (or set `"coordinateSystem": "relative"` / `"relRange": [relStart, relEnd]` for chapter-relative seconds).
