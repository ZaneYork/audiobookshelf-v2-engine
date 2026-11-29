# L1 Multi-Cluster Acoustic Template & BGM Envelope Engine (`acoustic/`)

Fast, zero-ASR/zero-LLM Tier-1 acoustic discovery, matching, M4B cross-boundary splitting, and BGM envelope snapping engine for audiobook intro/outro recognition.

## Key Capabilities & Fixes Over v1

1. **Multi-Cluster Lag-Aligned Discovery (`acoustic/discovery.py`)**:
   - Samples up to 12 stratified chapters per book (`select_discovery_chapters`), aligns head (`0..45s`) and tail (`end-45s..end`) `mel40-hann1024-v1` spectral fingerprints (`8kHz`, `100ms` step, bit-identical `1.00000` cosine parity with `SpectralFingerprint.js`) across `±5.5s` lags (`±40s` cross-boundary lags for M4B containers).
   - Pinpoints exact frame-level changepoints where cross-chapter active similarity drops from high (`>= 0.83`, vs v1's brittle `0.992`) to uncorrelated story speech (`< 0.66`), without bridging post-intro silence onto shared opening syllables like `"第"`.
   - Supports **multiple clusters per book** (`>= 2` distinct intro/outro mixes) plus **pause-bounded studio prefix anchors** (`matchType: "prefix"`, `mayHavePostIntroPromo: true`) for episodes where a guest voice-actor promo follows the standard studio intro (e.g., 《大魏读书人》 `第260集` & `第520集`).
   - Splits concatenated M4B `[outro + dead_silence + intro]` blocks across internal track-splice silences into atomic `outro` and `intro` templates.

2. **Body, Silence, Hum & Unvoiced-Soundtrack Safety**:
   - Rejects digital silence, steady hum/drone (`spectral_flux` & feature variance guards), and pure unvoiced soundtrack cliffhanger fadeouts (`voicedSeconds >= 1.2s` & `voicedRatio >= 0.15` via 16kHz Silero VAD).
   - Scans mid-chapter interior story windows (`interior_windows`) and (for non-M4B) opposite-edge windows to guarantee `0` story-body false positives.

3. **Acoustic + 16kHz VAD BGM Envelope Snapping (`expand_bgm_envelope` in `acoustic/envelope.py`)**:
   - Usable directly on **both** L1 acoustic matches and L3 text-rule anchors (`anchor = [a, b]`).
   - **Intro**: Snaps `start -> chapterStart` (`0.0s` relative) when `[chapterStart, a]` contains no sustained cold-open story speech (`< 0.38s` VAD speech; preserves genuine cold opens like 《诡秘之主》 `1963`). Extends `b` across trailing intro BGM (`> -58dB`, replacing v1's broken `-65dB` digital-silence check) and low-energy pre-title pauses strictly up to `speech_onset - 0.15s`, never touching `"第X集"`!
   - **Outro**: Extends backward from `a` across leading outro BGM fade-ins/jingles (`> -58dB`, clamped `>= prev_story_speech_end + 0.15s`) and snaps `end -> chapterEnd` (`0.0s` residual BGM!) whenever `[b, chapterEnd]` has no resumed story speech (`< 0.45s` VAD speech; automatically preserves drifted next-chapter speech when an M4B marker is late, e.g., 《深夜书屋》 holdout `第0174集`).

---

## Quick Usage for `@rules-eval`

### 1. Precomputed 6-Book + 20-Holdout Results (`acoustic/l1-6books.json`)

`acoustic/l1-6books.json` is already generated (with strict zero holdout leakage: templates were discovered exclusively from `selected60` chapters).

```python
import json
from pathlib import Path

l1 = json.loads(Path("/Users/apple/Documents/abk/worktrees/v2-recon-20261124/acoustic/l1-6books.json").read_text())

# Direct O(1) lookup by f"{unit_id}:{kind}" ("intro" or "outro"):
hit_info = l1["edges120"][f"{unit_id}:intro"]      # or l1["holdout40"][f"{unit_id}:intro"]
if hit_info["hit"] and hit_info["l1Resolved"]:
    # High-confidence full/M4B-split L1 resolution (0 ASR / 0 LLM needed!)
    pred_start, pred_end = hit_info["start"], hit_info["end"]
elif hit_info["hit"] and hit_info["matchType"] == "prefix":
    # Confirmed studio intro prefix [start, end] before a potential post-intro promo/tagline:
    # Try L2/L3 to bound the full post-intro promo; if ambiguous, fall back safely to [start, end]!
    core_fallback = (hit_info["start"], hit_info["end"])
```

### 2. Python Module API (`import acoustic`)

Add `/Users/apple/Documents/abk/worktrees/v2-recon-20261124` to `sys.path`:

```python
from acoustic import run_book_l1, expand_bgm_envelope, extract_edge_window

# A) Run full L1 discovery + matching on any book entry from env/book-sources.json:
book_result = run_book_l1(book_entry, target_units=target_units)

# B) Snap any L3 text-rule anchor [a, b] (in global book seconds) to its full BGM envelope:
snapped = expand_bgm_envelope(
    kind="intro",                    # "intro" or "outro"
    anchor=[anchor_start, anchor_end],
    chapter_start=ch["start"],
    chapter_end=ch["end"],
    parts=ch["parts"],               # auto-loads cached 16kHz VAD + mel40 dB curve in <1ms!
    vad_segments=l2_vad_segments,    # optional: supplement with @asr-vad segments
    asr_words=l2_words,              # optional: [{start, end, text}] for double speech protection
    speech_margin_sec=0.15,
)
# -> {"start": ..., "end": ..., "relativeStart": ..., "relativeEnd": ..., "residualBgmSeconds": 0.0, "reasons": [...]}
```

### 3. CLI & Node.js CommonJS Interface

```bash
# Re-run full 6-book (120 edges) + 20-chapter M4B holdout (40 edges) benchmark:
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/acoustic/cli.py run-6books

# Run unit & integration test suite:
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/acoustic/test_acoustic.py
```

Node.js callers can `require('./index.cjs')` (`loadPrecomputed6Books()`, `runBook(bookId)`, `expandBgmEnvelope(req)`).

---

## Summary of L1 Results (`acoustic/l1-6books.json`)

| Book | Container | Selected Intros (10) | Selected Outros (10) | Holdout Intros (10) | Holdout Outros (10) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **大魏读书人** | 10 M4A | **10/10** (`8` full `~20.5s` + `2` prefix `13.65s`/`12.85s` on Ep 260/520) | **9/10** (`~10.1s` multi-cluster, `0.0s` rem BGM; Ep 1039 promo -> L2/L3) | — | — | Multi-cluster outro + pause-bounded prefix |
| **不让江山** | 10 M4A | **9/10** (`~16.5–17.25s`, Ep 000 楔子 -> L2/L3) | **9/10** (`~8.7–10.2s`, `0.0s` rem BGM; Ep 000 `none`) | — | — | `0` `"第X集"` overlaps |
| **异常生物见闻录** | 10 M4A | **10/10** (`~22.15–23.25s`, `0.0s` start) | **10/10** (`~12.1–12.5s`, `0.0s` rem BGM; v1 was `0/10`!) | — | — | `20/20` resolved by L1 alone |
| **深夜书屋** | 2 M4B | **7/10** (`3` drifted past `start` -> `drifted_outside`) | **9/10** (`m4b_split` + `full`; Ch 1564 最终章 promo -> L2/L3) | **8/10** (`2` drifted past `start`) | **10/10** (`9` to `ce`, `Ch175` stops at `-4.8s` before drifted Ep 175 title!) | Consecutive pairs coalesce with `0.000s` gap |
| **诡秘之主** | 2 M4B | **1/10** (`Ch2012` `[0..16.55s]`; variable/skit intros -> L2/L3) | **0/10** (all `none`, `0` false hits) | **1/10** (`Ch0131` `[0..17.15s]`) | **0/10** (`0` false hits) | Rejects unvoiced cliffhanger BGM |
| **宿命之环** | 10 MP3 | **2/10** (`prefix` `[0..15.75s]` on `002`/`003` before taglines) | **0/10** (all `none`, `0` false hits) | — | — | Live-acted intros handed to L2/L3 |

- **Total Selected-120**: `76` L1 hits (`55` true 0-ASR `l1Resolved=True` non-M4B edges + `4` non-M4B studio-prefix anchors + `17` M4B `hit=True, l1Resolved=False` cross-boundary template anchors).
- **Total Holdout-40**: `19` M4B `hit=True, l1Resolved=False` cross-boundary template anchors (`18/18` true studio template edges in 《深夜书屋》 + `1` in 《诡秘之主》, `0` false positives, `Ch262` `relativeEnd = 14.61s < 14.64s`).
