# Audiobook Intro/Outro Recognition Engine v2 (`engine/`)

## Overview

`engine/` implements the modular 3-tier audiobook intro/outro recognition engine (v2), replacing per-chapter multi-pass ASR + per-chapter LLM review with:

1. **Tier 1 (`@acoustic` L1)**: Multi-cluster cross-chapter acoustic template discovery & matching + 1-shot cluster semantic verification (`verify_l1_cluster_semantically`), resolving recurring studio intros/outros in O(ms) with **0 per-chapter ASR or LLM calls** and exact BGM boundaries.
2. **Tier 2 (`@asr-vad` L2)**: VAD-segmented 16kHz local FunASR word-timestamped transcription (`sensevoice-small` + `paraformer-zh` escalation) + cross-boundary M4B windows (`[boundary - 25s, boundary + 60s]`), eliminating unsegmented BGM hallucinations, negative CIF overhang token deletion, and cross-model greedy-argmax vetoes.
3. **Tier 3 (`engine/*` L3)**:
   - `text_norm.py`: NFKC + Traditional-to-Simplified + `pypinyin` heteronym-aware syllable extraction + spoken chapter announcement detector (`detect_chapter_markers`, including book-title prefix rollback so `"大魏读书人 第一集"` and `"深夜书屋 百日 番外"` are 100% preserved).
   - `anchor_dsl.py`: Data-only executable Anchor Rule DSL (`syllables`, `han-pattern`, `pinyin`, `text`) with `|` slot OR, `||` variants, `>>` start-to-end spans, `*` bounded syllable gaps + trailing digit-run capture (`{{number}}` / trailing `*` for QQ group numbers), and scaled edit tolerance (`>=5` slots: 1 edit, `>=8` slots: 2 edits). Zero `eval` or arbitrary regex execution.
   - `rule_induction.py`: Cluster-level rule induction (`build_album_rule_induction_prompt` for 1-call-per-book production LLM induction at ~2.1k tokens/book vs v1's 291.6k tokens/60 chapters, plus `induce_album_rules_local` for 0-network deterministic rule induction from 2–3 sample chapters with interior body negative verification).
   - `bgm_envelope.py`: Full BGM / non-speech envelope snapping (`start = chapter.start` unless genuine cold-open story precedes intro; `end = chapter.end` for `0.0s` residual outro BGM), post-intro character tagline & voice-actor/author subscription promo bounding, and strict anti-mid-sentence-cut fallback.
   - `m4b_drift.py`: M4B cross-chapter boundary stitching & splitting (`[outro_onset, ch_k.end]` + `[ch_{k+1}.start, intro_end]`) without false `欢迎收听` tail vetoes, plus seamless playback coalescing verification (`next.start <= prev.end + 0.08s`).
   - `none_detector.py`: Explicit `none` classification for bonus theme-music tracks (`诡秘之主0000-转运仪式主题音乐《灰雾之上》`), chapters opening directly with `"第X集"` / story, and story-ending chapters.
   - `boundary_policy.mjs` + `boundary_vectors_v2.json` + `test_boundary_policy.mjs`: Playback `BoundaryPolicy` with `COALESCE_EPSILON = 0.08` verified on 24 conformance scenarios.

## Running Unit & Conformance Tests

```bash
# Python engine unit tests
PYTHONPATH=/Users/apple/Documents/abk/worktrees/v2-recon-20261124 \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  -m unittest discover -s /Users/apple/Documents/abk/worktrees/v2-recon-20261124/engine -p "test_*.py" -v

# Playback BoundaryPolicy coalescing conformance vectors
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/bin/node \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/engine/test_boundary_policy.mjs
```
