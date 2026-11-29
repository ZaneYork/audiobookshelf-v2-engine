# Production Python Worker Bridge (`bridge/`)

`bridge/v2_boundary_worker.py` is a low-priority (`nice 10`), offline-sandboxed, persistent UTF-8 JSON-lines (`stdin` -> `stdout`) worker wrapping Phase 1's verified `acoustic/`, `asr/`, and `engine/` modules for Audiobookshelf Server (`server/boundaries/`).

## Key Properties

1. **Zero Network / Secret Access**: Blocks `AF_INET` / `AF_INET6` sockets at startup, forces `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`, verifies SHA-256 of pinned `SenseVoiceSmall` and `Paraformer-zh` weights, and redirects all third-party `stdout` output to `stderr` so JSONL framing is never corrupted.
2. **Lazy ASR Model Loading**: `ping`, `identity`, `match_rules`, and cached `recognize_book` / `assist_chapter` execute in `< 100ms` without loading ~1.8 GB PyTorch ASR weights until fresh L2 transcription is actually needed.
3. **Compact Single-File Per-Book Storage**: Persists `{cacheDir}/v2-book-cache-{sha256(bookId)[:24]}.json` (`0600` permissions, atomic write+rename) — 1 file per book instead of v1's 4,700+ fragmented files.
4. **Instant Manual-Edit Propagation & Withdrawal**: `manualOverrides.humanReferences` derives both high-priority L3 pinyin/syllable rules and single-chapter L1 `mel40` acoustic templates across sibling chapters, and immediately withdraws derived hits when the source edit is cleared or set to `none`.

## Operations

- `ping` / `identity`
- `recognize_book` (`emitProgress` streaming support, optional `unitIds` scope, `allowPhase1CacheSeed`)
- `assist_chapter` (book-absolute `words[i].start/end` + `vadSegments`, optional `transcribeIfMissing`)
- `match_rules` (`< 100ms` compilation & evaluation of `syllables` / `han-pattern` / `pinyin` / `text` + `manualOverrides`)
- `induce_prompt` (1-shot cluster LLM prompt builder & offline candidate rule validator)

## Running Tests

```bash
/Users/apple/Documents/abk/worktrees/v2-recon-20261124/env/funasr-venv/bin/python \
  /Users/apple/Documents/abk/worktrees/v2-recon-20261124/bridge/test_worker.py
```
