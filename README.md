# Audiobookshelf v2 Boundary Recognition Engine

Offline 3-tier Python recognition engine (`L1` multi-cluster acoustic discovery + `L2` VAD-segmented local FunASR + `L3` syllable/pinyin anchor DSL & BGM envelope snapping) used by `ZaneYork/audiobookshelf` via `bridge/v2_boundary_worker.py`.

## Layout

- `acoustic/` — Tier-1 `mel40` spectral fingerprinting, cross-chapter lag alignment, BGM envelope snapping
- `asr/` — Tier-2 16kHz Silero VAD chunking & local `SenseVoiceSmall` / `Paraformer-zh` word-timestamped ASR
- `engine/` — Tier-3 `pypinyin` syllable normalization, safe Anchor DSL, rule induction, M4B drift splitting, explicit `none` detection
- `bridge/` — Offline-sandboxed JSON-lines worker (`v2_boundary_worker.py`) invoked by Audiobookshelf Server
- `gold/`, `results/`, `verification/` — Reference vectors and benchmark verification artifacts

## Related Repositories

- Server & Web UI: `ZaneYork/audiobookshelf`
- Mobile App (Android / iOS): `ZaneYork/audiobookshelf-app`
