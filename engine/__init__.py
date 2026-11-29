"""Audiobook Intro/Outro Recognition Engine v2.

Three-tier architecture:
- Tier 1 (L1): Multi-cluster cross-chapter acoustic template matching + BGM envelope.
- Tier 2 (L2): VAD-segmented local FunASR word-timestamped transcription.
- Tier 3 (L3): Cluster-level induced & reference Anchor DSL + post-intro block handler
  + VAD BGM envelope + M4B cross-chapter drift splitter + explicit `none` detector.
"""

ENGINE_VERSION = "v2.0.0"
