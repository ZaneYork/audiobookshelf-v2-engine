"""L1 Multi-Cluster Acoustic Template & BGM Envelope Engine (`acoustic`)."""
from .discovery import (
    AcousticTemplate,
    best_template_match_in_window,
    check_diversity_and_voice,
    discover_book_templates,
    find_all_template_matches_in_window,
    is_body_and_opposite_safe,
)
from .envelope import expand_bgm_envelope, merge_speech_intervals, speech_duration_in_span
from .fingerprint import (
    DEFAULT_CACHE_DIR,
    STEP,
    EdgeWindow,
    compute_vad_segments_16k,
    decode_pcm16,
    extract_edge_window,
    from_cached_mel40,
    spectral_fingerprint,
)
from .matcher import (
    is_book_m4b,
    match_m4b_edge,
    match_standard_edge,
    run_book_l1,
    select_discovery_chapters,
)

__all__ = [
    "STEP",
    "DEFAULT_CACHE_DIR",
    "EdgeWindow",
    "AcousticTemplate",
    "spectral_fingerprint",
    "decode_pcm16",
    "compute_vad_segments_16k",
    "extract_edge_window",
    "from_cached_mel40",
    "expand_bgm_envelope",
    "merge_speech_intervals",
    "speech_duration_in_span",
    "discover_book_templates",
    "best_template_match_in_window",
    "find_all_template_matches_in_window",
    "check_diversity_and_voice",
    "is_body_and_opposite_safe",
    "match_standard_edge",
    "match_m4b_edge",
    "run_book_l1",
    "select_discovery_chapters",
    "is_book_m4b",
]
