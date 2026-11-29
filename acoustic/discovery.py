"""Multi-cluster cross-chapter acoustic template discovery & changepoint pinpointing.

Discovers repeated edge templates (supporting >=2 clusters per book, prefix clusters,
and M4B cross-boundary drifted transitions) with strict diversity, voiced-speech,
interior-body negative, and opposite-edge negative safety checks.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any

import numpy as np

from .envelope import merge_speech_intervals, speech_duration_in_span
from .fingerprint import EdgeWindow, STEP


@dataclasses.dataclass
class AcousticTemplate:
    template_id: str
    kind: str  # "intro" or "outro"
    tier: str  # "primary" (support >= 3, full L1 eligible) or "prefix" (support == 2 or prefix-only)
    cluster_index: int
    features: np.ndarray        # (L, 40) float32 centroid / representative normalized mel-40
    valid: np.ndarray           # (L,) bool
    rms_db: np.ndarray          # (L,) float32
    duration: float             # L * step (active template duration in seconds)
    active_frames: int
    voiced_seconds: float
    voiced_ratio: float
    speech_rel_bounds: tuple[float | None, float | None]  # (first_vad_rel, last_vad_rel) in [0..duration]
    support_unit_ids: list[str]
    support_count: int
    mean_support_similarity: float
    representative_unit_id: str
    representative_range: tuple[float, float]  # [start, end] in source seconds on representative
    is_m4b: bool = False
    step: float = STEP

    @property
    def num_frames(self) -> int:
        return int(self.features.shape[0])

    def to_dict(self, include_features: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "templateId": self.template_id,
            "kind": self.kind,
            "tier": self.tier,
            "clusterIndex": self.cluster_index,
            "duration": round(self.duration, 3),
            "numFrames": self.num_frames,
            "activeFrames": self.active_frames,
            "voicedSeconds": round(self.voiced_seconds, 3),
            "voicedRatio": round(self.voiced_ratio, 3),
            "speechRelBounds": [
                round(self.speech_rel_bounds[0], 3) if self.speech_rel_bounds[0] is not None else None,
                round(self.speech_rel_bounds[1], 3) if self.speech_rel_bounds[1] is not None else None,
            ],
            "supportCount": self.support_count,
            "supportUnitIds": self.support_unit_ids,
            "meanSupportSimilarity": round(self.mean_support_similarity, 4),
            "representativeUnitId": self.representative_unit_id,
            "representativeRange": [round(self.representative_range[0], 3), round(self.representative_range[1], 3)],
            "isM4b": self.is_m4b,
            "step": self.step,
        }
        if include_features:
            out["features"] = [
                [round(float(v), 6) for v in self.features[i]] if self.valid[i] else None
                for i in range(self.num_frames)
            ]
        return out


def jitter_frame_similarity(
    fa: np.ndarray,
    va: np.ndarray,
    fb: np.ndarray,
    vb: np.ndarray,
    offset_b: int,
    jitter: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compare `fa[0:L]` against `fb[offset_b : offset_b + L]` with +-`jitter` frame tolerance.

    Returns:
        sim: (L,) float32 similarity on active frames (0.0 if one active & one silent; 0.0 placeholder on both_silent)
        both_active: (L,) bool (`va[i]` and at least one jitter neighbor `vb[j]`)
        both_silent: (L,) bool (`~va[i]` and `~vb[offset_b + i]`)
    """
    L = len(fa)
    tb = len(fb)
    sim = np.full((L,), -1.0, dtype=np.float32)
    both_active = np.zeros((L,), dtype=np.bool_)
    idx_base = np.arange(L) + offset_b
    in_bounds_0 = (idx_base >= 0) & (idx_base < tb)
    vb_0 = np.zeros((L,), dtype=np.bool_)
    vb_0[in_bounds_0] = vb[idx_base[in_bounds_0]]
    both_silent = (~va) & (~vb_0) & in_bounds_0

    for d in range(-jitter, jitter + 1):
        j = idx_base + d
        mask = (j >= 0) & (j < tb) & va
        if not np.any(mask):
            continue
        j_valid = j[mask]
        active_pair = vb[j_valid]
        dots = np.zeros((len(j_valid),), dtype=np.float32)
        if np.any(active_pair):
            a_sub = fa[mask][active_pair]
            b_sub = fb[j_valid][active_pair]
            dots[active_pair] = np.sum(a_sub * b_sub, axis=1)
        cur = sim[mask]
        better = dots > cur
        cur[better] = dots[better]
        sim[mask] = cur
        ba_sub = both_active[mask]
        ba_sub |= active_pair
        both_active[mask] = ba_sub

    sim = np.where(both_active, np.clip(sim, -1.0, 1.0), 0.0)
    return sim, both_active, both_silent


def score_template_at_offset(
    t_feats: np.ndarray,
    t_valid: np.ndarray,
    t_db: np.ndarray,
    w_feats: np.ndarray,
    w_valid: np.ndarray,
    w_db: np.ndarray,
    offset: int,
    min_mean_cos: float = 0.83,
    max_bad_frac: float = 0.16,
    bad_thresh: float = 0.70,
) -> dict[str, float] | None:
    """Evaluate how well template `t` matches window `w` starting at `offset`."""
    L = len(t_feats)
    if offset < 0 or offset + L > len(w_feats):
        return None
    sim, both_active, both_silent = jitter_frame_similarity(t_feats, t_valid, w_feats, w_valid, offset, jitter=1)
    t_loud = t_valid & (t_db > -58.0)
    n_loud = int(np.sum(t_loud))
    if n_loud < 20:
        return None

    # On frames where template has real sound (`t_loud`), target must also match!
    loud_scores = np.where(both_active[t_loud], sim[t_loud], 0.0)
    mean_cos = float(np.mean(loud_scores))
    if mean_cos < min_mean_cos:
        return None

    bad_count = int(np.sum(loud_scores < bad_thresh))
    bad_frac = bad_count / float(n_loud)
    if bad_frac > max_bad_frac:
        return None

    # Also verify first 2.0s and last 2.0s of active template don't completely fall off (<0.72)
    loud_idx = np.flatnonzero(t_loud)
    head_n = min(18, len(loud_idx))
    tail_n = min(18, len(loud_idx))
    head_cos = float(np.mean(loud_scores[:head_n]))
    tail_cos = float(np.mean(loud_scores[-tail_n:]))
    if head_cos < 0.72 or tail_cos < 0.72:
        return None

    return {
        "offset": offset,
        "meanCos": mean_cos,
        "badFrac": bad_frac,
        "headCos": head_cos,
        "tailCos": tail_cos,
        "activeFrames": n_loud,
    }


def best_template_match_in_window(
    template: AcousticTemplate | tuple[np.ndarray, np.ndarray, np.ndarray],
    window: EdgeWindow,
    min_offset: int = 0,
    max_offset: int | None = None,
    min_mean_cos: float = 0.83,
    max_bad_frac: float = 0.16,
) -> dict[str, Any] | None:
    if isinstance(template, AcousticTemplate):
        tf, tv, tdb = template.features, template.valid, template.rms_db
    else:
        tf, tv, tdb = template
    L = len(tf)
    if max_offset is None:
        max_offset = len(window.features) - L
    lo = max(0, min_offset)
    hi = min(len(window.features) - L, max_offset)
    if hi < lo:
        return None

    # Fast vectorized stride-1 screen across all integer offsets (never skip odd 100ms offsets!)
    t_loud = tv & (tdb > -58.0)
    n_loud = max(1, int(np.sum(t_loud)))
    tf_masked = np.where(t_loud[:, None], tf, 0.0)
    candidates: list[int] = []
    for off in range(lo, hi + 1):
        sub_w = window.features[off : off + L]
        raw_cos = float(np.sum(tf_masked * sub_w)) / n_loud
        if raw_cos >= min_mean_cos - 0.18:
            candidates.append(off)

    best: dict[str, Any] | None = None
    for off in candidates:
        sc = score_template_at_offset(
            tf, tv, tdb,
            window.features, window.valid, window.rms_db,
            off,
            min_mean_cos=min_mean_cos,
            max_bad_frac=max_bad_frac,
        )
        if sc is not None and (best is None or sc["meanCos"] > best["meanCos"]):
            best = {
                **sc,
                "start": window.frame_to_time(off),
                "end": window.frame_to_time(off + L),
            }
    return best


def find_all_template_matches_in_window(
    template: AcousticTemplate,
    window: EdgeWindow,
    min_mean_cos: float = 0.84,
    max_bad_frac: float = 0.16,
) -> list[dict[str, Any]]:
    """Find all non-overlapping occurrences of `template` inside `window` (for M4B boundary search)."""
    L = template.num_frames
    hi = window.num_frames - L
    if hi < 0:
        return []
    scored: list[dict[str, Any]] = []
    t_loud = template.valid & (template.rms_db > -58.0)
    n_loud = max(1, int(np.sum(t_loud)))
    tf_masked = np.where(t_loud[:, None], template.features, 0.0)
    for off in range(0, hi + 1):
        raw_cos = float(np.sum(tf_masked * window.features[off : off + L])) / n_loud
        if raw_cos < min_mean_cos - 0.13:
            continue
        sc = score_template_at_offset(
            template.features, template.valid, template.rms_db,
            window.features, window.valid, window.rms_db,
            off,
            min_mean_cos=min_mean_cos,
            max_bad_frac=max_bad_frac,
        )
        if sc is not None:
            scored.append({
                **sc,
                "templateId": template.template_id,
                "templateKind": template.kind,
                "start": window.frame_to_time(off),
                "end": window.frame_to_time(off + L),
            })
    scored.sort(key=lambda x: -x["meanCos"])
    chosen: list[dict[str, Any]] = []
    for hit in scored:
        if any(abs(hit["offset"] - c["offset"]) < max(20, L // 2) for c in chosen):
            continue
        chosen.append(hit)
    chosen.sort(key=lambda x: x["start"])
    return chosen


def check_diversity_and_voice(
    win: EdgeWindow,
    s_frame: int,
    e_frame: int,
    min_duration: float = 3.0,
    min_voiced_sec: float = 1.2,
    min_voiced_ratio: float = 0.15,
) -> dict[str, Any] | None:
    """Verify spectral diversity (not silence/hum/drone) and voiced speech presence."""
    L = e_frame - s_frame
    dur = L * win.step
    if dur < min_duration - 1e-6:
        return None
    sub_valid = win.valid[s_frame:e_frame] & (win.rms_db[s_frame:e_frame] > -60.0)
    n_active = int(np.sum(sub_valid))
    if n_active < 22:
        return None
    sub_flux = win.spectral_flux[s_frame:e_frame][sub_valid]
    changing_frac = float(np.mean(sub_flux > 0.005))
    if changing_frac < 0.15:
        return None
    sub_feats = win.features[s_frame:e_frame][sub_valid]
    feat_std = float(np.mean(np.std(sub_feats, axis=0)))
    if feat_std < 0.038:
        return None

    t0 = win.frame_to_time(s_frame)
    t1 = win.frame_to_time(e_frame)
    speech_ivs = merge_speech_intervals(win.vad_segments)
    voiced_sec = speech_duration_in_span(speech_ivs, t0, t1)
    voiced_ratio = voiced_sec / max(dur, 1e-6)
    if voiced_sec < min_voiced_sec or voiced_ratio < min_voiced_ratio:
        return None

    overlapping = [
        (max(t0, s) - t0, min(t1, e) - t0)
        for s, e in speech_ivs
        if min(t1, e) > max(t0, s) + 0.08
    ]
    speech_bounds = (overlapping[0][0], overlapping[-1][1]) if overlapping else (None, None)
    return {
        "duration": dur,
        "activeFrames": n_active,
        "changingFrac": changing_frac,
        "featStd": feat_std,
        "voicedSeconds": voiced_sec,
        "voicedRatio": voiced_ratio,
        "speechRelBounds": speech_bounds,
    }


def _split_at_internal_dead_splices(
    win_a: EdgeWindow,
    win_b: EdgeWindow,
    s: int,
    e: int,
    lag: int,
    min_sub_frames: int = 30,
    min_splice_frames: int = 7,
    splice_db: float = -65.0,
) -> list[tuple[int, int]]:
    """Split concatenated M4B `[outro + dead_silence + intro]` blocks into atomic templates."""
    if e - s < 2 * min_sub_frames + min_splice_frames:
        return [(s, e)]
    db_a = win_a.rms_db[s:e]
    db_b = win_b.rms_db[s + lag : e + lag]
    max_db = np.maximum(db_a, db_b)
    silent = max_db < splice_db

    # Find longest internal dead-silence run inside [s + min_sub_frames .. e - min_sub_frames]
    best_run = (0, -1, -1)
    i = min_sub_frames
    limit = (e - s) - min_sub_frames
    while i < limit:
        if not silent[i]:
            i += 1
            continue
        j = i + 1
        while j < (e - s) and silent[j]:
            j += 1
        # Expand to full silent run around i..j
        ii = i
        while ii > 0 and silent[ii - 1]:
            ii -= 1
        if ii >= min_sub_frames and (e - s) - j >= min_sub_frames and (j - ii) >= min_splice_frames:
            if (j - ii) > best_run[0]:
                best_run = (j - ii, s + ii, s + j)
        i = j

    if best_run[0] >= min_splice_frames:
        _, g0, g1 = best_run
        return (
            _split_at_internal_dead_splices(win_a, win_b, s, g0, lag, min_sub_frames, min_splice_frames, splice_db)
            + _split_at_internal_dead_splices(win_a, win_b, g1, e, lag, min_sub_frames, min_splice_frames, splice_db)
        )
    return [(s, e)]


def _extract_segments_for_pair_at_lag(
    win_a: EdgeWindow,
    win_b: EdgeWindow,
    lag: int,
    is_m4b: bool,
) -> list[tuple[int, int, float]]:
    """Extract crisp active shared segments `(s_frame, e_frame, mean_cos)` in `win_a` for `lag`."""
    ta = win_a.num_frames
    tb = win_b.num_frames
    i0 = max(0, -lag)
    i1 = min(ta, tb - lag)
    if i1 - i0 < 30:
        return []

    fa = win_a.features[i0:i1]
    va = win_a.valid[i0:i1]
    fb = win_b.features
    vb = win_b.valid
    sim, both_active, both_silent = jitter_frame_similarity(fa, va, fb, vb, i0 + lag, jitter=1)

    dba = win_a.rms_db[i0:i1]
    dbb = win_b.rms_db[i0 + lag : i1 + lag]
    loud_either = (dba > -60.0) | (dbb > -60.0)
    good = both_active & (sim >= 0.77) & (dba > -62.0) & (dbb > -62.0)
    neutral_pause = (~loud_either) | (both_silent & (np.maximum(dba, dbb) < -58.0))

    # Bridge short dips (<= 4 frames = 0.4s) or shared breath pauses (<= 13 frames = 1.3s)
    # ONLY when both sides have sustained matching audio (>= 18 frames if pause >= 5 frames,
    # preventing bridging post-intro silence onto a single shared syllable like "第"!).
    n = i1 - i0
    bridged = good.copy()
    idx = 0
    while idx < n:
        if bridged[idx]:
            idx += 1
            continue
        j = idx
        while j < n and not bridged[j]:
            j += 1
        gap = j - idx
        if idx > 0 and j < n:
            if gap <= 4:
                bridged[idx:j] = True
            elif gap <= 13 and np.mean(neutral_pause[idx:j]) >= 0.75:
                left_good = int(np.sum(good[max(0, idx - 25) : idx]))
                right_good = int(np.sum(good[j : min(n, j + 25)]))
                if left_good >= 15 and right_good >= 18:
                    bridged[idx:j] = True
        idx = j

    results: list[tuple[int, int, float]] = []
    idx = 0
    while idx < n:
        if not bridged[idx]:
            idx += 1
            continue
        j = idx + 1
        while j < n and bridged[j]:
            j += 1
        # Raw span in local [0..n) is [idx, j) -> convert to win_a frame indices [s0, e0)
        s0 = i0 + idx
        e0 = i0 + j
        for sub_s, sub_e in _split_at_internal_dead_splices(win_a, win_b, s0, e0, lag):
            # Trim silent or low-similarity boundary frames tightly
            while sub_s < sub_e:
                loc = sub_s - i0
                if both_active[loc] and sim[loc] >= 0.78 and dba[loc] > -60.0 and dbb[loc] > -60.0:
                    break
                sub_s += 1
            while sub_e > sub_s:
                loc = sub_e - 1 - i0
                if both_active[loc] and sim[loc] >= 0.78 and dba[loc] > -60.0 and dbb[loc] > -60.0:
                    break
                sub_e -= 1
            if sub_e - sub_s < 30:
                continue
            loc_s = sub_s - i0
            loc_e = sub_e - i0
            act_mask = both_active[loc_s:loc_e] & (dba[loc_s:loc_e] > -58.0)
            if int(np.sum(act_mask)) < 22:
                continue
            mean_c = float(np.mean(sim[loc_s:loc_e][act_mask]))
            if mean_c < 0.83:
                continue

            # Witnessed transition check: adjacent story region (when inside overlap) must drop in similarity!
            witness_ok = False
            # Check right side (after sub_e, scanning up to 9.5s to cross post-intro pauses)
            right_act = []
            for k in range(loc_e + 2, min(n, loc_e + 95)):
                if loud_either[k]:
                    right_act.append(float(sim[k]) if both_active[k] else 0.0)
                    if len(right_act) >= 20:
                        break
            # Check left side (before sub_s, scanning up to 9.5s to cross pre-outro pauses)
            left_act = []
            for k in range(loc_s - 3, max(-1, loc_s - 96), -1):
                if loud_either[k]:
                    left_act.append(float(sim[k]) if both_active[k] else 0.0)
                    if len(left_act) >= 20:
                        break

            if is_m4b:
                # Reject proposals truncated by a mid-stream extraction boundary
                clipped_left = sub_s <= 1 and (win_a.window_start < win_a.chapter_start - 1.0)
                clipped_right = sub_e >= ta - 1 and (win_a.window_end > win_a.chapter_end + 1.0)
                if clipped_left or clipped_right:
                    continue
                if (len(right_act) >= 10 and np.mean(right_act) < 0.66) or (len(left_act) >= 10 and np.mean(left_act) < 0.66):
                    witness_ok = True
            elif win_a.kind == "intro":
                if len(right_act) >= 10 and np.mean(right_act) < 0.66:
                    witness_ok = True
            else:
                if len(left_act) >= 10 and np.mean(left_act) < 0.66:
                    witness_ok = True

            if witness_ok:
                results.append((sub_s, sub_e, mean_c))
        idx = j

    return results


def find_pairwise_candidates(
    win_a: EdgeWindow,
    win_b: EdgeWindow,
    is_m4b: bool = False,
) -> list[tuple[int, int, float]]:
    """Search lags between `win_a` and `win_b` to extract candidate shared segments in `win_a`."""
    max_lag = 400 if is_m4b else 55
    ta, tb = win_a.num_frames, win_b.num_frames
    if ta < 30 or tb < 30:
        return []

    # Fast vectorized lag screen: for every lag in [-max_lag, max_lag], find peak 3.0s (30-frame) dot sum
    fa = np.where((win_a.valid & (win_a.rms_db > -58.0))[:, None], win_a.features, 0.0)
    fb = np.where((win_b.valid & (win_b.rms_db > -58.0))[:, None], win_b.features, 0.0)

    lag_scores: list[tuple[float, int]] = []
    win_len = 30
    for lag in range(-max_lag, max_lag + 1):
        i0 = max(0, -lag)
        i1 = min(ta, tb - lag)
        if i1 - i0 < win_len:
            continue
        dots = np.sum(fa[i0:i1] * fb[i0 + lag : i1 + lag], axis=1)
        csum = np.concatenate([[0.0], np.cumsum(dots)])
        w_means = (csum[win_len:] - csum[:-win_len]) / float(win_len)
        peak = float(np.max(w_means))
        if peak >= 0.72:
            lag_scores.append((peak, lag))

    if not lag_scores:
        return []
    lag_scores.sort(key=lambda x: -x[0])

    # Keep up to 3 distinct lag peaks separated by >= 8 frames
    picked_lags: list[int] = []
    for _, lg in lag_scores:
        if all(abs(lg - prev) >= 8 for prev in picked_lags):
            # Fine-tune +-1 frame around lg
            best_lg = lg
            best_sc = -1.0
            for d in (-1, 0, 1):
                cand_lg = lg + d
                i0 = max(0, -cand_lg)
                i1 = min(ta, tb - cand_lg)
                if i1 - i0 < win_len:
                    continue
                dots = np.sum(fa[i0:i1] * fb[i0 + cand_lg : i1 + cand_lg], axis=1)
                csum = np.concatenate([[0.0], np.cumsum(dots)])
                sc = float(np.max((csum[win_len:] - csum[:-win_len]) / float(win_len)))
                if sc > best_sc:
                    best_sc = sc
                    best_lg = cand_lg
            picked_lags.append(best_lg)
            if len(picked_lags) >= 3:
                break

    segments: list[tuple[int, int, float]] = []
    for lg in picked_lags:
        segments.extend(_extract_segments_for_pair_at_lag(win_a, win_b, lg, is_m4b=is_m4b))
    return segments


def is_body_and_opposite_safe(
    cand_tuple: tuple[np.ndarray, np.ndarray, np.ndarray],
    cand_kind: str,
    interior_windows: list[EdgeWindow],
    opposite_windows: list[EdgeWindow],
    is_m4b: bool,
) -> bool:
    """Verify template never matches mid-chapter story speech or (for non-M4B) opposite edges."""
    for iw in interior_windows:
        hit = best_template_match_in_window(
            cand_tuple, iw, min_mean_cos=0.77, max_bad_frac=0.22
        )
        if hit is not None:
            return False

    if not is_m4b and opposite_windows:
        opp_hits = 0
        for ow in opposite_windows:
            hit = best_template_match_in_window(
                cand_tuple, ow, min_mean_cos=0.80, max_bad_frac=0.20
            )
            if hit is not None:
                opp_hits += 1
                if opp_hits >= 2:
                    return False
    return True


def _infer_m4b_template_roles(
    templates: list[AcousticTemplate],
    intro_windows: list[EdgeWindow],
    outro_windows: list[EdgeWindow],
) -> None:
    """Assign canonical `intro` vs `outro` kind to atomic M4B templates using boundary order & track edges."""
    if not templates:
        return
    all_wins = intro_windows + outro_windows
    for idx_t, t in enumerate(templates):
        intro_votes = 0
        outro_votes = 0
        for w in intro_windows:
            # At exact volume start (window_start == chapter_start), no previous chapter exists!
            if abs(w.window_start - w.chapter_start) < 0.2:
                h = best_template_match_in_window(t, w, min_offset=0, max_offset=min(80, w.num_frames - t.num_frames), min_mean_cos=0.84)
                if h is not None:
                    intro_votes += 3
        for w in outro_windows:
            # At exact volume end (window_end == chapter_end), no next chapter exists!
            if abs(w.window_end - w.chapter_end) < 0.2:
                lo = max(0, w.num_frames - t.num_frames - 80)
                h = best_template_match_in_window(t, w, min_offset=lo, max_offset=w.num_frames - t.num_frames, min_mean_cos=0.84)
                if h is not None:
                    outro_votes += 3
            else:
                # If matched strictly after chapter_end in a cross-boundary outro window, it's next chapter's intro!
                h_after = best_template_match_in_window(t, w, min_mean_cos=0.85)
                if h_after is not None and h_after["start"] >= w.chapter_end - 0.1:
                    intro_votes += 2

        # Also check relative ordering whenever two distinct templates co-occur in the same boundary window!
        for u_idx, other in enumerate(templates):
            if u_idx == idx_t:
                continue
            for w in all_wins:
                h_self = best_template_match_in_window(t, w, min_mean_cos=0.85)
                h_other = best_template_match_in_window(other, w, min_mean_cos=0.85)
                if h_self and h_other and abs(h_self["offset"] - h_other["offset"]) >= 25:
                    if 0.0 <= h_other["start"] - h_self["end"] <= 4.5:
                        outro_votes += 2  # self precedes other across inter-chapter splice -> self is outro!
                    elif 0.0 <= h_self["start"] - h_other["end"] <= 4.5:
                        intro_votes += 2  # other precedes self across inter-chapter splice -> self is intro!

        if intro_votes > outro_votes:
            t.kind = "intro"
        elif outro_votes > intro_votes:
            t.kind = "outro"


def discover_book_templates(
    intro_windows: list[EdgeWindow],
    outro_windows: list[EdgeWindow],
    interior_windows: list[EdgeWindow],
    is_m4b: bool = False,
    min_primary_support: int = 3,
    allow_secondary_clusters: bool = True,
) -> dict[str, list[AcousticTemplate]]:
    """Discover multi-cluster intro & outro acoustic templates across sampled book chapters."""
    n_chapters = len({w.unit_id for w in intro_windows + outro_windows})
    eff_primary = min_primary_support if n_chapters >= 5 else max(2, n_chapters)

    discovered_all: list[AcousticTemplate] = []

    for kind, edge_wins, opp_wins in [
        ("intro", intro_windows, outro_windows),
        ("outro", outro_windows, intro_windows),
    ]:
        # Deduplicate by unit_id
        uniq_wins = list({w.unit_id: w for w in edge_wins}.values())
        if len(uniq_wins) < 2:
            continue

        raw_proposals: list[dict[str, Any]] = []
        for a_idx in range(len(uniq_wins)):
            wa = uniq_wins[a_idx]
            for b_idx in range(a_idx + 1, len(uniq_wins)):
                wb = uniq_wins[b_idx]
                segs = find_pairwise_candidates(wa, wb, is_m4b=is_m4b)
                for s_frame, e_frame, pair_cos in segs:
                    t_s = wa.frame_to_time(s_frame)
                    t_e = wa.frame_to_time(e_frame)
                    # Non-M4B edge anchoring check
                    if not is_m4b:
                        if kind == "intro" and (t_s - wa.chapter_start) > 6.0:
                            continue
                        if kind == "outro" and (wa.chapter_end - t_e) > 7.0:
                            continue

                    qual = check_diversity_and_voice(wa, s_frame, e_frame)
                    if qual is None:
                        continue

                    # Deduplicate near-identical proposals on same representative window
                    if any(
                        p["rep_win"].unit_id == wa.unit_id
                        and abs(p["s_frame"] - s_frame) <= 4
                        and abs(p["e_frame"] - e_frame) <= 4
                        for p in raw_proposals
                    ):
                        continue

                    raw_proposals.append({
                        "rep_win": wa,
                        "s_frame": s_frame,
                        "e_frame": e_frame,
                        "pair_cos": pair_cos,
                        "qual": qual,
                    })

        # Evaluate support & negative safety for each proposal
        scored_proposals: list[dict[str, Any]] = []
        for prop in raw_proposals:
            wa: EdgeWindow = prop["rep_win"]
            sf, ef = prop["s_frame"], prop["e_frame"]
            tf = wa.features[sf:ef].copy()
            tv = wa.valid[sf:ef].copy()
            tdb = wa.rms_db[sf:ef].copy()
            cand_tuple = (tf, tv, tdb)

            if not is_body_and_opposite_safe(cand_tuple, kind, interior_windows, opp_wins, is_m4b=is_m4b):
                continue

            # Measure support across all sampled windows of this kind
            L = ef - sf
            support_hits: list[tuple[str, dict[str, Any], EdgeWindow]] = []
            for w in uniq_wins:
                if is_m4b:
                    lo, hi = 0, w.num_frames - L
                elif kind == "intro":
                    lo, hi = 0, min(65, w.num_frames - L)
                else:
                    lo, hi = max(0, w.num_frames - L - 70), w.num_frames - L
                hit = best_template_match_in_window(
                    cand_tuple, w, min_offset=lo, max_offset=hi, min_mean_cos=0.83, max_bad_frac=0.16
                )
                if hit is not None:
                    support_hits.append((w.unit_id, hit, w))

            sup_count = len(support_hits)
            if sup_count < 2:
                continue
            mean_sim = float(np.mean([h[1]["meanCos"] for h in support_hits]))
            if sup_count == 2 and (not allow_secondary_clusters or mean_sim < 0.87 or prop["qual"]["duration"] < 5.0 or is_m4b):
                continue

            # Build normalized centroid features across top supporting windows for higher SNR!
            accum = np.zeros_like(tf, dtype=np.float64)
            valid_counts = np.zeros((L,), dtype=np.int32)
            for _, h, sw in support_hits:
                off = int(h["offset"])
                sub_f = sw.features[off : off + L]
                sub_v = sw.valid[off : off + L]
                accum[sub_v] += sub_f[sub_v]
                valid_counts[sub_v] += 1
            centroid_valid = valid_counts >= max(1, sup_count // 2)
            centroid = np.zeros_like(tf, dtype=np.float32)
            norms = np.linalg.norm(accum[centroid_valid], axis=1, keepdims=True)
            good_n = norms[:, 0] > 1e-6
            idx_cv = np.flatnonzero(centroid_valid)
            centroid[idx_cv[good_n]] = (accum[idx_cv[good_n]] / norms[good_n]).astype(np.float32)
            centroid_valid = np.zeros((L,), dtype=np.bool_)
            centroid_valid[idx_cv[good_n]] = True

            # Verify centroid also passes interior negative check
            if not is_body_and_opposite_safe((centroid, centroid_valid, tdb), kind, interior_windows, opp_wins, is_m4b=is_m4b):
                continue

            rank_score = sup_count * (prop["qual"]["duration"] ** 0.45) * (mean_sim ** 2)
            scored_proposals.append({
                "kind": kind,
                "centroid": centroid,
                "valid": centroid_valid,
                "rms_db": tdb,
                "qual": prop["qual"],
                "support_ids": [h[0] for h in support_hits],
                "support_count": sup_count,
                "mean_sim": mean_sim,
                "rep_unit_id": wa.unit_id,
                "rep_range": (wa.frame_to_time(sf), wa.frame_to_time(ef)),
                "rank_score": rank_score,
            })

        scored_proposals.sort(key=lambda x: -x["rank_score"])

        # Greedily select distinct multi-cluster templates!
        covered_units: set[str] = set()
        selected_for_kind: list[AcousticTemplate] = []
        for sp in scored_proposals:
            sup_set = set(sp["support_ids"])
            new_units = sup_set - covered_units
            # Check if acoustically redundant with an already-selected template of similar length
            is_dup = False
            for existing in selected_for_kind:
                ratio = min(existing.duration, sp["qual"]["duration"]) / max(existing.duration, sp["qual"]["duration"])
                if ratio >= 0.82:
                    # Check direct similarity between centroids
                    L_min = min(existing.num_frames, len(sp["centroid"]))
                    max_d = abs(existing.num_frames - len(sp["centroid"])) + 6
                    best_c = 0.0
                    for d in range(-6, max_d + 1):
                        i0 = max(0, -d)
                        i1 = min(existing.num_frames, len(sp["centroid"]) - d)
                        if i1 - i0 >= max(20, int(0.75 * L_min)):
                            c = float(np.mean(np.sum(existing.features[i0:i1] * sp["centroid"][i0 + d : i1 + d], axis=1)))
                            if c > best_c:
                                best_c = c
                    if best_c >= 0.86:
                        is_dup = True
                        break
            if is_dup:
                continue
            if len(new_units) == 0 and len(selected_for_kind) > 0:
                continue

            tier = "primary" if sp["support_count"] >= eff_primary else "prefix"
            tid_payload = json.dumps([
                kind, tier, round(sp["qual"]["duration"], 2), sp["rep_unit_id"],
                [round(x, 2) for x in sp["rep_range"]],
            ])
            tid = f"tmpl-{kind[:3]}-{hashlib.sha256(tid_payload.encode()).hexdigest()[:12]}"
            tmpl = AcousticTemplate(
                template_id=tid,
                kind=kind,
                tier=tier,
                cluster_index=len(selected_for_kind),
                features=sp["centroid"],
                valid=sp["valid"],
                rms_db=sp["rms_db"],
                duration=float(sp["qual"]["duration"]),
                active_frames=int(sp["qual"]["activeFrames"]),
                voiced_seconds=float(sp["qual"]["voicedSeconds"]),
                voiced_ratio=float(sp["qual"]["voicedRatio"]),
                speech_rel_bounds=sp["qual"]["speechRelBounds"],
                support_unit_ids=sp["support_ids"],
                support_count=sp["support_count"],
                mean_support_similarity=sp["mean_sim"],
                representative_unit_id=sp["rep_unit_id"],
                representative_range=sp["rep_range"],
                is_m4b=is_m4b,
            )
            selected_for_kind.append(tmpl)
            if tier == "primary":
                covered_units |= sup_set
            if len(selected_for_kind) >= 4:
                break

        discovered_all.extend(selected_for_kind)

    if is_m4b and discovered_all:
        # Deduplicate atomic M4B templates discovered from both intro_windows and outro_windows
        _infer_m4b_template_roles(discovered_all, intro_windows, outro_windows)
        deduped_m4b: list[AcousticTemplate] = []
        discovered_all.sort(key=lambda t: (-t.support_count, -t.mean_support_similarity, -t.duration))
        for t in discovered_all:
            dup = False
            for ex in deduped_m4b:
                ratio = min(ex.duration, t.duration) / max(ex.duration, t.duration)
                if ratio >= 0.80:
                    max_d = abs(ex.num_frames - t.num_frames) + 8
                    best_c = 0.0
                    for d in range(-8, max_d + 1):
                        i0 = max(0, -d)
                        i1 = min(ex.num_frames, t.num_frames - d)
                        if i1 - i0 >= 25:
                            c = float(np.mean(np.sum(ex.features[i0:i1] * t.features[i0 + d : i1 + d], axis=1)))
                            if c > best_c:
                                best_c = c
                    if best_c >= 0.84:
                        dup = True
                        break
            if not dup:
                deduped_m4b.append(t)
        discovered_all = deduped_m4b

    by_kind: dict[str, list[AcousticTemplate]] = {"intro": [], "outro": []}
    for t in discovered_all:
        t.cluster_index = len(by_kind[t.kind])
        by_kind[t.kind].append(t)
    return by_kind
