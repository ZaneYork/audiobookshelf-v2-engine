#!/usr/bin/env python3
"""Unit & real-audio integration tests for the L1 Acoustic Template & BGM Envelope Engine."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from acoustic import (
    EdgeWindow,
    check_diversity_and_voice,
    discover_book_templates,
    expand_bgm_envelope,
    from_cached_mel40,
    is_body_and_opposite_safe,
    match_standard_edge,
    spectral_fingerprint,
)
from acoustic.fingerprint import resolve_ffmpeg

ACOUSTIC_DIR = Path(__file__).resolve().parent
L1_6BOOKS_JSON = ACOUSTIC_DIR / "l1-6books.json"
BDIR = Path("/Users/apple/Documents/abk/private-formal-abs/metadata/boundaries")
SDIR = Path("/Users/apple/Documents/abk/private-formal-abs/sample-library/stage31")


def _make_synthetic_pattern(seed: int, n_frames: int, db_level: float = -22.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=(n_frames, 40)).astype(np.float32)
    # Smooth slightly in time so it looks like speech/music modulation, not white noise, while diverse
    raw[1:] = 0.55 * raw[1:] + 0.45 * raw[:-1]
    raw -= np.mean(raw, axis=1, keepdims=True)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    feats = raw / np.maximum(norms, 1e-6)
    valid = np.ones((n_frames,), dtype=np.bool_)
    rms_db = np.full((n_frames,), db_level, dtype=np.float32)
    return feats, valid, rms_db


def _build_window(
    unit_id: str,
    kind: str,
    cs: float,
    ce: float,
    ws: float,
    feats: np.ndarray,
    valid: np.ndarray,
    rms_db: np.ndarray,
    vad_segments: list[dict[str, float]],
) -> EdgeWindow:
    n = len(feats)
    energy = (10.0 ** (rms_db / 20.0)).astype(np.float32)
    flux = np.zeros((n,), dtype=np.float32)
    if n > 1:
        both = valid[1:] & valid[:-1]
        dots = np.sum(feats[1:] * feats[:-1], axis=1)
        flux[1:] = np.where(both, np.clip(1.0 - dots, 0.0, 2.0), 0.0)
    return EdgeWindow(
        unit_id=unit_id,
        kind=kind,
        chapter_start=cs,
        chapter_end=ce,
        window_start=ws,
        window_end=ws + n * 0.1,
        features=feats,
        valid=valid,
        energy=energy,
        rms_db=rms_db,
        spectral_flux=flux,
        vad_segments=vad_segments,
    )


class TestAcousticEngine(unittest.TestCase):
    def test_mel40_parity_with_js_cache(self) -> None:
        """Verify bit-level mel40-hann1024-v1 cosine equivalence (>=0.99999) with SpectralFingerprint.js."""
        track_path = SDIR / "大魏读书人【仅10轨验收样本】" / "001-664102.m4a"
        cache_file = BDIR / "album-acoustic-75bff1cc5b1ad85181db36baa686d90bc909b05fdfdae6c9ab7cb9220c464b81.json"
        if not track_path.exists() or not cache_file.exists():
            self.skipTest("Sample media or JS cache not present")

        ff = resolve_ffmpeg()
        cmd = [
            ff, "-v", "error", "-nostdin", "-vn",
            "-ss", "0", "-t", "60", "-i", str(track_path),
            "-filter_complex",
            "[0:a]aresample=8000,aformat=sample_fmts=s16:channel_layouts=mono[a0];"
            "[a0]concat=n=1:v=0:a=1[out];[out]atrim=end_sample=480000,asetpts=PTS-STARTPTS[bounded]",
            "-map", "[bounded]", "-ar", "8000", "-ac", "1", "-f", "s16le", "pipe:1",
        ]
        pcm8 = np.frombuffer(subprocess.check_output(cmd), dtype=np.int16)
        fp = spectral_fingerprint(pcm8)
        cached = json.loads(cache_file.read_text())
        self.assertEqual(len(fp["features"]), len(cached["features"]))
        cosines = []
        for i, ref in enumerate(cached["features"]):
            if ref is None:
                self.assertFalse(bool(fp["valid"][i]))
            else:
                self.assertTrue(bool(fp["valid"][i]))
                cosines.append(float(np.dot(fp["features"][i], np.asarray(ref, dtype=np.float32))))
        self.assertGreater(min(cosines), 0.99995)
        self.assertGreater(float(np.mean(cosines)), 0.99999)

        win = from_cached_mel40("u0", "intro", 0.0, 842.0, 0.0, cached["features"])
        self.assertEqual(win.num_frames, 600)

    def test_diversity_and_voice_rejects_silence_hum_and_unvoiced_bgm(self) -> None:
        """Pure silence, steady drone/hum, and unvoiced instrumental BGM must never become L1 templates."""
        # 1. Digital silence
        f_sil = np.zeros((100, 40), dtype=np.float32)
        v_sil = np.zeros((100,), dtype=np.bool_)
        db_sil = np.full((100,), -120.0, dtype=np.float32)
        w_sil = _build_window("u_sil", "intro", 0.0, 300.0, 0.0, f_sil, v_sil, db_sil, [])
        self.assertIsNone(check_diversity_and_voice(w_sil, 0, 100))

        # 2. Constant steady hum / drone (zero flux)
        vec = np.zeros((40,), dtype=np.float32)
        vec[5] = 0.8
        vec[6] = -0.6
        vec /= np.linalg.norm(vec)
        f_hum = np.tile(vec[None, :], (100, 1))
        v_hum = np.ones((100,), dtype=np.bool_)
        db_hum = np.full((100,), -25.0, dtype=np.float32)
        w_hum = _build_window("u_hum", "intro", 0.0, 300.0, 0.0, f_hum, v_hum, db_hum, [{"start": 1.0, "end": 8.0}])
        self.assertIsNone(check_diversity_and_voice(w_hum, 0, 100))

        # 3. Diverse music with ZERO VAD speech (like soundtrack cliffhanger fadeout)
        f_bgm, v_bgm, db_bgm = _make_synthetic_pattern(42, 100, -24.0)
        w_bgm = _build_window("u_bgm", "outro", 0.0, 300.0, 290.0, f_bgm, v_bgm, db_bgm, [])
        self.assertIsNone(check_diversity_and_voice(w_bgm, 0, 100))

        # 4. Diverse + voiced studio template passes, UNLESS it appears in interior body!
        w_ok = _build_window("u_ok", "intro", 0.0, 300.0, 0.0, f_bgm, v_bgm, db_bgm, [{"start": 1.0, "end": 8.0}])
        self.assertIsNotNone(check_diversity_and_voice(w_ok, 0, 100))
        f_int, v_int, db_int = _make_synthetic_pattern(99, 200, -22.0)
        f_int[50:150] = f_bgm
        w_interior_hit = _build_window("u_ok", "interior", 0.0, 300.0, 120.0, f_int, v_int, db_int, [])
        self.assertFalse(is_body_and_opposite_safe((f_bgm, v_bgm, db_bgm), "intro", [w_interior_hit], [], is_m4b=False))

    def test_multi_cluster_discovery_and_cold_open_rejection(self) -> None:
        """Discover >=2 distinct templates in the same book while leaving cold-open chapters untouched."""
        tmpl_a = _make_synthetic_pattern(101, 120, -20.0)  # 12.0s Cluster A
        tmpl_b = _make_synthetic_pattern(202, 90, -21.0)   # 9.0s Cluster B

        intro_wins: list[EdgeWindow] = []
        outro_wins: list[EdgeWindow] = []
        interior_wins: list[EdgeWindow] = []

        # 4 chapters with Cluster A (with slight 0..0.4s start lag)
        for k in range(4):
            f_bg, v_bg, db_bg = _make_synthetic_pattern(1000 + k, 400, -22.0)
            lag = k  # 0.0s .. 0.3s lag
            f_bg[lag : lag + 120] = tmpl_a[0]
            # 1.0s post-intro pause before "第X集"
            v_bg[lag + 120 : lag + 130] = False
            db_bg[lag + 120 : lag + 130] = -80.0
            cs = k * 500.0
            vad = [{"start": cs + 1.0, "end": cs + 10.5}, {"start": cs + 13.2, "end": cs + 25.0}]
            intro_wins.append(_build_window(f"chA_{k}", "intro", cs, cs + 400.0, cs, f_bg, v_bg, db_bg, vad))

        # 3 chapters with Cluster B
        for k in range(3):
            f_bg, v_bg, db_bg = _make_synthetic_pattern(2000 + k, 400, -22.0)
            f_bg[0:90] = tmpl_b[0]
            v_bg[90:100] = False
            db_bg[90:100] = -80.0
            cs = (4 + k) * 500.0
            vad = [{"start": cs + 0.8, "end": cs + 7.8}, {"start": cs + 10.2, "end": cs + 25.0}]
            intro_wins.append(_build_window(f"chB_{k}", "intro", cs, cs + 400.0, cs, f_bg, v_bg, db_bg, vad))

        # 1 chapter with pure story cold-open (no studio intro)
        f_co, v_co, db_co = _make_synthetic_pattern(3000, 400, -22.0)
        cs_co = 7 * 500.0
        w_co = _build_window("ch_cold", "intro", cs_co, cs_co + 400.0, cs_co, f_co, v_co, db_co, [{"start": cs_co + 0.5, "end": cs_co + 20.0}])
        intro_wins.append(w_co)

        for k in range(4):
            f_in, v_in, db_in = _make_synthetic_pattern(4000 + k, 200, -22.0)
            interior_wins.append(_build_window(f"chA_{k}", "interior", k * 500.0, k * 500.0 + 400.0, k * 500.0 + 180.0, f_in, v_in, db_in, []))
            f_ou, v_ou, db_ou = _make_synthetic_pattern(5000 + k, 300, -22.0)
            outro_wins.append(_build_window(f"chA_{k}", "outro", k * 500.0, k * 500.0 + 400.0, k * 500.0 + 370.0, f_ou, v_ou, db_ou, []))

        discovered = discover_book_templates(intro_wins, outro_wins, interior_wins, is_m4b=False)
        self.assertEqual(len(discovered["intro"]), 2, "Must discover both Cluster A and Cluster B")

        for w in intro_wins[:7]:
            m = match_standard_edge(w, discovered)
            self.assertTrue(m["hit"], f"Expected hit on {w.unit_id}")
            self.assertEqual(m["relativeStart"], 0.0)

        m_co = match_standard_edge(w_co, discovered)
        self.assertFalse(m_co["hit"], "Cold-open story chapter must not match")

    def test_expand_bgm_envelope_invariants(self) -> None:
        """Verify intro/outro BGM snapping, cold-open protection, 0.15s chapter-title margin, and coda safety."""
        # Build synthetic 30s intro window:
        # [0.0..1.5s] BGM (-30dB), [1.5..15.8s] studio voice+BGM (-20dB),
        # [15.8..19.8s] BGM fadeout (-35dB), [19.8..21.4s] silence (-75dB), [21.4..24.0s] "第1集" (-18dB)
        db = np.full((300,), -20.0, dtype=np.float32)
        db[0:15] = -30.0
        db[158:198] = -35.0
        db[198:214] = -75.0
        vad = [{"start": 1.5, "end": 15.8}, {"start": 21.4, "end": 24.0}]
        win_dict = {"windowStart": 0.0, "step": 0.1, "rmsDb": db.tolist(), "vadSegments": vad}

        res = expand_bgm_envelope("intro", [1.5, 15.8], 0.0, 600.0, window=win_dict)
        self.assertEqual(res["start"], 0.0)
        self.assertAlmostEqual(res["end"], 21.22, places=2)  # floor(21.4 - 0.18s, 10ms) margin!

        # Cold-open protection: speech [0.6..5.2s] before studio intro [7.0..18.0s]
        vad_cold = [{"start": 0.6, "end": 5.2}, {"start": 7.0, "end": 18.0}, {"start": 21.0, "end": 25.0}]
        db_cold = np.full((300,), -25.0, dtype=np.float32)
        db_cold[52:62] = -70.0  # silence after cold open, then BGM [6.2..7.0s]
        win_cold = {"windowStart": 0.0, "step": 0.1, "rmsDb": db_cold.tolist(), "vadSegments": vad_cold}
        res_cold = expand_bgm_envelope("intro", [7.0, 18.0], 0.0, 600.0, window=win_cold)
        self.assertGreaterEqual(res_cold["start"], 5.35)
        self.assertAlmostEqual(res_cold["start"], 6.2, places=2)

        # Outro full BGM snap to chapter.end (0.0s residual BGM!) + leading BGM fade-in
        # Window [570..600s]: story ends at 585.0s, silence [585..589.8s], BGM fade-in [589.8..591.0s],
        # outro voice [591.0..595.7s], BGM tail [595.7..600.0s]
        db_out = np.full((300,), -22.0, dtype=np.float32)
        db_out[150:198] = -72.0  # 585.0..589.8s silence
        db_out[198:210] = -42.0  # 589.8..591.0s outro BGM fade-in
        db_out[257:300] = -45.0  # 595.7..600.0s outro BGM tail
        vad_out = [{"start": 572.0, "end": 585.0}, {"start": 591.0, "end": 595.7}]
        win_out = {"windowStart": 570.0, "step": 0.1, "rmsDb": db_out.tolist(), "vadSegments": vad_out}
        res_out = expand_bgm_envelope("outro", [591.0, 595.7], 0.0, 600.0, window=win_out)
        self.assertAlmostEqual(res_out["start"], 589.8, places=2)
        self.assertEqual(res_out["end"], 600.0)
        self.assertEqual(res_out["residualBgmSeconds"], 0.0)

        # Post-outro coda preservation: resumed speech at [597.5..599.5s]
        vad_coda = [{"start": 572.0, "end": 585.0}, {"start": 591.0, "end": 595.0}, {"start": 597.5, "end": 599.5}]
        win_coda = {"windowStart": 570.0, "step": 0.1, "rmsDb": db_out.tolist(), "vadSegments": vad_coda}
        res_coda = expand_bgm_envelope("outro", [591.0, 595.0], 0.0, 600.0, window=win_coda)
        self.assertLessEqual(res_coda["end"], 597.35)

    def test_real_6books_and_holdout_results(self) -> None:
        """Audit `l1-6books.json` across all 6 books + 20 untouched holdout M4B chapters."""
        if not L1_6BOOKS_JSON.exists():
            self.skipTest("l1-6books.json not generated yet")
        data = json.loads(L1_6BOOKS_JSON.read_text())
        self.assertEqual(data["globalSummary"]["selectedEdgesTotal"], 120)
        self.assertEqual(data["globalSummary"]["holdoutEdgesTotal"], 40)

        books = {b["title"][:4]: b for b in data["books"]}

        # 1. 大魏读书人: 10/10 intro hits (8 full + 2 studio prefixes on Ep 260 & 520), 9/9 standard outros (Ch09 is promo)
        dw = books["大魏读书"]
        self.assertEqual(dw["selectedSummary"]["introHits"], 10)
        self.assertEqual(dw["selectedSummary"]["outroHits"], 9)
        self.assertFalse(dw["selectedChapters"][9]["outro"]["hit"])  # Ep 1039 promo left for L2/L3!
        for ch in dw["selectedChapters"]:
            if ch["intro"]["hit"]:
                self.assertEqual(ch["intro"]["relativeStart"], 0.0)
            if ch["outro"]["hit"]:
                self.assertEqual(ch["outro"]["end"], ch["chapterEnd"])

        # 2. 不让江山: 9/9 standard intros & outros hit; Ch00 (楔子) has custom teaser intro & no outro
        br = books["不让江山"]
        self.assertEqual(br["selectedSummary"]["introHits"], 9)
        self.assertEqual(br["selectedSummary"]["outroHits"], 9)
        self.assertFalse(br["selectedChapters"][0]["intro"]["hit"])
        self.assertFalse(br["selectedChapters"][0]["outro"]["hit"])

        # 3. 异常生物见闻录: 10/10 intros & 10/10 outros hit (vs v1's 0/10 outros!)
        yc = books["异常生物"]
        self.assertEqual(yc["selectedSummary"]["introHits"], 10)
        self.assertEqual(yc["selectedSummary"]["outroHits"], 10)
        for ch in yc["selectedChapters"]:
            self.assertEqual(ch["intro"]["relativeStart"], 0.0)
            self.assertEqual(ch["outro"]["end"], ch["chapterEnd"])

        # 4. 诡秘之主: 0 false outro hits on both selected and holdout!
        gm = books["诡秘之主"]
        self.assertEqual(gm["selectedSummary"]["outroHits"], 0)
        self.assertEqual(gm["holdoutSummary"]["outroHits"], 0)

        # 5. 深夜书屋 M4B: hit=True template anchors with l1Resolved=False (requires cross-boundary ASR/L3),
        #    tightened intro speech margin (Ch262 第1461集 < 14.64s), and consecutive pair coalescing gap <= 0.08s!
        sy = books["深夜书屋"]
        self.assertGreaterEqual(sy["selectedSummary"]["outroHits"], 8)
        self.assertEqual(sy["selectedSummary"]["totalL1Resolved"], 0)
        self.assertEqual(gm["selectedSummary"]["totalL1Resolved"], 0)
        self.assertEqual(data["globalSummary"]["selectedL1ResolvedTotal"], 55)
        self.assertEqual(data["globalSummary"]["holdoutL1ResolvedTotal"], 0)
        self.assertFalse(sy["selectedChapters"][3]["intro"]["hit"])  # 第0149集 drifted before start -> 0 body cut!
        ch262 = next(c for c in sy["holdoutChapters"] if c["chapterIndex"] == 262)
        self.assertTrue(ch262["intro"]["hit"])
        self.assertFalse(ch262["intro"]["l1Resolved"])
        self.assertLessEqual(ch262["intro"]["relativeEnd"], 14.62)  # strictly before 14.64s onset!
        self.assertGreaterEqual(len(sy["coalescedAdjacentPairs"]), 2)
        for pair in sy["coalescedAdjacentPairs"]:
            self.assertTrue(pair["coalescesCleanly"], f"Pair failed coalescing: {pair}")
            self.assertLessEqual(abs(pair["gapSeconds"]), 0.08)


if __name__ == "__main__":
    unittest.main(verbosity=2)
