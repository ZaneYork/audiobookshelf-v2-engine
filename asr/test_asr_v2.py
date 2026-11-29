#!/usr/bin/env python3
"""Unit and benchmark-integrity test suite for v2 VAD-Segmented Local ASR."""
from __future__ import annotations

import json
import math
import pathlib
import socket
import unittest

import numpy as np

from local_asr_v2 import (
    ASR_DIR,
    NETWORK_BLOCKER,
    LocalAsrV2Engine,
    clamp_and_align_units,
    has_stutter_or_garble,
)
from vad_chunker import SAMPLE_RATE, VadChunker, VadConfig


class TestClampAndAlignUnits(unittest.TestCase):
    def test_preserves_token0_negative_cif_overhang(self) -> None:
        words = ["欢", "迎", "收", "听"]
        ts_ms = [[-90, 150], [150, 330], [330, 510], [510, 750]]
        res = clamp_and_align_units(words, ts_ms, chunk_duration=2.0, stage="paraformer-zh")
        self.assertTrue(res["alignmentValid"])
        self.assertTrue(res["alignmentComplete"])
        self.assertEqual(res["clampedLeadingUnits"], 1)
        self.assertEqual([w["text"] for w in res["words"]], ["欢", "迎", "收", "听"])
        self.assertEqual(res["words"][0]["chunkStart"], 0.0)
        self.assertEqual(res["words"][0]["chunkEnd"], 0.15)

    def test_preserves_terminal_cif_overhang_even_at_boundary(self) -> None:
        words = ["下", "集", "见"]
        ts_ms = [[7500, 7830], [7830, 8420], [8420, 8490]]
        res = clamp_and_align_units(words, ts_ms, chunk_duration=8.42, stage="paraformer-zh")
        self.assertTrue(res["alignmentValid"])
        self.assertTrue(res["alignmentComplete"])
        self.assertEqual(res["clampedTerminalUnits"], 1)
        self.assertEqual([w["text"] for w in res["words"]], ["下", "集", "见"])
        self.assertLessEqual(res["words"][-1]["chunkEnd"], 8.42)
        for a, b in zip(res["words"], res["words"][1:]):
            self.assertLessEqual(a["chunkEnd"], b["chunkStart"] + 1e-6)
            self.assertLess(a["chunkStart"], a["chunkEnd"])

    def test_rejects_excessive_overhang(self) -> None:
        res = clamp_and_align_units(["欢"], [[-320, 120]], chunk_duration=2.0, stage="paraformer-zh")
        self.assertFalse(res["alignmentValid"])
        self.assertEqual(res["alignmentReason"], "alignment-outside-tolerance")

    def test_empty_instrumental_is_valid_no_speech(self) -> None:
        res = clamp_and_align_units([], [], chunk_duration=15.0, stage="sensevoice-small")
        self.assertTrue(res["alignmentValid"])
        self.assertTrue(res["alignmentComplete"])
        self.assertTrue(res["noSpeechDetected"])
        self.assertEqual(res["words"], [])

    def test_sensevoice_ctc_tail_extends_within_vad_segment(self) -> None:
        words = ["宿", "命", "之", "环", "第", "三", "集"]
        ts_ms = [
            [9600, 9660],
            [9850, 9910],
            [10150, 10210],
            [10410, 10470],
            [15870, 15930],
            [16110, 16170],
            [16350, 16410],
        ]
        vsegs = [
            {"chunkRelStart": 5.476, "chunkRelEnd": 10.780, "speechProb": 0.92},
            {"chunkRelStart": 15.844, "chunkRelEnd": 16.892, "speechProb": 0.95},
        ]
        res = clamp_and_align_units(words, ts_ms, chunk_duration=18.0, stage="sensevoice-small", chunk_vad_segments=vsegs)
        self.assertTrue(res["alignmentValid"])
        huan = res["words"][3]
        di = res["words"][4]
        self.assertAlmostEqual(huan["chunkStart"], 10.410, places=3)
        self.assertAlmostEqual(huan["chunkEnd"], 10.780, places=3)
        self.assertAlmostEqual(di["chunkStart"], 15.870, places=3)


class TestVadChunker(unittest.TestCase):
    @staticmethod
    def _synth_speech_burst(dur_sec: float, amp: float = 0.15) -> np.ndarray:
        t = np.arange(int(round(dur_sec * SAMPLE_RATE)), dtype=np.float32) / SAMPLE_RATE
        # Multi-harmonic speech-band signal (450Hz + 900Hz + 1500Hz + AM envelope)
        env = 0.65 + 0.35 * np.sin(2 * np.pi * 4.0 * t)
        sig = amp * env * (
            0.55 * np.sin(2 * np.pi * 480.0 * t)
            + 0.30 * np.sin(2 * np.pi * 960.0 * t)
            + 0.15 * np.sin(2 * np.pi * 1650.0 * t)
        )
        return sig.astype(np.float32)

    def test_dsp_vad_splits_long_speech_under_22s(self) -> None:
        silence = np.zeros(int(2.0 * SAMPLE_RATE), dtype=np.float32)
        long_speech = self._synth_speech_burst(46.0)
        wav = np.concatenate([silence, long_speech, silence])
        chunker = VadChunker(VadConfig(mode="dsp", max_chunk_sec=22.0, target_chunk_sec=20.0))
        out = chunker.analyze(wav, window_book_start=100.0, chapter_book_start=125.0)
        self.assertGreaterEqual(len(out["asrChunks"]), 3)
        for ch in out["asrChunks"]:
            self.assertLessEqual(ch["duration"], 22.01)
            self.assertAlmostEqual(ch["start"], 100.0 + ch["windowStart"], places=3)
            self.assertAlmostEqual(ch["chapterStart"], ch["start"] - 125.0, places=3)

    def test_silero_vad_handles_digital_silence(self) -> None:
        wav = np.zeros(SAMPLE_RATE * 10, dtype=np.float32)
        chunker = VadChunker(VadConfig(mode="silero"))
        out = chunker.analyze(wav, window_book_start=0.0, chapter_book_start=0.0)
        self.assertEqual(out["vadSegments"], [])
        self.assertEqual(out["asrChunks"], [])


class TestOfflineAndHeuristics(unittest.TestCase):
    def test_network_blocker_refuses_inet(self) -> None:
        NETWORK_BLOCKER.install()
        before = len(NETWORK_BLOCKER.refused_attempts)
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with self.assertRaises(RuntimeError):
                s.connect(("8.8.8.8", 53))
        finally:
            s.close()
        self.assertGreater(len(NETWORK_BLOCKER.refused_attempts), before)

    def test_stutter_detection(self) -> None:
        self.assertTrue(has_stutter_or_garble("爱潜所所所所"))
        self.assertTrue(has_stutter_or_garble("成为这家公司的同同同时"))
        self.assertFalse(has_stutter_or_garble("哈哈哈这也太好笑了吧"))
        self.assertFalse(has_stutter_or_garble("欢迎收听多人有声小说诡秘之主"))

    def test_progressive_window_expansion_rules(self) -> None:
        def make_words(txt: str, start_sec: float, end_sec: float) -> list[dict[str, float | str]]:
            step = (end_sec - start_sec) / max(1, len(txt))
            return [
                {
                    "text": ch,
                    "start": round(start_sec + i * step, 3),
                    "chapterStart": round(start_sec + i * step, 3),
                }
                for i, ch in enumerate(txt)
            ]

        # 1) Clean 30s intro with chapter marker + body -> no expansion
        txt1 = "欢迎收听多人有声剧不让江山收听精彩内容第一集恰逢乱世李叱蹲在墙角看着远处的山坡一言不发心里盘算着明天的生计"
        clean_intro = {"text": txt1, "words": make_words(txt1, 1.0, 29.0)}
        self.assertIsNone(LocalAsrV2Engine._needs_window_expansion(clean_intro, "intro", 30.0, 0.0, 500.0))

        # 2) Long promo intro without chapter transition at 30s & 60s -> expands
        txt2 = "欢迎收听深夜书屋欢迎订阅上新书了各位亲爱的听众朋友们老k的新书中宋已经上线了主角刺杀爽文剧情架构"
        promo_intro_30 = {"text": txt2, "words": make_words(txt2, 1.0, 29.5)}
        promo_intro_60 = {"text": txt2, "words": make_words(txt2, 1.0, 58.5)}
        self.assertIsNotNone(LocalAsrV2Engine._needs_window_expansion(promo_intro_30, "intro", 30.0, 0.0, 764.0))
        self.assertIsNotNone(LocalAsrV2Engine._needs_window_expansion(promo_intro_60, "intro", 60.0, 0.0, 764.0))

        # 3) Tail promo missing opening anchor at 30s -> expands
        txt3 = "好了一切尽在我的这本新书中宋搜索或者点击我的头像订阅收听这张专辑"
        promo_outro_tail = {"text": txt3, "words": make_words(txt3, 471.0, 499.0)}
        self.assertIsNotNone(LocalAsrV2Engine._needs_window_expansion(promo_outro_tail, "outro", 30.0, 0.0, 500.0))


class TestBenchmarkCacheIntegrity(unittest.TestCase):
    def test_cached_160_edges_if_present(self) -> None:
        cache_dir = ASR_DIR / "cache"
        sel_path = cache_dir / "selected-120-index.json"
        hold_path = cache_dir / "holdout-40-index.json"
        sum_path = cache_dir / "benchmark-summary.json"
        if not (sel_path.is_file() and hold_path.is_file() and sum_path.is_file()):
            self.skipTest("Batch cache not yet generated")

        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        hold = json.loads(hold_path.read_text(encoding="utf-8"))
        summary = json.loads(sum_path.read_text(encoding="utf-8"))

        self.assertEqual(sel["totalEdges"], 120)
        self.assertEqual(hold["totalEdges"], 40)
        self.assertEqual(sel["alignmentValidCount"], 120)
        self.assertEqual(hold["alignmentValidCount"], 40)
        self.assertEqual(summary["v2Combined160"]["alignmentValidRate"], 1.0)

        for r in sel["edges"] + hold["edges"]:
            self.assertTrue(r["alignmentValid"], msg=r["edgeKey"])
            self.assertTrue(r["alignmentComplete"], msg=r["edgeKey"])
            self.assertFalse(r["ctcForcedAlignVetoUsed"], msg=r["edgeKey"])
            for ch in r["asrChunks"]:
                self.assertLessEqual(ch["duration"], 22.05, msg=r["edgeKey"])
            prev_end = -1e9
            for w in r["words"]:
                self.assertTrue(math.isfinite(w["start"]) and math.isfinite(w["end"]))
                self.assertLess(w["start"], w["end"], msg=f"{r['edgeKey']} word={w}")
                self.assertGreaterEqual(w["start"], prev_end - 1e-4, msg=f"{r['edgeKey']} word={w}")
                self.assertAlmostEqual(w["start"] - r["chapterStart"], w["chapterStart"], places=2)
                self.assertAlmostEqual(w["start"] - r["start"], w["windowStart"], places=2)
                prev_end = w["end"]

        # Verify spotlight regressions fixed
        by_title = {(r["bookTitle"], r["title"], r["kind"]): r for r in sel["edges"]}
        gm_104 = next(r for (bt, ct, k), r in by_title.items() if "诡秘" in bt and "0104" in ct and k == "intro")
        self.assertIn("欢迎收听", gm_104["text"])
        self.assertIn("爱潜水的乌贼", gm_104["text"])
        self.assertIn("第一百零四集", gm_104["text"])

        yc_001 = next(r for (bt, ct, k), r in by_title.items() if "异常" in bt and "0001" in ct and k == "outro")
        self.assertIn("故事先讲到这", yc_001["text"])

        sy_049 = next(r for (bt, ct, k), r in by_title.items() if "深夜" in bt and "第0049集" in ct and k == "intro")
        self.assertTrue(sy_049["isCrossChapterWindow"])
        self.assertIn("欢迎收听", sy_049["text"])
        self.assertIn("深夜书屋", sy_049["text"])
        self.assertIn("第四十九集", sy_049["text"])

        sy_fw = next(r for (bt, ct, k), r in by_title.items() if "深夜" in bt and "番外一百日" in ct and k == "intro")
        self.assertGreaterEqual(sy_fw["duration"], 150.0)
        self.assertIn("番外", sy_fw["text"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
