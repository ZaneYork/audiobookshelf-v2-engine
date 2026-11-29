#!/usr/bin/env python3
"""End-to-end subprocess JSONL test suite for `bridge/v2_boundary_worker.py`."""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from typing import Any

import numpy as np

BRIDGE_DIR = pathlib.Path(__file__).resolve().parent
V2_ROOT = BRIDGE_DIR.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

WORKER_PATH = BRIDGE_DIR / "v2_boundary_worker.py"
PYTHON_BIN = V2_ROOT / "env" / "funasr-venv" / "bin" / "python"
BOOK_SOURCES_PATH = V2_ROOT / "env" / "book-sources.json"
GOLD_120_PATH = V2_ROOT / "gold" / "gold-120.json"


class WorkerClient:
    """Persistent JSONL client wrapping a real spawned `v2_boundary_worker.py` process."""

    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [str(PYTHON_BIN), str(WORKER_PATH), "--threads", "4", "--nice", "10"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._seq = 0

    def request(self, payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._seq += 1
        req_id = payload.get("requestId", f"req-{self._seq}")
        msg = {**payload, "requestId": req_id}
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

        progress_events: list[dict[str, Any]] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr_tail = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"Worker exited unexpectedly: {stderr_tail[-800:]}")
            ev = json.loads(line)
            if ev.get("requestId") != req_id:
                raise AssertionError(f"Mismatched requestId: expected {req_id}, got {ev.get('requestId')}")
            if ev.get("type") == "progress":
                progress_events.append(ev)
                continue
            return ev, progress_events

    def close(self) -> None:
        if self.proc.poll() is None:
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.proc.stderr:
            self.proc.stderr.close()


def _write_wav16k(path: pathlib.Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class TestBoundaryWorkerV2(unittest.TestCase):
    client: WorkerClient

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = WorkerClient()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.close()

    def test_01_identity_and_error_recovery(self) -> None:
        res, prog = self.client.request({"op": "identity"})
        self.assertEqual(prog, [])
        self.assertTrue(res["ok"])
        self.assertEqual(res["bridgeVersion"], "v2-boundary-worker-2.0")
        self.assertTrue(res["pythonNetworkAccessBlocked"])
        self.assertFalse(res["modelsLoaded"])
        self.assertTrue(res["models"]["sensevoice-small"]["sha256Verified"])
        self.assertTrue(res["models"]["paraformer-zh"]["sha256Verified"])

        # Invalid op must return ok=False without crashing worker
        err_res, _ = self.client.request({"op": "nonexistent_op"})
        self.assertFalse(err_res["ok"])
        self.assertIn("ValueError", err_res["error"])

        # Subsequent ping succeeds cleanly
        ping_res, _ = self.client.request({"op": "ping"})
        self.assertTrue(ping_res["ok"])

    def test_02_six_books_parity_and_compact_storage(self) -> None:
        from gold.evaluate import evaluate_predictions

        book_sources = json.loads(BOOK_SOURCES_PATH.read_text(encoding="utf-8"))
        gold_120 = json.loads(GOLD_120_PATH.read_text(encoding="utf-8"))

        all_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="v2-bridge-6books-") as tmp_dir:
            cdir = pathlib.Path(tmp_dir)
            for book_id, bmeta in book_sources.items():
                sel_ids = [u["unitId"] for u in bmeta["units"] if u.get("selected60")]
                res, prog = self.client.request(
                    {
                        "op": "recognize_book",
                        "cacheDir": str(cdir),
                        "book": bmeta,
                        "unitIds": sel_ids,
                        "emitProgress": True,
                        "allowPhase1CacheSeed": True,
                    }
                )
                self.assertTrue(res["ok"], msg=res.get("error"))
                self.assertGreaterEqual(len(prog), 1)
                self.assertEqual(res["counts"]["total"], 20)
                self.assertEqual(res["counts"]["unresolved"], 0, msg=bmeta["title"])
                all_rows.extend(res["rows"])

            # Verify compact storage: strictly 1 JSON file per book (6 files total, mode 0600)!
            files = sorted(cdir.iterdir())
            self.assertEqual(len(files), 6, msg=[f.name for f in files])
            for f in files:
                self.assertTrue(f.name.startswith("v2-book-cache-") and f.name.endswith(".json"))
                mode = f.stat().st_mode & 0o777
                self.assertEqual(mode, 0o600)

            # Score all 120 rows against gold-120.json
            report = evaluate_predictions({"predictions": all_rows}, gold_120, tolerance=0.35)
            overall = report["overall"]
            self.assertEqual(overall["totalEdges"], 120)
            self.assertEqual(overall["automaticCoverage"], 1.0)
            self.assertEqual(overall["strictEndToEndAccuracy"], 1.0)
            self.assertEqual(overall["safety"]["bodyTruncationCount"], 0)
            self.assertEqual(overall["safety"]["chapterAnnouncementTruncationCount"], 0)
            self.assertEqual(overall["safety"]["midSentenceCutCount"], 0)
            self.assertEqual(overall["bgmEnvelope"]["outroTrailingLeftoverSeconds"], 0.0)

            # Test assist_chapter & fast match_rules (<2s) on cached book
            burang = book_sources["95e629d5-f505-49fa-ba89-2fe350985981"]
            ch1 = burang["units"][1]
            assist_res, _ = self.client.request(
                {
                    "op": "assist_chapter",
                    "cacheDir": str(cdir),
                    "book": burang,
                    "chapterId": ch1["chapterId"],
                }
            )
            self.assertTrue(assist_res["ok"])
            self.assertGreaterEqual(len(assist_res["transcripts"]), 1)
            for tr in assist_res["transcripts"]:
                for w in tr["words"]:
                    self.assertGreaterEqual(w["start"], tr["start"] - 0.05)
                    self.assertLessEqual(w["end"], tr["end"] + 0.05)

            t0 = time.monotonic()
            mr_res, _ = self.client.request(
                {
                    "op": "match_rules",
                    "cacheDir": str(cdir),
                    "book": burang,
                    "rules": [
                        {
                            "name": "burang-intro-custom",
                            "kind": "intro",
                            "mode": "syllables",
                            "expression": "shou ting jin|jing cai nei rong",
                        },
                        {
                            "name": "burang-outro-han",
                            "kind": "outro",
                            "mode": "han-pattern",
                            "expression": "本(集|期)为您播讲完毕",
                        },
                        {
                            "name": "illegal-episode-rule",
                            "kind": "intro",
                            "mode": "text",
                            "expression": "欢迎收听不让江山第1集",
                        },
                        {
                            "name": "body-collision-rule",
                            "kind": "intro",
                            "mode": "text",
                            "expression": "超过十二个汉字的正文负样本",
                        },
                    ],
                    "manualOverrides": {
                        "negativeTexts": ["这是一段超过十二个汉字的正文负样本测试句子"],
                    },
                }
            )
            elapsed = time.monotonic() - t0
            self.assertTrue(mr_res["ok"], msg=mr_res.get("error"))
            self.assertLess(elapsed, 2.0)
            self.assertEqual(len(mr_res["compiledRules"]), 2)
            self.assertEqual(len(mr_res["rejectedRules"]), 2)
            self.assertGreaterEqual(mr_res["counts"]["matched"], 18)

            # Test induce_prompt helper
            ind_res, _ = self.client.request(
                {
                    "op": "induce_prompt",
                    "cacheDir": str(cdir),
                    "book": burang,
                    "candidateRules": [
                        {
                            "name": "valid-cand",
                            "kind": "intro",
                            "mode": "syllables",
                            "expression": "huan ying shou ting * bu rang jiang shan",
                        },
                        {
                            "name": "overfit-cand",
                            "kind": "intro",
                            "mode": "text",
                            "expression": "欢迎收听第2集",
                        },
                    ],
                }
            )
            self.assertTrue(ind_res["ok"])
            self.assertEqual(len(ind_res["validatedRules"]), 1)
            self.assertEqual(len(ind_res["rejectedRules"]), 1)

    def test_03_single_edge_manual_learning_and_withdrawal(self) -> None:
        """Verify 1-edge manual mark propagates acoustically to sibling chapter and withdraws cleanly."""
        sr = 16000
        dur = 32.0
        t = np.arange(int(dur * sr), dtype=np.float32) / sr

        # Shared 5.5s melodic jingle [0.5..6.0s], pause [6.0..7.2s], then uncorrelated body [7.2..32.0s]
        jingle = np.zeros_like(t)
        j_mask = (t >= 0.5) & (t <= 6.0)
        jt = t[j_mask]
        jingle[j_mask] = 0.25 * (
            np.sin(2 * np.pi * (440.0 + 120.0 * np.sin(2 * np.pi * 1.5 * jt)) * jt)
            + 0.5 * np.sin(2 * np.pi * 880.0 * jt)
        )

        rng = np.random.default_rng(42)
        body1 = np.zeros_like(t)
        body2 = np.zeros_like(t)
        b_mask = t >= 7.2
        bt = t[b_mask]
        body1[b_mask] = 0.18 * np.sin(2 * np.pi * 310.0 * bt + np.cumsum(rng.normal(0, 0.08, size=len(bt))))
        body2[b_mask] = 0.18 * np.sin(2 * np.pi * 670.0 * bt + np.cumsum(rng.normal(0, 0.08, size=len(bt))))

        with tempfile.TemporaryDirectory(prefix="v2-manual-learn-") as tmp:
            tdir = pathlib.Path(tmp)
            wav1 = tdir / "ch1.wav"
            wav2 = tdir / "ch2.wav"
            _write_wav16k(wav1, jingle + body1)
            _write_wav16k(wav2, jingle + body2)

            synth_book = {
                "bookId": "synth-manual-book-001",
                "title": "合成测试书",
                "assetRevision": "rev-synth-1",
                "duration": 64.0,
                "tracks": [
                    {"index": 1, "ino": "101", "startOffset": 0.0, "duration": 32.0, "path": str(wav1), "filename": "ch1.wav"},
                    {"index": 2, "ino": "102", "startOffset": 32.0, "duration": 32.0, "path": str(wav2), "filename": "ch2.wav"},
                ],
                "units": [
                    {
                        "unitId": "u-ch1",
                        "chapterId": "c-ch1",
                        "version": "v1",
                        "index": 0,
                        "title": "第1章",
                        "start": 0.0,
                        "end": 32.0,
                        "parts": [{"fileId": "101", "filePath": str(wav1), "filename": "ch1.wav", "trackStartOffset": 0.0, "trackDuration": 32.0, "start": 0.0, "end": 32.0, "fileStart": 0.0, "fileEnd": 32.0}],
                    },
                    {
                        "unitId": "u-ch2",
                        "chapterId": "c-ch2",
                        "version": "v1",
                        "index": 1,
                        "title": "第2章",
                        "start": 32.0,
                        "end": 64.0,
                        "parts": [{"fileId": "102", "filePath": str(wav2), "filename": "ch2.wav", "trackStartOffset": 32.0, "trackDuration": 32.0, "start": 32.0, "end": 64.0, "fileStart": 0.0, "fileEnd": 32.0}],
                    },
                ],
            }

            cdir = tdir / "boundaries"
            # Step A: User marks u-ch1 intro [0.0, 6.2] -> u-ch2 intro automatically matches!
            learn_res, _ = self.client.request(
                {
                    "op": "match_rules",
                    "cacheDir": str(cdir),
                    "book": synth_book,
                    "rules": [],
                    "allowPhase1CacheSeed": False,
                    "manualOverrides": {
                        "lockedEdges": {
                            "u-ch1:intro": {"status": "present", "ranges": [{"start": 0.0, "end": 6.2}]}
                        },
                        "humanReferences": [
                            {"id": "href-ch1-intro", "unitId": "u-ch1", "kind": "intro", "start": 0.0, "end": 6.2}
                        ],
                    },
                }
            )
            self.assertTrue(learn_res["ok"], msg=learn_res.get("error"))
            ch2_intro = next(r for r in learn_res["rows"] if r["unitId"] == "u-ch2" and r["kind"] == "intro")
            self.assertEqual(ch2_intro["status"], "present")
            self.assertAlmostEqual(ch2_intro["start"], 32.0, delta=0.2)
            self.assertAlmostEqual(ch2_intro["end"], 38.2, delta=1.1)

            # Step B: User withdraws u-ch1 intro (sets to `none`, humanReferences=[]) -> u-ch2 derived hit disappears!
            withdraw_res, _ = self.client.request(
                {
                    "op": "match_rules",
                    "cacheDir": str(cdir),
                    "book": synth_book,
                    "rules": [],
                    "allowPhase1CacheSeed": False,
                    "manualOverrides": {
                        "lockedEdges": {"u-ch1:intro": {"status": "none", "ranges": []}},
                        "humanReferences": [],
                    },
                }
            )
            self.assertTrue(withdraw_res["ok"])
            ch2_intro_after = next(r for r in withdraw_res["rows"] if r["unitId"] == "u-ch2" and r["kind"] == "intro")
            self.assertNotEqual(ch2_intro_after["status"], "present")

    def test_04_fresh_live_recognition_without_phase1_seed(self) -> None:
        """Verify genuine live L1 + L2 + L3 execution (`allowPhase1CacheSeed=False`) on an isolated 3-track book."""
        book_sources = json.loads(BOOK_SOURCES_PATH.read_text(encoding="utf-8"))
        yc = book_sources["bebc0274-23b1-4333-b2e7-ab4ca996299a"]
        tracks_3 = yc["tracks"][:3]
        units_3 = []
        for u in yc["units"][:3]:
            units_3.append({**u, "unitId": "live-" + u["unitId"], "chapterId": "live-ch-" + u["chapterId"]})

        live_book = {
            "bookId": "isolated-live-test-book",
            "title": "异常生物见闻录",
            "assetRevision": "live-rev-001",
            "duration": units_3[-1]["end"],
            "tracks": tracks_3,
            "units": units_3,
        }

        with tempfile.TemporaryDirectory(prefix="v2-live-e2e-") as tmp:
            cdir = pathlib.Path(tmp)
            res, prog = self.client.request(
                {
                    "op": "recognize_book",
                    "cacheDir": str(cdir),
                    "book": live_book,
                    "emitProgress": True,
                    "allowPhase1CacheSeed": False,
                }
            )
            self.assertTrue(res["ok"], msg=res.get("error"))
            self.assertEqual(res["counts"]["total"], 6)
            self.assertEqual(res["counts"]["present"], 6)
            self.assertEqual(res["counts"]["unresolved"], 0)
            self.assertGreaterEqual(res["stats"]["l2FreshEdges"], 1)
            self.assertEqual(len(list(cdir.iterdir())), 1)
            l1_progs = [p for p in prog if p.get("phase") in ("l1_discover", "l1_match")]
            self.assertGreaterEqual(len(l1_progs), 1, msg=f"Expected L1 streaming progress events, got: {prog}")
            self.assertEqual(l1_progs[-1]["total"], 6)

    def test_05_holdout_40_parity_and_m4b_coalescing(self) -> None:
        """Verify 40 out-of-sample holdout M4B edges achieve 100% safe accuracy & seamless coalescing via worker."""
        from gold.evaluate import evaluate_predictions

        book_sources = json.loads(BOOK_SOURCES_PATH.read_text(encoding="utf-8"))
        holdout_spec = json.loads((V2_ROOT / "env" / "holdout-chapters-20.json").read_text(encoding="utf-8"))
        gold_holdout = json.loads((V2_ROOT / "gold" / "gold-holdout-40.json").read_text(encoding="utf-8"))

        by_book: dict[str, list[str]] = {}
        for ch in holdout_spec["chapters"]:
            by_book.setdefault(ch["bookId"], []).append(ch["unitId"])

        holdout_rows: list[dict[str, Any]] = []
        coalesced_all: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="v2-bridge-holdout-") as tmp:
            cdir = pathlib.Path(tmp)
            for bid, uids in by_book.items():
                bmeta = book_sources[bid]
                # Prime album rules from selected60 first (zero holdout rule-induction leakage!), then match holdout units!
                sel_ids = [u["unitId"] for u in bmeta["units"] if u.get("selected60")]
                r_sel, _ = self.client.request(
                    {"op": "recognize_book", "cacheDir": str(cdir), "book": bmeta, "unitIds": sel_ids}
                )
                self.assertTrue(r_sel["ok"])
                r_hold, _ = self.client.request(
                    {
                        "op": "recognize_book",
                        "cacheDir": str(cdir),
                        "book": bmeta,
                        "unitIds": uids,
                        "activeRules": r_sel["rules"],
                    }
                )
                self.assertTrue(r_hold["ok"])
                holdout_rows.extend(r_hold["rows"])
                coalesced_all.extend(r_hold["coalescedPairs"])

        report = evaluate_predictions({"predictions": holdout_rows}, gold_holdout, tolerance=0.35)
        overall = report["overall"]
        self.assertEqual(overall["totalEdges"], 40)
        self.assertEqual(overall["automaticCoverage"], 1.0)
        self.assertEqual(overall["strictEndToEndAccuracy"], 1.0)
        self.assertEqual(overall["safety"]["bodyTruncationCount"], 0)
        self.assertEqual(overall["safety"]["midSentenceCutCount"], 0)
        self.assertGreaterEqual(len(coalesced_all), 2)
        for pair in coalesced_all:
            self.assertTrue(pair["coalesces"], msg=pair)

    def test_06_stratified_absence_probe_pass_and_fail_closed(self) -> None:
        """Verify 16-chapter stratified absence probe skips full outro ASR when 16/16 are pure body,
        and fails closed (falls back to full ASR) if even 1 probed chapter contains an outro cue."""
        from bridge.v2_boundary_worker import BoundaryWorkerV2

        def _make_fake_book(n: int = 24) -> tuple[dict[str, Any], dict[str, Any]]:
            units = []
            l1_edges = {}
            for i in range(n):
                uid = f"u-{i:03d}"
                cs = float(i * 600)
                ce = cs + 600.0
                units.append(
                    {
                        "unitId": uid,
                        "chapterId": f"ch-{i:03d}",
                        "version": "v1",
                        "index": i,
                        "title": f"测试书 第{i + 1:04d}集",
                        "start": cs,
                        "end": ce,
                        "eligible": True,
                        "parts": [{"fileId": f"f-{i}", "filePath": f"/fake/{i}.m4a", "trackStartOffset": cs, "trackDuration": 600.0, "start": cs, "end": ce, "fileStart": 0.0, "fileEnd": 600.0}],
                    }
                )
                l1_edges[f"{uid}:intro"] = {
                    "hit": True,
                    "kind": "intro",
                    "matchType": "full",
                    "l1Resolved": True,
                    "mayHavePostIntroPromo": False,
                    "templateId": "tmpl-intro-0",
                    "similarity": 0.96,
                    "start": cs,
                    "end": cs + 10.0,
                    "adjacentSpeechBoundary": cs + 11.0,
                }
                l1_edges[f"{uid}:outro"] = {
                    "hit": False,
                    "kind": "outro",
                    "matchType": "none",
                    "l1Resolved": False,
                    "start": None,
                    "end": None,
                    "duration": 0.0,
                }
            book = {
                "bookId": "synthetic-24-absence-book",
                "title": "测试长书",
                "assetRevision": "rev-abs-1",
                "geometryRevision": "geom-abs-1",
                "duration": float(n * 600),
                "tracks": [{"index": i + 1, "ino": str(i + 1), "startOffset": float(i * 600), "duration": 600.0, "path": f"/fake/{i}.m4a", "filename": f"{i}.m4a"} for i in range(n)],
                "units": units,
            }
            seed_cache = {
                "schemaVersion": "v2-book-cache-1",
                "bookId": book["bookId"],
                "title": book["title"],
                "assetRevision": book["assetRevision"],
                "geometryRevision": book["geometryRevision"],
                "isM4b": False,
                "l1": {
                    "templates": {"intro": [{"templateId": "tmpl-intro-0"}], "outro": []},
                    "edges": l1_edges,
                    "verifiedClusters": {},
                },
                "asr": {},
                "sampledUnitIds": [],
                "inducedRules": [],
                "tokenEstimate": {},
                "promptPayload": {},
            }
            return book, seed_cache

        def _fake_asr_rec(unit: dict[str, Any], kind: str, text: str) -> dict[str, Any]:
            cs, ce = unit["start"], unit["end"]
            w_start = cs if kind == "intro" else ce - 25.0
            dur_txt = len(text) * 0.28
            t = (cs + 0.5) if kind == "intro" else max(w_start + 0.2, ce - dur_txt - 0.5)
            words = []
            for ch in text:
                words.append({"text": ch, "start": round(t, 3), "end": round(t + 0.25, 3)})
                t += 0.28
            return {
                "unitId": unit["unitId"],
                "kind": kind,
                "start": w_start,
                "end": ce if kind == "outro" else cs + 30.0,
                "duration": 25.0,
                "text": text,
                "words": words,
                "vadSegments": [{"start": words[0]["start"], "end": words[-1]["end"]}],
                "pipelineVersion": "local-asr-v2",
                "timestampCoordinateSystem": "book-absolute",
            }

        class _StubAsr:
            def __init__(self, outro_override_by_uid: dict[str, str] | None = None) -> None:
                self.calls: list[str] = []
                self.overrides = outro_override_by_uid or {}

            def transcribe_edge(self, unit: dict[str, Any], kind: str, book_id: str, book_title: str) -> dict[str, Any]:
                ek = f"{unit['unitId']}:{kind}"
                self.calls.append(ek)
                if kind == "intro":
                    return _fake_asr_rec(unit, "intro", "欢迎收听由喜马拉雅独家出品的测试长书为您播讲第一集少年推开木门走了进去")
                txt = self.overrides.get(
                    unit["unitId"],
                    f"少年握紧手中长剑转身看向远处山峦微风吹过树梢落叶纷纷飘落在地{unit['index']}",
                )
                return _fake_asr_rec(unit, "outro", txt)

        worker = BoundaryWorkerV2(toolchain_path=V2_ROOT / "env" / "toolchain.json", threads=2, nice_level=0)

        # Case 1 (PASS): 24 chapters, all 16 probed outros are pure story body -> skips ASR on remaining non-probed outros!
        with tempfile.TemporaryDirectory(prefix="v2-absence-pass-") as tmp:
            cdir = pathlib.Path(tmp)
            book, seed_cache = _make_fake_book(24)
            cache_path = worker._book_cache_path(cdir, book["bookId"])
            cache_path.write_text(json.dumps(seed_cache, ensure_ascii=False), encoding="utf-8")
            stub = _StubAsr()
            worker._get_asr_engine = lambda: stub  # type: ignore[method-assign]
            res = worker.handle_recognize_book(
                {"cacheDir": str(cdir), "book": book, "allowPhase1CacheSeed": False, "emitProgress": False}
            )
            self.assertEqual(res["counts"]["total"], 48)
            self.assertEqual(res["counts"]["present"], 24)
            self.assertEqual(res["counts"]["none"], 24)
            self.assertEqual(res["counts"]["unresolved"], 0)
            self.assertEqual(res["stats"]["verifiedAbsentKinds"], ["outro"])
            outro_calls = [c for c in stub.calls if c.endswith(":outro")]
            self.assertLessEqual(len(outro_calls), 17, msg=f"Expected <=17 probed outro ASR calls, got {len(outro_calls)}")
            self.assertGreaterEqual(res["stats"]["absenceProbeSkippedEdges"], 7)

        # Case 2 (FAIL-CLOSED): last chapter (u-023) contains spoken outro cue -> probe MUST abort & transcribe all 24 outros!
        with tempfile.TemporaryDirectory(prefix="v2-absence-failclosed-") as tmp:
            cdir = pathlib.Path(tmp)
            book, seed_cache = _make_fake_book(24)
            cache_path = worker._book_cache_path(cdir, book["bookId"])
            cache_path.write_text(json.dumps(seed_cache, ensure_ascii=False), encoding="utf-8")
            stub2 = _StubAsr(outro_override_by_uid={"u-023": "这一集就先讲到这里感谢收听下集再见请点击订阅"})
            worker._get_asr_engine = lambda: stub2  # type: ignore[method-assign]
            res2 = worker.handle_recognize_book(
                {"cacheDir": str(cdir), "book": book, "allowPhase1CacheSeed": False, "emitProgress": False}
            )
            self.assertEqual(res2["stats"]["verifiedAbsentKinds"], [])
            self.assertEqual(res2["stats"]["absenceProbeSkippedEdges"], 0)
            outro_calls_2 = [c for c in stub2.calls if c.endswith(":outro")]
            self.assertEqual(len(outro_calls_2), 24, msg=f"Fail-closed must transcribe all 24 outros, got {len(outro_calls_2)}")

        # Case 3 (MID-BOOK REGIME CHANGE): 120 chapters, [0..94] pure body `none`, [95..119] have spoken+L1 outro!
        # Must binary-search changepoint, skip ASR on absent prefix [0..~80], run targeted L1 on active tail,
        # induce L3 outro rule, and resolve all 240 edges with 0 unresolved & 25 real outros caught!
        import acoustic as _ac_mod
        orig_run_l1 = _ac_mod.run_book_l1

        def _fake_tail_l1(book_entry, target_units=None, discovery_units=None, only_kind=None, **kwargs):
            ch_out = []
            for u in target_units or []:
                idx = u["index"]
                hit_o = idx >= 95
                ch_out.append(
                    {
                        "unitId": u["unitId"],
                        "intro": {"hit": False, "kind": "intro", "matchType": "none", "l1Resolved": False, "start": None, "end": None, "duration": 0.0},
                        "outro": (
                            {
                                "hit": True,
                                "kind": "outro",
                                "matchType": "full",
                                "l1Resolved": True,
                                "templateId": "tmpl-out-tail",
                                "similarity": 0.94,
                                "start": u["end"] - 5.5,
                                "end": u["end"],
                                "templateRange": [u["end"] - 5.5, u["end"]],
                                "duration": 5.5,
                            }
                            if hit_o
                            else {"hit": False, "kind": "outro", "matchType": "none", "l1Resolved": False, "start": None, "end": None, "duration": 0.0}
                        ),
                    }
                )
            return {
                "templates": {"intro": [], "outro": [{"templateId": "tmpl-out-tail", "kind": "outro", "tier": "primary"}]},
                "chapters": ch_out,
            }

        with tempfile.TemporaryDirectory(prefix="v2-absence-regime-") as tmp:
            cdir = pathlib.Path(tmp)
            book120, seed120 = _make_fake_book(120)
            cache_path = worker._book_cache_path(cdir, book120["bookId"])
            cache_path.write_text(json.dumps(seed120, ensure_ascii=False), encoding="utf-8")
            tail_overrides = {
                f"u-{i:03d}": f"少年长叹一口气转身离开大殿本集播讲完毕更多精彩喜马拉雅内搜索大斌"
                for i in range(95, 120)
            }
            stub3 = _StubAsr(outro_override_by_uid=tail_overrides)
            worker._get_asr_engine = lambda: stub3  # type: ignore[method-assign]
            _ac_mod.run_book_l1 = _fake_tail_l1  # type: ignore[assignment]
            try:
                res3 = worker.handle_recognize_book(
                    {"cacheDir": str(cdir), "book": book120, "allowPhase1CacheSeed": False, "emitProgress": False}
                )
            finally:
                _ac_mod.run_book_l1 = orig_run_l1  # type: ignore[assignment]

            self.assertEqual(res3["counts"]["total"], 240)
            self.assertEqual(res3["counts"]["unresolved"], 0)
            self.assertEqual(res3["stats"]["verifiedAbsentKinds"], ["outro"])
            self.assertGreaterEqual(res3["stats"]["absenceProbeSkippedEdges"], 60)
            outro_rows3 = [r for r in res3["rows"] if r["kind"] == "outro"]
            present_outro_uids = {r["unitId"] for r in outro_rows3 if r["status"] == "present"}
            expected_outro_uids = {f"u-{i:03d}" for i in range(95, 120)}
            self.assertEqual(present_outro_uids, expected_outro_uids)
            outro_calls3 = [c for c in stub3.calls if c.endswith(":outro")]
            self.assertLessEqual(len(outro_calls3), 45, msg=f"Regime optimization should skip absent prefix ASR, got {len(outro_calls3)}")

        # Case 4 (SCATTERED FAIL-CLOSED): early chapter u-001 AND late chapter u-119 both have outro cue -> MUST NOT skip!
        with tempfile.TemporaryDirectory(prefix="v2-absence-scattered-") as tmp:
            cdir = pathlib.Path(tmp)
            book60, seed60 = _make_fake_book(60)
            cache_path = worker._book_cache_path(cdir, book60["bookId"])
            cache_path.write_text(json.dumps(seed60, ensure_ascii=False), encoding="utf-8")
            stub4 = _StubAsr(
                outro_override_by_uid={
                    "u-001": "这一集就先讲到这里感谢收听下集再见请点击订阅",
                    "u-059": "这一集就先讲到这里感谢收听下集再见请点击订阅",
                }
            )
            worker._get_asr_engine = lambda: stub4  # type: ignore[method-assign]
            res4 = worker.handle_recognize_book(
                {"cacheDir": str(cdir), "book": book60, "allowPhase1CacheSeed": False, "emitProgress": False}
            )
            self.assertEqual(res4["stats"]["verifiedAbsentKinds"], [])
            self.assertEqual(res4["stats"]["absenceProbeSkippedEdges"], 0)
            self.assertEqual(len([c for c in stub4.calls if c.endswith(":outro")]), 60)

    def test_07_manual_edit_skips_already_l1_resolved_siblings(self) -> None:
        """Verify saving 1 manual mark on an unresolved chapter of a 500-chapter book skips scanning
        already-L1-resolved chapters, completing synchronously instead of timing out."""
        from acoustic import fingerprint as fp_mod
        from acoustic.fingerprint import EdgeWindow
        from bridge.v2_boundary_worker import BoundaryWorkerV2

        worker = BoundaryWorkerV2(toolchain_path=V2_ROOT / "env" / "toolchain.json", threads=2, nice_level=0)
        n = 500
        units = []
        l1_edges = {}
        unresolved_set = {100, 101, 102, 103, 104, 105}
        for i in range(n):
            uid = f"u-{i:04d}"
            cs, ce = float(i * 600), float((i + 1) * 600)
            units.append(
                {
                    "unitId": uid,
                    "chapterId": f"ch-{i:04d}",
                    "version": "v1",
                    "index": i,
                    "title": f"长书 第{i + 1:04d}集",
                    "start": cs,
                    "end": ce,
                    "eligible": True,
                    "parts": [{"fileId": f"f-{i}", "filePath": f"/fake/{i}.m4a", "trackStartOffset": cs, "trackDuration": 600.0, "start": cs, "end": ce, "fileStart": 0.0, "fileEnd": 600.0}],
                }
            )
            if i in unresolved_set:
                l1_edges[f"{uid}:intro"] = {"hit": False, "kind": "intro", "matchType": "none", "l1Resolved": False, "start": None, "end": None, "duration": 0.0}
            else:
                l1_edges[f"{uid}:intro"] = {"hit": True, "kind": "intro", "matchType": "full", "l1Resolved": True, "mayHavePostIntroPromo": False, "templateId": "tmpl-intro-0", "similarity": 0.95, "start": cs, "end": cs + 17.0, "adjacentSpeechBoundary": cs + 18.0}
            l1_edges[f"{uid}:outro"] = {"hit": False, "kind": "outro", "matchType": "none", "l1Resolved": False, "start": None, "end": None, "duration": 0.0}

        book = {
            "bookId": "synthetic-500-manual-sync",
            "title": "大书手标测试",
            "assetRevision": "rev-500-1",
            "geometryRevision": "geom-500-1",
            "duration": float(n * 600),
            "tracks": [{"index": i + 1, "ino": str(i + 1), "startOffset": float(i * 600), "duration": 600.0, "path": f"/fake/{i}.m4a", "filename": f"{i}.m4a"} for i in range(n)],
            "units": units,
        }
        book_cache = {
            "schemaVersion": "v2-book-cache-1",
            "bookId": book["bookId"],
            "title": book["title"],
            "assetRevision": book["assetRevision"],
            "geometryRevision": book["geometryRevision"],
            "isM4b": False,
            "l1": {"templates": {"intro": [{"templateId": "tmpl-intro-0"}], "outro": []}, "edges": l1_edges, "verifiedClusters": {"tmpl-intro-0": True}},
            "asr": {},
            "sampledUnitIds": [],
            "inducedRules": [],
            "tokenEstimate": {},
            "promptPayload": {},
        }

        rng = np.random.default_rng(42)
        ad_pat = rng.standard_normal((250, 40)).astype(np.float32)
        ad_pat /= np.linalg.norm(ad_pat, axis=1, keepdims=True)
        other_pat = rng.standard_normal((250, 40)).astype(np.float32)
        other_pat /= np.linalg.norm(other_pat, axis=1, keepdims=True)
        extracted_uids: list[str] = []
        orig_extract = fp_mod.extract_edge_window

        def _fake_extract(unit_id, kind, chapter_start, chapter_end, parts, **kw):
            extracted_uids.append(f"{unit_id}:{kind}")
            feats = np.zeros((450, 40), dtype=np.float32)
            idx_num = int(unit_id.split("-")[1])
            if kind == "intro" and idx_num in unresolved_set:
                feats[:250] = ad_pat
                feats[250:] = other_pat[:200]
            else:
                feats[:250] = other_pat
                feats[250:] = other_pat[:200]
            valid = np.ones((450,), dtype=np.bool_)
            energy = np.full((450,), 0.08, dtype=np.float32)
            rms_db = np.full((450,), -22.0, dtype=np.float32)
            flux = np.full((450,), 0.1, dtype=np.float32)
            vad = [{"start": chapter_start + 0.2, "end": chapter_start + 24.5}, {"start": chapter_start + 26.0, "end": chapter_start + 44.0}]
            return EdgeWindow(
                unit_id=unit_id, chapter_id="", title="", kind=kind,
                chapter_start=chapter_start, chapter_end=chapter_end,
                window_start=chapter_start, window_end=chapter_start + 45.0,
                features=feats, valid=valid, energy=energy, rms_db=rms_db,
                spectral_flux=flux, vad_segments=vad, step=0.1, is_m4b=False,
            )

        fp_mod.extract_edge_window = _fake_extract  # type: ignore[assignment]
        try:
            u100 = units[100]
            _, derived_hits, _ = worker._build_human_reference_artifacts(
                book=book,
                book_cache=book_cache,
                human_refs=[{"id": "href-100", "unitId": u100["unitId"], "kind": "intro", "start": u100["start"], "end": u100["start"] + 25.0}],
                negative_streams=[],
                target_units=units,
                locked_edges={f"{u100['unitId']}:intro": {"status": "present", "ranges": [{"start": u100["start"], "end": u100["start"] + 25.0}]}},
            )
        finally:
            fp_mod.extract_edge_window = orig_extract  # type: ignore[assignment]

        # Must extract ONLY u-0100 (intro+outro check) + 5 unresolved siblings (u-0101..u-0105) = 7 total, NOT 500!
        self.assertLessEqual(len(extracted_uids), 8, msg=f"Should skip 494 already-L1-resolved chapters, extracted {len(extracted_uids)}")
        self.assertEqual(set(derived_hits.keys()), {f"u-{i:04d}:intro" for i in range(101, 106)})

    def test_08_rerecognize_preserves_regime_verified_absent_kinds(self) -> None:
        """Re-running recognize_book when L1 already has active-regime outro templates must preserve confirmed prefix-absent outro regime without re-ASR'ing absent edges."""
        from bridge import v2_boundary_worker as bw

        n_units = 60
        units = []
        l1_edges: dict[str, dict] = {}
        absent_uids = [f"u-{i:04d}" for i in range(40)]
        for i in range(n_units):
            uid = f"u-{i:04d}"
            st = float(i * 600)
            en = st + 600.0
            units.append(
                {
                    "unitId": uid,
                    "chapterId": f"c-{i:04d}",
                    "version": "v1",
                    "index": i,
                    "title": f"第{i+1}集",
                    "start": st,
                    "end": en,
                    "eligible": True,
                    "parts": [{"fileId": f"f-{i}", "filePath": f"/fake/{i}.m4a", "trackStartOffset": st, "trackDuration": 600.0, "start": st, "end": en, "fileStart": 0.0, "fileEnd": 600.0}],
                }
            )
            l1_edges[f"{uid}:intro"] = {
                "hit": True,
                "l1Resolved": True,
                "start": st,
                "end": st + 16.0,
                "clusterId": "tmpl-intro-0",
                "similarity": 0.96,
                "acousticConfidence": 0.96,
                "reason": "l1-test",
            }
            if i >= 40:
                l1_edges[f"{uid}:outro"] = {
                    "hit": True,
                    "l1Resolved": True,
                    "start": en - 12.0,
                    "end": en,
                    "clusterId": "tmpl-outro-0",
                    "similarity": 0.95,
                    "acousticConfidence": 0.95,
                    "reason": "l1-test",
                }
            else:
                l1_edges[f"{uid}:outro"] = {"hit": False, "similarity": 0.1, "reason": "no-hit"}

        book = {
            "bookId": "synth-rerecog-regime",
            "title": "重识别缓存复用测试书",
            "assetRevision": "rev-rerecog-1",
            "geometryRevision": "geom-1",
            "duration": float(n_units * 600),
            "tracks": [],
            "units": units,
        }

        asr_calls: list[str] = []

        class _CountingAsr:
            def transcribe_edge(self, unit, kind, book_id, book_title):
                asr_calls.append(f"{unit['unitId']}:{kind}")
                st = float(unit["start"]) if kind == "intro" else float(unit["end"]) - 15.0
                return {"words": [{"text": "正文", "start": st + 1.0, "end": st + 2.0}], "vadSegments": []}

        with tempfile.TemporaryDirectory(prefix="v2-rerecog-regime-") as tmp:
            cache_dir = pathlib.Path(tmp)
            worker = bw.BoundaryWorkerV2(toolchain_path=V2_ROOT / "env" / "toolchain.json", threads=2, nice_level=0)
            cache_file = worker._book_cache_path(cache_dir, book["bookId"])
            # Pre-seed L1 + confirmed prefix-absent outro regime + cluster representative ASR
            book_cache = {
                "schemaVersion": "v2-book-cache-1",
                "bookId": book["bookId"],
                "title": book["title"],
                "assetRevision": book["assetRevision"],
                "geometryRevision": book["geometryRevision"],
                "isM4b": False,
                "l1": {
                    "templates": {
                        "intro": [{"templateId": "tmpl-intro-0"}],
                        "outro": [{"templateId": "tmpl-outro-0"}],
                    },
                    "edges": l1_edges,
                    "verifiedClusters": {"tmpl-intro-0": True, "tmpl-outro-0": True},
                    "verifiedAbsentKinds": {
                        "outro": {
                            "confirmed": True,
                            "scope": "regime",
                            "regime": "prefix-0..39",
                            "absentCount": len(absent_uids),
                            "activeCount": 20,
                            "absentUnitIds": absent_uids,
                            "probeCount": 8,
                            "probeUnitIds": absent_uids[:8],
                            "confirmedAt": "2026-11-25T00:00:00Z",
                        }
                    },
                },
                "asr": {
                    "u-0000:intro": {"words": [{"text": "欢迎收听", "start": 0.5, "end": 2.0}], "vadSegments": []},
                    "u-0040:outro": {"words": [{"text": "本集播讲完毕", "start": 24590.0, "end": 24598.0}], "vadSegments": []},
                },
                "sampledUnitIds": [],
                "inducedRules": [],
                "tokenEstimate": {},
                "promptPayload": {},
            }
            bw._atomic_write_json_0600(cache_file, book_cache)

            worker._asr_engine = _CountingAsr()  # type: ignore[assignment]
            res = worker.handle_recognize_book(
                {
                    "op": "recognize_book",
                    "cacheDir": str(cache_dir),
                    "book": book,
                    "activeRules": [],
                    "allowPhase1CacheSeed": False,
                }
            )
            self.assertIn("stats", res)
            absent_set = set(absent_uids)
            absent_outro_asr = [c for c in asr_calls if c.endswith(":outro") and c[:-6] in absent_set]
            # Only L3 rule-induction sample units (<= 3) may be transcribed; all other confirmed-absent outros are skipped
            self.assertLessEqual(len(absent_outro_asr), 3, msg=f"Should NOT re-ASR confirmed-absent outro regime; called: {absent_outro_asr}")
            self.assertGreaterEqual(res["stats"]["absenceProbeSkippedEdges"], 37)
            self.assertIn("outro", res["stats"]["verifiedAbsentKinds"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
