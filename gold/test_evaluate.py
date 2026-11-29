import unittest
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from evaluate import evaluate_predictions


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.gold = {
            "datasetName": "unit-test-gold",
            "edges": [
                {
                    "bookId": "b1",
                    "bookTitle": "Book 1",
                    "unitId": "u1",
                    "chapterId": "c1",
                    "title": "第1集",
                    "kind": "intro",
                    "chapterStart": 100.0,
                    "chapterEnd": 500.0,
                    "truthStatus": "present",
                    "coreRange": [100.0, 115.0],
                    "fullRange": [100.0, 122.0],
                    "bodyProtectedZone": [122.15, 500.0],
                    "chapterAnnouncementSpan": [122.15, 124.0],
                    "utteranceSpans": [[101.0, 113.5], [115.5, 121.8]],
                    "notes": "Studio intro + optional tagline before 第1集",
                },
                {
                    "bookId": "b1",
                    "bookTitle": "Book 1",
                    "unitId": "u1",
                    "chapterId": "c1",
                    "title": "第1集",
                    "kind": "outro",
                    "chapterStart": 100.0,
                    "chapterEnd": 500.0,
                    "truthStatus": "present",
                    "coreRange": [490.0, 500.0],
                    "fullRange": None,
                    "bodyProtectedZone": [122.15, 489.0],
                    "chapterAnnouncementSpan": None,
                    "utteranceSpans": [[491.0, 496.5]],
                    "notes": "Standard outro + BGM",
                },
                {
                    "bookId": "b1",
                    "bookTitle": "Book 1",
                    "unitId": "u2",
                    "chapterId": "c2",
                    "title": "第2集",
                    "kind": "intro",
                    "chapterStart": 500.0,
                    "chapterEnd": 900.0,
                    "truthStatus": "present",
                    "coreRange": [500.0, 512.0],
                    "fullRange": None,
                    "bodyProtectedZone": [512.15, 900.0],
                    "chapterAnnouncementSpan": [512.15, 513.8],
                    "utteranceSpans": [[500.0, 511.2]],  # M4B drifted start at chapterStart!
                    "notes": "M4B drifted intro starting at chapterStart",
                },
                {
                    "bookId": "b1",
                    "bookTitle": "Book 1",
                    "unitId": "u2",
                    "chapterId": "c2",
                    "title": "第2集",
                    "kind": "outro",
                    "chapterStart": 500.0,
                    "chapterEnd": 900.0,
                    "truthStatus": "none",
                    "coreRange": None,
                    "fullRange": None,
                    "bodyProtectedZone": [512.15, 900.0],
                    "chapterAnnouncementSpan": None,
                    "utteranceSpans": [],
                    "notes": "No outro",
                },
            ],
        }

    def test_perfect_core_and_full_and_coalescing(self):
        preds = {
            "rows": [
                {"unitId": "u1", "kind": "intro", "status": "present", "range": [100.0, 122.0]},
                {"unitId": "u1", "kind": "outro", "status": "present", "range": [490.1, 500.0]},
                {"unitId": "u2", "kind": "intro", "status": "present", "range": [500.0, 511.9]},
                {"unitId": "u2", "kind": "outro", "status": "none"},
            ]
        }
        rep = evaluate_predictions(preds, self.gold, tolerance=0.35)
        ov = rep["overall"]
        self.assertEqual(ov["automaticCoverage"], 1.0)
        self.assertEqual(ov["precision"], 1.0)
        self.assertEqual(ov["strictSafePrecision"], 1.0)
        self.assertEqual(ov["strictEndToEndAccuracy"], 1.0)
        self.assertEqual(ov["safety"]["bodyTruncationCount"], 0)
        self.assertEqual(ov["safety"]["midSentenceCutCount"], 0)
        self.assertTrue(rep["m4bBoundaryCoalescing"][0]["playbackCoalescesSeamless"])

    def test_mid_sentence_cut_and_chapter_announcement_veto(self):
        preds = {
            "rows": [
                # Cuts right inside optional tagline [115.5, 121.8] at 118.5!
                {"unitId": "u1", "kind": "intro", "status": "present", "range": [100.0, 118.5]},
                # Leaves 3.5s residual BGM at tail!
                {"unitId": "u1", "kind": "outro", "status": "present", "range": [490.0, 496.5]},
                # Eats chapter announcement [512.15, 513.8]!
                {"unitId": "u2", "kind": "intro", "status": "present", "range": [500.0, 513.0]},
                {"unitId": "u2", "kind": "outro", "status": "unresolved"},
            ]
        }
        rep = evaluate_predictions(preds, self.gold, tolerance=0.35)
        ov = rep["overall"]
        self.assertEqual(ov["safety"]["midSentenceCutCount"], 1)
        self.assertEqual(ov["safety"]["bodyTruncationCount"], 1)
        self.assertEqual(ov["safety"]["chapterAnnouncementTruncationCount"], 1)
        self.assertAlmostEqual(ov["bgmEnvelope"]["outroTrailingLeftoverSeconds"], 3.5, places=3)
        self.assertEqual(ov["safelyExactPresentCount"], 0)

    def test_gold_benchmarks_self_consistency_and_holdout_disjointness(self):
        import json
        gold_dir = pathlib.Path(__file__).resolve().parent
        g120 = json.loads((gold_dir / "gold-120.json").read_text())
        gh40 = json.loads((gold_dir / "gold-holdout-40.json").read_text())

        self.assertEqual(len(g120["edges"]), 120)
        self.assertEqual(len(gh40["edges"]), 40)

        u120 = {e["unitId"] for e in g120["edges"]}
        u40 = {e["unitId"] for e in gh40["edges"]}
        c120 = {e["chapterId"] for e in g120["edges"]}
        c40 = {e["chapterId"] for e in gh40["edges"]}
        self.assertEqual(len(u120 & u40), 0, "Holdout unitIds must be disjoint from gold-120")
        self.assertEqual(len(c120 & c40), 0, "Holdout chapterIds must be disjoint from gold-120")

        for g in (g120, gh40):
            for mode in ("coreRange", "fullRange"):
                preds = {
                    "rows": [
                        {
                            "unitId": e["unitId"],
                            "kind": e["kind"],
                            "status": e["truthStatus"],
                            "range": (e.get(mode) or e["coreRange"]) if e["truthStatus"] == "present" else None,
                        }
                        for e in g["edges"]
                    ]
                }
                rep = evaluate_predictions(preds, g, tolerance=0.35)
                ov = rep["overall"]
                self.assertEqual(ov["automaticCoverage"], 1.0)
                self.assertEqual(ov["strictSafePrecision"], 1.0)
                self.assertEqual(ov["strictEndToEndAccuracy"], 1.0)
                self.assertEqual(ov["safety"]["bodyTruncationCount"], 0)
                self.assertEqual(ov["safety"]["chapterAnnouncementTruncationCount"], 0)
                self.assertEqual(ov["safety"]["midSentenceCutCount"], 0)
                if g is gh40:
                    self.assertEqual(len(rep["m4bBoundaryCoalescing"]), 2)
                    self.assertTrue(all(c["playbackCoalescesSeamless"] for c in rep["m4bBoundaryCoalescing"]))


if __name__ == "__main__":
    unittest.main()
