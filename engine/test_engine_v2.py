"""Comprehensive unit tests for the v2 Recognition Engine (`engine/`)."""

from __future__ import annotations

import unittest

from engine.anchor_dsl import compile_rule, find_rule_occurrences
from engine.bgm_envelope import resolve_intro_from_anchor, resolve_outro_from_anchor
from engine.m4b_drift import (
    resolve_m4b_intro,
    resolve_m4b_outro,
    stitch_cross_boundary_words,
    verify_m4b_pair_coalescing,
)
from engine.none_detector import classify_explicit_none
from engine.pipeline import EdgeInputEvidence, evaluate_single_edge
from engine.rule_induction import induce_album_rules_local
from engine.text_norm import WordSpan, detect_chapter_markers


def make_words(segments: list[tuple[str, float, float]], chapter_start: float = 0.0) -> list[WordSpan]:
    """Build `WordSpan` list from `(text, start, end)` phrases split into single-char tokens."""
    out: list[WordSpan] = []
    idx = 0
    for phrase, s, e in segments:
        n = max(1, len(phrase))
        step = (e - s) / n
        for i, ch in enumerate(phrase):
            ws = s + i * step
            we = ws + step * 0.85
            out.append(WordSpan(idx, ch, ws, we, ws - chapter_start, we - chapter_start))
            idx += 1
    return out


class TestEngineV2(unittest.TestCase):
    def test_preserve_chapter_announcement_and_book_title_prefix(self) -> None:
        # Simulates 《大魏读书人》 Ep 1: studio intro ends at 15.81s -> 5.7s BGM -> "大魏读书人 第一集 事业" at 21.51s
        words = make_words(
            [
                ("欢迎收听由喜马拉雅和阅文集团联合出品的大卫读书人作者七月卫什波奖大斌和他的朋友点击订阅第一时间收听精彩内容", 1.47, 15.81),
                ("大卫读书人第一集事业", 21.51, 24.50),
                ("大魏王朝平安县刺骨的寒冷让许青霄瞬间清醒", 25.50, 31.00),
            ]
        )
        rule = compile_rule("欢迎收听 * da wei du shu ren >> 收听精彩内容", "intro", "syllables")
        hits = find_rule_occurrences(rule, words)
        self.assertTrue(hits)
        res = resolve_intro_from_anchor(0.0, 842.19, hits[0], words, book_title="大魏读书人【仅10轨验收样本】")
        self.assertTrue(res.ok)
        self.assertEqual(res.start, 0.0)
        # Must stop 0.15s BEFORE "大卫读书人第一集" (21.51s), NOT eat "大卫读书人"!
        self.assertAlmostEqual(res.end, 21.36, places=2)
        self.assertLessEqual(res.end, 21.51 - 0.14)

    def test_post_intro_tagline_cleanly_bounded(self) -> None:
        # Simulates 《宿命之环》 Ep 3: studio intro -> character tagline -> "第三集 梦" -> story
        words = make_words(
            [
                ("欢迎收听阅文旗下起点听书独家出品爱潜水的乌贼原著七二九升工厂制作的有声小说宿命之环", 1.71, 10.41),
                ("我亲爱的卷心菜们你们好啊", 11.07, 12.93),
                ("第三集梦", 15.87, 17.80),
                ("卢米安坐在屋顶没有立刻下去", 20.73, 24.00),
            ]
        )
        rule = compile_rule("huan ying shou ting * zhi zuo * you sheng * su ming zhi huan", "intro", "syllables")
        hits = find_rule_occurrences(rule, words)
        self.assertTrue(hits)
        res = resolve_intro_from_anchor(0.0, 774.51, hits[0], words, book_title="宿命之环")
        self.assertTrue(res.ok)
        self.assertTrue(res.used_full_range)
        self.assertEqual(res.start, 0.0)
        self.assertAlmostEqual(res.end, 15.87 - 0.15, places=2)
        self.assertAlmostEqual(res.core_end, 11.07 - 0.15, places=2)

    def test_post_intro_voice_actor_promo_bounded(self) -> None:
        # Simulates 《大魏读书人》 Ep 260: studio intro + voice-actor subscription promo -> "大魏读书人第二百六十集"
        words = make_words(
            [
                ("欢迎收听由喜马拉雅和阅文集团联合出品的大卫读书人作者七月卫什波讲大斌和他的朋友们", 1.71, 12.27),
                ("大家好我是淮平郡王的扮演者顾言请大家点个订阅吧最可恶的竟然还不点订阅你是找死吗", 13.71, 29.10),
                ("大卫读书人第二百六十集", 30.80, 33.40),
                ("正常情况下一个吏员想要晋升难如登天", 34.50, 40.00),
            ]
        )
        rule = compile_rule("欢迎收听 * da wei du shu ren * da bin|bing he ta de peng you men", "intro", "syllables")
        hits = find_rule_occurrences(rule, words)
        self.assertTrue(hits)
        res = resolve_intro_from_anchor(0.0, 678.81, hits[0], words, book_title="大魏读书人")
        self.assertTrue(res.ok)
        self.assertTrue(res.used_full_range)
        self.assertEqual(res.start, 0.0)
        self.assertAlmostEqual(res.end, 30.80 - 0.15, places=2)

    def test_never_cut_mid_sentence_fallback_to_studio_intro(self) -> None:
        # Unbounded story narrative immediately after studio intro with NO chapter announcement:
        # Must NOT cut mid-sentence inside story; must stop cleanly right after studio intro!
        words = make_words(
            [
                ("欢迎收听由喜马拉雅和阅文出品爱潜水的乌贼原著八零八二制作的多人有声小说诡秘之主", 3.39, 11.37),
                ("光怪陆离满是低语的梦境迅速支离破碎熟睡中的周明瑞只觉脑袋抽痛异常仿佛被人用棒子狠狠抡了一下", 15.00, 28.00),
            ]
        )
        rule = compile_rule("huan ying shou ting * chu pin * gui mi zhi zhu", "intro", "syllables")
        hits = find_rule_occurrences(rule, words)
        self.assertTrue(hits)
        res = resolve_intro_from_anchor(0.0, 672.99, hits[0], words, book_title="诡秘之主")
        self.assertTrue(res.ok)
        self.assertFalse(res.used_full_range)
        self.assertEqual(res.start, 0.0)
        self.assertAlmostEqual(res.end, 15.00 - 0.15, places=2)

    def test_cold_open_story_speech_preserved(self) -> None:
        # Genuine 22s cold-open story narrative before `欢迎收听` with NO chapter announcement after intro
        words = make_words(
            [
                ("深夜的街道上空无一人只有远处传来的钟声回荡在雾气弥漫的广场中央克莱恩紧握着手中的左轮手枪一步步退向阴影深处", 0.80, 22.40),
                ("欢迎收听由喜马拉雅和阅文出品的多人有声小说诡秘之主", 24.00, 31.50),
                ("他屏住呼吸等待着脚步声靠近", 34.00, 39.00),
            ]
        )
        rule = compile_rule("huan ying shou ting * chu pin * gui mi zhi zhu", "intro", "syllables")
        hits = find_rule_occurrences(rule, words)
        res = resolve_intro_from_anchor(0.0, 600.0, hits[0], words, book_title="诡秘之主")
        self.assertTrue(res.ok)
        self.assertTrue(res.preserved_cold_open)
        self.assertGreaterEqual(res.start, 22.40 + 0.10)
        self.assertAlmostEqual(res.end, 34.00 - 0.15, places=2)

    def test_outro_rejects_early_false_hit_when_story_resumes_and_extends_to_end(self) -> None:
        # Simulates 《不让江山》 Ep 1768: corrupted "大抢完毕" inside story at 509.8s, real outro at 527.4s, chapter_end=535.04s
        words = make_words(
            [
                ("还是当以大抢完毕稳妥为先我若误事你于阵前砍了我的脑袋", 509.20, 516.50),
                ("李叱也只能点点头你去安排些事吧", 519.00, 523.90),
                ("本集为您播讲完毕更多精彩内容请在喜马拉雅内搜索大斌", 527.39, 532.37),
            ]
        )
        rule = compile_rule("ben ji wei ni|nin bo|po jiang|qiang wan bi", "outro", "syllables")
        hits = find_rule_occurrences(rule, words)
        self.assertTrue(hits)
        res = resolve_outro_from_anchor(0.0, 535.04, hits[0], words)
        self.assertTrue(res.ok)
        self.assertGreater(res.start, 524.0)
        # 0.00s residual BGM: reaches exact chapter.end!
        self.assertEqual(res.end, 535.04)

    def test_m4b_cross_chapter_drift_split_and_coalesce(self) -> None:
        # Simulates 《深夜书屋》 drifted boundary at t = 40617.92s:
        # Ch 48 ends mid-intro ("...感谢收听 欢迎收听由喜马拉雅阅文集团联合出品改编自起点中文网的长篇悬疑")
        # Ch 49 begins mid-intro ("灵异小说深夜书屋作者纯洁的小龙演播传说中的方片k白夜后期制作凡兮欢迎订阅") -> "第四十九集"
        boundary = 40617.92
        ch48_words = make_words(
            [
                ("周泽伸手指着自己的脸很认真的说道我是周泽", 40595.0, 40601.5),
                ("本集播讲完毕更多精彩内容欢迎您来老k的喜马拉雅个人主页感谢收听", 40603.4, 40611.2),
                ("欢迎收听由喜马拉雅阅文集团联合出品改编自起点中文网的长篇悬疑", 40611.8, 40617.90),
            ],
            chapter_start=40000.0,
        )
        ch49_words = make_words(
            [
                ("灵异小说深夜书屋作者纯洁的小龙演播传说中的方片k白夜后期制作凡兮欢迎订阅", 40617.95, 40627.80),
                ("第四十九集", 40629.70, 40631.10),
                ("看这女尸走到了自己的面前大巴车的车主连话都说不出来了", 40632.00, 40639.00),
            ],
            chapter_start=boundary,
        )
        bundle = induce_album_rules_local(
            album_id="shenye",
            book_title="深夜书屋",
            sample_intro_words=[stitch_cross_boundary_words([ch48_words[-15:], ch49_words], boundary)],
            sample_outro_words=[ch48_words],
            sampled_unit_ids=["u48"],
            is_m4b=True,
        )
        intro_rules = [r for r in bundle.rules if r.kind == "intro"]
        outro_rules = [r for r in bundle.rules if r.kind == "outro"]

        stitched_48_outro = stitch_cross_boundary_words([ch48_words, ch49_words[:20]], 40000.0)
        st_out, out_res, _ = resolve_m4b_outro(40000.0, boundary, stitched_48_outro, outro_rules, intro_rules, "深夜书屋")
        self.assertEqual(st_out, "present")
        assert out_res is not None
        self.assertEqual(out_res.end, boundary)  # Not vetoed by `欢迎收听`!

        stitched_49_intro = stitch_cross_boundary_words([ch48_words[-20:], ch49_words], boundary)
        st_in, in_res, _ = resolve_m4b_intro(boundary, 41371.41, stitched_49_intro, intro_rules, "深夜书屋")
        self.assertEqual(st_in, "present")
        assert in_res is not None
        self.assertEqual(in_res.start, boundary)
        self.assertAlmostEqual(in_res.end, 40629.70 - 0.15, places=2)

        coal = verify_m4b_pair_coalescing(
            {"start": out_res.start, "end": out_res.end},
            {"start": in_res.start, "end": in_res.end},
        )
        self.assertTrue(coal["coalesces"])
        self.assertEqual(coal["singleJumpTarget"], in_res.end)

    def test_explicit_none_and_bonus_music_chapter(self) -> None:
        # Bonus music track (`诡秘之主0000-转运仪式主题音乐《灰雾之上》`, 93.35s)
        music_ev = EdgeInputEvidence(
            book_id="guimi",
            book_title="诡秘之主",
            asset_revision="rev1",
            unit_id="u0000",
            chapter_id="c0000",
            chapter_title="诡秘之主0000-转运仪式主题音乐《灰雾之上》",
            chapter_start=221272.19,
            chapter_end=221365.54,
            kind="intro",
            is_m4b=True,
        )
        bundle = induce_album_rules_local("guimi", "诡秘之主", [], [], [])
        pred = evaluate_single_edge(music_ev, bundle)
        self.assertEqual(pred["status"], "none")

        # Coherent closing story narrative -> explicit `none`
        story_tail = make_words(
            [("克莱恩返回了那顶着青铜巨鸟雕像的石碑旁沿灰白的石质阶梯一步一步往下行去耐心的等在原地", 560.0, 595.0)]
        )
        is_none, reason = classify_explicit_none("outro", "第2012集", 0.0, 600.0, story_tail, "诡秘之主")
        self.assertTrue(is_none)
        self.assertIn("coherent-closing-story-body", reason)

    def test_intro_anchor_never_crosses_chapter_marker_when_title_repeated(self) -> None:
        # Simulates 《宿命之环》 008: book title repeated in tagline AND again after `第六百八十九集`
        words = make_words(
            [
                ("欢迎收听阅文旗下起点听书独家出品爱潜水的乌贼原著七二九声工场制作的有声小说宿命之环", 1.20, 10.50),
                ("各位看一下宿命之环好听吗", 12.00, 17.80),
                ("第六百八十九集", 20.47, 22.10),
                ("反正宿命之环的故事还在继续", 24.50, 28.00),
            ]
        )
        bundle = induce_album_rules_local("suming", "宿命之环", [words], [], ["u8"])
        ev = EdgeInputEvidence(
            book_id="suming",
            book_title="宿命之环",
            asset_revision="rev1",
            unit_id="u8",
            chapter_id="c8",
            chapter_title="008",
            chapter_start=0.0,
            chapter_end=744.86,
            kind="intro",
            primary_transcript={"start": 0.0, "end": 60.0, "duration": 60.0, "timestampCoordinateSystem": "book-absolute", "words": [{"text": w.text, "start": w.start, "end": w.end, "windowStart": w.start} for w in words]},
        )
        pred = evaluate_single_edge(ev, bundle)
        self.assertEqual(pred["status"], "present")
        # Must stop 0.15s BEFORE `第六百八十九集` (20.47s), NOT cross over to `反正宿命之环` (26.5s)!
        self.assertAlmostEqual(pred["end"], 20.47 - 0.15, places=2)

    def test_skit_integrated_studio_credit_without_huanying(self) -> None:
        # Simulates 《诡秘之主》 Ch 2047 skit: character dialogue flows directly into `由喜马拉雅和阅文出品...诡秘之主`
        words = make_words(
            [
                ("弗兰克不要让蘑菇说话更不要试图让他们复述", 2.81, 7.42),
                ("由喜马拉雅和阅文出品爱潜水的乌贼原著八零八二制作的多人有声小说诡秘之主", 7.43, 15.85),
                ("第两千零四十七集", 23.54, 25.29),
                ("狂暴的海浪拍击着船舷", 27.90, 31.00),
            ]
        )
        sample_std = make_words(
            [
                ("欢迎收听由喜马拉雅和阅文出品爱潜水的乌贼原著八零八二制作的多人有声小说诡秘之主", 2.0, 11.5),
                ("第五十二集", 20.0, 21.5),
            ]
        )
        bundle = induce_album_rules_local("guimi", "诡秘之主", [sample_std], [], ["u52"], is_m4b=True)
        ev = EdgeInputEvidence(
            book_id="guimi",
            book_title="诡秘之主",
            asset_revision="rev1",
            unit_id="u2047",
            chapter_id="c2047",
            chapter_title="诡秘之主2047-去面对",
            chapter_start=0.0,
            chapter_end=500.0,
            kind="intro",
            is_m4b=True,
            primary_transcript={"start": 0.0, "end": 60.0, "duration": 60.0, "timestampCoordinateSystem": "book-absolute", "words": [{"text": w.text, "start": w.start, "end": w.end, "windowStart": w.start} for w in words]},
        )
        pred = evaluate_single_edge(ev, bundle)
        self.assertEqual(pred["status"], "present")
        self.assertEqual(pred["start"], 0.0)
        self.assertAlmostEqual(pred["end"], 23.54 - 0.15, places=2)


if __name__ == "__main__":
    unittest.main()
