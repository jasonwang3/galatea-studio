import asyncio
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from PIL import Image

import artist
import engine


def png(n=0, wh=(180, 120)):
    stream = io.BytesIO()
    im = Image.new("RGB", wh, (220, 222, 220))
    for col_x in (30, 82, 134):
        if col_x + 16 < wh[0] and wh[1] > 30:
            for x in range(col_x, col_x + 14):
                for y in range(15, wh[1] - 15):
                    im.putpixel((x, y), (40 + (n * 9) % 180, 95, 120))
    im.save(stream, format="PNG")
    return stream.getvalue()


def rating(score, fatal=False, scores=None):
    return {
        "score": score,
        "scores": scores if scores is not None else [score] * 5,
        "note": "审图依据",
        "fix": "加强三角肌外缘与腹外斜肌马甲线转折",
        "fatal": ["裁切"] if fatal else [],
    }


class Refinement(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.inputs = []

        async def draw(s):
            self.inputs.append([p.name for p in artist.input_images(s)])
            return png(len(self.inputs))

        self.judge = AsyncMock(return_value=rating(95))
        self.enterContext(
            patch.multiple(
                engine,
                RUNS=self.root,
                generate=draw,
                evaluate=self.judge,
                parse_brief=AsyncMock(return_value={}),
                blind_review=AsyncMock(return_value={"note": "一致"}),
            )
        )

    async def test_refine_keeps_higher_scoring_old_final_out_of_selection(self):
        job = engine.create("更新肤色")
        self.judge.side_effect = [rating(n) for n in (95, 97, 96, 93)]
        old = await engine.run(job)
        engine.prepare_refine(job, stage=1, fix="降低肤色饱和度")
        new = await engine.run(job)
        self.assertEqual(new["status"], "done")
        self.assertEqual(self.inputs[-2:], [["01-clay.png", "02-skin.png"], ["04-skin.png"]])
        self.assertEqual(new["accepted"]["2"], "05-muscle.png")
        self.assertEqual((self.root / job / "final.png").read_bytes(), png(5))
        self.assertEqual(new["events"][:3], old["events"])

    async def test_manual_change_of_base_invalidates_all_later_stages(self):
        job = engine.create("重选头部", target="head")
        # Stage 0 passes deterministically as 3D clay; refine stage 0 to create a 2nd shape candidate
        await engine.run(job)
        engine.prepare_refine(job, stage=0, fix="微调颧骨")
        await engine.run(job)
        engine.accept_candidate(job, "01-shape.png")
        new = await engine.run(job)
        self.assertEqual(self.inputs[-3:], [["01-shape.png"], ["09-skin.png"], ["10-eyes.png"]])
        self.assertEqual(new["accepted"]["3"], "11-finish.png")

    async def test_new_round_with_no_good_final_needs_review(self):
        job = engine.create("重画白模", retries=0)
        await engine.run(job)
        engine.prepare_refine(job, stage=0, fix="加宽下颌")
        self.judge.side_effect = [rating(95), rating(95), rating(98, True), rating(99, True)]
        new = await engine.run(job)
        self.assertEqual(new["status"], "needs-review")
        self.assertNotIn("2", new["accepted"])
        self.assertFalse((self.root / job / "final.png").exists())

    async def test_resume_legacy_refine_propagates_stage_boundary(self):
        job = engine.create("升级前暂停的精修")
        await engine.run(job)
        queued = engine.prepare_refine(job, stage=0, fix="调整下颌")
        engine.persist(queued, stage_since={"0": 3, "2": 1}, status="paused")
        self.assertEqual(engine.load(job)["stage_since"], {"0": 3, "1": 3, "2": 3})
        self.judge.return_value = rating(91)
        new = await engine.run(job)
        self.assertEqual(new["accepted"]["2"], "06-muscle.png")

    async def test_refine_again_keeps_pinned_base_and_discards_pending(self):
        job = engine.create("调整定稿", mode="direct")
        await engine.run(job)
        engine.prepare_refine(job, fix="加深肤色")
        self.judge.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await engine.run(job)
        engine.prepare_refine(job, fix="略微加深肤色")
        self.judge.side_effect = None
        new = await engine.run(job)
        self.assertEqual(self.inputs, [[], ["01-muscle.png"], ["01-muscle.png"]])
        self.assertEqual(new["accepted"]["2"], "03-muscle.png")

    async def test_accept_paused_upstream_draft_redraws_the_unreviewed_next_stage(self):
        job = engine.create("重新选择肌肤稿")
        # Stage 0 passes deterministically; Stage 1 retries once (82 -> 95); Stage 2 cancels in review
        self.judge.side_effect = [rating(82), rating(95), asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await engine.run(job)
        self.assertEqual(engine.load(job)["pending"], "04-muscle.png")
        engine.accept_candidate(job, "02-skin.png")
        self.judge.side_effect = None
        new = await engine.run(job)
        self.assertEqual(self.inputs[-1], ["02-skin.png"])
        self.assertEqual(new["accepted"]["1"], "02-skin.png")
        self.assertEqual(new["accepted"]["2"], "05-muscle.png")

    async def test_refine_another_stage_while_review_paused(self):
        job = engine.create("重塑白模")
        # Stage 0 passes deterministically; Stage 1 cancels during review
        self.judge.side_effect = [asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await engine.run(job)
        self.assertEqual(engine.load(job)["pending"], "02-skin.png")
        engine.prepare_refine(job, stage=0, fix="拉宽肩膀")
        queued = engine.load(job)
        self.assertIsNone(queued["pending"])
        self.assertEqual(queued["probe"], {})
        self.judge.side_effect = None
        new = await engine.run(job)
        self.assertTrue(new["accepted"]["0"].endswith("-clay.png"))
        self.assertNotIn("02-skin.png", new["accepted"].values())
        self.assertEqual((self.root / job / "final.png").read_bytes(), png(5))

    async def test_repeated_paused_refinements_do_not_reuse_or_overwrite_unreviewed_files(self):
        job = engine.create("快速成稿", mode="direct")
        self.judge.side_effect = asyncio.CancelledError()
        for _ in range(2):
            with self.assertRaises(asyncio.CancelledError):
                await engine.run(job)
            engine.prepare_refine(job, fix="调整肤色")
        self.judge.side_effect = None
        new = await engine.run(job)
        for i in (1, 2, 3):
            self.assertEqual((self.root / job / f"{i:02}-muscle.png").read_bytes(), png(i))
        self.assertEqual(new["accepted"]["2"], "03-muscle.png")
        self.assertEqual([e["file"] for e in new["events"]], ["03-muscle.png"])
