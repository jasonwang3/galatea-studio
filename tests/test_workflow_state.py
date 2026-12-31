"""Exercise live graph updates with local images and simulated Agent calls."""

from hashlib import sha256
import asyncio
import json
import tempfile
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, patch

import desktop
import engine
import model_flow
import prompt_archive
import workflow_state
from tests import test_model_flow
from tests.test_flow import png, rating


class SheetProgress(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(desktop, "RUNS", self.root))
        self.judge = AsyncMock(return_value=rating(96))
        self.blind = AsyncMock(return_value={"note": "一致"})
        self.draw = AsyncMock(side_effect=[png(i) for i in range(8)])
        self.enterContext(
            patch.multiple(
                engine,
                RUNS=self.root,
                generate=self.draw,
                evaluate=self.judge,
                parse_brief=AsyncMock(return_value={}),
                blind_review=self.blind,
            )
        )
        self.job = engine.create("工作流", mode="direct", retries=1)

    def public(self):
        return desktop.public(engine.load(self.job))["workflow"]

    async def test_parallel_reviews_identify_real_agents_and_stop_independently(self):
        judge_ready, blind_ready, release_judge, release_blind = (asyncio.Event() for _ in range(4))

        async def judge(s):
            with prompt_archive.request(
                "judge",
                "审图总监",
                "审图原文",
                [],
                {
                    "provider": "test",
                    "providerName": "测试审图",
                    "model": "example",
                    "private": "不应暴露",
                },
            ):
                judge_ready.set()
                await release_judge.wait()
            return rating(97)

        async def blind(*args):
            with prompt_archive.request("blind", "盲审", "盲审原文", [], {"provider": "other"}):
                blind_ready.set()
                await release_blind.wait()
            return {"note": "一致"}

        self.judge.side_effect = judge
        self.blind.side_effect = blind
        task = asyncio.create_task(engine.run(self.job))
        try:
            async with asyncio.timeout(5):
                await asyncio.gather(judge_ready.wait(), blind_ready.wait())
                nodes = self.public()["nodes"]
                self.assertEqual(nodes["draw"]["status"], "done")
                self.assertEqual(nodes["measure"]["status"], "skipped")  # Synthetic image is too small.
                self.assertEqual(nodes["review"]["status"], "running")
                self.assertEqual(nodes["review"]["providerName"], "测试审图")
                self.assertEqual(nodes["blind"]["status"], "running")
                self.assertEqual(nodes["blind"]["provider"], "other")
                self.assertNotIn("不应暴露", json.dumps(nodes, ensure_ascii=False))
                self.assertNotIn("原文", json.dumps(nodes, ensure_ascii=False))
                release_judge.set()
                while self.public()["nodes"]["review"]["status"] == "running":
                    await asyncio.sleep(0.01)
                nodes = self.public()["nodes"]
                self.assertEqual(nodes["review"]["status"], "done")
                self.assertGreaterEqual(nodes["review"]["ended"], nodes["review"]["started"])
                self.assertEqual(nodes["blind"]["status"], "running")
        finally:
            release_judge.set()
            release_blind.set()
            await task
        self.assertEqual(self.public()["nodes"]["diversity"]["status"], "skipped")
        self.assertEqual(self.public()["nodes"]["decide"]["status"], "done")

    async def test_rework_resets_downstream_and_preserves_previous_draft(self):
        drafts = []

        async def draw(s):
            drafts.append(self.public())
            return png(len(drafts))

        self.draw.side_effect = draw
        self.judge.side_effect = [rating(84, fatal=True), rating(98), rating(99)]
        await engine.run(self.job)
        self.assertFalse(drafts[0]["rework"])
        self.assertTrue(drafts[1]["rework"])
        self.assertEqual(drafts[1]["attempt"], 2)
        self.assertEqual(drafts[1]["previous"], "01-muscle.png")
        self.assertIn("裁切", drafts[1]["reason"])
        self.assertEqual(drafts[1]["nodes"]["draw"]["status"], "running")
        self.assertEqual(drafts[1]["nodes"]["review"]["status"], "waiting")
        self.assertEqual(drafts[1]["nodes"]["parse"]["status"], "done")
        engine.prepare_refine(self.job, fix="改成短发")
        self.assertEqual(self.public()["reason"], "改成短发")
        await engine.run(self.job)
        self.assertEqual(drafts[2]["previous"], "02-muscle.png")
        self.assertEqual(self.public()["attempt"], 3)

    async def test_revising_a_sheet_retires_the_previous_model_progress(self):
        state = await engine.run(self.job)
        engine.persist(state, model_status="failed", model_note="旧模型",
                       model_workflow=workflow_state.snapshot(workflow_state.MODEL_NODES))
        engine.prepare_refine(self.job, fix="调整肩宽")
        current = engine.load(self.job)
        self.assertNotIn("model_status", current)
        self.assertNotIn("model_workflow", current)
        self.assertTrue(current["workflow"]["rework"])

    async def test_pause_and_resume_review_keeps_the_draft(self):
        self.blind.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await engine.run(self.job)
        self.assertEqual(self.public()["nodes"]["blind"]["status"], "paused")
        self.assertEqual(self.public()["nodes"]["review"]["status"], "done")
        self.blind.side_effect = None
        await engine.run(self.job)
        self.assertEqual(self.public()["nodes"]["blind"]["status"], "done")
        self.assertEqual(self.public()["attempt"], 1)
        self.draw.assert_awaited_once()

    async def test_communication_retry_is_not_rework(self):
        self.judge.side_effect = [TimeoutError(), rating(95)]
        retries = []

        async def sleep(seconds):
            if seconds == 4:
                retries.append(self.public())

        with patch.object(engine.asyncio, "sleep", sleep):
            await engine.run(self.job)
        self.assertEqual(retries[0]["nodes"]["review"]["status"], "retrying")
        self.assertFalse(retries[0]["rework"])
        self.assertEqual(self.public()["attempt"], 1)

    async def test_diversity_runs_separately_and_resume_preserves_finished_review(self):
        progress = []

        async def compare(*args):
            progress.append(self.public())
            if len(progress) == 1:
                raise PermissionError("请重新登录")
            return {"similarity": [20], "closest": ""}

        peer = self.root / "peer.png"
        peer.write_bytes(png(9))
        def select(job, audit):
            audit["selected"]=[dict(name="角色", id=peer.parent.name, file=peer.name,
                                    sha256=sha256(peer.read_bytes()).hexdigest())]
            return [("角色",peer)]

        with (
            patch.object(engine, "_diversity_peers", side_effect=select),
            patch.object(engine, "diversity_review", compare),
        ):
            with self.assertRaises(PermissionError):
                await engine.run(self.job)
            self.assertEqual(self.public()["nodes"]["diversity"]["status"], "failed")
            await engine.run(self.job)
        self.assertEqual(progress[0]["nodes"]["diversity"]["status"], "running")
        self.assertEqual(progress[1]["nodes"]["review"]["status"], "done")
        self.assertEqual(self.public()["nodes"]["diversity"]["status"], "done")
        self.draw.assert_awaited_once()
        self.judge.assert_awaited_once()

    async def test_legacy_review_and_manual_acceptance(self):
        self.judge.return_value = rating(80, fatal=True)
        state = await engine.run(self.job)
        self.assertEqual(self.public()["nodes"]["decide"]["status"], "needs-review")
        state.pop("workflow")
        engine.persist(state)
        self.assertEqual(self.public()["nodes"]["decide"]["status"], "needs-review")
        engine.accept_candidate(self.job, "01-muscle.png")
        graph = self.public()
        self.assertEqual(graph["attempt"], 1)
        self.assertEqual(graph["nodes"]["decide"]["status"], "done")
        self.assertNotIn("provider", graph["nodes"]["draw"])


class ModelProgress(unittest.TestCase):
    def test_model_repair_tracks_both_local_and_agent_driven_rounds(self):
        case = test_model_flow.ModelWorkflow()
        case.setUp()
        self.addCleanup(case.doCleanups)
        snapshots = []
        with patch.object(model_flow, "build", partial(model_flow.build, on_workflow=snapshots.append)):
            case.build(
                ratios=[{}, {}, {}],
                folds=[23, 4, 4],
                reviews=[
                    dict(case.approved, approved=False, issues=["下颌"], adjustments={"jaw": 1.1}),
                    case.approved,
                ],
            )
        self.assertEqual(snapshots[0]["nodes"]["recognize"]["status"], "running")
        self.assertTrue(
            any(
                all(s["nodes"][key]["status"] == "running" for key in ("shape", "geometry"))
                for s in snapshots
            )
        )
        local = next(s for s in snapshots if s["attempt"] == 2)
        self.assertIn("口周", local["reason"])
        self.assertEqual(local["nodes"]["repair"]["status"], "skipped")
        third = next(s for s in snapshots if s["nodes"]["repair"]["status"] == "running")
        self.assertTrue(third["rework"])
        self.assertEqual(third["attempt"], 3)
        self.assertIn("下颌", third["reason"])
        self.assertEqual(snapshots[-1]["nodes"]["rig"]["status"], "done")
        self.assertEqual(snapshots[-1]["nodes"]["identity"]["status"], "done")
        self.assertEqual(snapshots[-1]["nodes"]["motion"]["status"], "done")

    def test_interrupted_model_does_not_appear_running_or_mutate_journal(self):
        model = workflow_state.snapshot(workflow_state.MODEL_NODES)
        workflow_state.mark(model, "sculptor", "running")
        data = {
            "status": "done",
            "workflow": workflow_state.snapshot(workflow_state.SHEET_NODES),
            "model_status": "paused",
            "model_workflow": model,
        }
        workflow_state.decorate(data)
        self.assertEqual(data["model_workflow"]["nodes"]["sculptor"]["status"], "paused")
        self.assertEqual(model["nodes"]["sculptor"]["status"], "running")
