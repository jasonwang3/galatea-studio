"""No real Codex calls or writes to user runs."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np

import static_research as rd
import static_review as sr


def recipe():
    return {
        "source": rd.REFERENCE,
        "lesson": "仅作用于大腿局部的顶点颜色。",
        "steps": [{"op": "inverse", "gain": 0.5, "mode": "both", "repeat": 2}],
    }


def gap():
    return {
        "round": 1,
        "failed": ["整体造型"],
        "fit": {"root_fair": 0.8},
        "vision": {"issues": ["大腿至膝部斜纹"]},
        "repair": {"design": "研发缺口[leg] 大腿白模无对应起伏，缺少局部材质算子"},
    }


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    def test_invalid_programs(self):
        for changes in (
            {"op": "exec"},
            {"code": "foo"},
            {"gain": float("nan")},
            {"repeat": True},
            {"repeat": 9},
            {"gain": 1.2},
            {"mode": "unlocked"},
        ):
            plan = recipe()
            plan["steps"][0].update(changes)
            with self.assertRaises(ValueError):
                rd.validate("leg", plan)
        with self.assertRaises(ValueError):
            rd.validate("orbit", recipe())

    def test_no_guess(self):
        a = gap()
        self.assertIn("leg", rd.gaps([a]))
        self.assertFalse(rd.gaps([dict(a, repair={})]))
        self.assertFalse(rd.gaps([dict(a, reflection={"analysis": {"route": "审核"}})]))
        a["repair"]["design"] += "原因不明"
        self.assertFalse(rd.gaps([a, a]))

    def test_missing_source(self):
        def fake(cmd, **kwargs):
            Path(cmd[-2]).write_text(json.dumps(recipe()))
            self.assertIn("--search", cmd)
            self.assertIn("--ignore-user-config", cmd)
            self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
            return SimpleNamespace(returncode=0, stdout='{"type":"turn.completed"}')

        with (
            patch("subprocess.run", side_effect=fake),
            patch("bridge.env", return_value={"CODEX_PATH": "codex"}),
            self.assertRaisesRegex(ValueError, "检索"),
        ):
            rd.research("leg")

    def test_constants_fail_and_boundaries_hold(self):
        x, y = np.meshgrid(np.arange(30), np.arange(40))
        v = np.stack([x, y, 0 * x], 2).reshape(-1, 3)
        f = np.array([[i, i + 1, i + 30] for i in range(1170) if i % 30 < 29])
        colors = np.full(v.shape, 0.72)
        with self.assertRaises(ValueError):
            rd.pigment(v, f, colors, recipe())
        colors[::3] -= 0.05
        old = colors.copy()
        proof = rd.pigment(v, f, colors, recipe())
        self.assertLess(proof["after"], 0.8 * proof["before"])
        self.assertTrue(np.array_equal(old[:440], colors[:440]))

    async def test_stop_before_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = gap()
            report = {"attempts": [a]}
            with (
                patch.object(rd, "develop", side_effect=ValueError("回放失败")) as dev,
                patch.object(
                    sr, "repair", new_callable=AsyncMock, return_value={"x": 1}
                ) as fix,
            ):
                for _ in range(2):
                    self.assertIsNone(
                        await sr.diagnose(
                            root / "h",
                            root / "b",
                            root,
                            report,
                            SimpleNamespace(),
                            root,
                        )
                    )
                self.assertEqual(fix.await_count, 1)
                self.assertEqual(dev.call_count, 1)
                self.assertIn("回放失败", rd.blocked(report))
                self.assertEqual(len(report["attempts"]), 1)

    async def test_recover_without_research_or_compounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = gap()
            report = {"attempts": [a]}
            lesson = {
                "state": "局部回放通过",
                "proof": {"sample": {}},
                "recipe": recipe(),
            }
            with (
                patch.object(rd, "develop", return_value=lesson) as dev,
                patch.object(
                    sr, "repair", new_callable=AsyncMock, return_value={"x": 1}
                ),
            ):
                guide = SimpleNamespace()
                for _ in range(2):
                    fit = await sr.diagnose(
                        root / "h", root / "b", root, report, guide, root
                    )
                    self.assertEqual(fit, a["fit"])
                    report = json.loads((root / "review.json").read_text())
                self.assertEqual(dev.call_count, 1)
                self.assertEqual(guide.research_methods["leg"], recipe())
                self.assertFalse(a["repair"]["executed"])

    async def test_unsupported_operator_cannot_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = gap()
            a["repair"]["design"] = (
                "虹膜拖尾，缺少投影算子。横沟成因不明，缺少曲面重建算子。"
            )
            report = {"attempts": [a]}
            self.assertEqual(list(rd.missing_operators(a)), ["projection"])
            with (
                patch.object(rd, "draft", return_value={"recipe": {}}) as draft,
                patch.object(sr, "repair", new_callable=AsyncMock, return_value=None),
            ):
                for _ in range(2):
                    self.assertIsNone(
                        await sr.diagnose(
                            root / "h",
                            root / "b",
                            root,
                            report,
                            SimpleNamespace(),
                            root,
                        )
                    )
                self.assertEqual(draft.call_count, 1)
                self.assertNotIn("research", report)
                self.assertIn(
                    "仅限研究", report["research_notes"]["projection"]["state"]
                )

    def test_draft_matches_actual_source_and_fields(self):
        with (
            patch.object(
                rd, "lookup", return_value={"recipe": {"source": rd.REFERENCE}}
            ),
            self.assertRaises(ValueError),
        ):
            rd.draft("lines")
