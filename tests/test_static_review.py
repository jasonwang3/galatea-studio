"""Offline controls for neutral-only acceptance, including the independent veto."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import static_review as sr


class FaceReview(unittest.TestCase):
    def test_independent_shape_gate(self):
        data = {
            "scores": dict.fromkeys(sr.AXES, 85),
            "front": "正面",
            "oblique": "斜面",
            "profile": "侧面",
            "advice": "保留眼睛",
            "blocking": False,
            "same_identity": True,
            "adjustments": {},
        }
        self.assertTrue(sr.face_grade(data)["approved"])
        for item in (
            {"blocking": True},
            {"same_identity": False},
            {"scores": dict.fromkeys(sr.AXES, 84)},
            {"scores": {**dict.fromkeys(sr.AXES, 97), "下颌线": 74}},
        ):
            self.assertFalse(sr.face_grade({**data, **item})["approved"])
        for item in (
            {"profile": ""},
            {"adjustments": {"gap": 1.05}},
            {"scores": {}},
        ):
            with self.assertRaises(ValueError):
                sr.face_grade({**data, **item})

    def test_shape_veto_even_when_all_other_votes_pass(self):
        vote = sr.face_grade(
            {
                "scores": dict.fromkeys(sr.AXES, 84),
                "front": "正面",
                "oblique": "斜面",
                "profile": "侧面",
                "advice": "下颌角过宽",
                "same_identity": True,
                "blocking": False,
                "adjustments": {},
            }
        )
        a = {
            "vision": {"approved": True},
            "identity": {},
            "specialists": {},
            "panel_hashes": {"head": "digest"},
            "face_shape": vote,
        }
        with (
            patch.object(sr.identity_review, "passed", return_value=True),
            patch.object(sr.anatomy, "passed", return_value=True),
        ):
            self.assertEqual(sr.failures(a, {}), ["脸型"])


class StaticLimit(unittest.IsolatedAsyncioTestCase):
    async def test_stops_at_four_and_stops_without_plan(self):
        for safe, count, limit in ((True,4,4), (False,1,4), (True,1,1), (True,2,2), (True,3,3)):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                head = folder / "head.png"
                head.write_bytes(b"example")
                h = sr.flow.digest(head)
                guide = SimpleNamespace(face_outline=[1], portrait={})
                plans = AsyncMock(return_value={"jaw": 1.03} if safe else None)

                def shape(*args):
                    return {"panel_hashes": {"head": str(args[0])}, "sha256": "digest"}

                with (
                    patch.object(sr.face_fit, "register"),
                    patch.object(sr.flow, "Guide", return_value=guide),
                    patch.object(
                        sr.static_detail, "generate", return_value={"projection": {}}
                    ),
                    patch.object(sr.face_shape, "inspect", return_value={}),
                    patch.object(sr, "generate", side_effect=shape),
                    patch.object(sr.disputes, "arbitrate", new_callable=AsyncMock),
                    patch.object(sr, "judge", new_callable=AsyncMock) as judge,
                    patch.object(sr, "failures", return_value=["脸型"]),
                    patch.object(sr, "export"),
                    patch.object(sr, "repair", plans),
                ):
                    status, _ = await sr.run(
                        folder,
                        head,
                        head,
                        (h, h),
                        "female",
                        "jp_anime",
                        "sample",
                        lambda *x: None, limit=limit,
                    )
                    self.assertEqual(status, "failed")
                    self.assertEqual(judge.await_count, count)
                    self.assertEqual(plans.await_count, min(count, limit-1))

    async def test_resume_rejects_changed_model_before_repair(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sheet = root / "final.png"
            sheet.write_bytes(b"example")
            h = sr.flow.digest(sheet)
            guide = SimpleNamespace(face_outline=[1], portrait={})
            (root / "review.json").write_text(
                json.dumps(
                    {
                        "body": h,
                        "head": h,
                        "bone": None,
                        "approved": False,
                        "limit": 4,
                        "attempts": [
                            {"panel_hashes": {}, "sha256": "stale", "failed": ["脸型"]}
                        ],
                    }
                )
            )
            folder = root / "round-1/after"
            folder.mkdir(parents=True)
            (folder / "portrait.glb").write_bytes(b"other")
            with (
                patch.object(sr.face_fit, "register"),
                patch.object(sr.flow, "Guide", return_value=guide),
                patch.object(sr, "evidence", return_value={}),
                patch.object(sr, "repair", new_callable=AsyncMock) as repair,
            ):
                with self.assertRaisesRegex(ValueError, "已变更"):
                    await sr.run(
                        root,
                        sheet,
                        sheet,
                        (h, h),
                        "female",
                        "jp_anime",
                        "sample",
                        lambda *x: None,
                    )
                repair.assert_not_awaited()
                # A new camera mapping invalidates old oblique evidence
                # before invoking a diagnosis or spending a repair round.
                guide.toon = True
                with self.assertRaisesRegex(ValueError, "不能从该批次继续"):
                    await sr.run(root, sheet, sheet, (h, h), "female", "jp_anime",
                                 "sample", lambda *x: None)
                repair.assert_not_awaited()


class FusionSeed(unittest.TestCase):
    def test_verified_seed_rejects_changed_model_input_and_parameters(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / ("static-" + "a" * 32)
            previous = Path(tmp) / ("static-" + "b" * 32)
            model = previous / "round-1/static.glb"
            model.parent.mkdir(parents=True)
            model.write_bytes(b"candidate")
            digest = sr.flow.digest(model)
            journal = previous / "review.json"

            def write(value):
                journal.write_text(
                    json.dumps(
                        dict(
                            mode="static-formal",
                            body="body",
                            head="head",
                            bone="ref",
                            sha256=digest,
                            attempts=[dict(sha256=digest, fit={"ear_roll": value})],
                        )
                    )
                )

            def seed():
                return sr.previous_fit(root, ("body", "head"), "ref")

            for value in (True, 1.4, float("nan")):
                write(value)
                self.assertEqual(seed(), (None, None))
            write(1.08)
            self.assertEqual(
                sr.previous_fit(root, ("body","head"), "ref", fit_version="joint-outline-v1"),
                (None,None),
            )
            self.assertEqual(seed(), (previous.name, {"ear_roll": 1.08}))
            self.assertEqual(
                sr.previous_fit(root, ("body", "head"), "different"), (None, None)
            )
            model.write_bytes(b"changed")
            self.assertEqual(seed(), (None, None))

    def test_chin_recovery_requires_specific_geometry_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            mesh = root / "round-2/after/portrait.glb"
            mesh.parent.mkdir(parents=True)
            mesh.write_bytes(b"geometry")
            fit = {"neck_fair": 1.06}
            report = {
                "attempts": [{"fit": {}, "repair": {"applied": fit, "executed": True}}]
            }
            with patch.object(
                sr.flow,
                "run_renderer",
                return_value='[{"name":"Face","points":[[0,1.45,0.08]]}]',
            ) as locator:
                failure, recovered = sr.chin_recovery(root, report, 2)
                self.assertEqual(failure["round"], 2)
                self.assertTrue(failure["geometry_rejected"])
                self.assertEqual(recovered, fit)
                for other in (
                    "[]",
                    '[{"name":"Leg_L","points":[[0,1.45,0.08]]}]',
                    '[{"name":"Face","points":[[0.08,1.55,0.08]]}]',
                ):
                    locator.return_value = other
                    with self.assertRaises(ValueError):
                        sr.chin_recovery(root, report, 2)
                with self.assertRaises(ValueError):
                    sr.chin_recovery(root, report, 4)


class StableVerdicts(unittest.IsolatedAsyncioTestCase):
    async def test_same_batch_reuses_rejection_but_never_changed_inputs(self):
        import bridge
        import prompt_archive
        import json

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "panel.png"
            image.write_bytes(b"A")
            config = {"providerName": "test", "model": "m", "effort": "high"}
            first = {"round": 1}

            async def call(prior, current, batch="a", prompt="judge", node="shape"):
                with (
                    prompt_archive.recording(root, "static", batch),
                    prompt_archive.consistent_reviews(prior, current),
                ):
                    return await bridge.Client("judge", node).call(prompt, [image])

            with (
                patch.object(
                    bridge.AgentSettings, "resolve", return_value=(config, None)
                ),
                patch.object(
                    bridge.Client, "_send_request", new_callable=AsyncMock
                ) as send,
            ):
                send.return_value = ("rejected", None)
                self.assertEqual(await call([], first), ("rejected", None))
                send.return_value = ("pass", None)
                second = {"round": 2}
                self.assertEqual(await call([first], second), ("rejected", None))
                self.assertEqual(second["review_inputs"]["shape"]["round"], 1)
                self.assertEqual(send.await_count, 1)
                for kw in (
                    {"batch": "new"},
                    {"prompt": "different"},
                    {"node": "other"},
                ):
                    self.assertEqual(
                        await call([first], {"round": 2}, **kw), ("pass", None)
                    )
                config["effort"] = "low"
                self.assertEqual(await call([first], {"round": 2}), ("pass", None))
                config["effort"] = "high"
                image.write_bytes(b"B")
                self.assertEqual(await call([first], {"round": 2}), ("pass", None))
                image.write_bytes(b"A")
                key = first["review_inputs"]["shape"]["source"]
                path = root / "prompts" / (key + ".json")
                entry = json.loads(path.read_text())
                entry["response"] = "pass"
                path.write_text(json.dumps(entry))
                with self.assertRaisesRegex(ValueError, "证据发生变化"):
                    await call([first, second], {"round": 3})

    async def test_outside_static_scope_always_calls_provider(self):
        import bridge

        with (
            patch.object(
                bridge.AgentSettings,
                "resolve",
                return_value=({"providerName": "test"}, None),
            ),
            patch.object(
                bridge.Client,
                "_send_request",
                new_callable=AsyncMock,
                return_value=("raw", None),
            ) as send,
        ):
            for _ in range(2):
                await bridge.Client("judge", "shape").call("judge", [])
            self.assertEqual(send.await_count, 2)
