"""A saved model stays with its own head version even if its body is no longer available."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anatomy_review
import desktop
import engine
import model_flow
import motion_vision
import rigging


class ArchivedModel(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(Path, "home", return_value=self.root))
        for module in (desktop, engine):
            self.enterContext(patch.object(module, "RUNS", self.root))
        self.body = engine.create("全身", "direct", paired=True)
        body = self.finish(self.body, b"body")
        self.head = engine.prepare_paired_head(body)
        head = self.finish(self.head, b"head")
        self.keys = {"body": "", "head": self.head}
        self.model = self.root / self.head / model_flow.MODEL_NAME
        self.model.write_bytes(b"glTF-model")
        self.audit = self.model.with_suffix(".json")
        sides = ("L", "R")
        geometry = dict(
            cheek_bend_deg=1, mouth_bend_deg=1, self_intersections=0,
            detached=[], midline_gap_mm={"leg": 1}, protrusion_mm={"waist": 0},
            eyes={s: dict(opening_mm=7, lid_cover_mm=1, globe_sag_mm=1, brow_socket_mm=3) for s in sides},
            ears={s: dict(root_fraction=1, concha_mm=2) for s in sides},
            hands={s: dict(count=5) for s in sides}, feet={s: dict(count=5) for s in sides},
        )
        attempt = dict(
            ratios={"legs": 1}, iou={"0": 1, "40": 1, "90": 1}, geometry=geometry,
            vision=dict(approved=True, same_identity=True, issues=[]),
            specialists={
                region: dict(scores=dict.fromkeys(axes, 92), blocking=False, evidence="通过",
                             advice="保留", adjustments={})
                for region, axes in anatomy_review.RUBRICS.items()
            },
        )
        target = {"spacing":.36}
        vote = model_flow.identity_review.grade(dict(
            scores=dict.fromkeys(model_flow.identity_review.AXES,90),blocking=False,same_identity=True,
            front="正面",oblique="斜面",profile="侧面",advice="保留",adjustments={}
        ))
        attempt.update(identity=dict(approved=True,review=vote,target=target,measured=target,panel="head"),
                       panel_hashes=["body","head"])
        self.report = dict(
            measurements={"portrait":target},
            body=desktop.accepted_hash(body), head=desktop.accepted_hash(head),
            sha256=model_flow.digest(self.model), design={"design": "造型"},
            revision=self.model.stem, attempts=[attempt],
            rig=dict(tests={"站立": {}}, motion={"version": 12}, structure=True, poses={"站立": {}}),
        )
        self.report["rig"]["actions"] = {}
        for label in rigging.ACTIONS:
            votes = {k: dict(approved=True, score=90, observations=["可见"]*4, issue="", strokes={})
                     for k in motion_vision.TITLES}
            self.report["rig"]["actions"][label] = {
                "label": label, "last": 90, "ccd": {"intervals": 90, "failures": []},
                "limb": {"pass": True}, "upper": {"pass": True}, "footMM": 0, "depthMM": 0,
                "crossings": 0, "flags": 0, "self": 0, "material": {"pass": True},
                "regions": {"knee": {"pass": True}},
                "visual": {"approved": True, "selected": 0, "history": [{"veto": [], "verdict": votes}]},
            }
        self.audit.write_text(json.dumps(self.report))

    def finish(self, run_id, content):
        run = engine.load(run_id)
        final = self.root / run_id / "final.png"
        final.write_bytes(content)
        name = f"{len(run['events']) + 1}.png"
        final.with_name(name).write_bytes(content)
        run["events"].append(dict(i=run["i"], file=name, hash=model_flow.digest(final)))
        engine.persist(run, status="done", accepted={str(run["i"]): name})
        return run

    async def test_identity_cache_is_regraded_and_v10_can_still_be_opened(self):
        self.model.with_name("sculta-v10.glb").write_bytes(self.model.read_bytes())
        old = json.loads(self.audit.read_text())
        old["revision"] = "sculta-v10"
        del old["attempts"][0]["identity"]
        self.model.with_name("sculta-v10.json").write_text(json.dumps(old))
        self.report["attempts"][0]["identity"]["review"]["blocking"] = True
        self.audit.write_text(json.dumps(self.report))
        self.assertEqual(desktop.cached_model(engine.load(self.head))[0].stem,"sculta-v10")

    async def test_current_model_requires_both_actions_even_on_a_cache_hit(self):
        head = engine.load(self.head)
        self.assertIsNotNone(desktop.cached_model(head))
        actions = self.report["rig"]["actions"]
        actions["抬膝"]["visual"]["history"][0]["verdict"]["knee"].update(score=82, issue="夹点")
        self.audit.write_text(json.dumps(self.report))
        self.assertIsNone(desktop.cached_model(head, verify=False))
        del actions["半蹲"]
        self.audit.write_text(json.dumps(self.report))
        self.assertIsNone(desktop.cached_model(head))

    async def test_legacy_motion_preview_is_distinct_from_a_failed_model(self):
        self.model.rename(self.model.with_name("sculta-v10.glb"))
        self.report["revision"] = "sculta-v10"
        self.audit = self.audit.with_name("sculta-v10.json")
        self.report["rig"]["actions"] = {
            "抬膝": {"visual": {"approved": False}},
            "半蹲": {"visual": {"approved": True}},
        }
        self.audit.write_text(json.dumps(self.report))
        engine.persist(engine.load(self.head), model_status="ready")
        state = await desktop.dispatch("model_state", self.keys)
        self.assertTrue(state["model_ready"])
        self.assertEqual(state["model_status"], "ready")
        self.assertIn("抬膝", state["model_note"])
        self.assertNotIn("半蹲", state["model_note"])
        self.assertIsNone(await desktop.dispatch("model_rejection", self.keys))

    async def test_delete_keeps_model_and_exports_with_the_head(self):
        dispatch = desktop.dispatch
        self.assertEqual(desktop.model_for(self.body, self.head)[0], self.model)
        await dispatch("delete", {"id": self.body})
        self.assertTrue((await dispatch("list", {}))[0]["model_ready"])
        self.assertTrue((await dispatch("model_state", self.keys))["model_ready"])
        self.assertIsNone(await dispatch("model_rejection", self.keys))
        self.assertEqual(await dispatch("model_info", self.keys), self.report)
        self.assertEqual(await dispatch("model_path", self.keys), str(self.model))
        downloads = self.root / "Downloads"
        exported = await dispatch("model_export", self.keys)
        self.assertEqual((downloads / exported).read_bytes(), self.model.read_bytes())
        with patch("rigging.quad_obj", return_value=b"quads"):
            obj = await dispatch("model_quads", self.keys)
            self.assertEqual((downloads / obj).read_bytes(), b"quads")
        with patch("rigging.export_pose", return_value=b"pose"):
            request = dict(self.keys, source=self.report["sha256"], pose={"angles": {}})
            file = await dispatch("model_pose", request)
            self.assertEqual((downloads / file).read_bytes(), b"pose")
        with self.assertRaises(ValueError):
            await dispatch("model_start", self.keys)

    async def test_replacement_does_not_authorize_rebuilding_or_repairing_the_pair(self):
        self.finish(self.body, b"new body")
        self.assertEqual(desktop.model_for("", self.head)[0], self.model)
        for action in ("model_info", "model_start"):
            with self.assertRaises(ValueError):
                await desktop.dispatch(action, dict(self.keys, body=self.body))
        with self.assertRaises(ValueError):
            await desktop.rebuild_model("", self.head)

    async def test_saved_reference_head_and_model_are_all_verified(self):
        await desktop.control(self.body, "delete")
        for path in (self.model.parent / "identity.png", self.model.parent / "final.png", self.model):
            previous = path.read_bytes()
            path.write_bytes(b"changed")
            with self.subTest(path=path), self.assertRaises(ValueError):
                await desktop.dispatch("model_export", self.keys)
            path.write_bytes(previous)
        self.report["attempts"][0]["vision"]["approved"] = False
        self.audit.write_text(json.dumps(self.report))
        with self.assertRaises(ValueError):
            await desktop.dispatch("model_export", self.keys)

    def static_fixture(self, stage, limit=4):
        import static_review as review
        round_dir = stage / "round-1"
        after = round_dir / "after"
        after.mkdir(parents=True)
        for k in (*review.PANELS, *review.static_detail.DETAILS):
            (after / (k + ".png")).write_bytes(k.encode())
        model = round_dir / "static.glb"
        model.write_bytes(b"static approved bytes")
        (after / "portrait.glb").write_bytes(model.read_bytes())
        (round_dir / "index.html").write_text("review")
        source = model_flow.digest(model)
        attempt = self.report["attempts"][0]
        attempt.update(panel_hashes=review.evidence(after), sha256=source, failed=[], round=1,
                       projection=dict(target=attempt["identity"]["target"], failed=[]))
        attempt["identity"]["panel"] = attempt["panel_hashes"]["head"]
        attempt["face_shape"] = dict(attempt["identity"]["review"], scores=dict.fromkeys(review.AXES, 90))
        hashes = dict(body=self.report["body"], head=self.report["head"])
        report = dict(**hashes, mode="static-formal", approved=True, attempts=[attempt], sha256=source, bone=None)
        state = dict(**hashes, batch=stage.name, status="passed", round=1, history=[
            dict(round=1, failed=[], model=source, page=model_flow.digest(round_dir / "index.html"))
        ])
        (stage / "status.json").write_text(json.dumps(state))
        report["limit"] = limit
        attempt["face_shape"] = review.face_grade(attempt["face_shape"])
        attempt["specialists"] = {k:anatomy_review.grade(k,v) for k,v in attempt["specialists"].items()}
        (stage/"review.json").write_text(json.dumps(report))
        return report, attempt, model, source

    async def test_publish_only_passed_static_and_reselect_without_rebuilding(self):
        import static_review as review
        import shutil
        stage = self.model.parent / ("static-" + "a" * 32)
        report, attempt, model, source = self.static_fixture(stage)
        keys = dict(self.keys, body=self.body)
        save = dict(keys, revision=stage.name, source=source)
        dispatch = desktop.dispatch
        for score in (74, 90):
            attempt["face_shape"]["scores"][next(iter(review.AXES))] = score
            (stage / "review.json").write_text(json.dumps(report))
            if score == 74:
                with self.assertRaises(ValueError):
                    await dispatch("static_publish", save)
                self.assertEqual(await dispatch("model_path", keys), str(self.model))
        with self.assertRaises(ValueError):
            await dispatch("static_publish", dict(save, source="wrong"))
        with patch("desktop.rig_approved", side_effect=AssertionError("unexpected rigging")):
            for _ in range(2):
                self.assertEqual(await dispatch("static_publish", save), stage.name)
            state = await dispatch("model_state", keys)
            self.assertEqual([v["id"] for v in state["versions"]], [stage.name, self.model.stem])
            self.assertEqual(state["model_status"], "ready")
            saved = Path(await dispatch("model_path", keys))
            self.assertEqual(model.read_bytes(), saved.read_bytes())
            shutil.rmtree(stage)
            self.assertEqual((await dispatch("model_info", keys))["sha256"], source)
            export = await dispatch("model_export", dict(keys, source=source))
            self.assertEqual((self.root / "Downloads" / export).read_bytes(), saved.read_bytes())
            for action in ("model_pose", "model_quads"):
                with self.assertRaises(ValueError):
                    await dispatch(action, save)
            await dispatch("model_select", dict(keys, revision=self.model.stem))
            self.assertEqual(await dispatch("model_path", keys), str(self.model))
            with self.assertRaises(ValueError):
                await dispatch("model_export", save)
            await dispatch("model_select", save)
            self.assertEqual(await dispatch("model_path", keys), str(saved))
            saved.write_bytes(b"modified")
            with self.assertRaises(ValueError):
                await dispatch("model_export", keys)
            await dispatch("model_select", dict(keys, revision=self.model.stem))
            self.assertEqual(model_flow.digest(self.model), self.report["sha256"])

    async def test_automatic_publish_with_locked_pair_and_failed_followup(self):
        engine.persist(engine.load(self.head), static_rounds=2)
        keys = dict(self.keys, body=self.body)

        async def approved(root, body, head, hashes, gender, style, name, update, *, limit):
            self.assertTrue(engine.locked(self.body) and engine.locked(self.head))
            self.assertEqual(limit, 2)
            self.assertTrue(desktop.public(engine.load(self.head))["model_busy"])
            _, attempt, _, _ = self.static_fixture(root, limit)
            update(1, "本轮审核完成", attempt, "decide")
            return "passed", "静态专项全部通过"

        with patch("desktop.static_review.run", side_effect=approved), patch("desktop.model_flow.build") as dynamic:
            desktop.auto_model(engine.load(self.head))
            await desktop.static_jobs[self.head]
            state = await desktop.dispatch("static_status",keys)
            self.assertTrue(state.get("published"), state["note"])
            self.assertEqual(state["limit"],2)
            saved = Path(await desktop.dispatch("model_path",keys))
            self.assertEqual(saved.read_bytes(),b"static approved bytes")
            self.assertTrue(self.model.is_file())
            self.assertFalse(engine.locked(self.head))
            self.assertEqual((await desktop.dispatch("model_state",keys))["revision"],state["batch"])
            with patch("desktop.static_review.run",return_value=("failed","无明确修法")):
                await desktop.dispatch("static_start",dict(keys,limit=1))
                await desktop.static_jobs[self.head]
            self.assertEqual(Path(await desktop.dispatch("model_path",keys)),saved)
            self.assertEqual(desktop.public(engine.load(self.head))["model_status"],"failed")
            dynamic.assert_not_called()

    async def test_failed_save_retries_without_a_new_review(self):
        keys = dict(self.keys, body=self.body)
        async def approved(root, *args, limit):
            _, attempt, _, _ = self.static_fixture(root,limit)
            args[-1](1,"本轮审核完成",attempt,"decide")
            return "passed","通过"
        with patch("desktop.static_review.run",side_effect=approved) as review:
            with patch("desktop.save_approved_static",side_effect=OSError("无法写入")):
                desktop.auto_model(engine.load(self.head))
                await desktop.static_jobs[self.head]
            state = await desktop.dispatch("static_status",keys)
            self.assertEqual(state["status"],"save_failed")
            self.assertEqual(await desktop.dispatch("model_path",keys),str(self.model))
            await desktop.dispatch("static_publish",dict(keys,revision=state["batch"],source=state["history"][0]["model"]))
            self.assertTrue((await desktop.dispatch("static_status",keys))["published"])
            self.assertEqual((await desktop.dispatch("model_state",keys))["model_status"],"ready")
            review.assert_awaited_once()
