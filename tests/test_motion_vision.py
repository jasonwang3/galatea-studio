"""Offline checks of the visual motion review protocol and fallback."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import model_flow
import motion_vision as vision


def verdict(score=78, edits=None):
    return dict(score=score, observations=["正侧", "斜后", "背部", "内侧"],
                issue="夹点" if score < 85 else "", strokes=edits or {})


class ReviewTest(unittest.TestCase):
    def test_formal_delivery_rechecks_every_region_and_its_score(self):
        votes = {key: vision.validate(verdict(86), key) for key in vision.TITLES}
        row = {"veto": [], "verdict": votes}
        report = {"label":"抬膝", "visual":{"approved":True, "selected":0, "history":[row]}}
        with patch.object(vision, "geometry_ok", return_value=True):
            self.assertTrue(model_flow.action_approved(report,"抬膝"))
            self.assertFalse(model_flow.action_approved(report,"半蹲"))
            saved = votes.pop("axilla")
            self.assertFalse(model_flow.action_approved(report,"抬膝"))
            votes["axilla"] = dict(saved, score=84, issue="折痕")
            self.assertFalse(model_flow.action_approved(report,"抬膝"))
            votes["axilla"] = saved
            row["veto"] = ["邻区"]
            self.assertFalse(model_flow.action_approved(report,"抬膝"))

    def test_pending_knee_lift_still_runs_squat_and_blocks_publication(self):
        with tempfile.TemporaryDirectory() as d:
            candidate = Path(d) / "rigged.glb"
            candidate.write_bytes(b"rig")
            state = {"candidate":candidate, "rig":{}, "folder":Path(d), "attempts":[], "progress":lambda _:None}
            with self.assertRaisesRegex(model_flow.Rejected, "缺少动作"):
                asyncio.run(model_flow.motion_artist(state))
            state["rig"]["motion"] = {"params":{}}
            with patch("rigging.reviewed_action",return_value=(None, {"visual":{"approved":False}})) as review:
                with self.assertRaisesRegex(model_flow.Rejected,"抬膝.*半蹲"):
                    asyncio.run(model_flow.motion_artist(state))
                self.assertEqual([c.args[2] for c in review.call_args_list],["抬膝","半蹲"])

    def test_structural_edits_are_local_and_bounded(self):
        rows = dict(knee=vision.validate(verdict(74, {"oblique": .8}), "knee"),
                    axilla=vision.validate(verdict(72, {"contour": -.4}), "axilla"))
        self.assertEqual(vision.next_strokes({"oblique": 1.}, rows), {"oblique": 1.5, "contour": -.4})
        with self.assertRaises(ValueError):
            vision.validate(verdict(70, {"contour": .8}), "knee")

    def test_requires_consistent_scores_views_and_safe_strokes(self):
        good = verdict(85)
        self.assertTrue(vision.validate(good, "knee")["approved"])
        for item in (verdict(86, {"compression": .4}), verdict(75, {"weft": .8}),
                     verdict(75, {"compression": float("nan")}), verdict(75, {"compression": True}),
                     dict(good, observations=["侧面"]), dict(good, score=True)):
            with self.assertRaises(ValueError):
                vision.validate(item, "knee")

    def test_region_pass_preserves_existing_strokes(self):
        rows = dict(knee=vision.validate(verdict(88), "knee"),
                    axilla=vision.validate(verdict(77, {"weft": .75, "flex": .6}), "axilla"))
        self.assertEqual(vision.next_strokes({"compression": .4}, rows), {"compression": .4, "weft": .75, "flex": .6})

    def test_secure_inseam_before_reducing_stride(self):
        import rigging
        hit = dict(body=0, first={"pair": ["Shorts", "Shorts"]})
        arm = dict(body=1, first={"pair": ["Torso", "Bandeau"]})
        r = dict(shape={"inseam": 0., "hem": 1., "armhole": 1.}, gain=1.,
                 faults={"inseam": {}}, regions={}, crossings=3, material={"pass": True},
                 ccd={"failures": [hit, arm, arm]})
        fix = rigging.motion_repair(r)
        self.assertEqual(fix["gain"], 1.)
        self.assertEqual(fix["shape"]["inseam"], 1.)
        self.assertEqual(fix["shape"]["hem"], 1.)
        self.assertAlmostEqual(fix["shape"]["shell"], .78*.6)
        self.assertLess(rigging.motion_repair(dict(r, **fix))["gain"], 1.)

    def test_recut_releases_upper_tension_without_changing_knee(self):
        base = dict(foldAngle=1., top=1.)
        strokes = dict(tension=.9, wrap=.85, contour=.6)
        cut = vision.structural_shape(base, strokes, {})
        self.assertGreater(cut["top"], base["top"])
        self.assertLess(cut["sculpt"]["tension"], strokes["tension"])
        self.assertEqual(cut["foldAngle"], base["foldAngle"])
        self.assertEqual(base, dict(foldAngle=1., top=1.))
        knee = vision.structural_shape(base, {"oblique": 1.5}, {})
        self.assertEqual(knee["top"], base["top"])
        self.assertLessEqual(knee["foldAngle"], 1.35)

    def test_geometry_blocks_then_ai_regression_retains_best_track(self):
        base = dict(label="抬膝", shape={}, gain=1, released=False, repairs=1, regions={}, attempts=[], digest="src",
                    footMM=0, depthMM=0, last=90, flags=0, crossings=0, self=0,
                    faults={}, ccd={"intervals": 90, "failures": []}, material={"pass": True})
        trials = []
        def worker(raw, request, sequence=None):
            if sequence is None:
                return {}
            strokes = request["shape"]["sculpt"]
            trials.append(strokes)
            data = json.dumps({"summary": base}).encode()
            sequence.write_bytes(len(data).to_bytes(4, "little")+data+bytes([len(trials)]))
            return dict(base, self=int(len(trials)==1))
        votes = [dict(knee=vision.validate(verdict(score, {"compression": .6}), "knee"))
                 for score in (70, 82, 71)]
        with tempfile.TemporaryDirectory() as d, patch("biomechanics.study", return_value={}), \
                patch.object(vision, "examine", side_effect=votes):
            root = Path(d)
            data = json.dumps({"summary": base}).encode()
            (root/"base.bin").write_bytes(len(data).to_bytes(4, "little")+data+b"\x00")
            track, report = vision.run(worker,b"",{"motion":{"params":{}},"poses":{}},
                                       "抬膝",root,None,root/"base.bin",base)
            self.assertEqual(trials[1]["compression"],.3)
            self.assertEqual(track.read_bytes()[-1],2)
            self.assertEqual(report["visual"]["selected"],1)
            self.assertFalse(report["visual"]["approved"])
            self.assertEqual(len(report["visual"]["blocked"]),1)
            self.assertEqual(report["visual"]["repairRounds"], 3)
            with patch.object(vision, "select", side_effect=AssertionError("unexpected rerun")):
                cached = vision.run(worker, b"", {}, "抬膝", root, None, root/"base.bin", base)
                self.assertEqual(cached, (track, report))

    def test_reuse_requires_unchanged_current_and_previous_images(self):
        from hashlib import sha256

        def worker(raw, request, **kwargs):
            (Path(request["plateDir"])/"knee.png").write_bytes(raw)
            return dict(frames=[21, 40, 61], regions=["knee"])

        with tempfile.TemporaryDirectory() as d, patch.object(vision, "review") as review:
            root = Path(d)
            prior = root/"首轮"
            prior.mkdir()
            image = prior/"knee.png"
            image.write_bytes(b"old")
            def run(data):
                row = dict(vision.validate(verdict(86), "knee"), image="knee.png",
                           sha256=sha256(data).hexdigest())
                review.return_value = dict(knee=row)
                result = vision.examine(worker, data, None, root, "半蹲", root/"雕刻1", prior)
                self.assertEqual(result, dict(knee=row))
            run(b"one")
            run(b"one")
            self.assertEqual(review.await_count, 1)
            image.write_bytes(b"different")
            run(b"one")
            self.assertEqual(review.await_count, 2)
            run(b"two")
            self.assertEqual(review.await_count, 3)

    def test_offline_preview_does_not_claim_approval(self):
        import rigging
        base = Path("base.bin"), dict(label="半蹲")
        with patch.object(rigging, "action_track", return_value=base), \
                patch.object(vision, "run", side_effect=vision.ReviewUnavailable("未完成")):
            self.assertEqual(rigging.reviewed_action(b"", {}, "半蹲", Path(".")), base)
            with self.assertRaisesRegex(ValueError, "未完成"):
                rigging.reviewed_action(b"", {}, "半蹲", Path("."), progress=lambda msg: None)

    def test_backoff_is_scoped_and_cumulative_strokes_bounded(self):
        edits = {"slip": .7, "weft": .9}
        result = vision.next_strokes({"slip": 1.1}, {"knee": {
            "approved": False, "strokes": {"slip": .7}}})
        self.assertEqual(result["slip"], 1.5)
        stats = dict(regions={"armhole": {"pass": False}}, faults={},
                     ccd={"failures": []}, crossings=0, self=0)
        self.assertEqual(vision.retreat(edits, {}, stats), {"slip": .7, "weft": .45})
        stats["crossings"] = 1
        self.assertEqual(vision.retreat(edits, {}, stats), {"slip": .35, "weft": .45})

    def test_use_only_verified_prior_preview_and_preserve_original_files(self):
        from hashlib import sha256

        with tempfile.TemporaryDirectory() as d, patch.object(vision, "select") as select:
            root = Path(d)
            folder = root/"visual1-action19-example"
            folder.mkdir()
            raw = root/"action19-example.bin"
            prior = folder/"selected.bin"
            prior.write_bytes(b"prior")
            report = dict(source="original", digest=sha256(b"prior").hexdigest(),
                          label="抬膝", last=90, ccd={"intervals": 90, "failures": []},
                          flags=0, crossings=0, self=0, footMM=0, depthMM=0,
                          material={"pass": True}, regions={})
            (folder/"selected.json").write_text(json.dumps(report))
            def chosen():
                vision.run(None, b"", {}, "抬膝", root, None, raw, {"digest": "original"})
                return select.call_args.args[5]
            self.assertEqual(chosen(), prior)
            self.assertEqual(prior.read_bytes(), b"prior")
            prior.write_bytes(b"unexpected")
            self.assertEqual(chosen(), raw)
