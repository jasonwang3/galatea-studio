"""Offline checks of the modeller and the independent reviewers."""

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import anatomy_review as anatomy
import bridge
import model_flow as flow
import prompt_archive
import sculpt_agents
import sculta_model as mesh
from mesh_audit import cheek_bend, clay_metrics, penetration, surface_metrics


class ModelWorkflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.body = self.root / "body"
        self.head = self.root / "head"
        self.output = self.root / "result.glb"
        for path in [self.body, self.head]:
            path.write_bytes(path.name.encode())
        self.output.write_bytes(b"original")

    @property
    def approved(self):
        return {"approved": True, "same_identity": True, "issues": [], "note": "一致", "adjustments": {}}

    def specialists(self, mark=90):
        return {
            k: anatomy.grade(
                k,
                {
                    "scores": dict.fromkeys(v, mark),
                    "blocking": False,
                    "evidence": "侧面与白模对应",
                    "advice": "保留转折",
                    "adjustments": {},
                },
            )
            for k, v in anatomy.RUBRICS.items()
        }

    def identity(self, **overrides):
        base = dict(scores=dict.fromkeys(flow.identity_review.AXES,90),same_identity=True,
                    blocking=False,advice="保留明亮虹膜",front="正面五官对应",
                    oblique="远眼遮挡正常",profile="下颌侧面一致",adjustments={})
        return flow.identity_review.grade(dict(base, **overrides))

    def build(
        self, *, ratios, disconnected=False, reviews=None, protrusion=0, iou=1, folds=None, specialists=None,
        plans=None, panels=None, identities=None, measurements=None, **options
    ):
        def sculpt(folder, fit, guide):
            path = folder / "candidate"
            path.write_bytes(b"candidate")
            return path, "", {}

        def render(candidate):
            panel = candidate.parent/"panel"
            panel.write_bytes(str(render.calls).encode())
            render.calls += 1
            return (panels or [self.body,panel,self.head], {"Face":0})
        render.calls = 0

        async def repair(s):
            edits = {**s["vision"]["adjustments"], **anatomy.corrections(s["specialists"])}
            return {"design": "纠正误差", "preserve": "脸宽", "adjustments": edits}

        with (
            patch.object(
                sculpt_agents,
                "design",
                return_value={"design": "造型", "preserve": "轮廓", "adjustments": {}},
            ),
            patch.object(sculpt_agents, "repair", side_effect=repair if plans is None else plans),
            patch.object(flow, "Guide", return_value=SimpleNamespace(
                summary={"straps": False}, straps=False, gender="female", portrait={"spacing":.36},
            )),
            patch.object(
                flow,
                "clearances",
                side_effect=[
                    {
                        "protrusion_mm": {"L": protrusion},
                        "midline_gap_mm": {"Leg": 1},
                        "cheek_bend_deg": 5,
                        "mouth_bend_deg": v,
                    }
                    for v in (folds or [4] * len(ratios))
                ],
            ),
            patch.object(flow, "render", side_effect=render),
            patch.object(flow.face_fit,"register"),
            patch.object(flow.face_fit,"measure_panel",side_effect=measurements,return_value={"spacing":.36}),
            patch.object(flow.identity_review,"inspect",side_effect=identities,return_value=self.identity()),
            patch.object(anatomy, "inspect", side_effect=specialists, return_value=self.specialists()),
            patch.object(flow, "review", side_effect=reviews if reviews is not None else [self.approved]),
            patch.object(flow, "sculpt", side_effect=sculpt),
            patch("rigging.bind_best", side_effect=lambda raw:(raw, {"tests":{}, "motion":{"params":{}}})),
            patch("rigging.reviewed_action", side_effect=lambda raw, rig, label, *args: (None, {
                "label": label, "visual":{"approved":True,"history":[{}]}, "repairs":0, "regions":{}
            })),
            patch.object(flow, "action_approved", return_value=True),
            patch.object(
                flow,
                "check_geometry",
                return_value={"parts": 1, "detached": ["Ear_L"] if disconnected else []},
            ),
            patch.object(
                flow, "check_shape", side_effect=[(r, {"0": iou, "40": 1, "90": 1}) for r in ratios]
            ),
        ):
            return asyncio.run(flow.build(self.body, self.head, self.output, **options))

    def test_identity_veto_rechecks_all_reviews(self):
        bad = self.identity(same_identity=False,adjustments={"eye_spacing":.93})
        result = self.build(ratios=[{},{}],reviews=[self.approved]*2,
                            identities=[bad,self.identity()])
        self.assertEqual(result["repairs"],1)
        before,after = result["attempts"]
        self.assertTrue(before["vision"]["approved"])
        self.assertFalse(before["identity"]["approved"])
        self.assertEqual(after["fit"],{"eye_spacing":.93})
        self.assertTrue(after["identity"]["approved"])
        with self.assertRaisesRegex(flow.Rejected,"还原度"):
            self.build(ratios=[{}],identities=[bad],repair_limit=0)

    def test_pose_measurement_has_a_separate_veto_before_visual_calls(self):
        result = self.build(ratios=[{},{}],measurements=[{"spacing":.415},{"spacing":.362}])
        before,after = result["attempts"]
        self.assertEqual(before["identity"]["failed"],["spacing"])
        self.assertIsNone(before["vision"])
        self.assertLess(after["fit"]["eye_spacing"],.9)
        self.assertTrue(after["identity"]["approved"])

    def test_later_round_can_pass_without_a_manual_restart(self):
        rejected = dict(self.approved, approved=False, issues=["颧面"], adjustments={"cheek": 1.02})
        result = self.build(ratios=[{}] * 9, reviews=[rejected] * 8 + [self.approved], repair_limit=8)
        self.assertEqual(result["repairs"], 8)
        self.assertTrue(result["attempts"][-1]["vision"]["approved"])
        self.assertTrue(all(a["repair"]["executed"] for a in result["attempts"][:-1]))

    def test_noop_repair_requests_an_alternative_before_rebuilding(self):
        rejected = dict(self.approved, approved=False, issues=["眼神"])
        result = self.build(
            ratios=[{}, {}], reviews=[rejected, self.approved],
            plans=[{"adjustments": {"aperture": 1}}, {"adjustments": {"iris_height": 1.25}}],
        )
        self.assertEqual(result["repairs"], 1)
        self.assertEqual(result["attempts"][1]["fit"], {"iris_height": 1.12})

    def test_unchanged_panels_do_not_repeat_agent_calls(self):
        rejected = dict(self.approved, approved=False, issues=["衣服"], adjustments={"strap_mode": 1.3})
        with self.assertRaises(flow.Rejected) as caught:
            self.build(ratios=[{}, {}], reviews=[rejected], panels=[self.body, self.head, self.head])
        self.assertEqual(caught.exception.stop, "unchanged")
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_stop_explained_and_restart_only_reuses_valid_parameters_for_this_pair(self):
        rejected = dict(self.approved, approved=False, issues=["虹膜"], adjustments={"iris_height": 1.04})
        snapshots = []
        with self.assertRaises(flow.Rejected):
            self.build(ratios=[{}, {}], reviews=[rejected] * 2, repair_limit=1, on_workflow=snapshots.append)
        self.assertEqual((snapshots[-1]["stop"], snapshots[-1]["repairs"]), ("budget", 1))
        report = json.loads(self.output.with_suffix(".rejected.json").read_text())
        self.assertEqual(report["stop"], "budget")
        self.assertFalse(flow.repair_seed(self.output, (report["body"], "another head")))
        result = self.build(ratios=[{}])
        self.assertTrue(result["resumed"])
        self.assertEqual(result["attempts"][0]["fit"], {"iris_height": 1.04})
        self.assertTrue(result["attempts"][0]["vision"]["approved"])
        self.assertFalse(flow.repair_seed(self.output, (report["body"], report["head"])))

    def test_zero_disables_repairs_and_out_of_range_is_invalid(self):
        with self.assertRaises(flow.Rejected) as caught:
            self.build(ratios=[{}], reviews=[dict(self.approved, approved=False)], repair_limit=0, plans=[])
        self.assertEqual(caught.exception.stop, "budget")
        for value in (-1, True, flow.MAX_REPAIRS + 1):
            with self.assertRaisesRegex(ValueError, "次数"):
                self.build(ratios=[], repair_limit=value)

    def test_interrupted_review_preserves_fit_but_not_prior_approval(self):
        rejected = dict(self.approved, approved=False, issues=["面颊"], adjustments={"malar_smooth": 1.15})
        with self.assertRaises(TimeoutError):
            self.build(ratios=[{}, {}], reviews=[rejected, TimeoutError()])
        checkpoint = self.output.with_suffix(".progress.json")
        self.assertEqual(json.loads(checkpoint.read_text())["fit"], {"malar_smooth": 1.15})
        self.assertEqual(self.output.read_bytes(), b"original")
        updated = self.build(ratios=[{}], reviews=[self.approved])
        self.assertTrue(updated["resumed"])
        self.assertEqual(updated["attempts"][0]["fit"], {"malar_smooth": 1.15})
        self.assertFalse(checkpoint.exists())

    def test_identity_mode_override_is_a_noop_when_it_matches_registration(self):
        guide = SimpleNamespace(gender="female", summary={"straps": False})
        with self.assertRaisesRegex(flow.Rejected, "无新的安全"):
            flow.next_fit([{"fit": {}}], {"strap_mode": 0.7, "palm_turn": 1.3}, "旧方案", {}, guide)
        with self.assertRaises(ValueError):
            flow.verdict(json.dumps(dict(self.approved, approved=False, adjustments={"palm_turn": 0.89})))

    def test_palm_and_strap_repairs_override_measurements_without_accumulation(self):
        guide = SimpleNamespace(gender="female", summary={"straps": False})
        first = flow.apply_edits({}, {"palm_turn": 0.7, "strap_mode": 1.3})
        self.assertTrue(mesh.thumbs_inward(guide, first))
        self.assertTrue(flow.straps_for(guide, first))
        second = flow.apply_edits(first, {"palm_turn": 1.3, "strap_mode": 0.7})
        self.assertFalse(mesh.thumbs_inward(guide, second))
        self.assertFalse(flow.straps_for(guide, second))
        self.assertEqual(flow.apply_edits(second, dict(palm_turn=1, strap_mode=1)), {})

    def test_fingertips_in_profile_do_not_inflate_thigh_or_shorts(self):
        folder = Path(__file__).resolve().parents[1] / "preset_art/winter-30"
        guide = flow.Guide(folder / "body/muscle.png", folder / "head/finish.png", "female")
        side = guide.views[2]
        t = (510 - 19) / 945
        self.assertGreater(side.span(t), 1.6 * side.span(t, center=True))
        self.assertAlmostEqual(guide.leg_depth(510) * 90, side.span(t, center=True))

    def test_require_all_current_specialists_and_preserve_legacy(self):
        reports = self.specialists()
        self.assertEqual(set(reports), set(flow.ATLAS))
        self.assertEqual(len(reports), 8)
        self.assertTrue(anatomy.passed(reports))
        old = {k: reports[k] for k in ("eyes", "ears")}
        self.assertTrue(anatomy.passed(old, legacy=True))
        self.assertFalse(anatomy.passed(old))
        reports["feet"]["scores"]["趾列"] = 65
        self.assertFalse(anatomy.passed(reports))

    def test_independent_agent_input_validation(self):
        self.assertEqual(set(flow.BOUNDS), set(sculpt_agents.CONTROL_MAP))
        plan = {"design": "改善大趾走势", "preserve": "其他脚趾", "adjustments": {"toes": 1.1}}
        self.assertEqual(sculpt_agents.validate(plan, {"toes"}, 0.1), plan)
        for edits in [{"toes": 1.2}, {"nose": 1.02}, {"toes": False}, {"toes": float("nan")}]:
            with self.assertRaises(ValueError):
                sculpt_agents.validate(dict(plan, adjustments=edits), {"toes"}, 0.1)
        with self.assertRaises(flow.Rejected):
            flow.next_fit([{"fit": {}}], {"toes": 1}, "重复", plan)
        self.assertEqual(flow.apply_edits({"toes": 1.1}, {"toes": 1.2}), {"toes": 1.16})

    def test_archive_matches_outgoing_prompt_and_attachments(self):
        async def run(i):
            with prompt_archive.recording(self.root, "检查" + str(i), "batch"):
                await bridge.Client("judge", "鼻部").call(str(i), [self.body, self.head])

        async def both():
            await asyncio.gather(run(0), run(1))

        with patch.object(bridge.Client, "_send_request", return_value=("ok", None)):
            asyncio.run(both())
        rows = prompt_archive.records(self.root)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["stage"], "检查" + row["prompt"])
            self.assertEqual(row["response"], "ok")
            self.assertEqual(
                [e["sha256"] for e in row["attachments"]], [flow.digest(self.body), flow.digest(self.head)]
            )
        with (
            prompt_archive.recording(self.root, "3D"),
            patch.object(bridge.Client, "_send_request", side_effect=TimeoutError),
            self.assertRaises(TimeoutError),
        ):
            asyncio.run(bridge.Client("repair").call("返修"))
        self.assertEqual(prompt_archive.records(self.root)[0]["status"], "中断")

    def test_specialist_receives_actual_current_parameters(self):
        reports = self.specialists()
        metrics = {"cheek_bend_deg": 3, "mouth_bend_deg": 4, "protrusion_mm": {}, "midline_gap_mm": {}}
        with patch.object(anatomy, "specialist", return_value={}) as call:
            asyncio.run(
                anatomy.inspect(
                    "body",
                    "head",
                    list(range(8)),
                    metrics,
                    [{"fit": {}, "specialists": reports}],
                    {"toes": 1.1},
                )
            )
        self.assertEqual(call.await_count, 8)
        for args in call.await_args_list:
            self.assertEqual(args.args[-1]["current_fit"], {"toes": 1.1})
            self.assertEqual(args.args[-1]["previous_fit"], {})

    def test_feature_rejection_overrides_general_approval(self):
        failed = self.specialists()
        for key, control in (("eyes", "tear_fill"), ("ears", "fork")):
            raw = failed[key]
            raw["scores"][next(iter(raw["scores"]))] = 72
            raw["adjustments"] = {control: 1.12}
            failed[key] = anatomy.grade(key, raw)
            self.assertGreater(failed[key]["score"], 85)
            self.assertFalse(failed[key]["approved"])
        job = self.build(
            ratios=[{}, {}], reviews=[self.approved] * 2, specialists=[failed, self.specialists()]
        )
        self.assertEqual(job["attempts"][-1]["fit"], {"tear_fill": 1.12, "fork": 1.12})
        self.assertTrue(anatomy.passed(job["attempts"][-1]["specialists"]))

    def test_review_with_per_axis_evidence_keeps_all_marks(self):
        report = self.specialists(82)["trunk"]
        report["evidence"] = dict.fromkeys(report["scores"], "白模侧面可见接缝")
        result = anatomy.grade("trunk", report)
        self.assertFalse(result["approved"])
        self.assertEqual(result["evidence"].count("可见接缝"), 5)
        report["evidence"].popitem()
        with self.assertRaises(ValueError):
            anatomy.grade("trunk", report)

    def test_feature_review_invalid_scores_and_cross_region_edits(self):
        result = self.specialists()["eyes"]
        for bad in (
            {"scores": {}},
            {"blocking": "false"},
            {"advice": " "},
            {"adjustments": {"helix": 0.8}},
            {"adjustments": {"lids": float("nan")}},
            {"scores": dict.fromkeys(result["scores"], True)},
        ):
            with self.assertRaises(ValueError):
                anatomy.grade("eyes", {**result, **bad})
        self.assertFalse(anatomy.grade("eyes", dict(result, blocking=True))["approved"])

    def test_specialist_can_block_without_safe_repair(self):
        reports = self.specialists(80)
        with self.assertRaisesRegex(flow.Rejected, "专项未通过"):
            self.build(ratios=[{}], specialists=[reports])
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_flat_eye_or_uncovered_globe_is_a_local_failure(self):
        last = self.build(ratios=[{}])["attempts"][0]
        last["geometry"]["eyes"] = {
            side: {"globe_sag_mm": 0.02, "lid_cover_mm": 0, "opening_mm": 18, "brow_socket_mm": 1}
            for side in ("L", "R")
        }
        self.assertEqual(
            flow.physical_defects(last), ["眼睑未包覆眼球", "眼球表面过平", "眉弓至眼窝缺少起伏"]
        )

    def test_refit_and_recheck(self):
        ok = {"head_width": 1, "head_depth": 1, "span": 1, "legs": 1}
        result = self.build(ratios=[dict(ok, head_depth=1.055), ok])
        self.assertEqual(result["attempts"][1]["fit"], {"head_depth": 1.055})
        self.assertEqual(self.output.read_bytes(), b"candidate")
        self.assertEqual(json.loads(self.output.with_suffix(".json").read_text()), result)

    def test_exhausted_repairs_preserve_previous_artifact(self):
        bad = {"head_width": 0.88, "head_depth": 1, "span": 1, "legs": 1}
        with self.assertRaisesRegex(ValueError, "复核未通过"):
            self.build(ratios=[bad] * 3)
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_detached_ear_blocks_publication(self):
        with self.assertRaisesRegex(ValueError, "Ear_L"):
            self.build(ratios=[{}], disconnected=True)
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_either_flat_or_loose_ear_blocks_approval(self):
        result = self.build(ratios=[{}])
        last = result["attempts"][-1]
        ears = {side: {"root_fraction": 0.91, "concha_mm": 4.0} for side in ("L", "R")}
        last["geometry"]["ears"] = ears
        self.assertFalse(flow.physical_defects(last))
        ears["L"]["root_fraction"] = 0.3
        ears["R"]["concha_mm"] = 0.84
        self.assertEqual(flow.physical_defects(last), ["耳根接触不足", "耳窝过浅"])

    def test_other_reference_cannot_get_this_model(self):
        with self.assertRaisesRegex(ValueError, "变更"):
            asyncio.run(flow.build(self.body, self.head, self.output, expected=("wrong", "wrong")))
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_vision_rejects_then_rechecks(self):
        bad = dict(self.approved, approved=False, issues=["下颌"], adjustments={"jaw": 1.28})
        result = self.build(ratios=[{}, {}], reviews=[bad, self.approved])
        self.assertEqual(result["attempts"][1]["fit"], {"jaw": 1.14})
        self.assertEqual(result["attempts"][0]["vision"], bad)

    def test_vision_cannot_override_geometry_or_silhouette(self):
        for kwargs, reason in [({"protrusion": 2}, "穿透"), ({"iou": 0.4}, "重合度")]:
            with self.assertRaisesRegex(ValueError, reason):
                self.build(ratios=[{}] * 3, reviews=[], **kwargs)
            self.assertEqual(self.output.read_bytes(), b"original")

    def test_invalid_ai_output_fails_closed(self):
        for bad in [
            {},
            dict(self.approved, same_identity=False),
            dict(self.approved, approved="yes"),
            dict(self.approved, issues=["穿模"]),
            dict(self.approved, approved=False, adjustments={"jaw": float("nan")}),
            dict(self.approved, approved=False, adjustments={"command": "run"}),
        ]:
            with self.assertRaises(ValueError):
                flow.verdict(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "复核未通过"):
            self.build(ratios=[{}], reviews=[dict(self.approved, approved=False, same_identity=False)])
        self.assertEqual(self.output.read_bytes(), b"original")

    def test_cheek_fold_is_measured_independent_of_density(self):
        for step in (1, 2):
            smooth = {y: [(-50, 30), (0, 40), (50, 30)] for y in range(0, 101, step)}
            self.assertAlmostEqual(cheek_bend(smooth), 0)
            smooth[40] = [(x, z + 2) for x, z in smooth[40]]
            self.assertGreater(cheek_bend(smooth), 18)

    def test_eye_band_peak_still_rejects_a_real_crease(self):
        for region, y in (("brow", 54), ("under_eye", 26), ("temple", 40)):
            face = {i: [(-50, 30), (0, 40), (50, 30)] for i in range(101)}
            face[y] = [(x, z + 2) for x, z in face[y]]
            with self.subTest(region=region), patch("mesh_audit.eye_metrics", return_value={}):
                metrics = surface_metrics({"Face": face, "Eye_L": {}, "Eye_R": {}})
                self.assertEqual(metrics["cheek_bend_deg"], metrics["cheek_bands_deg"][region])
                self.assertGreater(metrics["cheek_bend_deg"], 18)
                self.assertEqual(flow.clay_defects(metrics), ["眼窝至面颊横向折痕"])
                repair = flow.repair_clay({}, metrics)
                if region == "under_eye":
                    self.assertEqual(repair, {"softness": 1.3})
                else:
                    self.assertEqual(repair, {"eye_plane": 0.9, "globe": 0.9})

    def test_new_temple_fold_backs_off_only_recent_eye_geometry(self):
        safe = dict(face_uv=.96, eye_plane=.87533)
        fit = dict(safe, face_uv=.9408, globe=1.035, inner_thigh=1.18, iris_height=1.1)
        geometry = dict(cheek_bend_deg=20.22, mouth_bend_deg=5, cheek_bands_deg={"temple": 20.22})
        repair = flow.repair_clay(fit, geometry, safe)
        self.assertEqual(repair, dict(fit, face_uv=.9504, globe=1.0175))
        self.assertEqual(fit["face_uv"], .9408)

    @unittest.skipUnless(shutil.which("sculta") and shutil.which("node"), "Sculta and Node required")
    def test_outer_lid_support_fades_into_the_temple(self):
        folder = Path(__file__).resolve().parents[1] / "preset_art/spring-18"
        guide = flow.Guide(folder / "body/muscle.png", folder / "head/finish.png", "female")
        # Shift the eye slightly outward within the supported registration range.
        # The old radial cutoff gave a >30 degree temple bend on this face.
        guide.eye_x = 0.52
        path, _, report = flow.sculpt(self.root, {}, guide)
        self.assertFalse(flow.clay_defects(report["clay"]))
        self.assertEqual(path.name, "portrait.glb")
        checks = flow.clearances(path, "female")
        self.assertLess(max(checks["cheek_bands_deg"].values()), 18)
        for eye in checks["eyes"].values():
            self.assertGreaterEqual(eye["opening_mm"], 5)
            self.assertGreaterEqual(eye["lid_cover_mm"], 0.6)
            self.assertGreaterEqual(eye["globe_sag_mm"], 0.65)
            self.assertGreaterEqual(eye["brow_socket_mm"], 2)

    def test_continuous_hit_blocks_publication_even_when_discrete_frames_pass(self):
        import rigging
        hit = {"from": 21, "to": 22, "body": 0, "self": 1,
               "first": {"pair": ["Shorts", "Shorts"], "t": .25}}
        def worker(raw, request, sequence=None):
            if sequence is None:
                return {}
            sequence.write_bytes(b"not approved")
            return dict(shape=request["shape"], gain=request["gain"], material={"pass": True},
                        crossings=0, flags=0, self=0, footMM=0, depthMM=0, faults={},
                        regions={}, upper={"pass": True, "L": {"failed":[]}, "R": {"failed":[]}},
                        limb={"pass": True, "L": {"failed":[]}, "R": {"failed":[]}},
                        last=90, ccd={"intervals": 90, "failures": [hit]})
        rig = {"motion": {"params": {}}, "poses": {}}
        with patch.object(rigging, "_motion_worker", side_effect=worker) as run, \
             patch("biomechanics.study", return_value={}):
            with self.assertRaisesRegex(ValueError, "第 21 至 22 帧"):
                rigging.action_track(b"rig", rig, "抬膝", self.root)
            self.assertEqual(run.call_args.args[1]["shape"]["inseam"], 1)
        self.assertFalse(list(self.root.glob("action*.bin")))

    def test_top_penetration_repairs_only_the_top(self):
        attempt = self.build(ratios=[{}])["attempts"][0]
        attempt["geometry"]["protrusion_mm"] = {"chest": 0.8, "L": 0, "R": 0}
        attempt.update(attempts=[], progress=lambda note: None, design={}, vision=None, specialists=None,
                       identity=None, panel_hashes=[])
        decision = asyncio.run(flow.decide(attempt))
        self.assertEqual(decision["fit"], {"top_ease": 1.03})

    def test_mouth_fold_triggers_local_repair_before_ai(self):
        result = self.build(ratios=[{}, {}], folds=[23, 7])
        first, second = result["attempts"]
        self.assertIsNone(first["vision"])
        self.assertGreater(second["fit"]["softness"], 1)
        self.assertLess(second["fit"]["lips"], 1)
        self.assertTrue(second["vision"]["approved"])
        with self.assertRaisesRegex(flow.Rejected, "口周"):
            self.build(ratios=[{}] * 3, folds=[23] * 3, reviews=[])

    def test_raw_fold_blocks_material_and_lighting(self):
        face = {y: [(-50, 30), (0, 40), (50, 30)] for y in range(101)}
        face[13] = [(x, z + 3) for x, z in face[13]]
        self.assertGreater(clay_metrics(face)["mouth_bend_deg"], 10)
        with (
            patch.object(mesh, "scene", return_value=""),
            patch.object(flow, "execute", return_value="{}"),
            patch.object(flow, "sections", return_value={"Face": face}),
            patch.object(mesh, "finish_glb") as finish,
            patch.object(flow, "run_renderer") as render,
        ):
            flow.sculpt(self.root, {}, None)
            finish.assert_not_called()
            render.assert_not_called()

    def test_coverage_interpolates_between_rings(self):
        cloth = {0: [(1, 0), (-1, 0)], 2: [(3, 0), (-3, 0)]}
        self.assertEqual(penetration({1: [(1.99, 0)]}, cloth), 0)
        self.assertEqual(penetration({1: [(3, 0)]}, cloth), 1)

    @unittest.skipUnless(shutil.which("sculta") and shutil.which("node"), "Sculta and Node required")
    def test_preset_registration_mesh_and_review_panels(self):
        guides = []
        for folder in sorted((Path(__file__).resolve().parents[1] / "preset_art").iterdir()):
            g = flow.Guide(folder / "body/muscle.png", folder / "head/finish.png", "female")
            guides.append(g.summary)
            if len(guides) == 1:
                fit = {}
                for _ in range(flow.MAX_REPAIRS + 1):
                    path, src, report = flow.sculpt(self.root, fit, g)
                    if not flow.clay_defects(report["clay"]):
                        break
                    fit = flow.repair_clay(fit, report["clay"])
                self.assertFalse(flow.clay_defects(report["clay"]))
                self.assertFalse(flow.check_geometry(path, report)["detached"])
                checks = flow.clearances(path, "female")
                self.assertLessEqual(max(checks["protrusion_mm"].values()), 0.6)
                self.assertTrue(checks["trunk"]["fused_shorts"])
                import rigging
                bound, rig = rigging.bind_best(path.read_bytes())
                self.assertEqual(rig["bones"], 17)
                self.assertEqual(len(rig["tests"]), 8)
                motion = rig["motion"]
                self.assertEqual(len(motion["trials"]), 3)
                self.assertEqual(set(motion["after"]), set(rig["tests"]))
                for label, key, metric in [("抬膝", "HipL", "max"), ("半蹲", "KneeL", "min")]:
                    before, after = (motion[stage][label] for stage in ("before", "after"))
                    self.assertLess(after["drift"], .001)
                    self.assertFalse(sum(after["crossings"].values()))
                    self.assertLess(abs(after["joints"][key][metric] - 1),
                                    abs(before["joints"][key][metric] - 1))
                for label in ("抬膝", "半蹲"):
                    pose = motion["after"][label]
                    leg = pose["physics"]["legs"][0]
                    fabric = pose["physics"]["shorts"]
                    self.assertLess(leg["after"], leg["before"])
                    self.assertLess(fabric["after"], fabric["before"])
                    self.assertEqual(pose["crossings"]["fabricBody"], 0)
                controls = dict(locks="LR", tissue=True, cloth=True, muscle=True, collision=True)
                state = dict(angles=rig["poses"]["半蹲"], options=controls)
                baked = rigging.export_pose(bound, rig, state)
                src, buf = rigging.unpack(bound)
                self.assertEqual(set(rig["knee_cells"]), {"L", "R"})
                for mesh in src["meshes"]:
                    if mesh["name"] not in ("Leg_L", "Leg_R"):
                        continue
                    props = mesh["extras"]
                    attrs = mesh["primitives"][0]["attributes"]
                    pos = rigging.read(src, buf, attrs["POSITION"])
                    weights = rigging.read(src, buf, attrs["WEIGHTS_0"])
                    self.assertTrue((abs(weights.sum(1)-1) < 1e-5).all())
                    added = rig["knee_cells"][mesh["name"][-1]]
                    self.assertGreater(added, 0)
                    self.assertEqual(len(pos), props["coarseCount"]+added)
                    self.assertTrue(any(max(pos[ids,1])-min(pos[ids,1])>.001
                                        for _, ids in props["tissueRings"]))
                doc, data = rigging.unpack(baked)
                self.assertEqual(src["materials"], doc["materials"][:len(src["materials"])])
                self.assertIn("normalTexture", doc["materials"][-1])
                self.assertEqual(len(doc["images"]), len(src["images"])+2)
                for mesh in doc["meshes"]:
                    if mesh["name"] in ("Shorts", "Bandeau"):
                        self.assertIn("TEXCOORD_0", mesh["primitives"][0]["attributes"])
                self.assertEqual(len(doc["skins"][0]["joints"]), 17)
                self.assertEqual(doc["asset"]["extras"]["galateaPose"]["angles"], state["angles"])
                self.assertNotEqual(src["nodes"][src["skins"][0]["skeleton"]]["translation"],
                                    doc["nodes"][doc["skins"][0]["skeleton"]]["translation"])
                for m in doc["meshes"]:
                    attr = m["primitives"][0]["attributes"]
                    if m["name"] in ("Leg_L", "Shorts"):
                        self.assertFalse((rigging.read(src, buf, attr["POSITION"]) ==
                                          rigging.read(doc, data, attr["POSITION"])).all())
                    for key in ("JOINTS_0", "WEIGHTS_0"):
                        self.assertTrue((rigging.read(src, buf, attr[key]) ==
                                         rigging.read(doc, data, attr[key])).all())
                track, stats = rigging.action_track(bound, rig, "抬膝", self.root)
                self.assertEqual(stats["crossings"], 0)
                self.assertLess(stats["footMM"], .1)
                self.assertGreater(stats["foldMM"], .1)
                self.assertEqual(stats["flags"], 0)
                self.assertEqual(set(stats["regions"]), {"knee", "thigh", "hem", "pit", "notch", "pleat", "profile", "gap", "turn", "top", "waist", "seat", "armhole", "foldAngle"})
                self.assertTrue(all(x["pass"] for x in stats["regions"].values()))
                self.assertEqual(stats["repairs"], len(stats["attempts"])-1)
                self.assertEqual(stats["baseline"], stats["attempts"][0]["regions"])
                self.assertEqual(stats["ccd"], {"intervals": 90, "failures": []})
                self.assertFalse(stats["baseline"]["armhole"]["pass"])
                self.assertTrue(stats["baseline"]["foldAngle"]["pass"])
                self.assertTrue(stats["upper"]["pass"])
                for side in ("L", "R"):
                    arm = stats["upper"][side]
                    self.assertEqual(set(arm["groups"]), {"shoulder","underarm","elbow","wrist","fingers"})
                    self.assertTrue(all(z["pass"] and z["edges"] for z in arm["groups"].values()))
                    self.assertTrue(all(v["pass"] for v in arm["seams"].values()))
                    self.assertEqual(len(arm["rootMM"]), 5)
                    self.assertLess(max(arm["rootMM"]), 1)
                    self.assertGreater(stats["upper"]["back"][side]["bias95"], 0)
                self.assertEqual(len(stats["upper"]["traces"]), 18)
                self.assertTrue(stats["limb"]["pass"])
                for side in ("L", "R"):
                    limb = stats["limb"][side]
                    self.assertEqual(len(limb["groups"]), 9)
                    self.assertIn("knee/thigh", limb["seams"])
                    self.assertTrue(all(v["edges"] and v["pass"] for v in limb["seams"].values()))
                    self.assertEqual({v["frame"] for v in limb["trace"]}, {0, 22, 41, 62})
                    self.assertLess(max(limb["driftMM"], limb["depthMM"], limb["toeRootMM"]), 1)
                self.assertEqual(stats["clothing"]["maxCrossings"], 0)
                self.assertGreater(stats["clothing"]["triangles"], 80000)
                self.assertGreater(stats["drape"]["free"], 1000)
                self.assertGreater(stats["drape"]["travelMM"], 1)
                profile = stats["study"]["calibration"]
                self.assertGreater(profile["estimatedKg"], 0)
                self.assertLess(max(map(abs,profile["errorsMM"].values())), 2)
                self.assertNotEqual(profile["scales"]["femur_l"], profile["scales"]["tibia_l"])
                self.assertTrue(stats["material"]["pass"])
                self.assertEqual(stats["study"]["engine"], "OpenSim")
                self.assertEqual(stats["study"]["actuatorsPerKnee"], 10)
                for name in ("Shorts", "Bandeau"):
                    self.assertGreater(stats["shells"][name]["rmsMM"], 0)
                self.assertEqual(stats["self"], 0)
                with track.open("rb") as f:
                    data = json.loads(f.read(int.from_bytes(f.read(4), "little")))
                    stride = data["width"] * 2
                    f.seek(data["width"] // 3 * 4, 1)
                    first = f.read(stride)
                    f.seek(-stride, 2)
                    self.assertEqual(first, f.read(stride))
                self.assertEqual(len(data["frames"]), 91)
                forces=data["frames"][40]["dynamics"]["L"]
                self.assertLess(forces["moment"], 0)
                self.assertEqual(forces["vertical"], 0)
                self.assertLess(abs(forces["residualNm"]), .1)
                self.assertGreater(forces["hamstrings"]["force"]+forces["calf"]["force"],forces["quads"]["force"])
                self.assertGreater(forces["patella"]["slideMM"],10)
                self.assertGreater(forces["cuff"]["nodes"],700)
                shot,_=rigging.unpack(rigging.export_frame(bound,rig,self.root,"抬膝",40))
                self.assertEqual(len(shot["skins"][0]["joints"]),17)
                helpers={n["name"]:n for n in shot["nodes"] if n.get("name","").startswith("Patella")}
                self.assertEqual(set(helpers),{"PatellaL","PatellaR"})
                self.assertEqual(helpers["PatellaL"]["rotation"],forces["patella"]["rotation"])
                self.assertGreater(data["frames"][33]["lagMM"],data["frames"][44]["lagMM"])
                with self.assertRaises(ValueError):
                    rigging.export_frame(bound, rig, self.root, "抬膝", 91)
                with self.assertRaises(ValueError):
                    rigging.export_pose(bound, rig, dict(state, angles={"HipL": [500, 0, 0]}))
                inward = motion["probes"]["inward"]
                self.assertGreater(inward["raw"]["overlap"], .01)
                self.assertLess(inward["fixed"]["overlap"], .001)
                toe = motion["probes"]["toeDown"]
                self.assertLess(toe["raw"]["feet"]["L"]["height"], -.01)
                self.assertGreaterEqual(toe["fixed"]["feet"]["L"]["height"], -.001)
                self.assertEqual(len(rig["trials"]), 3)
                self.assertEqual(rig["tests"]["自然站立"]["Torso"], [1.0] * 4)
                self.assertGreater(rig["tests"]["屈肘"]["Torso"][3], 1.1)
                self.assertLess(rig["tests"]["抬膝"]["Leg_L"][0], 0.95)
                self.assertEqual(rigging.quad_obj(bound).count(b"\nf "), rig["quads"])
                with self.assertRaises(ValueError):
                    rigging.quad_obj(path.read_bytes())
                for name in ("Torso","Shorts"):
                    self.assertGreater(report["topology"][name]["flips"],0)
                    self.assertGreater(report["topology"][name]["cut_vertices"],0)
                for digit in checks["feet"].values():
                    self.assertGreater(digit["arch_height_mm"], 0)
                self.assertEqual(set(checks["ears"]), {"L", "R"})
                for ear in checks["ears"].values():
                    self.assertGreaterEqual(ear["root_fraction"], 0.72)
                    self.assertGreaterEqual(ear["concha_mm"], 1.5)
                ratios, iou = flow.check_shape(self.root, src, g)
                self.assertGreater(iou["0"], 0.75)
                self.assertLess(abs(ratios["legs"] - 1), 0.05)
                self.assertLess(checks["cheek_bend_deg"], 18)
                panels, crossings = flow.render(path)
                self.assertEqual(len(crossings), 30)
                self.assertEqual(crossings["Shorts"], 0)
                self.assertEqual(crossings["Torso"], 0)
                self.assertFalse({"Arm_L", "Arm_R", "Hem_L", "Hem_R"} & crossings.keys())
                self.assertEqual(crossings["Face"], 0)
                self.assertEqual(len(panels), 8)
                for side in ("L", "R"):
                    self.assertEqual(crossings["Eye_" + side], 0)
                    self.assertGreater(checks["eyes"][side]["opening_mm"], 5)
                    self.assertGreater(checks["eyes"][side]["globe_sag_mm"], 0.65)
                    self.assertGreater(checks["eyes"][side]["lid_cover_mm"], 0.6)
                for closeup in panels[2:]:
                    with Image.open(closeup) as detail:
                        self.assertEqual(detail.size, (1248, 744))
                self.assertTrue(all(p.stat().st_size > 10000 for p in panels))
                with Image.open(panels[1]) as heads:
                    self.assertEqual(heads.size, (1200, 912))
                    # Both the textured and side-lit clay rows must contain a face.
                    for offset in (0, 456):
                        self.assertNotEqual(heads.getpixel((200, offset + 180)), heads.getpixel((0, 0)))
        for k in ("head_fraction", "eye_row", "jaw", "hips"):
            self.assertEqual(len({g[k] for g in guides}), 3)
        self.assertGreater(len({g["ear_top"] for g in guides}), 1)

    @unittest.skipUnless(shutil.which("sculta"), "Sculta CLI unavailable")
    def test_dry_mesh_has_no_open_or_floating_parts(self):
        raw = self.root / "raw.glb"
        report = json.loads(
            flow.execute(
                self.root,
                ["eval", "--scene", "--strict", "--critique", "--unit", "mm", "--out", raw, "--json", "-"],
                mesh.scene({}),
            )
        )
        checked = flow.check_geometry(raw, report)
        self.assertEqual(checked["open_edges"], 0)
        self.assertFalse(checked["detached"])
        self.assertGreater(checked["triangles"], 100000)
