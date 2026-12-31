from hashlib import sha256
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch, AsyncMock

import numpy as np
from PIL import Image

import artist
import cranial_fit as fit
import engine
import sheet_arbitration
import sheet_guard
from recognition import SheetIssue


class FirstHead(TestCase):
    def setUp(self):
        root = self.enterContext(TemporaryDirectory())
        self.d = Path(root)
        self.body = self.d / "approved.png"
        self.identity = self.d / "identity.png"
        self.image = self.d / "artist.png"
        for p, color in ((self.body, "gray"), (self.identity, "green"), (self.image, "white")):
            Image.new("RGB", (400, 200), color).save(p)
        self.data = self.image.read_bytes()
        self.stamp = sha256(self.body.read_bytes()).hexdigest()
        self.job = s = dict(dir=root, target="head", mode="full", i=0, events=[],
                            spec=dict(traits={}), body_id="this-body", drawing_limit=4,
                            body_identity=sha256(self.identity.read_bytes()).hexdigest())
        s["body_clay"] = fit.snapshot(s, self.body, self.stamp)
        self.f = "01-shape.png"

    def test_attachments_belong_only_to_isolated_first_head(self):
        self.assertEqual([p.name for p in artist.input_images(self.job)], ["identity.png","body-clay.png"])
        for change in (dict(i=1), dict(fix="眼角"), dict(target="body"), dict(mode="direct"),
                       dict(events=[{}]), dict(local_edit={"file":"a"}), dict(refine_base="b"),
                       dict(design_reference={"source":"v"})):
            s = dict(self.job, **change)
            self.assertFalse(fit.initial(s))
            with self.assertRaises(ValueError):
                fit.build(s, self.f, self.data)

    def test_source_must_match_both_body_and_identity(self):
        for change in (dict(body_id="old-body"), dict(body_identity="x")):
            with self.assertRaises(ValueError):
                fit.source(dict(self.job, **change))
        with self.assertRaises(ValueError):
            fit.snapshot(self.job, self.image, self.stamp)
        self.body.write_bytes(self.data)
        with self.assertRaises(ValueError):
            fit.snapshot(self.job, self.body, sha256(self.data).hexdigest())
        self.assertTrue(engine._check_image_file(fit.source(self.job), "head", self.job)[3])

    def test_deferred_is_exact_original_and_receipt_survives_resume(self):
        s = self.job
        s["head_raw"] = fit.archive(s, self.f, self.data)
        out, record = fit.build(s, self.f, self.data)
        self.assertEqual(out, self.data)
        self.assertIn("frame", record["deferred"])
        engine.persist(s, head_assembly=record)
        self.assertEqual(fit.verify(s, self.f, sha256(out).hexdigest()),record)
        with self.assertRaises(ValueError):
            fit.verify(s, self.f, "different")
        with self.assertRaises(ValueError):
            fit.archive(s, self.f, self.data + b"x")
        (self.d / s["head_raw"]["file"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            fit.verify(s, self.f, record["output"])

    def test_cannot_inject_ratios_or_fit_a_rejected_copy(self):
        out, record = fit.build(self.job, self.f, self.data, reject="duplicate")
        self.assertEqual(self.data, out)
        self.assertEqual(record["deferred"]["frame"], "duplicate")
        self.job["body_clay"]["sample"] = {"base":0.30}
        with self.assertRaises(ValueError):
            fit.build(self.job, self.f, self.data)

    def test_cross_sections_reject_occluded_and_inconsistent_edges(self):
        y, x = np.mgrid[:450, :410]
        mask = np.abs(x-200) < 110-(y-320)*.55
        frame = dict(head=400, center=200, tops=[0])
        measurements=fit.sections(mask,frame)
        self.assertEqual(len(measurements),5)
        self.assertGreater(measurements[0],measurements[-1])
        mask[325:350, 219:240] = False
        self.assertIsNone(fit.sections(mask,frame))

    def test_solver_follows_the_individual_in_either_direction(self):
        wide = dict(jaw=[.55,.54,.52,.49,.47],base=.205,projection=.12)
        slim = dict(jaw=[.50,.49,.47,.44,.42],base=.189,projection=.10)
        for a,b,sign in ((wide,slim,1),(slim,wide,-1)):
            q=fit.plan(a,b,140)
            self.assertTrue(0 < q["ramus"]*sign <= .023)
            self.assertTrue(0 < q["base"]*sign <= .012)
            self.assertTrue(0 < -q["depth"]*sign <= .016)
        for other in (wide, dict(wide, jaw=None), dict(wide, base=.21),
                      dict(wide, jaw=[.55,.55,.51,.45,.42])):
            self.assertFalse(any(fit.plan(wide,other,140).values()))

    def test_station_field_uses_local_residuals_and_has_smooth_derivatives(self):
        ref=dict(base=.2,projection=.11,jaw=[.55,.54,.518,.504,.468])
        head=dict(ref,jaw=[.545,.523,.503,.472,.444])
        rows=np.arange(400,660)/590
        fields=[]
        for a,b in ((ref,head),(head,ref)):
            cmd=fit.plan(a,b,139)
            move=fit.station_plan(cmd,a,b,139)
            field=fit._station_field(rows,590,move).ravel()
            fields.append(field)
            self.assertGreater(abs(field[116]),2*abs(field[78]))
            self.assertEqual(field[0],0)
            self.assertEqual(field[-1],0)
            self.assertLess(abs(np.diff(field,n=2)).max()*590,.035)
            self.assertLess(abs(field).max(),.023)
        np.testing.assert_allclose(fields[0],-fields[1])
        for bad in (None,[.556,.523,.503,.472,.444],ref["jaw"]):
            other=dict(head,jaw=bad)
            self.assertIsNone(fit.station_plan(fit.plan(ref,other,139),ref,other,139))

    def test_comparison_follows_candidate_and_never_trusts_modified_body(self):
        self.assertIsNone(fit.review_evidence(self.job,self.image))
        job=dict(self.job,head_registration=2)
        for opts in (dict(i=1),dict(target="body"),dict(mode="direct")):
            self.assertIsNone(fit.review_evidence(dict(job,**opts),self.image))
        proof=fit.review_evidence(job,self.image)
        self.assertEqual(proof["clay"],self.stamp)
        self.assertIn("无法可靠量测",fit.comparison(proof,3))
        self.image.write_bytes(self.identity.read_bytes())
        self.assertNotEqual(proof["candidate"],fit.review_evidence(job,self.image)["candidate"])
        job["body_clay"]["height"]=444
        with self.assertRaisesRegex(ValueError,"几何|测量"):
            fit.review_evidence(job,self.image)

    def test_orbit_anchor_requires_support_on_both_sides(self):
        frame=dict(head=140,center=75,tops=[2])
        points=np.array([[x,82,90] for x in [*range(42,52),*range(98,108)]])
        with patch.object(fit,"_orbit_level",return_value=(.6,.057,points)):
            self.assertEqual(fit._paired_level(None,frame),.6)
            points[:10,1:]-=6
            self.assertIsNone(fit._paired_level(None,frame))
            points[:10,0]+=65
            self.assertIsNone(fit._paired_level(None,frame))
        with patch.object(fit,"_orbit_level",side_effect=SheetIssue("unavailable")):
            self.assertIsNone(fit._paired_level(None,frame))

    def test_recreation_uses_personal_eye_height_and_never_a_population_target(self):
        plan=dict(version=1,actions={"成年骨相":dict(variant=3)})
        self.assertIn("百分之五十五",artist._construction(dict(head_calibration=plan)))
        text=artist._construction(dict(head_calibration=plan,head_registration=3))
        self.assertNotIn("百分之五十五",text)
        self.assertIn("本人全身白模",text)

    def test_director_arbiter_and_repair_share_exact_numbered_attachments(self):
        job=dict(self.job,head_registration=2,pending=self.image.name,brief="成年角色")
        verdict=json.dumps(dict(scores=[84]*5,same_identity=True,note="下颌过窄",fatal=[],fix="修正下颌"))
        with patch.object(artist,"stage_requirements",return_value=""),patch.object(
                artist,"structure_reference",return_value=""),patch.object(
                artist.Client,"call",AsyncMock(return_value=(verdict,None))) as client:
            report=asyncio.run(artist.evaluate(job))
            prompt,paths,_=client.await_args.args
        self.assertEqual(paths,[self.image,self.identity,self.d/"body-clay.png"])
        self.assertIn("图3为本轮同人的全身白模",prompt)
        self.assertEqual(report["score"],84)
        row=dict(report,i=0,file=self.image.name,hash=sha256(self.data).hexdigest(),issues=[])
        with patch.object(sheet_arbitration,"validate_resolution",return_value=dict(
                decision="resolve",fix="修正下颌")),patch.object(
                artist.Client,"call",AsyncMock(return_value=("{}",None))) as client:
            row["arbitration"]=asyncio.run(sheet_arbitration.resolve(job,row))
            self.assertEqual(client.await_args.args[1],paths)
            self.assertTrue(sheet_guard._bound_ruling(job,row))
            job.update(fix="修正下颌",events=[row])
            self.assertEqual(artist.input_images(job),paths)
            row["shape_comparison"]["clay"]="tampered"
            with self.assertRaisesRegex(ValueError,"几何证据不一致"):
                asyncio.run(sheet_arbitration.resolve(job,row))
            row["arbitration"]["hashes"].pop()
            self.assertFalse(sheet_guard._bound_ruling(job,row))

    def test_projection_preserves_integer_plateau_and_midline(self):
        frame = dict(head=400, center=200, cuts=[200,620,1040], tops=[10]*3)
        _,x = np.mgrid[:510,:1290]
        original = (x[...,None] % 227 * np.ones(3)).astype("uint8")
        result, proof = fit._mandible(Image.fromarray(original), frame,
                                      dict(ramus=.019, base=.006, depth=-.012))
        after = np.asarray(result)
        self.assertEqual([p["view"] for p in proof], list(fit.VIEWS))
        self.assertTrue(np.array_equal(after[:280],original[:280]))
        self.assertTrue(np.array_equal(after[:,200],original[:,200]))
        self.assertTrue(np.array_equal(after[387:418,1110:1190],original[387:418,1115:1195]))
        self.assertEqual(np.any(after!=original,axis=2).sum(),sum(p["changed"] for p in proof))

    def test_no_movement_of_profile_or_mouth_allowed(self):
        f = dict(head=600,profile_height=593,mouth=516,lower=.148)
        a = dict(base=.20,projection=.10)
        for delta in (dict(profile_height=594),dict(mouth=517)):
            with self.assertRaises(SheetIssue):
                fit._validate(f,dict(f,**delta),a,a,a,dict(ramus=0,base=0,depth=0))

    def test_round_eyes_are_never_narrowed_for_an_age_guess(self):
        raw = dict(jaw=None, base=.20,projection=.10,opening=.067)
        ref = dict(height=140,sample=dict(raw,opening=.054),sha256=self.stamp)
        with patch.object(fit,"measure",return_value=({},raw)), patch.object(fit,"_opening") as op:
            out,_ = fit.register(self.data,ref,dict(traits=dict(eye_shape="round")))
            op.assert_not_called()
            self.assertEqual(out,self.data)
