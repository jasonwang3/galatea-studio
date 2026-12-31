import unittest
from unittest.mock import patch

import limb_director as director
import motion_vision as vision
import rigging
from bridge import role_config


def traces(values):
    rows = [dict(stage="rest", frame=0, bend=1)]
    for frame in (22, 41, 62):
        rows.extend(dict(stage=k, frame=frame, bend=v) for k,v in zip(list(director.STAGES)[1:], values))
    return director.diagnose({k: dict(trace=rows) for k in ("L", "R")})


class DirectorTest(unittest.TestCase):
    def test_transient_skinning_spike_is_not_the_sculpting_fault(self):
        evidence = traces([22, 8, 56, 55, 57, 50, 50])
        self.assertEqual({r["source"] for r in evidence}, {"shape"})
        fine = traces([11, 5, 6, 7, 32, 30, 30])
        self.assertEqual({r["source"] for r in fine}, {"fine"})
        self.assertEqual(traces([2]*7)[0]["source"], None)
        tasks = director.assignments({"knee": dict(approved=False), "chain": dict(approved=False)},
                                     fine, "抬膝", vision.BRUSHES)
        self.assertEqual(set(tasks), {"knee"})
        self.assertEqual(set(tasks["knee"]["allowed"]), {"groove", "fan"})
        for edits in ({"hip": .6}, {"groove": 1.1}, {"fan": True}, {"groove": float("nan")}):
            with self.assertRaises(ValueError):
                director.validate_plan({"knee": dict(reason="不安全", edits=edits)}, tasks)

    def test_contact_locks_and_prior_approvals(self):
        tasks = director.assignments({"toes": dict(approved=False)}, [], "半蹲", vision.BRUSHES)
        self.assertEqual(tasks["toes"]["allowed"], {})
        def scores(**kw):
            return {k: dict(score=v, approved=v>=85) for k,v in kw.items()}
        before = scores(knee=72, thigh=84, ankle=85, chain=90, overall=91)
        after = scores(knee=91, thigh=77, ankle=84, chain=90, overall=85)
        self.assertEqual(set(director.arbitrate(before, after, {"knee"})), {"thigh", "ankle", "overall"})

    def test_hip_failure_never_turns_down_thigh(self):
        r = dict(shape={"thigh": 1., "sculpt": {}}, gain=1., faults={"thigh": {}},
                 regions={}, ccd={"failures":[]}, material={"pass": True}, crossings=0,
                 limb={"pass":False, "L":{"failed":["hip"]}, "R":{"failed":[]}})
        fix = rigging.motion_repair(r)
        self.assertEqual(fix["shape"]["thigh"], 1.)
        self.assertLess(fix["shape"]["sculpt"]["hip"], 0)
        self.assertNotIn("relax_shorts", fix["shape"])
        self.assertEqual(r["shape"]["sculpt"], {})
        r.update(last=90, ccd={"intervals":90,"failures":[]}, flags=0, self=0, footMM=0, depthMM=0)
        self.assertFalse(vision.geometry_ok(r))

    def test_front_panel_strain_preserves_good_cuff_depth(self):
        report = dict(shape={"pleat": .55}, gain=1., faults={"pleat": {"count": 78}},
                      regions={"pleat": {"values": [{"issue": None}]}}, ccd={"failures": []},
                      material={"pass": True}, crossings=0)
        fixed = rigging.motion_repair(report)["shape"]
        self.assertTrue(fixed["relax_shorts"])
        self.assertEqual(fixed["pleat"], .55)
        report["regions"]["pleat"]["values"][0]["issue"] = "weak"
        self.assertGreater(rigging.motion_repair(report)["shape"]["pleat"], .55)
        self.assertEqual(report["shape"], {"pleat": .55})

    def test_effort_is_configurable(self):
        with patch.dict("os.environ", {}, clear=True):
            for role in ("judge", "sculptor", "repair"):
                self.assertEqual(role_config(role)["effort"], "high")
        with patch.dict("os.environ", GALATEA_JUDGE_EFFORT="medium"):
            self.assertEqual(role_config("judge")["effort"], "medium")


class UpperLimbTest(unittest.TestCase):
    def test_skin_and_panel_edits_are_isolated(self):
        verdict = {key: dict(approved=False) for key in (*director.UPPER, "axilla", "armChain", "overall")}
        tasks = director.assignments(verdict, [], "抬膝", vision.BRUSHES, panel={"L": {}})
        self.assertEqual(set(tasks), {*director.UPPER, "axilla"})
        self.assertEqual(set(tasks["underarm"]["allowed"]), {"underarm"})
        self.assertIn("bias", tasks["axilla"]["allowed"])
        self.assertIn("underarm", tasks["axilla"]["neighbors"])
        with self.assertRaises(ValueError):
            director.validate_plan({"underarm": {"edits": {"bias": .7}, "reason": "跨区"}},
                                   {"underarm": tasks["underarm"]})

    def test_repeated_action_does_not_double_apply_tailoring(self):
        shape = dict(top=1.11, hem=.96, pleat=.8,
                     sculpt=dict(tension=.8, wrap=.6, contour=.6, cuffEase=.2))
        new = vision.structural_shape(shape, dict(shape["sculpt"], wrist=.5), {})
        for key in ("top", "hem", "pleat"):
            self.assertAlmostEqual(new[key], shape[key])
        self.assertEqual(new["sculpt"]["wrap"], .6)
        self.assertEqual(new["sculpt"]["tension"], .8)

    def test_back_fit_requires_evidence_and_preserves_neighbours(self):
        back = {"L": dict(bulgeMM=8., bias95=9.), "R": dict(bulgeMM=3., bias95=9.)}
        self.assertTrue(rigging.back_needs_fit(dict(back=back)))
        back["L"].update(bulgeMM=3., bias95=12.)
        self.assertTrue(rigging.back_needs_fit(dict(back=back)))
        back["L"]["bias95"] = 9.
        self.assertFalse(rigging.back_needs_fit(dict(back=back)))
        before = {k: dict(score=90, approved=True) for k in ("wrist", "armChain", "elbow")}
        after = dict(before, wrist=dict(score=86, approved=True), armChain=dict(score=85, approved=True))
        self.assertEqual(set(director.arbitrate(before, after, {"fingers"})), {"wrist", "armChain"})

    def test_sleeveless_contact_retreat_keeps_unrelated_edits(self):
        stats = dict(regions={}, faults={}, crossings=2, self=0,
                     ccd={"failures":[dict(first=dict(pair=["Bandeau","Torso"]))]})
        self.assertEqual(vision.retreat({"backEase": 1., "elbow": .7, "slip": .4},
                                        {"backEase": .5}, stats),
                         {"backEase": .75, "elbow": .7, "slip": .4})
