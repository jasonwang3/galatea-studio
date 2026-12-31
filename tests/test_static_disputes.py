import unittest
from copy import deepcopy

import numpy as np
from PIL import Image, ImageDraw

import face_fit
import static_review as review
import static_disputes as sd
from static_relief import reconstruct_cheek


class Disputes(unittest.TestCase):
    def test_location(self):
        self.assertEqual(sd.classify("眼下至耳前横向凹带，过渡不足"), ["eyes"])
        self.assertEqual(sd.classify("趾根与前掌"), ["feet"])
        self.assertEqual(sd.classify("拇指偏短"), ["hands"])

    def test_same_evidence_keeps_veto(self):
        cases = {
            "hands/拇指": dict(
                same_positions=True, pixels={"changed": 0}, zone="hands", conflict=True
            )
        }
        vote = dict(
            status="可复现",
            view="正面",
            evidence="拇指",
            cause="原因不明",
            prediction="恢复外展",
        )
        row = {"failed": ["整体造型"], "evidence_log": {"cases": cases}}
        with self.assertRaises(ValueError):
            sd.validate({"cases": {}}, cases)
        result = sd.validate({"cases": {"hands/拇指": vote}}, cases)
        self.assertIn("不能", vote["history"])
        row["evidence_log"]["rulings"] = result
        self.assertIn("thumb", sd.frozen(row, review.anatomy.CONTROLS, review.LOCAL))
        self.assertFalse(sd.disputed(row, "feet"))
        self.assertTrue(sd.disputed(row, "hands"))
        self.assertEqual(row["failed"], ["整体造型"])

    def test_missing_ruling_freezes_only_affected_controls(self):
        row = {
            "evidence_log": {"cases": {"eyes/虹膜": dict(zone="eyes", conflict=True)}}
        }
        keys = sd.frozen(row, review.anatomy.CONTROLS, review.LOCAL)
        self.assertIn("infra_fill", keys)
        self.assertNotIn("arch", keys)

    def test_cheek(self):
        rows = [
            (
                a,
                [
                    (x, 0.39 + 0.004 * np.exp(-(((a - 0.71) / 0.009) ** 2)))
                    for x in np.linspace(-0.32, 0.32, 65)
                ],
            )
            for a in np.linspace(0, 1, 201)
        ]
        prior = deepcopy(rows)
        reconstruct_cheek(rows)
        self.assertLess(rows[142][1][47][1], prior[142][1][47][1])
        for (y, r), (_, old) in zip(rows, prior):
            for (x, z), (u, v) in zip(r, old):
                self.assertEqual(x, u)
                if abs(x) < 0.06 or abs(x) > 0.25 or y < 0.675 or y > 0.80:
                    self.assertEqual(z, v)

    def test_isolated_smile_requires_continuous_ink(self):
        image = Image.new("RGB", (520, 520), "white")
        self.assertIsNone(face_fit.smile_span(image, 260, 0, 500))
        ImageDraw.Draw(image).line((220, 425, 300, 425), fill="black", width=2)
        self.assertAlmostEqual(face_fit.smile_span(image, 260, 0, 500), 0.16, places=2)


class ProjectionReplay(unittest.TestCase):
    def test_unchanged_nose_does_not_start_new_round(self):
        import static_kernel

        self.assertIsNone(
            static_kernel.oral_replay(None, {"vision": {"issues": ["侧面唇线偏短"]}})
        )

    def test_ablation_is_local_and_versioned(self):
        import json
        import struct
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import static_kernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, image = root / "portrait.glb", root / "head.png"
            pixels = np.full((912, 1200, 3), 239, dtype=np.uint8)
            pixels[312:315, 680:695] = 130
            pixels[312:315, 703:709] = 130
            Image.fromarray(pixels).save(image)
            header = json.dumps({"extras": {"smileSpan": 0.154}}).encode()
            model.write_bytes(
                bytes(12) + struct.pack("<I", len(header)) + bytes(4) + header
            )
            row = dict(
                vision={"issues": ["鼻翼重复阴影"]},
                sha256=review.flow.digest(model),
                panel_hashes={"head": review.flow.digest(image)},
            )

            def replay(trial, body, head):
                raw = trial.read_bytes()
                length = struct.unpack_from("<I", raw, 12)[0]
                self.assertEqual(
                    json.loads(raw[20 : 20 + length])["extras"]["oralProjection"], 2
                )
                Image.fromarray(pixels).save(head)

            with patch.object(review.flow, "run_renderer", side_effect=replay):
                self.assertIsNone(static_kernel.oral_replay(root, row))
                pixels[312:315, 680:695] = 239
                proof = static_kernel.oral_replay(root, row)
                self.assertEqual((proof["before"], proof["after"]), (2, 1))
                pixels[600, 600] = 0
                self.assertIsNone(static_kernel.oral_replay(root, row))
                pixels[600, 600] = 239
                pixels[310, 180] = 0
                self.assertIsNone(static_kernel.oral_replay(root, row))
                model.write_bytes(b"altered")
                with self.assertRaises(ValueError):
                    static_kernel.oral_replay(root, row)


class RepairScope(unittest.TestCase):
    def test_uncertain_cause_never_opens_an_unrelated_region(self):
        row = {
            "evidence_log": {
                "cases": {"contour/contour": {"zone": "contour", "conflict": True}},
                "rulings": {"contour/contour": {"status": "可复现"}},
            }
        }
        plan = dict(
            design="颏底过平。增加chin_arc圆化短平段。远眼遮挡原因不明，不调整眼部。",
            adjustments={"chin_arc": 1.12, "lids": 0.95, "arch": 1.02},
        )

        def checked():
            return sd.scoped_plan(row, plan, review.anatomy.CONTROLS, review.LOCAL)[
                "adjustments"
            ]

        self.assertEqual(checked(), {"chin_arc": 1.12})
        plan["design"] += "颏底原因不明。"
        self.assertEqual(checked(), {})
        plan["design"] = "原因不明。增加chin_arc圆化颏底。"
        self.assertEqual(checked(), {})
        self.assertEqual(sd.classify("裤脚下大腿间隙偏小"), ["trunk"])


class OutlineGuard(unittest.TestCase):
    def test_better_mean_cannot_override_a_worse_peak(self):
        import tempfile
        from pathlib import Path

        base = {"90": {"mean_abs": 0.00538, "max_abs": 0.01005}}
        review.check_outline(base, base)
        with self.assertRaises(review.OutlineRegression) as err:
            review.check_outline(
                base, {"90": {"mean_abs": 0.00331, "max_abs": 0.01068}}
            )
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            (folder / "portrait.glb").write_bytes(b"demo")
            row = err.exception.rejection(folder, 4, {}, 4)
            self.assertTrue(row["geometry_rejected"])
            self.assertIn("上限", row["reason"])
            self.assertNotIn("scores", row)


class LimbEvidence(unittest.TestCase):
    def test_calves_do_not_identify_the_forefoot_or_thumb(self):
        parts = {}
        for side in 'LR':
            for label in ('Leg_', 'Arm_'):
                parts[label+side] = {y:[(1.,3.)] for y in range(0,901,10)}
            for prefix in ('Toe_', 'Finger_'):
                for n in range(5):
                    parts[prefix+side+str(n)] = {0:[(2.,0.)]}
        before = sd._limb_positions(parts)
        parts['Leg_L'][380] = [(9.,3.)]
        after = sd._limb_positions(parts)
        self.assertNotEqual(before['calf'],after['calf'])
        for region in ('hands','feet','forefoot','thigh','shoulder'):
            self.assertEqual(before[region],after[region])
        parts['Leg_R'][135] = [(1.,4.)]
        ankle = sd._limb_positions(parts)
        self.assertNotEqual(after['feet'],ankle['feet'])
        self.assertEqual(after['forefoot'],ankle['forefoot'])

    def test_correct_panel_for_each_finding(self):
        def panels(zone,text):
            return sd._details(dict(zone=zone,claims=dict(specialist=[text])))
        self.assertEqual(sd.classify("髌骨和膝窝转折"),["trunk"])
        self.assertEqual(panels("trunk","小腿到膝盖"),["knee","calf"])
        self.assertEqual(panels("trunk","腿间距"),["thigh","knee","calf"])
        self.assertEqual(panels("feet","前掌到趾根"),["forefoot"])
        self.assertEqual(panels("feet","脚踝和趾根"),["feet"])

    def test_new_joint_veto_requires_history_even_if_reviewers_agree(self):
        from pathlib import Path
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            root = Path(temp)
            p = root/'round-2'/'after'
            p.mkdir(parents=True)
            (p/'portrait.glb').write_bytes(b"x")
            row = dict(round=2,sha256=sd.sha256(b"x").hexdigest(),failed=["整体造型"],
                       vision=dict(approved=False,issues=["趾根挤压","小腿过厚"]),
                       specialists={k:dict(approved=False,evidence=s) for k,s in
                                    [("feet","趾根挤压"),("trunk","小腿过厚")]},
                       panel_hashes=dict(feet='f',trunk='t',calf='c'))
            history = [dict(evidence_log=dict(positions=dict(feet='a',trunk='t'),
                                              detail_positions=dict(calf='a',forefoot='f')))]
            def vertices(path,detail):
                detail.update(calf='b',forefoot='f')
                return dict(feet='b',trunk='t')
            with patch.object(sd,'vertices',vertices),patch.object(sd,'pixel_delta',
                    return_value=dict(pixels=10,changed=1,maximum=3)):
                log = sd.ledger(root,row,history)
            leg = log['cases']['trunk/trunk']
            self.assertEqual(leg["panels"],dict(calf="c",trunk="t"))
            self.assertFalse(leg["same_positions"])
            toe = log['cases']['feet/趾根']
            self.assertTrue(toe["same_positions"] and toe["conflict"])
            vote = dict(status="可复现",view="正面",cause="挤压",evidence="趾根",prediction="趾根连续")
            with self.assertRaises(ValueError):
                sd.validate(dict(cases=dict(toe=vote)),dict(toe=toe))
            self.assertEqual(row['failed'],["整体造型"])
