"""Offline tests for hand orientation and the attached Sculta digits."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from PIL import Image

import model_flow
import sculta_model as mesh
from mesh_audit import sections
from recognition import View, split_views


class PalmFit(unittest.TestCase):
    def test_preset_thumb_sides(self):
        root = Path(__file__).resolve().parents[1] / "preset_art"
        for name, inward in (("spring-18", False), ("summer-25", True), ("winter-30", False)):
            with self.subTest(name=name), Image.open(root / name / "body/muscle.png") as body:
                guide = SimpleNamespace(views=split_views(body)[0])
                self.assertEqual(mesh.thumbs_inward(guide, {}), inward)
                self.assertEqual(mesh.thumbs_inward(guide, {"palm_turn": 1}), inward)
                self.assertTrue(mesh.thumbs_inward(guide, {"palm_turn": 0.7}))
                self.assertFalse(mesh.thumbs_inward(guide, {"palm_turn": 1.3}))

    def test_short_inner_digit_requires_bilateral_evidence(self):
        self.assertFalse(mesh.thumbs_inward(None, {}))
        rows = [[(-70, 70)] for _ in range(946)]
        guide = SimpleNamespace(views=[View(rows, 0, 0)])
        for sign in (-1, 1):
            for y in range(390, 510):
                x = 165 + (y - 390) // 3
                # Narrow by just six rig units when the thumb ends.
                edges = (sign * (x + (6 if y >= 480 else 0)), sign * (x + 35))
                rows[y - 19].append(tuple(sorted(edges)))
            self.assertEqual(mesh.thumbs_inward(guide, {}), sign == 1)

    @unittest.skipUnless(shutil.which("sculta"), "Sculta CLI unavailable")
    def test_turn_keeps_five_distinct_digits_attached_to_each_palm(self):
        guide = SimpleNamespace(straps=False, deformation=lambda name, y, params, fit: (y, 1, 1, 0))

        def hand_part(name, *args, **kwargs):
            if name.startswith(("Arm_", "Finger_")):
                return mesh.loft(name, *args, guide=guide, fit=fit, **kwargs)

        for fit in ({"palm_turn": 1.3}, {"palm_turn": 0.7},
                    {"palm_turn": 0.7, "thumb_reach": 0.82, "thumb": 1.16, "splay": 0.83, "curl": 0.76}):
            with self.subTest(fit=fit), tempfile.TemporaryDirectory() as folder:
                inward = mesh.thumbs_inward(guide, fit)
                parts = mesh.body_parts(hand_part, inward=inward)
                raw = Path(folder) / "hands.glb"
                args = ["eval", "--strict", "--scene", "--critique", "--unit", "mm", "--out", raw, "--json", "-"]
                report = json.loads(model_flow.execute(folder, args, "\n".join(p for p in parts if p)))
                contacts = {
                    frozenset((c["a"], c["b"])) for c in report["lint"]["contacts"]
                    if c["kind"] in ("Intersecting", "Touching")
                }
                self.assertEqual(contacts, {
                    frozenset(("Arm_" + side, f"Finger_{side}{i}")) for side in "LR" for i in range(5)
                })
                rings = sections(raw)
                for side in "LR":
                    tips = []
                    for i in range(5):
                        digit = rings[f"Finger_{side}{i}"]
                        tips.append(abs(mean(x for x, _ in digit[min(digit)])))
                    self.assertEqual(tips[0] < tips[4], inward)
