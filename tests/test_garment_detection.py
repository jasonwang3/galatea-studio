"""Shoulder fabric must agree with the silhouette and stop at the armhole."""

import unittest
from pathlib import Path

from PIL import Image

from recognition import Guide, View, shoulder_straps
from sculta_model import sample_body


class GarmentDetection(unittest.TestCase):
    def test_gray_background_single_shoulder_and_paired_straps(self):
        # The source sheet is twice the mask resolution. The upper two rows
        # expose enough fabric-coloured background to fool a colour-only test.
        cloth = (216, 213, 220)
        body = Image.new("RGB", (512, 2048), (224, 227, 227))
        front = View([[(100, 156)]] * 169 + [[(60, 196)]] * 777, 128, 19)
        body.paste((254, 229, 225), (120, 376, 393, 430))
        self.assertFalse(shoulder_straps(body, front, 0.5, cloth))
        body.paste(cloth, (148, 376, 180, 430))
        self.assertFalse(shoulder_straps(body, front, 0.5, cloth))
        body.paste(cloth, (332, 376, 364, 430))
        self.assertTrue(shoulder_straps(body, front, 0.5, cloth))

    def test_studio_presets_and_repair_boundaries(self):
        for preset, expected in (("spring-18", False), ("summer-25", True), ("winter-30", False)):
            with self.subTest(preset=preset):
                root = Path(__file__).resolve().parents[1] / "preset_art" / preset
                g = Guide(root / "body/muscle.png", root / "head/finish.png", "female")
                self.assertIs(g.straps, expected)
                hem = g.deformation("Hem_L", 488, (), {})

                def color(x, y, cloth=False, g=g):
                    row, width, *_ = g.deformation("Torso", y, (), {})
                    # At the back the front-image blend is zero.
                    return sample_body(g, "Torso", x * width, row, -30, cloth)

                skin, fabric = color(0, 186), color(0, 240, True)
                self.assertNotEqual(skin, fabric)
                for g.straps in (True, False):
                    for sign in (-1, 1):
                        self.assertEqual(color(41 * sign, 186), fabric if g.straps else skin)
                        self.assertEqual(color(85 * sign, 206), skin)
                    self.assertEqual(g.deformation("Hem_L", 488, (), {}), hem)
                    self.assertIs(g.summary["straps"], expected)
