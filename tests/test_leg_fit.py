"""The measured inner thigh must remain continuous as the feet separate."""

import unittest
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

from recognition import Guide, thigh_opening
from sculta_model import body_parts, rings


class LegFit(unittest.TestCase):
    def test_thigh_gap_ignores_hands_and_requires_reliable_observations(self):
        rows = [(249, 269), (419, 495), (504, 580), (700, 748)]
        front = SimpleNamespace(cx=500, height=945, runs=lambda _: rows)
        self.assertEqual(thigh_opening(front, 476), 8)
        front.runs = lambda t: rows if t * 945 < 469 else [(415, 585)]
        self.assertEqual(thigh_opening(front, 476), 0)

    def test_inner_thigh_control_affects_the_hem_without_moving_the_outside(self):
        root = Path(__file__).resolve().parents[1] / "preset_art/summer-25"
        g = Guide(root / "body/muscle.png", root / "head/finish.png", "female")
        g.thigh_opening = 7
        for y in (487, 503, 513):
            interior, exterior = [], []
            for factor in (.82, 1, 1.18):
                _, scale, _, shift = g.deformation("Leg_L", y, (44, 42), {"inner_thigh": factor})
                interior.append(2 * scale + shift)
                exterior.append(86 * scale + shift)
            self.assertTrue(0 < interior[0] < interior[1] < interior[2])
            self.assertLess(max(exterior) - min(exterior), 1e-8)

    def test_inner_edge_tracks_thigh_without_moving_outer_silhouette(self):
        root = Path(__file__).resolve().parents[1] / "preset_art/summer-25"
        guide = Guide(root / "body/muscle.png", root / "head/finish.png", "female")
        parts = body_parts(lambda name, rows, *args, **kwargs: (name, rows, kwargs))
        rows, options = next((rows, kw) for name, rows, kw in parts if name == "Leg_L")
        for factor in (0.8, 1, 1.2):
            with self.subTest(gap=factor):
                inner = []
                for y, center, radius, *_ in rings(rows, options["step"]):
                    if 540 <= y <= 636:
                        _, scale, _, shift = guide.deformation("Leg_L", y, (center, radius), {"gap": factor})
                        self.assertAlmostEqual((center + radius) * scale + shift, guide.outer(y))
                        inner.append(((center - radius) * scale + shift) / factor)
                # This preset crosses the former 12-unit cutoff between adjacent
                # rings. The inner surface used to jump from 6 to 12 there.
                self.assertLess(min(inner), 12)
                self.assertGreater(max(inner), 12)
                self.assertLess(max(abs(b - a) for a, b in pairwise(inner)), 1.5)
        for amount in (0.82, 1.18):
            _, scale, _, shift = guide.deformation("Leg_L", 589, (30, 28), {"inner_thigh": amount})
            self.assertAlmostEqual(58 * scale + shift, guide.outer(589))
            self.assertAlmostEqual(2 * scale + shift, max(3, guide.outer(589) - 56 * guide.thick(589)) * amount)
