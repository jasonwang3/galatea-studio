"""Check the projected texture directly against a large-eye studio sheet."""

import unittest
from copy import copy
from itertools import pairwise
from pathlib import Path

from recognition import Guide, profile_iris_ratio
from sculta_model import Orbit


class LidSupport(unittest.TestCase):
    def test_temple_clearance_requires_connected_ink_and_clean_skin_per_side(self):
        from io import BytesIO
        from PIL import Image
        import face_fit
        import numpy as np
        mapping = dict(center=[.5, 0], unit=[1, 1], eye=[.18, .63, .15, .15])
        rgb = np.full((500, 500, 3), 224, np.uint8)

        def limits():
            buf = BytesIO()
            Image.fromarray(rgb).save(buf, format="PNG")
            return face_fit.temple_limits(buf.getvalue(), mapping)

        self.assertIsNone(limits())
        rgb[284:297, 90:178] = 58
        rgb[284:297, 320:401] = 58
        rgb[272:274, 308:400] = 62  # A separate, thinner crease
        rgb[294:299, 61:65] = 75  # Beyond the reserved strip
        self.assertEqual(limits(), [.345, .325])
        rgb[290:297, 408:414] = 52  # The right strip is ambiguous
        self.assertEqual(limits(), [.345, None])
        rgb[284:297, 113:131] = 224  # Left tip disconnected from core
        self.assertIsNone(limits())

    def test_detached_ear_and_nose_shadows_cannot_extend_lash_span(self):
        import face_fit
        import numpy as np
        rgb=np.full((500,500,3),225,np.uint8)
        rgb[270:282,130:205]=48
        rgb[270:282,295:370]=48
        original=face_fit.front(rgb,250,0,500)
        self.assertAlmostEqual(original["lash_w"],.15)
        rgb[298:302,90:92]=38
        rgb[350:354,275:277]=38
        measured=face_fit.front(rgb,250,0,500)
        self.assertEqual(measured,original)
        rgb[270:282,130:153]=225
        rgb[270:282,347:370]=225
        short=face_fit.front(rgb,250,0,500)
        self.assertIn("lash_w",face_fit.differences(original,short))

    def test_lid_support_keeps_nearby_strokes_or_ambiguous_bands(self):
        import face_fit
        import numpy as np
        ys=.46+np.arange(135)/500
        mask=np.zeros((135,150),bool)
        mask[30:40,40:115]=True
        mask[49:53,118:120]=True
        np.testing.assert_array_equal(face_fit._lash_support(mask,ys,500),mask)
        mask[76:82,6:15]=True
        np.testing.assert_array_equal(face_fit._lash_support(mask,ys,500),mask)


class IrisRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "preset_art/spring-18"
        cls.guide = Guide(root / "body/muscle.png", root / "head/finish.png", "female")

    def sample(self, dx, dy, fit=None, part="Eye_L", guide=None):
        """Source pixel at a displacement from the registered pupil."""
        fit = fit or {}
        g = guide or self.guide
        orbit = Orbit(g, fit)
        row = orbit.y - 0.6 * g.iris_blend + dy
        sx, sz = g.face_scales(row, fit)
        u, v = g.uv(part, sx * (orbit.x + dx), 19 + (row - 19) * g.hh / 128, 48 * sz, fit)
        return u * g.head.width, v * g.head.height

    def test_large_iris_is_not_flattened_or_sliced_at_the_inner_corner(self):
        g = self.guide
        self.assertGreater(g.iris_lower, 10.5)
        # A round region should have the same pixel density along both
        # physical axes even when the head has nonuniform registration scales.
        horizontal = (self.sample(2, 0)[0] - self.sample(-2, 0)[0]) / g.hx
        vertical = (self.sample(0, 2)[1] - self.sample(0, -2)[1]) * 128 / g.hh
        self.assertAlmostEqual(horizontal / vertical, 1.0, delta=0.04)
        rows = [self.sample(x, 5)[1] for x in range(-6, 7)]
        self.assertLess(max(rows) - min(rows), 0.5)
        for x in (-6, 0, 6):
            self.assertEqual(self.sample(x, 5), self.sample(x, 5, part="Face"))

    def test_height_repair_preserves_pupil_lids_and_surrounding_face(self):
        for factor in (0.88, 1.12):
            fit = {"iris_height": factor}
            with self.subTest(factor=factor):
                centre = self.sample(0, 0)
                self.assertEqual(self.sample(0, 0, fit), centre)
                native = self.sample(0, 2)[1] - centre[1]
                adjusted = self.sample(0, 2, fit)[1] - centre[1]
                self.assertAlmostEqual(native / adjusted, factor, delta=0.01)
                for dy in (-24, -self.guide.eye_open, self.guide.eye_open, 24, 32):
                    self.assertEqual(self.sample(0, dy, fit, "Face"), self.sample(0, dy, part="Face"))

    def test_no_uv_reversal_between_inner_corner_and_nose(self):
        guide = copy(self.guide)
        guide.eye_x, guide.iris_offset, guide.iris_scale = 0.37, -3, 1.5
        for scale in (0.88, 1.12):
            fit = {"face_uv": scale, "iris_height": scale}
            eye = Orbit(guide, fit)
            line = [
                self.sample(i / 4 - eye.x, 0, fit, "Face", guide)[0]
                for i in range(int((eye.x + 8) * 4))
            ]
            self.assertTrue(all(a < b for a, b in pairwise(line)))

    def test_lateral_spread_needs_an_oversized_iris_and_profile_evidence(self):
        g = copy(self.guide)
        plain = Orbit(g, {})
        self.assertEqual(g.eye_spread, 0)
        # A valid blue-green iris in the profile alone cannot enlarge the globe.
        visible = profile_iris_ratio(g.head, g.faces[2], g.hs, g.chin, g.face_y, g.iris_lower)
        self.assertGreater(visible, 0.2)
        g.profile_iris = visible
        self.assertEqual(Orbit(g, {}).slope, plain.slope)
        g.eye_spread = 1
        widened = Orbit(g, {})
        self.assertGreater(widened.slope, plain.slope)
        self.assertGreater(widened.half_width, plain.half_width)
        self.assertEqual(widened.surface(0, 1), plain.surface(0, 1))
        g.profile_iris = 0
        self.assertEqual(Orbit(g, {}).slope, plain.slope)

    def test_local_width_repair_preserves_the_pupil_and_face_seam(self):
        g = copy(self.guide)
        g.eye_spread, g.iris_scale = 1, 1.35
        centre = self.sample(0, 0, guide=g)
        fit = {"aperture": 1.07}
        self.assertEqual(self.sample(0, 0, fit, guide=g), centre)
        for dx in (-5, 5):
            mapped = self.sample(dx, 0, fit, guide=g)
            self.assertLess(abs(mapped[0] - centre[0]), abs(self.sample(dx, 0, guide=g)[0] - centre[0]))
            self.assertEqual(self.sample(dx, 0, fit, "Face", g), mapped)
