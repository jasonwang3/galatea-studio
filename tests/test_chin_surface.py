"""Cross-section, column evidence and static-only jaw deformation guards."""
from types import SimpleNamespace
import unittest

import numpy as np

import face_shape
import recognition
import static_joint as joint


def loft():
    levels = np.linspace(0, 1, 201)
    phi = np.linspace(0, 2*np.pi, 152, endpoint=False)
    radius = .33 - 1.25*np.maximum(0, levels-.78)
    points = np.stack([radius[:, None]*np.sin(phi),
                       radius[:, None]*np.cos(phi)+.21], axis=-1)
    return [(float(y), list(map(tuple, r))) for y, r in zip(levels, points)]


def target(rows, delta):
    ref = face_shape.sample(rows)
    ref[0, 9:] += delta
    level = np.arange(.975, .907, -.002)
    observed = np.interp(level, face_shape.LEVELS, ref[0])
    return ref, dict(height=600., samples=np.column_stack((level, observed)))


class JawEvidence(unittest.TestCase):
    def test_two_sided_observations(self):
        widths = np.interp(face_shape.LEVELS, [.8, 1], [.56, .04])
        y, x = np.indices((700, 600))
        border = 40 + 560 * (1 - (2*abs(x-300)/560-.04)/2.6)
        image = np.repeat(np.where(y > border, 80., 180.)[:, :, None], 3, axis=2)
        def trace():
            return face_shape._chin_columns(image, 300, 40, 560, widths)
        proof = trace()
        level, width = np.array(proof["samples"]).T
        np.testing.assert_allclose(width, .04+2.6*(1-level), atol=.004)
        image[:, :300] = 180.
        self.assertIsNone(trace())

    def test_low_contrast_and_ambiguous_columns(self):
        widths = np.interp(face_shape.LEVELS, [.8, 1], [.56, .04])
        y, x = np.indices((700, 600))
        d = y - (40 + 560 * (1 - (2*abs(x-300)/560-.04)/2.6))
        for v in (np.where(d > 0, 84., 80.), np.where(abs(d) < 7, 160., 80.)):
            image = np.repeat(v[:, :, None], 3, axis=2)
            self.assertIsNone(face_shape._chin_columns(image, 300, 40, 560, widths))

    def test_continuous_fit_preserves_mouth_and_all_other_views(self):
        for delta in (-.012, .012):
            rows = loft()
            ref, columns = target(rows, delta)
            prev = face_shape.sample(rows)
            old = np.array([p for _, p in rows])
            proof = joint.fit_chin(rows, ref, {}, columns)
            self.assertNotIn("deferred", proof)
            actual = face_shape.sample(rows)
            new = np.array([p for _, p in rows])
            np.testing.assert_array_equal(old[:, :, 1], new[:, :, 1])
            np.testing.assert_array_equal(old[:178], new[:178])
            np.testing.assert_array_equal(old[:, 0], new[:, 0])
            np.testing.assert_allclose(prev[1:], actual[1:], atol=1e-10)
            self.assertTrue(np.all(abs(actual-ref) <= abs(prev-ref)+1e-12))
            for key in ("width_error", "column_error"):
                self.assertLess(proof[key][1], proof[key][0])
            self.assertTrue(joint._preserves_rings(old, new))

    def test_no_guess_on_reversed_or_discontinuous_support(self):
        rows = loft()
        ref, _ = target(rows, -.014)
        _, reversed_columns = target(rows, .014)
        _, sparse = target(rows, -.014)
        sparse["samples"] = sparse["samples"][::3]
        _, tiny = target(rows, -.001)
        before = list((y, row.copy()) for y, row in rows)
        for columns in (reversed_columns, sparse, tiny):
            self.assertIn("deferred", joint.fit_chin(rows, ref, {}, columns))
            self.assertEqual(rows, before)

    def test_no_profile_change_on_single_spike_or_worse_trial(self):
        ring = loft()[170][1]
        def kink(amount):
            trial = ring.copy()
            x, z = trial[38]
            trial[38] = (x, z+amount)
            return trial
        one = [(ring.copy(), ring.copy()), (kink(.02), ring.copy())]
        self.assertIsNone(joint.choose_chin_seam(one))
        self.assertEqual(one[1][0], kink(.02))
        worse = [(kink(.02), kink(.04)) for _ in range(3)]
        self.assertFalse(joint.choose_chin_seam(worse)["applied"])
        self.assertEqual(worse[0][0], kink(.02))

    def test_profile_shift_feathers_at_quarter_turn_only_in_static_detail(self):
        def profile(detail, registration):
            obj = SimpleNamespace(hh=590., hx=1., hz=1., profile=lambda v: -6.,
                                  chin_projection=-6., toon=False, static_detail=detail,
                                  static_registration=registration)
            q = np.arange(152)*2*np.pi/152
            ring = list(zip(11*np.sin(q), 12*np.cos(q)))
            rows = [(v-72+19, ring.copy()) for v in (420, 500, 584, 620, 630)]
            recognition.Guide.register_profile(obj, rows, {})
            return np.array([r for _, r in rows])
        before = profile(False, True)
        after = profile(True, True)
        np.testing.assert_array_equal(before, profile(True, False))
        np.testing.assert_array_equal(before[:2], after[:2])
        np.testing.assert_array_equal(before[:, :, 0], after[:, :, 0])
        np.testing.assert_array_equal(before[:, [0, 76]], after[:, [0, 76]])
        for i in (38, 114):
            self.assertLess(joint._ring_turns(after)[3, i-1:i+2].max(),
                            joint._ring_turns(before)[3, i-1:i+2].max()/4)
