from unittest import TestCase

import numpy as np

import lid_registration as lids
from lid_registration import _Orbit, _solve


def grid(x, y, z):
    a = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    b = a + x.shape[1]
    f = np.vstack((np.stack((a, a+1, b), 1), np.stack((b, a+1, b+1), 1)))
    return np.stack((x, y, z), -1).reshape(-1, 3).astype('f').astype(float), f

def fixture(sign=1, leak=.21):
    u, d = np.meshgrid(np.linspace(-1, 1, 33), np.linspace(-1, 1, 31))
    z = .0015*(1-(u/.80)**2-(d/.55)**2)+.035*leak*np.maximum(0,(u-.38)/.62)**2
    v,f = grid(sign*(.045+.035*u), .09-.0275*d, z)
    x, y = np.meshgrid([-.15,.15],[0,.25])
    face = grid(x, y, x*0)
    ref = [[.18+.14*t,.64+.0605*np.sqrt(max(0,1-(t/.8)**2))] for t in np.arange(0,.87,.05)]
    return _Orbit((v,f), face, face, sign, .25,.25,ref,53)


def document(levels):
    doc = dict(meshes=[], accessors=[], bufferViews=[])
    data = bytearray()

    def store(a, kind=5126):
        idx = len(doc["accessors"])
        doc["accessors"].append(dict(bufferView=idx, componentType=kind, count=len(a),
                                     type="SCALAR" if kind == 5125 else "VEC3"))
        doc["bufferViews"].append(dict(byteOffset=len(data)))
        data.extend(a.astype("<u4" if kind == 5125 else "<f4").tobytes())
        return idx

    def add(name, v, f):
        attrs = dict(POSITION=store(v), NORMAL=store(v*0 + [0, 0, 1]))
        doc["meshes"].append(dict(name=name, primitives=[dict(
            attributes=attrs, indices=store(f.ravel(), 5125))], extras=dict(regions={name: len(v)})))

    x, y = np.meshgrid([-.15,.15],[0,.25])
    for name in ["Face", "FaceRim_L", "FaceRim_R"]:
        add(name, *grid(x, y, x*0))
    for side, sign, strength in zip("LR", (1,-1), levels):
        eye = fixture(sign, strength)
        add("Eye_" + side, eye.v, eye.f)
    return doc, data, [[.18+.14*t, .64+.0605*np.sqrt(max(0,1-(t/.8)**2))]
                       for t in np.arange(0,.87,.05)]


class LidRegistration(TestCase):
    def test_reference_needs_both_sides_and_follows_lid_past_highlight(self):
        y, x = np.mgrid[0:820, -400:401]
        x = np.abs(x)
        gray = 170 + 32*np.tanh((y-710+.003*(x-180)**2)/3)
        gray[(x >= 235) & (x < 255) & (y < 636)] -= 80
        args = 400, 0, 1000, [.55]*13
        track = np.array(lids.reference(gray, *args))
        self.assertGreaterEqual(len(track), 12)
        self.assertLess(np.max(abs(track[:, 1] - (.71-3*(track[:, 0]-.18)**2))), .004)
        gray[:, :400] = 179
        self.assertIsNone(lids.reference(gray, *args))
        self.assertIsNone(lids.reference(gray, 25, 0, 1000, [.55]*13))

    def test_depth_handles_overlapping_triangles_and_axis_aligned_edges(self):
        x, y = np.meshgrid([-1, 0, 1], [-1, 0, 1])
        v, f = grid(x, y, x + 2*y)
        rows = np.array([-1., -.35, 0., .77])
        xs = np.array([.5, 0., -1., 2.])
        z = lids._depth(np.vstack([v,v+[0,0,.5]]), np.vstack([f,f+len(v)]), xs, rows)
        np.testing.assert_allclose(z[:3], xs[:3, None] + 2*rows + .5, atol=1e-9)
        self.assertTrue(np.isneginf(z[-1]).all())

    def test_solver_follows_severity_preserves_cornea_and_does_not_flip_faces(self):
        gains = []
        for leak in (.19, .31):
            pair = [fixture(sign, leak) for sign in (1,-1)]
            _, coeff, trial = _solve(pair)
            gains.append(coeff[0])
            for eye, (out, pos) in zip(pair, trial):
                self.assertGreater(eye.before["open_edges"], 0)
                self.assertEqual(out["open_edges"] + out["splits"] + out["islands"], 0)
                self.assertLess(out["contact_mae_mm"], eye.before["contact_mae_mm"])
                np.testing.assert_array_equal(pos[eye.pinned], eye.v[eye.pinned])
                np.testing.assert_array_equal(pos[:, :2], eye.v[:, :2])
                a, b = [lids.normals(v, eye.f) for v in (eye.v, pos)]
                self.assertTrue(np.all((a*b).sum(1) > 0))
        self.assertGreater(gains[1], gains[0])

    def test_no_support_no_write_and_no_asymmetric_commit(self):
        doc, data, ref = document([.24, 0])
        original = bytes(data)
        self.assertEqual(lids.fit(doc, data, None)["status"], "no_bilateral_reference")
        with self.assertRaisesRegex(ValueError, "单侧"):
            lids.fit(doc, data, ref)
        self.assertEqual(original, data)
        doc, data, ref = document([.61, .61])
        original = bytes(data)
        with self.assertRaisesRegex(ValueError, "未找到"):
            lids.fit(doc, data, ref)
        self.assertEqual(original, data)

    def test_rescan_and_no_drift_on_already_corrected_eye(self):
        doc, data, ref = document([.21, .21])
        before = bytes(data)
        proof = lids.fit(doc, data, ref)
        self.assertEqual(proof["status"], "fitted")
        self.assertNotEqual(before, data)
        for side in "LR":
            self.assertEqual(proof["after"][side]["open_edges"], 0)
        fitted = bytes(data)
        self.assertEqual(lids.fit(doc, data, ref)["status"], "unchanged")
        self.assertEqual(fitted, data)
        data.extend(b"\x00")
