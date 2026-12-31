"""Synthetic fused surface with known normal jumps and a protected back half."""
import unittest
from unittest.mock import patch

import manifold3d as md
import numpy as np

import neck_join as join


def fixture(offset):
    # A closed tube with dense rings only at the source boundary.
    n = 360
    angles = np.arange(n)*2*np.pi/n
    y = np.r_[1.7, 1.45+.00065*np.arange(12, -14, -1), 1.20]
    v = np.stack([np.column_stack((.044*np.sin(angles), np.full(n, level),
                                   .044*np.cos(angles))) for level in y]).reshape(-1, 3)
    f = []
    for ring in range(len(y)-1):
        start = ring*n
        for j in range(n):
            a, b = start+j, start+(j+1)%n
            f.extend([(a, a+n, b), (b, a+n, b+n)])
    bottom = n*(len(y)-1)
    for i in range(1, n-1):
        f.extend([(0, i, i+1), (bottom, bottom+i+1, bottom+i)])
    v[13*n, 2] += offset
    return v, np.array(f), [14*n, len(v)-14*n], ["Face", "Torso"]


class NeckJoin(unittest.TestCase):
    def test_repair_is_local_repeatable_and_closed(self):
        v, f, counts, names = fixture(.00035)
        original, indices = v.copy(), f.copy()
        q, faces, counts2, proof = join.repair(v, f, counts, names)
        self.assertTrue(proof["applied"])
        self.assertLess(proof["after_deg"], proof["before_deg"])
        self.assertLess(proof["sharp_after"], proof["sharp_before"])
        self.assertLessEqual(proof["max_shift_mm"], .6)
        np.testing.assert_array_equal(v, original)
        np.testing.assert_array_equal(f, indices)
        self.assertEqual(len(q), sum(counts2))
        self.assertEqual(np.float32(q[:counts2[0], 1].min()), np.float32(v[:counts[0], 1].min()))
        self.assertEqual(len(f)-len(faces), 2*proof["removed"])
        np.testing.assert_array_equal(q[q[:, 2]<0], v[v[:, 2]<0])
        np.testing.assert_array_equal(q[q[:, 1]>1.47], v[v[:, 1]>1.47])
        solid = md.Manifold(md.Mesh64(q, faces.astype(np.uint64)))
        self.assertEqual(solid.status(), md.Error.NoError)
        self.assertEqual(solid.genus(), 0)
        q2, f2, _, proof2 = join.repair(v, f, counts, names)
        self.assertEqual(proof, proof2)
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(faces, f2)
        replay, indices, _, evidence = join.repair(v.astype("f").astype(float), f, counts, names)
        self.assertEqual(proof, evidence)
        np.testing.assert_array_equal(q.astype("f"), replay.astype("f"))
        np.testing.assert_array_equal(faces, indices)

    def test_missing_seam_and_smooth_seam_are_not_edited(self):
        v, f, counts, names = fixture(0)
        for sizes, labels in ((counts, names), ([len(v)], ["Face"])):
            q, faces, _, proof = join.repair(v, f, sizes, labels)
            self.assertIsNone(proof)
            self.assertIs(q, v)
            self.assertIs(faces, f)

    def test_reject_unbounded_motion_without_mutation(self):
        v, f, counts, names = fixture(.00035)
        before = v.copy()
        with patch.object(join, "_relax", side_effect=lambda p,*args: p+.005):
            q, faces, _, proof = join.repair(v, f, counts, names)
        self.assertFalse(proof["applied"])
        self.assertIn("deferred", proof)
        self.assertIs(q, v)
        self.assertIs(faces, f)
        np.testing.assert_array_equal(q, before)

    def test_angles_ignore_unpaired_rim_and_do_not_depend_on_face_order(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        f = np.array([[0,1,2],[1,0,3]])
        for order in (f, f[::-1]):
            angles, edges = join._bends(p, order, np.ones(4, bool))
            np.testing.assert_allclose(angles, [90.])
            self.assertEqual(set(edges[0]), {0,1})

    def test_no_collapse_across_regions_or_on_bad_links(self):
        p = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
        f = np.array([[0,1,2],[1,0,3],[0,1,4]])
        self.assertIsNone(join._collapse_gain(p, f, 0, 1))
        out, changes = join._simplify(p, f[:2], np.arange(5), np.ones(5), 3.)
        np.testing.assert_array_equal(out, f[:2])
        self.assertFalse(changes)
        tetra = np.array([[0,1,2],[1,0,3],[2,1,3],[0,2,3]])
        self.assertIsNone(join._collapse_gain(p, tetra, 0, 1))

    def test_compressed_three_triangle_fan_can_be_retired(self):
        p, f, counts, names = fixture(0)
        i = 12*720
        a, b, c = f[i]
        tip = len(p)
        p = np.vstack((p, p[f[i]].mean(0)+[0, 0, .0003]))
        f = np.vstack((np.delete(f, i, axis=0), [[a,b,tip], [b,c,tip], [c,a,tip]]))
        weight = np.zeros(len(p))
        weight[[a,b,c,tip]] = 1
        labels = np.repeat(names, counts).tolist()+["Face"]
        patch = f[(weight[f] > 0).any(1)]
        new, removed = join._simplify(p, patch, labels, weight, .00058)
        self.assertEqual(len(removed), 1)
        self.assertEqual(removed[0][0], tip)
        self.assertFalse(np.any(new == tip))
        self.assertEqual(len(new), len(patch)-2)
        self.assertLess(join._bends(p, new, weight > 0)[0].max(), 2)
