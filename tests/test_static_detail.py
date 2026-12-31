import unittest
from types import SimpleNamespace

import numpy as np

import face_shape
from static_detail import check_digits


class DetailChecks(unittest.TestCase):
    def test_temple_trial_requires_two_views_and_independent_no_regression(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import static_detail as detail

        def panel(counts):
            return [dict(angle=a, visible=7000, anchor=3000, largest=n, detached=n)
                    for a, n in zip([-90, -68, -40, 40, 68, 90], counts, strict=True)]

        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "draft.glb"
            glb = detail.flow.model.pack_portrait(dict(extras=dict(portraitUV={})), b"mesh")
            limits = [.348, .345]

            def trial(before, after):
                candidate.write_bytes(glb)
                with patch.object(detail.flow, "run_renderer", return_value=json.dumps([before, after])):
                    return detail.verify_temple(candidate, limits)

            original = panel([51, 27, 0, 0, 34, 48])
            result = trial(original, panel([0, 0, 1, 0, 0, 0]))
            self.assertEqual(result["selected"], [.348, None])
            self.assertEqual(result["views"][:3], original[:3])
            raw = candidate.read_bytes()
            self.assertEqual(raw[-4:], b"mesh")
            meta = json.loads(raw[20:20+int.from_bytes(raw[12:16], "little")])
            self.assertEqual(meta["extras"]["portraitUV"]["temple"], [.348, None])
            for before in (panel([0]*6), panel([1, 2, 0, 0, 1, 20]), original):
                after = panel([0]*6)
                if before is original:
                    after[0]["anchor"] = 0
                    after[4]["detached"] = None
                self.assertEqual(trial(before, after)["selected"], [None, None])
                self.assertEqual(candidate.read_bytes(), glb)

    def test_ear_cut_support_shrinks_only_when_complete_inner_ring_fits(self):
        import mesh_repair as mesh
        v=np.zeros((5,3))
        v[:,0]=[0,.002,.008,.010,.0167]
        f=np.array([[0,1,2],[1,2,3],[2,3,4]])
        label=np.array(["Face","Face","Ear_L","Ear_L","Ear_L"])
        seeds=np.array([True,False,False,False,False])
        mask,rings=mesh._cut_support(v,f,label,seeds)
        self.assertEqual(rings,1)
        np.testing.assert_array_equal(mask,[True,True,True,False,False])
        self.assertEqual(seeds.sum(),1)
        v[4,0]=.015
        self.assertEqual(mesh._cut_support(v,f,label,seeds)[1],2)
        v[2,0]=.0167
        with self.assertRaisesRegex(ValueError,"切口范围"):
            mesh._cut_support(v,f,label,seeds)

    def test_rings_are_translation_and_scale_invariant(self):
        rings = [(y, [(1, 0), (0, 2), (-1, 0), (0, -1)]) for y in range(4)]
        transformed = [(y * 4 - 3, np.asarray(row) * 4 + [7, 9]) for y, row in rings]
        np.testing.assert_allclose(
            face_shape.sample(rings), face_shape.sample(transformed), atol=1e-12
        )

    def test_no_reference_from_unreadable_sheet(self):
        view = SimpleNamespace(cx=65, top=15, height=100)
        guide = SimpleNamespace(
            head=np.full((140, 390, 3), 255), faces=[view] * 3, hs=1, chin=1
        )
        self.assertIsNone(face_shape.trace(guide))

    def test_chin_anchor_and_missing_contour_are_independent_gates(self):
        from PIL import Image
        import artist
        import recognition
        p = next(p for p in artist.PRESETS if p["style"] == "jp_anime")
        with Image.open(artist.preset_art(p["id"], "head", 3)) as img:
            head = img.convert("RGB")
        views, scale = recognition.split_views(head)
        g = SimpleNamespace(head=head, faces=views, hs=scale,
                            chin=recognition.chin_fraction(views[2]))
        self.assertEqual(face_shape.trace(g).shape, (3, 13))
        self.assertEqual(set(g.outline_audit["views"]), {"0", "40", "90"})
        self.assertIsNotNone(g.outline_audit.get("chin_shift"))
        # Erasing intermediate jaw rows must not be hidden by interpolation
        # between two otherwise valid landmarks, even on just the oblique view.
        v = views[1]
        row = round((v.top + .8*v.height*g.chin)/scale)
        pixels = np.asarray(head).copy()
        pixels[row-2:row+3] = 255
        g.head = pixels
        self.assertIsNone(face_shape.trace(g))
        self.assertIn("40°", g.outline_audit["failure"])

    def test_jaw_offset_requires_a_stable_terminal_stroke(self):
        ink = np.zeros((670, 550), dtype=bool)
        ink[639:642, 274:305] = True
        self.assertEqual(face_shape._chin_axis(ink, 278, 40, 600), 289)
        ink[639:641] = False
        self.assertIsNone(face_shape._chin_axis(ink, 278, 40, 600))

    def test_patch_spacing_rejects_near_weld_against_pinned_and_free_vertices(self):
        from mesh_repair import check_patch_spacing
        pts=np.array([[0.,1.5,0.],[.001,1.5,0.],[.002,1.5,0.]])
        original=pts.copy()
        active=np.array([True,True,False])
        for gap in (2.23e-6, 2.77e-6):
            for x in (.001-gap,.002-gap):
                with self.assertRaisesRegex(ValueError,"挤压顶点"):
                    check_patch_spacing(pts,active,np.array([[x,1.5,0.],pts[1]]))
        self.assertGreater(check_patch_spacing(pts,active,pts[:2]),.0009)
        np.testing.assert_array_equal(original,pts)

    def test_unknown_ear_site_is_not_repaired(self):
        from mesh_repair import untangle_ear
        v=np.arange(18,dtype=float).reshape(-1,3)/1000
        with self.assertRaisesRegex(ValueError,"单侧耳根"):
            untangle_ear(v,np.arange(6).reshape(-1,3),[6],["Face"],
                         [dict(name="Face",points=v.tolist())])

    def test_joint_registration_has_no_round_to_round_scale_drift(self):
        guide = SimpleNamespace(hh=128, chin=1, face_outline=np.full((3,13),.72),
                                faces=[SimpleNamespace(height=100,width=lambda t:74)]*3,
                                views=[SimpleNamespace(span=lambda t:100)]*3)
        first = face_shape.joint_size(guide)
        self.assertGreater(guide.hh, 128)
        self.assertLessEqual(guide.hh, 128*1.032)
        self.assertEqual(face_shape.joint_size(guide), first)

    def test_chin_residual_does_not_displace_forehead_or_orbit(self):
        u = np.linspace(0,2*np.pi,80,endpoint=False)
        ring = np.column_stack((.34*np.cos(u),.4*np.sin(u)))
        sections = [(y,ring.tolist()) for y in np.linspace(0,1,101)]
        target = face_shape.sample(sections)
        target[0,-3:] *= .8
        face_shape.fit_static_outline(sections,target,{})
        np.testing.assert_allclose(sections[60][1], ring, atol=1e-7)
        self.assertLess(face_shape.sample(sections)[0,-1],.6)
        np.testing.assert_allclose(np.array(sections[98][1])[:,1],ring[:,1])

    def test_saturated_side_eye_needs_bounded_pigment(self):
        from PIL import Image
        from face_fit import profile_core_width
        image = Image.new("RGB",(400,400),"white")
        self.assertIsNone(profile_core_width(image,170,0,400))
        image.paste((55,80,202),(285,221,297,259))
        self.assertAlmostEqual(profile_core_width(image,170,0,400),.03)

    def test_import_margin_includes_pairs_beyond_minimum(self):
        import mesh_repair as mesh
        v = np.array([[0.,0.,0.],[.000013,0.,0.],[.0003,0.,0.]])
        self.assertEqual(len(mesh._short_pairs(v,np.arange(3))),0)
        self.assertEqual(len(mesh._short_pairs(v,np.arange(3),.000018)),1)

    def test_distant_ear_patches_keep_independent_boundaries(self):
        from unittest.mock import patch
        import mesh_repair as mesh
        v=np.array([[.04,0.,0.],[.040013,0.,0.],[0.,0.,0.],[.000016,0.,0.]])
        with patch.object(mesh,"_relax_cut",return_value=dict(max_mm=.01,min_spacing_um=25)) as local:
            mesh._separate_zones(v,None,None,np.array([[0,1],[2,3]]))
        self.assertEqual(local.call_count,2)
        for call in local.call_args_list:
            self.assertLess(np.ptp(v[call.args[3],0]),.00002)

    def test_ear_separation_is_symmetric_and_pins_boundary(self):
        import mesh_repair as mesh
        v = np.array([[0.,0.,0.],[.000002,0.,0.],[.0003,0.,0.]])
        active = np.array([True,True,False])
        proposal = mesh._spread_patch(v, active, v[active])
        self.assertGreaterEqual(mesh.check_patch_spacing(v,active,proposal), .0000249)
        np.testing.assert_allclose(proposal.mean(0),v[active].mean(0), atol=1.e-12)
        self.assertEqual(v[2,0],.0003)
        with self.assertRaisesRegex(ValueError, "重合"):
            mesh._spread_patch(v,active,np.zeros((2,3)))

    def test_ear_contact_detector_uses_export_precision(self):
        import mesh_repair as mesh
        v=np.array([[0,0,0],[1,0,0],[0,1,0],[.2,.1,-.2],[.2,.1,.2],[.7,.7,.2]])*.001
        faces=np.arange(6).reshape(2,3)
        labels=np.repeat(["Face","Ear_L"],3)
        crossings=mesh._ear_crossings(v,faces,labels,"Ear_L")
        self.assertEqual(len(crossings),1)
        self.assertEqual(set(crossings[0]),set(range(6)))
        v[3:,2]+=.0005
        self.assertFalse(mesh._ear_crossings(v,faces,labels,"Ear_L"))

    def test_ear_short_edges_preserve_closed_oriented_surface(self):
        import mesh_repair as mesh
        solid=mesh.md.Manifold.sphere(.005,12).to_mesh64()
        v=np.asarray(solid.vert_properties)[:,:3].copy()
        f=np.asarray(solid.tri_verts).astype(int)
        a,b=f[0,:2]
        v[a]=v[b]*.9999 + .0001*v[a]
        labels=np.repeat(["Ear_R"],len(v))
        pairs=mesh._short_pairs(v,np.arange(len(v)))
        self.assertEqual(len(pairs),1)
        out,faces,_=mesh._simplify_ear(v,f,labels,"Ear_R",pairs)
        self.assertEqual((len(out),len(faces)),(len(v)-1,len(f)-2))
        self.assertEqual(len(mesh._short_pairs(out,np.arange(len(out)))),0)

    def test_refine_narrows_jaw_without_shifting_central_profile(self):
        t = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        ring = np.column_stack((0.34 * np.sin(t), 0.41 * np.cos(t)))
        sections = [(y, list(map(tuple, ring))) for y in np.linspace(0, 1, 100)]
        ref = face_shape.sample(sections)
        before = ref.copy()
        ref[0, 6:] -= 0.04
        face_shape.refine(sections, ref, {})
        after = face_shape.sample(sections)
        self.assertLess(
            np.mean(abs(ref[0] - after[0])), np.mean(abs(ref[0] - before[0]))
        )
        for _, row in sections:
            np.testing.assert_array_equal(row[0], ring[0])

    def test_little_toe_cannot_hang_from_fourth_toe(self):
        pairs = [
            {"a": root + side, "b": digit + side + str(i), "kind": "Intersecting"}
            for root, digit in (("Arm_", "Finger_"), ("Leg_", "Toe_"))
            for side in ("L", "R")
            for i in range(5)
        ]
        check_digits(pairs)
        contact = {"a": "Toe_R3", "b": "Toe_R4", "kind": "Intersecting"}
        with self.assertRaises(ValueError):
            check_digits(pairs[:-1])
        with self.assertRaises(ValueError):
            check_digits(pairs + [contact])
        with self.assertRaises(ValueError):
            check_digits(pairs[:-1] + [contact])

    def test_five_roots_share_one_closed_indexed_surface(self):
        import manifold3d as md
        from mesh_repair import fuse

        def indexed(solid):
            mesh = solid.to_mesh64()
            return mesh.vert_properties.copy(), mesh.tri_verts.astype(np.int64)

        base = indexed(md.Manifold.sphere(0.05, 48))
        toes = [
            indexed(
                md.Manifold.sphere(0.007, 24).scale((1, 1, 3)).translate((x, 0, 0.052))
            )
            for x in np.linspace(-0.032, 0.032, 5)
        ]
        vertices, indices, counts, stats = fuse([base, *toes], 1, False, 1)
        self.assertEqual(len(counts), 6)
        self.assertGreater(min(counts), 0)
        self.assertEqual(sum(counts), len(vertices))
        self.assertGreater(stats["flips"], 0)
        result = md.Manifold(md.Mesh64(vertices, indices.astype(np.uint64)))
        self.assertEqual(result.status(), md.Error.NoError)
        self.assertEqual(len(result.decompose()), 1)
        self.assertEqual(result.genus(), 0)
        with self.assertRaisesRegex(ValueError, "单一闭合曲面"):
            fuse([base, *toes[:-1], (toes[-1][0] + 0.25, toes[-1][1])], 1, False, 1)

    def test_welded_skin_keeps_shared_neck_ears_and_lids(self):
        import manifold3d as md
        from mesh_repair import fuse

        def ellipsoid(x, y, z, r):
            part = md.Manifold.sphere(r, 32).translate((x, y, z)).to_mesh64()
            return part.vert_properties.copy(), part.tri_verts.astype(np.int64)

        parts = [
            ellipsoid(0, 1.3, 0, 0.13),
            ellipsoid(0.12, 1.3, 0, 0.05),
            ellipsoid(0, 1.52, 0, 0.13),
            ellipsoid(0.127, 1.52, 0, 0.032),
            ellipsoid(-0.127, 1.52, 0, 0.032),
            ellipsoid(0.04, 1.51, 0.118, 0.018),
            ellipsoid(-0.04, 1.51, 0.118, 0.018),
        ]
        v, f, counts, stats = fuse(parts, 1, False, 1, {})
        self.assertTrue(all(stats["shared_cuts"].values()))
        self.assertEqual(len(counts), 7)
        regions = np.repeat(np.arange(len(counts)), counts)
        for label in (0, 3, 4, 5, 6):
            shared = (regions[f] == 2).any(1) & (regions[f] == label).any(1)
            self.assertTrue(shared.any())
        edges = np.sort(np.stack((f, f[:, [1, 2, 0]]), axis=2).reshape(-1, 2), axis=1)
        self.assertTrue(np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2))
