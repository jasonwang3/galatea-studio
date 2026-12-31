import unittest
import numpy as np

import static_joint as joint
import face_shape


class Guards(unittest.TestCase):
    def test_oblique_jaw_tangency_keeps_front_and_profile(self):
        t=np.linspace(0,1,181)
        phi=np.linspace(-np.pi,np.pi,140,endpoint=False)
        ring=np.column_stack((.34*np.sin(phi),.41*np.cos(phi)))
        p=np.broadcast_to(ring,(len(t),*ring.shape)).copy()
        base=joint.outline(t,p)
        target=base.copy()
        target[1,5:]+=[.001,.001,.003,.004,.004,.004,.004,.006]
        guard={"40":dict(mean_abs=.0025,max_abs=.0055)}
        result,proof=joint.oblique_jaw(t,p,target,guard)
        final=joint.outline(t,result)
        self.assertTrue(np.all(np.array(proof["after"])<=proof["limits"]))
        np.testing.assert_allclose(final[[0,2]],base[[0,2]],atol=1e-10)
        np.testing.assert_array_equal(result[t<.817],p[t<.817])
        np.testing.assert_array_equal(result[:,:,1],p[:,:,1])
        for limits in (None,{"40":dict(mean_abs=0,max_abs=0)},
                       {"40":dict(mean_abs=.01,max_abs=.01)}):
            self.assertIs(joint.oblique_jaw(t,p,target,limits)[0],p)
        self.assertIs(joint.oblique_jaw(t,p,2*base-target,guard)[0],p)

    def test_previous_shape_cannot_relax_original_limit(self):
        baseline = {"90": {"mean_abs": 0.005, "max_abs": 0.01}}
        candidate = {"90": {"mean_abs": 0.003, "max_abs": 0.011}}
        a = {"face_shape": {"approved": True}, "projection": {"face_shape": candidate}}
        self.assertEqual(
            joint.protected_limits(baseline, [a]),
            {"90": {"mean_abs": 0.003, "max_abs": 0.01}},
        )
        self.assertEqual(baseline["90"]["mean_abs"], 0.005)
        a["face_shape"]["approved"] = False
        self.assertEqual(joint.protected_limits(baseline, [a]), baseline)

    def test_partial_reversal_never_invents_edit(self):
        prior = [{"fit": {"lip_pad": 0.91}}]
        self.assertEqual(
            joint.revert_group(
                prior, {"lip_pad": 1.1, "ala": 0.97, "arch": 1.07}, {"lip_pad", "ala"}
            ),
            {"lip_pad": 0.91, "arch": 1.07},
        )
        self.assertIsNone(joint.revert_group(prior, {"lip_pad": 1.1}, {"lip_pad"}))
        self.assertIsNone(joint.revert_group([], {"lip_pad": 1.1}, {"lip_pad"}))

    def test_joint_solver(self):
        t = np.linspace(0, 1, 181)
        phi = np.linspace(-np.pi, np.pi, 141)
        p = np.array(
            [
                np.column_stack(
                    (
                        0.34 * np.sin(phi),
                        (0.406 + 0.004 * np.exp(-(((a - 0.82) / 0.012) ** 2)))
                        * np.cos(phi),
                    )
                )
                for a in t
            ]
        )
        rows = [(y, list(map(tuple, row))) for y, row in zip(t, p)]
        ref = face_shape.sample(rows)
        ref[2, 6] -= 0.007
        proof = joint.solve(rows, ref, {})
        result = np.asarray([a[1] for a in rows])
        self.assertTrue(np.array_equal(p[t <= 0.64], result[t <= 0.64]))
        self.assertTrue(np.array_equal(p[t > 0.93], result[t > 0.93]))
        self.assertTrue(
            np.all(np.asarray(proof["before"]) >= np.asarray(proof["after"]) - 1e-8)
        )
        self.assertLess(proof["after"][2][1], proof["before"][2][1])
        self.assertLessEqual(proof["mouth"][1], proof["mouth"][0])
        self.assertLessEqual(proof["lateral"][1], proof["lateral"][0])


class TriangulatedLashes(unittest.TestCase):
    def test_paired_wings_only(self):
        from types import SimpleNamespace as NS
        import face_fit
        pixels = np.full((500, 1100, 3), 255, dtype=np.uint8)
        guide = NS(static_detail=True, arc_fit=True, hs=1, chin=1, head=pixels,
                   core_target=dict(spacing=.32, iris_w=.09, eye_y=.60),
                   faces=[NS(cx=x, top=0, height=500) for x in (250, 800)])
        for cx, sign, start in [(250, 1, 139), (250, -1, 139), (800, 1, 205)]:
            for i in range(14):
                y = 282 - i//2
                pixels[y:y+14-i, cx + sign*(start+i)] = 0
        span, depth, y = face_fit.lash_support(guide)
        self.assertTrue(1.3 < span < 1.6 and .28 < depth < .34 and .54 < y < .56)
        guide.arc_fit = False
        self.assertIsNone(face_fit.lash_support(guide))
        guide.arc_fit = True
        pixels[:, :250] = 255
        self.assertIsNone(face_fit.lash_support(guide))

    def test_only_confirmed_cutoff_enables_support(self):
        from static_review import wing_evidence
        ruling = dict(status="证据不足", evidence="远眼睫尖弱于定稿", prediction="恢复尖梢")
        row = dict(evidence_log=dict(rulings={"eyes/eyes": ruling}))
        self.assertFalse(wing_evidence([row]))
        ruling["status"] = "可复现"
        self.assertTrue(wing_evidence([row]))
        self.assertFalse(wing_evidence([dict(row, reflection={"state": "停止"})]))
        self.assertFalse(wing_evidence([dict(row, research_restart=True)]))


class RegisteredDetail(unittest.TestCase):
    def test_ankle_is_fixed_and_normals_unit_length(self):
        import static_registration as reg
        v=np.array([[-.06,0,-.12],[.06,0,.12],[.03,.10,.02],[.03,.15,.0]],float)
        n=np.tile([.6,0.,.8],(4,1))
        ref=v.copy()
        proof=reg.fit_sole(v,n,[.06,.13],1.7)
        np.testing.assert_allclose(proof["after"],[.06,.13])
        np.testing.assert_array_equal(v[-1],ref[-1])
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.)

    def test_ambiguous_front_has_no_foot_fit(self):
        from static_registration import sole_targets
        from types import SimpleNamespace as NS
        f=NS(runs=lambda q: [(5,45)],cx=23,height=300)
        self.assertIsNone(sole_targets([f,f,f]))

    def test_detached_lips_cannot_be_merged(self):
        import manifold3d as md
        from mesh_repair import fuse_lips
        pieces=[]
        for offset in (0,5,10):
            s=md.Manifold.sphere(1,16).translate((offset,0,0)).to_mesh64()
            pieces.append((s.vert_properties.copy(),s.tri_verts.copy()))
        with self.assertRaisesRegex(ValueError,"无法连续融合"):
            fuse_lips(pieces)

    def test_reproducible_root_ink_only(self):
        from static_review import ear_edge_evidence
        from static_registration import ear_edge
        ruling=dict(status="无法定位",cause="耳根缺少连续的材质描线",prediction="恢复耳轮连续边界")
        a=dict(evidence_log=dict(rulings={"ears/耳根":ruling}))
        self.assertFalse(ear_edge_evidence([a]))
        ruling["status"]="可复现"
        self.assertTrue(ear_edge_evidence([a]))
        self.assertFalse(ear_edge_evidence([dict(a,reflection={"state":"停止"})]))
        ang=np.arange(192)*np.pi/96
        rad=np.repeat([.5,.454,.1],192)
        edge=ear_edge(.5+rad*np.cos(np.tile(ang,3)),.5+rad*np.sin(np.tile(ang,3)),rad>0)
        self.assertGreater(edge[192+96],.95)
        self.assertEqual(edge[192],0)
        self.assertLess(edge[-1],.001)

    def test_lip_recovery_requires_two_sources_of_evidence(self):
        import static_review as sr
        ruling=dict(status="可复现",cause="下唇前凸不足")
        a=dict(round=3,failed=["角色还原度"],geometry={"topology":{"lips":{"shared":499}}},
               evidence_log=dict(rulings={"mouth/唇形":ruling}))
        report=dict(attempts=[a])
        self.assertFalse(sr.confirmed_lip_recovery(report))
        report["geometry_rejections"]=[dict(round=2,reason="口周折痕",initial={"lip_pad":1.15},fit={})]
        self.assertTrue(sr.confirmed_lip_recovery(report))
        ruling["status"]="证据不足"
        self.assertFalse(sr.confirmed_lip_recovery(report))
        ruling["status"]="可复现"
        a["reflection"]={"state":"停止"}
        self.assertFalse(sr.confirmed_lip_recovery(report))

    def test_joint_boundary_preserves_all_prior_views(self):
        from static_registration import regressions
        def proof(**kw):
            return dict(errors=kw,pixel=1/360)
        prior=[dict(projection=dict(joint_errors=p)) for p in
               [proof(jaw90=.002,spacing=.007),proof(jaw90=.004,spacing=.006)]]
        self.assertEqual(regressions(prior,proof(jaw90=.005,spacing=.003)),["jaw90"])
        self.assertEqual(regressions(prior,proof(jaw90=.002)),["spacing"])
        self.assertEqual(regressions(prior,proof(jaw90=.002,spacing=.006)),[])
        self.assertEqual(regressions(prior,None),["jaw90","spacing"])

    def test_shadow_registration_rejects_ink_and_missing_boundary(self):
        from static_registration import jaw_curve
        im=np.full((420,450,3),[255,229,218],np.uint8)
        for u in range(15,155):
            t=round(400*(.82+.49*u/400))
            im[t:,200+u]=[212,181,193]
        c=jaw_curve(im,200,0,400,True)
        self.assertAlmostEqual(np.polyval(c,.26),.82+.49*.26,places=3)
        im[im[:,:,0]==212]=[33,31,42]
        self.assertIsNone(jaw_curve(im,200,0,400,True))

    def test_smile_registration_requires_lip_pigment_on_both_sides(self):
        from static_registration import mouth_trace
        im=np.full((600,640,3),[255,228,218],np.uint8)
        for i in range(-48,49):
            t=519-round(8*(i/48)**2)
            im[508+int(abs(abs(i)-15)*.3):t,320+i]=[254,171,165]
            im[t,320+i]=[110,45,47]
        self.assertAlmostEqual(mouth_trace(im,320,0,600,.16)["peak"],.025,places=3)
        im[:,320:]=[255,228,218]
        self.assertIsNone(mouth_trace(im,320,0,600,.16))

    def test_unconfirmed_pigment_must_not_activate_lip_chart(self):
        from static_registration import side_lip_plan
        v=dict(status="证据不足",cause="唇色与闭唇线未对齐")
        row=dict(evidence_log=dict(rulings={"mouth/唇形":v}),geometry=dict(landmarks=True))
        self.assertIsNone(side_lip_plan(None,None,row))
        v["status"]="可复现"
        row["reflection"]={"state":"停止"}
        self.assertIsNone(side_lip_plan(None,None,row))
