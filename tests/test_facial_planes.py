from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import clay_relief
import facial_planes as fp
import static_joint
from recognition import SheetIssue


class SectionFit(TestCase):
    def test_subnasal_station_is_independent_of_stomion(self):
        y,x=np.mgrid[:510,:1500]
        luma=222-35*np.exp(-.5*((y-394.35)/4)**2)-58*np.exp(-.5*((y-430)/3)**2)
        picture=Image.fromarray(luma.astype("uint8")).convert("RGB")
        frame=dict(head=500,profile_height=500,center=235,side=1024,tops=[0,0,0],mouth=430,lower=.14)
        edge=np.interp(y[:,0],[0,300,379,394,404,425,499],[1300,1350,1420,1413,1392,1392,1350])
        mask=(x<edge[:,None])
        level=fp.lower_face(picture,frame,mask)
        self.assertAlmostEqual(level["front"],.2113,places=3)
        self.assertAlmostEqual(level["lip"],.14)
        self.assertAlmostEqual(level["philtrum"],.0713,places=3)
        self.assertLess(abs(level["profile"]-.188),.01)
        moved=fp.lower_face(picture,dict(frame,mouth=433,lower=.134),mask)
        self.assertEqual(level["base_row"],moved["base_row"])
        self.assertNotEqual(level["philtrum"],moved["philtrum"])
        for im,msk in [(picture,x<1360),(Image.new("RGB",picture.size,"white"),mask)]:
            with self.assertRaises(SheetIssue):
                fp.lower_face(im,frame,msk)

    def test_no_cumulative_drift(self):
        locked=dict(base_row=140.,return_row=132)
        edit=dict(geometry_lock=dict(sha256="first"),subnasal_lock=dict(anchor="first",lower=locked))
        fp.check_lower(edit,dict(locked,base_row=140.97))
        with self.assertRaises(SheetIssue):
            fp.check_lower(edit,dict(locked,base_row=141.4))
        with self.assertRaises(SheetIssue):
            fp.check_lower(edit,dict(locked,return_row=134))
        self.assertEqual(locked["base_row"],140.)
        edit["geometry_lock"]["sha256"]="other"
        with self.assertRaises(SheetIssue):
            fp.check_lower(edit,locked)

    def test_plane_semantics(self):
        text="明确颧峰转向耳前的曲面方向，使圆润连续的颊面形成自然的骨面层次"
        self.assertTrue(clay_relief._plane_requested(text,directional=True))
        self.assertFalse(clay_relief._plane_requested(text))
        for clause in ("柔化颧颊，减弱转折","使颧部更加圆润","降低颧峰"):
            self.assertFalse(clay_relief._plane_requested(clause,directional=True))

    def test_volume_requires_camera_agreement(self):
        part="颧颊"
        def sample(a,b,c,d):
            return {k:{part:[v]*3} for k,v in zip(("正面左","正面右","斜侧","正侧"),(a,b,c,d))}
        ref=sample(13,13,13,13)
        self.assertIsNone(fp.solve(ref,sample(0,0,14,14),part))
        self.assertIsNone(fp.solve(ref,sample(9,15,14,8),part))
        chosen=fp.solve(ref,sample(12,9,8,8),part)
        self.assertEqual(chosen["sites"],["斜侧","正侧"])
        self.assertLess(chosen["amount"],1.)
        self.assertIsNone(fp.solve(ref,ref,part))

    def test_authority_is_per_character(self):
        angular=dict(face_shape="defined",bone="angular")
        self.assertTrue(fp.authorized(dict(age=27,traits=angular)))
        self.assertFalse(fp.authorized(dict(age=18,traits=angular)))
        self.assertFalse(fp.authorized(dict(age=27,traits=dict(angular,face_shape="round"))))
        self.assertNotIn("下颌支",fp.artist_note({},{}))
        self.assertIn("缺测",fp.review_note({},{}))

    def test_profile_operation_is_clipped_and_does_not_amplify_good_contrast(self):
        frame=dict(head=500,cuts=[170,610,1110],tops=[5]*3)
        y,x=np.mgrid[310:455,1134:1274]
        src=np.round(175+(x-1140)*.1+(y-310)*.3).astype("uint8")
        patch=np.stack([src]*3,axis=2)
        before=patch.copy()
        lock=(x<1180)|(y<340)
        op=dict(part="颧颊",amount=.8)
        receipt=fp.repair(patch,frame,(1134,310,1274,455),(~lock).astype(float),op,2,
                          dict(before={"正侧":{"颧颊":[3,2,1]}},modes={}))
        self.assertEqual(receipt["normal_gain"],0.)
        self.assertGreater(receipt["changed"],10)
        np.testing.assert_array_equal(patch[lock],before[lock])
        self.assertGreaterEqual(patch.min(),before.min())
        self.assertLessEqual(patch.max(),before.max())


class MeshFit(TestCase):
    def setUp(self):
        self.t=np.linspace(0,1,141)
        phi=np.linspace(-np.pi,np.pi,112,endpoint=False)
        ring=np.column_stack((.33*np.sin(phi),.395*np.cos(phi)))
        self.p=np.broadcast_to(ring,(len(self.t),*ring.shape)).copy()

    def test_no_single_camera_and_no_flat_field(self):
        target={"正面左":{"颧颊":[5,12,10]},"正面右":{"颧颊":[5,12,10]}}
        for data in (target,{k:{"颧颊":[0]*3} for k in fp.VIEWS}):
            q,s=static_joint._volume_fit(self.t,self.p,data)
            self.assertIs(q,self.p)
            self.assertIn("deferred",s)

    def test_volume_modes_pin_silhouettes_eyes_and_mouth(self):
        baseline=static_joint.outline(self.t,self.p)
        x=self.p[:,:,0]
        keep=(abs(x)<.124)|(self.t[:,None]<.697)|(self.t[:,None]>.925)
        for delta in static_joint._volume_modes(self.t,self.p):
            q=self.p+delta
            np.testing.assert_array_equal(q[keep],self.p[keep])
            np.testing.assert_array_equal(static_joint.outline(self.t,q),baseline)
            self.assertTrue(static_joint._preserves_rings(self.p,q))
        self.assertFalse(static_joint._preserves_rings(self.p,self.p[:,::-1]))

    def test_local_join_preserves_temple_mouth_and_silhouette(self):
        q,t=self.p.copy(),self.t
        x,z=q.transpose(2,0,1)
        z-=.0055*np.exp(-((t[:,None]-.72)/.009)**2-((abs(x)-.18)/.046)**2)*(z>0)
        baseline=static_joint.bends(t,q,False)
        self.assertGreater(baseline,18.)
        r=q+.7*static_joint._lower_lid_join(t,q)
        self.assertLess(static_joint.bends(t,r,False),baseline)
        self.assertTrue(static_joint._preserves_rings(q,r))
        lock=(t[:,None]<=.697)|(t[:,None]>=.809)|(abs(x)<.116)
        np.testing.assert_array_equal(r[lock],q[lock])
        np.testing.assert_array_equal(static_joint.outline(t,q),static_joint.outline(t,r))

    def test_nonlinear_recheck_reverts_a_fold(self):
        base=static_joint._projected(self.t,self.p)
        data={k:{"颧颊":[4,6,5],"下颌角":[4,6,5]} for k in base}
        with patch.object(static_joint,"_preserves_rings",return_value=False):
            q,s=static_joint._volume_fit(self.t,self.p,data)
        self.assertIs(q,self.p)
        self.assertIn("deferred",s)


class RawMeshReturn(TestCase):
    def test_raw_crease_precedes_export_only_checks(self):
        from contextlib import ExitStack
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        import static_detail as detail
        import static_registration as reg
        import face_shape
        import model_flow as flow
        with TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp)
            guide=SimpleNamespace(toon=True,face_outline=[1],views=[])
            stack.enter_context(patch.object(face_shape,"joint_size",return_value={"joint":1}))
            stack.enter_context(patch.object(reg,"profile_chart",return_value=None))
            stack.enter_context(patch.object(reg,"sole_targets",return_value=[.06,.13]))
            clay=dict(cheek_bend_deg=18.09,mouth_bend_deg=6.)
            stack.enter_context(patch.object(flow,"sculpt",return_value=(root/"mesh.glb","",dict(clay=clay))))
            stack.enter_context(patch.object(flow,"geometry_reviewer",return_value=dict(geometry=clay)))
            stack.enter_context(patch.object(flow,"shape_reviewer",return_value={}))
            with self.assertRaisesRegex(detail.LocalReject,"眼窝至面颊横向折痕"):
                detail.generate(root/"one",guide,{},True)
            clay["cheek_bend_deg"]=17.
            with self.assertRaisesRegex(ValueError,"双足比例校验不完整"):
                detail.generate(root/"two",guide,{},True)
