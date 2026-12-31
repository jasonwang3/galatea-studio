from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from PIL import Image
import numpy as np

import brow_profile as mesh
import brow_relief as clay
import cranial_fit
from recognition import SheetIssue


def measured(depth=.023, contrast=33):
    return dict(profile=dict(depth=depth,peak=.48,root=.61,x=513),
                arcs={k:dict(slope=.51 if i else -.51, white=222,contrast=contrast,
                             span=[.107,.20],intercept=.45 if i else .59)
                      for k,(i,_) in clay.SITES.items()})


def loft():
    a = np.linspace(0,2*np.pi,128,endpoint=False)
    return [(y,list(zip(.31*np.sin(a),(.42-.004*np.exp(-((y-.61)/.032)**2)+.009*np.exp(-((y-.44)/.07)**2))*np.cos(a))))
            for y in np.linspace(0,1,144)]


def ref():
    return {k:dict(root=.61,curve=(.022-.4*(mesh.LEVELS-.44)**2).tolist()) for k in ("clay","color")}


class ClayBrow(TestCase):
    def test_version_and_character_authority(self):
        spec=dict(age=27,traits=dict(bone="angular",face_shape="defined"))
        job=dict(spec=spec,head_registration=3,brow_registration=1)
        self.assertTrue(clay.enabled(job))
        for change in (dict(brow_registration=None),dict(head_registration=2),
                       dict(brief="保留五官，强调轮廓"),dict(brief="眉弓平缓"),
                       dict(brief="锁定眉眼位置"),dict(spec=dict(spec,age=22)),
                       dict(spec=dict(spec,traits=dict(bone="soft",face_shape="defined")))):
            self.assertFalse(clay.enabled(dict(job,**change)))

    def test_profile_requires_two_turns_and_survives_resolution(self):
        estimates=[]
        for n in (138,515):
            y,x=np.mgrid[:n,:n]/n
            edge=.82+.014*np.exp(-((y-.49)/.055)**2)-.009*np.exp(-((y-.62)/.036)**2)
            mask=x<=edge
            value=220-46*np.clip(.5+n*(edge-x),0,1)
            im=Image.fromarray(value.astype("uint8")).convert("RGB")
            f=dict(profile_height=n,tops=(0,0,0),side=8)
            d=clay._profile(im,f,mask)["depth"]
            self.assertLess(abs(d-.023),.0015)
            estimates.append(d)
            with self.assertRaises(SheetIssue):
                clay._profile(im,f,x<=.82)
            with self.assertRaises(SheetIssue):
                clay._profile(Image.new("RGB",im.size,"white"),f,mask)
        self.assertLess(abs(estimates[0]-estimates[1]),.001)

    def test_camera_vetoes_and_no_stacking(self):
        a,b=measured(),measured(.013,26)
        self.assertTrue(.001<clay.solve(a,b,139)<.0065)
        for site in clay.SITES:
            for change in (dict(white=184),dict(slope=0),dict(contrast=34)):
                conflict=deepcopy(b)
                conflict["arcs"][site].update(change)
                with self.assertRaises(SheetIssue):
                    clay.solve(a,conflict,139)
        for value in (.027,.021,.003):
            with self.assertRaises(SheetIssue):
                clay.solve(a,measured(value,26),139)
        with self.assertRaises(SheetIssue):
            clay._check(a,b,measured(.020,25))

    def test_lid_protection_covers_the_interior_not_only_the_endpoint(self):
        im=Image.new("RGB",(360,200),"white")
        changed=im.copy()
        changed.putpixel((122,80),(218,218,218))
        f=dict(head=160,cuts=[120,220,320],tops=[0]*3)
        path=[[x,80] for x in range(106,140)]
        row=dict(tip=path[0],meeting=path[2],upper_arc=path)
        with patch("sheet_landmarks._eye",return_value=row):
            clay.protect_lids(im,im,f)
            with self.assertRaisesRegex(SheetIssue,"上睑保护"):
                clay.protect_lids(im,changed,f)

    def test_director_gets_measurement_without_age_prediction(self):
        batch=dict(heights=[136,560],levels=[.81],body={},head={},
                   anatomy=[dict(brow=measured()),dict(brow=measured(.014,26))])
        for key in ("head","body"):
            batch[key].update(base=.21,jaw=[],opening=.06,projection=.13)
        note=cranial_fit.comparison(batch,2)
        for cue in ("2.30%","1.40%","不推算年龄","否决"):
            self.assertIn(cue,note)


class MeshBrow(TestCase):
    def test_same_height_anchors_do_not_jump_between_local_minima(self):
        t=np.linspace(0,1,301)
        a=.42-.01*np.exp(-((t-.61)/.025)**2)
        b=a-.02*np.exp(-((t-.55)/.006)**2)
        first,second=(mesh._mesh(t,z,ref()) for z in (a,b))
        self.assertEqual(first,second)
        self.assertEqual(second["root"],.61)

    def test_projection_moves_only_anterior_depth_without_tradeoffs(self):
        sections=loft()
        p=np.array([r for _,r in sections])
        receipt=mesh.fit(sections,ref(),{})
        self.assertIn("after",receipt)
        self.assertTrue(mesh._improves(ref(),receipt["before"],receipt["after"]))
        q=np.array([r for _,r in sections])
        np.testing.assert_array_equal(q[:,:,0],p[:,:,0])
        fixed=(abs(p[:,:,0])>=.181)|(p[:,:,1]<=.1)
        fixed|=np.asarray([y<.277 or y>.546 for y,_ in sections])[:,None]
        np.testing.assert_array_equal(p[fixed],q[fixed])
        for angle in (-40,40):
            axis=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
            np.testing.assert_array_equal((q@axis).max(1),(p@axis).max(1))
        self.assertGreater(np.max(q-p),.002)
        self.assertLessEqual(np.max(q-p),.009001)

    def test_disagreement_or_bad_placement_leaves_entire_loft_untouched(self):
        for changes in (dict(curve=[0.]*8),dict(root=.45)):
            source=ref()
            source["clay"].update(changes)
            rows=loft()
            backup=deepcopy(rows)
            self.assertIn("deferred", mesh.fit(rows,source,{}))
            self.assertEqual(rows,backup)

    def test_lid_interpolation_protects_both_adjacent_loft_rings(self):
        sections=loft()
        original=deepcopy(sections)
        limit=.507
        first=np.searchsorted([y for y,_ in sections],limit)-1
        proof=mesh.fit(sections,ref(),{},upper_limit=limit)
        self.assertIn("after",proof)
        self.assertLess(proof["protected_from"],limit)
        self.assertEqual(original[first:],sections[first:])
        self.assertNotEqual(original[:first],sections[:first])
        self.assertIn("deferred",mesh.fit(loft(),ref(),{},upper_limit=.43))

    def test_verify_exported_vertices_and_reject_unapplied_solve(self):
        sections=loft()
        before=deepcopy(sections)
        proof=mesh.fit(sections,ref(),{})
        def read(rows):
            with patch("mesh_audit.sections",return_value={"Face":{-y:r for y,r in rows}}):
                return mesh.inspect("virtual.glb",ref(),proof)
        self.assertEqual(read(sections)["mesh"],proof["after"])
        with self.assertRaisesRegex(SheetIssue,"导出眉弓"):
            read(before)

    def test_occluded_nasion_has_no_fallback(self):
        class View:
            height=450
            def runs(self,t):
                return [(5,400 if .53<t<.55 else 330)]
        self.assertIsNone(mesh.reference(View(),.7,View(),.7))

    def test_joint_guard_tracks_both_sources_and_keeps_existing_metrics(self):
        import static_registration
        first=dict(joint_errors=dict(errors={"mouth":.017},pixel=.0025),
                   brow_profile=dict(errors=dict(clay=.004,color=.008)))
        mesh.protect(first,900)
        previous=[dict(projection=first)]
        worse=deepcopy(first)
        worse["brow_profile"]["errors"].update(color=.005,clay=.007)
        mesh.protect(worse,900)
        self.assertEqual(worse["joint_errors"]["errors"]["mouth"],.017)
        self.assertEqual(static_registration.regressions(previous,worse["joint_errors"]),["眉弓白模"])
        self.assertCountEqual(static_registration.regressions(previous,None),["眉弓白模","眉弓彩稿","mouth"])
        empty=dict(brow_profile=worse["brow_profile"])
        mesh.protect(empty,900)
        self.assertAlmostEqual(empty["joint_errors"]["pixel"],1/(.395*900))
