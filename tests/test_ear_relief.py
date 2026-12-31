from copy import deepcopy
from unittest import TestCase

import numpy as np
from PIL import Image

import clay_relief as clay
import drawing_plan
import ear_relief as relief
import sheet_landmarks as marks


class Cartilage(TestCase):
    def setUp(self):
        self.row = dict(part="耳廓", view="正侧", side=1, h=570., rim=[103, 61], fork=[90, 85],
                        concha=[103, 105], tragus=[130, 133], inner_only=True, ear_track=dict(ramp=8))
        self.op = dict(part="耳廓", op="曲面", amount=.8, views=["斜侧", "正侧"],
                       detail="塑出对耳轮上下两脚的分叉及三角窝，明确耳甲前缘耳屏和对耳屏之间的切迹。")
        self.edit = dict(operations=[self.op], landmarks=[self.row], cartilage_sections=1,
                         cartilage_fit=2, initial_contact=True, reconstruction="fit")
        y, x = np.mgrid[:200, :216]
        v = (y-85)/570-.03+.32*(x-90)/570
        z = 205+11*np.exp(-(v/.008)**2)-40*np.exp(-((v-.018)/.013)**2)
        self.base = np.repeat(z[:, :, None].round().astype("uint8"), 3, axis=2)
        self.pin = np.zeros_like(v)

    def test_ramp_broad_ridge_and_disconnected_peaks_have_no_continuous_fork(self):
        angles = np.arange(-40, 126, 2)
        a, b = [15*np.exp(-((angles-centre)/12)**2) for centre in (6, 72)]
        for single in (a, b, angles*.5):
            self.assertEqual(relief._track([single]*6, angles)["count"], 0)
        self.assertEqual(relief._track([a+b]*6, angles)["count"], 6)
        self.assertEqual(relief._track([a+b]*3+[a]+[a+b]*2, angles)["count"], 3)
        self.assertLess(relief._track([a+b]*3+[a+np.roll(b, 10)]*3, angles)["count"], 4)

    def test_pinned_pixels_reproduce_bound_trace_and_camera_scale(self):
        results = []
        for h in (570, 590.464):
            out = self.base.copy()
            metrics = clay.fit(self.base, out, dict(head=h), self.edit, [], self.pin)
            results.append(out)
            self.assertTrue(relief.verified(metrics, "正侧"))
            self.assertFalse(relief.verified(metrics, "斜侧"))
            self.assertTrue(relief.reproduce(Image.fromarray(self.base), Image.fromarray(out),
                                             self.edit, metrics, "正侧"))
        np.testing.assert_array_equal(*results)
        np.testing.assert_array_equal(out[:62], self.base[:62])
        self.assertNotIn("concha_offset", self.row)
        forged = deepcopy(metrics)
        forged[0]["trace"][0][-1] += .1
        self.assertFalse(relief.reproduce(Image.fromarray(self.base), Image.fromarray(out),
                                          self.edit, forged, "正侧"))
        forged[0]["lip_after"][1][1] = True
        self.assertFalse(relief.verified(forged, "正侧"))
        with self.assertRaises(ValueError):
            drawing_plan.verify(dict(ear_preview=metrics[:1]), {}, dict(shape_metrics=forged))

    def test_ambiguous_lip_is_a_local_failure_before_drawing(self):
        blank = Image.fromarray(self.base*0+190)
        with self.assertRaises(marks.LocalConflict) as exc:
            relief.preview(blank, self.edit, dict(head=570), self.pin)
        self.assertEqual(exc.exception.part, "耳廓")
        self.assertEqual(exc.exception.view, "正侧")
        for detail in ("只平顺上耳轮", "保留分叉，只改耳屏", "保留对耳轮，修复耳甲"):
            self.assertFalse(relief.requested(self.row, detail))

    def test_actual_notch_or_lip_regression_blocks_inheritance(self):
        lip = [[.022, False]]*5
        self.assertTrue(relief._retained(lip, lip))
        self.assertFalse(relief._retained(lip, lip[:4]+[[.022, True]]))
        self.assertFalse(relief._retained(lip, [None]*2+lip[2:]))
        self.assertFalse(relief._retained(lip, [[.04, False]]*5))

    def test_merged_outer_shoulder_is_recovered_without_changing_the_arc_test(self):
        y,x=np.indices(self.pin.shape)
        ramp=-37*np.tanh((x-94)/8)*np.exp(-((y-86)/16)**2)
        base=np.rint(self.base+ramp[...,None]).clip(0,255).astype("uint8")
        frame=dict(head=570)
        with self.assertRaisesRegex(ValueError,"分叉未连续"):
            clay.fit(base,base.copy(),frame,self.edit,[],self.pin)
        edit=dict(self.edit,cartilage_sections=2)
        out=base.copy()
        metrics=clay.fit(base,out,frame,edit,[],self.pin)
        details=next(m for m in metrics if m["feature"]=="上脚外侧起伏")
        self.assertLess(details["initial_sections"],4)
        self.assertGreater(details["after"],details["proposed"])
        self.assertEqual(details["final_sections"],metrics[0]["after"])
        self.assertTrue(relief.reproduce(Image.fromarray(base),Image.fromarray(out),edit,metrics,"正侧"))
        self.assertNotIn("shoulder_check",self.row)
        self.assertIsNone(relief._shoulder_sections(np.zeros_like(self.pin),self.row))

    def test_visibility_path_must_be_anchored_unbroken_and_reproducible(self):
        base=self.base.copy()
        base[:,106:]=205
        edit=dict(self.edit,cartilage_sections=2)
        out=base.copy()
        metrics=clay.fit(base,out,dict(head=570),edit,[],self.pin)
        self.assertTrue(relief.reproduce(Image.fromarray(base),Image.fromarray(out),edit,metrics,"正侧"))
        path=metrics[0]["lip_path"]
        self.assertGreaterEqual(len(path["columns"]),10)
        self.assertIn(.021,path["columns"])
        for key,value in (("original",None),("revised",[.05,False]),("columns",.021),
                          ("revised",[.02,True])):
            broken=deepcopy(metrics)
            broken[0]["lip_path"][key][1]=value
            self.assertFalse(relief.verified(broken,"正侧"))
        base[:,104:]=205
        with self.assertRaisesRegex(ValueError,"过短|断开"):
            clay.fit(base,base.copy(),dict(head=570),edit,[],self.pin)

    def test_recover_only_the_bound_ear_and_leave_other_work_intact(self):
        base=self.base.copy()
        base[:,108:]=205
        frame=dict(head=570)
        edit=dict(self.edit,cartilage_sections=2)
        original=Image.fromarray(base)
        edit["ear_preview"]=relief.preview(original,edit,frame,self.pin)
        preview=base.copy()
        clay.fit(base,preview,frame,edit,[],self.pin)
        for offset in (-10,10):
            out=base.copy()
            out[70:120,72:140]=np.roll(base,offset,axis=0)[70:120,72:140]
            out[:3]=142
            metrics=clay.fit(base,out,frame,edit,[],self.pin)
            self.assertTrue(any(m["feature"]=="耳内曲面恢复" for m in metrics))
            self.assertTrue(relief.preserves_preview(edit["ear_preview"],metrics,"正侧"))
            self.assertTrue(relief.reproduce(original,Image.fromarray(out),edit,metrics,"正侧"))
            np.testing.assert_array_equal(out[:3],142)
            drawing_plan.verify(edit,{},dict(shape_metrics=metrics))
            shortened=deepcopy(metrics)
            shortened[0]["trace"].pop()
            shortened[0]["after"]-=1
            self.assertTrue(relief.verified(shortened,"正侧"))
            with self.assertRaisesRegex(ValueError,"预检"):
                drawing_plan.verify(edit,{},dict(shape_metrics=shortened))

    def test_recovery_rejects_conflicting_areas_and_tampered_receipts(self):
        frame=dict(head=570)
        edit=dict(self.edit,cartilage_sections=2)
        original=Image.fromarray(self.base)
        edit["ear_preview"]=relief.preview(original,edit,frame,self.pin)
        box,weight=marks.envelope(self.row,original.size)
        args=(self.base,self.base.copy(),frame,edit)
        with self.assertRaisesRegex(ValueError,"重叠"):
            relief.recover_preview(*args,[(2,"颧颊",box,weight)],self.pin,self.row,box)
        edit["ear_preview"][0]["trace"][0][4]+=.25
        with self.assertRaisesRegex(ValueError,"重现"):
            relief.recover_preview(*args,[],self.pin,self.row,box)
