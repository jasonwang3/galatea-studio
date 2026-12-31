import unittest
from PIL import Image
import numpy as np

from recognition import SheetIssue
import sheet_landmarks as lm
import drawing_plan as dp
import chin_fit


class Landmarks(unittest.TestCase):
    def setUp(self):
        self.eye=dict(part="眼睑",view="正面",side=1,h=500.,tip=[70,70],meeting=[95,82])
        self.field=(0,"眼睑",(80,60,180,150),np.ones((90,100)))
        self.other=(0,"眼睑",(280,65,380,155),np.ones((90,100)))
        self.ear=dict(part="耳廓",view="正侧",side=1,h=500.,rim=[260,121],
                      fork=[250,138],concha=[274,160],tragus=[296,192])
        self.size=(410,330)
        self.pin=np.zeros(self.size[::-1])

    def test_adaptive_window_and_full_support_after_pinning(self):
        fields=[self.field,self.other]
        with self.assertRaises(SheetIssue):lm.coverage([self.eye],fields,self.pin)
        extended=lm.support(fields,[self.eye],self.size)
        self.assertIs(extended[1],self.other)
        self.assertTrue(all(z["minimum"]>.5 for z in lm.coverage([self.eye],extended,self.pin)))
        self.pin[70,71]=.55
        with self.assertRaises(SheetIssue):lm.coverage([self.eye],extended,self.pin)

    def test_local_feather_fits_samples_without_unlocking_rim(self):
        h=581.69
        eye=dict(self.eye,h=h)
        edit=dict(landmarks=[eye])
        fields=lm.support([self.field],[eye],self.size)
        distance=np.tile(np.arange(self.size[0])-49,(self.size[1],1))
        distance[77]-=1
        before=chin_fit._edge_pin(distance,0,0,h,{})
        with self.assertRaisesRegex(SheetIssue,r"288/289.*\(62, 77\)"):
            lm.coverage([eye],fields,before)
        after=chin_fit._edge_pin(distance,0,0,h,edit)
        self.assertEqual(len(lm.coverage([eye],fields,after)),2)
        self.assertTrue(np.all(after[distance<=.009*h]==1))
        self.assertTrue(np.array_equal(before[:30],after[:30]))
        self.assertTrue(np.array_equal(before,chin_fit._edge_pin(distance,0,1,h,edit)))
        with self.assertRaises(SheetIssue):
            lm.coverage([eye],fields,chin_fit._edge_pin(distance-7,0,0,h,edit))

    def test_each_ear_landmark_needs_real_changes(self):
        fields=lm.support([(2,"耳廓",(248,145,325,259),np.ones((114,77)))],[self.ear],self.size)
        points=lm.coverage([self.ear],fields,self.pin)
        self.assertEqual([p["point"] for p in points],["fork","concha","tragus"])
        base=np.zeros((*self.pin.shape,3),np.uint8)
        out=base.copy()
        out[145:225]=10
        with self.assertRaisesRegex(SheetIssue,"fork"):
            lm.evidence({"site_checks":points},base,out)
        out[110:145]=10
        self.assertEqual(len(lm.evidence({"site_checks":points},base,out)),3)

    def test_low_evidence_and_missing_view_stop(self):
        for part in ("眼睑","耳廓"):
            with self.assertRaises(SheetIssue):
                lm.locate(Image.new("RGB",(1200,500),"white"),
                          [(230,12,400),(600,12,400),(930,12,400)],[dict(part=part,views=["正面"])])
        with self.assertRaises(SheetIssue):
            lm.support([self.field],[dict(self.eye,view="斜侧")],self.size)
        op=dict(part="眼睑",op="曲面",amount=.8,views=["正面"],detail="修正悬挑")
        with self.assertRaisesRegex(ValueError,"视角"):
            dp.bind({},dict(blind={"surface_issues":["正面和斜侧上睑外端悬挑"]}),{},
                    dict(ops=[op],locks=[]))

    def test_gradient_tracks_tip_and_lower_lid_separation_under_translation(self):
        for offset in (0,15):
            a=np.full((360,500),220.)
            for x in range(125+offset,214+offset):
                a[165:168,x]=80
                if x>=145+offset:a[179:182,x]=80
            m=lm._eye(a,(220,0,300),0,1)
            self.assertLessEqual(abs(m["tip"][0]-125-offset),1)
            self.assertLessEqual(abs(m["meeting"][0]-145-offset),3)

    def test_explicit_retraction_cannot_extend_into_aperture(self):
        out=np.full((330,410,3),225,np.uint8)
        out[68:73,66:120]=130
        orig=out.copy()
        op=dict(part="眼睑",detail="保留上睑",amount=.9)
        plan=dict(landmarks=[dict(self.eye,meeting=[95,70])],operations=[op])
        lm.retract_overhang(out,plan)
        self.assertTrue(np.array_equal(out,orig))
        op["detail"]="收回悬挑"
        lm.retract_overhang(out,plan)
        self.assertTrue(np.array_equal(out[:,95:],orig[:,95:]))
        self.assertTrue((out[:,70:90]!=orig[:,70:90]).any())
