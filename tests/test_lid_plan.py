from unittest import TestCase

import numpy as np

import drawing_plan as dp
import sheet_landmarks as lm
from recognition import SheetIssue


class LidPlan(TestCase):
    def setUp(self):
        path=[[x,60+round(.42*(x-80)+.008*(x-80)**2)] for x in range(80,105)]
        self.eye=dict(part="眼睑",view="正面",side=1,h=570.,tip=path[0],meeting=path[-1],
                      rim_path=path,shadow_path=[[x,y+4] for x,y in path],outer_only=True)
        self.pin=np.zeros((180,220))
        self.pin[:,:76]=1
        self.fields=lm.support([(0,"眼睑",(65,48,121,92),np.ones((44,56)))],[self.eye],(220,180))

    def checks(self):
        return lm.coverage([self.eye],self.fields,self.pin)

    def test_follow_real_edge_without_shrinking_or_moving_tip(self):
        points=self.checks()
        self.assertEqual(points,self.checks())
        self.assertLess(points[0]["square_supported"],289)
        combined=np.zeros_like(self.pin,dtype=bool)
        for p in points:
            a,b,c,d=p["box"]
            patch=lm._unpack(p["runs"],p["box"])
            self.assertEqual(p["pixels"],patch.sum())
            self.assertGreaterEqual(patch.sum(),289)
            self.assertTrue(patch[p["xy"][1]-b,p["xy"][0]-a])
            self.assertTrue(p["minimum"]>.5)
            combined[b:d,a:c]|=patch
        self.assertFalse(combined[self.pin==1].any())
        for x,y in self.eye["rim_path"]:
            self.assertTrue(combined[y:y+5,x].all())

    def test_no_sampling_around_pinned_endpoint(self):
        self.pin[60,79]=.5
        with self.assertRaises(lm.LidConflict):
            self.checks()

    def test_dark_wedge_cannot_be_skipped(self):
        x,y=self.eye["shadow_path"][13]
        self.pin[y,x]=1
        with self.assertRaisesRegex(lm.LidConflict,"暗缝"):
            self.checks()

    def test_invalid_trajectory_stops_without_replan(self):
        self.eye["rim_path"].pop(5)
        self.eye["shadow_path"].pop(5)
        with self.assertRaises(SheetIssue) as err:
            self.checks()
        self.assertNotIsInstance(err.exception,lm.LidConflict)

    def test_postcheck_ignores_exterior_changes(self):
        checks=self.checks()
        base=np.full((*self.pin.shape,3),120,np.uint8)
        out=base.copy()
        out[:,:76]=240
        with self.assertRaises(SheetIssue):
            lm.evidence(dict(site_checks=checks),base,out)
        for x,y in self.eye["rim_path"]:
            out[y:y+4,x]+=3
        self.assertEqual(len(lm.evidence(dict(site_checks=checks),base,out)),2)
        checks[0]["runs"].pop()
        with self.assertRaises(SheetIssue):
            lm.evidence(dict(site_checks=checks),base,out)

    def test_replan_requires_independent_verified_action(self):
        eye=dict(part="眼睑",op="曲面",detail="收回悬挑",amount=.8,views=["正面"])
        jaw=dict(part="下颌角",op="转角",detail="明确耳下转折",amount=.5,views=["正面","斜侧"])
        event=dict(hash="a",note="下颌角过圆",arbitration=dict(decision="resolve",ops=[eye,jaw]))
        job=dict(target="head",mode="full",i=0,drawing_limit=4,body_identity="b",events=[event])
        edit=dict(sha256="a",landmarks=[self.eye],operations=[eye,jaw],whole=True)
        error=lm.LidConflict(self.eye,"tip","保护冲突")
        for invalid in [dict(edit,operations=[eye]),dict(edit,review_sites=[dict(owner="眼睑")]),
                        dict(edit,sha256="other"),dict(edit,switch_basis=[{}])]:
            with self.assertRaises(ValueError):
                dp._hold_lid(job,invalid,error)
        event["unresolved"]=True
        with self.assertRaises(ValueError):
            dp._hold_lid(job,edit,error)
        event["unresolved"]=False
        dp._hold_lid(job,edit,error)
        self.assertEqual(edit["operations"],[jaw])
        self.assertEqual(edit["deferred"][0]["operation"],eye)
        self.assertNotIn("whole",edit)
        with self.assertRaises(ValueError):
            dp._hold_lid(job,edit,error)
