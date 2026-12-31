from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import clay_relief as relief
import region_evidence as evidence
import sheet_guard as guard
import sheet_landmarks as marks
from recognition import SheetIssue


class Tracking(TestCase):
    def test_normal_support_is_measured_and_mirrored(self):
        y,x=np.mgrid[:200,:300]
        for slope in (.66,.85,1.1):
            for sign in (1,-1):
                z=(x-140)*sign-slope*(y-80)-2
                pixels=200-(12+20/(1+np.exp((y-96)/2.5)))/(1+np.exp(-z))
                arc=marks.lower_arc(pixels,(140,80),sign,500)
                self.assertEqual(arc["method"],"normal")
                self.assertLess(arc["horizontal"],.55*arc["total"])
                self.assertEqual(arc["samples"],arc["horizontal"]+len(arc["normal_rows"]))
                self.assertGreaterEqual(arc["span"],.6*(arc["total"]-1))
                self.assertAlmostEqual(arc["slope"],slope,delta=.02)
                self.assertAlmostEqual(arc["offset"],2,delta=.25)

    def test_no_seed_no_gap_fill_and_no_borrowed_edge(self):
        y,x=np.mgrid[:200,:300]
        z=(x-140)-.85*(y-80)-2
        weak=200-12/(1+np.exp(-z))
        start=200-32/(1+np.exp(-z))
        gap=np.where(y<101,start,np.where(y<108,200,weak))
        noise=np.random.default_rng(12).uniform(198,204,x.shape)
        other=np.where(y<101,start,200-70/(1+np.exp(-(x-182))))
        for pixels in (weak,gap,other,noise):
            with self.assertRaises(SheetIssue):
                marks.lower_arc(pixels,(140,80),1,500)
        with self.assertRaises(SheetIssue) as failure:
            marks.lower_arc(start,(1,80),1,500)
        self.assertNotIsInstance(failure.exception,marks.WeakLandmark)

    def test_lower_arc_subpixel_both_sides(self):
        y,x=np.mgrid[:250,:300]
        for sign in (1,-1):
            pixels=210-90/(1+np.exp(-((x-140)*sign-.68*(y-80)-2)))
            arc=marks.lower_arc(pixels,(140,80),sign,500)
            self.assertAlmostEqual(arc["slope"],.68,delta=.025)
            self.assertAlmostEqual(arc["offset"],2,delta=.6)
        with self.assertRaises(SheetIssue):
            marks.lower_arc(np.ones_like(x),(140,80),1,500)

    def test_drift_is_not_a_new_anchor(self):
        y,x=np.mgrid[:240,:320]
        def make(delta):
            lid=(x>140+.7*(y-80)+delta)&(y>80)
            return Image.fromarray(np.where(lid,100,205).astype("uint8"))
        row=dict(view="正面",side=1,h=500,rim_path=[[150,80]],meeting=[152,86])
        frames=[(150,0,500)]
        with patch.object(marks,"_eye",return_value=dict(meeting=[140,80])):
            marks.track(make(0),make(0),frames,[row])
            self.assertLess(abs(row["track"]["anchor"][0]-140),3)
            self.assertEqual(row["meeting"],[152,86])
            with self.assertRaises(SheetIssue) as err:
                marks.track(make(10),make(0),frames,[row])
            self.assertNotIsInstance(err.exception,marks.LocalConflict)

    def test_surface_is_local_and_uses_two_normals(self):
        row=dict(part="眼睑",view="正面",h=500,side=1,contrast=72,meeting=[145,82],tip=[128,80],
                 track=dict(anchor=[144,82],upper=.12,lower=dict(slope=.65)))
        data=np.full((186,300,3),202,np.uint8)
        data[80:85,128:180]=95
        a=data.copy()
        b=data.copy()
        self.assertTrue(relief._surface(data,a,row,.8,False))
        self.assertTrue(relief._surface(data,b,row,.8,True))
        self.assertGreater(int(a[82,132,0]),120)
        self.assertTrue(np.array_equal(b[:,160:],data[:,160:]))
        self.assertTrue(np.array_equal(b[:54],data[:54]))
        self.assertFalse(np.array_equal(a,b))


class Attribution(TestCase):
    def setUp(self):
        m=np.zeros((100,100),bool)
        m[40:50,40:50]=True
        self.cases={"A":dict(view="正面",region="唇部",box=[10,10,110,110],claim="暗带",neighbors={"颧颊":{},"下颌角":{}})}
        self.supports={"A":(~m,{"颧颊":np.zeros_like(m),"下颌角":m})}
        self.row=dict(owner="颧颊",status="both",view="正面",box=[350,350,550,550],landmark="口角",evidence="暗带")
        self.answers={"A":self.row}

    def review(self):
        return evidence.conflicts(self.cases,self.answers,self.supports)

    def test_disagree_never_auto_flips(self):
        retry=self.review()
        self.assertEqual(retry["A"]["focus"],self.row["box"])
        for q in (self.row,dict(self.row,owner="下颌角",status="new"),dict(self.row,owner="下颌角",box=[0,0,500,500])):
            with self.assertRaises(SheetIssue):
                evidence.reconcile(self.cases,self.answers,self.supports,retry,{"A":q})
        routes=evidence.reconcile(self.cases,self.answers,self.supports,retry,{"A":dict(self.row,owner="下颌角")})
        self.assertEqual(routes[0]["owner"],"下颌角")

    def test_ambiguous_or_unclear_has_no_retry(self):
        self.row["status"]="uncertain"
        with self.assertRaises(SheetIssue):
            self.review()
        self.row["status"]="new"
        self.supports["A"][1]["颧颊"][41:45,40:44]=True
        with self.assertRaises(SheetIssue):
            self.review()


class Plateau(TestCase):
    def test_rebound_below_gate_requires_two_proven_edits(self):
        rows=[dict(score=s,scores=[94,f],blind=dict(surface_issues=["正侧眼睑外端悬挑"]),hash=str(k))
              for k,(s,f) in enumerate([(85.9,82),(85.2,81),(86.,82)])]
        for k in (1,2):
            rows[k]["local_edit"]=dict(reconstruction="fit",output=str(k),sha256=str(k-1),outside=0,
                effects=dict(records=[dict(part="眼睑",views={"正侧":40})]))
        rows[-1]["arbitration"]=dict(decision="resolve",ops=[dict(part="眼睑",op="曲面",detail="收回悬挑",views=["正侧"])])
        self.assertFalse(guard.declining(rows))
        self.assertTrue(guard.switch_basis(rows))
        rows[1]["local_edit"]["effects"]["records"][0]["views"]={"斜侧":40}
        self.assertFalse(guard.switch_basis(rows))
        rows[1]["local_edit"]["reconstruction"]="residual"
        self.assertFalse(guard.switch_basis(rows))
        rows[2].update(score=89,scores=[94,88])
        self.assertFalse(guard.switch_reason(rows))
