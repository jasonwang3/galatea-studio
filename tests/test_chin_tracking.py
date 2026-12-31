import unittest
from unittest.mock import patch

import numpy as np

import chin_fit as cf
import drawing_plan as plan
import sheet_guard as guard


class ChinTracking(unittest.TestCase):
    def test_stronger_central_shadow(self):
        y,x=np.indices((780,550))
        g=np.where(y>=620-.0038*(x-275)**2,145.,208.)
        g[561:576,263:288]=45
        result=cf._front(g,275,20,600,oblique=600)
        self.assertAlmostEqual(result["y"],619.5,delta=1)
        self.assertAlmostEqual(result["width"],148,delta=4)
        self.assertGreaterEqual(result["trace"]["changed_columns"],23)

    def test_no_signal(self):
        with self.assertRaises(cf.ChinLocationError):
            cf._front(np.full((780,550),170.),275,20,600,oblique=600)

    def test_competing_contours(self):
        ys=np.arange(551,653)
        prior=620-21*((np.arange(173)-86)/63)**2
        diff=np.where(abs(abs(ys[:,None]-prior)-15)<2,40.,0.)
        with self.assertRaisesRegex(cf.ChinLocationError,"唯一分离"):
            cf._track(diff,ys,20,600,600,7)

    def test_neck_is_not_a_profile(self):
        mask=np.zeros((780,600),bool)
        mark=dict(cx=260,top=20,bottom=760,x0=0,x1=600)
        mask[:620,356:464]=True
        self.assertEqual(cf._oblique(mask,mark,600),599)
        mask[:,356:464]=True
        with self.assertRaises(cf.SheetIssue):
            cf._oblique(mask,mark,600)

    def test_ear_neighbor(self):
        def owners(msg):
            return set(guard.attribution(msg,"head")[0]["owners"])
        ref="斜侧、正侧的耳屏与对耳屏交界处，前缘隆起与面颊连成一片"
        self.assertEqual(owners(ref),{"耳廓"})
        for msg in [ref+"，面颊凹陷","耳屏与面颊交界处有断层"]:
            self.assertEqual(owners(msg),{"耳廓","颧颊"})

    def test_no_unverified_replan(self):
        job=dict(target="head",mode="full",i=0,drawing_limit=4,body_identity=True,
                 events=[dict(hash="a",blind=dict(surface_issues=["斜侧耳屏圆钝"]))])
        edit=dict(sha256="a",operations=[dict(part="耳廓",op="曲面",views=["正侧"],detail="切迹")])
        with patch.object(cf,"surface_frame",side_effect=[{"stop":1},{"stop":2}]):
            with self.assertRaisesRegex(ValueError,"下脸一致"):
                plan._independent_surfaces(job,edit,None,None,"未定位")
        with patch.object(cf,"surface_frame",return_value={"stop":1}):
            with self.assertRaisesRegex(ValueError,"没有可独立定位"):
                plan._independent_surfaces(job,edit,None,None,"未定位")
