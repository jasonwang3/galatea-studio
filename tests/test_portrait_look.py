from unittest import TestCase,IsolatedAsyncioTestCase
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image

import face_fit
import model_flow
import portrait_look as look
import static_detail
import static_review


class SurfaceTests(TestCase):
    def test_frozen_style_is_not_resolved_in_current_library(self):
        with patch("spec.user_styles",side_effect=AssertionError):
            self.assertEqual(look.describe("cn_toon3d")[1],"toon")
            self.assertEqual(look.describe("jp_anime")[1],"toon")
            self.assertEqual(look.describe("u-deleted")[1],None)
            self.assertEqual(look.describe(dict(id="u-deleted",family="toon",render="暖调")),
                             ("u-deleted","toon","暖调"))

    def test_family_does_not_choose_a_different_loft(self):
        g=SimpleNamespace(summary={},toon=False)
        with patch.object(look,"_crown",return_value=([77,10,9],.004,[.1,.2,.2])), \
             patch.object(look,"_eyes",return_value=None):
            for key in ("figure_25d","kr_semireal","jp_anime","unknown"):
                look.register(g,key)
                self.assertIsNone(g.surface_look)
            look.register(g,{"id":"u-saved","family":"toon","render":"无描边"})
            self.assertEqual(g.surface_look["id"],"u-saved")
            self.assertEqual(g.surface_look["width"],0)
            self.assertIsNone(g.surface_look["ink"])
            self.assertFalse(g.toon)
            look.register(g,"cn_toon3d")
            self.assertEqual(g.surface_look["ink"],[77,10,9])
            self.assertFalse(g.toon)

    def test_saturated_lower_iris_needs_single_visible_core(self):
        a=np.zeros((400,500,3),np.uint8)
        a[:]=(254,182,121)
        self.assertIsNone(look.amber(Image.fromarray(a),220,0,400,0))
        a[223:249,342:356]=(205,108,20)
        self.assertAlmostEqual(look.amber(Image.fromarray(a),220,0,400,0)[2],.035)
        a[223:249,309:323]=(205,108,20)
        self.assertIsNone(look.amber(Image.fromarray(a),220,0,400,0))
        self.assertIsNone(look.amber(Image.fromarray(a),496,0,400,0))
        projected=np.full_like(a,(254,182,121))
        projected[250:275,367:383]=(205,108,20)
        self.assertAlmostEqual(look.amber(Image.fromarray(projected),220,0,400,0)[2],.04)
        projected[250:275,383:410]=(205,108,20)
        self.assertIsNone(look.amber(Image.fromarray(projected),220,0,400,0))

    def test_reference_needs_both_eyes_and_a_consistent_side(self):
        g=SimpleNamespace(head=None,hs=1,chin=1,faces=[SimpleNamespace(cx=300,top=0,height=300)]*3)
        a=[-.16,.58,.1,.06]
        b=[.17,.58,.1,.06]
        c=[.32,.59,.036,.06]
        for marks,ok in [([a,b,c],True),([a,None,c],False),([a,b,None],False),
                         ([a,b,[.32,.68,.036,.06]],False),([a,a,c],False)]:
            with patch.object(look,"amber",side_effect=marks):
                self.assertEqual(bool(look._eyes(g)),ok)

    def test_ear_stroke_crossing_same_columns_does_not_move_outer_canthus(self):
        xs=np.arange(48,348)/1000
        ys=np.arange(460,739)/1000
        main=np.zeros((len(ys),len(xs)),bool)
        main[52:70,48:260]=True
        main[64:131,106:176]=True
        dark=main.copy()
        dark[159:262,235:245]=True
        np.testing.assert_array_equal(face_fit._connected_lash(dark,xs,ys,1000),main)
        np.testing.assert_array_equal(face_fit._connected_lash(dark,-xs,ys,1000),main)
        # An attached short hook must remain visible to the reviewer.
        dark[69:159,235:245]=True
        np.testing.assert_array_equal(face_fit._connected_lash(dark,xs,ys,1000),dark)

    def test_no_unsupported_control_is_counted_as_progress(self):
        g=SimpleNamespace(static_registration=True,portrait={"canthus":.03})
        prior=[{"fit":{}}]
        with self.assertRaises(model_flow.Rejected):
            model_flow.next_fit(prior,dict(eye_tail=.8),"眼角",{},g)
        self.assertEqual(model_flow.effective_fit(g,dict(eye_level=.81,lash_span=1.12)),dict(lash_span=1.12))
        g.portrait["spacing"]=.35
        self.assertEqual(model_flow.effective_fit(g,dict(eye_tail=.8)),dict(eye_tail=.8))


class ProjectionGuard(IsolatedAsyncioTestCase):
    async def test_confirmed_unchanged_failure_consumes_no_extra_attempt(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i in (1,2):
                folder=root/f"round-{i}"/"after"
                folder.mkdir(parents=True)
                (folder/"head.png").write_bytes(b"same rendering")
                (folder/"mesh.glb").write_bytes(bytes([i]))
            projection=dict(failed=["canthus"],target={"canthus":.01},measured={"canthus":.07},
                            panel=model_flow.digest(folder/"head.png"))
            fit=dict(eye_tail=.84)
            older=dict(round=1,baseline=False,projection=projection,fit=fit)
            report=dict(limit=4,geometry_rejections=[older],attempts=[])
            problem=static_detail.LocalReject("眼角",dict(fit=fit,projection=projection))
            with patch.object(model_flow,"decide",side_effect=AssertionError):
                change,why=await static_review.local_repair(root,report,2,problem,lambda *args:None)
            self.assertFalse(change)
            self.assertIn("没有改变",why)
            self.assertEqual(len(report["geometry_rejections"]),2)
