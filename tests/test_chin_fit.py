import unittest
from unittest.mock import patch
import numpy as np

import chin_fit
from recognition import SheetIssue


class Contour(unittest.TestCase):
    def test_outline_clearance_tracks_temporal_gap_through_first_ear_row(self):
        mask=np.zeros((64,90),np.uint8)
        mask[5:59,30:70]=255
        mask[18:45,8:25]=255
        mask[25:39,21:35]=255
        d=chin_fit._outline_distance(mask,500.)
        self.assertEqual(d[17,30],d[18,30])
        self.assertEqual(d[21,27],-1)
        self.assertEqual(d[21,30],0)
        self.assertLessEqual(np.abs(np.diff(d,axis=0)).max(),1.00001)
        self.assertLessEqual(np.abs(np.diff(d,axis=1)).max(),1.00001)
        y,x=np.where(mask==0)
        for i,j in ((20,32),(27,33),(37,28),(42,32)):
            self.assertAlmostEqual(d[i,j],np.hypot(y-i,x-j).min()-1)

    def test_perioral_guard_uses_measured_mouth_and_leaves_the_jaw_free(self):
        with patch.object(chin_fit,"silhouette",return_value=(np.ones(self.base.shape[:2],bool),None)):
            before=chin_fit.protection(self.base,self.ref,{})
            pin=chin_fit.protection(self.base,self.ref,dict(perioral_guard=1))
        self.assertEqual(before[99,94],0)
        self.assertEqual(pin[99,94],1)
        self.assertEqual(pin[99,66],1)
        self.assertTrue(0<pin[99,98]<1)
        self.assertEqual(pin[99,104],0)
        self.assertEqual(pin[105,80],0)

    def setUp(self):
        self.job=dict(mode="full",i=0,drawing_limit=4,brief="颏底短平而有宽度",target="body",
                      design_reference={"sha256":"approved"})
        self.edit=chin_fit.reference_edit(self.job,[])
        self.ref=dict(head=100.,width=18.,center=80.,mouth=94,lower=.145,
                      profile_height=100,setback=13,side=310,
                      cuts=[80,230,390],tops=[10]*3)
        self.windows=[(i,"面部轮廓",(20+i*150,64,150+i*150,127),
                       np.ones((63,130))) for i in range(3)]
        self.base=np.repeat((np.arange(480)%120).astype(np.uint8)[None,:,None],150,axis=0)
        self.base=np.repeat(self.base,3,axis=2)
        self.donor=self.base.copy()
        for _,_,(a,b,c,d),_ in self.windows:
            self.donor[b:d,a:c]+=10

    def test_requires_same_design_and_explicit_permission(self):
        self.assertTrue(self.edit["chin_anchor"])
        for extra in [dict(brief="自然轮廓"),dict(i=1),dict(mode="direct"),dict(design_reference=None),
                      dict(refine_base="manual.png")]:
            self.assertIsNone(chin_fit.reference_edit(dict(self.job,**extra),[]))
        self.assertIsNone(chin_fit.reference_edit(dict(self.job,fix="颏底"),[dict(fatal=["裁切"])]))

    def test_oblique_projection_and_exact_profile(self):
        with patch.object(chin_fit,"measure",side_effect=[self.ref,dict(self.ref,width=19.8)]):
            result=chin_fit.constrain(self.base,self.donor,self.windows,self.edit,"body")
        front,oblique,side=result["peak"]
        self.assertGreater(front,0)
        self.assertAlmostEqual(oblique/front,.766,delta=.035)
        self.assertEqual(side,0)
        self.assertTrue(np.array_equal(self.donor[:,310:],self.base[:,310:]))
        self.assertEqual(result["side_changes"],0)

    def test_broken_constraints_never_pass(self):
        for field,value in (("head",102),("setback",12),("mouth",95),("width",18),("lower",.17)):
            end=dict(self.ref,width=19.8)
            end[field]=value
            with self.subTest(field=field),patch.object(chin_fit,"measure",side_effect=[self.ref,end]):
                with self.assertRaises(SheetIssue):
                    chin_fit.constrain(self.base,self.donor.copy(),self.windows,self.edit,"body")

    def test_no_donor_change_no_procedural_substitution(self):
        with patch.object(chin_fit,"measure",return_value=self.ref):
            with self.assertRaisesRegex(SheetIssue,"画师"):
                chin_fit.constrain(self.base,self.base.copy(),self.windows,self.edit,"body")

    def test_profile_uses_drop_at_neck_not_nose(self):
        mask=np.zeros((300,200),bool)
        mask[:200,20:135]=True
        mask[140:158,125:150]=True
        mask[200:,35:80]=True
        height,setback=chin_fit._tip(mask,dict(x0=0,x1=200,top=0,bottom=290),"head")
        self.assertEqual(setback,15)
        self.assertLessEqual(abs(height-200),6)
        with self.assertRaises(SheetIssue):
            chin_fit._tip(mask*False,dict(x0=0,x1=200,top=0,bottom=290),"head")

    def test_drift_is_measured_from_original_even_for_whole_edits(self):
        for field,value in (("width",19),("lower",.151),("mouth",93),("setback",14),("profile_height",101)):
            with self.subTest(field=field),self.assertRaises(SheetIssue):
                chin_fit.check_lock(self.ref,dict(self.ref,**{field:value}),0)
        chin_fit.check_lock(self.ref,dict(self.ref,width=19),1)

    def test_same_design_does_not_repeat_previous_expansion(self):
        job=dict(self.job,design_measurement={"width":18.})
        edit=chin_fit.reference_edit(job,[])
        self.assertNotIn("颏底",edit["controls"])
        with patch.object(chin_fit,"measure",side_effect=[self.ref,self.ref]):
            proof=chin_fit.constrain(self.base,self.donor.copy(),self.windows,edit,"body")
            self.assertEqual(proof["requested"],0)
        with patch.object(chin_fit,"measure",return_value=dict(self.ref,width=17.)):
            with self.assertRaisesRegex(SheetIssue,"历史通过稿"):
                chin_fit.constrain(self.base,self.donor.copy(),self.windows,edit,"body")

    def test_measurement_migration_preserves_identity_receipt(self):
        import engine, tempfile, json
        from pathlib import Path
        stamp=dict(source="prior",sha256="original")
        with tempfile.TemporaryDirectory() as folder,patch.object(engine,"RUNS",Path(folder)):
            d=Path(folder)/"pair"
            d.mkdir()
            record=dict(id="pair",spec={},target="body",design_reference=dict(stamp,measured={"width":18.}),checkpoint="diversity")
            (d/"run.json").write_text(json.dumps(record))
            job=engine.load("pair")
            engine.persist(job)
            saved=engine.load("pair")
            self.assertEqual(saved["design_reference"],stamp)
            self.assertEqual(saved["design_measurement"],{"width":18.})
            self.assertEqual(saved["checkpoint"],"diversity")

    def test_shared_cheek_lid_edge_has_no_binary_jump(self):
        box=(30,70,126,98)
        face=np.ones((28,96),dtype=float)
        lid=np.tile(np.linspace(0,1,96),(28,1))
        windows=[(0,"颧颊",box,face),(0,"眼睑",box,lid)]
        base=np.full_like(self.base,120)
        donor=base.copy()
        donor[70:98,30:126]=160
        with patch.object(chin_fit,"measure",return_value=self.ref),patch.object(chin_fit,"pin_features"):
            chin_fit.constrain(base,donor,windows,{"controls":{}},"head",anchor=self.ref)
        line=donor[79,30:126,0].astype(float)
        self.assertLessEqual(np.abs(np.diff(line)).max(),2)
        self.assertEqual(line[-1],160)
