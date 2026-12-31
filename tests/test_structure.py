from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import clay_relief as clay
import chin_fit
import sheet_guard as guard
import shape_contribution as sc
from recognition import SheetIssue


class Structure(TestCase):
    def setUp(self):
        self.eye=dict(view="正面",part="眼睑",side=1,h=430.,tip=[65,64],meeting=[80,68],contrast=60)
        self.ear=dict(view="斜侧",side=1,h=500.,rim=[100,62],concha=[118,112],fork=[94,90],tragus=[132,145])

    def test_junction_keeps_aperture_and_exterior(self):
        rgb=np.full((220,230,3),186,np.uint8)
        rgb[64:69,63:103]=66
        for variant in ((False,False),(True,False),(False,True)):
            out=rgb.copy()
            self.assertTrue(clay._join(rgb,out,self.eye,.9,*variant))
            self.assertGreater(int(out[65,68,0]),66)
            self.assertFalse(np.any(rgb[:,83:]!=out[:,83:]))
            self.assertFalse(np.any(rgb[:40]!=out[:40]))

    def test_branch_and_notch_authorization(self):
        y,x=np.mgrid[45:180,60:164]
        patch=np.full((*x.shape,3),178,np.uint8)
        tone,cues=clay._cartilage(self.ear,x,y,"强化两脚分叉，保留耳屏",patch,False)
        self.assertEqual([v[0] for v in cues],["对耳轮上脚","对耳轮下脚"])
        self.assertGreater(tone.max(),9)
        self.assertLess(tone.min(),-3)
        self.assertFalse(np.array_equal(cues[0][1],cues[1][1]))
        self.assertLessEqual(np.abs(tone).max(),22)
        tone,cues=clay._cartilage(self.ear,x,y,"不改分叉，保留耳屏",patch,True)
        self.assertFalse(cues)
        self.assertFalse(np.any(tone))

    def test_edge_fit_requires_visible_edge(self):
        y,x=np.mgrid[120:211,10:190]
        ref=dict(head=200,tops=[0],cuts=[100])
        rgb=np.full((230,200,3),200,np.uint8)
        self.assertFalse(np.any(chin_fit._jaw_trace(rgb,x,y,ref,0,.8,False)))
        rgb[y,x]=np.where((abs(x-100)>50-.84*(y-168))[...,None],80,200)
        a=chin_fit._jaw_trace(rgb,x,y,ref,0,.8,False)
        self.assertGreater(a.max(),0)
        self.assertLess(a.min(),0)
        self.assertFalse(np.any(a[y<150]))

    def test_two_branches_need_local_prominence(self):
        y,x=np.mgrid[45:180,60:164]
        patch=np.full((*x.shape,3),178,np.uint8)
        tone,cues=clay._cartilage(self.ear,x,y,"对耳轮分叉",patch,False)
        for label,crest,_ in cues:
            flank=clay._flanks(crest,int("上脚" in label),7)
            light=.45*x+.72*y
            field=np.ones_like(crest)
            self.assertAlmostEqual(clay._contrast(light,field,crest,flank),0,places=3)
            self.assertGreater(clay._contrast(light+tone,field,crest,flank),3)

    def test_local_smoothing_keeps_requested_planes(self):
        self.assertTrue(clay._plane_requested("明确颧峰转向耳前的曲率变化，柔化两面交界"))
        self.assertFalse(clay._plane_requested("柔化颧颊，减弱转折"))

    def test_alternate_jaw_keeps_a_single_turn(self):
        y,x=np.mgrid[120:211,10:190]
        ref=dict(head=200,tops=[0],cuts=[100])
        rgb=np.full((230,200,3),200,np.uint8)
        rgb[y,x]=np.where((abs(x-100)>50-.84*(y-168))[...,None],80,200)
        dx=chin_fit._jaw_trace(rgb,x,y,ref,0,1,True)
        self.assertGreater(dx.max(),0)
        self.assertTrue(np.all(dx*(x-100)>=-1e-6))

    def history(self):
        op=dict(part="眼睑",op="曲面",views=["正面"],detail="收回悬挑尖片",amount=.8)
        blind=dict(surface_issues=["正面上睑外端悬挑尖片"])
        rows=[dict(score=n,scores=[92,84],blind=blind,hash=str(n)) for n in [89,88,87]]
        rows[-1].update(arbitration=dict(decision="resolve",ops=[op]),
            local_edit=dict(reconstruction="fit",sha256="88",output="87",outside=0,
                        effects=dict(records=[dict(part="眼睑",views={"正面":28})])))
        return rows

    def test_switch_requires_repeated_same_view(self):
        rows=self.history()
        self.assertEqual(guard.switch_basis(rows)[0]["defect"],"睑缘收束")
        rows[1]["blind"]=dict(surface_issues=["斜侧上睑悬挑"])
        self.assertFalse(guard.switch_basis(rows))

    def test_no_switch_if_unresolved_unchanged_or_already_tried(self):
        rows=self.history()
        rows[-1]["unresolved"]=True
        self.assertFalse(guard.switch_basis(rows))
        rows=self.history()
        rows[-1]["local_edit"]["effects"]["records"][0]["views"]["正面"]=0
        self.assertFalse(guard.switch_basis(rows))
        rows=self.history()
        rows[1]["local_edit"]=dict(reconstruction="residual")
        self.assertFalse(guard.switch_basis(rows))

    def test_effects_exclude_identical_overlap_and_detect_tamper(self):
        with tempfile.TemporaryDirectory() as root:
            ops=[dict(part=p,op="曲面",amount=a,views=["正面"],detail="转折") for p,a in [("耳廓",1.),("眼睑",.6)]]
            plan=dict(operations=ops,plan_hash="p",sha256="s",attribution_version=1,surface_lock=True)
            shape=(9,11)
            rgb=np.full((*shape,3),155,np.uint8)
            delta=np.full_like(rgb,10,dtype=np.int16)
            fields=[(0,o["part"],(0,0,11,9),np.ones(shape)) for o in ops]
            job=dict(dir=root)
            with patch.object(chin_fit,"protection",return_value=np.zeros(shape)),patch.object(clay,"fit"):
                proof=sc.record(job,plan,rgb,rgb+10,delta,fields,"out",{},None)
                with self.assertRaisesRegex(SheetIssue,"复算"):
                    sc.record(job,plan,rgb,rgb+9,delta,fields,"out",{},None)
            edit=dict(plan,effects=proof,output="out")
            maps=sc.load(job,edit,(11,9))
            self.assertEqual(maps["耳廓"].sum(),99)
            self.assertFalse(maps["眼睑"].any())
            with self.assertRaises(SheetIssue):
                sc.load(job,dict(edit,output="other"),(11,9))
            (Path(root)/proof["file"]).write_bytes(b"broken")
            with self.assertRaises(ValueError):
                sc.load(job,edit,(11,9))
