import unittest
from unittest.mock import patch,AsyncMock
import numpy as np
from PIL import Image

import drawing_plan
import engine
import lid_intent as intent
import medial_lid as ml
import sheet_landmarks
from recognition import SheetIssue


def operation(**extra):
    return dict(dict(part="眼睑",op="曲面",amount=.8,views=["正面"],
                     detail="正面双眼在原内眦交会点回贴尖片，接回下睑",
                     lid=dict(corner="内眦收口",arch_views=[])),**extra)


def reading():
    return dict(hash="B",blind=dict(surface_issues=["正面双眼的内眦上睑尖片下有暗缝。外眦上挑处有连续交接。"]))


class NasalCorner(unittest.TestCase):
    def test_nasal_gap_uses_only_its_own_cameras(self):
        def reports(text):
            return set(ml.claims(dict(blind=dict(surface_issues=[text]))))
        self.assertEqual(reports("正面双眼、斜侧近眼及正侧眼的上下睑交汇处：外眼角上睑悬挑，"
                                 "正侧可见暗缝；内眼角也有细长三角形尖隙，斜侧尤其明显。"),set(ml.VIEWS))
        self.assertEqual(reports("正面外眼角悬挑；斜侧内眼角尖隙"),{"斜侧"})
        self.assertEqual(reports("正面外眼角悬挑，斜侧内眼角尖隙"),{"斜侧"})
        self.assertFalse(reports("正侧内眼角未见尖隙"))

    def test_edge_noise_does_not_explain_new_veto(self):
        a=np.zeros((43,43,3),dtype=np.uint8)
        b=a.copy()
        b[-5:,:4]=1
        b[:3,-4:]=6
        self.assertEqual(ml._contact_delta(a,b),0)
        self.assertTrue(ml.needs_review(dict(changed=32,contact_changed=0)))
        b[21:23,21:23]=3
        self.assertEqual(ml._contact_delta(a,b),4)
        self.assertFalse(ml.needs_review(dict(changed=36,contact_changed=4)))

    def test_action_and_negative_evidence(self):
        row=reading()
        self.assertEqual(set(ml.claims(row)),{"正面"})
        self.assertFalse(ml.temporal_claim(row["blind"]["surface_issues"][0]))
        self.assertTrue(ml.temporal_claim("内眦未见尖片。外眼角短钩"))
        self.assertEqual(drawing_plan.lid_plan(operation(),row,["锁定眼距"])["target"],"原内眦交会点")
        for op in (operation(detail="回贴内眦尖片，移动外眦"),operation(views=["正侧"]),
                   operation(lid=dict(corner="回收悬挑",arch_views=[])),
                   operation(detail="不要回贴内眦尖片"),operation(detail="回贴内眦尖片，轻压上睑中央弧顶")):
            with self.assertRaises(intent.Conflict):
                drawing_plan.lid_plan(op,row,[])
        with self.assertRaises(intent.Conflict):
            drawing_plan.lid_plan(operation(),dict(row,medial_evidence=dict(decision="unconfirmed")),[])

    def test_arch_needs_separate_permission(self):
        op=operation(detail="只在原内眦交会点回贴尖片，另轻压上睑中央弧顶",
                     lid=dict(corner="内眦收口",arch_views=["正面"]))
        self.assertEqual(drawing_plan.lid_plan(op,reading(),["锁定外眦","眼裂开度不得低于全身参照"])["arch_views"],["正面"])
        for lock in ("锁定眼裂开度","冻结内眦","保持整个上睑","锁定上睑中央"):
            with self.assertRaises(intent.Conflict):
                drawing_plan.lid_plan(op,reading(),[lock])

    def test_paired_tip_and_temporal_exclusion(self):
        y,x=np.mgrid[:500,:600]
        d=abs(x-300)
        upper=290-.62*(d-36)+.002*(d-36)**2
        field=np.where((d>=36)&(d<=140),205-80*np.exp(-((y-upper)/2)**2)
                       -30*np.exp(-((y-291)/2.4)**2),205)
        base=np.stack([field]*3,axis=2).clip(0,255).astype('uint8')
        frame=(300,0,480)
        points=sheet_landmarks.locate(Image.fromarray(base),[frame],[operation()])
        self.assertEqual(len(points),2)
        out=base.copy()
        for point in points:
            self.assertTrue(point["medial"])
            ml.apply(base,out,point,.8)
            check=ml.verify(base,out,point,frame)
            self.assertGreaterEqual(check["return"],3)
            a,b=check["anchor"]
            broken=out.copy()
            broken[b,a]=0
            with self.assertRaisesRegex(SheetIssue,"锚点"):
                ml.verify(base,broken,point,frame)
        self.assertFalse(np.any(base[d>70]!=out[d>70]))
        self.assertFalse(np.any(base[d<36]!=out[d<36]))
        np.testing.assert_array_equal(out[:,1:300],out[:,:300:-1])

    def test_crop_and_read_are_bound_to_both_drafts(self):
        audit=dict(hashes=["A","B"],views=["正面"],sites=[dict(view="正面",changed=0,xy=[1,2])],reads=[])
        reply={"正面":dict(status="confirmed",landmark="内眦")}
        row=dict(hash="B",i=0,medial_evidence=dict(audit,reads=[reply],decision="confirmed"))
        job=dict(events=[dict(hash="A",i=0),row])
        with patch("medial_lid.compare",return_value=audit):
            ml.authenticate(job,row)
            for bad in (dict(hashes=["D","B"]),dict(views=["斜侧"]),dict(sites=[]),dict(reads=[])):
                with self.assertRaises(SheetIssue):
                    ml.authenticate(job,dict(row,medial_evidence=dict(row["medial_evidence"],**bad)))

    def test_no_invention_from_flat_surface(self):
        with self.assertRaises(SheetIssue):
            ml.locate(np.full((500,600),190.),(300,0,480),0,1)


class MedialDispute(unittest.IsolatedAsyncioTestCase):
    async def test_held_profile_reviews_both_corners_and_preserves_active_veto(self):
        prior=dict(hash="B",blind=dict(surface_issues=["正侧外眼角悬挑；内眦尖隙"]),
                   medial_evidence=dict(claims={"正侧":["内眦尖隙"]}))
        def vote(where,status="absent"):
            return {"正侧":dict(status=status,landmark=where)}
        for reported in (False,True):
            row=dict(hash="C",issues=["原否决"],blind=dict(surface_issues=["正侧外眦尖片"] if reported else []))
            votes=[vote("内眦"),vote("内眦")]+([vote("外眦","confirmed")] if reported else [vote("外眦")]*2)
            with patch("medial_lid.check_followup",return_value=[{}]),patch.object(engine,"log"), \
                    patch.object(engine,"invoke",AsyncMock(side_effect=votes)) as call:
                await engine._held_profile_check({},prior,row,dict(view="正侧"))
            self.assertEqual(call.await_count,len(votes))
            self.assertIn("原否决",row["issues"])
            self.assertEqual(len(row["issues"]),1+reported)
            self.assertEqual(row["medial_followup"]["decision"],"confirmed" if reported else "absent")

    async def test_only_confirmed_cameras_can_be_planned(self):
        reply={v:dict(status="confirmed",landmark="鼻侧内眦",evidence="根部有尖片")
               for v in ml.VIEWS}
        reply["正侧"].update(status="uncertain",evidence="投影重叠")
        sites=[dict(view=v,side=s,changed=0,hashes=["a","a"],box=[3,4,8,9])
               for v in ml.VIEWS for s in ((1,-1) if v=="正面" else (1,))]
        sample=dict(views=list(ml.VIEWS),claims={v:["内眦尖片"] for v in ml.VIEWS},sites=sites,
                    hashes=["A","B"],reads=[])
        row=dict(reading(),file="b",issues=["原否决"],same_identity=True,
                 blind=dict(surface_issues=["三视角内眼角有三角形尖隙"]))
        prior=dict(file="a",hash="A",same_identity=True)
        with patch("medial_lid.compare",return_value=sample),patch("sheet_guard.source"), \
                patch.object(engine,"log"),patch.object(engine,"invoke",AsyncMock(return_value=reply)):
            await engine._medial_check({},prior,row)
        self.assertEqual(row["medial_evidence"]["decision"],"partial")
        self.assertIn("原否决",row["issues"])
        self.assertEqual(ml.held(row)["view"],"正侧")
        self.assertEqual(ml.editable(row),{"正面","斜侧"})
        self.assertEqual(drawing_plan.lid_plan(operation(views=["正面","斜侧"]),row,[])["views"],["正面","斜侧"])
        with self.assertRaises(intent.Conflict):
            drawing_plan.lid_plan(operation(views=list(ml.VIEWS)),row,[])
        held=drawing_plan.held_pixels(dict(medial_hold=ml.held(row)),(1800,900),
                                     [(x,40,590) for x in (310,860,1430)])
        self.assertTrue(held[4:9,3:8].all() and held[:,1200:].any())
        self.assertFalse(held[:,50:1150].any())
        for status,evidence in (("absent","投影重叠"),("uncertain","没有定位证据")):
            reply["正侧"].update(status=status,evidence=evidence)
            with self.assertRaises(SheetIssue):
                ml.held(row)

    async def test_profile_uncertainty_cannot_be_carried_forward_as_acceptance(self):
        with patch("medial_lid.held",return_value={"view":"正侧"}), \
                patch("medial_lid.check_followup",return_value=[{}]),patch.object(engine,"log"), \
                patch.object(engine,"invoke",AsyncMock(return_value={"正侧":dict(status="uncertain",landmark="内眦")})):
            row=dict(hash="C")
            with self.assertRaisesRegex(ValueError,"禁止重复修图"):
                await engine._medial_check({},dict(hash="B",medial_evidence=dict(claims={"正侧":["内眦尖隙"]})),row)
            self.assertEqual(row["medial_followup"]["decision"],"unresolved")

    async def test_lateral_change_cannot_hide_new_medial_veto(self):
        changes=[dict(region="眼睑",view="正面",changed=140,owned_changed=126,report="持续报告")]
        job=dict(target="head",mode="full",i=0,body_identity="identity",drawing_limit=4)
        for status,landmark in (("confirmed","内眦"),("uncertain","内眦"),("absent","内眦"),("confirmed","外眦")):
            sample=dict(views=["正面"],claims={"正面":["内眦尖片"]},sites=[dict(view="正面",changed=0)],reads=[])
            row=dict(reading(),issues=["原否决"],file="b",score=85)
            reply={"正面":dict(status=status,landmark=landmark,evidence="鼻侧尖片")}
            with patch("sheet_guard.compare",return_value=changes),patch("medial_lid.compare",return_value=sample), \
                    patch("sheet_guard.source"),patch.object(engine,"log"),patch.object(engine,"invoke",AsyncMock(return_value=reply)) as call:
                await engine._check_regions(job,dict(file="a",hash="A"),row)
                call.assert_awaited_once()
                self.assertEqual(row["score"],85)
                self.assertIn("原否决",row["issues"])
                self.assertEqual(bool(row.get("unresolved")),status!="confirmed" or landmark!="内眦")
