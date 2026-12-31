from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch, AsyncMock

import numpy as np
import drawing_plan as dp
import lid_intent as lid
import orbit_patch
import sheet_arbitration as arb
import sheet_landmarks as marks

DETAIL="在正面双眼、斜侧近眼及正侧眼的实际外眦交会点重建上下睑共有的收口，消解上睑末端残余尖折，将睑缘厚度沿眼球弧面渐变并平顺接入下睑，消除交会处局部夹缝。"


def eye(text,kind=None,arch=()):
    op=dict(part="眼睑",op="曲面",views=list(lid.VIEWS),amount=.5,detail=text)
    if kind:
        op["lid"]=dict(corner=kind,arch_views=list(arch))
    return op


class LidIntent(TestCase):
    def test_short_hook_needs_an_explicit_contact_rebuild(self):
        op=eye("在外眦交会点重建上下睑共同收口，消解下垂短钩",lid.JOIN)
        self.assertEqual(lid.compile_action(op)["corner"],lid.JOIN)
        self.assertEqual(lid.compile_action(eye("减弱外眼角短钩的投影"))["corner"],lid.SURFACE)
        with self.assertRaises(lid.Conflict):
            lid.compile_action(op,["保留外眼角短钩"])

    def test_legacy_and_structured_contact_keep_original_anchor(self):
        for op in [eye(DETAIL),eye(DETAIL+"不得缩短眼裂。",lid.JOIN)]:
            result=lid.compile_action(op,["锁定内外眦位置和眼裂高度"],True)
            self.assertEqual((result["corner"],result["target"]),(lid.JOIN,"原外眦交会点"))
            self.assertTrue(marks.retraction_requested(op))
            self.assertEqual(result["arch_views"],[])
        for detail in ("将悬挑上睑尖片融回睑缘","修除越过交会处的上睑薄尖片","将悬空薄尖片回接至实际外眦交会点"):
            self.assertEqual(lid.compile_action(eye(detail),required=True)["corner"],lid.RETRACT)

    def test_no_permission_from_evidence_negation_or_contradiction(self):
        for desc in ("上睑悬挑，存在尖片","消除尖片下方的暗缝","保留上睑悬挑",
                     "不要回收外眦薄片","保留尖片，同时收回悬挑",
                     "收回尖片，并延长上睑外端","正面收回尖片，正侧只调整明暗",
                     "收回上睑尖片，移动内眦"):
            with self.subTest(desc=desc),self.assertRaises(lid.Conflict):
                lid.compile_action(eye(desc),required=True)
        for op in [eye(DETAIL,lid.SURFACE),eye("平顺眼尾",lid.JOIN),eye("回收悬挑",lid.JOIN)]:
            with self.assertRaises(lid.Conflict):
                lid.compile_action(op,required=True)

    def test_arch_is_independent_and_camera_bound(self):
        op=eye("三视角收回上睑悬挑尖片。正面及斜侧轻压上睑中段。",lid.RETRACT,["正面","斜侧"])
        self.assertEqual(lid.compile_action(op)["arch_views"],["正面","斜侧"])
        with self.assertRaises(lid.Conflict):
            lid.compile_action(op,["保持眼裂开度"])
        with self.assertRaises(lid.Conflict):
            lid.compile_action(op,["冻结眼部"])
        op["lid"]["arch_views"].append("正侧")
        with self.assertRaises(lid.Conflict):
            lid.compile_action(op)
        for v in (dict(op,views=["正面"]),dict(op,part="耳廓"),dict(op,lid={}),dict(op,lid=None)):
            with self.assertRaises(ValueError):
                dp.normalize(dict(ops=[v],locks=[]))

    def test_short_contact_curve_preserves_globe_and_midpoint(self):
        model=dict(upper=.12,lower=.63,azimuth=44,radius=.173)
        for alternate in (True,False):
            a=orbit_patch.contact_curve(model,alternate)
            b=orbit_patch.contact_curve(dict(model,junction="cubic"),alternate)
            self.assertTrue(np.allclose(a[[0,len(a)//2,-1]],b[[0,len(b)//2,-1]]))
            self.assertTrue(np.allclose(np.linalg.norm(b,axis=1),model["radius"]))
            self.assertFalse(np.allclose(a,b))


class Replan(IsolatedAsyncioTestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        for name in ("one.png","identity.png"):
            (root/name).write_bytes(name.encode())
        self.job=dict(mode="full",target="head",i=0,dir=tmp.name,brief="成年角色",spec={},
                      body_identity=sha256(b"identity.png").hexdigest(),drawing_limit=4,threshold=90)
        self.event=dict(file="one.png",hash=sha256(b"one.png").hexdigest(),note="颏底过圆",
                        blind=dict(surface_issues=["三视角上睑外眦悬挑尖片"]),issues=["盲审退回"],
                        local_edit=dict(preserve=["锁定眼裂开度"]))
        self.stable=dict(part="颏底",op="压平",views=["正面","斜侧"],amount=.5,detail="形成短平底")
        self.first=dict(decision="resolve",view="正面",evidence="外眼角有尖片",fix="正面修整上睑",
                        ops=[eye("保持悬挑尖片",lid.SURFACE),self.stable],locks=["锁定眼距"])
        self.second=dict(decision="resolve",view="正侧",evidence="交会点有短尖折",ops=[eye(DETAIL,lid.JOIN)])

    async def resolve(self):
        call=AsyncMock(side_effect=[(json.dumps(x),"") for x in (self.first,self.second)])
        with patch.object(arb.Client,"call",call):
            result=await arb.resolve(self.job,self.event)
        self.assertEqual(call.await_count,2)
        self.assertEqual(call.await_args_list[0].args[1],call.await_args_list[1].args[1])
        self.assertEqual(self.event["issues"],["盲审退回"])
        return result

    async def test_only_eye_replanned_and_original_locks_held(self):
        result=await self.resolve()
        self.assertEqual(result["decision"],"resolve")
        self.assertEqual(result["replan"]["retained"],[self.stable])
        self.assertEqual(result["ops"],self.second["ops"]+[self.stable])
        self.assertEqual(result["locks"],self.first["locks"])
        self.assertNotIn("保持悬挑",result["fix"])
        self.assertEqual(result["lid_plan"]["corner"],lid.JOIN)
        edit=dict(preserve=["锁定眼裂开度"])
        dp.bind(self.job,self.event,edit,result)
        self.assertEqual(edit["preserve"],["锁定眼裂开度","锁定眼距"])
        self.assertEqual(edit["lid_plan"],result["lid_plan"])

    async def test_wrong_camera_escalation_or_uncertainty_stop_after_one_reading(self):
        original=self.second["ops"][0]
        for op in (dict(original,views=["正侧"]),dict(original,amount=.8),eye(DETAIL),
                   eye("保留尖片",lid.SURFACE),eye(DETAIL+"正面压低上睑中段",lid.JOIN,["正面"])):
            self.second["ops"]=[op]
            result=await self.resolve()
            self.assertEqual(result["decision"],"uncertain")
            self.assertFalse(result["fix"])
        self.second["decision"]="uncertain"
        self.assertEqual((await self.resolve())["decision"],"uncertain")

    async def test_original_locks_block_arch_without_blocking_safe_replan(self):
        self.first["ops"][0]=eye("三视角收回悬挑，正面压低上睑中段",lid.RETRACT,["正面"])
        result=await self.resolve()
        self.assertEqual(result["decision"],"resolve")
        self.assertEqual(result["lid_plan"]["arch_views"],[])


class IndependentArch(TestCase):
    def setUp(self):
        self.operation=eye(DETAIL+"独立微压正面双眼上睑中央弧顶。",lid.JOIN,["正面"])
        self.locks=["正面眼裂开度占头高比例不得低于0.0576，斜侧及正侧不压低上睑中央弧顶。",
                    "外眦收口不得改变眼裂开度及中央弧顶，保留贴球下睑原有路径。"]
        self.last=dict(aperture_check=dict(measured=.0609,opening=.0576,source="verified"))

    def test_front_floor_and_profile_locks_are_independent(self):
        result=dp.lid_plan(self.operation,self.last,self.locks)
        self.assertEqual(result["arch_views"],["正面"])
        self.assertTrue(result["isolate_arch"])
        self.assertEqual(result["arch_floor"],.0576)
        second=eye(DETAIL+"仅正面压低上睑中央弧顶。",lid.JOIN,["正面"])
        self.assertEqual(result,dp.lid_plan(second,self.last,self.locks))
        for view in lid.VIEWS:
            self.assertEqual(lid.central_request(self.operation["detail"],self.locks,view),view=="正面")
        self.assertFalse(lid.central_request("正面不微压上睑中央弧顶",[],"正面"))

    def test_lock_or_wrong_target_still_blocks(self):
        for extra in ["保持整个上睑","锁定眼裂开度","正面眼裂开度不得低于0.061",
                      "正面及斜侧不压低上睑中央","禁止改变上睑中央弧顶"]:
            with self.subTest(extra=extra), self.assertRaises(lid.Conflict):
                dp.lid_plan(self.operation,self.last,[*self.locks,extra])
        for event in ({},dict(aperture_check=dict(self.last["aperture_check"],measured=.0576))):
            with self.assertRaises(lid.Conflict):
                dp.lid_plan(self.operation,event,self.locks)
        other=eye(DETAIL+"正面及斜侧微压上睑中央弧顶。",lid.JOIN,["正面","斜侧"])
        with self.assertRaises(lid.Conflict):
            dp.lid_plan(other,self.last,self.locks)

    def test_positive_overhang_evidence_only(self):
        for s in ("上睑末端略超出上下睑的实际交会点","上睑外端越过实际交会处","外眼角有尖片状悬挑"):
            self.assertTrue(lid.overhang_claim(s))
        for s in ("上睑末端未超出交会点","未见悬挑","上睑不再越过交会点","保持眼裂原有长度"):
            self.assertFalse(lid.overhang_claim(s))

    def test_route_is_not_a_dimension(self):
        q=arb._signals("在原颌宽内明确耳下转折，再沿颌体向内收束至颏部。")
        self.assertEqual(q["下颌走向"],{-1})
        self.assertFalse(set(q)&{"下颌宽度","颏底宽度"})
        self.assertEqual(arb._signals("将下颌宽度收窄")["下颌宽度"],{-1})

    def test_switch_requires_full_visible_coverage(self):
        plan=dict(lid_plan=dict(corner=lid.JOIN,views=list(lid.VIEWS)),
                  switch_reason="连续三稿",switch_basis=[dict(part="眼睑",views=list(lid.VIEWS))],
                  orbit_preview=[dict(method="globe-fillet",view=v) for v in (*lid.VIEWS,"正面")],
                  reconstruction="residual")
        self.assertTrue(dp.residual_contact(plan))
        for change in (dict(switch_basis=[]),dict(orbit_preview=plan["orbit_preview"][:-1]),
                       dict(reconstruction="fit"),dict(switch_reason=""),dict(inherited_solver={"views":list(lid.VIEWS)})):
            self.assertFalse(dp.residual_contact(dict(plan,**change)))
