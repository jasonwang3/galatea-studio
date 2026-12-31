import json
import unittest
from unittest.mock import AsyncMock,patch
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256

import numpy as np
from PIL import Image

import agents
import drawing_plan as dp
import engine
import sheet_arbitration as arb
import sheet_guard as guard


def op(**extra):
    return dict(dict(part="颏底",op="展宽",views=["正面","斜侧"],amount=.8,detail="末端稍展"),**extra)


class TestPlan(unittest.IsolatedAsyncioTestCase):
    def test_jaw_path_is_not_a_chin_width_request(self):
        path="明确转角后沿颌体向颏部内收的折线"
        self.assertNotIn("颏底",guard.controls(path))
        self.assertNotIn("颏底形态",arb.directions(path))
        for clause in ("收窄颏底","颏部内收","将下巴宽度减小"):
            msg=path+"，"+clause
            self.assertEqual(guard.controls(msg)["颏底"],-1)
            self.assertIn("颏底形态",arb.conflicts(msg,"颏底展宽"))
        with self.assertRaisesRegex(ValueError,"宽度锁"):
            dp.resolution(dict(fix="正面颏底略展宽"),dict(ops=[op()],locks=["锁定现有颏底横向宽度"]))

    def test_bind_lid_correction_before_generation(self):
        import sheet_landmarks as lm
        last=dict(file="clay.png",hash="x",blind=dict(surface_issues=["斜侧上睑外眦处悬挑"]))
        for phrase in ("回收外眦悬空薄片","将睑缘末端回卷","收回外眦悬尖"):
            lid=op(part="眼睑",op="曲面",detail=phrase)
            plan=dict(preserve=[])
            dp.bind({},last,plan,dict(ops=[lid],locks=[]))
            self.assertEqual(plan["lid_action"],"retract")
        for phrase in ("保留外眦悬挑","不要回收外眦薄片","平顺眉弓"):
            lid=op(part="眼睑",op="曲面",detail=phrase)
            self.assertFalse(lm.retraction_requested(lid))
            with self.assertRaisesRegex(ValueError,"缺少明确回收"):
                dp.bind({},last,dict(preserve=[]),dict(ops=[lid],locks=[]))

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job=dict(dir=tmp.name,mode="full",i=0,target="head",drawing_limit=4,
                      threshold=90,body_identity="body",fix="正面向两侧稍展",brief="颏底短平而有宽度",spec={})
        f=Path(tmp.name)/"one.png"
        Image.new("RGB",(720,340),"white").save(f)
        self.last=dict(file=f.name,hash=sha256(f.read_bytes()).hexdigest(),i=0,issues=[],scores=[90,82,87,88,91])
        self.raw=dict(decision="resolve",view="正面",evidence="下颌偏圆",fix="正面仅将颏底末端向两侧稍展",
                      ops=[op(),op(op="压平",detail="修平底弧")],locks=["保留眼距"])
        self.ref=dict(head=200.,width=33.,lower=.145,mouth=177,setback=12,profile_height=201)

    def test_controls_and_parameter_validation(self):
        self.assertEqual(guard.controls(self.raw["fix"]),{"颏底":1})
        for ops in ([],[op(op="压平")],[op(),op()],[op(amount=True)],[op(amount=0)],
                    [op(views=["正面","正侧"])],[op(),op(op="收窄")],[op(detail="前移颏尖")]):
            with self.subTest(ops=ops),self.assertRaises(ValueError):
                arb.validate_resolution(json.dumps(dict(self.raw,ops=ops)),self.job)

    def test_localization_defers_only_verified_independent_operations(self):
        import sheet_landmarks as lm
        frames=[(120,10,200),(360,10,200),(600,10,200)]
        for part,key in (("眼睑","lid_hold"),("耳廓","ear_hold")):
            local=op(part=part,op="曲面",views=["正面","正侧"],detail="收回外眦悬挑" if part=="眼睑" else "加强耳轮分叉")
            jaw=op(part="下颌角",op="转角",detail="明确耳下转折")
            ruling=dict(self.raw,ops=[local,jaw],fix=jaw["detail"])
            last=dict(self.last,arbitration=ruling,note="下颌角过圆")
            job=dict(self.job,events=[last])
            def checked():
                edit=guard.plan(job,[last])
                dp.check(job,edit)
                return edit
            with patch("chin_fit.measure",return_value=self.ref),patch("sheet_guard.frames",return_value=frames):
                # The blank fixture has intact windows but no landmarks.
                edit=checked()
                self.assertEqual(edit["plan_hash"],checked()["plan_hash"])
                self.assertEqual(edit["operations"],[jaw])
                self.assertEqual(edit["deferred"][0]["operation"],local)
                self.assertEqual(edit["preserve"],["保留眼距"])
                self.assertEqual(len(edit[key]["boxes"]),3)
                self.assertTrue(dp.repeated_subset(edit,[dict(local_edit=edit)]))
                mask=dp.held_pixels(edit,(720,340),frames)
                for x,y,r,b in edit[key]["boxes"]:
                    self.assertTrue(mask[y:b,x:r].all())
                last["note"]=""
                with self.assertRaises(lm.LocalConflict):
                    checked()
                last["note"]="下颌角过圆"
                with patch.object(lm,"locate",side_effect=lm.SheetIssue("来源不明")):
                    with self.assertRaisesRegex(lm.SheetIssue,"来源不明"):
                        checked()

    def test_tracking_failure_is_isolated_before_coverage(self):
        import sheet_landmarks as lm
        eye=op(part="眼睑",op="曲面",views=["正侧"],detail="收回外眦悬挑")
        jaw=op(part="下颌角",op="转角",detail="明确耳下转折")
        last=dict(self.last,arbitration=dict(self.raw,ops=[eye,jaw]),note="下颌角过圆")
        job=dict(self.job,events=[last])
        edit=guard.plan(job,[last])
        p=dict(part="眼睑",view="正侧",side=1,h=200,tip=[641,130],meeting=[642,130],
               rim_path=[[641,130],[642,130]],shadow_path=[[641,132],[642,132]])
        frames=[(120,10,200),(360,10,200),(600,10,200)]
        with patch("chin_fit.measure",return_value=self.ref),patch("sheet_guard.frames",return_value=frames), \
             patch.object(lm,"locate",side_effect=[[p],[]]) as locate, \
             patch.object(lm,"_eye",return_value=p), \
             patch.object(lm,"lower_arc",side_effect=lm.WeakLandmark("下睑失踪",horizontal=16)):
            dp.check(job,edit)
        self.assertEqual(locate.call_count,2)
        self.assertEqual(edit["lid_hold"]["metrics"]["horizontal"],16)
        self.assertEqual(edit["operations"],[jaw])
        self.assertTrue(dp.held_pixels(edit,(720,340),frames)[130,641])
        self.assertNotIn("lid_action",edit)
        self.assertNotIn("landmarks",edit)
        with self.assertRaisesRegex(ValueError,"底稿已变化"):
            dp.check(job,dict(edit,sha256="invalid"))

    def test_preflight_stable_fingerprint_and_output_checks(self):
        ruling=arb.validate_resolution(json.dumps(self.raw),self.job)
        plan=guard.plan(self.job,[dict(self.last,arbitration=ruling)])
        self.assertEqual(plan["controls"],{"颏底":1,"平颏":1})
        with patch("chin_fit.measure",return_value=self.ref),patch("sheet_guard.frames",return_value=[(120,10,200),(360,10,200),(600,10,200)]):
            dp.check(self.job,plan)
            self.assertGreater(plan["checklist"][0]["value"],0)
            signature=plan["plan_hash"]
            dp.check(self.job,plan)
            self.assertEqual(signature,plan["plan_hash"])
            with self.assertRaises(ValueError):
                dp.verify(plan,{"颏底":{"正面":10}},dict(requested=2,gain=2))
            with self.assertRaises(ValueError):
                dp.verify(plan,{"颏底":{"正面":10,"斜侧":10}},dict(requested=0,gain=0))

    def test_bounded_step_uses_minimum_without_overriding_strength(self):
        import chin_fit
        ref=dict(head=634.153,width=133.329)
        edit=dict(operations=[op(amount=.5)])
        result=chin_fit.width_solution(ref,ref,edit,1)
        self.assertAlmostEqual(result["preferred"],1.7442544)
        self.assertAlmostEqual(result["step"],1.902459)
        self.assertLess(result["step"],result["maximum"])
        self.assertEqual(chin_fit.width_step(ref,ref,edit,1),result["step"])
        for sign in (1,-1):
            with self.subTest(direction=sign):
                origin=dict(head=200.,width=34.)
                current=dict(origin,width=34.+sign*6.)
                self.assertAlmostEqual(chin_fit.width_step(current,origin,edit,sign),sign*.6)
                with self.assertRaisesRegex(ValueError,"剩余"):
                    chin_fit.width_step(dict(origin,width=34.+sign*7.),origin,edit,sign)
        with self.assertRaisesRegex(ValueError,"授权"):
            chin_fit.width_step(dict(head=200,width=22),None,dict(operations=[op(amount=.25)]),1)

    def _checked(self,ops,width=44.6,locks=(),**extra):
        raw=dict(self.raw,ops=ops,locks=list(locks))
        ruling=arb.validate_resolution(json.dumps(raw),self.job)
        last=dict(self.last,arbitration=ruling,**extra)
        plan=guard.plan(self.job,[last])
        with patch("chin_fit.measure",return_value=dict(self.ref,width=width)),patch("sheet_guard.frames",return_value=[(120,10,200),(360,10,200),(600,10,200)]):
            dp.check(self.job,plan)
            stamp=plan["plan_hash"]
            dp.check(self.job,plan)
            self.assertEqual(plan["plan_hash"],stamp)
        self.assertEqual(ruling["ops"],ops)
        return plan

    def test_defer_only_width_and_keep_flattening(self):
        for width,locks in [(44.6,[]),(33,["锁定颏底截宽"])]:
            plan=self._checked(self.raw["ops"],width,locks)
            self.assertEqual(plan["controls"],{"平颏":1})
            self.assertEqual([r["op"] for r in plan["checklist"]],["压平"])
            self.assertEqual(plan["width_solution"]["step"],0.)
            self.assertEqual(plan["deferred"][0]["operation"],op())
            self.assertTrue(dp.repeated_subset(plan,[{"local_edit":plan}]))
            self.assertFalse(dp.repeated_subset(plan,[{}]))
            self.assertNotIn("末端稍展",plan["reasons"])

    def test_stop_on_empty_or_dependent_remainder(self):
        with self.assertRaisesRegex(ValueError,"没有可独立"):
            self._checked([op()])
        with self.assertRaisesRegex(ValueError,"仍依赖"):
            self._checked([op(),op(op="压平",detail="展宽颏底后压平")])
        with self.assertRaisesRegex(ValueError,"复核定位"):
            self._checked([op(),op(part="下颌角",op="转角",detail="明确耳下转角")],
                          region_routes=[dict(region="颏底",owner="颏底",view="正面",box=[0,0,5,5],id="A")])

    def test_frozen_part_excluded_before_landmark_search(self):
        plan=self._checked([op(),op(part="眼睑",op="曲面",detail="平滑上睑")],33,frozen=["眼睑"])
        self.assertEqual(plan["zones"],["颏底"])
        self.assertEqual(plan["frozen"],["眼睑"])
        self.assertEqual(plan["deferred"][0]["operation"]["part"],"眼睑")
        self.assertNotIn("landmarks",plan)

    def test_missing_defect_and_frozen_parts(self):
        ruling=arb.validate_resolution(json.dumps(self.raw),self.job)
        with self.assertRaisesRegex(ValueError,"耳廓"):
            guard.plan(self.job,[dict(self.last,arbitration=ruling,blind={"surface_issues":["斜侧耳屏层次浅"]})])
        with self.assertRaisesRegex(ValueError,"冻结"):
            guard.plan(self.job,[dict(self.last,arbitration=ruling,frozen=["颏底"])])

    async def test_unchanged_eyes_require_specific_views_and_two_negative_readings(self):
        claims=["正面、斜侧上睑外角悬挑","耳轮分叉不清"]
        claims_data=[dict(region="眼睑",view=v,changed=0,report="本轮首次报告",before="x",after="x") for v in ("正面","斜侧")]
        def verdict(status):
            return {v:dict(status=status,landmark="外眦",evidence="上睑与下睑交会处没有超出") for v in ("正面","斜侧")}
        for decisions,unresolved in ((["absent","absent"],False),(["confirmed"],False),
                                      (["absent","confirmed"],True),(["uncertain"],True)):
            event=dict(self.last,issues=["原否决"],blind=dict(surface_issues=claims))
            with patch.object(guard,"compare",return_value=claims_data),patch.object(engine,"log"),patch.object(engine,"invoke",AsyncMock(side_effect=list(map(verdict,decisions)))) as check:
                await engine._check_regions(dict(self.job,used=1),self.last,event)
                self.assertEqual(check.await_count,len(decisions))
            self.assertEqual(bool(event.get("unresolved")),unresolved)
            self.assertEqual(event["issues"][0],"原否决")
            self.assertEqual(bool(event.get("frozen")),decisions==["absent","absent"])
            self.assertEqual(event["scores"][1],82)

    async def test_missing_profile_not_accepted(self):
        with patch.object(agents.Client,"call",AsyncMock(return_value=('{"正面":{}}',None))):
            with self.assertRaises(ValueError):
                await agents.eyelid_evidence("a","b",["外眼角悬挑"],["正面","斜侧"])
