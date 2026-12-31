from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock,patch

import sheet_arbitration as arb
import sheet_guard as guard
import drawing_plan


def row(part,op,detail,amount=.5,views=("正面","斜侧")):
    return dict(part=part,op=op,detail=detail,amount=amount,views=list(views))


class GeometryArbitration(IsolatedAsyncioTestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.job=dict(mode="full",target="head",i=0,dir=folder.name,drawing_limit=4,
                      brief="颏底短平而有宽度，下颌角明确",spec={"traits":{}},threshold=90)
        for name in ("one.png","identity.png"):
            (self.root/name).write_bytes(name.encode())
        self.job["body_identity"]=sha256(b"identity.png").hexdigest()
        self.ev=dict(file="one.png",hash=sha256(b"one.png").hexdigest(),note="颏底圆",
                     fix="正面加宽颏底",issues=["头部待修"],scores=[91,84,90,90,90])
        self.width=row("颏底","展宽","仅将颏底末端向两侧稍展")
        self.arc=row("颏底","压平","将末端修成短平底")
        self.jaw=row("下颌角","转角","在原颌宽内明确耳下转角，理顺下颌支转入颌体后向颏部内收的折向。",.8)
        self.bad=row("颏底","收窄","收窄颏底")
        self.ruling=dict(decision="resolve",view="正面",evidence="颏底末端偏圆",fix="正面略展宽并压平颏底",
                         ops=[self.width,self.arc,self.jaw],locks=["锁定下颌整体宽度、眼距及侧面投影"])

    def test_path_and_size_are_independent(self):
        for text in (self.jaw["detail"],"沿下颌线朝下巴逐渐收束","从耳下到颏部的内收走向","下颌角转折后向颏底斜向内收"):
            with self.subTest(text=text):
                self.assertNotIn("颏底",guard.controls(text))
                self.assertEqual(arb.directions(text)["下颌走向"],{-1})
                self.assertFalse(arb.conflicts(text,"正面颏底展宽"))
                self.assertTrue(arb.conflicts(text+"并收窄颏底","颏底展宽"))
        self.assertTrue(arb.conflicts("颌体向颏部内收","下颌线朝颏部外扩"))
        self.assertTrue(arb.conflicts("颏底压平","改圆颏底"))
        self.assertFalse(arb.conflicts("颏底压平","收窄颏底"))
        self.assertFalse(arb.conflicts("明确颧峰的外展转折","收窄颧宽"))
        self.assertTrue(arb.conflicts("外展颧弓","收窄颧宽"))
        self.assertTrue(arb.conflicts("外扩下颌角","收窄下颌角"))

    def test_history_and_summary_without_side_effects(self):
        r=arb.validate_resolution(json.dumps(self.ruling),self.job)
        self.assertEqual(r["geometry"][0]["axes"],{"颏底宽度":[1]})
        self.assertEqual(r["geometry"][1]["axes"],{"颏底弧度":[1]})
        self.assertEqual(r["geometry"][2]["paths"][0]["destination"],"颏部")
        self.assertEqual(r["ops"],self.ruling["ops"])
        self.assertEqual(drawing_plan.normalize(r),{"颏底":1,"平颏":1,"转角":1})

    async def resolve(self,replacements,**extra):
        first=dict(self.ruling,ops=[self.bad,self.arc,self.jaw])
        second=dict(decision="resolve",view="正面",evidence="图1短平段比图2窄",ops=replacements)
        second.update(extra)
        call=AsyncMock(side_effect=[(json.dumps(a),"") for a in (first,second)])
        with patch.object(arb.Client,"call",call):
            result=await arb.resolve(self.job,self.ev)
        self.assertEqual(call.await_count,2)
        self.assertEqual(call.await_args_list[0].args[1],call.await_args_list[1].args[1])
        return result

    async def test_replan_only_conflict_retains_other_rows_and_locks(self):
        result=await self.resolve([self.width])
        self.assertEqual(result["decision"],"resolve")
        self.assertEqual(result["ops"],self.ruling["ops"])
        self.assertEqual(result["locks"],self.ruling["locks"])
        self.assertEqual(result["replan"]["retained"],[self.arc,self.jaw])
        self.assertNotIn("收窄颏底",result["fix"])
        self.assertEqual(self.ev["issues"],["头部待修"])

    async def test_uncertain_or_unauthorized_never_sent_to_artist(self):
        for ops,extra in [([],dict(decision="uncertain")),([self.bad],{}),
                          ([dict(self.width,amount=.85)],{}),([self.jaw],{}),
                          ([dict(self.width,views=["正侧"])],{}),
                          ([self.width],dict(locks=[])),([self.width,self.arc],{})]:
            result=await self.resolve(ops,**extra)
            self.assertEqual(result["decision"],"uncertain")
            self.assertEqual(result["fix"],"")

    async def test_invalid_input_does_not_retry(self):
        raw=dict(self.ruling,ops=[dict(self.bad,amount=5)])
        with patch.object(arb.Client,"call",AsyncMock(return_value=(json.dumps(raw),""))) as call:
            with self.assertRaises(ValueError):
                await arb.resolve(self.job,self.ev)
            self.assertEqual(call.await_count,1)

    async def test_hash_check_after_second_review(self):
        first=dict(self.ruling,ops=[self.bad,self.arc])
        async def answer(prompt,files,timeout):
            if "只重规划" in prompt:
                files[0].write_bytes(b"changed")
            return json.dumps(first),""
        with patch.object(arb.Client,"call",AsyncMock(side_effect=answer)):
            with self.assertRaisesRegex(ValueError,"来源与记录不符"):
                await arb.resolve(self.job,self.ev)
