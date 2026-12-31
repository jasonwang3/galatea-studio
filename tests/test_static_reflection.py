"""Offline regression and recovery cases. Never open a live review session."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import static_reflection as guard
import static_review as sr


def sample(round_, score):
    def vote(v):
        return dict(score=v, approved=v>=85, scores={"示例": v}, advice="局部检查")

    return dict(round=round_, face_shape=vote(score), identity=dict(review=vote(90),approved=True),
                specialists={k:vote(90) for k in sr.ATLAS},
                vision=dict(approved=True), panel_hashes=dict(head=str(round_)), fit={},
                projection=dict(face_shape={"0":{"rows":{}}}), geometry={},ratios={},
                failed=["脸型"] if score < 85 else [])


def answer():
    return dict(route="局部塑形", panel="head", cause="下巴平", evidence="第三轮斜侧下巴有折角",
                method="修正末端圆弧", check="斜侧切线", preserve="下颌长度",
                lesson="sculpture.repair", adjustments={"chin_arc":1.06})


class TrendTests(unittest.TestCase):
    def test_strict_declines_only(self):
        for values in ((91,90,90),(88,86,89),(84,84,79),(85,81)):
            self.assertIsNone(guard.assess([sample(i,v) for i,v in enumerate(values,1)]))
        rows=[sample(1,88),dict(geometry_rejected=True),sample(3,86),sample(4,82)]
        event=guard.assess(rows)
        self.assertEqual(event["rounds"],[1,3,4])
        self.assertEqual(event["trends"]["脸型"],[88,86,82])
        self.assertIn(guard.MEAN,event["trends"])

    def test_any_region_including_passing_one_and_rising_average(self):
        rows=[sample(1,75),sample(2,80),sample(3,82)]
        for i,row in enumerate(rows):
            row['specialists']['trunk']['score']=88-i
            row['panel_hashes']['trunk']=str(i)
        event=guard.assess(rows)
        self.assertEqual(event['trends'],{'躯干与肌肉':[88,87,86]})
        self.assertIn('muscles.trunk',event['lessons'])

    def test_changing_categories_can_still_lower_mean(self):
        rows=[sample(1,84),sample(2,83),sample(3,83)]
        rows[-1]["identity"]["review"]["score"]=89
        self.assertEqual(set(guard.assess(rows)["trends"]),{guard.MEAN})

    def test_identical_receipt_and_conflicting_scores_block_repair(self):
        rows=[sample(i,90-i) for i in (1,2,3)]
        for row in rows:
            row["review_inputs"]={"脸型专项":{"key":"same"}}
        self.assertEqual(guard.assess(rows)["route"],"复核审核一致性")

    def test_quantization_drift_is_not_permission_to_edit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[sample(i,88) for i in (1,2,3)]
            for i,row in enumerate(rows):
                row["specialists"]["trunk"].update(score=88-i,scores={"四肢体块":88-i})
                row["panel_hashes"].update(trunk=str(i),forearm="u",knee="k",calf="c",thigh="t")
                p=root/f"round-{i+1}/after/upperarm.png"
                p.parent.mkdir(parents=True)
                im=Image.new("RGB",(120,120))
                im.putpixel((2,2),(i,0,0))
                im.save(p)
                row["panel_hashes"]["upperarm"]=sr.flow.digest(p)
            event=guard.assess(rows,root)
            self.assertEqual(event["route"],"复核审核一致性")
            self.assertIn("四肢体块",event["uncertain"])

    def test_bad_recovery_plans_are_not_executed(self):
        rows=[sample(i,85-i) for i in (1,2,3)]
        rows[-1]["fit"]={"jaw":1.1}
        event=guard.assess(rows)
        for edit in ({"jaw":1.02},{"chin_arc":1.17},{"chin_arc":1.01,"tip_fit":1.02}):
            with self.assertRaises(ValueError):
                guard.decision(dict(answer(),adjustments=edit),sr.MENU,event)
        self.assertIsNone(guard.decision(dict(answer(),route="缺少算法"),sr.MENU,event))
        self.assertIsNone(guard.decision(dict(answer(),route="原因不明"),sr.MENU,event))


class Diagnosis(unittest.IsolatedAsyncioTestCase):
    async def test_new_method_uses_budget_and_knowledge_without_ordinary_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[sample(i,85-i) for i in (1,2,3)]
            for row in rows:
                folder=root/f"round-{row['round']}/after"
                folder.mkdir(parents=True)
                (folder/"head.png").write_bytes(bytes([row["round"]]))
                row["panel_hashes"]["head"]=sr.flow.digest(folder/"head.png")
            report=dict(attempts=rows,limit=4)
            with patch.object(guard.Client,"call",new_callable=AsyncMock) as ai, patch.object(sr.sculpt_agents,"propose") as ordinary:
                ai.return_value=(json.dumps(answer()),None)
                fit=await sr.diagnose(root/"head",root/"body",folder,report,None,root)
                self.assertEqual(fit,{"chin_arc":1.06})
                self.assertIn("[study/sculpture.repair@",ai.await_args.args[0])
                self.assertEqual(ai.await_count,1)
                ordinary.assert_not_awaited()
                self.assertEqual(len(report['attempts']),3)
            self.assertEqual(json.loads((root/'review.json').read_text())['attempts'][-1]['reflection']['control'],"chin_arc")

    async def test_replay_does_not_bypass_stop(self):
        rows=[sample(i,85-i) for i in (1,2,3)]
        for row in rows:
            row["panel_hashes"]={"head":"fixed"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(sr,"repair") as repair:
            root=Path(tmp)
            for _ in range(2):
                self.assertIsNone(await sr.diagnose(root/"h",root/"b",root,dict(attempts=rows),None,root))
            repair.assert_not_awaited()

    async def test_decline_is_checked_before_next_proposal_and_at_cap(self):
        from types import SimpleNamespace

        for cap, expected in [(3, "已到上限"), (4, "停止")]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                sheet=root/"final.png"
                sheet.write_bytes(b"x")
                digest=sr.flow.digest(sheet)
                guide=SimpleNamespace(face_outline=[1],portrait={})
                def make(folder,*args):
                    n=int(folder.parent.name[-1])
                    a=sample(n,85-n)
                    a["sha256"]=digest
                    return a
                with (
                    patch.object(sr,"register_pair",return_value=guide),
                    patch.object(sr.static_detail,"generate",return_value={"projection":{}}),
                    patch.object(sr.face_shape,"inspect",return_value={}),
                    patch.object(sr,"generate",side_effect=make),
                    patch.object(sr,"failures",return_value=["脸型"]),
                    patch.object(sr,"export"),
                    patch.object(sr.disputes, "arbitrate", new_callable=AsyncMock),
                    patch.object(sr,"judge",new_callable=AsyncMock) as judge,
                    patch.object(sr.sculpt_agents,"propose",side_effect=[
                        dict(design="a",adjustments={"cheek_fit":1.05}),
                        dict(design="b",adjustments={"tip_fit":1.1})
                    ]) as ordinary,
                    patch.object(guard.Client,"call",new_callable=AsyncMock) as ai,
                ):
                    status,note=await sr.run(root,sheet,sheet,(digest,digest),"female",
                                             "jp_anime","sample",lambda *args:None,limit=cap)
                    self.assertEqual(status,"failed")
                    self.assertEqual(judge.await_count,3)
                    self.assertEqual(ordinary.await_count,2)
                    ai.assert_not_awaited()
                    event=json.loads((root/"review.json").read_text())["attempts"][-1]["reflection"]
                    self.assertIn(expected,event["state"])
                    self.assertIn("连续两次降分",note)


class StableAxisTests(unittest.TestCase):
    def test_stable_clavicle_is_not_a_new_cause(self):
        rows = [sample(1, 86), sample(2, 87), sample(3, 89)]
        for i, a in enumerate(rows):
            a["specialists"]["trunk"].update(
                score=86.6 - i*.2, scores={"颈肩与锁骨": 84, "胸廓与背部": [88,87,87][i]})
            a["panel_hashes"]["trunk"] = str(i)
        event = guard.assess(rows)
        self.assertEqual(event["axis_scores"]["trunk"]["胸廓与背部"], [88,87,87])
        self.assertIsNone(guard.decision(dict(answer(), method="新增锁骨起伏", route="缺少算法",
                                             adjustments={}), {}, event))
        self.assertTrue(event["unverified_cause"])
        self.assertIn("clavicle", event["existing_controls"])
        self.assertIsNone(guard.decision(dict(answer(), adjustments={"clavicle": 1.02}), {}, event))
