from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

import agents
import artist
import engine
import sheet_guard as guard


FRAMES = [(210, 20, 400), (630, 20, 400), (1050, 20, 400)]


def png(value):
    buf = BytesIO()
    Image.new("RGB", (1260, 520), (value, value, value)).save(buf, "PNG")
    return buf.getvalue()


class Guard(IsolatedAsyncioTestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.job = dict(dir=folder.name, target="head", mode="full", i=0, fix="下睑包覆",
                        drawing_limit=4, used=2, threshold=90)
        self.old = self.write("old.png", png(99), ["正面下睑过薄"])
        self.plan = guard.plan(self.job, [self.old])
        frames = patch.object(guard, "frames", return_value=FRAMES)
        self.frames = frames.start()
        self.addCleanup(frames.stop)

    def write(self, name, data, defects):
        (self.root/name).write_bytes(data)
        return dict(file=name, hash=sha256(data).hexdigest(), blind=dict(surface_issues=defects),
                    issues=["白模曲面需返修：" + msg for msg in defects], score=92)

    def test_local_stage_zero_reuses_only_verified_current_sheet(self):
        self.assertEqual(self.plan["zones"], ["眼睑"])
        self.assertEqual(artist.input_images(dict(self.job, local_edit=self.plan)), [self.root/"old.png"])
        for extra in [dict(fatal=["裁切"]), dict(issues=["差异审查"])]:
            self.assertIsNone(guard.plan(self.job, [dict(self.old, **extra)]))
        wide = guard.plan(self.job, [dict(self.old, fix="调整眼距")])
        self.assertTrue(wide["whole"])
        self.assertEqual(wide["sha256"], self.old["hash"])
        self.assertIsNone(guard.plan(dict(self.job, fix=""), [self.old]))
        (self.root/"old.png").write_bytes(png(110))
        with self.assertRaisesRegex(ValueError, "底稿"):
            guard.protect(self.job, self.plan, png(111))

    def test_eye_edit_does_not_touch_either_ear_or_the_rest_of_the_sheet(self):
        data, proof = guard.protect(self.job, self.plan, png(109))
        self.assertEqual(proof["outside"], 0)
        self.assertEqual(proof["output"], sha256(data).hexdigest())
        with Image.open(BytesIO(data)) as image:
            changed = np.any(np.asarray(image) != 99, axis=2)
            for cx, top, h in FRAMES:
                self.assertTrue(changed[top:top+h, cx-200:cx+200].any())
            self.assertFalse(changed[:180].any())
            self.assertFalse(changed[315:].any())
        event = self.write("new.png", data, ["斜侧耳屏不清"])
        event["local_edit"] = proof
        rows = guard.compare(self.job, self.old, event)
        ears = [r for r in rows if r["region"] == "耳廓"]
        self.assertEqual(len(ears), 4)
        self.assertTrue(all(r["changed"] == 0 and r["report"] == "本轮首次报告" for r in ears))

    def test_reject_drift_discontinuity_and_unchanged_donor(self):
        with self.assertRaisesRegex(guard.SheetIssue, "没有可见改动"):
            guard.protect(self.job, self.plan, png(99))
        with self.assertRaisesRegex(guard.SheetIssue, "边界"):
            guard.protect(self.job, self.plan, png(219))
        self.frames.side_effect = [FRAMES, [(x+60,y,h) for x,y,h in FRAMES]]
        with self.assertRaisesRegex(guard.SheetIssue, "漂移"):
            guard.protect(self.job, self.plan, png(108))

    @patch("engine.log")
    async def test_conflict_never_cancels_a_veto_or_retries_without_evidence(self, log):
        data, proof = guard.protect(self.job, self.plan, png(110))
        for both in (True, False):
            event = self.write("new.png", data, ["斜侧耳甲较浅"])
            event["local_edit"] = proof
            vote = {"R1": dict(status="both" if both else "absent",owner="耳廓",landmark="耳屏",box=[400,400,600,600],view="斜侧",evidence="耳甲前缘")}
            with patch.object(engine, "invoke", AsyncMock(return_value=vote)) as check:
                await engine._check_regions(self.job, self.old, event)
                check.assert_awaited_once()
            self.assertEqual(bool(event.get("unresolved")), not both)
            self.assertEqual(event["score"], 92)
            self.assertIn("白模曲面需返修：斜侧耳甲较浅", event["issues"])
        cleared = self.write("other.png", png(99), [])
        await engine._check_regions(self.job, self.old, cleared)
        self.assertTrue(cleared["unresolved"])
        self.assertIn("未变", cleared["issues"][0])

    async def test_dispute_requires_a_specific_view(self):
        with patch.object(agents.Client, "call", AsyncMock(return_value=(
            '{"耳廓":{"both":true,"view":"不明","evidence":"不可见"}}', None
        ))):
            with self.assertRaises(ValueError):
                await agents.verify_regions("a", "b", ["耳廓"])

    def test_joint_plan_includes_face_grade_and_all_blind_findings(self):
        old = dict(self.old, scores=[93,85,91,94,96],
                   fix="保持眼距和鼻部，外展颧弓，强化下颌角，略加宽并压平颏底。",
                   blind={"surface_issues":["正面下睑过薄","斜侧耳甲缺层次"]})
        plan = guard.plan(self.job, [old])
        self.assertEqual(set(plan["zones"]), {*guard.FACE,"眼睑","耳廓"})
        self.assertEqual(plan["controls"], {"颧颊":1,"转角":1,"颏底":1,"平颏":1})
        _, proof = guard.protect(self.job, plan, png(107))
        self.assertEqual(proof["outside"],0)
        self.assertTrue(all(all(c.values()) for c in proof["coverage"].values()))
        self.assertTrue(all(0 < v < 8 for v in proof["displacement"].values()))

    def test_face_only_edit_preserves_ears_and_eyes(self):
        old = dict(self.old, scores=[93,88,90,94,96], issues=[], blind={}, fix="加宽颏底，加强下颌角，略外展颧弓")
        plan = guard.plan(self.job,[old])
        data,proof = guard.protect(self.job, plan, png(104))
        self.assertEqual(set(plan["zones"]), set(guard.FACE))
        with Image.open(BytesIO(data)) as im:
            diff = np.any(np.asarray(im)!=99,axis=2)
            for _,name,(a,b,c,d),w in guard.masks(im.size,FRAMES,["眼睑","耳廓","唇部","鼻部"],"head"):
                self.assertFalse(diff[b:d,a:c][w>0].any(), name)
        self.assertTrue(all(proof["coverage"]["颏底"].values()))

    def test_restore_reference_is_verified_and_does_not_replace_latest_image(self):
        base = dict(self.old,scores=[95,94,94,94,94])
        prev = dict(self.write("mid.png",png(103),[]),scores=base["scores"])
        current = dict(self.write("next.png",png(108),["正面下睑过薄"]),scores=[95,87,94,94,94])
        history = [base,prev,current]
        current["regression"] = guard.regression(self.job,history[:-1],current)
        self.assertIn("眼睑",current["regression"]["reopened"])
        plan = guard.plan(self.job,history)
        job = dict(self.job,local_edit=plan)
        self.assertEqual(artist.input_images(job),[self.root/"mid.png",self.root/"next.png"])
        (self.root/"mid.png").write_bytes(png(111))
        with self.assertRaises(ValueError):
            artist.input_images(job)

    def test_unknown_or_negative_direction_does_not_apply_displacement(self):
        for request in ("不要加宽颏底","保持下颌角和颏底宽度","观察下巴","无"):
            self.assertEqual(guard.controls(request),{})
        self.assertEqual(guard.controls("收窄下巴"),{"颏底":-1})
        self.assertTrue(guard.declining([dict(score=90,scores=[90,n]) for n in [94,90,88]]))
        self.assertFalse(guard.declining([dict(score=90,scores=[90,n]) for n in [94,90,91]]))

    def test_qualified_preservation_and_explicit_width(self):
        for phrase in ("增加颏底宽度","颏底宽度稍微增加","微扩颏底","略展宽下巴","将颏底修为略宽的短平底"):
            self.assertEqual(guard.controls(phrase).get("颏底"),1,phrase)
        for phrase in ("正面保持现有眼距并增加颏底宽度","正侧：锁定鼻唇投影，正面微扩颏底"):
            plan=guard.plan(self.job,[dict(self.old,fix=phrase)])
            self.assertFalse(plan.get("whole"))
            self.assertTrue(plan["preserve"])
            self.assertEqual(plan["controls"]["颏底"],1)
        for phrase in ("正面禁止加宽颏底","正面颏底宽度保持不变","正面不展宽颏底","加宽颏底，缩窄颏底"):
            self.assertNotIn("颏底",guard.controls(phrase))

    def test_temple_direction_and_gender_do_not_unlock_cranium(self):
        row=dict(self.old,fix="缩短外眦向太阳穴延伸的尖梢，正面保持现有眼距",
                 issues=["盲审：看起来不像女性，请强化女性的骨相与体型特征。"])
        plan=guard.plan(self.job,[row])
        self.assertFalse(plan.get("whole"))
        self.assertIn("眼睑",plan["zones"])
        self.assertTrue(set(guard.FACE).issubset(plan["zones"]))

    def test_whole_edit_inherits_verified_anchor_and_constraints(self):
        job=dict(self.job,body_identity="identity")
        row=dict(self.old,fix="调整眼距，增加颏底宽度")
        plan=guard.plan(job,[row])
        self.assertTrue(plan["whole"])
        self.assertTrue(plan["geometry_lock"])
        self.assertEqual(plan["controls"]["颏底"],1)
        with patch("chin_fit.measure",return_value={"origin":True}),patch("chin_fit.constrain",side_effect=guard.SheetIssue("突破基准")) as check:
            with self.assertRaisesRegex(guard.SheetIssue,"突破基准"):
                guard.protect(job,plan,png(102))
            self.assertEqual(check.call_args.kwargs["anchor"],{"origin":True})
        second=dict(self.write("second.png",png(103),[]),fix="加强下颌角",local_edit=plan)
        follow=guard.plan(job,[row,second])
        self.assertEqual(follow["geometry_lock"],plan["geometry_lock"])
        self.assertEqual(follow["file"],"second.png")
        (self.root/"old.png").write_bytes(png(112))
        with self.assertRaisesRegex(ValueError,"底稿"):
            guard.protect(job,follow,png(105))

    def test_fatal_does_not_clear_score_history_or_permit_unlocked_redraw(self):
        lock=dict(file="01-shape.png",sha256="first")
        rows=[dict(score=n,scores=[93,84,86,90,94],local_edit={"geometry_lock":lock}) for n in (89.8,86.7,84.2)]
        rows[-1]["fatal"]=["下颊网纹和接缝"]
        self.assertTrue(guard.declining(rows))
        self.assertTrue(guard.lost_lock(rows, None))
        self.assertTrue(guard.lost_lock(rows, dict(whole=True)))
        self.assertTrue(guard.lost_lock(rows, dict(geometry_lock=dict(lock,sha256="other"))))
        self.assertFalse(guard.lost_lock(rows, dict(whole=True,geometry_lock=lock)))
        self.assertFalse(guard.lost_lock([], None))
