import json
from pathlib import Path
import subprocess
import sys
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch, AsyncMock
import numpy as np
import sheet_arbitration as ar
import sheet_guard
import engine
import agents


class Arbitration(IsolatedAsyncioTestCase):
    def test_review_worker_can_start_before_geometry_modules(self):
        # A shared test interpreter can hide an import cycle behind a prior
        # engine import. A standalone review worker starts without that cache.
        subprocess.run([sys.executable, "-B", "-c",
                        "from sheet_arbitration import scope; assert 'adjustable' in scope({})"],
                       cwd=Path(ar.__file__).parent, check=True, timeout=30)

    def setUp(self):
        self.job = dict(brief="下颌角明确，颏底短平而有宽度", spec=dict(traits={"face_shape":"defined"}),
                        i=0, mode="full", target="head", threshold=90, drawing_limit=4, used=1)
        self.row = dict(file="b.png", hash="second", note="颏底偏尖", fix="适度加宽并压平颏底",
                        scores=[93]*5, score=93, issues=["同角色跨版本身份未通过 · 后移并收尖颏部"],
                        version_review=dict(fix="后移并收尖颏部",approved=False), fatal=[])
        self.fix = "正面稍展宽颏底，斜侧保持整体颌宽，正侧恢复鼻唇颏原有投影"
        self.ruling = dict(decision="resolve", view="正面", evidence="颏端过尖，侧面前移", fix=self.fix)

    def test_orthogonal_controls_and_unresolved_conflicts(self):
        self.assertEqual(ar.conflicts("后移并收尖颏部","压平颏底"),["颏底形态"])
        self.assertEqual(ar.conflicts("后移颏尖","加宽颏底"),[])
        self.assertEqual(ar.scope(dict(brief="自然",spec={}))["adjustable"],{})
        self.assertIn("颏底",ar.scope(self.job)["adjustable"])
        self.assertTrue(ar.requires_resolution(self.job,self.row))
        self.assertEqual(ar.validate_resolution(json.dumps(self.ruling),self.job)["fix"],self.fix)
        for bad in ("正面收尖颏部","正面加宽颏底，斜侧缩窄颏底","无","调整轮廓"):
            with self.assertRaises(ValueError):
                ar.validate_resolution(json.dumps(dict(self.ruling,fix=bad)),self.job)

    @patch("engine.log")
    async def test_arbitration_never_changes_verdict_or_leaks_disputed_prompt(self,log):
        with patch.object(engine,"invoke",AsyncMock(return_value=self.ruling)):
            await engine._arbitrate(self.job,self.row)
        self.assertTrue(engine.hard_failures(self.job,self.row))
        self.assertFalse(self.row["version_review"]["approved"])
        self.assertEqual(engine.revision_feedback(self.job,self.row),self.fix)
        self.assertEqual(self.row["score"],93)
        self.assertIsNone(sheet_guard.plan(dict(self.job,fix=self.fix),[self.row]))
        self.row.pop("version_review")
        local = sheet_guard.plan(dict(self.job,fix=self.fix),[self.row])
        self.assertNotIn("收尖",str(local))

    @patch("engine.log")
    async def test_missing_arbitration_and_budget(self,log):
        with patch.object(engine,"invoke",AsyncMock(side_effect=ValueError("缺视角"))) as call:
            await engine._arbitrate(dict(self.job,used=4),self.row)
            call.assert_not_awaited()
            await engine._arbitrate(self.job,self.row)
            self.assertTrue(self.row["unresolved"])
            self.assertEqual(self.row["arbitration"]["decision"],"uncertain")
            call.assert_awaited_once()

    @patch("engine.log")
    async def test_grade_drop_only_triggers_comparison(self,log):
        previous = dict(self.row, file="a.png",scores=[93,93,93,93,93])
        row = dict(self.row,issues=[],scores=[93,93,93,89,93])
        row.pop("version_review")
        row["regression"] = sheet_guard.regression(self.job,[previous],row)
        self.assertIn("93→89",str(row["regression"]))
        stable=dict(decision="stable",view="正面",evidence="下颌转角连续，未见新增断层",fix="")
        with patch.object(engine,"invoke",AsyncMock(return_value=stable)):
            await engine._visual_check(self.job,previous,row)
        self.assertFalse(engine.hard_failures(self.job,row))
        plan=sheet_guard.plan(dict(self.job,fix=self.fix),[previous,row])
        self.assertNotIn("restore",plan)
        worse=dict(stable,decision="worse",fix="平滑下颌角",evidence="下颌角新出现台阶")
        with patch.object(engine,"invoke",AsyncMock(return_value=worse)):
            await engine._visual_check(self.job,previous,row)
        self.assertTrue(engine.hard_failures(self.job,row))
        self.assertNotIn("restore",sheet_guard.plan(dict(self.job,fix=self.fix),[previous,row]))

    def test_actual_region_and_view_must_support_a_visual_veto(self):
        diffs=[np.zeros((100,100),dtype=int) for _ in range(3)]
        diffs[1][10:20,10:20]=25
        data=dict(decision="worse",view="正面",evidence="眼睑新增锐折",fix="平顺上睑",box=[100,100,200,200])
        self.assertEqual(ar.visual_result(json.dumps(data),[],diffs)["decision"],"uncertain")
        data["view"]="斜侧"
        self.assertEqual(ar.visual_result(json.dumps(data),[],diffs)["decision"],"worse")
        for bad in ([0,0,1000,1000],[-1,0,100,100],[0,0,0,0]):
            with self.assertRaises(ValueError):
                ar.visual_result(json.dumps(dict(data,box=bad)),[],diffs)

    def test_identity_grade_still_blocks(self):
        for scores in ([90,74,90,90,90],[83]*5):
            vote=agents.version_grade(json.dumps(dict(scores=scores,same_identity=True,blocking=False,
                                                      note="形态差异",fix=self.fix)))
            self.assertFalse(vote["approved"])

    def test_body_face_scope_uses_measured_head_and_excludes_torso(self):
        job=dict(self.job,target="body",fix="调整颏底")
        row=dict(self.row,issues=[],version_review={},measure={"head_pct":14})
        plan=sheet_guard.plan(job,[row])
        self.assertEqual(plan["zones"],["面部轮廓"])
        self.assertEqual(plan["head_fraction"],.14)
        frames=[(160,20,900),(480,20,900),(800,20,900)]
        boxes=list(sheet_guard.masks((960,960),frames,plan["zones"],"body",plan["head_fraction"]))
        self.assertEqual(len(boxes),3)
        self.assertTrue(all(0 < box[1] < box[3] < 170 for _,_,box,_ in boxes))
        self.assertTrue(sheet_guard.plan(job,[dict(row,measure={})])["whole"])
        self.assertTrue(sheet_guard.plan(job,[dict(row,fix="调整下颌和肩宽")])["whole"])

    def test_direction_respects_negation_and_error_removal(self):
        fix="消除尺度校正后仍存在的颌体外扩，在原颌宽内收紧耳下转角过渡，不单独前推或后缩颏尖"
        self.assertEqual(ar.directions(fix)["下颌宽度"],{-1})
        self.assertNotIn("颏尖投影",ar.directions(fix))
        self.assertFalse(ar.conflicts(fix))
        self.assertTrue(ar.conflicts(fix,"外扩下颌角"))
        self.assertFalse(ar.conflicts("收窄颏底","不再加宽颏底"))
        self.assertTrue(ar.conflicts("压平颏底","后移并收尖颏部"))

    def test_vetoed_candidate_is_not_a_base_but_stays_image_one(self):
        from hashlib import sha256
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import artist
        with TemporaryDirectory() as directory:
            root=Path(directory)
            names=["draft.png","design-reference.png","identity.png"]
            hashes=[sha256(name.encode()).hexdigest() for name in names]
            for n in names:
                (root/n).write_bytes(n.encode())
            row=dict(self.row,i=0,file=names[0],hash=hashes[0],arbitration=dict(self.ruling,hashes=hashes))
            job=dict(self.job,dir=directory,events=[row],fix=self.fix,design_reference=dict(sha256=hashes[1]),
                     body_identity=hashes[2])
            job["local_edit"]=sheet_guard.plan(job,[row])
            self.assertEqual(job["local_edit"]["sha256"],hashes[1])
            self.assertEqual(job["local_edit"]["file"],"design-reference.png")
            self.assertNotEqual(job["local_edit"]["sha256"],row["hash"])
            self.assertEqual([x.name for x in artist.input_images(job)],names)
            row["arbitration"]["hashes"]=hashes[::-1]
            with self.assertRaisesRegex(ValueError,"仲裁附件"):
                artist.input_images(job)


class LocalVetoRepair(IsolatedAsyncioTestCase):
    def test_nonfatal_corner_rebuild_needs_independent_views_and_exact_operations(self):
        row=dict(self.row,fatal=[],arbitration=self.ruling)
        ops=[self.op]
        self.assertEqual(sheet_guard.rebuild_scope(self.job,row,ops),{"眼睑":sorted(ar.VIEWS)})
        for change in (dict(same_identity=False),dict(unresolved=True),
                       dict(measure=dict(touches_edge=True,views_separated=True)),
                       dict(blind=dict(surface_issues=["正侧外眼角上睑尖片悬挑"])),
                       dict(arbitration=dict(self.ruling,hashes=["other","identity"]))):
            self.assertFalse(sheet_guard.rebuild_scope(self.job,dict(row,**change),ops))
        self.assertFalse(sheet_guard.rebuild_scope(self.job,row,[dict(self.op,amount=1)]))
        self.assertFalse(sheet_guard.rebuild_scope(self.job,dict(self.row,arbitration=self.ruling),
                                                  [*ops,dict(part="上面部",op="曲面")]))

    def test_joint_reconstruction_requires_all_operators(self):
        import drawing_plan as dp
        front=["正面","斜侧"]
        eye,ear=self.op,dict(part="耳廓",op="曲面",views=["斜侧","正侧"])
        jaw=dict(part="下颌角",op="转角",views=front)
        cheek=dict(part="颧颊",op="曲面",views=front,detail="强化高位颧峰的转面")
        ops=[eye,ear,cheek,jaw,*[dict(part="颏底",op=op,views=front) for op in ("展宽","压平")]]
        points=[dict(part=o["part"],view=v,inner_only=True) for o in (eye,ear) for v in o["views"]]
        edit=dict(self.edit,local_veto={"眼睑":eye["views"]},orbit_preview=True,landmarks=points,
                  angular_planes=True,facial_planes=1,reconstruction="fit",relief_version=1,
                  attribution_version=1,lid_plan=eye["lid"],operations=ops)
        self.assertTrue(dp.can_reconstruct(edit))
        for change in (dict(angular_planes=False),dict(attribution_version=0),dict(surface_lock=True),
                       dict(landmarks=points[:-1]),dict(landmarks=points[:-1]+[dict(points[-1],inner_only=False)]),
                       dict(operations=[*ops,dict(cheek,part="上面部")]),
                       dict(operations=[eye,dict(cheek,views=["正侧"])]),
                       dict(operations=[eye,dict(cheek,detail="弱化颧颊转折")])):
            self.assertFalse(dp.can_reconstruct(dict(edit,**change)))
        stamp=dp.fingerprint(edit)
        self.assertEqual(stamp,dp.fingerprint(dict(edit,plan_hash=stamp)))
        self.assertNotEqual(stamp,dp.fingerprint(dict(edit,operations=ops[:-1])))

    def setUp(self):
        self.job=dict(i=0,mode="full",target="head",threshold=90,drawing_limit=4,
                      body_identity="identity",spec=dict(age=27),used=0,chin_target={"width":25})
        self.row=dict(i=0,file="01-shape.png",hash="first",same_identity=True,score=83.1,
                      note="外眼角收口",fix="正面斜侧正侧回收外眼角尖片",issues=[],
                      fatal=["三视角的上睑外侧超出外眦，形成尖锐细长硬线"],
                      measure=dict(views_separated=True,touches_edge=False),
                      blind=dict(age=17,surface_issues=["正面、斜侧及正侧外眼角上睑尖片悬挑"]))
        self.op=dict(part="眼睑",op="曲面",views=list(ar.VIEWS),lid=dict(corner="回收悬挑"))
        self.ruling=dict(decision="resolve",ops=[self.op],hashes=["first","identity"],evidence="三视角悬挑")
        self.edit=dict(sha256="first",geometry_lock=dict(sha256="first"),operations=[self.op])

    async def test_local_veto_requires_matching_views_identity_and_bound_plan(self):
        with patch.object(engine,"invoke",AsyncMock(return_value=self.ruling)) as call,patch.object(engine,"log"):
            await engine._arbitrate(self.job,self.row)
            call.assert_awaited_once()
        self.assertEqual(self.row["local_veto"],{"眼睑":sorted(ar.VIEWS)})
        self.assertEqual(self.row["score"],83.1)
        self.assertEqual(engine.hard_failures(self.job,self.row),self.row["fatal"])
        sheet_guard.veto_plan(self.job,self.row,self.edit)
        for change in (dict(operations=[]),dict(geometry_lock=None),dict(sha256="other"),
                       dict(operations=[dict(self.op,views=["正面"])])):
            with self.assertRaises(ValueError):
                sheet_guard.veto_plan(self.job,self.row,dict(self.edit,**change))
        self.ruling["hashes"].reverse()
        with self.assertRaises(ValueError):
            sheet_guard.veto_plan(self.job,self.row,self.edit)

    async def test_global_rejection_or_mismatch_never_uses_local_permission(self):
        for change in (dict(same_identity=False),dict(fatal=["裁切","正侧上睑外眦尖片"]),
                       dict(fatal=["正面眼睑悬挑，且与身份不符"]),dict(fatal=["正侧眼睑结构不明"]),
                       dict(blind=dict(surface_issues=["斜侧上睑尖片悬挑"])),dict(unresolved=True),
                       dict(measure=dict(views_separated=False,touches_edge=True))):
            row=dict(self.row,**change)
            self.assertFalse(sheet_guard.local_veto(self.job,row))
            with patch.object(engine,"invoke",AsyncMock()) as call:
                await engine._arbitrate(self.job,row)
                call.assert_not_awaited()
            with self.assertRaises(ValueError):
                sheet_guard.veto_plan(self.job,row,None)

    async def test_identity_loss_is_not_an_age_change(self):
        event=dict(hash="new",same_identity=False,blind=dict(age=22),issues=["身份否决"])
        with patch.object(engine,"log"),patch.object(engine,"invoke",AsyncMock()) as call:
            await engine._check_age(self.job,self.row,event)
            call.assert_not_awaited()
        self.assertTrue(event["unresolved"])
        self.assertIn("身份未确认",event["age_audit"]["reason"])
        self.assertEqual(event["age_audit"]["raw"],[17,22])
        self.assertEqual(event["issues"][0],"身份否决")
