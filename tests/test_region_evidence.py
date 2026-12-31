from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock,patch
import json

import numpy as np

import agents
import drawing_plan as plan
import region_evidence as proof
import sheet_guard as guard


class Attribution(IsolatedAsyncioTestCase):
    def setUp(self):
        self.claim="斜侧下唇下方至颏部前缘有台阶"
        self.q=dict(view="斜侧",region="唇部",claim=self.claim,box=[20,40,120,140],
                    neighbors={"颏底":{}},plate={"file":"detail.png"})
        self.cases={"R1":self.q}
        core=np.zeros((100,100),bool)
        core[20:60,30:70]=True
        self.patch=np.zeros_like(core)
        self.patch[71:76,61:65]=True
        self.supports={"R1":(core,{"颏底":self.patch})}
        self.row=dict(view="斜侧",owner="颏底",status="new",box=[600,700,660,770],
                      landmark="颏前缘",evidence="原稿连续，新稿多了一阶")

    def vote(self,**kw):
        return proof.validate(self.cases,{"R1":dict(self.row,**kw)},self.supports)

    def test_conflict_never_discards_an_independent_unchanged_finding(self):
        cases=dict(self.cases,R2=dict(self.q,region="颈根",claim="斜侧颈根截面有折线"))
        supports=dict(self.supports,R2=(np.ones((100,100),bool),{}))
        bad=dict(self.row,owner="颧颊")
        valid=dict(self.row,status="both",owner="颈根",landmark="颈根下方")
        answers={"R1":bad,"R2":valid}
        routes,blocked=proof.adjudicate(cases,answers,supports,self.cases,{"R1":bad})
        self.assertEqual([r["owner"] for r in routes],["颈根"])
        self.assertEqual(set(blocked),{"R1"})
        with self.assertRaises(ValueError):
            proof.adjudicate(cases,{"R2":valid},supports)

    def test_bilateral_attachment_claim_has_four_independent_source_boxes(self):
        boxes=[[400,100,500,300],[50,100,150,300]]
        claim="正面双耳上端和耳垂接缝有台阶"
        box=[20,70,530,330]
        crops=dict(proof._locations("耳廓","正面",claim,boxes,box,30))
        self.assertEqual(len(crops),4)
        self.assertEqual(crops["画面左耳上端"],[20,70,180,200])
        self.assertEqual(crops["画面右耳耳垂"],[370,200,530,330])
        self.assertEqual(list(proof._locations("耳廓","正侧",claim,boxes,box,30)),[(None,box)])
        self.assertEqual(list(proof._locations("耳廓","正面","右耳上端",boxes,box,30)),[(None,box)])
        sites={(claim,"正面","耳廓",k):dict(view="正面",owner="眼睑" if "上端" in k else "下颌角") for k in crops}
        self.assertEqual(guard._prior_sites([claim],"head",sites),{("眼睑","正面"),("下颌角","正面")})
        oversized=dict(self.row,box=[157,88,874,698])
        with self.assertRaisesRegex(ValueError,"过大"):
            self.vote(**oversized)

    def test_transfer_is_bound_to_two_registered_contributions(self):
        r=self.vote()[0]
        site={k:r[k] for k in ("id","owner","view","box")}
        cases={"R1":dict(self.q,registered=True,plate=dict(file="plate",sha256="h"))}
        answers={"R1":self.row}
        prev=dict(blind={"surface_issues":[self.claim]},region_routes=[r],region_answers=answers,
                  region_cases=cases,region_audit=proof.audit_boxes(cases,answers,self.supports))
        left=np.zeros((160,150,3),np.uint8)
        right=left.copy()
        right[111:116,81:85]=8
        mask=right[:,:,0]>0
        effects={"颏底":mask}
        def transfer(site=site,old=effects,current=effects):
            fields=[(1,p,(0,0,150,160),mask) for p in current]
            return proof._transfers({},prev,dict(review_sites=[site]),fields,old,current,left,right)
        with patch.object(guard,"source") as checked:
            routes=transfer()
            checked.assert_called_once_with({},cases["R1"]["plate"])
            self.assertEqual(routes[self.claim,"斜侧","唇部"]["pixels"],20)
            for change in (dict(site=dict(site,view="正面")),dict(old={}),
                           dict(current={"颏底":mask,"唇部":mask}),
                           dict(current={"颏底":np.roll(mask,20,axis=0)})):
                with self.subTest(change=list(change)),self.assertRaises(ValueError):
                    transfer(**change)
            prev["region_audit"]["R1"]["box"][0]+=2
            with self.assertRaises(ValueError):
                transfer()

    def test_transfer_does_not_consume_another_camera_or_complaint(self):
        msg="斜侧、正侧耳屏与面颊的交界有缝"
        evidence={(msg,"正侧","颧颊"):dict(owner="耳廓",view="正侧")}
        sites=guard._prior_sites([msg],"head",evidence)
        self.assertEqual(sites,{("耳廓","斜侧"),("耳廓","正侧"),("颧颊","斜侧")})
        self.assertIn(("颧颊","正侧"),guard._prior_sites([msg,"正侧面颊有凹陷"],"head",evidence))
        self.assertEqual(guard.locations("正侧耳屏呈与面颊连续的圆钝突起","head"),["耳廓"])
        self.assertIn("颧颊",guard.locations("耳屏呈与面颊连续的圆钝突起，颊面另有断层","head"))

    def test_each_view_and_disappearance(self):
        def entry(v,c,status="本轮首次报告"):
            return dict(region="唇部",view=v,changed=c,view_report=status,report="持续报告")
        rows=[entry("正面",100),entry("斜侧",0),entry("正侧",0,"本轮未再报告")]
        self.assertEqual(proof.disputes(rows),([("唇部","斜侧")],[("唇部","正侧")]))
        self.assertEqual(proof.disputes([entry("正面",0,"持续报告")]),([],[("唇部","正面")]))
        self.assertEqual(guard.claim_views(self.claim),{"斜侧"})

    def test_bound_to_claim_and_edited_pixels(self):
        self.assertEqual(self.vote()[0]["box"],[80,110,86,117])
        for bad in (dict(view="正面"),dict(owner="唇部"),dict(status="absent"),dict(status="uncertain"),
                    dict(box=[0,0,100,100]),dict(box=[0,0,1000,1000]),dict(landmark="正侧下巴")):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.vote(**bad)
        self.supports["R1"][1]["下颌角"]=self.patch
        with self.assertRaisesRegex(ValueError,"多个来源"):
            self.vote()

    def test_both_requires_the_original_site(self):
        self.assertEqual(self.vote(status="both",owner="唇部",box=[400,400,500,500])[0]["owner"],"唇部")
        with self.assertRaises(ValueError):
            self.vote(status="both",owner="唇部")

    def test_shared_contour_only_below_lip(self):
        orig=np.full((100,100,3),220,np.uint8)
        orig[:,:65]=130
        new=orig.copy()
        new[71:76,65]=130
        edge=proof.anterior_edge(orig,new,self.supports["R1"][0])
        self.assertTrue(edge[72,65])
        self.assertFalse(edge[58,65] or edge[72,50])
        self.assertFalse(proof.anterior_edge(orig,np.roll(new,10,1),self.supports["R1"][0]).any())

    def test_route_restricts_next_operation_and_box(self):
        last=dict(blind={"surface_issues":[self.claim]},region_routes=self.vote(),file="a",hash="b")
        op=dict(part="颏底",op="曲面",amount=.5,views=["斜侧"],detail="平顺前缘")
        def bind(ops):
            edit=dict(preserve=[])
            plan.bind({},last,edit,dict(ops=ops,locks=[]))
            return edit
        edit=bind([op])
        for ops in ([dict(op,views=["正面"])],[op,dict(op,part="唇部")]):
            with self.assertRaises(ValueError):
                bind(ops)
        plan.check_sites(edit,[(1,"颏底",(20,40,120,140),self.patch)])
        with self.assertRaises(ValueError):
            plan.check_sites(edit,[(0,"颏底",(20,40,120,140),self.patch)])

    async def test_prompt_keeps_original_claim_and_one_plate_per_site(self):
        cases={"R1":self.q,"R2":dict(self.q,claim="斜侧唇下凹痕")}
        stub=AsyncMock(return_value=(json.dumps({"R1":self.row,"R2":self.row}),None))
        with patch.object(agents.Client,"call",stub):
            await agents.verify_regions(Path("a"),Path("b"),cases)
        prompt,files,_=stub.await_args.args
        self.assertIn(self.claim,prompt)
        self.assertIn("斜侧唇下凹痕",prompt)
        self.assertEqual(files,[Path("a"),Path("b"),Path("detail.png")])


class ReviewContinuity(IsolatedAsyncioTestCase):
    def test_neck_is_an_observation_only(self):
        text="正侧颈根前缘与底部截面相接处有平行短线"
        self.assertEqual(guard.claim_views(text,"颈根"),{"正侧"})
        self.assertNotIn("颈根",guard.locations(text,"head"))
        self.assertNotIn("颈根",guard.HEAD)
        fields=list(guard.review_masks((1800,900),[(300,50,600),(900,50,600),(1500,50,600)],"颈根","head",.13))
        left,y,right,bottom=fields[2][2]
        self.assertTrue(1200<=left<1500<right<=1800 and y<800<bottom)

    async def test_last_round_still_checks_new_unchanged_veto(self):
        import engine
        entry=dict(view="正侧",region="颈根",view_report="本轮首次报告",changed=0,report="本轮首次报告")
        q=dict(region="颈根",view="正侧",plate={},claim="颈根前缘折线",neighbors={},registered=True,box=[0,0,100,100])
        answer=dict(status="both",view="正侧",landmark="颈根下端",evidence="两稿同位置有暗线",
                    owner="颈根",box=[450,650,650,820])
        ev=dict(issues=["原始否决"],file="b",hash="b")
        s=dict(target="head",drawing_limit=4,used=4)
        with patch.object(guard,"compare",return_value=[entry]),patch.object(guard,"source"), \
             patch.object(proof,"prepare",return_value=({"R1":q},{"R1":(np.ones((100,100),bool),{})})), \
             patch.object(engine,"log"),patch.object(engine,"invoke",AsyncMock(return_value={"R1":answer})) as call:
            await engine._check_regions(s,dict(file="a",hash="a"),ev)
        call.assert_awaited_once()
        self.assertEqual(ev["region_routes"][0]["status"],"both")
        self.assertTrue(ev["unresolved"])
        self.assertEqual(ev["issues"][0],"原始否决")
        self.assertEqual(s["used"],4)

    async def test_blind_age_pair_has_no_answer_or_chronology(self):
        obj=dict(ages=[22,21],cues=["颧颊、下颌","眼眶、面中"],change="stable",evidence="整体比例相同")
        with patch.object(agents.Client,"call",AsyncMock(return_value=(json.dumps(obj),None))) as call:
            self.assertEqual(await agents.age_pair([Path("x"),Path("y")]),obj)
            self.assertNotIn("设定年龄",call.await_args.args[0])
            self.assertNotIn("上一稿",call.await_args.args[0])
            call.return_value=(json.dumps(dict(obj,ages=[True,18])),None)
            with self.assertRaises(ValueError):
                await agents.age_pair([Path("x"),Path("y")])

    async def test_age_dispute_is_order_invariant_and_cannot_lift_veto(self):
        import engine
        s=dict(spec=dict(age=27),target="head",i=0,mode="full",body_identity="x",drawing_limit=4)
        old=dict(hash="z",file="old",blind=dict(age=21))
        for raw,paired,expected in ((18,[18,21],"confirmed"),(18,[20,21],"unresolved"),(19,[19,21],None)):
            now=dict(hash="a",file="new",blind=dict(age=raw),issues=["原始记录"],fatal=["独立眼睑否决"])
            with patch.object(engine,"log"),patch.object(guard,"source"), \
                 patch.object(proof,"age_change",return_value={"status":"younger"}), \
                 patch.object(engine,"invoke",AsyncMock(return_value=dict(ages=paired,change="older"))) as call:
                await engine._check_age(s,old,now)
            if expected:
                call.assert_awaited_once()
                self.assertEqual(now["age_audit"]["paired"],paired[::-1])
                self.assertEqual(now["age_audit"]["decision"],expected)
                self.assertEqual(bool(now.get("unresolved")),expected=="unresolved")
            else:
                call.assert_not_awaited()
            self.assertEqual(now["issues"][0],"原始记录")
            self.assertEqual(now["fatal"],["独立眼睑否决"])

    async def test_disputed_baseline_does_not_cancel_two_current_negative_readings(self):
        import engine
        s=dict(spec=dict(age=27),target="head",i=0,mode="full",body_identity="x",
               drawing_limit=4,head_registration=3,threshold=90)
        for a,b in (("z","a"),("a","z")):
            old=dict(hash=a,file="old",blind=dict(age=19),same_identity=True)
            issue="盲审：外观像 18 岁，比设定的 27 岁年轻太多"
            cues="下颌柔和，面中偏短，眼眶浅"
            for valid in (True,False):
                edit=dict(outside=0,sha256=a,output=b if valid else "stale")
                now=dict(hash=b,file="new",blind=dict(age=18,age_basis=cues),scores=[95]*5,
                         issues=[issue],fatal=[],same_identity=True,local_edit=edit)
                paired=dict(ages=[18,18],change="stable",cues=[cues,cues])
                with patch.object(engine,"log"),patch.object(guard,"source"),patch.object(
                        engine,"invoke",AsyncMock(return_value=paired)):
                    await engine._check_age(s,old,now)
                self.assertIn(issue,engine.hard_failures(s,now))
                self.assertEqual(now["age_audit"]["decision"],"current_veto" if valid else "unresolved")
                self.assertNotIn("成年骨相",engine._head_signals(s,now))
                if valid:
                    self.assertEqual(now["issues"],[issue])
                    self.assertEqual(now["age_audit"]["comparison"],"unresolved")
                    self.assertFalse(now.get("unresolved"))
                else:
                    self.assertTrue(now["unresolved"])

    def test_change_claim_requires_same_camera_changed_pixels(self):
        from tempfile import TemporaryDirectory
        from PIL import Image
        ev=dict(hash="b",local_edit=dict(sha256="a",output="b",outside=0))
        old=dict(hash="a")
        row=dict(change="older",box=[100,500,220,650],view="正面")
        with TemporaryDirectory() as directory,patch.object(guard,"frames",return_value=[(50,5,90),(150,5,90),(250,5,90)]):
            paths=[Path(directory)/n for n in ("a.png","b.png")]
            pic=Image.new("RGB",(300,100))
            for p in paths:pic.save(p)
            with self.assertRaisesRegex(ValueError,"无可核验"):
                proof.age_change(paths,old,ev,row)
            pic.paste((100,100,100),(42,53,46,56))
            pic.save(paths[1])
            self.assertEqual(proof.age_change(paths,old,ev,row)["changed"],12)
            with self.assertRaisesRegex(ValueError,"机位"):
                proof.age_change(paths,old,ev,dict(row,view="正侧"))

    def test_inheritance_requires_linked_bytes_and_nonregressing_views(self):
        from PIL import Image
        prev=dict(file="prior.png",hash="prior",scores=[91,86],repair_check=dict(plan_hash="p"))
        op=dict(part="眼睑",op="曲面",views=["正侧"])
        metrics=[dict(view="正侧",feature="睑缘求解",after="globe-fillet",unit="方法")]
        for key in ("上睑尖端至交会点","悬挑暗缝反差","交会点外侧暗缝反差"):
            metrics.append(dict(view="正侧",feature=key,before=5,after=2,unit="灰阶"))
        edit=dict(file="prior.png",sha256="prior",output="now",outside=0,plan_hash="p",reconstruction="residual",
                  effects=dict(sha256="mask",records=[dict(part="眼睑",views={"正侧":6})]),
                  switch_basis=[dict(op,defect="睑缘收束")],landmarks=[dict(view="正侧",orbit={"radius":.173})],
                  contour=dict(shape_metrics=metrics))
        last=dict(local_edit=edit,hash="now",scores=[91,88])
        def run():
            plan=dict(sha256="now",operations=[op],reconstruction="fit")
            guard._inherit_solver({},prev,last,plan)
            return plan
        with patch.object(guard,"source"),patch.object(Image,"open"), \
                patch.object(guard.sheet_landmarks,"retraction_requested",return_value=True), \
                patch("shape_contribution.load",return_value={"眼睑":True}):
            self.assertEqual(run()["inherited_solver"]["views"],["正侧"])
            metrics[-1]["after"]=8
            self.assertEqual(run()["reconstruction"],"fit")
            edit["sha256"]="unrelated"
            with self.assertRaisesRegex(ValueError,"相邻两稿"):
                run()

    def test_first_fit_inherits_only_proven_same_view_gains(self):
        from PIL import Image
        op=dict(part="眼睑",op="曲面",views=["正侧"],lid=dict(corner="重建收口",arch_views=[]))
        metrics=[dict(view="正侧",feature="睑缘求解",after="globe",unit="方法")]
        for key in ("上睑尖端至交会点","悬挑暗缝反差","交会点外侧暗缝反差","固定外眦区域暗缝与折痕"):
            metrics.append(dict(view="正侧",feature=key,before=7,after=3,unit="灰阶"))
        op_record=dict(file="prior.png",sha256="prior",output="now",outside=0,plan_hash="p",reconstruction="fit",
                     effects=dict(sha256="mask",records=[dict(part="眼睑",views={"正侧":6})]),
                     landmarks=[dict(view="正侧",side=1,orbit=dict(closure=.04101,contact=[50,40]))],
                     orbit_preview=[dict(method="globe",view="正侧")],contour=dict(shape_metrics=metrics))
        prior=dict(file="prior.png",hash="prior",scores=[91,88],score=88.,same_identity=True,repair_check={"plan_hash":"p"})
        last=dict(local_edit=op_record,hash="now",scores=[91,88],score=88.,same_identity=True)
        def run():
            plan=dict(sha256="now",operations=[op],reconstruction="fit")
            guard._inherit_solver({},prior,last,plan)
            return plan.get("inherited_solver",{}).get("initial_fit")
        with patch.object(guard,"source"),patch.object(Image,"open"), \
                patch.object(guard,"reported_views",return_value={"正侧"}) as seen, \
                patch("shape_contribution.load",return_value={"眼睑":True}):
            self.assertTrue(run())
            for change in (dict(score=87),dict(fatal=["否决"]),dict(same_identity=False),dict(unresolved=True)):
                with patch.dict(last,change):
                    self.assertFalse(run())
            with patch.dict(metrics[-1],after=8):
                self.assertFalse(run())
            seen.return_value={"斜侧"}
            self.assertFalse(run())
