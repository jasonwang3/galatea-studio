"""Paired clay screening, evidence attribution and redraw accounting."""
import asyncio
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

import agents
import body_face as face
import engine
import region_evidence
import sheet_guard
from recognition import SheetIssue


def sample():
    return dict(target="body",mode="full",face_screen=1,i=0,drawing_limit=4,used=0,fix="turn",
                brief="清晰成年骨点",spec=dict(age=27,traits=dict(bone="angular",face_shape="defined")))


def evidence(age=16):
    return dict(age=age,observations=[
        dict(view="正侧",region="眶眉",detail="眼眶较浅"),
        dict(view="正面",region="下颌角",detail="下颌角偏圆"),
        dict(view="斜侧",region="下颌角",detail="下颌转角柔和")])


class FaceScreen(TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d=Path(folder.name)
        self.s=dict(sample(),dir=str(self.d))
        self.source=self.d/"clay.png"
        Image.new("RGB",(336,112),(210,)*3).save(self.source)
        self.stamp=sha256(self.source.read_bytes()).hexdigest()
        self.panel=dict(file=self.source.name,sha256=self.stamp,source=self.stamp)

    def event(self,age=16):
        screen=face.parse(evidence(age),self.panel)
        ev=dict(file="clay.png",i=0,hash=self.stamp,blind=dict(age=24,face_screen=screen),
                issues=[],score=98,scores=[98]*5)
        with patch.object(engine,"log"):
            engine._record_face_screen(self.s,ev)
        return ev

    def test_only_new_full_pairs(self):
        self.assertTrue(face.enabled(self.s))
        for change in [dict(face_screen=0),dict(i=1),dict(mode="direct"),dict(target="head")]:
            self.assertFalse(face.enabled(dict(self.s,**change)))
        self.s.pop("drawing_limit")
        self.assertFalse(face.enabled(self.s))

    def test_structural_observations_do_not_inherit_fields_from_model(self):
        val=face.parse(dict(evidence(),panel="other",veto=False),self.panel)
        self.assertEqual(val["panel"],self.panel)
        self.assertNotIn("veto",val)
        for q in [dict(age=12),dict(evidence(),age=True),dict(evidence(),age=0),
                  dict(evidence(),observations=[dict(region="眼",view="自拍",detail="好")])]:
            with self.assertRaises(ValueError):
                face.parse(q,self.panel)

    def test_crop_goes_to_existing_blind_call_without_spec(self):
        reply=json.dumps(dict(age=24,face_reading=evidence(),surface_issues=[],note="盲审"))
        request=AsyncMock(return_value=(reply,None))
        with patch.object(agents.Client,"call",request),patch.object(face,"panel",return_value=(self.source,self.panel)):
            result=asyncio.run(agents.blind_review(self.s,self.source,self.d/"grid.png","shape"))
        request.assert_awaited_once()
        text,images,_=request.call_args.args
        self.assertEqual(len(images),3)
        self.assertIn("图3",text)
        self.assertNotIn(self.s["brief"],text)
        self.assertNotIn("27岁",text)
        self.assertEqual((result["age"],result["face_screen"]["age"]),(24,16))

    def test_unseen_ambiguous_and_unsupported_shapes_do_not_authorize(self):
        screen=evidence()
        self.assertEqual(face.actions(self.s,screen),{"下颌角":["正面","斜侧"]})
        for statement in ["下颌角不圆钝","下颌角附近颧峰平滑","下颌角无法辨别","下颌角明确而颏部偏圆",
                          "下颌角受遮挡，颧弓柔和","上睑偏圆","下颌角可能偏圆"]:
            row=deepcopy(screen)
            row["observations"][1]["detail"]=statement
            self.assertFalse(face.actions(self.s,row))
        screen["observations"][1]["view"]="斜侧"
        self.assertFalse(face.actions(self.s,screen))
        self.s["spec"]["traits"]["bone"]="soft"
        self.assertFalse(face.actions(self.s,evidence()))

    def test_face_veto_is_not_averaged_and_only_one_fit(self):
        ev=self.event()
        self.assertTrue(engine.hard_failures(dict(self.s,threshold=90),ev))
        self.assertTrue(ev["face_screen"]["veto"])
        self.assertEqual(ev["blind"]["age"],24)
        edit=sheet_guard.plan(self.s,[ev])
        self.assertEqual(edit["sha256"],self.stamp)
        self.assertEqual(edit["facial_planes"],{"下颌角":["正面","斜侧"]})
        for change in [dict(issues=["肩部异常"]),dict(local_edit=edit),dict(fatal=["退回"]),dict(unresolved=True)]:
            with self.assertRaises(SheetIssue):
                sheet_guard.plan(self.s,[dict(ev,**change)])
        self.assertFalse(self.event(19)["issues"])
        self.assertFalse(self.event(None)["issues"])
        self.assertTrue(self.event(18)["issues"])

    def test_no_spec_authority_stops_without_edit(self):
        self.s["spec"]["traits"]["face_shape"]="heart"
        ev=self.event()
        self.assertTrue(ev["unresolved"])
        with self.assertRaises(SheetIssue):
            sheet_guard.plan(self.s,[ev])

    def test_no_loss_of_veto_on_missing_or_equal_crop(self):
        prior=self.event()
        for age in (None,22):
            new=self.event(age)
            with patch.object(engine,"age_pair",side_effect=AssertionError):
                asyncio.run(engine._check_age(self.s,prior,new))
            self.assertTrue(new["unresolved"])
            self.assertTrue(new["issues"])

    def test_preflight_rejects_scope_and_source_substitution(self):
        ev=self.event()
        self.s["events"]=[ev]
        edit=sheet_guard.plan(self.s,[ev])
        with self.assertRaises(SheetIssue):
            face.checked(self.s,dict(edit,facial_planes={"颧颊":["正面","斜侧"]}))
        with self.assertRaises(SheetIssue):
            sheet_guard.protect(self.s,edit,b"replacement")
        self.source.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            face.checked(self.s,edit)

    def test_pixel_witness_only_in_matching_camera(self):
        old,new=self.event(),self.event(20)
        path=self.d/"b.png"
        with Image.open(self.source) as pic:
            a=np.array(pic)
        a[70:80,155:165]+=3
        Image.fromarray(a).save(path)
        filehash=sha256(path.read_bytes()).hexdigest()
        new["hash"]=filehash
        old["face_screen"]["panel"]=dict(self.panel,sources=[[0,0,112,112]])
        new["face_screen"]["panel"]=dict(old["face_screen"]["panel"],sha256=filehash)
        new["local_edit"]=dict(sha256=old["hash"],output=new["hash"],outside=0)
        def check(view,box):
            return region_evidence.age_change([self.source,path],old,new,
                dict(change="older",view=view,box=box),standing=True)
        self.assertEqual(check("斜侧",[440,610,540,755])["changed"],100)
        with self.assertRaises(SheetIssue):
            check("正面",[440,610,540,755])
        with self.assertRaises(SheetIssue):
            check("斜侧",[440,130,540,211])
        new["face_screen"]["panel"]["sources"]=[]
        with self.assertRaises(SheetIssue):
            check("斜侧",[440,610,540,755])

    def test_foreign_or_disputed_body_cannot_lend_a_maturity_history(self):
        job=dict(self.s,id="job",design_reference=dict(source="body",sha256="clay"))
        peer=dict(job,id="body",head_id="linked")
        trusted=dict(source="original",hashes=["one","two"],confirmed_by=dict(id="linked",sha256="three"),
                     maturity=dict(ages=[16,17],regions=["眶眉","颧颌"]))
        with patch.object(engine,"_same_design",return_value=True), \
                patch.object(engine,"_qualified_reference",return_value=("body","photo","clay")), \
                patch.object(engine,"_head_calibration",return_value=trusted) as lookup:
            result=engine._body_warning(job,peer)
            self.assertEqual(result["confirmation"],"three")
            self.assertNotIn("ages",result)
            self.assertNotIn("design_reference",lookup.call_args.args[0])
            self.assertIsNone(engine._body_warning(job,dict(peer,head_id="foreign")))
            lookup.return_value=dict(trusted,maturity=dict(ages=[16,20],regions=["颧颌","眶眉"]))
            self.assertIsNone(engine._body_warning(job,peer))

    def test_no_quota_means_no_render_or_reviewer(self):
        import workflow_state
        ev=self.event()
        s=dict(self.s,events=[dict(ev,note="x")],threshold=90,drawing_limit=4,used=4,log=[],
               workflow=workflow_state.snapshot(workflow_state.SHEET_NODES))
        with patch.object(face,"render",side_effect=AssertionError):
            engine.decide(dict(job=s))
        self.assertEqual((s["status"],s["used"]),("needs-review",4))


class PlaneResponse(TestCase):
    def test_coupled_volume_keeps_geometry_and_holds_unobserved_stations(self):
        import facial_planes as fp
        def data(a,b):
            return {"正面左":{"颧颊":a},"正侧":{"颧颊":b}}
        target=data([3,3,3],[.46,3,3])
        first=data([0]*3,[0]*3)
        over=data([1,2,2],[1.97,2,2])
        support=list(first)
        step=fp._response_limit(target,first,over,"颧颊",support)
        self.assertEqual(set(step["scales"]),{"正侧"})
        self.assertAlmostEqual(step["scales"]["正侧"],.92/1.97,places=5)
        for invalid in [first,dict(over,正侧={}),data([1,1,1],[-2,1,2]),target]:
            self.assertIsNone(fp._response_limit(target,first,invalid,"颧颊",support))
        source=np.full((40,40,3),170,dtype=np.uint8)
        y,x=np.mgrid[:40,:40]
        gate=np.sin(x*np.pi/39)**2*np.sin(y*np.pi/39)**2
        args=(source,x/200+.11,y/200+.61,gate,200,2,1,{"颧颊":.5})
        original,geometry=fp.project(*args)
        revised,after=fp.project(*args,light_scales={"颧颊":step["scales"]["正侧"]})
        self.assertEqual(geometry,after)
        self.assertGreater(np.count_nonzero(original!=revised),0)

    def test_single_plane_fades_out_before_its_neighbour(self):
        import facial_planes as fp
        y=np.linspace(.6,.94,500)
        upper,lower=(fp.plane_boundary(y,p) for p in ("颧颊","下颌角"))
        self.assertFalse(np.any(upper*lower))
        for a in [upper,lower]:
            self.assertEqual((a.min(),a.max()),(0.,1.))
            self.assertLess(np.max(abs(np.diff(a))),.03)
