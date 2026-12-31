"""Progress must not turn a character into its own negative reference."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import engine


class IdentityRouting(TestCase):
    def test_only_repeated_same_view_failures_in_matching_pair_can_inform_a_new_first_draft(self):
        from artist import _construction
        peer=self.interrupted
        body=self.first
        body["head_id"]=peer["id"]
        peer.update(target="head",body_id=body["id"],body_identity=body["events"][-1]["hash"])
        root=Path(peer["dir"])
        (root/"identity.png").write_bytes((Path(body["dir"])/"final.png").read_bytes())
        current=dict(self.job,target="head",body_id="current",body_identity="own")
        first=peer["events"][0]
        first.update(same_identity=True,repair_check={"plan_hash":"plan"},blind=dict(age=18,age_basis="面中较短",
                     surface_issues=["正面上睑外眦悬挑","斜侧耳廓分叉浅"]))
        (root/"second.png").write_bytes(b"second")
        digest=sha256(b"second").hexdigest()
        second=dict(first,file="second.png",hash=digest,blind=dict(age=17,age_basis="面中较短",
                    surface_issues=["正面眼睑外眦悬挑，泄漏测试","正侧耳廓分叉浅"]),
                    local_edit=dict(sha256=first["hash"],file=first["file"],output=digest,outside=0,plan_hash="plan"))
        peer["events"].append(second)
        with patch.object(engine,"load",return_value=body),patch.object(engine,"_history",return_value=[peer]):
            plan=engine._head_calibration(current)
            self.assertEqual(set(plan["actions"]),{"眼睑","成年骨相"})
            self.assertNotIn("泄漏",str(plan)+_construction(dict(head_calibration=plan)))
            self.assertIn("外端点",_construction(dict(head_calibration=plan)))
            self.assertFalse(engine._head_calibration(dict(current,brief="舞者")))
            self.assertFalse(engine._head_calibration(dict(current,design_reference={"source":"ok"})))
            peer["head_calibration"]=plan
            first["calibration_check"]=engine._check_calibration(current,plan,first)
            alternate=engine._head_calibration(current)
            self.assertEqual(alternate["actions"]["眼睑"]["variant"],2)
            peer["head_calibration"]=alternate
            self.assertFalse(engine._head_calibration(current))
            peer.pop("head_calibration")
            (root/"second.png").write_bytes(b"changed")
            self.assertFalse(engine._head_calibration(current))

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.job=self.sheet("current","generating")
        self.first=self.sheet("accepted","done")
        self.interrupted=self.sheet("interrupted","needs-review")

    def sheet(self,key,status,name="砚秋"):
        root=self.root/key
        root.mkdir()
        job=dict(id=key,name=name,brief="攀岩教练",mode="full",target="body",dir=str(root),
                 i=0,status=status,head_id=key+"-head",threshold=90,drawing_limit=4,
                 spec=dict(style={"id":"anime"},age=27,gender="female",head_count=8,
                           traits={"bone":"angular"},requested={"age":27}),
                 accepted={},events=[])
        for index in ([0,1,2] if status=="done" else [0]):
            f=f"{index}.png"
            content=f"{key}-{index}".encode()
            (root/f).write_bytes(content)
            job["accepted"][str(index)]=f
            job["events"].append(dict(i=index,file=f,hash=sha256(content).hexdigest(),score=94,
                                      scores=[94]*5,issues=[],fatal=[],preflight=dict(passed=True)))
        if status=="done":
            (root/"final.png").write_bytes(content)
        return job

    def test_same_design_across_progress_states_and_targets(self):
        for status in ("paused","failed","needs-review","done","reviewing"):
            for obj in ("head","body"):
                a=dict(self.job,target=obj,body_id="a")
                b=dict(self.interrupted,status=status,target=obj,body_id="b")
                self.assertTrue(engine._same_design(a,b))
        self.assertFalse(engine._same_design(self.job,dict(self.first,batch="multi")))
        self.assertFalse(engine._same_design(self.job,dict(self.first,spec=dict(self.first["spec"],age=28))))

    def test_unfinished_skipped_for_both_reference_and_comparison(self):
        other=self.sheet("different","needs-review","栖禾")
        with patch.object(engine,"related_runs",return_value=[self.interrupted,self.first,other]):
            audit={}
            self.assertEqual(engine._prior_version(self.job)[0],"accepted")
            peers=engine._diversity_peers(self.job,audit)
            self.assertEqual([n for n,_ in peers],["栖禾"])
            self.assertEqual([r["id"] for r in audit["excluded"]],["interrupted","accepted"])
            self.assertEqual(audit["selected"][0]["id"],"different")
        with patch.object(engine,"related_runs",return_value=[self.interrupted]):
            self.assertIsNone(engine._prior_version(self.job))
            self.assertEqual(engine._diversity_peers(self.job),[])

    def test_namesake_still_compared_and_cannot_be_excused_by_name(self):
        different=dict(self.interrupted,brief="舞者")
        audit={}
        with patch.object(engine,"related_runs",return_value=[different,self.first]):
            peers=engine._diversity_peers(self.job,audit)
            self.assertEqual([n for n,_ in peers],["砚秋"])
            event=dict(self.job["events"][0],issues=["差异审查：与同名角色骨相接近"],
                       similar=dict(peers=["砚秋"],similarity=[94]),identity_audit=audit)
            with patch.object(engine,"load",return_value=different):
                self.assertFalse(engine._misrouted(self.job,event))

    def test_distinct_peers_first_with_full_coverage(self):
        peers=[self.sheet(str(i),"done",name) for i,name in enumerate(["栖禾","澄音","澄音","晴芽"])]
        with patch.object(engine,"related_runs",return_value=peers):
            self.assertEqual([n for n,_ in engine._diversity_peers(self.job)],["栖禾","澄音","晴芽"])
        with patch.object(engine,"related_runs",return_value=peers[:3]):
            self.assertEqual(len(engine._diversity_peers(self.job)),3)

    def test_incomplete_or_tampered_reference_cannot_be_used(self):
        event=self.first["events"][0]
        with patch.object(engine,"related_runs",return_value=[self.first]):
            for field,value in (("score",89),("issues",["否决"]),("version_review",dict(approved=False))):
                with patch.dict(event,{field:value}),self.assertRaises(ValueError):
                    engine._prior_version(self.job)
            (self.root/"accepted"/"final.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                engine._prior_version(self.job)

    def test_replaced_peer_detected_after_selection(self):
        with patch.object(engine,"related_runs",return_value=[dict(self.first,name="栖禾")]):
            audit={}
            peers=engine._diversity_peers(self.job,audit)
            args=(self.root/"current"/"0.png",self.job["events"][0],peers,audit["selected"])
            engine._verify_comparison(*args)
            peers[0][1].write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"对照稿已改变"):
                engine._verify_comparison(*args)
