import asyncio
import copy
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import motion_vision as mv
import repair_diagnosis as d


def score(x):
    return dict(score=x,approved=x>=85,observations=["证据"]*4,strokes={},issue="" if x>=85 else "退回")


def sample(n):
    return dict(loss=n,normal=n,chord=n,ridge=n,regions=dict.fromkeys(("bed","inner","outer","calf"),n))


class Consistency(unittest.TestCase):
    def test_shared_evidence_and_independent_comparison(self):
        folder=Path(self.enterContext(tempfile.TemporaryDirectory()))
        count=[]
        async def judge(key,label,image,ref):
            count.append(ref)
            v=score(79 if ref else 88)
            return dict(v,image=image.name,sha256=sha256(image.read_bytes()).hexdigest())
        self.enterContext(patch.object(mv,"judge",judge))
        def read(stage,ref=None,prior=None):
            path=folder/stage/"hip.png"
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b'hip')
            return asyncio.run(mv.stable_review(folder,"抬膝","hip",path,ref,None,prior or []))
        self.assertEqual(read('a')['score'],88)
        self.assertEqual(read('b')['score'],88)
        self.assertEqual(len(count),1)
        other=folder/'parent.png'
        other.write_bytes(b'different')
        row=read('c',other,[86,82])
        self.assertTrue(row["disputed"])
        self.assertFalse(row["approved"])
        self.assertEqual(len(count),3)
        self.assertEqual(row,read('d',other,[86,82]))
        self.assertEqual(len(count),3)
        other.write_bytes(b'new')
        read('e',other)
        self.assertEqual(len(count),4)
        with patch.object(mv,'RUBRIC','revision'):
            read('f')
        self.assertEqual(len(count),5)
        f=folder/'motion-evidence-v27'/(row['reads']['absolute']['evidence']+'.json')
        vote=json.loads(f.read_text())
        vote["vote"]["score"]=91
        f.write_text(json.dumps(vote))
        with self.assertRaises(ValueError):read("g")

    def test_multiphase_no_compensation(self):
        original={f:sample(.6) for f in ("22","41","62")}
        trial={f:sample(.25) for f in original}
        self.assertTrue(d.compare_surface(original,trial)["improved"])
        trial["62"]["regions"]["calf"]=.7
        self.assertFalse(d.compare_surface(original,trial)["improved"])
        trial["62"]=original["62"]
        trial["22"]=original["22"]
        self.assertFalse(d.compare_surface(original,trial)["improved"])

    def test_proposal_requires_validated_surface_improvement(self):
        row=dict(stage="a",strokes=dict(repairVersion=27),poseEvidence=dict(audit=dict(**{"pass":True}),
            probes={f:dict(surface=dict(actual=sample(.5),project=sample(.2)),effects={},
                           stages=dict(final=dict(tail=4.))) for f in ("22","41","62")}),
            verdict=dict(knee=dict(score(78),reads={"absolute":score(78)},sha256="a",issue="机械横沟",strokes={"kneeArc":.6})))
        args,plan=d.plan([row],0,[],None)
        self.assertEqual(args["targetNormal"],.6)
        new=copy.deepcopy(row)
        new["verdict"]["knee"].update(score=82,sha256="b",reads={"absolute":score(82)})
        for p in new["poseEvidence"]["probes"].values():
            p["surface"]["actual"]=sample(.3)
        self.assertTrue(d.result(row,new,plan)["effective"])
        d.signal(new)["surface"]["actual"]["ridge"]=.55
        d.signal(new)["stages"]["final"]["tail"]=1.
        self.assertFalse(d.result(row,new,plan)["effective"])
        d.signal(row)["surface"]["project"]["ridge"]=.55
        self.assertIsNone(d.plan([row],0,[],None)[0])

    def test_newly_crossed_prior_grade_is_checked_before_edit(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        image=root/"hip.png"
        image.write_bytes(b"same")
        grades=iter([81,88])
        async def judge(*args):
            return dict(score(next(grades)),image=image.name,sha256=sha256(image.read_bytes()).hexdigest())
        with patch.object(mv,"judge",judge):
            row=asyncio.run(mv.stable_review(root,"抬膝","hip",image,None,None,[88]))
        self.assertTrue(row["disputed"])
        self.assertTrue(mv.verified_reads(row,"hip"))
        self.assertFalse(mv.verified_reads(dict(row,score=88,approved=True),"hip"))
        missing=copy.deepcopy(row)
        del missing["reads"]["blind"]
        self.assertFalse(mv.verified_reads(missing,"hip"))
        parent=dict(stage="首轮",strokes=dict(repairVersion=27),verdict={"hip":row})
        self.assertIsNone(d.plan([parent],0,[],None)[0])

    def test_numeric_gain_cannot_hide_unchanged_rear_groove(self):
        from PIL import Image
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        def plate(stage,brightness,reverse):
            im=Image.new("RGB",(1417,3192),(210,190,165))
            for row,k in ((1,brightness),(7,reverse)):
                for y in range(249,252):
                    for x in range(820,950):
                        im.putpixel((x,row*355+y),(210-k,190-k,165-k))
            path=root/stage/"knee.png"
            path.parent.mkdir()
            im.save(path)
            return dict(stage=stage,strokes=dict(repairVersion=27),
                        verification=dict(owner="knee",measuredImprovement=True,effective=True),
                        verdict=dict(knee=dict(approved=False,issue="正后保持时机械横沟",image=path.name,
                                               sha256=sha256(path.read_bytes()).hexdigest())))
        parent=plate("a",30,40)
        one=plate("b",10,40)
        d.check_projection(root,parent,one)
        self.assertFalse(one["verification"]["effective"])
        self.assertEqual(d.plan([parent,one],0,[],None)[1]["node"],"target")
        both=plate("c",10,20)
        d.check_projection(root,parent,both)
        self.assertTrue(both["verification"]["effective"])
        both["verification"]["effective"]=False
        d.check_projection(root,parent,both)
        self.assertFalse(both["verification"]["effective"])

    def test_image_localization_must_match_and_not_repeat(self):
        mapping=dict(image="a",valid=False,digest="d",summary={},normalFault=True)
        row=dict(stage="首轮",strokes=dict(repairVersion=28),
                 poseEvidence=dict(audit={"pass":True},projection=mapping,probes={
                     f:dict(surface=dict(actual=sample(.5),project=sample(.2)),effects={})
                     for f in ("22","41","62")}),
                 verdict=dict(knee=dict(score(73),sha256="a",issue="机械横沟",strokes={"oblique":.5})))
        def plan(rows):
            return d.plan(rows,0,[],None)
        self.assertIsNone(plan([row])[0])
        mapping.update(valid=True,image="b")
        self.assertIsNone(plan([row])[0])
        mapping.update(image="a")
        args,detail=plan([row])
        self.assertEqual(args['targetNormal'],.6)
        self.assertTrue(detail['localization']['normalFault'])
        self.assertIsNone(plan([row,dict(row,diagnosis=detail,strokes=args)])[0])
