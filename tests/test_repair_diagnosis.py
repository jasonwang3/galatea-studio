import copy
import unittest
import numpy as np
import rigging
import repair_diagnosis as d


def row():
    effects=dict(shape=dict(rise=4.,benefit=1.5),physics=dict(rise=1.,benefit=.6))
    probe=dict(stages=dict(final=dict(tail=5.,vertex=18)),effects=effects)
    return dict(stage="首轮",strokes=dict(repairVersion=26),poseEvidence=dict(
        audit={"pass":True},probes={"41":probe,"22":probe}),
        verdict={"knee":dict(issue="后斜保持时尖折",score=79,approved=False,
                             sha256="a",strokes=dict(soften=.5))})


def propose(*rows):
    return d.plan(list(rows),0,[],None)


class Diagnosis(unittest.TestCase):
    def test_requires_both_advice_and_stage_evidence(self):
        r=row()
        first,info=propose(r)
        self.assertEqual(info["node"],"model")
        r["verdict"]["knee"]["strokes"]["soften"]=.8
        self.assertNotEqual(propose(r)[0],first)
        r["verdict"]["knee"]["strokes"]={}
        self.assertIsNone(propose(r)[0])
        r=row()
        d.signal(r)["effects"].clear()
        self.assertIsNone(propose(r)[0])

    def test_routes_to_upstream_and_excludes_failed_mechanism(self):
        r=row()
        d.signal(r)["effects"]["skin"]=dict(rise=4.,benefit=3.)
        a,detail=propose(r)
        self.assertEqual(detail["node"],"binding")
        self.assertIn("repair_skin",a)
        second=dict(r,diagnosis=detail,strokes=a)
        b,other=propose(r,second)
        self.assertEqual(other["node"],"model")
        self.assertIn("repair_shape",b)
        c,third=propose(r,second,dict(r,strokes=b,diagnosis=other))
        self.assertTrue(third["rediagnosed"])
        self.assertEqual(third["node"],"tissue")
        self.assertIsNone(propose(r,second,dict(r,strokes=b,diagnosis=other),dict(r,strokes=c,diagnosis=third))[0])

    def test_measured_improvement_cannot_override_veto(self):
        a=row()
        b=copy.deepcopy(a)
        b["verdict"]["knee"].update(score=86,approved=True,sha256="b")
        b["veto"]=["hip"]
        d.signal(b)["stages"]["final"]["tail"]=2.
        check=d.result(a,b,dict(owner="knee"))
        self.assertTrue(check["measuredImprovement"])
        self.assertFalse(check["effective"])

    def test_repeated_neighbour_regression_stops_before_new_round(self):
        r=row()
        a,detail=propose(r)
        trial=dict(r,strokes=a,diagnosis=detail,veto=["hip"])
        controls,stop=propose(r,trial,trial)
        self.assertIsNone(controls)
        self.assertEqual(stop["node"],"review")

    def test_repair_seam_redundancy_and_reject_holes(self):
        f=np.array([[0,2,1],[0,1,3],[1,2,3],[0,3,2]])
        np.testing.assert_array_equal(rigging.check_leg_source(np.vstack([f,f[0],[1,1,2]]),"L"),f)
        with self.assertRaises(ValueError):rigging.check_leg_source(f[:-1],"L")
        np.testing.assert_allclose(rigging.normalized_skin(np.array([[.2,.6]])).sum(1),1)
        with self.assertRaises(ValueError):rigging.normalized_skin(np.zeros((1,2)))

    def test_static_retries_stop_on_same_defect_and_controls(self):
        rows=[dict(local_issues=["耳根接触不足"],repair=dict(controls=["ear_flare"])) for _ in range(3)]
        self.assertTrue(d.repeated_static(rows,["ear_flare"]))
        self.assertFalse(d.repeated_static(rows,["ear_scale"]))

    def test_probe_cannot_use_unrelated_branch(self):
        anchor=row()
        other=row()
        d.signal(other)["effects"].clear()
        self.assertIsNone(d.plan([anchor,other],1,[],None)[0])
        self.assertIsNotNone(d.plan([anchor,other],0,[],None)[0])

    def test_signed_request_cannot_reverse_into_more_pressure(self):
        current=row()
        current["verdict"]["knee"]["strokes"]={"soften":-.5}
        self.assertIsNone(propose(current)[0])

    def test_evidence_key_changes_with_region_or_reference(self):
        a=d.fingerprint("hip","抬膝",["a","b"],{})
        self.assertNotEqual(a,d.fingerprint("knee","抬膝",["a","b"],{}))
        self.assertNotEqual(a,d.fingerprint("hip","抬膝",["a","c"],{}))

    def test_interrupted_review_only_restores_the_identical_track(self):
        from pathlib import Path
        import json,tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            work=root/"work"
            work.mkdir()
            src=work/"trial.bin"
            stats=dict(label="抬膝",shape={"sculpt":{}},gain=1.)
            head=json.dumps(dict(summary=stats)).encode()
            src.write_bytes(len(head).to_bytes(4,"little")+head+b"data")
            saved=src.read_bytes()
            record=d.save_pending(src,root,"雕刻2",3,1)
            src.unlink()
            recovered=d.restore_pending(record,root,src,"雕刻2",3,1,stats["shape"],"抬膝")
            self.assertEqual(stats,recovered)
            self.assertEqual(src.read_bytes(),saved)
            with self.assertRaises(ValueError):
                d.restore_pending(record,root,src,"雕刻2",4,1,stats["shape"],"抬膝")
            (root/"review-pending.bin").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                d.restore_pending(record,root,src,"雕刻2",3,1,stats["shape"],"抬膝")

    def test_resume_review_without_second_bake_or_new_budget(self):
        import json,tempfile
        from pathlib import Path
        from hashlib import sha256
        from unittest.mock import patch
        import motion_vision as mv
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        source=root/"action26-fixture.bin"
        def save(path,data):
            raw=json.dumps(dict(summary=data)).encode()
            path.write_bytes(len(raw).to_bytes(4,"little")+raw+b'fixture')
        shape=dict(sculpt=dict(anatomyFit=1,repairVersion=26))
        kp=dict(row()["poseEvidence"],audit={"pass":True},repairVersion=26)
        base=dict(label="抬膝",gain=1,released=False,repairs=0,attempts=[],shape=shape,
                  limb={"pass":True},upper={"pass":True},footMM=0,depthMM=0,
                  ccd={"intervals":90,"failures":[]},flags=0,crossings=0,self=0,last=90,
                  material={"pass":True},faults={},kneePose=kp,
                  regions={k:{"pass":True,"values":[dict(hold=0)]} for k in ("turn","notch","profile","foldAngle")})
        save(source,base)
        base["digest"]=sha256(source.read_bytes()).hexdigest()
        bakes=[]
        def worker(raw,request,sequence=None):
            if not sequence:return {}
            bakes.append(sequence)
            report=dict(base,shape=request["shape"])
            save(sequence,report)
            return report
        calls=[]
        def judge(worker,raw,track,folder,label,directory,*args):
            directory.mkdir(exist_ok=True)
            calls.append(directory.name)
            if len(calls)==2:raise mv.ReviewUnavailable("中断")
            out={}
            for key in set(mv.TITLES)-{"axilla"}:
                image=directory/(key+".png")
                image.write_bytes((key+directory.name).encode())
                data=(row()["verdict"]["knee"] if key=="knee" and len(calls)==1
                      else dict(score=88,issue="",strokes={},approved=True))
                out[key]=dict(data,image=image.name,observations=["ok"]*4,sha256=sha256(image.read_bytes()).hexdigest())
            return out
        for name,value in (("biomechanics.study",{}),("limb_director.diagnose",[]),
                ("rigging.require_isolation","ok"),("motion_vision.matching_knee_plate",None),
                ("repair_diagnosis.image_deltas",{})):
            self.enterContext(patch(name,return_value=value))
        self.enterContext(patch("motion_vision.examine",side_effect=judge))
        def run():
            return mv.run(worker,b"",dict(motion=dict(params={}),poses={}),"抬膝",root,None,source,base,lambda msg:None)
        with self.assertRaises(mv.ReviewUnavailable):run()
        path,report=run()
        self.assertTrue(report["visual"]["approved"])
        self.assertEqual(report["visual"]["repairRounds"],1)
        self.assertEqual(len(bakes),1)
        self.assertFalse((path.parent/"review-pending.bin").exists())
