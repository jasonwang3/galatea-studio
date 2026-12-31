from unittest import TestCase
from copy import deepcopy
import repair_diagnosis as audit


class MuscleResponse(TestCase):
    def test_traces_and_two_peaks_required(self):
        peaks=dict(inner=dict(gainMM=.26,heightMM=8),outer=dict(gainMM=.35,heightMM=24))
        a=dict(pinchMM=1.,samples=30,volumeMM3=0)
        b=dict(a,pinchMM=.78,peaks=peaks)
        ref=dict(probes={f:dict(surface=dict(muscle=dict(actual=a,predicted=b))) for f in ("22","41","62")})
        self.assertTrue(audit.muscle_response(ref)["pass"])
        self.assertFalse(audit.muscle_response(ref,ref)["pass"])
        trial=deepcopy(ref)
        for p in trial["probes"].values():
            p["surface"]["muscle"]["actual"]=deepcopy(b)
        self.assertTrue(audit.muscle_response(ref,trial)["pass"])
        trial["probes"]["62"]["surface"]["muscle"]["actual"]["pinchMM"]=1.2
        self.assertFalse(audit.muscle_response(ref,trial)["pass"])
        peaks["outer"]["heightMM"]=9
        self.assertFalse(audit.muscle_response(ref)["pass"])
        self.assertFalse(audit.muscle_response({})["pass"])

    def test_volume_gate_must_cover_every_frame(self):
        m=dict(last=90,shape=dict(sculpt=dict(targetNormal=.6)),kneePose=dict(repairVersion=29))
        self.assertFalse(audit.volume_ok(m))
        m["kneePose"]["volume"]=dict(frames=90,peakMM3=1)
        self.assertFalse(audit.volume_ok(m))
        m["kneePose"]["volume"]["frames"]=91
        self.assertTrue(audit.volume_ok(m))
        m["kneePose"]["volume"]["peakMM3"]=6
        self.assertFalse(audit.volume_ok(m))

    def test_neighbour_drop_never_offset_by_knee_gain(self):
        def vote(n):
            return dict(score=n,reads=dict(absolute=dict(score=n)))
        before=dict(verdict=dict(chain=vote(91),knee=vote(76),hip=vote(82)))
        trial=deepcopy(before)
        trial.update(veto=[])
        trial["verdict"]["knee"]=vote(95)
        trial["verdict"]["chain"]=vote(90)
        trial["verdict"]["hip"]["reads"]["absolute"]["score"]=81
        audit.guard_neighbours(before,trial)
        self.assertEqual(trial["veto"],["chain","hip"])

    def test_interpolation_requires_matching_crease_and_two_phases(self):
        def evidence(tail):
            return dict(probes={f:dict(stages=dict(final=dict(tail=tail))) for f in ("22","41")})
        a=dict(strokes=dict(repairVersion=29),poseEvidence=evidence(3),verdict=dict(knee=dict(disputed=False)))
        b=dict(strokes={},diagnosis=dict(node="targetSurface"),basedOn=0,poseEvidence=evidence(5),
               veto=["thigh"],verdict=dict(thigh=dict(issue="斜向硬痕")))
        self.assertTrue(audit.sampling_defect([a,b],0,[]))
        self.assertFalse(audit.sampling_defect([a,b],0,[{}]))
        self.assertFalse(audit.sampling_defect([a,b,b],0,[]))
        self.assertFalse(audit.sampling_defect([a,dict(b,strokes=dict(volumeResample=1))],0,[]))
        self.assertFalse(audit.sampling_defect([a,dict(b,verification=dict(targetMismatch=True))],0,[]))
        self.assertFalse(audit.sampling_defect([a,dict(b,veto=[])],0,[]))
        b["poseEvidence"]["probes"]["22"]["stages"]["final"]["tail"]=3
        self.assertFalse(audit.sampling_defect([a,b],0,[]))
