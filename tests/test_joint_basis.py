from unittest import TestCase
from tempfile import TemporaryDirectory
from pathlib import Path
from copy import deepcopy
import motion_vision as mv
import node_knowledge as knowledge
import repair_diagnosis as d


class Basis(TestCase):
    def test_stage_contract_stale_and_no_strain(self):
        lessons=knowledge.knee_sources()
        self.assertEqual(set(lessons),{"建模","绑定","变形","修复","审核"})
        def phase(angle):
            names=("inner","outer","calfInner","calfOuter")
            state=dict(angles=dict(knee=angle),anchors={k:list(range(5*i,5*i+5)) for i,k in enumerate(names)},
                       lengths={k:dict(shortening=angle/500) for k in names},skin=dict(samples=20))
            return dict(surface=dict(kinematics=state),effects={})
        pose=dict(jointAudit=dict(legs=dict(L={},R={}),source="mesh",lessons=lessons),
                  probes={"22":phase(50),"41":phase(79),"62":phase(17)},audit={"pass":True})
        self.assertIsNotNone(d.motion_basis(pose))
        stale=deepcopy(pose)
        stale["jointAudit"]["lessons"]["绑定"]=[]
        self.assertIsNone(d.motion_basis(stale))
        pose["probes"]["41"]["surface"]["kinematics"]["lengths"]["outer"]["shortening"]=0
        self.assertIsNone(d.motion_basis(pose))

    def test_evidence_and_four_round_ledger(self):
        self.assertIn('anatomy.fossa@',mv.review_prompt("knee","抬膝",False))
        self.assertIn('texturing.visibility@',mv.review_prompt("knee","抬膝",True))
        with TemporaryDirectory() as folder:
            p=Path(folder)/"action31-a.bin"
            self.assertEqual([mv.claim_pose_round(p) for _ in range(5)],[1,2,3,4,None])
            self.assertEqual(mv.budget(dict(kneePose=dict(repairVersion=31))),3)

    def test_one_local_constraint_only_if_same_peak_and_side_hit(self):
        view=dict(samples=1800,pinch=2.,peaks=[dict(face=50,h=6.,u=.6),{}],inner=2.,outer=3.)
        peak=dict(vertex=11,peak=8.,y=6.,u=.6,tail=3.)
        probe=dict(effects=dict(pitSurface=dict(benefit=.6)),
                   stages=dict(pitSurface=peak,final=peak,material=dict(peak=5.)))
        mapping=dict(appearance={k:view for k in ("medial","side","oblique","rear")},image='hash',valid=True)
        parent=dict(strokes=dict(repairVersion=31),verdict=dict(knee=dict(issue="后斜夹点",sha256="hash")),
                    poseEvidence=dict(projection=mapping,probes={'22':probe,'41':probe}))
        trial=deepcopy(parent)
        trial.update(stage='candidate',diagnosis=dict(node="guidedPaths"),basedOn=0,
                     verification=dict(measuredImprovement=True,render=dict(outside=0,pinchReduction=dict(side=-.2))))
        check=lambda: d.surface_spike([parent,trial],0,[])
        self.assertEqual(check()["face"],50)
        self.assertIsNone(d.surface_spike([parent,trial,trial],0,[]))
        view["peaks"][0]["u"]=.9
        self.assertIsNone(check())
        view["peaks"][0]["u"]=.6
        trial["verdict"]["knee"]["disputed"]=True
        self.assertIsNone(check())
