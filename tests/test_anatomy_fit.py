import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import motion_vision as mv
import rigging


class TestAnatomy(unittest.TestCase):
    def test_frozen_coordinates_and_skeleton(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"track.bin"

            def stamp(leg=0, front=0, hand=0, bone=0, owner="knee"):
                meta = dict(bones=["KneeL"],width=9,parts=[dict(name="Leg_L",count=2),
                            dict(name="Finger_L1",count=1)],frames=[dict(angles={},root=[0],rotations=[bone])])
                head = json.dumps(meta).encode()
                path.write_bytes(struct.pack("<I",len(head))+head+struct.pack("<3I",0,1,0)
                                 +struct.pack("<9h",leg,0,0,0,front,0,0,0,hand))
                return rigging.protected_track(path,np.array([True,False]),owner)
            self.assertEqual(stamp(),stamp(leg=5))
            self.assertEqual(stamp(owner="fingers"),stamp(hand=7,owner="fingers"))
            self.assertNotEqual(stamp(owner="fingers"),stamp(leg=2,owner="fingers"))
            for state in (stamp(front=2),stamp(hand=1),stamp(bone=1)):
                self.assertNotEqual(stamp(),state)

    def test_new_proposals_are_isolated_and_distinct(self):
        origin = dict(sculpt=dict(hip=.3,outerHem=.4,looseFist=1,posePSD=1,poseWeight=.38))
        shape = mv.anatomy_shape(origin,{})
        self.assertNotIn("posePSD",shape["sculpt"])
        self.assertIn("posePSD",origin["sculpt"])
        row = dict(strokes=shape["sculpt"],verdict={"knee":dict(score=82,issue="偏平",approved=False)},
                   poseEvidence=dict(fit={"41":dict(beforeMM=1.,afterMM=.1)}))
        blocked = []
        for _ in range(9):
            trial, detail = mv.anatomy_plan([row],0,blocked)
            self.assertTrue(set(trial.keys())-mv.FIT_DEFAULTS.keys()=={"hip","outerHem","looseFist"})
            for k in ("hip","outerHem","looseFist"):
                self.assertEqual(trial[k],origin["sculpt"][k])
            self.assertNotIn(trial,[v["strokes"] for v in blocked])
            blocked.append(dict(strokes=trial,diagnosis=detail))
        self.assertIsNone(mv.anatomy_plan([row],0,blocked))
        row["verdict"]["knee"]["approved"]=True
        self.assertIsNone(mv.anatomy_plan([row],0,[]))

    def test_backoff_is_local(self):
        shape = mv.anatomy_shape(dict(sculpt=dict(hip=.3),knit=.5),{})
        step = rigging.motion_repair(dict(shape=shape,gain=1.), isolated=True)
        self.assertLess(step["shape"]["sculpt"]["fitGain"],1.)
        self.assertEqual(shape["sculpt"]["fitGain"],1.)
        self.assertEqual(step["shape"]["knit"],.5)

    def test_accepted_versions_keep_their_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            rig = dict(structure=True,motion=dict(params={}),poses={},actions={})
            def key():
                return rigging.action_inputs(b"model",rig,"抬膝",Path(folder))[3].name.split("-")[0]
            self.assertEqual(key(),"action31")
            action = rig["actions"]["抬膝"] = dict(visual=dict(approved=True))
            self.assertEqual(key(),"action23")
            action["kneePose"] = dict(audit={})
            self.assertEqual(key(),"action24")
            action["kneePose"]["fit"] = {}
            self.assertEqual(key(),"action25")
            action["kneePose"]["repairVersion"]=26
            self.assertEqual(key(),"action26")
            for version in (27,28,29,30,31):
                action["kneePose"]["repairVersion"]=version
                self.assertEqual(key(),f"action{version}")

    def test_finger_rejection_gets_separate_turn(self):
        prior = dict(mv.FIT_DEFAULTS,looseFist=1,fingerLag=1)
        hand = dict(approved=False,score=79,strokes=dict(fingers=.5,settle=.4))
        row = dict(strokes=prior,verdict=dict(fingers=hand,knee=dict(approved=True)))
        trial, detail = mv.isolated_plan([row],0,[])
        self.assertEqual(detail["owner"],"fingers")
        self.assertEqual(trial,dict(prior,digitCurl=.15,digitTiming=.4))
        hand["approved"] = True
        self.assertIsNone(mv.isolated_plan([row],0,[]))

    def test_repeated_pinch_uses_oblique_reference(self):
        row = dict(strokes=mv.FIT_DEFAULTS,verdict={"knee":dict(score=81,issue="三角夹点",approved=False)},
                   poseEvidence=dict(fit={"41":dict(beforeMM=1.,afterMM=.1)}))
        trial,detail=mv.isolated_plan([row,row],0,[])
        self.assertGreater(trial["fitSheet"],0)
        self.assertEqual(detail["node"],"deformation")
