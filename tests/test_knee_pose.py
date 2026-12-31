import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import motion_vision as mv


def row(stage,n=10):
    return dict(stage=stage, strokes=dict(mv.POSE_DEFAULTS),
                verdict={"knee":dict(approved=False,score=82,strokes={})},
                trace=[dict(frame=41,side="L",source="skin",
                            bends=dict(skin=19,helper=17,physics=8,final=n))])


class TestPose(unittest.TestCase):
    def test_cannot_refill_after_interruption_or_old_checkpoint(self):
        with TemporaryDirectory() as folder:
            source=Path(folder)/"action24-test.bin"
            self.assertEqual(mv.claim_pose_round(source),1)
            self.assertEqual(mv.claim_pose_round(source),2)
            self.assertEqual(mv.claim_pose_round(source,9),9)
            self.assertEqual(mv.claim_pose_round(source),10)
            self.assertIsNone(mv.claim_pose_round(source))

    def test_actual_rejected_trace_routes_to_binding(self):
        history=[row("首轮"),row("雕刻1",20)]
        controls,detail=mv.pose_plan(history,0,[])
        self.assertEqual(detail['difference']['final'],10)
        self.assertEqual(detail['node'],'binding')
        self.assertEqual(detail['measuredStage'],'雕刻1')
        self.assertLess(controls['poseArc'],history[0]['strokes']['poseArc'])
        other=mv.pose_plan(history,0,[dict(strokes=controls,diagnosis=detail)])
        self.assertNotEqual(controls,other[0])

    def test_switch_structure_and_preserve_neighbours(self):
        history=[row(i) for i in range(7)]
        history[0]['strokes'].update(hip=.3,rim=.8)
        controls,d=mv.pose_plan(history,0,[])
        self.assertEqual(d['node'],'structural')
        self.assertEqual(controls['rim'],.8)
        self.assertEqual(controls['hip'],.3)
        self.assertNotIn('kneeSling',controls)

    def test_initial_bake_counts(self):
        self.assertEqual(mv.budget(dict(kneePose={})),9)
        self.assertEqual(mv.budget({}),10)
        self.assertNotEqual(mv.limit_reason(9),mv.limit_reason())

    def test_no_stack_or_mutation(self):
        old=dict(sculpt=dict(hip=.25,kneeSling=1,hingeScale=1))
        shape=mv.pose_shape(old,{})
        self.assertEqual(old['sculpt']['hingeScale'],1)
        self.assertNotIn('hingeScale',shape['sculpt'])
        self.assertEqual(shape['sculpt']['hip'],.25)
        self.assertEqual(shape['sculpt']['posePSD'],1)

    def test_early_shape_return_and_concurrent_digits(self):
        z=row('首轮')
        z['trace'][0]['bends'].update(helper=8.5,physics=8.8,shape=23)
        z['strokes'].update(looseFist=1,fingerLag=1)
        z['verdict']['fingers']=dict(approved=False,strokes=dict(fingers=.3,settle=.4))
        self.assertEqual(mv.pose_plan([z],0,[])[1]['node'],'structural')
        self.assertEqual(mv.finger_adjustment([z],0,[]),dict(digitCurl=.3,digitTiming=.4))
        z['verdict']['fingers']['approved']=True
        self.assertEqual(mv.finger_adjustment([z],0,[]),{})

    def test_merge_controls_only_from_safe_hand(self):
        start=row(0)
        start['strokes'].update(looseFist=1,fingerLag=1)
        start['verdict']['fingers']=dict(approved=False,strokes=dict(fingers=.35))
        other=row(1)
        other['strokes'].update(digitCurl=.2,digitTiming=.1)
        other['verdict'].update({k:dict(approved=True,score=86) for k in ('fingers','wrist','armChain')})
        other['veto']=['hip']
        self.assertEqual(mv.finger_adjustment([start,other],0,[]),dict(digitCurl=.2,digitTiming=.1))
        self.assertFalse(start["verdict"]["fingers"]["approved"])
        other['veto'].append('wrist')
        self.assertNotEqual(mv.finger_adjustment([start,other],0,[])['digitCurl'],.2)

    def test_structural_fit_and_neighbour_controls(self):
        history=[]
        for j in range(6):
            r=row(j,10+j)
            r['veto']=['hip'] if j else []
            r['verdict']['hip']=dict(approved=j==0,strokes={'outerHem':.2})
            r['kneeHold']={'turn':[1.8]}
            r['strokes']['poseTilt']=.1*j
            history.append(r)
        controls,diag=mv.pose_plan(history,0,[])
        self.assertEqual(controls['poseGuard'],1)
        self.assertEqual(mv.pose_neighbours(history,0,[],controls,diag),{'hip','knee'})
        self.assertGreater(controls['cuffTurn'],0)
        self.assertNotIn('cuffTurn',history[0]['strokes'])
