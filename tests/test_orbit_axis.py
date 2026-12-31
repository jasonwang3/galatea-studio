"""Cross-density eye height must follow the same character and visible poles."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import artist
import cranial_fit as cf
from recognition import SheetIssue
from tests.test_jaw_profile import sample


def clay(h, padding=0):
    im,_,frame=sample(h)
    pixels=np.array(im)
    top=frame["y"]-h
    y,x=np.indices(pixels.shape[:2])
    eyelids=(abs(abs(x-frame["center"])/h-.155)<.06)
    pixels[eyelids & (abs(y-top-.54*h)<=.008*h)]=122
    pixels[eyelids & (y>top+.55*h) & (y<top+.60*h)]=189
    frame.update(mouth=round(top+.85*h),tops=[round(top)-padding],head=h+padding)
    return Image.fromarray(pixels),frame


def axis(level,span=.25,matched=None):
    def entry(v):
        return dict(level=v,height=600,sides=[v-.002,v+.002])
    return dict(native=dict(entry(level),span=span),matched=entry(level if matched is None else matched))


class VisibleOrbit(TestCase):
    def setUp(self):
        self.body=dict(orbit_axis=axis(.59),height=140,eye_level=.605)
        self.frame=dict(head=600)

    def goal(self,data):
        return cf._axis_goal(self.body,data,self.frame,.57)

    def test_unchanged_shape_survives_mask_dilation_and_resampling(self):
        im,fr=clay(140,1)
        small=cf._orbit_axis(im,fr)
        full=cf._orbit_axis(*clay(600),140)
        self.assertIn("native",small,small)
        self.assertIn("matched",full,full)
        self.body["orbit_axis"]=small
        self.assertIsNone(self.goal(full))
        self.assertLess(abs(full["matched"]["level"]-small["native"]["level"])*140,1)

    def test_nonexistent_eyes_never_replaced_by_raw_mask_target(self):
        im,_,f=sample(140)
        record=cf._orbit_axis(im,dict(f,mouth=120))
        self.assertIn("unavailable",record)
        self.body["orbit_axis"]=record
        with self.assertRaises(SheetIssue):
            self.goal(axis(.56))

    def test_minimax_step_is_bounded_and_protects_both_sides(self):
        proposed=axis(.57,.268,.574)
        goal=self.goal(proposed)
        self.assertAlmostEqual((goal-.57)*600,11)
        self.assertIsNone(self.goal(axis(.585,.255)))
        self.assertAlmostEqual((self.goal(axis(.61,.23))-.57)*600,-12)
        proposed["matched"]["sides"][0]=.589
        with self.assertRaises(SheetIssue):
            self.goal(proposed)

    def test_disagreement_does_not_become_a_one_dimensional_move(self):
        for candidate in (axis(.57,.24),axis(.57,.27,.596),axis(.57,.27,.585),
                          axis(.57,.251),axis(.54,.30),dict(native=axis(.57)["native"])):
            with self.subTest(candidate=candidate),self.assertRaises(SheetIssue):
                self.goal(candidate)

    def test_raster_dispute_can_request_a_check_but_cannot_supply_the_step(self):
        near=axis(.58,.26,.585)
        def solve(mask):
            body=dict(self.body,eye_level=mask)
            return cf._axis_goal(body,near,self.frame,.585)
        self.assertIsNone(solve(.59))
        self.assertIsNone(solve(.57))
        self.assertEqual(solve(.60),solve(.614))
        self.assertAlmostEqual((solve(.60)-.585)*600,5)
        self.assertIsNone(self.goal(axis(.58,.253,.585)))

    def test_prompt_describes_one_axis_and_keeps_legacy_jobs_reproducible(self):
        body=dict(self.body,sha256="a")
        job=dict(target="head",mode="full",i=0,brief="甲",drawing_limit=4,events=[],
                 head_registration=3,body_clay=body,spec=dict(traits={}),
                 chin_target=dict(head=140,width=20,lower=.142,setback=12,profile_height=140,source="a"))
        with patch.object(artist,"stage_requirements",return_value=""),patch.object(
                artist,"structure_reference",return_value=""),patch.object(
                artist,"identity_image",return_value=None),patch.object(artist,"_stage_images",return_value=[]):
            note=artist.instructions(job)
            for value in ("59.0%","25.0%","16.0%"):
                self.assertIn(value,note)
            self.assertNotIn("60.5%",note)
            body["sha256"]="b"
            with self.assertRaises(ValueError):
                artist.instructions(job)
            body["orbit_axis"]=dict(unavailable="遮挡")
            self.assertNotIn("60.5%",artist.instructions(job))
            del body["orbit_axis"]
            self.assertIn("60.5%",artist.instructions(job))

class AgeEvidence(TestCase):
    def setUp(self):
        self.job=dict(age_evidence_version=1,spec=dict(age=27))
        self.labels="眼眶与眉弓：无法判断。颧颊与下颌：遮挡。面中与下庭：下庭短。"

    def test_required_headings_cannot_train_an_age_correction(self):
        import engine
        event=dict(blind=dict(age=16,age_basis=self.labels),same_identity=True)
        self.assertEqual(len(engine._maturity_cues(event)),3)
        self.assertEqual(engine._maturity_cues(event,self.job),["面中下庭"])
        self.assertNotIn("成年骨相",engine._head_signals(self.job,event))
        plan=dict(actions={"成年骨相":dict(views=["整头"])})
        self.assertEqual(engine._check_calibration(self.job,plan,event)["成年骨相"],"unverified")
        self.assertTrue(engine.age_veto(27,16))

    def test_nonadjacent_descriptions_are_not_shared_across_regions(self):
        import engine
        event=dict(blind=dict(age=17,age_basis=dict(a="眼眶与眉弓",b="较浅",c="下颌角转折柔和，面中紧凑")))
        self.assertEqual(set(engine._maturity_cues(event,self.job)),{"颧颌","面中下庭"})
        self.assertIn("成年骨相",engine._head_signals(self.job,event))
        event.update(age_audit=dict(decision="unresolved"))
        self.assertNotIn("成年骨相",engine._head_signals(self.job,event))


class SeamProtection(TestCase):
    def step(self,first,second,enabled=True):
        import orbit_patch as orbit
        row=dict(h=600,view="正面",side=1,orbit=dict(closure=.041))
        edit=dict(landmarks=[row])
        original=dict(landing=3.,span=[17,1],shadow=[89,.48])
        previews=[dict(quality=original)]
        guesses=[]
        def measure(base,plan,*_):
            self.assertIs(base,source)
            moves=plan["landmarks"][0]["orbit"]["landing"]
            guesses.append(moves.get("inset_px",0))
            return [dict(quality=dict(original,**(first if len(guesses)==1 else second)))]
        source=object()
        with patch.object(orbit,"_preview",side_effect=measure):
            orbit.refine_landings(source,edit,[],None,previews,protect_shadow=enabled)
        return guesses,row["orbit"].get("landing"),previews[0]["quality"]

    def test_seam_only_replans_from_original_and_keeps_same_limits(self):
        worse=dict(landing=.58,shadow=[89,.51],span=[17,0])
        better=dict(landing=.59,shadow=[89,.44],span=[17,0])
        attempts,move,q=self.step(worse,better)
        self.assertEqual(attempts,[0,1])
        self.assertEqual(move,dict(inset_px=1,before=3.,after=.59))
        self.assertEqual(q["span"][1],0)
        for bad in (worse,dict(better,span=[17,2]),dict(better,landing=2.87)):
            attempts,move,q=self.step(worse,bad)
            self.assertIsNone(move)
            self.assertEqual(q["landing"],3.)
        self.assertEqual(self.step(worse,better,False)[:2],([0],None))

    def test_only_identified_shadow_conflicts_get_a_second_step(self):
        for issue in (dict(landing=.7,span=[17,2]),dict(landing=2.86,shadow=[89,.52])):
            self.assertEqual(self.step(issue,{})[:2],([0],None))
        self.assertEqual(self.step(dict(landing=.65),{})[:2],([0],dict(before=3.,after=.65)))

    def test_verified_inset_is_bound_to_the_previous_measurement(self):
        import orbit_patch as orbit
        row=dict(view="正面",side=1,orbit=dict(landing_ref={"slope":.1}))
        stamp=dict(reference={"slope":.1},before=3.,measured=.59,inset_px=1)
        with patch.object(orbit,"landing_error",return_value=.59):
            orbit._retain_landing(None,row,stamp)
            self.assertEqual(row['orbit']['landing']['inset_px'],1)
            with self.assertRaises(SheetIssue):
                orbit._retain_landing(None,row,dict(stamp,inset_px=2))
