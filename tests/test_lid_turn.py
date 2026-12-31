from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import canthus_fit as fit
import lid_turn
from recognition import SheetIssue


class NativeTurn(TestCase):
    def setUp(self):
        self.row = dict(view="斜侧",side=1,h=500,meeting=[60,60],
                        orbit=dict(closure=.04,lower_support=dict(start=.36,curve=.008,length=23)))
        v,u = np.mgrid[-60:61,-60:61]
        self.gray = 220-95*np.exp(-((v-.12*u-2.6)/2.5)**2)
        self.ref = lid_turn.reference(self.gray,self.row)

    def test_subpixel_trough_not_strongest_shoulder_and_mirror(self):
        np.testing.assert_allclose(self.ref["trough"],[2.6,.12],atol=.012)
        mirrored = lid_turn.reference(self.gray[:,::-1],dict(self.row,side=-1))
        self.assertEqual(mirrored,dict(self.ref,side=-1))
        self.assertEqual(lid_turn.deviation(self.gray,self.ref),[0,0])
        missing = self.gray.copy()
        missing[64,68] = 220
        loss = lid_turn.deviation(missing,self.ref)
        self.assertGreater(loss[0],75)
        self.assertEqual(loss[1],0)

    def test_broken_ambiguous_or_unbounded_track_cannot_supply_a_reference(self):
        for value in (220.,60.):
            gray = self.gray.copy()
            gray[66:70,74] = value
            if value==220:
                gray[:,74] = value
            with self.assertRaises(SheetIssue):
                lid_turn.reference(gray,self.row)
        for row in (dict(self.row,meeting=[2,2]),dict(self.row,h=200),
                    dict(self.row,orbit=dict(closure=.04)),
                    dict(self.row,orbit=dict(self.row["orbit"],landing_ref={"offset":0}))):
            with self.assertRaises(SheetIssue):
                lid_turn.reference(self.gray,row)

    def test_restore_only_inside_aperture_and_authorised_envelope(self):
        base = np.repeat(self.gray[...,None],3,axis=2).astype("uint8")
        field = np.ones_like(self.gray)
        field[:,79:] = 0
        def solve(rad=.014,width=.008):
            return lid_turn.surface(base,self.ref,rad,width,(0,0,121,121),field,.8)
        target,alpha = solve()
        self.assertTrue((alpha[:,:58]==0).all())
        self.assertEqual(alpha[66,76,0],1.)
        self.assertTrue((alpha[:,79:]==0).all())
        self.assertTrue(np.array_equal(base,target))
        for radius,width in [(.11,.006),(.009,.5)]:
            with self.assertRaises(SheetIssue):
                solve(radius,width)

    def test_fixed_camera_rejects_new_step_after_pinning(self):
        stamp = dict(reference=self.ref,measured=[.4,.2,2.,2.],camera=[54,12,500],drift=2.)
        row = dict(self.row,orbit=dict(retained_canthus=stamp))
        with patch.object(fit,"measure",return_value=[.4,.2]),patch.object(
                fit.marks,"_eye",return_value={"meeting":[62,60]}) as detect:
            self.assertEqual(fit.verify(self.gray,row)["measured"],[.4,.2,0.,0.])
            detect.return_value["meeting"] = [62,62]
            with self.assertRaises(SheetIssue):
                fit.verify(self.gray,row)
            changed = self.gray.copy()
            changed[64,68] += 5
            detect.return_value["meeting"] = [62,60]
            with self.assertRaises(SheetIssue):
                fit.verify(changed,row)

    def test_no_landing_is_not_a_pass_for_the_original_solver(self):
        q = dict(span=[25,2],shadow=[12,1],unsupported=[5,2])
        with patch.object(fit.clay,"_spur",return_value=1):
            limits = fit._limits(q,self.gray,self.row)
            self.assertFalse(fit._holds(limits,q,self.gray,self.row))
            self.assertTrue(fit._holds(limits,q,self.gray,self.row,native=True))
            for key in q:
                worse = deepcopy(q)
                worse[key][1] += .01
                self.assertFalse(fit._holds(limits,worse,self.gray,self.row,native=True))
            self.assertFalse(fit._holds(dict(limits,landing=.3),q,self.gray,self.row,native=True))


class CornerHistory(TestCase):
    def setUp(self):
        v,u = np.mgrid[-65:66,-65:66]
        field = 220-90/(1+np.exp(-np.minimum(v-.15*u,u-.3*v-.006*v**2)))
        base = np.repeat(np.rint(field).astype("uint8")[...,None],3,axis=2)
        self.base = base
        self.row = dict(view="正侧",meeting=[65,65],h=500,side=1,orbit=dict(closure=.03))
        ref = dict(view="正侧",origin=[65,65],h=500,side=1,upper=[0,.15],lower=[.3,.006])
        self.stamp = dict(reference=ref,measured=fit.measure(fit.clay._gray(base),ref),prior=[2,2])
        self.assertIsNotNone(self.stamp["measured"])
        self.event = dict(hash="a",file="1.png",i=0,same_identity=True,
                          local_edit=dict(output="a",plan_hash="ok",outside=0,contour=dict(canthi=[self.stamp])))
        self.edit = dict(sha256="a",file="1.png")

    def test_unrelated_edit_preserves_limit_for_later_eye_round(self):
        out = self.base.copy()
        out[8:15,12:20] = 240
        contour = {}
        fit.carry(dict(events=[self.event]),self.edit,self.base,out,contour)
        self.assertEqual(contour["canthi"],[dict(self.stamp,prior=self.stamp["measured"])])
        second = dict(self.event,hash="b",file="2.png",
                      local_edit=dict(output="b",plan_hash="p",outside=0,contour=contour))
        fit.inherit(dict(events=[self.event,second]),dict(file="2.png",sha256="b",landmarks=[self.row]),out)
        self.assertEqual(self.row["orbit"]["retained_canthus"],contour["canthi"][0])
        self.assertNotIn("canthus_fit",self.row["orbit"])
        fit.carry(dict(events=[self.event]),self.edit,self.base,out,contour)
        self.assertEqual(len(contour["canthi"]),1)

    def test_no_transfer_from_unrelated_or_damaged_inputs(self):
        for change in (dict(hash="wrong"),dict(same_identity=False),dict(unresolved=True),dict(fatal=True)):
            contour = {}
            fit.carry(dict(events=[dict(self.event,**change)]),self.edit,self.base,self.base,contour)
            self.assertEqual(contour,{})
        bad = np.roll(self.base,3,axis=0)
        for src,dst in ((bad,self.base),(self.base,bad)):
            with self.assertRaises(SheetIssue):
                fit.carry(dict(events=[self.event]),self.edit,src,dst,{})
