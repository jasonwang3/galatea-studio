from copy import deepcopy
from unittest import TestCase

import numpy as np

import canthus_fit as fit
from recognition import SheetIssue


class CanthusFit(TestCase):
    def setUp(self):
        self.row = dict(part="眼睑", view="正面", side=1, meeting=[90,90], tip=[71,85], h=500,
                        orbit=dict(contact=[90,90],landing_ref=dict(slope=.11,offset=0.),
                                   lower_support=dict(start=.26,curve=.004,length=23)))
        self.ref = fit.reference(self.row)
        y,x = np.mgrid[-90:91,-90:91]
        self.x, self.y = x, y
        self.gray = self.field()
        self.stamp = dict(reference=self.ref,measured=fit.measure(self.gray,self.ref),prior=[4,4])
        self.source = np.repeat(np.rint(self.gray).astype("uint8")[...,None],3,axis=2)

    def field(self, upper=0, lower=0):
        v = self.y-.11*self.x-upper
        u = self.x-.26*self.y-.004*self.y**2-lower
        return 200-75/(1+np.exp(-np.minimum(v,u)))

    def test_two_independent_scans_with_mirrored_cameras(self):
        a,b = self.stamp["measured"]
        self.assertLess(max(a,b),.15)
        self.assertGreater(fit.measure(self.field(upper=1.6),self.ref)[0],1.4)
        self.assertGreater(fit.measure(self.field(lower=1.6),self.ref)[1],1.4)
        self.assertEqual([a,b],fit.measure(self.gray[:,::-1],dict(self.ref,side=-1)))
        self.assertIsNone(fit.measure(self.gray*0,self.ref))
        self.assertIsNone(fit.measure(self.gray,dict(self.ref,origin=[0,0])))

    def test_ambiguous_or_unresolved_turn_does_not_validate(self):
        gray = self.gray.copy()
        gray[:,102] = 200-50*(self.y[:,0]>-3)-50*(self.y[:,0]>4)
        self.assertIsNone(fit.measure(gray,self.ref))
        fit.retain(self.gray,self.row,self.stamp)
        fit.verify(self.gray,self.row)
        for g in [self.field(lower=2),self.field(upper=2),gray]:
            with self.assertRaises(SheetIssue):
                fit.verify(g,self.row)

    def test_replay_is_local_and_cannot_move_the_registration_or_step(self):
        row = self.row
        row["orbit"]["canthus_fit"] = dict(self.stamp,radius=.007,step=.8)
        out = self.source.copy()
        fit.apply(self.source,out,row,.8)
        mask = (self.x**2+self.y**2)<(.035*row["h"])**2
        self.assertTrue((out!=self.source).any())
        np.testing.assert_array_equal(out[~mask],self.source[~mask])
        again = self.source.copy()
        fit.apply(self.source,again,deepcopy(row),.8)
        np.testing.assert_array_equal(out,again)
        for k,val in [("step",1.2),("radius",.03),("reference",dict(self.ref,origin=[91,90]))]:
            with self.subTest(k=k), self.assertRaises(SheetIssue):
                changed = deepcopy(row)
                changed["orbit"]["canthus_fit"][k] = val
                fit.apply(self.source,again,changed,.8)

    def test_validated_history_is_side_specific_and_never_reapplied(self):
        stamp = dict(self.stamp,measured=fit.measure(fit.clay._gray(self.source),self.ref))
        assembly = dict(source="clay",outside=0,output="h",construction=dict(
            applied={"眼睑":dict(preview=[dict(canthus=stamp)])}))
        event = dict(file="f",hash="h",i=0,same_identity=True,head_assembly=assembly)
        job = dict(events=[event],head_assembly=assembly,body_clay={"sha256":"clay"})
        def inherit(src,ev):
            left = deepcopy(self.row)
            right = dict(deepcopy(self.row),side=-1)
            edit = dict(file="f",sha256=src,landmarks=[left,right])
            fit.inherit(dict(job,events=[ev]),edit,self.source)
            self.assertNotIn("retained_canthus",right["orbit"])
            self.assertNotIn("canthus_fit",left["orbit"])
            return left["orbit"].get("retained_canthus")
        self.assertEqual(inherit("h",event)["prior"],stamp["measured"])
        self.assertIsNone(inherit("other",event))
        for change in (dict(same_identity=False),dict(i=1),dict(fatal=True),dict(unresolved=True)):
            self.assertIsNone(inherit("h",dict(event,**change)))
        local = dict(output="next",plan_hash="p",outside=0,contour=dict(canthi=[stamp]))
        self.assertIsNotNone(inherit("next",dict(event,hash="next",head_assembly={},local_edit=local)))
        local["outside"] = 1
        self.assertIsNone(inherit("next",dict(event,hash="next",head_assembly={},local_edit=local)))

    def test_failure_on_an_adjacent_reference_cannot_qualify_as_inheritance(self):
        for ref in (dict(self.ref,side=-1),dict(self.ref,view="正侧")):
            with self.assertRaises(SheetIssue):
                fit.retain(self.gray,self.row,dict(self.stamp,reference=ref))
        with self.assertRaises(SheetIssue):
            fit.retain(self.field(upper=3),self.row,self.stamp)
