from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image
import cranial_fit as cf
import clay_relief
import orbit_patch as orbit
import sheet_landmarks as marks
from recognition import SheetIssue


class Temple(TestCase):
    def test_plateau_covers_oblique_tip_without_sliding_ear(self):
        h,cx=580.,858
        stop,width=cf._temple_plateau(1,[(805,331),(824,338)],cx,h,-7)
        self.assertEqual(stop,-.167)
        self.assertLess(width,.081)
        x=np.arange(730,910)
        gate=cf._smooth(((x-cx)/h-stop)/width)
        self.assertTrue(np.all(gate[x<=cx+h*stop]==0))
        self.assertTrue(np.all(gate[x>=805-round(h*.006)]==1))
        self.assertLess(np.max(abs(np.diff(gate*7))),.58)

    def test_insufficient_width_is_not_a_license_to_move_the_ear(self):
        with self.assertRaises(SheetIssue):
            cf._temple_plateau(1,[(770,320),(791,325)],858,580.,-8)
        with self.assertRaises(SheetIssue):
            cf._temple_plateau(2,[(100,50)],20,400.,7)


class Landing(TestCase):
    def setUp(self):
        self.row=dict(part="眼睑",view="正侧",side=1,h=500,
                      orbit=dict(contact=[80,80],landing_ref=dict(offset=0,slope=.15,contrast=55)))
        self.y,self.x=np.mgrid[:160,:180]

    def field(self,d):
        return 170-35*np.tanh((self.y-80-(self.x-80)*.15-d)/1.4)

    def test_measurement_rejects_flat_or_discontinuous_evidence(self):
        self.assertIsNone(orbit.landing_error(self.x*0.,self.row))
        self.assertLess(orbit.landing_error(self.field(.45),self.row),.58)
        self.assertGreater(orbit.landing_error(self.field(2.5),self.row),2.3)
        double=np.full(self.x.shape,180.)
        double[77:]-=42
        double[83:]-=42
        self.assertIsNone(orbit.landing_error(double,self.row))

    def test_prior_gain_must_be_present_in_actual_pixels(self):
        g=self.field(.45)
        stamp=dict(reference=self.row['orbit']['landing_ref'],measured=orbit.landing_error(g,self.row),before=2.)
        orbit._retain_landing(g,self.row,stamp)
        self.assertEqual(orbit.check_landing(g,self.row),stamp['measured'])
        with self.assertRaises(marks.LidConflict):
            orbit._retain_landing(self.field(1.),self.row,stamp)
        with self.assertRaises(marks.LidConflict):
            orbit.check_landing(self.field(1.),self.row)
        with self.assertRaises(marks.LidConflict):
            orbit._retain_landing(g,self.row,dict(stamp,reference={}))

    def test_fairing_cannot_release_lower_arc(self):
        row=self.row
        model=dict(row["orbit"],upper=.12,lower=.78,radius=.173,azimuth=44,closure=.04101)
        u,v=(self.x-80)/500.,(self.y-80)/500.
        field=orbit._register_landing(model,"正侧",u,v,False)
        keep=(v>=.024)|(u<=.003)|(u>=.041)
        np.testing.assert_array_equal(v[keep],field[keep])
        self.assertGreater(np.max(abs(v-field)),0.)
        self.assertGreater(np.min(np.diff(field,axis=0)),0.)


class Ear(TestCase):
    def setUp(self):
        self.y,self.x=np.mgrid[:200,:220]
        self.patch=(145+50*np.sin(.19*self.x+.09*self.y)*np.cos(.17*self.y)).astype(float)
        self.row=dict(part="耳廓",view="正侧",side=1,h=500.,rim=[95,78],fork=[80,95],
                      concha=[90,110],tragus=[115,140],inner_only=True)

    def test_tracking_bounded_no_photometric_only_motion(self):
        loc=[80,72]
        p,c=marks._ear_match(self.patch,self.patch*1.1+3,loc,500.)
        self.assertEqual(p,loc)
        self.assertEqual(c,1.)
        with self.assertRaises(marks.WeakLandmark):
            marks._ear_match(self.patch,self.patch*0.,loc,500.)
        with self.assertRaises(marks.WeakLandmark):
            marks._ear_match(self.patch,np.roll(self.patch,4,axis=1),loc,500.)

    def test_secondary_edge_is_not_inferred_from_nominal_gap(self):
        ear=dict(self.row,concha=[103,94])
        with self.assertRaises(marks.WeakLandmark):
            marks._distinct_concha(self.patch*0.,ear,500,1)
        signal=165-30*np.tanh((self.y-112)/2.)*np.exp(-((self.x-96)/7.)**2)
        marks._distinct_concha(signal,ear,500,1)
        self.assertLessEqual(abs(ear["concha"][1]-112),1)

    def test_wrong_new_fork_reanchored_crown_excluded(self):
        im=Image.fromarray(self.patch.astype('uint8'))
        root={key:self.row[key] for key in ('rim','fork','concha','tragus')}
        row=dict(self.row,concha=[107,94])
        with patch.object(marks,'_ear',return_value=root):
            marks.track_ears(im,im,[(90,12,500)]*3,[row],[dict(part="耳廓",views=["正侧"],detail="对耳轮分叉")])
        self.assertEqual(row["concha"],[90,110])
        self.assertEqual(row["ear_track"]["observed"]["concha"],[107,94])
        box,w=marks.envelope(row,im.size)
        self.assertFalse(w[:79-box[1]].any())
        checks=marks.coverage([row],[(2,"耳廓",box,w)],self.patch*0)
        self.assertEqual(len(checks),3)

    def test_helix_operation_samples_the_arc_instead_of_the_notch(self):
        signal=180-50*np.tanh((self.y-78-.013*(self.x-95)**2)/2.)
        im=Image.fromarray(signal.astype('uint8'))
        row=dict(self.row,inner_only=False)
        marks.track_ears(im,im,[(90,12,500)]*3,[row],[dict(part="耳廓",views=["正侧"],detail="平顺耳轮前上段内缘")])
        box,w=marks.envelope(row,im.size)
        checks=marks.coverage([row],[(2,"耳廓",box,w)],self.patch*0)
        self.assertEqual([p["point"] for p in checks],["helix_back","helix_top","helix_front"])
        self.assertLess(box[3],row["tragus"][1])

    def test_donor_edge_and_neighbour_are_separate(self):
        original=np.full((60,70,3),185,np.uint8)
        donor=original.copy()
        donor[:,25:27]=80
        donor[:7,:]=119
        w=np.zeros((60,70))
        w[13:47,10:56]=1
        before=donor.copy()
        clay_relief._ear_material(original,donor,w,500)
        self.assertLessEqual(abs(donor[30].astype(float)-185).max(),4.)
        np.testing.assert_array_equal(before[w==0],donor[w==0])
