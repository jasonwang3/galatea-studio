from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image

import profile_contour as pc
import body_skin
from recognition import SheetIssue


class ContinuousProfile(TestCase):
    def test_fractional_threshold_interpolation(self):
        level=np.array([[4.,.25,-.75,-1.],[3.,3.,-1.,-2.],[2.,2.,2.,1.]])
        crossings=pc._crossings(level,np.ones(3))
        self.assertEqual(crossings[:2].tolist(),[1.25,1.75])
        self.assertTrue(np.isnan(crossings[2]))

    def test_plateau_center_is_not_first_max(self):
        edge=np.full(170,125)
        edge[141:]=90
        mid,ties,_=pc._bend(edge,100,161,4)
        self.assertEqual(mid,140.5)
        self.assertEqual(ties,list(range(137,145)))
        edge[139]-=1
        other,peaks,_=pc._bend(edge,100,161,4)
        self.assertLess(abs(other-mid),.02)
        self.assertNotEqual(ties,peaks)

    def test_separated_bends_are_ambiguous(self):
        edge=np.full(170,124)
        edge[117:]-=20
        edge[140:]-=20
        with self.assertRaisesRegex(SheetIssue,"多个分离"):
            pc._bend(edge,100,160,4)

    def test_tied_turn_uses_only_observed_subpixel_drops(self):
        edge=np.full(170,125.)
        edge[141:]=90.
        ties=[137,138]
        self.assertIsNone(pc._turn_evidence(edge,ties,4)["winner"])
        edge[134]+=.25
        self.assertEqual(pc._turn_evidence(edge,ties,4)["winner"],138)
        edge[133]+=.45
        self.assertEqual(pc._turn_evidence(edge,ties,4)["winner"],137)
        edge[141]=np.nan
        self.assertIsNone(pc._turn_evidence(edge,ties,4)["winner"])

    def test_no_edge_no_inferred_chin(self):
        with self.assertRaisesRegex(SheetIssue,"证据不足"):
            pc._bend(np.full(170,120),100,160,4)

    def test_new_checks_never_exempt_existing_locks(self):
        arc={"projection":15.12,"throat":141.1}
        ref=dict(head=139.,profile_height=138,setback=17,mouth=131,width=28.,lower=.143,
                 tops=[0,1,2],crown=[90,95,101],arc=arc)
        changed=dict(ref,setback=18,profile_height=137)
        self.assertEqual([e["key"] for e in body_skin.discrepancies(ref,changed)],["profile_height","setback"])
        moved=dict(ref,arc={"projection":16.,"throat":142.})
        self.assertEqual([e["key"] for e in body_skin.discrepancies(ref,moved)],["throat","projection"])
        self.assertFalse(body_skin.discrepancies(ref,dict(ref)))
        del moved["arc"]
        with self.assertRaisesRegex(SheetIssue,"复测记录"):
            body_skin.discrepancies(ref,moved)

    def test_joint_registration_is_identity_for_unchanged_input(self):
        arc=dict(nose_y=105.,throat=141.,stations=[[105,70],[119,62],[127,55],[133,50],[137,48],[146,14]])
        ref=dict(head=139.,tops=[0,0,15],bottoms=[955,955,955],arc=arc)
        y=np.arange(0,250)
        x=np.arange(-112,113)[None,:]
        sx,sy=np.broadcast_arrays(x.astype(float),y[:,None].astype(float))
        u,v=pc.register(ref,ref,y,x,sx,sy,{})
        np.testing.assert_allclose(u,sx)
        np.testing.assert_allclose(v,sy)
        u,v=pc.register(ref,ref,y,x,sx,sy,dict(shelf=.5,bend=-.5,apex=.5))
        self.assertTrue(np.any(np.abs(u-sx)>.1))
        self.assertTrue(np.any(np.abs(v-sy)>.1))
        self.assertTrue(np.array_equal(u[:114],sx[:114]))
        self.assertTrue(np.array_equal(v[206:],sy[206:]))

    def test_crown_and_profile_mismatch_is_not_a_local_correction(self):
        arc=dict(nose_y=105.,throat=141.,stations=[[105,70],[119,62],[127,55],[133,50],[137,48],[146,14]])
        ref=dict(head=139.,tops=[0,0,15],bottoms=[955,955,955],arc=arc)
        src=dict(ref,arc=dict(arc,stations=[[y,x+16] for y,x in arc["stations"]]))
        y=np.arange(250)
        x=np.arange(-112,113)[None,:]
        sx,sy=np.broadcast_arrays(x.astype(float),y[:,None].astype(float))
        with self.assertRaisesRegex(SheetIssue,"偏移超出"):
            pc.register(ref,src,y,x,sx,sy,{})

    def test_station_budgets_do_not_expand_or_confuse_apex_and_shelf(self):
        stations=np.array([[105,70],[119,62],[127,55],[133,50],[137,48],[146,14]],float)
        ref=dict(arc=dict(throat=140.,stations=stations.tolist()))
        stations[:,1]+=[0,0,8.,-7.,8.5,0]
        src=dict(arc=dict(stations=stations.tolist()))
        low,high=pc.station_limits(ref,src,[3.,1.8,2.])
        np.testing.assert_allclose(low,[-3.,-1.8,-1.68],atol=.000011)
        np.testing.assert_allclose(high,[.68,1.8,.18],atol=.000011)
        stations[2,1]+=1
        with self.assertRaisesRegex(SheetIssue,"偏移超出"):
            pc.station_limits(ref,dict(arc=dict(stations=stations.tolist())),[3.,1.8,2.])


class JointIntervals(TestCase):
    def setUp(self):
        arc=dict(projection=15.,throat=141.,raster_rows=[128],stations=[
            [105,70],[119,62],[126.9,55],[133,50],[137,48],[146,14]])
        self.ref=dict(head=139.,profile_height=138,setback=17,mouth=131,width=28.,lower=.143,
                      tops=[0,1,2],crown=[90,95,101],arc=arc,cuts=[160,500,820],
                      borders=[0,340,665,1024])
        self.hi=np.array([3.,1.8,2.])

    def sample(self,pixel,projection,**arc):
        return dict(self.ref,setback=pixel,arc=dict(self.ref["arc"],projection=projection,**arc))

    def plans(self,samples):
        return list(pc.boundary_plans(self.ref,samples,-self.hi,self.hi))

    def test_subdivision_uses_adjacent_measured_endpoints(self):
        samples={(0.,0.,0.):self.sample(15,14.68),(1.,0.,0.):self.sample(16,15.4),
                 (1.25,0.,0.):self.sample(17,15.6)}
        label,trial,row=self.plans(samples)[0]
        self.assertEqual(label,"整数边界细分")
        np.testing.assert_allclose(trial,[1.125,0.,0.])
        self.assertEqual(row["discrete"],[-1,0])
        samples[tuple(trial)]=self.sample(16,15.47)
        np.testing.assert_allclose(self.plans(samples)[0][1],[1.1875,0.,0.])
        samples[1.1875,0.,0.]=self.sample(16,15.52)
        self.assertFalse(any(label=="整数边界细分" for label,*_ in self.plans(samples)))

    def test_discrete_height_drives_both_directions_even_inside_continuous_tolerance(self):
        for scale in (-1,1):
            h=self.ref["profile_height"]+scale
            for turns in ([h],[h,h+1]):
                measured=dict(self.sample(17,15.,turn=dict(rows=turns,winner=h)),profile_height=h)
                name,(x,y,z)=next(pc.proposals(self.ref,measured))
                self.assertGreater(y*scale,0.)
                self.assertEqual((x,z),(0.,0.))
                self.assertIn("纵向",name)
                self.assertEqual(body_skin.discrepancies(self.ref,measured)[0]["key"],"profile_height")

    def test_vertical_correction_remeasures_chin_band_before_horizontal_step(self):
        image=Image.new("RGB",(1024,225))
        trace=[]
        before=dict(self.sample(14,14.12,turn=dict(rows=[137,138],winner=137),throat=141.02),profile_height=137)
        readings=[self.sample(16,14.95),self.sample(17,15.29)]
        with patch.object(body_skin,"_sample",return_value=image),patch.object(body_skin,"measure",side_effect=readings):
            _,m=body_skin._joint_fit(image,self.ref,self.ref,{},image,before,trace)
        self.assertEqual(len(trace),2)
        self.assertLess(trace[0]["profile"],0)
        self.assertAlmostEqual(trace[0]["depth"],.88)
        self.assertEqual(trace[0]["profile"],trace[1]["profile"])
        self.assertEqual([v["key"] for v in trace[0]["violations"]],["setback"])
        self.assertFalse(body_skin.discrepancies(self.ref,m))

    def test_opposite_jumps_and_limited_resolution(self):
        a,b=self.sample(16,14.8),self.sample(18,15.2)
        self.assertEqual(self.plans({(-.1,0.,0.):a,(.1,0.,0.):b})[0][0],"整数边界细分")
        self.assertFalse(self.plans({(0.,0.,0.):a,(.01,0.,0.):b}))

    def test_unknown_or_incompatible_evidence_has_no_interval(self):
        a=self.sample(16,15.1)
        self.assertFalse(self.plans({(0.,0.,0.):a}))
        for b in [self.sample(16,15.6),self.sample(17,15.8,throat=142.)]:
            self.assertFalse(self.plans({(0.,0.,0.):a,(.6,0.,0.):b}))
        self.assertFalse(self.plans({(0.,0.,0.):a,(.6,.2,0.):self.sample(17,15.8)}))

    def test_throat_compensation_requires_two_improving_axes_and_one_stable_turn(self):
        origin=(.64,0.,.97)
        for sign in (-1,1):
            baseline=self.sample(17,15+.57*sign,throat=141+.067*sign,turn=dict(rows=[138]))
            baseline["arc"]["stations"]=[row[:] for row in self.ref["arc"]["stations"]]
            baseline["arc"]["stations"][2][0]=.9*baseline["arc"]["throat"]
            def solve(row,more=None):
                samples={origin:row,**(more or {})}
                return list(pc._vertical_section(self.ref,origin,samples,-self.hi,self.hi))
            (trial,evidence),=solve(baseline)
            self.assertAlmostEqual(trial[0],origin[0])
            self.assertAlmostEqual(trial[2],origin[2])
            self.assertGreater(sign*trial[1],0)
            self.assertLess(abs(trial[1]),.5)
            probe=self.sample(17,15+.51*sign,throat=141+.009*sign,turn=dict(rows=[138]))
            (next_step,proof),=solve(baseline,{tuple(trial):probe})
            self.assertGreater(proof["response"],0)
            self.assertLessEqual(abs(next_step[1]),2*abs(trial[1])+.00001)
            self.assertGreater(abs(next_step[1]),abs(trial[1]))
            for change in (dict(throat=141+.08*sign),dict(projection=15+.58*sign),
                           dict(raster_rows=[129]),dict(turn=dict(rows=[137,138]))):
                invalid=dict(probe,arc=dict(probe["arc"],**change))
                self.assertFalse(solve(baseline,{tuple(trial):invalid}))
            for change in (dict(throat=141-.1*sign),dict(projection=15+.49*sign),
                           dict(turn=dict(rows=[137,138])),dict(stations=[])):
                self.assertFalse(solve(dict(baseline,arc=dict(baseline["arc"],**change))))
            self.assertFalse(solve(dict(baseline,setback=16)))
            self.assertFalse(solve(dict(baseline,profile_height=137)))

    def test_plateau_is_signed_and_pivots_about_the_continuous_section(self):
        for sign in (-1,1):
            samples={(x*sign,0.,0.):self.sample(17-sign,15+sign*g)
                     for x,g in ((1.,.15),(1.25,.4),(1.5,.63))}
            (label,trial,info),=self.plans(samples)
            self.assertEqual(label,"整数平台截面分离")
            self.assertEqual(info["centre"],127.4)
            self.assertEqual(info["discrete"],[-sign]*3)
            self.assertIn(tuple(trial),samples)
            a,b=info["response"]
            self.assertAlmostEqual((b-a)*info["slope"],sign*.5,places=5)
            self.assertLessEqual(abs(info["slope"]),.85)

    def test_plateau_refuses_ambiguous_or_disconnected_evidence(self):
        first=self.sample(16,15.1)
        end=self.sample(16,15.7)
        for mid in (self.sample(16,15.4,raster_rows=[128,130]),self.sample(16,15.4,raster_rows=[129]),
                    self.sample(16,15.4,throat=142),self.sample(16,15.0),self.sample(16,15.4,stations=[])):
            self.assertFalse(self.plans({(1.,0.,0.):first,(1.25,0.,0.):mid,(1.5,0.,0.):end}))
        self.assertFalse(self.plans({(1.,0.,0.):first,(1.25,.1,0.):self.sample(16,15.4),(1.5,0.,0.):end}))

    def test_plateau_remeasures_original_colour_and_respects_step_budget(self):
        image=Image.new("RGB",(1024,225))
        trace=[]
        candidates=[self.sample(16,15.4),self.sample(16,15.2),self.sample(16,15.63),self.sample(17,15.29)]
        with patch.object(body_skin,"_sample",return_value=image) as resample, \
                patch.object(body_skin,"measure",side_effect=candidates):
            _,m=body_skin._joint_fit(image,self.ref,self.ref,{},image,self.sample(16,15.1),trace)
        self.assertTrue(all(t.args[0] is image for t in resample.call_args_list))
        self.assertEqual(trace[-1]["method"],"整数平台截面分离")
        self.assertEqual(trace[-1]["outside"],0)
        self.assertEqual(len(trace),4)
        self.assertFalse(body_skin.discrepancies(self.ref,m))

    def test_compensation_preserves_integer_section_and_reduces_continuous_error(self):
        for direction in (-1,1):
            point=np.array([direction,0.,0.])
            measured=self.sample(17,15.+.6*direction)
            trial,info=next(pc._coupled(self.ref,point,measured,-self.hi,self.hi))
            self.assertTrue(np.all(abs(trial)<=self.hi))
            move=trial-point
            self.assertEqual(move[1],0.)
            arc,raster=np.asarray(info["weights"])@move[[0,2]]
            self.assertLess(abs(raster),.00001)
            self.assertLess(arc*direction,0)

    def test_no_compensation_for_separated_peaks_or_identical_sections(self):
        for measured in (self.sample(17,15.7,raster_rows=[127,131]),
                         self.sample(17,15.7,raster_rows=[])):
            self.assertFalse(list(pc._coupled(self.ref,np.zeros(3),measured,-self.hi,self.hi)))
        with patch.object(pc,"_section_weights",return_value=np.ones((2,2))):
            self.assertFalse(list(pc._coupled(self.ref,np.zeros(3),self.sample(17,15.8),-self.hi,self.hi)))

    def test_independent_control_only_when_two_section_capacity_exhausted(self):
        pivot=(1.5,0.,0.)
        for sign in (-1,1):
            sample=self.sample(17,15.+sign*1.2)
            entries=self.plans({(0.,0.,0.):self.sample(15,14.7),pivot:sample})
            label,point,meta=next(row for row in entries if "slope" in row[2])
            self.assertEqual(label,"颏部独立截面配准")
            np.testing.assert_allclose(point,pivot)
            self.assertLess(meta["capacity"],meta["required"])
            self.assertLessEqual(abs(meta["slope"]),.85)
            self.assertGreater(meta["slope"]*sign,0)
            centre=meta["centre"]
            np.testing.assert_allclose(pc._section_tilt(np.array([centre-20,centre,centre+20]),centre,139),0.)
        for m in (self.sample(17,15.25),self.sample(16,16.2),self.sample(17,16.2,raster_rows=[126,129]),
                  self.sample(17,16.2,throat=142.),self.sample(17,16.2,stations=[])):
            self.assertFalse(list(pc._independent_section(self.ref,pivot,m,-self.hi,self.hi)))
        with patch.object(pc,"_section_weights",return_value=np.eye(2)):
            self.assertFalse(list(pc._independent_section(self.ref,pivot,self.sample(17,16.2),-self.hi,self.hi)))

    def test_nonmonotone_interval_requires_both_locks_and_original_source(self):
        image=Image.new("RGB",(1024,225))
        seen=set()
        trace=[]
        def sample(original,ref,src,d):
            self.assertIs(original,image)
            key=d["apex"],d["bend"],d["shelf"]
            self.assertNotIn(key,seen)
            seen.add(key)
            return original
        readings=[self.sample(17,15.71),self.sample(16,15.42),self.sample(17,15.48)]
        with patch.object(body_skin,"_sample",side_effect=sample),patch.object(body_skin,"measure",side_effect=readings):
            _,m=body_skin._joint_fit(image,self.ref,self.ref,{},image,self.sample(16,15.2),trace)
        self.assertEqual([q["depth"] for q in trace],[.5,.25,.375])
        self.assertFalse(body_skin.discrepancies(self.ref,m))
        self.assertTrue(all(t["outside"]==0 for t in trace))
        self.assertEqual(trace[-1]["interval"]["discrete"],[-1,0])
