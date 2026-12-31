from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image
import artist
import body_skin as skin
import chin_fit
import drawing_plan
import sheet_guard as guard


class BodyColour(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.ref=dict(tops=[6]*3,crown=[48]*3,profile_height=70,head=70.,setback=7,
                      mouth=63,lower=.146,width=14.,cuts=[120,360,600],borders=[0,240,480,720],
                      bottoms=[450]*3,y=76.)
        self.events=[]
        for i,colour in enumerate(((215,210,210),(250,200,162))):
            file=self.root/f'{i}.png'
            Image.new("RGB",(720,480),colour).save(file)
            self.events.append(dict(file=file.name,i=i,hash=sha256(file.read_bytes()).hexdigest()))
        self.job=dict(target="body",mode="full",i=1,dir=str(self.root),events=self.events,
                      accepted={"0":"0.png"},drawing_limit=4,fix="")
        self.last=self.events[-1]

    def test_first_draw_uses_one_authenticated_attachment(self):
        edit=guard.plan(self.job,[])
        self.assertEqual(edit["skin_mode"],"initial")
        with patch.object(skin,"measure",return_value=self.ref):
            drawing_plan.check(self.job,edit)
            digest=edit["plan_hash"]
            drawing_plan.check(self.job,edit)
        self.assertEqual(edit["plan_hash"],digest)
        self.assertEqual(artist.input_images(dict(self.job,local_edit=edit)),[self.root/"0.png"])
        (self.root/"0.png").write_bytes(b"replaced")
        with self.assertRaises(ValueError):
            guard.plan(self.job,[])

    def test_split_mixed_instruction_and_inherit(self):
        self.last["fix"]="校准颅顶与下颌，恢复短平的颏底，并将肤色调整为稍深的暖小麦色"
        edit=guard.plan(self.job,[self.last])
        self.assertEqual(edit["skin_mode"],"tint")
        self.assertEqual(edit["tone_direction"],-1)
        self.assertTrue(edit["restore_shape"])
        self.assertEqual(artist.input_images(dict(self.job,local_edit=edit)),[self.root/"0.png",self.root/"1.png"])
        self.assertTrue(guard.lost_lock([dict(local_edit=edit)],{}))
        self.assertIsNone(skin.plan(dict(self.job,i=2),[]))

    def test_cannot_spend_a_draw_without_a_target(self):
        with self.assertRaisesRegex(ValueError,"缺少可定位"):
            guard.plan(self.job,[dict(self.last,fix="提高完成度")])
        edit=guard.plan(self.job,[dict(self.last,fix="校准颅顶和颏底")])
        with patch.object(skin,"measure",return_value=self.ref),self.assertRaisesRegex(ValueError,"缺少可执行"):
            drawing_plan.check(self.job,edit)

    def test_only_violated_limits_are_reported(self):
        old=dict(self.ref,profile_height=146,head=146.748,mouth=132,lower=.14139,width=22.772)
        new=dict(old,profile_height=138,head=140.086,mouth=133,lower=.14338,width=22.656)
        self.assertEqual([v["key"] for v in chin_fit.lock_errors(old,new,0)],["profile_height","mouth","head"])
        with self.assertRaisesRegex(ValueError,"正侧头高 146→138"):
            chin_fit.check_lock(old,new,0)
        self.assertTrue(chin_fit.lock_errors(old,dict(old,width=23.1),0))

    def test_material_cannot_move_background_cloth_or_ink(self):
        base=np.full((120,175,3),224,np.uint8)
        donor=base.copy()
        base[:,30:90]=[253,202,167]
        donor[:,50:120]=[240,182,145]
        base[12:15,35:78]=[33,29,34]
        base[70:85,30:90]=[130,130,132]
        out,stats=skin.tint(Image.fromarray(base),Image.fromarray(donor),self.ref,-1)
        changed=np.any(np.asarray(out)!=base,axis=2)
        self.assertTrue(np.array_equal(changed,base[:,:,0]==253))
        self.assertEqual(stats["outside"],0)
        with self.assertRaisesRegex(ValueError,"方向"):
            skin.tint(Image.fromarray(base),Image.fromarray(donor),self.ref,1)

    def test_geometry_failure_keeps_provenance_and_has_no_fallback(self):
        edit=guard.plan(self.job,[])
        edit["skin_reference"]=self.ref
        with patch.object(skin,"measure",return_value=dict(self.ref,head=90)),self.assertRaises(guard.SheetIssue) as err:
            guard.protect(self.job,edit,(self.root/"1.png").read_bytes())
        d=err.exception.diagnostic
        self.assertEqual(d["anchor"],edit["skin_lock"])
        self.assertEqual(d["violations"][0]["key"],"head")
        self.assertEqual(d["stage"],"白模几何继承")

    def test_identical_geometry_uses_identity_sampling(self):
        im=Image.open(self.root/"1.png")
        params=dict(top=[0]*3,mouth=0,chin=0,arc=0,depth=0,profile=0)
        out=skin._sample(im,self.ref,self.ref,params)
        self.assertTrue(np.array_equal(np.asarray(im),np.asarray(out)))
        im.close()

    def test_preflight_widens_transition_before_sampling_same_layer(self):
        x=np.arange(-110.,114.,3.)
        y=np.arange(0.,215.,3.)
        xx,yy=np.meshgrid(x,y)
        dy=-4.82*np.exp(-((yy-105)/30)**2)*skin._fade((x+34)/49)*skin._fade((108-x)/30)
        history=[]
        u,v=skin._preflight(2,x,y,xx,yy+dy,xx,yy,history)
        self.assertIs(u,xx)
        self.assertTrue(np.array_equal(v[dy==0],yy[dy==0]))
        self.assertTrue(np.all((v>=yy+dy-1e-9)&(v<=yy+1e-9)))
        entry,=history
        self.assertEqual(entry["conflicts"],["yx"])
        self.assertGreater(entry["before"]["yx"],.23)
        self.assertLessEqual(entry["after"]["yx"],.14)
        change,=entry["axes"]
        self.assertGreater(change["width_after"],change["width_before"])
        self.assertAlmostEqual(change["peak_after"],4.82)
        self.assertTrue(0<change["min_step"]<1)
        self.assertIs(skin._preflight(2,x,y,u,v,xx,yy,history)[1],v)
        self.assertEqual(len(history),1)

    def test_preflight_local_short_step_cannot_reverse_or_expand_support(self):
        x=y=np.arange(30,dtype=float)
        xx,yy=np.meshgrid(x,y)
        dx,dy=np.zeros_like(xx),np.zeros_like(yy)
        dx[8:13,7:12]=3
        dx[8:13,12:16]=-1.5
        dy[19:22,9:14]=4
        dy[19:22,14:19]=-3
        history=[]
        u,v=skin._preflight(0,x,y,xx+dx,yy+dy,xx,yy,history)
        for aim,actual in [(dx,u-xx),(dy,v-yy)]:
            self.assertTrue(np.all(aim*actual>=0))
            self.assertTrue(np.all(abs(actual)<=abs(aim)+1e-10))
            self.assertGreater(np.sum(abs(actual)),0)
            self.assertLess(np.max(abs(actual)),np.max(abs(aim)))
        self.assertFalse(skin._conflicts(skin._gradients(x,y,u,v)))
        self.assertEqual(len(history[0]["axes"]),2)

    def test_unsafe_camera_and_nonfinite_maps_never_reach_sampler(self):
        x=y=np.arange(9,dtype=float)
        xx,yy=np.meshgrid(x,y)
        with self.assertRaisesRegex(guard.SheetIssue,"基准机位"):
            skin._preflight(0,x,y,.22*xx,yy,.22*xx,yy,[])
        with self.assertRaisesRegex(guard.SheetIssue,"非有限"):
            skin._preflight(0,x,y,xx,yy*np.nan,xx,yy,[])

    def test_basis_step_preserves_in_tolerance_cameras_and_scales_from_evidence(self):
        trace=[]
        a=dict(self.ref,width=13.,tops=[7,6,6])
        b=dict(a,width=14.5)
        self.solve([a,b,self.ref],trace)
        first,second=[q["adjustments"] for q in trace[:2]]
        self.assertEqual(set(first),{"arc"})
        self.assertEqual(second['arc']["method"],"实测斜率")
        self.assertAlmostEqual(second['arc']["value"],-.24)

    def test_no_progress_cannot_spend_the_next_step(self):
        trace=[]
        with self.assertRaisesRegex(guard.SheetIssue,"几何锁"):
            self.solve([dict(self.ref,width=12.)]*2,trace)
        self.assertEqual(len(trace),2)

    def test_height_residual_from_crown_does_not_move_aligned_chin(self):
        for shift in [-1,1]:
            trace=[]
            observed=dict(self.ref,tops=[6+shift,6,6],head=70.-shift+.02,y=76.02)
            self.solve([observed,self.ref],trace)
            steps=trace[0]["adjustments"]
            self.assertEqual(set(steps),{"top0"})
            self.assertEqual(steps["top0"]["value"],shift)
        trace=[]
        self.solve([dict(self.ref,y=75.,head=69.),self.ref],trace)
        self.assertEqual(set(trace[0]["adjustments"]),{"chin"})

    def test_repeated_map_stops_before_resampling(self):
        with Image.open(self.root/"1.png") as im:
            delta=dict(top=[0]*3,mouth=0.,chin=0.,arc=0.,depth=0.,profile=0.,sampled=set())
            skin._sample(im,self.ref,self.ref,delta)
            with patch.object(Image.Image,"transform",side_effect=AssertionError("重复采样")):
                with self.assertRaisesRegex(guard.SheetIssue,"已测网格重复"):
                    skin._sample(im,self.ref,self.ref,dict(delta,apex=.5))

    def test_crown_repair_is_camera_specific(self):
        trace=[]
        self.solve([dict(self.ref,crown=[48,52,48]),self.ref],trace)
        self.assertEqual(set(trace[0]["adjustments"]),{"crown1"})

    def test_coupled_conflict_keeps_independent_profile_component(self):
        with patch.object(skin.profile_contour,"proposals",return_value=[("联合",(1.,.6,.4))]):
            steps=list(skin._local_steps({}, {},np.zeros(3),np.full(3,-2.),np.array([.15,1.,2.])))
        self.assertEqual(len(steps),2)
        np.testing.assert_allclose(steps[0][1],[.15,.6,.4])
        np.testing.assert_allclose(steps[1][1],[0,.6,.4])

    def test_bracketed_profile_response_interpolates_once(self):
        ref=dict(self.ref,arc=dict(projection=17.,throat=70.))
        old=dict(ref,arc=dict(ref["arc"],projection=19.))
        new=dict(ref,arc=dict(ref["arc"],projection=16.))
        point=np.zeros(3)
        trial=np.array([1.5,0.,0.])
        np.testing.assert_allclose(skin._damped_step(ref,old,new,point,trial),[1.,0.,0.])
        self.assertIsNone(skin._damped_step(ref,old,old,point,trial))

    def solve(self, measurements, trace):
        im=Image.open(self.root/"1.png").convert("RGB")
        with patch.object(skin,"measure",side_effect=measurements):
            return skin.align(im,self.ref,self.ref,trace)

    def test_cross_coupled_half_step(self):
        trace=[]
        a=dict(self.ref,setback=8)
        b=dict(self.ref,profile_height=71)
        _,result=self.solve([a,b,self.ref],trace)
        self.assertEqual(result,self.ref)
        self.assertEqual([r.get("depth") for r in trace],[None,-.85,-.425])
        self.assertEqual(trace[-1]["method"],"局部半步回退")
        self.assertFalse(trace[1]["accepted"])

    def test_plateau_and_conflict_replan(self):
        a=dict(self.ref,profile_height=71,setback=8)
        trace=[]
        _,result=self.solve([a,a,a,self.ref],trace)
        self.assertEqual(result,self.ref)
        self.assertEqual([s["method"] for s in trace[1:]],["双轴联合","离散平台扩步","冲突分轴"])
        self.assertEqual(trace[1]["profile"],.85)
        self.assertEqual(trace[-1]["profile"],0.)

    def test_induced_profile_error_needs_compensation(self):
        trace=[]
        a=dict(self.ref,setback=8)
        b=dict(self.ref,profile_height=71)
        self.solve([a,b,a,self.ref],trace)
        self.assertEqual(trace[-1]["method"],"交叉补偿")
        self.assertEqual(trace[-1]["profile"],.425)

    def test_stagnation_stops_without_duplicate_trials(self):
        a=dict(self.ref,setback=8)
        trace=[]
        with self.assertRaisesRegex(guard.SheetIssue,"未找到"):
            self.solve([a]*4,trace)
        self.assertEqual(len(trace),3)
        self.assertEqual(len({s.get("depth") for s in trace}),3)

    def test_joint_solver_rejects_front_regression(self):
        a=dict(self.ref,setback=8)
        trace=[]
        with self.assertRaisesRegex(guard.SheetIssue,"未找到"):
            self.solve([a]+[dict(self.ref,mouth=62)]*8,trace)
        self.assertFalse(any(s['accepted'] for s in trace))

    def test_no_trials_for_unmeasurable_donor(self):
        trace=[]
        with self.assertRaisesRegex(guard.SheetIssue,"无法分离"):
            self.solve([guard.SheetIssue("无法分离")],trace)
        self.assertFalse(trace)

    def test_side_deformation_confined_to_patch(self):
        pixels=np.random.default_rng(83).integers(0,255,(480,720,3),dtype=np.uint8)
        im=Image.fromarray(pixels)
        delta=dict(top=[0]*3,mouth=0.,chin=0.,arc=0.,depth=-.85,profile=.85)
        out=skin._sample(im,self.ref,self.ref,delta)
        y,x=np.nonzero(np.any(np.asarray(out)!=pixels,axis=2))
        self.assertGreater(len(x),50)
        self.assertTrue(((x>=584)&(x<659)&(y>=59)&(y<96)).all())

    def test_stop_on_pixel_leak(self):
        im=Image.open(self.root/"1.png").convert("RGB")
        altered=im.copy()
        altered.putpixel((3,100),(0,0,0))
        with patch.object(skin,"_sample",side_effect=[im,altered]),self.assertRaisesRegex(guard.SheetIssue,"保护区外"):
            self.solve([dict(self.ref,setback=8)],[])
