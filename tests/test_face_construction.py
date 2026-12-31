from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import artist
import cranial_fit as fit
import spec
from recognition import SheetIssue


def adult(style="jp_anime"):
    return spec.build(dict(style=style, gender="female", age=27,
                           traits=dict(bone="angular",face_shape="defined",eye_shape="phoenix")),
                      "成年女性",41)


class FaceConstruction(TestCase):
    def test_style_is_not_a_second_face_spec(self):
        for key in ("jp_anime","figure_25d","kr_semireal","cn_toon3d"):
            s=adult(key)
            saved=deepcopy(s)
            for target in ("head","body"):
                st,keys=spec.applied_style(s,target)
                self.assertIn("face",keys)
                self.assertEqual(st["checks"],s["style"]["checks"])
                self.assertNotIn("【形体与画法】",spec.directive(s,target,render=False))
                for i in (1,2):
                    job=dict(spec=s,mode="full",i=i,target=target)
                    if i>=len(artist.stages_for(target)) or not artist.renders_style(job):
                        continue
                    prompt=artist.stage_requirements(job)
                    self.assertIn(spec.judge_checks(saved,muscle=not artist.defers_muscle(job)),prompt)
                    self.assertIn("【形体与画法】",prompt)
                    if key=="jp_anime":
                        self.assertNotIn("下巴小而尖",prompt)
                        self.assertNotIn("大眼小鼻",prompt)
            self.assertEqual(s,saved)

    def test_custom_style_survives(self):
        s=adult()
        s["style"].update(face="定制脸型，星形虹膜")
        self.assertNotIn("face",spec.applied_style(s,"body")[1])
        self.assertIn("星形虹膜",spec.directive(s,"body"))
        s["style"]["id"]="user_skin"
        self.assertEqual(spec.applied_style(s,"head"),(s["style"],[]))

    def test_flattening_requires_explicit_permission(self):
        s=adult()
        for request in ("颏底短平而有宽度","下巴略平","平直的颏底"):
            self.assertTrue(fit.wants_flat_base(s,request))
            self.assertFalse(fit.wants_flat_base(dict(s,age=21),request))
            self.assertFalse(fit.wants_flat_base(dict(s,traits=dict(bone="soft",face_shape="defined")),request))
        for hold in ("不要改变颏底","不做短平颏底","颏底不能短平","下巴不宜短平","颏底锁定"):
            self.assertFalse(fit.wants_flat_base(s,"颏底短平，"+hold))
        self.assertFalse(fit.wants_flat_base(s,"短平眉，有宽度的下巴"))

    def test_single_observation_or_other_age_never_enables_relief(self):
        s=adult()
        data=dict(target=27,ages=[16,17],regions=["颧颌","眶眉"])
        p=dict(version=1,source="previous",body="body",hashes=["a","b"],
               maturity=data,actions={"成年骨相":dict(variant=2)})
        self.assertTrue(fit._maturity_supported(s,p))
        for case in (dict(actions={}),dict(hashes=["a","a"]),dict(maturity=dict(data,ages=[16,24])),
                     dict(maturity=dict(data,regions=["颧颌"])),dict(maturity=dict(data,target=30))):
            self.assertFalse(fit._maturity_supported(s,dict(p,**case)))

    def test_shared_support_and_external_change(self):
        a=np.zeros((12,12,3),dtype="uint8")
        b=a.copy()
        b[2:5,2:6]=12
        c=b.copy()
        c[4:7,4:7]=15
        c[4,4]=0
        views=[dict(box=[4,4,7,7],pixels=9)]
        self.assertEqual(fit._combined_area(a,b,c,views),dict(union=18,overlap=2,restored=1))
        c[0,0]=1
        with self.assertRaises(SheetIssue):
            fit._combined_area(a,b,c,views)

    def test_occluded_contour_retains_other_valid_work(self):
        im=Image.new("RGB",(900,480),"white")
        f={"head":400,"side":600}
        with patch.object(fit,"_base_curves",side_effect=SheetIssue("不可定位")):
            with self.assertRaisesRegex(SheetIssue,"不可定位"):
                fit._short_base(im,f)
        self.assertEqual(im.getextrema(),((255,255),)*3)

    def test_orbit_reconstruction_has_independent_evidence_gate(self):
        s=adult()
        data=dict(target=27,ages=[17,18],regions=["眶眉","颧颌","面中下庭"],levels=[.58,.581])
        p=dict(version=1,source="pair",body="identity",hashes=["a","b"],maturity=data,
               actions={"成年骨相":dict(variant=3)})
        self.assertTrue(fit._maturity_supported(s,p))
        self.assertIn("眉弓与眼眶",artist._construction(dict(head_calibration=p)))
        for change in (dict(levels=None),dict(levels=[.59]),dict(levels=[.60,.57]),
                       dict(levels=[.547,.549]),dict(regions=["眶眉","颧颌"]),dict(ages=[17,27])):
            self.assertFalse(fit._maturity_supported(s,dict(p,maturity=dict(data,**change))))
        self.assertFalse(fit._maturity_supported(dict(s,age=22),p))
        self.assertFalse(fit._maturity_supported(dict(s,traits=dict(bone="soft",face_shape="defined")),p))

    def test_orbit_mapping_rechecks_contact_and_preserves_neck(self):
        h=400
        a=np.zeros((490,1450,3),dtype="uint8")
        a[:,:,0]=np.arange(490)[:,None]%255
        im=Image.fromarray(a)
        f=dict(head=h,cuts=[225,700,1175],tops=[10,10,10])
        pts=np.array([[x,234,258] for x in range(140,160)])
        sites=[(140,234),(300,234),(680,234),(1260,234)]
        translated=[(x,y-16) for x,y in sites]
        for reading in (translated,sites):
            with patch.object(fit,"_orbit_level",side_effect=[(.589,.06,pts),(.549,.06,pts-[0,16,16])]), \
                 patch.object(fit,"_lid_contacts",side_effect=[sites,reading]), \
                 patch.object(fit,"measure",return_value=(f,{})):
                if reading==sites:
                    with self.assertRaisesRegex(SheetIssue,"端点"):
                        fit._orbit_lift(im,f)
                else:
                    output,_,record=fit._orbit_lift(im,f)
                    self.assertEqual(record["lift"],16)
                    b=np.asarray(output)
                    np.testing.assert_array_equal(b[310:],a[310:])
                    np.testing.assert_array_equal(b[:,80],a[:,80])
                    np.testing.assert_array_equal(b[218,140:160],a[234,140:160])

    def test_explicit_head_units_and_historical_scales(self):
        for text,count in [("七点五头身","7.5"),("八头身","8"),("8.5 heads tall","8.5"),("九头身","9")]:
            for args,brief in (({},text),({"head_count":count},"")):
                job=spec.build(dict(args,age=27,gender="female"),brief,7)
                self.assertEqual(job["head_unit"],"crown")
                self.assertEqual(spec.profile(job)["bare_head_frac"],round(1/float(count),4))
                self.assertIn(f"为 {count} 个头高",spec.directive(job,"body"))
                job.pop("head_unit")
                self.assertEqual(spec.profile(job)["bare_head_frac"],round(1.14/float(count),4))
        self.assertEqual(spec.build({},"避免八头身",2)["head_unit"],"studio")

    def test_uniform_head_scaling_retains_sole_positions_and_never_extrapolates(self):
        import proportion
        a=np.arange(720*360*3,dtype="uint8").reshape(720,360,3)
        im=Image.fromarray(a)
        views=[dict(top=30,bottom=683,cx=x+60,x0=x,x1=x+120) for x in (0,120,240)]
        info=dict(views=views,head=100.,profile=100.,fraction=.15)
        scaled=np.asarray(proportion._scale_clay(im,info,.8))
        np.testing.assert_array_equal(scaled[683:],a[683:])
        for x in (60,180,300):
            np.testing.assert_array_equal(scaled[78,x+16],a[90,x+20])
        with patch.object(proportion,"crown_measure",side_effect=[info,None]):
            self.assertEqual(proportion._literal_clay(im,b"artist",.12),b"artist")
