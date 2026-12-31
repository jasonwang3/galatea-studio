from io import BytesIO
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from PIL import Image

import clay_relief
import draft_contact as dc
import engine
from recognition import SheetIssue


def plan():
    return dict(version=1,source="20260101-010101-abc01234",hashes=["a","b"],body="clay",
                confirmed_by=dict(id="peer",identity="body",sha256="c"),
                actions={"眼睑":dict(views=["正面","斜侧","正侧"]),"耳廓":dict(views=["正侧","斜侧"])})


class FirstContact(TestCase):
    def test_each_eye_requires_its_own_two_measurements(self):
        rows=[dict(view=v,feature=f,before=5,after=3) for v in ("正面左","正面右","正侧","斜侧")
              for f in ("上睑尖端至交会点","固定外眦区域暗缝与折痕")]
        dc._check_signals("眼睑",rows)
        for bad in (dict(after=5),dict(view="正侧"),dict(after=float("nan"))):
            with self.assertRaises(SheetIssue):
                dc._check_signals("眼睑",rows[:-1]+[dict(rows[-1],**bad)])

    def test_ear_requires_evidence_for_notch(self):
        with self.assertRaises(SheetIssue):
            dc._operation("耳廓",dict(plan(),notch_views=["正侧"]))
        dc._operation("耳廓",dict(plan(),notch_views=["斜侧","正侧"]))

    def test_better_fork_does_not_excuse_overdark_crest_or_notch(self):
        rows=[dict(view=v,feature=f,before=b,after=a) for v in ("正侧","斜侧")
              for f,b,a in (("对耳轮上脚",24,23),("对耳轮下脚",13,20),("对耳轮上脚横向隆起",4,8),
                            ("对耳轮下脚横向隆起",-4,5),("耳屏",30,28))]
        dc._check_signals("耳廓",rows)
        for i in (0,4,8,9):
            bad=rows.copy()
            bad[i]=dict(rows[i],after=rows[i]["before"]+(1 if i!=8 else -1))
            with self.assertRaises(SheetIssue):
                dc._check_signals("耳廓",bad)
        with self.assertRaises(SheetIssue):
            dc._check_signals("耳廓",rows[:-1])

    def test_bounded_contact_on_shared_well(self):
        y,x=np.mgrid[:48,:48]
        g=lambda a,b:np.exp(-((x-a)**2+(y-b)**2)/28)
        p,q,r=g(12,12),g(26,28),g(14,34)
        gray=(150+52*p-8*q).astype("uint8")
        base=np.repeat(gray[...,None],3,axis=2)
        cues=[("对耳轮上脚",p,q),("对耳轮下脚",r,q)]
        w=np.ones_like(p)
        w[:4]=0
        prior=clay_relief._gray(base)
        corr=clay_relief._balance_contact(base,base,prior,12*(p+r-q),cues,w,1-w,.8)
        self.assertLessEqual(abs(corr).max(),17.6)
        out=clay_relief._gray(np.rint(base+(w*corr)[...,None]).astype("uint8"))
        for _,a,b in cues:
            error=lambda z:abs(21-clay_relief._contrast(z,w,a,b))
            self.assertLess(error(out),error(prior))

    def test_unverified_inputs_are_skipped_before_decode(self):
        record=dict(after={"head":1},changed=1,outside=0)
        for overrides in (dict(confirmed_by={}),dict(hashes=["a","a"]),dict(hashes=["a","c"]),
                          dict(version=0),dict(source="peer")):
            self.assertEqual(dc.construct(b"x",b"registered",record,dict(plan(),**overrides)),b"registered")
        self.assertNotIn("construction",record)

    def test_local_failure_keeps_independent_change_and_recounts_pixels(self):
        def encode(image):
            f=BytesIO()
            image.save(f,format="PNG")
            return f.getvalue()
        im=Image.new("RGB",(4,3))
        raw=encode(im)
        im.putpixel((0,0),(80,)*3)
        registered=encode(im)
        trial=im.copy()
        trial.putpixel((0,0),(0,)*3)
        trial.putpixel((1,0),(90,)*3)
        ok=(trial,dict(changed=2),np.zeros((3,4),bool))
        ok[2][0,:2]=True
        rec=dict(changed=1,outside=0,after={"h":5})
        with patch("cranial_fit.measure",return_value=({},rec["after"])), \
             patch.object(dc,"_fit",side_effect=[ok,SheetIssue("配准失败")]):
            out=dc.construct(raw,registered,rec,plan())
        self.assertEqual(out,encode(trial))
        self.assertEqual(rec["changed"],1)
        self.assertEqual(rec["construction"]["restored"],1)
        self.assertEqual(rec["construction"]["deferred"],{"耳廓":"配准失败"})


class OneConfirmation(TestCase):
    def setUp(self):
        self.job=dict(id="job",construction_registration=1,spec=dict(age=27))
        self.prior=plan()
        self.prior.pop("confirmed_by")
        self.peer=dict(id="peer",drawing_limit=2,used=0,body_repairs=2,
                       head_calibration=self.prior,body_identity="body")
        self.event=dict(same_identity=True,hash="c",file="01-shape.png",blind={"age":17},
                        calibration_check={"眼睑":"repeated","耳廓":"not_reported"})

    def test_requires_fresh_identical_subject_and_exhaustion(self):
        with patch.object(engine,"load",side_effect=AssertionError):
            for overrides in (dict(used=0,body_repairs=1),dict(head_calibration=plan()),
                              dict(head_calibration=dict(self.prior,source="../x"))):
                self.assertFalse(engine._confirmed_construction(self.job,dict(self.peer,**overrides),self.event))
            for overrides in (dict(same_identity=False),dict(unresolved=True),dict(hash="a"),
                              dict(local_edit={"changed":3})):
                self.assertFalse(engine._confirmed_construction(self.job,self.peer,dict(self.event,**overrides)))

    def test_rederive_both_records_and_intersect_views(self):
        origin=dict(id=self.prior["source"])
        with patch.object(engine,"load",return_value=origin),patch.object(engine,"_same_design",return_value=True), \
             patch.object(engine,"_head_calibration",return_value=self.prior) as derive, \
             patch.object(engine,"_head_signals",return_value={"眼睑":["正侧"],"耳廓":["斜侧"]}), \
             patch("sheet_guard.source") as source,patch("cranial_fit.verify") as verify:
            result=engine._confirmed_construction(self.job,self.peer,self.event)
            derive.assert_called_once_with(self.peer,_source=origin)
            self.assertEqual(result["actions"],{"眼睑":dict(views=["正侧"],variant=2)})
            self.assertEqual(result["confirmed_by"],plan()["confirmed_by"])
            source.assert_called_once()
            verify.assert_called_once()
            derive.return_value=dict(self.prior,hashes=["a","unrelated"])
            self.assertFalse(engine._confirmed_construction(self.job,self.peer,self.event))
