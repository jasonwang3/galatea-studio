import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import clay_relief as cr
import sheet_landmarks as lm
from recognition import SheetIssue


class Relief(unittest.TestCase):
    def setUp(self):
        self.ear=dict(part="耳廓",view="正侧",side=1,h=500.,rim=[260,121],
                      fork=[250,138],concha=[274,160],tragus=[296,192])
        self.eye=dict(part="眼睑",view="正面",side=1,h=500.,tip=[110,140],
                      meeting=[125,147],contrast=45)
        self.im=np.full((340,450,3),180,np.uint8)
        self.pin=np.zeros(self.im.shape[:2])
        self.ref=dict(cuts=[200,310,380],tops=[0,0,0],head=300)

    def run_ear(self,detail):
        out=self.im.copy()
        edit=dict(operations=[dict(part="耳廓",views=["正侧"],amount=.8,detail=detail)],landmarks=[self.ear])
        metrics=cr.fit(self.im,out,self.ref,edit,[],self.pin)
        return metrics,out

    def test_relief_is_bounded_and_respects_locked_pixels(self):
        self.pin[130:143,245:255]=1
        metrics,out=self.run_ear("分清对耳轮两脚与耳屏切迹")
        self.assertEqual(len(metrics),3)
        self.assertTrue(all(m['after']>m['before'] for m in metrics))
        self.assertFalse((out[self.pin==1]!=180).any())
        self.assertLessEqual(abs(out.astype(float)-180).max(),16)
        self.assertFalse((out[:90]!=180).any())

    def test_requested_feature_only(self):
        metrics,out=self.run_ear("塑造耳屏")
        self.assertEqual([m["feature"] for m in metrics],["耳屏"])
        self.assertTrue(np.all(out[130:147,238:257]==180))
        checks,out=self.run_ear("只调耳垂")
        self.assertFalse(checks)
        self.assertTrue(np.array_equal(out,self.im))

    def test_conchal_wall_follows_measured_fork_and_stops_before_the_notch(self):
        box=(200,100,340,245)
        y,x=np.mgrid[100:245,200:340]
        gray=185.+.02*x-.1*y
        blank=np.zeros_like(gray)
        lip=cr._conchal_lip(self.ear,box,gray,blank,.8)
        self.assertLess(lip[60,74],-2)
        self.assertGreater(lip[40:60,58:85].max(),2)
        self.assertFalse(lip[y>=187].any())
        self.assertLessEqual(abs(lip).max(),22*.8)
        mirror=dict(self.ear,side=-1)
        for key in ("fork","concha","tragus"):
            a,b=self.ear[key]
            mirror[key]=[539-a,b]
        flipped=cr._conchal_lip(mirror,box,gray[:,::-1],blank,.8)
        np.testing.assert_allclose(flipped[:,::-1],lip,atol=.001)
        flat=cr._conchal_lip(dict(self.ear,concha=self.ear["fork"]),box,gray,blank,.8)
        self.assertFalse(flat.any())

    def test_occluded_cue_refuses(self):
        self.pin[:]=1
        with self.assertRaises(SheetIssue):
            self.run_ear("对耳轮分叉")

    def test_strong_tragus_does_not_force_a_weak_branch_to_stop(self):
        y,x=np.mgrid[:60,:60]
        top=((y<16)&(x<22)).astype(float)
        pit=((y<16)&(x>33)).astype(float)
        ear=((y>36)&(x<22)).astype(float)
        notch=((y>36)&(x>33)).astype(float)
        light=180+15*ear
        cues=[("对耳轮上脚",top,pit),("耳屏",ear,notch)]
        tone=18*(top-pit+ear-notch)
        weights=np.ones_like(light)
        fitted=cr._cartilage_fit(light,weights,weights,tone,cues,.8,.6)
        self.assertTrue(np.all(np.abs(fitted)<=.8*abs(tone)+1e-7))
        self.assertLess(abs(cr._contrast(light+fitted,weights,ear,notch)-15),1)
        self.assertLess(abs(cr._contrast(light+fitted,weights,top,pit)-21),1)

    def test_lost_eyelid_cannot_win_by_shorter_distance(self):
        bad=dict(self.eye,tip=self.eye['meeting'],contrast=8)
        op=dict(part="眼睑",views=["正面"],amount=.8,detail="收回尖片")
        with patch.object(lm,"_eye",return_value=bad),self.assertRaises(SheetIssue):
            cr.fit(self.im,self.im.copy(),self.ref,dict(operations=[op],landmarks=[self.eye]),[],self.pin)

    def test_angular_adjustment_needs_authorization(self):
        op=dict(part="颧颊",views=["正面"],amount=.8,detail="加强颧峰")
        fields=[(0,"颧颊",(100,165,160,255),np.ones((90,60)))]
        for enabled in (False,True):
            out=self.im.copy()
            rows=cr.fit(self.im,out,self.ref,dict(angular_planes=enabled,operations=[op]),fields,self.pin)
            self.assertEqual(bool(rows),enabled)
            self.assertEqual(bool(np.any(out!=180)),enabled)
            self.assertTrue(np.all(out[:,160:]==180))

    def test_blind_board_is_unmarked_and_preserves_view_order(self):
        a=np.zeros((240,780,3),np.uint8)
        a[:,:260,0]=255
        a[:,260:520,1]=255
        a[:,520:,2]=255
        plate=cr.detail_board(Image.fromarray(a),[(130,5,180),(390,5,180),(650,5,180)])
        self.assertEqual([np.argmax(plate.getpixel((x,y))) for y in (70,220,380) for x in (70,220)],
                         [0,0,1,2,1,2])
