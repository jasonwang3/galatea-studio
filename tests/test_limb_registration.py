from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import limb_registration as lr
from recognition import SheetIssue


class LimbRegistration(TestCase):
    def setUp(self):
        self.ref=dict(tops=[10]*3,bottoms=[510]*3,cuts=[160,480,800],borders=[0,320,640,960])
        self.issue="以锁定底图叠合校准斜侧视图画面左侧的前臂、手腕及指尖轮廓，恢复原有位置和张开角度"
        self.goals=lr.requests(self.issue)

    def picture(self,delta=0,foot=0):
        data=np.full((536,960,3),230,np.uint8)
        for c in self.ref["cuts"]:
            data[100:280,c-40:c+41]=90
            for side in (-1,1):
                for y in range(138,272):
                    mid=c+side*round(81+(y-138)*.29)
                    if c==480 and side==-1:
                        mid+=round(delta*np.clip((y-161)/65,0,1))
                    radius=7 if 217<y<231 else 12
                    data[y,mid-radius:mid+radius]=110
                for y in range(280,511):
                    mid=c+side*34
                    if c==160 and side==1:
                        mid+=round(foot*np.clip((y-434)/35,0,1))
                    radius=9 if (340<y<360 or 450<y<469) else 16
                    data[y,mid-radius:mid+radius]=120
        return Image.fromarray(data)

    def test_view_and_side_binding(self):
        self.assertEqual({q["part"] for q in self.goals},{"前臂","手部"})
        self.assertTrue(all(q["views"]==["斜侧"] and q["side"]=="左" for q in self.goals))
        goals=lr.requests("正面画面左侧手部偏移，斜侧画面右侧足部位置偏离")
        self.assertEqual([(x["views"],x["side"]) for x in goals],[(["正面"],"左"),(["斜侧"],"右")])
        with self.assertRaises(SheetIssue):
            lr.requests("正面左手向外偏移")

    def test_joint_order_and_visibility(self):
        tracks=lr.locate(self.picture(),self.ref)
        self.assertNotIn("正侧右臂",tracks)
        self.assertLess(tracks["斜侧左臂"].sites()["肘"][1],tracks["斜侧左臂"].sites()["腕"][1])
        self.assertLess(tracks["正面右腿"].sites()["膝"][1],tracks["正面右腿"].sites()["踝"][1])

    def test_local_arm_fix_pins_other_limbs(self):
        base,source=self.picture(),self.picture(-12,9)
        result,proof=lr.register(base,source,self.ref,self.goals)
        self.assertEqual(proof["outside"],0)
        self.assertEqual(len(proof["regions"]),1)
        area=proof["regions"][0]
        self.assertEqual(area["label"],"斜侧左臂")
        self.assertLess(area["after"]["手部"],area["before"]["手部"])
        self.assertGreater(proof["changed"],0)
        a,b=np.asarray(source),np.asarray(result)
        self.assertTrue(np.array_equal(a[:,:320],b[:,:320]))
        self.assertTrue(np.array_equal(a[:,440:],b[:,440:]))
        self.assertTrue(np.array_equal(a[300:],b[300:]))

    def test_joint_fit_preserves_unrelated_torso_and_repairs_foot(self):
        a,b=self.picture(),self.picture(-11,10)
        out,receipt=lr.register(a,b,self.ref)
        self.assertTrue(any(v["applied"] and "足部" in v["parts"] for v in receipt["regions"]))
        self.assertTrue(np.array_equal(np.asarray(out)[:,445:515],np.asarray(b)[:,445:515]))

    def test_missing_or_unchanged_targets_never_retry(self):
        with self.assertRaises(SheetIssue):
            lr.register(self.picture(),self.picture(),self.ref,self.goals)
        goals=lr.requests("正侧画面右侧前臂轮廓偏移")
        with self.assertRaises(SheetIssue):
            lr.register(self.picture(),self.picture(-10),self.ref,goals)

    def test_failed_fit_rolls_back(self):
        def unchanged(base,box,*args):
            a,b,c,d=box
            return base[b:d,a:c]
        with patch.object(lr,"_resample",unchanged):
            with self.assertRaisesRegex(SheetIssue,"回滚"):
                lr.register(self.picture(),self.picture(-10),self.ref,self.goals)
