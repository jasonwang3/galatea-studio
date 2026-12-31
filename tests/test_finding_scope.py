import unittest
import numpy as np

import clay_relief
import drawing_plan
import sheet_guard as guard
import sheet_landmarks as marks
import region_evidence


class FindingScope(unittest.TestCase):
    brow=("正面、斜侧：眉弓下缘至眼窝上部形成较长的斜向凹带，靠鼻根一端较深，"
          "向外上方收成窄脊，眉弓与眼窝之间的转折较生硬。")

    def test_brow_reference_and_replay(self):
        msg=self.brow
        self.assertEqual(set(guard.locations(msg,"head")),{"眼睑","鼻部"})
        self.assertEqual(guard.locations(msg,"head",upper=True),["上面部"])
        row,=guard.attribution(msg,"head",upper=True)
        self.assertEqual(row["views"],["正面","斜侧"])
        self.assertEqual(row["references"],[dict(owner="上面部",neighbor="鼻部",phrase="靠鼻根一端")])
        self.assertEqual(guard.assessment(dict(target="head",finding_scope=2),
                         dict(blind=dict(surface_issues=[msg]))),(["上面部"],[msg],[]))
        self.assertFalse(guard.locations(msg,"body",upper=True))

    def test_brow_independent_sites(self):
        for clause,names in [
            ("眉弓凹带靠近鼻根一端过深，鼻梁另有凸起",{"上面部","鼻部"}),
            ("眉弓与鼻根交界处断层",{"上面部","鼻部"}),
            ("上睑与眉弓交界处凹折",{"上面部","眼睑"}),
            ("眉骨偏低，外眼角短钩",{"上面部","眼睑"}),
            ("眉弓到眼窝下缘出现深痕",{"上面部","眼睑"}),
            ("鼻根一端变暗",{"鼻部"}),
            ("眼窝下缘暗线",{"眼睑"}),
        ]:
            self.assertEqual(set(guard.locations(clause,"head",upper=True)),names,clause)
        claim="正面眉弓下缘靠近鼻根一端出现凹带，斜侧鼻根有凹线，正侧上睑悬挑"
        for name,camera in zip(["上面部","鼻部","眼睑"],guard.VIEWS):
            self.assertEqual(guard.claim_views(claim,name,upper=True),{camera})

    def test_brow_review_windows_do_not_change_paint_masks(self):
        size=(1800,900)
        frames=[(x,40,590) for x in (310,900,1490)]
        paint=list(guard.masks(size,frames,["上面部"],"head"))
        review=list(guard.review_masks(size,frames,"上面部","head",.14))
        self.assertEqual(len(review),3)
        for i,name,(l,t,r,b),mask in review:
            cx,y,h=frames[i]
            self.assertTrue(i*600<=l<r<=(i+1)*600 and t<y+.4*h and b>y+.62*h)
            self.assertEqual(mask.shape,(b-t,r-l))
            self.assertTrue(np.all(mask==1))
        again=list(guard.masks(size,frames,["上面部"],"head"))
        self.assertEqual(len(again),3)
        for a,b,c in zip(paint,again,review):
            self.assertEqual(a[:3],b[:3])
            np.testing.assert_array_equal(a[-1],b[-1])
            self.assertNotEqual(a[2],c[2])

    def test_brow_plan_cannot_skip_a_camera_or_an_independent_nose(self):
        job=dict(target="head",finding_scope=2)
        last=dict(blind=dict(surface_issues=[self.brow]))
        op=dict(part="上面部",op="曲面",amount=.5,detail="平顺眉弓转折",views=["正面"])
        ruling=dict(ops=[op],locks=[])
        with self.assertRaisesRegex(ValueError,"上面部返修未覆盖"):
            drawing_plan.bind(job,last,dict(preserve=[]),ruling)
        op["views"].append("斜侧")
        last["blind"]["surface_issues"]=[self.brow+"斜侧鼻梁另有凸起"]
        with self.assertRaisesRegex(ValueError,"鼻部返修未覆盖"):
            drawing_plan.bind(job,last,dict(preserve=[]),ruling)

    def test_tragus_flattens_into_cheek(self):
        msg=("斜侧、正侧耳甲前缘的耳屏：耳屏隆起较弱，前缘与面颊过渡处近乎连成一面，"
             "耳屏与对耳屏之间的切迹呈细窄的尖角状凹陷。")
        self.assertEqual(guard.locations(msg,"head"),["耳廓"])
        self.assertEqual(guard.claim_views(msg,"耳廓"),{"正侧","斜侧"})
        self.assertEqual(guard.attribution(msg,"head")[0]["references"][0]["neighbor"],"颧颊")
        for claim in [msg+"正侧面颊另有台阶","耳屏前缘与面颊过渡处有凹沟",
                      "耳屏偏低，鼻翼与面颊过渡处近乎连成一面"]:
            self.assertIn("颧颊",guard.locations(claim,"head"))

    def test_show_whole_ear_for_shared_seam_in_same_camera(self):
        size=(1800,900)
        frames=[(x,40,590) for x in (310,860,1430)]
        def context(claim):
            return region_evidence._context_boxes(size,frames,"颧颊","正侧","head",.14,[claim])
        boxes=context("正侧耳屏与面颊交界处有断层")
        self.assertTrue(any(l<1406<r and t<441<b for l,t,r,b in boxes))
        self.assertFalse(context("斜侧耳屏与面颊交界有断层，正侧面颊凹陷"))
        self.assertFalse(context("正侧耳屏前缘与面颊近乎连成一面"))

    def test_reference_is_not_a_second_defect(self):
        for msg,names in [
            ("斜侧及正侧耳甲前缘，耳屏呈与面颊相连的圆缓突起",["耳廓"]),
            ("正侧内眼角在靠鼻根一侧出现凹折，并向鼻根横向延伸",["眼睑"]),
            ("耳屏与面颊的交界有缝",["耳廓","颧颊"]),
            ("内眦靠鼻根一侧有折线，鼻梁另有突起",["眼睑","鼻部"]),
            ("耳屏呈与面颊相连的圆缓突起，面颊另有缺口",["耳廓","颧颊"]),
            ("鼻根一侧有折痕",["鼻部"]),
        ]:
            with self.subTest(msg=msg):
                self.assertEqual(guard.locations(msg,"head"),names)

    def test_camera_binding_and_continuation(self):
        claim="正面上睑悬挑，斜侧耳屏切迹过浅；正侧耳甲凹面不清"
        self.assertEqual(guard.claim_views(claim,"眼睑"),{"正面"})
        self.assertEqual(guard.claim_views(claim,"耳廓"),{"斜侧","正侧"})
        all_views="正面双眼、斜侧近眼及正侧可见眼的外眼角有暗线，斜侧尤为明显。"
        self.assertEqual(guard.claim_views(all_views,"眼睑"),set(guard.VIEWS))
        self.assertEqual(guard.claim_views("正侧耳屏靠面颊一侧有折线","颧颊"),set())

    def test_adjacent_pixels_cannot_clear_an_unedited_finding(self):
        row=dict(region="耳廓",view="正侧",changed=31,owned_changed=0,view_report="本轮未再报告")
        self.assertEqual(region_evidence.disputes([row]),([],[("耳廓","正侧")]))
        row.update(view_report="本轮首次报告")
        self.assertEqual(region_evidence.disputes([row]),([("耳廓","正侧")],[]))
        row.update(owned_changed=28)
        self.assertEqual(region_evidence.disputes([row]),([],[]))

    def test_outer_lid_mask_retains_broad_review_scope(self):
        row=dict(part="眼睑",view="斜侧",side=1,h=300.,tip=[85,125],meeting=[110,130],outer_only=True)
        fields=[(1,"眼睑",(60,100,215,190),np.ones((90,155))),
                (1,"眼睑",(224,100,278,190),np.ones((90,54)))]
        actual=marks.support(fields,[row],(400,300))
        review=marks.support(fields,[row],(400,300),execution=False)
        self.assertEqual((len(actual),len(review)),(1,2))
        self.assertTrue(actual[0][-1][30,50]>.5)
        self.assertEqual(actual[0][-1][30,100],0)
        self.assertEqual(review[0][-1][30,100],1)

    def test_contraction_preserves_aperture_and_other_side(self):
        src=np.full((220,260,3),208,np.uint8)
        src[105:109,75:126]=90
        for side in (1,-1):
            row=dict(part="眼睑",view="正面",side=side,h=300.,meeting=[100,107],tip=[100-side*25,107])
            dst=src.copy()
            clay_relief._contract(src,dst,row,.8)
            self.assertTrue((src!=dst).any())
            protected=(np.arange(src.shape[1])-100)*side>=0
            self.assertTrue(np.array_equal(src[:,protected],dst[:,protected]))

    def test_arc_has_two_distinct_limbs_and_a_recess(self):
        row=dict(part="耳廓",view="正侧",side=1,h=500.,rim=[120,90],
                 fork=[112,108],concha=[120,127],tragus=[138,161])
        y,x=np.mgrid[:200,:220]
        tone,cues=clay_relief._ear(row,x,y,"两脚分叉与三角窝")
        self.assertEqual(len(cues),2)
        peaks=[np.argmax(cue[1]) for cue in cues]
        self.assertNotEqual(peaks[0],peaks[1])
        self.assertTrue(all(tone.flat[i]>tone.flat[np.argmax(cues[0][2])] for i in peaks))
