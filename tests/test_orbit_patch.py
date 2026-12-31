from unittest import TestCase
import numpy as np
import orbit_patch as orbit
from recognition import SheetIssue


class OrbitPatch(TestCase):
    def test_lower_support_joins_the_measured_line_and_detects_only_external_shadow(self):
        for sign in (-1,1):
            track=dict(origin=[80,45],lower=dict(samples=20,slope=1.08,offset=-8))
            row=dict(track=track,h=550,side=sign,meeting=[80,45],tip=[80-20*sign,42])
            curve=orbit.lower_support(row)
            length=curve["length"]
            self.assertAlmostEqual(length*(curve["start"]+curve["curve"]*length),1.08*length-8)
            self.assertAlmostEqual(curve["start"]+2*length*curve["curve"],1.08)
            y,x=np.mgrid[:135,:160]
            dy,dist=orbit._lower_field(row,curve,x,y)
            skin=np.where(dist<0,125.,210.)
            self.assertEqual(orbit.unsupported_shadow(skin,row,curve),0)
            skin[(dy>6)&(dy<18)&(dist>2)&(dist<8)]-=35
            self.assertGreater(orbit.unsupported_shadow(skin,row,curve),25)
            self.assertIsNone(orbit.lower_support(dict(row,tip=row["meeting"])))
            track["lower"]["offset"]=-24
            self.assertIsNone(orbit.lower_support(row))

    def test_light_shoulder_only_for_a_measured_overshoot(self):
        v,u=np.mgrid[-.050:.051:.002,-.050:.051:.002]
        skin=np.full((*u.shape,3),210.,float)
        target=skin.copy()
        target[u<0]-=37.
        target[u>=0]+=18.
        weight=np.ones_like(u)
        adjusted=orbit.adapt_rim(skin,target,weight,u,v)
        np.testing.assert_array_equal(adjusted[u<0],target[u<0])
        np.testing.assert_array_equal(adjusted[u>.04],target[u>.04])
        self.assertLessEqual(adjusted[np.hypot(u,v)<.02].max(),212.)
        self.assertIs(orbit.adapt_rim(skin,target,.2*weight,u,v),target)
        row=dict(orbit=dict(contact=[25,25]),h=500.)
        self.assertLessEqual(orbit.rim_light(adjusted,row),212.)

    def test_upper_support_is_mirrored_and_ignores_a_single_bad_ray(self):
        for side in (-1,1):
            img=np.full((200,300),220,np.uint8)
            row=dict(self.row,side=side)
            self.assertIsNone(orbit.upper_support(img,row))
            img[88:,148+side*np.arange(14,38)]=155
            img[:,148+side*20]=220
            fit=orbit.upper_support(img,row)
            self.assertGreater(fit["samples"],12)
            self.assertAlmostEqual(fit["offset"]*520,-10,delta=2)
            self.assertAlmostEqual(fit["contrast"],65)

    def test_same_tip_cannot_conceal_new_bright_spur(self):
        import clay_relief as relief
        from unittest.mock import patch
        img=np.full((200,300),190.)
        row=dict(self.row,meeting=[148,98],tip=[148,98],contrast=60)
        row["orbit"]["upper_trace"]=dict(offset=-10/520,slope=0)
        out=img.copy()
        out[85:89,140:148]=218
        self.assertEqual(orbit.rim_evidence(out,row)[0],8)
        with patch.object(relief.marks,"_eye",return_value=row):
            with self.assertRaisesRegex(SheetIssue,"亮边"):
                relief.junction_quality(row,img,out,None)
            self.assertEqual(relief.junction_quality(row,out,img,None)["crest"],[8,0])

    def test_joint_tangent_fades_out_before_protected_lower_support(self):
        model=dict(self.model,closure=.041,inner=dict(crossing=[148,95],slope=.5))
        row=dict(self.row,orbit=model,view="正侧")
        v=np.linspace(-.04,.06,80)
        old,trough=orbit._registration(row,v,False)
        new,after=orbit._registration(row,v,False,v+.019)
        self.assertLessEqual(np.max(abs(new-old)),.00601)
        np.testing.assert_allclose(trough,after)
        np.testing.assert_allclose(new[v>=.025],old[v>=.025])
        self.assertGreater(abs(new-old).max(),.002)

    def test_inherited_light_cannot_transfer_to_a_different_contact(self):
        row=dict(self.row,part="眼睑")
        saved=dict(view="正面",side=1,contact=[147,98],contrast=60,reach=.04101)
        edit=dict(landmarks=[row],lid_plan={"corner":"重建收口"},
                  inherited_solver=dict(views=["正面"],light=[saved]))
        with self.assertRaisesRegex(SheetIssue,"锚点"):
            orbit.dry_run(None,edit,None,None)

    def setUp(self):
        self.model=dict(radius=.173,azimuth=44,upper=.10,lower=.46,contact=[148,98])
        self.row=dict(view="正面",side=1,h=520.,orbit=self.model,rim_path=[[142,95],[143,96]])

    def test_projection_shares_a_single_spherical_arc(self):
        for alt in (False,True):
            curve=orbit.contact_curve(self.model,alt)
            self.assertTrue(np.allclose(np.linalg.norm(curve,axis=1),.173))
            self.assertTrue(np.all(np.linalg.norm(np.diff(curve,axis=0),axis=1)>0))
            for view,yaw in orbit.YAW.items():
                centre,screen=orbit.project(self.model,view,alt)
                self.assertTrue(np.allclose((screen-centre)@orbit.camera(yaw),curve))
                self.assertTrue(np.all(screen[:,2]>centre[2]))
                self.assertTrue(np.allclose(curve[:,1],screen[:,1]))
        self.assertFalse(np.allclose(orbit.contact_curve(self.model),curve))

    def test_lower_margin_registration_and_detached_trough(self):
        self.model["inner"]=dict(crossing=[150,96],slope=.85,separation=5)
        self.row["view"]="正侧"
        v=np.linspace(-.01,.035,60)
        shift,target=orbit._registration(self.row,v,False)
        self.assertTrue(np.all(shift[v<=0]==0))
        self.assertGreater(shift[-1],0)
        self.assertTrue(np.allclose(np.diff(target)/np.diff(v),.85))
        y,x=np.mgrid[:200,:280]
        clean=180-70*np.exp(-((x-150-.85*(y-96))/2)**2)
        hook=clean-70*np.exp(-((x-152)/1.8)**2)
        self.assertGreater(orbit.hook(hook,self.row),orbit.hook(clean,self.row)+25)
        mirrored=dict(self.row,side=-1,orbit=dict(self.model,contact=[131,98],
                      inner=dict(self.model["inner"],crossing=[129,96])))
        self.assertAlmostEqual(orbit.hook(hook[:,::-1],mirrored),orbit.hook(hook,self.row))

    def test_shared_contact_separates_globe_from_lid(self):
        for view in orbit.YAW:
            y,x=np.mgrid[-.02:.03:.001,-.025:.04:.001]
            tone,d,hit=orbit.render(self.model,view,x,y,False)
            self.assertTrue(np.isfinite(tone).all())
            self.assertTrue((d[hit]>0).any() and (d[hit]<0).any())
            self.assertGreater(np.ptp(tone[hit]),20)

    def test_central_activation_respects_view_and_lock(self):
        phrase="正面依参照减缓上睑中央拱度，理顺下睑中段弧线"
        self.assertTrue(orbit.central_request(phrase,["保留内眦和眼距"],"正面"))
        self.assertFalse(orbit.central_request(phrase,[],"正侧"))
        self.assertFalse(orbit.central_request(phrase,["锁定上睑中段"]))
        self.assertFalse(orbit.central_request("不要压低上睑中部",[]))
        self.assertFalse(orbit.central_request("收回外眦悬挑薄片",[]))

    def test_upper_margin_keeps_both_ends_and_lower_lid_stationary(self):
        y,x=np.mgrid[:200,:280]
        line=np.rint(75+.004*(np.arange(120,201)-160)**2).astype(int)
        self.row["arch"]=[[i+120,int(v)] for i,v in enumerate(line)]
        source=np.repeat((220-120*(y>=75)).astype(np.uint8)[:,:,None],3,axis=2)
        out=source.copy()
        orbit.arch(source,out,self.row,.8)
        self.assertGreater(out[75,160,0],source[75,160,0])
        self.assertTrue(np.array_equal(out[:,200:],source[:,200:]))
        self.assertTrue(np.array_equal(out[:,:121],source[:,:121]))
        self.assertTrue(np.array_equal(out[99:],source[99:]))

    def test_no_edge_no_model(self):
        row=dict(self.row,track=dict(origin=[148,98],root=dict(slope=.8,offset=0)))
        with self.assertRaises(SheetIssue):
            orbit._lower(np.full((246,340),184.),row)

    def test_projection_stays_inside_guard(self):
        base=np.full((200,300,3),186,np.uint8)
        guard=np.zeros((60,60))
        guard[15:45,15:45]=1
        out=base.copy()
        orbit.apply(base,out,self.row,((118,68,178,128),guard),.8)
        changed=(base!=out).any(2)
        self.assertGreater(changed.sum(),25)
        self.assertEqual(changed.sum(),changed[83:113,133:163].sum())

    def test_approved_arch_instructions_cover_exact_cameras(self):
        all_views="正面双眼、斜侧近眼及正侧可见眼消除三角暗缝，轻微放缓眼裂中央的圆拱及下睑弧度"
        partial="正面双眼及斜侧近眼舒平上睑中央圆拱和下睑过圆的弧面。正面双眼、斜侧及正侧均修外眦"
        self.assertEqual([orbit.central_request(all_views,[],v) for v in orbit.YAW],[True]*3)
        self.assertEqual([orbit.central_request(partial,[],v) for v in orbit.YAW],[True,True,False])
        self.assertFalse(orbit.central_request(all_views,["锁定眼裂开度"]))

    def test_inner_edge_needs_two_flanks_and_separation(self):
        y,x=np.mgrid[:200,:270]
        row=dict(self.row,track=dict(origin=[120,85]))
        image=185-80*np.exp(-((x-133-.25*(y-85))/2.5)**2)
        found=orbit._inner_margin(image,row,(.5,0),.1,0)
        self.assertGreaterEqual(found["samples"],9)
        self.assertGreater(found["separation"],8)
        self.assertIsNone(orbit._inner_margin(image,row,(.25,13),.1,0))
        step=np.where(x>133+.25*(y-85),85.,175.)
        self.assertIsNone(orbit._inner_margin(step,row,(.5,0),.1,0))

    def test_no_donor_change_cannot_pass_dry_run(self):
        from unittest.mock import patch
        import sheet_landmarks as marks
        base=np.full((200,300,3),185,np.uint8)
        row=dict(self.row,part="眼睑",shadow_path=[[142,97],[143,98]],tip=[136,92],meeting=[148,98])
        checks=[dict(part="眼睑",view="正面",point=k,xy=row[k],box=[131,89,159,110],pixels=588) for k in ("tip","meeting")]
        edit=dict(reconstruction="fit",operations=[dict(part="眼睑",views=["正面"])],landmarks=[row],site_checks=checks)
        with patch("clay_relief._lid",return_value="globe"),self.assertRaises(marks.LidConflict):
            orbit.dry_run(base,edit,[(155,20,520)],np.zeros(base.shape[:2]))

    def test_closure_lies_on_one_globe_with_two_tangent_joins(self):
        for alt in (False,True):
            model=dict(self.model,closure=.041)
            arc=orbit.contact_curve(model,alt)
            np.testing.assert_allclose(np.linalg.norm(arc,axis=1),model["radius"])
            planar=arc@orbit.camera(model["azimuth"]).T
            tangent=np.diff(planar[:,:2],axis=0)
            tangent/=np.linalg.norm(tangent,axis=1)[:,None]
            for i in (17,49):
                self.assertGreater(tangent[i]@tangent[i-1],.999)
            self.assertTrue(np.all((tangent[:-1]*tangent[1:]).sum(1)>0))
            for view in orbit.YAW:
                centre,points=orbit.project(model,view,alt)
                np.testing.assert_allclose((points-centre)@orbit.camera(orbit.YAW[view]),arc,atol=1e-9)
        with self.assertRaises(SheetIssue):
            orbit.contact_curve(dict(self.model,closure=.061))

    def test_inherited_junction_rejects_local_regression(self):
        import clay_relief as relief
        from unittest.mock import patch
        original=dict(self.row,orbit=dict(self.model,preserve_gain=True),meeting=[100,100],tip=[101,100],contrast=70)
        candidate=dict(meeting=[100,100],tip=[102,100],contrast=70)
        with patch.object(relief.marks,"_eye",return_value=candidate),patch.object(relief,"_seam",return_value=0), \
                patch.object(relief,"_wing",return_value=0):
            with self.assertRaisesRegex(SheetIssue,"退化"):
                relief.junction_quality(original,None,None,None)
            candidate["tip"]=[101,100]
            self.assertTrue(relief.junction_quality(original,None,None,None)["inherited"])

    def test_profile_fold_needs_two_distinct_structures_and_continuous_support(self):
        y,x=np.mgrid[-80:80,-90:90]
        edge=.85*y
        base=np.where(x<edge,230.,196.)
        row=dict(view="正侧",meeting=[90,80],side=1,h=500,orbit={})
        self.assertIsNone(orbit.profile_margin(base,row))
        gap=base-54*np.exp(-((x-.2*y)/1.9)**2)*((y>=6)&(y<=16))
        shape=orbit.profile_margin(gap,row)
        self.assertGreater(shape["before"],8)
        self.assertEqual(orbit.detached_fold(base,row,shape),(0.,0))
        self.assertIsNone(orbit.profile_margin(gap,dict(row,view="斜侧")))
        self.assertIsNone(orbit.profile_margin(gap,dict(row,orbit={"inner":{"crossing":[90,80]}})))
        self.assertIsNone(orbit.profile_margin(np.where(y<12,gap,230.),row))

    def test_initial_gain_is_an_alternative_only_after_a_measured_collision(self):
        from unittest.mock import patch
        import drawing_plan as plan
        import sheet_guard as guard
        import sheet_landmarks as marks
        job=dict(i=0,events=[dict(i=0),dict(i=0,local_edit={"reconstruction":"fit"})])
        edit=dict(reconstruction="fit",landmarks=[])
        row=dict(orbit={},view="正面",part="眼睑",side=1)
        failure=marks.LidConflict(row,"收口保护","冲突")
        def inherit(job,old,last,branch):
            branch.update(inherited_solver={"initial_fit":True},reconstruction="residual")
        def run():return plan._preview_lids(job,edit,np.zeros((4,4)),[],None)
        with patch.object(guard,"_inherit_solver",side_effect=inherit) as choose, \
                patch.object(orbit,"dry_run",return_value=["ok"]) as preview:
            self.assertEqual(run(),["ok"])
            choose.assert_not_called()
            preview.side_effect=[marks.LidConflict(row,"弧顶定位","不可定位")]
            with self.assertRaises(marks.LidConflict):
                run()
            choose.assert_not_called()
            preview.side_effect=[failure,failure]
            with self.assertRaises(marks.LidConflict):
                run()
            self.assertNotIn("inherited_solver",edit)
            preview.side_effect=[failure,["partial"]]
            self.assertEqual(run(),["partial"])
            self.assertEqual(edit["reconstruction"],"residual")
            self.assertIn("收口保护",edit["inherited_solver"]["conflict"])
