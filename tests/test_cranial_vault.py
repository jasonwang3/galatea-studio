from unittest import TestCase

import numpy as np
from PIL import Image

import cranial_vault as vault
from recognition import SheetIssue


def branches(depth, fraction=.55):
    f = .67 + np.arange(6)*.004
    p = depth + np.arange(6)*.006
    b = np.sqrt((1-fraction)*f**2 + fraction*p**2)
    return np.stack([np.array([v,v])*.5 for v in (f,b,p)])


def measurement(depth, fraction=.55):
    row = branches(depth, fraction).round(6).tolist()
    return dict(native=row, matched=row)


class CranialVault(TestCase):
    def test_joint_consistency_is_not_permission_to_override_explicit_locks(self):
        job = dict(head_registration=3, vault_registration=1)
        for text in ("保持正面、斜侧和正侧的头颅形状一致", "保持三视图头型一致", "不同视角一致"):
            self.assertTrue(vault.enabled(dict(job,brief=text)))
        for text in ("锁定后脑", "保持原稿颅顶与各视角一致", "不要改头型", "固定前额，保持三视图一致"):
            self.assertFalse(vault.enabled(dict(job,brief=text)))
        self.assertFalse(vault.enabled(dict(head_registration=3)))
        self.assertFalse(vault.enabled(dict(vault_registration=1,head_registration=2)))

    def test_depth_responds_in_both_directions_and_does_not_adjust_front(self):
        for desired, actual in ((.90,.85),(.85,.90)):
            ref = measurement(desired)
            plan = vault.solve(ref, measurement(actual), 140)
            self.assertEqual(len(plan['offsets']), 2)
            side, profile = np.array(plan["offsets"])
            self.assertTrue(np.all(np.sign([side,profile]) == np.sign(desired-actual)))
            self.assertLess(abs(side[0]),abs(profile[0]))
            self.assertTrue(np.all(np.abs(profile) <= [.032,.012]))
            np.testing.assert_allclose(plan["sin2"], .55, atol=.0001)
            self.assertIn("正侧平均前后跨度",vault.describe(ref))

    def test_disagreement_cannot_authorise_motion(self):
        ref = measurement(.90)
        for example in (dict(native=ref['native']), measurement(.90), measurement(.85,.78),
                        dict(measurement(.85),matched=measurement(.90)['native'])):
            with self.assertRaises(SheetIssue):
                vault.solve(ref, example, 140)

    def test_branch_with_opposite_sign_is_frozen(self):
        ref = measurement(.90)
        observed = branches(.85)
        observed[1,0] += .021
        observed[1,1] -= .021
        job = dict(native=observed.tolist(), matched=observed.tolist())
        v = vault.solve(ref,job,140)["offsets"]
        self.assertEqual(v[0][0],0.)
        self.assertGreater(v[0][1],0.)

    def test_same_scale_regression_rolls_back_both_views(self):
        ref, prior, current = map(measurement,(.9,.85,.88))
        errors = vault.validate(ref, prior, current, 140)
        self.assertLess(errors["native"]["after"][2], errors["native"]["before"][2])
        for idx in (0,1,2):
            moved = branches(.88)
            moved[idx,0,3] += .1
            with self.assertRaises(SheetIssue):
                vault.validate(ref, prior, dict(current, matched=moved.tolist()), 140)

    def test_inter_camera_space_limits_only_the_conflicting_branch(self):
        h=420
        frame=dict(head=h,profile_height=h,cuts=[184,570,963],tops=[12]*3)
        y,x = np.mgrid[:450,:1190]
        image = np.zeros_like(x,dtype=float)
        for w,cx in zip((.34,.39,.46),frame["cuts"]):
            d = np.sqrt(((x-cx)/w)**2 + ((y-200)/.445)**2)
            image += 145*np.clip((h-d)/4,0,1)
        im=Image.fromarray(np.repeat(image[...,None].astype('uint8'),3,axis=2))
        target=dict(offsets=[[0,.009],[.032,.009]])
        candidate, areas = vault._warp(im,frame,image>0,target)
        self.assertEqual(len(areas),3)
        self.assertEqual(areas[0]['applied'],areas[0]['requested'])
        self.assertLess(areas[1]['applied'],areas[1]['requested'])
        self.assertEqual(areas[2]['applied'],areas[2]['requested'])
        delta=np.any(np.asarray(im)!=np.asarray(candidate),axis=2)
        self.assertEqual(delta.sum(),sum(q["pixels"] for q in areas))
        self.assertFalse(delta[:, :361].any())
        self.assertFalse(delta[300:].any())
        self.assertFalse(delta[175:,810:].any())
        self.assertTrue(all(q['gradient'] < .58 for q in areas))
