from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

import cranial_fit as fit
import jaw_profile as jaw
from recognition import SheetIssue


def sample(h, offset=0.):
    # Same smooth silhouette at different sample spacings, with an independent
    # horizontal crown and submental step. Coordinates are in image pixels.
    top,x = .065*h+.18, .55*h+.28
    y,u = np.mgrid[:round(1.15*h),:round(1.1*h)]
    z = (y-top)/h
    half = h*(.282-.55*(z-.81)+offset)
    inside = np.minimum(y-top,half-abs(u-x))
    fg = np.clip(.5+inside,0,1)[...,None]
    shadow = np.clip(.5+y-top-h,0,1)[...,None]
    pixels = np.rint((1-fg)*214 + fg*(np.array([245,237,232])-55*shadow))
    im = Image.fromarray(pixels.astype('uint8'))
    return im,np.asarray(fit.silhouette(im,im.width)[0]),dict(
        head=h,center=x,y=h+top,tops=[round(top)])


def observation(widths, matched=None):
    def record(v):
        return dict(widths=[list(v),list(v)])
    return dict(native=record(widths),matched=record(widths if matched is None else matched))


class JawProfile(TestCase):
    def test_same_contour_does_not_request_shape_change_at_lower_resolution(self):
        body = jaw.observe(*sample(140),fit.LEVELS)
        large = jaw.observe(*sample(575),fit.LEVELS,scale=140)
        self.assertIn("matched",large,large)
        self.assertLess(np.max(abs(jaw.residual(body,large)))*140,.95)
        with self.assertRaises(SheetIssue):
            jaw.solve(dict(ramus=.01),body,large,140,fit.LEVELS)

    def test_solve_is_directional_symmetric_and_bounded(self):
        body = jaw.observe(*sample(140),fit.LEVELS)
        narrow = jaw.observe(*sample(575,-.016),fit.LEVELS,scale=140)
        move = jaw.solve(dict(ramus=.012),body,narrow,140,fit.LEVELS)
        self.assertTrue(all(.010<q<=.023 for q in move["stations"]))
        reverse = jaw.solve(dict(ramus=-.012),narrow,observation(body["native"]["widths"][0]),140,fit.LEVELS)
        self.assertTrue(all(-.023<=q<-.010 for q in reverse["stations"]))
        with self.assertRaises(SheetIssue):
            jaw.solve(dict(ramus=-.012),body,narrow,140,fit.LEVELS)

    def test_disagreement_never_becomes_a_mask_only_retry(self):
        target = np.array([.55,.54,.52,.495,.46])
        body = observation(target)
        held = observation(target-.025,target+.005)
        with self.assertRaises(SheetIssue):
            jaw.solve(dict(ramus=.015),body,held,140,fit.LEVELS)
        with self.assertRaises(SheetIssue):
            jaw.validate(body,observation(target-.015),observation(target,target-.026),140)
        im,mask,fr=sample(140)
        data=BytesIO()
        im.save(data,format="PNG")
        ref = dict(jaw=target.tolist(),base=.20,projection=.10,opening=None)
        raw = dict(ref,jaw=(target-.025).tolist())
        info = dict(sha256="s",sample=ref,height=140,jaw_outline=body)
        def measure(*args,outline=None,**kwargs):
            outline.update(held)
            return fr,raw
        with patch.object(fit,"measure",side_effect=measure), patch.object(fit,"_mandible") as render:
            result,proof=fit.register(data.getvalue(),info,dict(traits={}),version=3)
        render.assert_not_called()
        self.assertEqual(result,data.getvalue())
        self.assertIn("stations",proof["deferred"])

    def test_ambiguous_edge_and_missing_pole_do_not_become_targets(self):
        a = np.full((13,18,3),210,dtype=float)
        a[3:7] = 170
        with self.assertRaises(SheetIssue):
            jaw._edge(a,0)
        im,mask,frame = sample(140)
        self.assertIn("unavailable",jaw.observe(im,mask,dict(frame,tops=[0]),fit.LEVELS))
        self.assertIn("unavailable",jaw.observe(im,mask,frame,fit.LEVELS,scale=137))
        with self.assertRaises(SheetIssue):
            jaw.validate({}, {}, {}, 140)

    def test_competing_scales_keep_the_existing_valid_transfer(self):
        target = np.array([.55,.54,.52,.495,.46])
        body = observation(target)
        raw = observation(target-.012)
        previous = observation(target+.001,target+.005)
        rival = observation(target-.003,target+.001)
        choice = jaw.compare(body,raw,previous,rival,140)
        self.assertTrue(choice["retained"])
        self.assertFalse(jaw.compare(body,raw,previous,body,140)["retained"])

    def test_only_observable_stations_reported_when_ear_overlaps(self):
        im,mask,frame = sample(500)
        changed = mask.copy()
        start = round(frame["tops"][0]+.8*frame["head"])
        changed[start:start+20] = 255
        result = jaw.observe(im,changed,frame,fit.LEVELS)
        self.assertNotIn("native",result)
        self.assertEqual(result["visible"]["levels"],list(fit.LEVELS[-2:]))
        with self.assertRaises(SheetIssue):
            jaw.solve(dict(ramus=.01),result,result,120,fit.LEVELS)

    def test_oblique_rim_needs_both_flanks_and_real_contrast(self):
        from chin_fit import _oblique
        y,x = np.indices((760,600))
        mark=dict(cx=260,top=20,bottom=750,x0=0,x1=600)
        contour=620-.013*(x-390)**2
        mask=(y<=contour)&(y>contour-15)
        gray=np.where(mask,160.,210.)
        with self.assertRaises(SheetIssue):
            _oblique(mask,mark,600)
        self.assertAlmostEqual(_oblique(mask,mark,600,gray=gray),599,delta=2)
        with self.assertRaises(SheetIssue):
            _oblique(mask,mark,600,gray=np.zeros_like(gray))
        neck=mask|(y>contour)
        with self.assertRaises(SheetIssue):
            _oblique(neck,mark,600,gray=gray)
