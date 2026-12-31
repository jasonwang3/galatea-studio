from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

import artist
import clay_study
import engine
from sculta_model import Orbit


class ClayStudyTests(TestCase):
    def test_only_shape_artist_receives_verified_plate_and_only_on_variant_two(self):
        with TemporaryDirectory() as root:
            final=Path(root)/"identity.png"
            final.write_bytes(b"own")
            job=dict(dir=root,mode="full",target="head",i=0,drawing_limit=4,events=[],
                     spec={"traits":{"eye_shape":"phoenix"}},body_identity=sha256(b"own").hexdigest(),
                     head_calibration={"version":1,"actions":{"眼睑":{"variant":2},"耳廓":{"variant":1}}})
            record=job["clay_study"]=clay_study.prepare(job)
            self.assertEqual(record["parts"],["眼睑"])
            path=Path(root)/record["file"]
            self.assertEqual(artist.input_images(job),[final,path])
            self.assertNotEqual(clay_study.render(dict(job,spec={"traits":{"eye_shape":"round"}})),path.read_bytes())
            for change in (dict(i=1),dict(target="body"),dict(mode="direct"),dict(events=[{}]),
                           dict(local_edit={"zones":["眼睑"]}),dict(fix="修正"),dict(design_reference={"source":"prior"})):
                self.assertIsNone(clay_study.attachment(dict(job,**change)))
            path.write_bytes(b"substituted")
            with self.assertRaisesRegex(ValueError,"校验失败"):
                artist.input_images(job)
            with self.assertRaisesRegex(ValueError,"不一致"):
                clay_study.prepare(job)

    def test_preserve_mixed_clauses(self):
        self.assertEqual(artist._clay_brief("27岁，深栗色剑眉，狭长丹凤眼，白色睫毛，砖红色薄唇。"),
                         "27岁，狭长丹凤眼，砖红色薄唇。")

    def test_bilateral_contact_required(self):
        img=np.full((240,240),220,np.uint8)
        marks=dict(center=120,head=200,tops=[0])
        def measure():
            return clay_study.aperture(Image.fromarray(img),marks)
        self.assertIsNone(measure())
        for start in (78,141):
            img[110:124,start:start+22]=190
            img[110,start:start+22]=120
            if start==78:
                self.assertIsNone(measure())
        self.assertAlmostEqual(measure(),.065,places=3)
        img[:,141:]=np.roll(img[:,141:],5,axis=0)
        self.assertIsNone(measure())

    def test_underread_is_not_an_age_veto(self):
        job={"spec":{"age":27}}
        basis={"a":"上眶缘清晰","b":"下颌角明确","c":"下庭略短"}
        def read(v,cues=basis,status="stable"):
            return engine._head_signals(job,dict(blind=dict(age=v,age_basis=cues),
                                                age_audit=dict(decision=status)))
        self.assertFalse(engine.age_veto(27,20))
        self.assertTrue(engine.age_veto(27,18))
        self.assertIn("成年骨相",read(20))
        self.assertNotIn("成年骨相",read(20,"颏部短"))
        self.assertNotIn("成年骨相",read(23))
        self.assertNotIn("成年骨相",read(20,status="unresolved"))

    def test_commissure_converges_without_change_to_central_aperture(self):
        def separation(u):
            return Orbit.commissure(u,.2,2.6,.4,1)-Orbit.commissure(u,.2,.4,.4,1)
        self.assertAlmostEqual(separation(.60),2.2)
        self.assertAlmostEqual(separation(1),0.)
        self.assertLess(abs(separation(.999)),.0001)
        self.assertGreater(separation(.8),separation(.9))

    def test_registered_aperture_cannot_overshoot_body_or_drift_away(self):
        old=dict(opening=.0576,measured=.0657)
        self.assertEqual(clay_study.check_opening(old,.061,614)["after"],.061)
        for n in (.0404,.071,None):
            with self.assertRaises(ValueError):
                clay_study.check_opening(old,n,614)
