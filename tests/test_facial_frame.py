"""The drawing and repair clients must see a single, authenticated face scale."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

import artist
import cranial_fit as cf
import engine
import facial_frame as ff
from recognition import SheetIssue
import sheet_arbitration as arb
import sheet_guard
from tests.test_orbit_axis import clay


def cast(h=140):
    im,f=clay(h)
    data=np.array(im)
    x,y=round(f["center"]),f["mouth"]
    r=max(7,round(.05*h))
    data[y,x-r:x+r+1]=104
    return Image.fromarray(data),f


class VisibleHeights(TestCase):
    def test_dilated_mask_cannot_change_any_of_the_frontal_intervals(self):
        im,f=cast()
        f.update(lower=.143)
        lower=dict(base_row=f['mouth']-10,profile=.18)
        results=[]
        for pad in (0,1):
            q=dict(f,head=f['head']+pad,tops=[f['tops'][0]-pad])
            axis=cf._visible_axis(im,q)
            optical=ff.observe(im,q,dict(lower=lower),axis)
            self.assertAlmostEqual(optical['lip']+axis["level"]+axis["span"],1,places=5)
            self.assertAlmostEqual((optical['front']-optical['lip'])*optical['height'],10,places=3)
            results.append(optical)
        self.assertEqual(*results)
        self.assertEqual(f["lower"],.143)

    def test_shadow_mismatch_stale_eye_and_missing_nose_cannot_create_targets(self):
        im,f=cast()
        axis=cf._visible_axis(im,f)
        valid=ff.observe(im,f,{},axis)
        self.assertIn("lip",valid)
        self.assertNotIn("front",valid)
        for wrong,ref in [(dict(f,mouth=f["mouth"]+4),axis),(f,dict(axis,span=.1))]:
            proof=ff.observe(im,wrong,{},ref)
            self.assertNotIn('lip',proof)
            self.assertIn('unavailable',proof)
        data=np.array(im)
        data[f["mouth"]+5,:]=80
        self.assertNotIn("lip",ff.observe(Image.fromarray(data),f,{},axis))
        data[f["mouth"]+5,:]=230
        data[f["mouth"],:round(f["center"])]=230
        self.assertNotIn("lip",ff.observe(Image.fromarray(data),f,{},axis))

    def test_same_dark_valley_spanning_two_pixels(self):
        gray=np.full((170,156),220,dtype=np.uint8)
        gray[119:123,:]=np.array([202,183,181,222])[:,None]
        y=ff._seam(Image.fromarray(gray),78,1.,140.)
        self.assertTrue(all(120.5<k<121 for k in y))

    def test_one_visible_scale_in_the_first_prompt(self):
        both=dict(height=140.,level=.596165,span=.252442,lip=.151393,front=.2175,profile=.174)
        body=dict(face_frame=both,sha256="approved",anatomy=dict(lower=dict(lip=.1431,front=.209,profile=.174)),
                  orbit_axis=dict(native=both))
        job=dict(target="head",mode="full",i=0,brief="甲",drawing_limit=4,events=[],
                 spec=dict(traits={}),head_registration=3,plane_registration=1,body_clay=body,
                 chin_target=dict(head=140,width=28,lower=.1431,setback=12,profile_height=140,source="approved"))
        with patch.object(artist,"stage_requirements",return_value=""),patch.object(
                artist,"structure_reference",return_value=""),patch.object(artist,"identity_image",return_value="id"):
            prompt=artist.instructions(job)
            self.assertEqual(prompt.count("15.1%"),1)
            self.assertIn("59.6%",prompt)
            self.assertNotIn("14.3%",prompt)
            self.assertNotIn("20.9%",prompt)
            body["face_frame"]=dict(unavailable="缺测")
            self.assertNotIn("14.3%",artist.instructions(job))
            self.assertNotIn("15.1%",artist.instructions(job))
            body["sha256"]="stale"
            with self.assertRaises(ValueError):
                artist.instructions(job)

    def test_one_scale_without_clipping_or_retiming_the_side_views(self):
        def panels(h):
            size=round(h*1.32)
            im=Image.new("RGB",(3*size,size),(214,214,214))
            src,f=cast(h)
            x=round(.1*h)
            for i in range(3):
                im.paste(src,(size*i+x,i))
            f["center"]+=x
            f.update(cuts=[f["center"]+size*i for i in range(3)],tops=[f['tops'][0]+i for i in range(3)])
            mask=np.zeros((size,3*size),np.uint8)
            for c in f["cuts"]:
                mask[:,round(c-.4*h):round(c+.4*h)]=1
            return im,f,ff.observe(im,f,{},None),mask
        im,f,ref,mask=panels(140)
        data,m=ff.panel(im,f,ref,mask)
        first=Image.open(BytesIO(data))
        self.assertEqual(m["scale"],1.)
        for i,box in enumerate(m['boxes']):
            np.testing.assert_array_equal(np.asarray(first)[:,i*157:(i+1)*157],im.crop(box))
        big,regs,optical,mask=panels(560)
        data,m=ff.panel(big,regs,optical,mask,reference=ref,first=first)
        self.assertTrue(max(map(abs,m["errors"]))<=1)
        self.assertEqual(len({a[1] for a in m["boxes"]}),1)
        np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(data)))[:first.height],first)
        mask[:,:]=1
        with self.assertRaises(SheetIssue):
            ff.panel(big,regs,optical,mask,reference=ref,first=first)


class BoundEvidence(TestCase):
    def test_candidate_binding_numbering_replay_and_duplicate_guard(self):
        folder=Path(self.enterContext(TemporaryDirectory()))
        def record(name,v):
            file=folder/name
            Image.new("RGB",(420,200),v).save(file)
            return dict(file=name,sha256=sha256(file.read_bytes()).hexdigest())
        image=record("shape.png","white")
        identity=record("identity.png","red")
        raw=record("body-clay.png","blue")
        panel=record("heads-v1-"+image["sha256"]+".png","green")
        spec=dict(traits={})
        job=dict(dir=str(folder),target="head",mode="full",i=0,events=[],brief="甲",spec=spec,
                 drawing_limit=4,body_identity=identity["sha256"],body_id="b",pending=image["file"],
                 head_registration=3,face_frame_version=1,
                 body_clay=dict(raw,body="b",identity=identity["sha256"],version=1))
        proof=dict(candidate=image["sha256"],identity=identity["sha256"],clay=raw["sha256"],face_board=panel,
                   heights=[140,625],levels=[],face_frames=[dict(lip=.151),dict(lip=.152)],
                   body=dict(opening=.06,projection=.12,base=.19),head=dict(opening=.06,projection=.12,base=.19))
        verdict=json.dumps(dict(scores=[81]*5,same_identity=True,note="眼裂",fatal=[],fix="收口"))
        with patch.object(cf,"review_evidence",return_value=proof),patch.object(
                artist,"stage_requirements",return_value=""),patch.object(
                artist,"structure_reference",return_value=""),patch.object(
                artist.Client,"call",AsyncMock(return_value=(verdict,None))) as call:
            report=asyncio.run(artist.evaluate(job))
            prompt,files,_=call.await_args.args
            self.assertIn("图4上排为图3",prompt)
            self.assertEqual([f.name for f in files],[a["file"] for a in (image,identity,raw,panel)])
            row=dict(report,i=0,file=image["file"],hash=image["sha256"],issues=[])
            with patch.object(arb,"validate_resolution",return_value=dict(decision="resolve",fix="收口")):
                row["arbitration"]=asyncio.run(arb.resolve(job,row))
            self.assertEqual(call.await_args.args[1],files)
            self.assertIn("图2为本轮全身身份参照",call.await_args.args[0])
            job.update(events=[row],fix="收口")
            self.assertTrue(sheet_guard._bound_ruling(job,row))
            self.assertTrue(engine._check_image_file(files[-1],"head",job)[3])
            self.assertEqual(artist.input_images(job),files)
            row["hash"]=raw["sha256"]
            self.assertFalse(sheet_guard._bound_ruling(job,row))
            row["hash"]=image["sha256"]
            files[-1].write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                artist.input_images(job)
