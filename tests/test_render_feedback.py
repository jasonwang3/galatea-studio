from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import zlib
from PIL import Image

import motion_vision as mv
import repair_diagnosis as d


class RenderFeedback(TestCase):
    def test_versioned_ledger_includes_first_bake(self):
        with TemporaryDirectory() as folder:
            p=Path(folder)/'action30-test.bin'
            self.assertEqual([mv.claim_pose_round(p) for _ in range(5)],[1,2,3,4,None])
            self.assertEqual(mv.budget(dict(kneePose=dict(repairVersion=30))),3)
            self.assertEqual(mv.budget(dict(kneePose=dict(repairVersion=29))),9)

    def test_dent_may_not_migrate_or_flatten_cords(self):
        old={key:dict(pinch=3.,samples=800,inner=1.,outer=2.) for key in ('side','oblique','rear','medial')}
        new=deepcopy(old)
        self.assertFalse(d.anatomy_response(old,new)['pass'])
        new['oblique']['pinch']=1.
        self.assertTrue(d.anatomy_response(old,new)['pass'])
        for field,value in [('pinch',4.),('samples',500),('inner',.7),('outer',1.)]:
            trial=deepcopy(new)
            trial['rear'][field]=value
            self.assertFalse(d.anatomy_response(old,trial)['pass'])
        self.assertFalse(d.anatomy_response(old,None)['pass'])

    def test_occlusion_union_leaves_protected_changes_visible(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            def row(stage,mask,value):
                path=root/stage/"hip.png"
                path.parent.mkdir()
                Image.new("RGB",(3,1),(value,0,0)).save(path)
                h=sha256(path.read_bytes())
                path.with_suffix('.coverage').write_bytes(h.digest()+zlib.compress(bytes(mask)))
                vote=dict(sha256=h.hexdigest(),image=path.name,reads=dict(absolute=dict(score=87)))
                return dict(stage=stage,verdict=dict(hip=vote),pixels=dict(hip=1.))
            a=row('old',[1,0,0],32)
            b=row('new',[0,1,0],33)
            v=d.plate_changes(root,a,b)['hip']
            self.assertEqual([v['changed'],v['outside']],[3,1])
            b['verdict']['hip']['sha256']='0'*64
            with self.assertRaises(ValueError):
                d.plate_changes(root,a,b)

    def test_distal_release_requires_the_same_triangle_and_new_peak(self):
        def sample(dent):
            pin=dict(face=120,h=9.,u=-.55,dent=dent)
            views={key:dict(samples=200,pinch=2.,peaks=[pin,{}],inner=1.,outer=2.)
                   for key in ('oblique','side','medial','rear')}
            return dict(strokes=dict(repairVersion=30),poseEvidence=dict(projection=dict(
                        appearance=views,valid=True,image='sha')),
                        verdict=dict(knee=dict(sha256='sha',issue='膝后夹点')))
        a,b=sample(4.),sample(5.)
        b.update(basedOn=0,diagnosis=dict(node="visibleAnatomy"),verification=dict(
            render={'pass':False,'outside':0,'pinchReduction':dict(medial=-.2),'ridgeGain':dict(inner=-.1)},
            muscle=dict(peaks=dict(inner=dict(heightMM=12)))))
        self.assertTrue(d.crest_collision([a,b],0,[]))
        self.assertFalse(d.crest_collision([a,b,b],0,[]))
        self.assertFalse(d.crest_collision([a,b],0,[{}]))
        b["verification"]["muscle"]["peaks"]["inner"]["heightMM"]=28
        self.assertFalse(d.crest_collision([a,b],0,[]))
        b["verification"]["muscle"]["peaks"]["inner"]["heightMM"]=11
        b["poseEvidence"]["projection"]["appearance"]["medial"]["peaks"][0]["face"]=121
        self.assertFalse(d.crest_collision([a,b],0,[]))
