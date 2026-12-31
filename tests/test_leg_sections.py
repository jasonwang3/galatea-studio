from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import leg_sections as legs
from sculta_model import FLOOR, MM, pack_portrait


def rings(levels, width=23, depth=28):
    angle = np.arange(40)*np.pi/20
    x,z = 46+width*np.cos(angle),depth*np.sin(angle)
    return np.tile(np.column_stack([x,z]),(len(levels),1,1))


def fixture():
    doc = dict(meshes=[],accessors=[],bufferViews=[])
    data = bytearray()
    def store(a,kind=5126):
        i = len(doc["accessors"])
        doc["bufferViews"].append(dict(byteOffset=len(data)))
        doc["accessors"].append(dict(bufferView=i,count=len(a),componentType=kind,
                                     type="SCALAR" if kind==5125 else "VEC3"))
        data.extend(a.astype("<f4" if kind==5126 else "<u4").tobytes())
        return i
    levels = np.arange(508,938,4)
    x,z = rings(levels).transpose(2,0,1)
    y = np.broadcast_to((FLOOR-levels)[:,None],x.shape)
    a = np.arange(x.size).reshape(x.shape)[:-1]
    b = np.roll(a,-1,axis=1)
    faces = np.stack([a,b,b+40,b+40,a+40,a],axis=2).ravel()
    for name,sign in [("Leg_L",1),("Leg_R",-1)]:
        v = np.stack((sign*x,y,z),axis=2).reshape(-1,3)*MM/1000
        attr = dict(POSITION=store(v),NORMAL=store(v*0+[0,0,1]))
        doc["meshes"].append(dict(name=name,primitives=[dict(attributes=attr,indices=store(faces,5125))]))
    return pack_portrait(doc,data)


class LegRegistration(TestCase):
    def setUp(self):
        self.target = legs.measure(rings(legs.ROWS,20,26))

    def test_native_gap_even_when_enclosed_and_no_guessed_medial_edge(self):
        pic = np.full((1000,400,3),215,dtype=np.uint8)
        pic[400:950,135:266] = [245,209,190]
        pic[530:880,195:206] = 215
        view = SimpleNamespace(cx=200,height=945,top=19)
        inner,outer = legs._scan(pic,view,1,True).T
        self.assertEqual(inner[30],5.5)
        self.assertTrue(np.isnan(inner[-1]))
        self.assertEqual(outer[0],65.5)
        guide = SimpleNamespace(static_registration=True,views=[view]*3,body=pic,bs=1)
        self.assertIsNone(legs.target(guide))
        pic[530:938,195:206] = 215
        raw = legs.target(guide)
        self.assertEqual(raw[30,4],11)
        guide.static_registration = False
        self.assertIsNone(legs.target(guide))

    def test_diagonal_support_distinguishes_separation_from_outer_span(self):
        p = rings(legs.ROWS)
        original = legs.measure(p)
        u = (p[:,:,0]-46)/23
        p[:,:,0] += np.maximum(0,-u)*(1-u*u)*2
        adjusted = legs.measure(p)
        np.testing.assert_allclose(adjusted[:,:4],original[:,:4])
        self.assertTrue((adjusted[:,4]>original[:,4]).all())

    def test_no_unobserved_edit_and_no_repeat_if_already_matching(self):
        y = np.arange(532,916,4)
        self.assertIsNone(legs.solve(y,rings(y,20,26),self.target))
        self.target[10:100,0] = np.nan
        self.assertIsNone(legs.solve(y,rings(y),self.target))
        self.assertIsNone(legs.solve(y,rings(y)*np.nan,self.target))

    def test_both_sides_remeasured_after_export_and_original_ends_pinned(self):
        raw = fixture()
        new,proof = legs.register(raw,self.target)
        self.assertEqual(set(proof),{"Leg_L","Leg_R"})
        with TemporaryDirectory() as temp:
            path = Path(temp)/"portrait.glb"
            guide = SimpleNamespace(leg_proof=proof)
            path.write_bytes(new)
            checks = legs.verify(path,guide)
            for side in checks.values():
                self.assertTrue(np.all(np.array(side["after"])<side["before"]))
                self.assertLess(side["export_error"],.001)
            path.write_bytes(raw)
            with self.assertRaises(ValueError):
                legs.verify(path,guide)
        before,after = [list(legs._legs(*legs._decode(p))) for p in (raw,new)]
        for (_,v,n,f,_),(_,w,r,g,_) in zip(before,after,strict=True):
            np.testing.assert_array_equal(f,g)
            np.testing.assert_array_equal(v[:,1],w[:,1])
            y = FLOOR-v[:,1]*1000/MM
            pinned = (y<=legs.LOW)|(y>=legs.HIGH)
            np.testing.assert_array_equal(w[pinned],v[pinned])
            np.testing.assert_array_equal(r[pinned],n[pinned])
            np.testing.assert_allclose(np.linalg.norm(r,axis=1),1,atol=1.e-6)

    def test_one_missing_side_reverts_entire_pair(self):
        raw = fixture().replace(b'Leg_R',b'Other')
        self.assertEqual(legs.register(raw,self.target),(raw,{}))

    def test_bad_axis_or_fewer_samples_cannot_overwrite_previous_gain(self):
        def geom(gap,count=50):
            return dict(leg_sections=dict(Leg_L=dict(after=[1,1,1,1,gap],samples=[count]*5)))
        past = [dict(geometry=geom(q)) for q in (1,2)]
        self.assertFalse(legs.regressions(past,geom(.9)))
        self.assertEqual(legs.regressions(past,geom(1.1)),["Leg_L 斜侧间隙"])
        self.assertTrue(legs.regressions(past,geom(.5,40)))
        self.assertTrue(legs.regressions(past,{}))
