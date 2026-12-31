const test=require("node:test"),assert=require("node:assert/strict");
const src=import("../scripts/knee_inverse.mjs");
test("back projection retains the closest triangle and its material coordinates",async()=>{
  const {render}=await import("../scripts/motion_plates.mjs");
  const {hitMap,materialHit}=await src;
  const {BufferAttribute,Vector3}=await import('three');
  const image={data:new Uint8Array(352*352*4),width:352};
  const idx=[0,1,2,3,4,5];
  const positions=Float32Array.from([-.04,0,-.02,.04,0,-.02,0,.04,-.02,-.04,0,.01,.04,0,.01,0,.04,.01]);
  const map=hitMap();
  render(image,0,0,[{positions,normals:new Float32Array(18),idx}],new Vector3(),0,.352,false,map);
  const rest=new BufferAttribute(positions,3);
  const p=materialHit(map,idx,rest,new Vector3(0,0,.1),1,176,156);
  assert.equal(p.face,1);assert.deepEqual(p.ids,[3,4,5]);assert.equal(p.h,20);
  assert.deepEqual(p.weights,[.25,.25,.5]);
  assert.equal(materialHit(map,idx,rest,new Vector3(),1,8,12),null);
});
test("optical lines do not dent a flat mesh and tendon support is local",async()=>{
  const {inverseField}=await src;
  const sample={u:.5,h:8,depth:0,lights:[12,16],physical:[0,0]};
  const projection={features:[{...sample,name:"upper"},{...sample,name:"outer"}]};
  const at=inverseField({u:.5,y:8},projection);
  assert.equal(at.fair,0);
  assert.equal(at.tendon,1);
  assert.ok(inverseField({u:-.55,y:8},projection).tendon<1e-6);
  projection.features.push({...sample,name:"pinch"});
  assert.ok(inverseField({u:.5,y:8},projection).fair>0);
});
