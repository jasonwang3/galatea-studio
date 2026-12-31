const test=require("node:test");
const assert=require("node:assert/strict");
const crossings=require("../scripts/mesh_intersections.cjs");
test("detect transverse intersections but ignore adjacent and separated triangles",()=>{
  const pos=[0,0,0, 2,0,0, 0,2,0, .5,.5,-1, .5,.5,1, 2,2,1];
  assert.equal(crossings({pos,index:[0,1,2,3,4,5]}),1);
  assert.equal(crossings({pos,index:[0,1,2,0,1,5]}),0);
  pos[11]=.2;
  assert.equal(crossings({pos,index:[0,1,2,3,4,5]}),0);
});

const joinNormals = require('../scripts/joint_normals.cjs');
test('thenar blending changes only the contact, preserves fingertip and unit normals',()=>{
  const part = (name,pos,n)=>({name,pos:new Float32Array(pos),n:new Float32Array(n)});
  const palm=part("Arm_L",[.36,1,.02, .36,.80,.02],[0,0,1, 0,0,1]);
  const thumb=part("Finger_L0",[.363,1,.021, .41,.89,.02],[1,0,0, 1,0,0]);
  const body=part("Torso",[0,1,0],[0,0,1]);
  const before=thumb.pos.slice();
  joinNormals([palm,thumb,body],1,1);
  assert.deepEqual(before,thumb.pos);
  assert.ok(thumb.n[2]>.3 && palm.n[0]>.3);
  assert.deepEqual([...thumb.n.slice(3)],[1,0,0]);
  assert.ok(Math.abs(Math.hypot(...thumb.n.slice(0,3))-1)<1e-6);
});

test("lash occlusion is local and does not erase skin depth",()=>{
  const {localDistance}=require("../scripts/head_occlusion.cjs");
  assert.equal(localDistance(.05,.25,1),.05);
  assert.equal(localDistance(.03,.01,1),.03);
  assert.equal(localDistance(-Infinity,-Infinity,1),-Infinity);
  assert.equal(localDistance(-Infinity,.01,1),.01);
  assert.equal(localDistance(.015,.10,1),.015);
  assert.ok(Math.abs(localDistance(.015,.075,1)-.045)<1e-9);
});
