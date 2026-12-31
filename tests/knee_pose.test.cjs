const {test}=require("node:test");
const assert=require("node:assert/strict");

test("posterior incidence flags holes, flipped facets and invalid weights",async()=>{
  const {kneeTopology}=await import("../scripts/knee_topology.mjs");
  const {BufferGeometry,Float32BufferAttribute}=await import("three");
  const geometry=new BufferGeometry(), mesh={geometry,skeleton:{bones:[{}]}};
  const rest=new Float32BufferAttribute([-.01,0,-.01,.01,0,-.01,0,.01,-.01,0,0,-.02],3);
  const weights=new Float32BufferAttribute(Array(4).fill([1,0,0,0]).flat(),4);
  geometry.setAttribute("skinIndex",new Float32BufferAttribute(new Float32Array(16),4));
  geometry.setAttribute("skinWeight",weights);
  const audit=index=>{
    geometry.setIndex(index);
    return kneeTopology(mesh,rest,{y:0,z:0});
  };
  const faces=[0,1,2,0,2,3,0,3,1,1,3,2];
  const ok=audit(faces);
  assert.equal(ok.audit.pass,true);
  assert.deepEqual(ok.sample(i=>[rest.getX(i),rest.getY(i),rest.getZ(i)]),[1,1,1,1,1]);
  assert.equal(audit(faces.slice(3)).audit.boundary,3);
  assert.equal(audit([2,1,0,...faces.slice(3)]).audit.inconsistent,3);
  assert.equal(audit([...faces,0,1,2]).audit.duplicates,1);
  weights.setX(0,.4);
  assert.equal(audit(faces).audit.badWeights,1);
});

test("the central bed and lateral insertion can move independently",async()=>{
  const {poseField}=await import("../scripts/knee_pose.mjs");
  const p={poseSpan:1,poseTilt:.6,poseOuter:0,poseInner:0,poseThigh:0,
    poseCalf:0,poseBed:0,poseGlide:0};
  assert.deepEqual(poseField(0,8,{...p,poseBed:2}).map(x=>x||0),[0,0,2]);
  const lift=u=>poseField(u,30,{...p,poseOuter:3});
  assert.ok(lift(.67)[2]<-2);
  assert.ok(Math.abs(lift(-.67)[2])<.001);
});
