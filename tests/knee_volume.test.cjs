const test=require("node:test"),assert=require("node:assert/strict");
const solver=import("../scripts/knee_volume.mjs");
test("volume transfer is translation invariant for a locked boundary",async()=>{
  const {volumeDifference}=await solver,{Vector3}=await import("three");
  const center=new Vector3(.2,.3,.7);
  const node=(x,y,z)=>({ref:center.clone().add(new Vector3(x,y,0).multiplyScalar(.001)),
    next:center.clone().add(new Vector3(x,y,z).multiplyScalar(.001))});
  const a=node(0,0,0),b=node(3,0,0),c=node(0,2,0),p=node(1,.8,1);
  const faces=[[a,b,p],[b,c,p],[c,a,p]];
  for(const origin of [center,new Vector3()]){
    assert.ok(Math.abs(volumeDifference(faces,"next",origin)-1)<1e-6);
    assert.equal(volumeDifference(faces,"ref",origin),0);
  }
});
test("compressive response vanishes in extension and has bounded expansion",async()=>{
  const {pressure,pathCenter}=await solver;
  assert.equal(pressure(12,13),0);
  assert.ok(pressure(12,9)>pressure(12,10));
  assert.ok(pressure(12,1)<.25);
  assert.throws(()=>pressure(0,0));
  const path=[{h:18,u:.6},{h:-35,u:.83}];
  assert.ok(pathCenter(path,20)<pathCenter(path,-30));
  assert.throws(()=>pathCenter([],12));
});
test("sample the same material span despite irregular ring spacing and compression",async()=>{
  const {sampleAt}=await solver,{Vector3}=await import("three");
  const ring=y=>({y,rest:new Vector3(0,y,0),posed:new Vector3(y*.25,y*.5,3)});
  const p=new Vector3();
  for(const [a,b] of [[10,13],[12,15],[15,11],[12,12]]){
    assert.deepEqual(sampleAt(ring(a),ring(b),12,"posed",p).toArray(),[3,6,3]);
    assert.equal(sampleAt(ring(a),ring(b),12,"rest",p).y,12);
  }
});
test("localized image defects cannot disappear into large flat regions",async()=>{
  const {upperMean}=await import("../scripts/knee_appearance.mjs");
  assert.equal(upperMean([],0.05),null);
  assert.equal(upperMean([10,6,...Array(38).fill(0)],.05),8);
});
test("lock only the triangle fan bordering protected vertices, independent of face order",async()=>{
  const {interior}=await import("../scripts/repair_probe.mjs");
  for(const faces of [[1,2,3,2,3,4],[2,3,4,1,2,3]]){
    assert.deepEqual([...interior([1,2,3],faces)],[1]);
  }
});
