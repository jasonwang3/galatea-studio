const {test}=require("node:test"),assert=require("node:assert/strict");
test("dual quaternion respects translation, handedness and a sign-flipped pair",async()=>{
 const {blendPoint,rigidPair}=await import("../scripts/joint_paths.mjs");
 const {Vector3,Matrix4,Quaternion}=await import("three");
 const m=new Matrix4().makeRotationX(Math.PI/2).setPosition(1,2,3);
 const pair=rigidPair(m),reverse=q=>new Quaternion(-q.x,-q.y,-q.z,-q.w);
 const v=new Vector3(2,1,4);
 const p=blendPoint(v,[pair,{r:reverse(pair.r),d:reverse(pair.d)}],[.5,.5]);
 assert.ok(p.distanceTo(v.clone().applyMatrix4(m))<1e-8);
 const rot=rigidPair(new Matrix4().makeRotationY(Math.PI/2));
 assert.ok(Math.abs(blendPoint(new Vector3(1,0,0),[rot,rigidPair(new Matrix4())],[.5,.5]).length()-1)<1e-8);
});
test("path fit stays local, and vanishes when straight",async()=>{
 const {guideShift}=await import("../scripts/joint_paths.mjs");
 const m={rails:{inner:{transverse:0},outer:{transverse:2}},indent:1,pinch:.9,focus:.4,tissue:.4};
 const v={u:-.65,y:-10,adj:[],muscle:m,field:{fair:.5}};
 const view={medial:{peaks:[{u:-.53,h:9}]}},segment={rest:80,posed:62};
 const state={lengths:{inner:segment,outer:segment,calfInner:segment,calfOuter:segment}};
 guideShift([v],state,1,1,view);
 assert.ok(Number.isFinite(m.rawShift)&&m.rawShift>0);
 guideShift([v],state,0,0,view);
 assert.equal(m.rawShift,0);
});
