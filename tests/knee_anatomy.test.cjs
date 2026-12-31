const test=require("node:test");
const assert=require("node:assert/strict");
const solver=import("../scripts/knee_anatomy.mjs");
test("posterior field clamps the edge and stops above calf",async()=>{
  const {kneeEnvelope}=await solver;
  for(const [u,y] of [[-1.4,12],[1.5,60],[.1,-67],[.5,74],[Math.PI,0]])
    assert.equal(kneeEnvelope(u,y,66),0);
  assert.equal(kneeEnvelope(0,0,66),1);
  assert.ok(kneeEnvelope(0,73.99,66)<1e-6);
});
test("cubic inverse fit reduces residual and handles zero motion",async()=>{
  const {stencil,kneeEnvelope,fitSurface}=await solver;
  const rows=[];
  for(let y=-69;y<74;y+=3)for(let u=-1.39;u<1.4;u+=.09){
    const m=kneeEnvelope(u,y,70);
    const basis=stencil(u,y,m);
    assert.ok(Math.abs(basis.weights.reduce((a,b)=>a+b,0)-m)<1e-10);
    rows.push({...basis,start:{x:.2,y:.5},target:{x:.2+.003*m*Math.sin(2*u),y:.5},p:{}});
  }
  fitSurface(rows,"x");fitSurface(rows,"y");
  const cost=key=>rows.reduce((s,v)=>s+(v.target.x-v[key].x)**2,0);
  assert.ok(cost("p")<.005*cost("start"));
  assert.ok(rows.every(v=>v.p.y===.5));
});
test("separate tendon paths and contact-only tangential travel",async()=>{
  const {anatomicalTarget}=await solver;
  const controls={fitWidth:1,fitOffset:11,fitOuter:3.5,fitInner:2.9,fitCalf:2.55,fitSlide:4.5,fitBed:1.45};
  const point=(u,y,f=1)=>anatomicalTarget(u,y,controls,f);
  assert.ok(point(0,10).z>0);
  assert.ok(point(.63,32).z<point(.63,2).z);
  assert.ok(point(-.62,5).z<point(-.62,37).z);
  assert.ok(point(.6,0).y*point(-.6,0).y<0);
  assert.equal(point(.6,0,0).y,0);
});
test("oblique local regression reproduces planar data on uneven rings",async()=>{
  const {sheetWeights}=await solver;
  const rows=[];
  for(let i=-4;i<=5;i++)for(let j=-5;j<=4;j++)rows.push({u:.07*i,y:3*j+.4*i});
  const plane=v=>.6*v.u-.04*v.y+1.5;
  for(const v of [rows[0],rows[33],rows[84]]){
    const value=sheetWeights(v,rows,16).reduce((s,{n,w})=>s+w*plane(n),0);
    assert.ok(Math.abs(plane(v)-value)<1e-10);
  }
});
test("posterior replay uses actual fan normals only within the fitted strip",async()=>{
  const {surfaceNormals}=await import("../scripts/posed_normals.mjs");
  const {SkinnedMesh,Skeleton,Bone,BufferGeometry,Float32BufferAttribute,Uint16BufferAttribute,Vector3}=await import("three");
  const g=new BufferGeometry();
  g.setAttribute("position",new Float32BufferAttribute([0,0,-.05,.06,0,.03,0,.09,-.05,0,-.08,-.04],3));
  g.setAttribute("skinIndex",new Uint16BufferAttribute([0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0],4));
  g.setAttribute("skinWeight",new Float32BufferAttribute([1,0,0,0,.65,.35,0,0,.12,.88,0,0,1,0,0,0],4));
  g.setIndex([0,1,2,2,1,3]);g.computeVertexNormals();
  const mesh=new SkinnedMesh(g),hip=new Bone(),leg=new Bone();
  hip.add(leg);mesh.add(hip);mesh.bind(new Skeleton([hip,leg]));
  leg.rotation.x=1.25;leg.position.z=.027;mesh.updateMatrixWorld(true);
  const normal=g.attributes.normal,old=normal.array.slice(),rest=g.attributes.position.array.slice();
  surfaceNormals(mesh,rest,0,1,new Vector3(),68)();
  const p=[0,1,2].map(i=>mesh.getVertexPosition(i,new Vector3()));
  const actual=p[1].sub(p[0]).cross(p[2].sub(p[0])).normalize();
  assert.ok(new Vector3().fromBufferAttribute(normal,0).dot(actual)>.99999);
  assert.deepEqual(g.attributes.position.array,rest);
  assert.deepEqual(normal.array.slice(3),old.slice(3));
});
test("curvature projection relaxes pinches but holds the patch boundary",async()=>{
  const {limitCreases}=await solver;
  const {Vector3}=await import("three");
  const adj=[[.003,0],[-.003,0],[0,.003],[0,-.003]].map(([x,y])=>({p:new Vector3(x,y,0)}));
  const pin={p:new Vector3(0,0,.001),mask:1,adj},rim={p:pin.p.clone(),mask:0,adj};
  limitCreases([pin,rim],1,1);
  assert.ok(pin.p.z>0&&pin.p.z<.0005);
  assert.equal(rim.p.z,.001);
  const start=pin.p.clone();
  limitCreases([pin],0,1);
  assert.deepEqual(pin.p,start);
});
