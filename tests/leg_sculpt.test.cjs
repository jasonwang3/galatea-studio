const {test}=require("node:test");
const assert=require("node:assert/strict");

async function ankle(side,brush={},weight=1){
  const {lowerLimb}=await import("../scripts/lower_limb.mjs");
  const {Float32BufferAttribute}=await import("three");
  const s=side==="L"?1:-1,shin=.46,base=.124;
  const points=[
    [.068,-.006,-.018],[.068,.046,-.018],[-.062,.029,.008],[-.062,-.022,.008],
    [.008,.104,-.080],[.008,-.061,-.09],[.008,.34,-.106],[.008,-.25,-.108],
    [0,0,.075],[.032,.104,-.08],[0,1.32,.11],[0,1.26,-.11],[0,1.57,.11],
  ];
  const rest=new Float32BufferAttribute(points.flatMap(([x,y,z])=>[x*shin*s,base+y*shin,z*shin]),3);
  const position=rest.clone(),leg={name:"Leg_"+side,geometry:{attributes:{position}}};
  const neutral={quaternion:{w:1}};
  const motion={meshes:[leg],rest:()=>rest,bones:{["Ankle"+side]:neutral,["Hip"+side]:neutral},
    pivots:{["Hip"+side]:{x:0,y:base+shin+.39,z:0},["Knee"+side]:{x:0,y:base+shin,z:0},
      ["Ankle"+side]:{x:0,y:base,z:0}}};
  lowerLimb(motion,side,"LR",brush)({weight},{calf:{active:0}});
  return points.map((_,i)=>[
    s*(position.getX(i)-rest.getX(i)),position.getY(i)-rest.getY(i),position.getZ(i)-rest.getZ(i),
  ]);
}

test("both malleoli retain unequal heights on a planted foot and fade at rest",async()=>{
  const left=await ankle("L"),right=await ankle("R");
  assert.deepEqual(left,right.map(([x,y,z])=>[x||0,y,z]));
  assert.ok(left[0][0]>left[1][0] && left[0][0]>.002);
  assert.ok(left[2][0]<left[3][0] && left[2][0]<-.002);
  assert.ok((await ankle("L",{ankle:.5}))[0][0]>left[0][0]);
  assert.ok((await ankle("L",{},0)).flat().every(x=>x===0));
});

test("the Achilles narrows above a rounded heel without moving the sole or instep",async()=>{
  const field=await ankle("L");
  assert.ok(field[4][2]>.001 && field[5][2]<0 && field[4][2]>field[6][2]);
  assert.ok(field[9][2]>field[4][2]);
  assert.ok((await ankle("L",{achilles:.5}))[4][2]>field[4][2]);
  const stronger=await ankle("L",{achilles:.4});
  assert.ok(stronger[5][2]-field[5][2]>.003);
  assert.deepEqual(stronger[7],field[7]);
  assert.deepEqual(field[7],[0,0,0]);
  assert.deepEqual(field[8],[0,0,0]);
});

test("the supporting thigh responds at zero knee flexion and leaves the cuff alone",async()=>{
  const neutral=await ankle("R"),stronger=await ankle("R",{thigh:.3});
  assert.deepEqual(await ankle("R",{thigh:0,achilles:0}),neutral);
  assert.ok(stronger[10][2]>neutral[10][2]+.002);
  assert.ok(stronger[11][2]<neutral[11][2]-.001);
  assert.deepEqual(stronger[12],neutral[12]);
});

test("the posterior knee transfers the crease obliquely and keeps the anterior skin fixed",async()=>{
  const {fineSculpt}=await import("../scripts/fine_sculpt.mjs");
  const motion={pivots:{},bones:{}},parts={},forces={bflh:0,bfsh:0,semiten:0,semimem:0,gaslat:0,gasmed:0};
  for(const side of ["L","R"]){
    const s=side==="L"?1:-1;
    motion.pivots["Hip"+side]={y:.39};
    motion.pivots["Knee"+side]={x:0,y:0,z:0};
    motion.bones["Knee"+side]={quaternion:{w:Math.cos(.67)}};
    const rest=Float32Array.of(0,0,-.05,.021*s,.01,-.05,-.021*s,.01,-.05,0,0,.05);
    parts["Leg_"+side]={rest,mesh:{geometry:{attributes:{position:{array:rest.slice()}}}}};
  }
  const brush={groove:.7,tendon:.65,fan:.45};
  function sample(hollow){
    for(const {rest,mesh} of Object.values(parts))mesh.geometry.attributes.position.array.set(rest);
    const solve=fineSculpt(motion,parts,{...brush,hollow});
    solve({weight:1},{L:{forces},R:{forces}});
    return parts.Leg_L.mesh.geometry.attributes.position.array.slice();
  }
  const base=sample();
  assert.deepEqual(sample(0),base);
  const tilted=sample(.75);
  assert.ok(tilted[4]<base[4]-.001 && tilted[7]>base[7]+.001);
  assert.deepEqual(tilted.slice(9),base.slice(9));
  sample();
  for(const {rest,mesh} of Object.values(parts)){
    const p=mesh.geometry.attributes.position.array;
    assert.ok(p[2]<rest[2]);
    assert.ok(p[5]<p[8]);
    assert.deepEqual(p.slice(9),rest.slice(9));
  }
});

test("the strong knee stroke disperses closely spaced ripples and preserves the resting mesh",async()=>{
  const {fineSculpt}=await import("../scripts/fine_sculpt.mjs");
  const motion={pivots:{HipL:{y:.39},KneeL:{x:0,y:0,z:0}},bones:{KneeL:{quaternion:{w:Math.cos(.67)}}}};
  const points=[];
  for(let x=-9;x<=9;x++)for(let y=-12;y<=12;y++)points.push(.004*x,.005*y,-.05+.0001*x*x+.001*y);
  const rest=Float32Array.from(points),pos=rest.slice();
  const parts={Leg_L:{rest,mesh:{geometry:{attributes:{position:{array:pos}}}}}};
  const forces={bflh:0,bfsh:0,semiten:0,semimem:0,gaslat:0,gasmed:0};
  function sample(label,brush,ripple=0,weight=1){
    pos.set(rest);
    for(let i=0;i<pos.length;i+=3)pos[i+2]+=ripple*Math.cos(pos[i+1]/.0028);
    fineSculpt(motion,parts,brush,label)({weight},{L:{forces}});
    return pos.slice();
  }
  const center=3*(9*25+12)+2;
  for(const [label,base,strong] of [
    ["抬膝",{hollow:1.1,compression:1,slip:.8},{hollow:1.5}],
    ["半蹲",{hollow:.45,compression:.9,slip:1.15},{hollow:1}],
  ]){
    const before=sample(label,base),after=sample(label,strong);
    const ripple=sample(label,strong,.0015);
    assert.deepEqual(before,sample(label,{hollow:base.hollow}));
    assert.deepEqual(before,sample(label,{...base,foldSpread:0}));
    const spread=sample(label,{...base,foldSpread:1});
    assert.deepEqual(spread,sample(label,{...base,foldSpread:1.5}));
    assert.deepEqual(spread,sample(label,{...base,foldSpread:1,tendonArc:0}));
    const arc=sample(label,{...base,foldSpread:1,tendonArc:1});
    assert.deepEqual(arc,sample(label,{...base,foldSpread:1,tendonArc:1.5}));
    assert.ok(arc.some((v,i)=>i%3===0&&Math.abs(v-spread[i])>.0008));
    assert.ok(arc.every((v,i)=>Math.abs(v-spread[i])<.0035));
    assert.deepEqual(sample(label,{tendonArc:1},0,0),rest);
    assert.deepEqual(arc,sample(label,{...base,foldSpread:1,tendonArc:1,flexContour:0}));
    const contour=sample(label,{...base,flexContour:1});
    assert.deepEqual(contour,sample(label,{...base,foldSpread:1,tendonArc:1,flexContour:1}));
    assert.deepEqual(sample(label,{flexContour:1},0,0),rest);
    const left=center-7*25*3-1,right=center+7*25*3-1;
    assert.ok(contour[left]<spread[left]-.001&&contour[right]>spread[right]+.001);
    assert.ok(contour.some((v,i)=>i%3===0&&Math.abs(v-spread[i])>.002));
    assert.ok(spread[center]<after[center]-.001);
    assert.ok(spread.some((v,i)=>i%3===0&&Math.abs(v-rest[i])>.0008));
    assert.deepEqual(sample(label,strong,0,0),rest);
    assert.ok(Math.abs(sample(label,base,.0015)[center]-before[center])>.0014);
    assert.ok(Math.abs(ripple[center]-after[center])<.0002);
    assert.ok(after.every((v,i)=>Number.isFinite(v)&&(i%3!==0||v===rest[i])));
  }
  assert.notDeepEqual(sample("抬膝",{hollow:1}),sample("半蹲",{hollow:1}));
});

test("posed knee smoothing removes a pinched point without moving the front or resting skin",async()=>{
  const {kneeSurface}=await import("../scripts/knee_surface.mjs");
  const {Float32BufferAttribute,Quaternion,Vector3}=await import("three");
  const xyz=[];
  for(let i=-5;i<=5;i++)for(let j=-5;j<=5;j++)xyz.push(.005*i,.005*j,-.05);
  const center=(xyz.length/3-1)/2,front=xyz.length/3;
  xyz.push(0,0,.05);
  const position=new Float32BufferAttribute(xyz,3),rest=position.array.slice();
  const mesh={geometry:{attributes:{position}},getVertexPosition:(i,v)=>v.fromBufferAttribute(position,i)};
  const q=new Quaternion().setFromAxisAngle(new Vector3(1,0,0),1.4);
  const motion={pivots:{KneeL:{x:0,y:0,z:0},HipL:{y:.39}},bones:{
    KneeL:{quaternion:q,getWorldPosition:o=>o.set(0,0,0)},
    HipL:{getWorldQuaternion:o=>o.identity().slerp(q,.5).invert()}}};
  assert.equal(kneeSurface(motion,{mesh,rest},"L",0),null);
  const solve=kneeSurface(motion,{mesh,rest},"L",1);
  position.setZ(center,-.047);
  const initial=position.array.slice();
  solve({weight:0});
  assert.deepEqual(position.array,initial);
  solve({weight:1});
  assert.ok(Math.abs(position.getZ(center)+.05)<.0004);
  assert.equal(position.getZ(front),initial[3*front+2]);
  assert.deepEqual(Array.from(rest),Array.from(Float32Array.from(xyz)));
});

test("flexed posterior profile connects the calf and hamstrings across the midline",async()=>{
  const {kneeSurface}=await import("../scripts/knee_surface.mjs");
  const {Float32BufferAttribute,Quaternion,Vector3}=await import("three");
  const xyz=[];
  for(let i=-6;i<=6;i++)for(let j=-18;j<=18;j++)xyz.push(.005*i,.005*j,-.05);
  const position=new Float32BufferAttribute(xyz,3),rest=position.array.slice();
  const mesh={geometry:{attributes:{position}},getVertexPosition:(i,v)=>v.fromBufferAttribute(position,i)};
  const q=new Quaternion().setFromAxisAngle(new Vector3(1,0,0),1.5);
  const motion={pivots:{KneeL:{x:0,y:0,z:0},HipL:{y:.39}},bones:{
    KneeL:{quaternion:q,getWorldPosition:o=>o.set(0,0,0)},
    HipL:{getWorldQuaternion:o=>o.identity().slerp(q,.5).invert()}}};
  const solve=kneeSurface(motion,{mesh,rest},"L",.85,true,.8);
  solve({weight:0});
  assert.deepEqual(position.array,rest);
  solve({weight:1});
  const change=(j,i=0)=>position.getZ((i+6)*37+18+j)+.05;
  assert.ok(change(-9)<-.002 && change(7)<-.0015 && change(0)>0);
  assert.ok(Math.abs(change(18))<1e-7);
  assert.ok(change(-10,4)<change(-10,-4));
  assert.ok(position.array.every((x,i)=>Math.abs(x-rest[i])<.006));
});

test("posterior tangent fitting follows flexion, with bounded corrections and a fixed front",async()=>{
  const {kneeArc}=await import("../scripts/knee_surface.mjs");
  const {Float32BufferAttribute,Quaternion,Vector3}=await import("three");
  const xyz=[];
  for(let i=-10;i<=10;i++)for(let j=-12;j<=12;j++)xyz.push(.059*Math.sin(i*.16),.009*j,-.059*Math.cos(i*.16));
  const front=xyz.length/3;
  xyz.push(0,0,.05);
  const position=new Float32BufferAttribute(xyz,3),rest=position.array.slice();
  const mesh={geometry:{attributes:{position}},getVertexPosition:(i,v)=>v.fromBufferAttribute(position,i)};
  const q=new Quaternion().setFromAxisAngle(new Vector3(1,0,0),1.4);
  const motion={pivots:{KneeL:{x:0,y:0,z:0},HipL:{y:.39}},bones:{
    KneeL:{quaternion:q,getWorldPosition:o=>o.set(0,0,0)},
    HipL:{getWorldQuaternion:o=>o.identity().slerp(q,.5).invert()}}};
  assert.equal(kneeArc(motion,{mesh,rest},"L"),null);
  const solve=kneeArc(motion,{mesh,rest},"L",.5);
  solve({weight:0});
  assert.deepEqual(position.array,rest);
  solve({weight:1});
  assert.equal(position.getZ(front),rest[front*3+2]);
  assert.ok(position.array.every((v,i)=>Math.abs(v-rest[i])<.00276));
  assert.ok(position.array.some((v,i)=>Math.abs(v-rest[i])>.001));
  assert.equal(position.getY(202),rest[607]);
});

test("posed normal correction matches the actual deformed triangle and leaves remote skin alone",async()=>{
  const {surfaceNormals}=await import("../scripts/posed_normals.mjs");
  const {SkinnedMesh,Skeleton,Bone,BufferGeometry,Float32BufferAttribute,Uint16BufferAttribute,Vector3}=await import("three");
  const g=new BufferGeometry();
  const pos=new Float32BufferAttribute([0,0,0,.08,0,0,0,.072,0,0,.30,0],3);
  g.setAttribute("position",pos);
  g.setAttribute("skinIndex",new Uint16BufferAttribute([0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,0],4));
  g.setAttribute("skinWeight",new Float32BufferAttribute([1,0,0,0,.65,.35,0,0,.12,.88,0,0,1,0,0,0],4));
  g.setIndex([0,1,2,2,1,3]);g.computeVertexNormals();
  const mesh=new SkinnedMesh(g),hip=new Bone(),leg=new Bone();
  hip.add(leg);mesh.add(hip);mesh.bind(new Skeleton([hip,leg]));
  leg.rotation.x=1.25;leg.position.z=.027;mesh.updateMatrixWorld(true);
  const normal=g.attributes.normal,old=normal.array.slice(),rest=pos.array.slice();
  surfaceNormals(mesh,rest,0,1)();
  const p=[0,1,2].map(i=>mesh.getVertexPosition(i,new Vector3()));
  const n=new Vector3().fromBufferAttribute(normal,0);
  assert.ok(n.dot(p[1].sub(p[0]).cross(p[2].sub(p[0])).normalize())>.99999);
  assert.deepEqual(pos.array,rest);
  assert.deepEqual(normal.array.slice(9),old.slice(9));
});

test("posed strip fairing softens a local crease without touching the opposite surface",async()=>{
  const {kneeFair}=await import("../scripts/knee_fair.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  const xyz=[],index=[];
  for(let y=0;y<15;y++)for(let x=0;x<15;x++){
    const i=y*15+x;
    xyz.push((x-7)*.004,(y-7)*.004,-.052);
    if(y*x)index.push(i-16,i-15,i,i-16,i,i-1);
  }
  const center=112,front=xyz.length/3;
  xyz.push(0,0,.055);
  const position=new Float32BufferAttribute(xyz,3),rest=position.array.slice();
  position.setZ(center,-.048);
  const initial=position.array.slice();
  const mesh={geometry:{index:{array:index},attributes:{position}},getVertexPosition:(i,v)=>v.fromBufferAttribute(position,i)};
  const q=new Quaternion();
  const motion={pivots:{KneeL:{x:0,y:0,z:0},HipL:{y:.39}},bones:{KneeL:{quaternion:q}}};
  assert.equal(kneeFair(motion,{mesh,rest},"L"),null);
  const solve=kneeFair(motion,{mesh,rest},"L",1);
  solve({weight:1});
  assert.deepEqual(position.array,initial);
  q.setFromAxisAngle(new Vector3(1,0,0),1.4);
  solve({weight:1});
  assert.ok(position.getZ(center)<-.049);
  assert.equal(position.getZ(front),rest[front*3+2]);
  assert.ok(position.array.every((x,i)=>Math.abs(x-initial[i])<.009));
});

test("posterior insertions mirror, distinguish tendons and preserve extension and patella",async()=>{
  const {kneeFair}=await import("../scripts/knee_fair.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  function pose(side,profile,angle){
    const sign=side==="L"?1:-1;
    const positions=[],index=[];
    for(let j=0;j<=30;j++)for(let i=0;i<=40;i++){
      const u=(i-20)*.11,n=j*41+i;
      positions.push(sign*.046*Math.sin(u),(j-15)*.005,-.046*Math.cos(u));
      if(i*j)index.push(n-42,n-41,n,n-42,n,n-1);
    }
    positions.push(0,.01,.05);
    const position=new Float32BufferAttribute(positions,3),rest=position.array.slice();
    const mesh={geometry:{index:{array:index},attributes:{position}},getVertexPosition:(i,v)=>v.fromBufferAttribute(position,i)};
    const knee=new Quaternion().setFromAxisAngle(new Vector3(1,0,0),angle);
    const motion={pivots:{["Knee"+side]:{x:0,y:0,z:0},["Hip"+side]:{y:.39}},
      bones:{["Knee"+side]:{quaternion:knee},["Hip"+side]:{getWorldQuaternion:q=>q.identity()}}};
    const settings={kneeSling:1,tendonSweep:1,foldGlide:.67,calfLift:.67,cordLift:.67,pitDepth:.67,
      fibreProfile:Number(profile>0&&profile<4),spreadTissue:Number(profile===2||profile===3),
      archSupport:Number(profile===3),deltaFair:Number(profile>=4),splitCords:Number(profile===5),foldContact:Number(profile>=6)*.46,guidedCords:Number(profile>=7)*.5,
      ...profile===13?{hingeScale:1,hingeDepth:.47,hingeCord:.46,hingeFill:.46,hingeCalf:.59,hingeTilt:.145,hingeReach:.36,hingeSlide:.52}:{},
      ...profile===12?{railScale:1,rail0U:.91,rail0V:.38,rail0Depth:.88,rail0Y:.1,rail0Glide:-.25,rail0Span:.75,rail0Width:.45}:{},
      ...profile===11?{crestHeight:.7,headHeight:.58,crestBalance:.88}:{},
      ...profile>=10?{longJoin:1,medialCord:.45,cordGap:.52}:{},
      ...profile===9?{ringShear:1,ringTurn:.8,cordGap:.5}:{},
      ...profile===8?{pinchPad:.5,pitInset:.5,tendonStagger:.5,calfJoin:.5}:{}};
    const solve=kneeFair(motion,{mesh,rest},side,0,settings);
    solve({weight:0});
    assert.deepEqual(position.array,rest);
    solve({weight:1});
    const delta=Array.from(position.array,(v,j)=>(v-rest[j])*(j%3?1:sign));
    assert.ok(delta.slice(-3).every(x=>x===0));
    assert.ok(delta.every(x=>Number.isFinite(x)&&Math.abs(x)<.02));
    return delta;
  }
  for(const profile of [0,1,2,3,4,5,6,7,8,9,10,11,12,13]){
    assert.ok(pose("L",profile,0).every(x=>!x));
    const left=pose("L",profile,1.45),right=pose("R",profile,1.45);
    assert.ok(left.every((v,i)=>Math.abs(v-right[i])<.00001));
    const width=i=>left[(15*41+i)*3];
    // The new split crest follows the posterior lobe at 0.57 rad.
    // Check both that crest and its offset shoulder on the toy grid.
    if(profile===11){
      assert.ok(Math.abs(width(15)+width(25))>.0001);
      assert.ok(Math.abs(width(14)+width(26))>.0001);
    }else assert.ok(Math.abs(width(10)+width(30))>.0001);
  }
  assert.notDeepEqual(pose("L",0,1.45),pose("L",1,1.45));
  const hinge=pose("L",13,1.45),surface=pose("L",10,1.45);
  const middle=(17*41+20)*3,lower=(3*41+20)*3;
  const inFoldPlane=i=>new Vector3().fromArray(hinge,i)
    .sub(new Vector3().fromArray(surface,i)).applyAxisAngle(new Vector3(1,0,0),-1.45/2);
  assert.ok(inFoldPlane(middle).z>.001);
  assert.ok(inFoldPlane(lower).y<-.001);
  assert.deepEqual(pose("L",13,.19),pose("L",10,.19));
  const shifted=pose("L",12,1.32),parent=pose("L",10,1.32);
  assert.ok(shifted[(15*41+26)*3+2]<parent[(15*41+26)*3+2]-.001);
  assert.ok(shifted[(15*41+26)*3+1]<parent[(15*41+26)*3+1]-.0002);
  assert.ok(Math.abs(shifted[(15*41+14)*3+2]-parent[(15*41+14)*3+2])<.00005);
  assert.notDeepEqual(pose("L",11,.86),pose("L",10,.86));
  assert.notDeepEqual(pose("L",10,.86),pose("L",9,.86));
  assert.ok(pose("L",9,.3).some(x=>Math.abs(x)>.0001));
  assert.ok(pose("L",7,.3).every(x=>!x));
  const fit=pose("L",7,1.45),detail=pose("L",8,1.45);
  assert.ok(detail[(16*41+20)*3+2]>fit[(16*41+20)*3+2]+.0004);
  assert.ok(detail[(17*41+25)*3]>fit[(17*41+25)*3]);
});
