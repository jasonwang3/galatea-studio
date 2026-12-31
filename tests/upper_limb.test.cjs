const {test}=require("node:test");
const assert=require("node:assert/strict");

test("panel recovery acts on both bias directions, preserving neckline and raw evidence",async()=>{
  const {backFit}=await import("../scripts/underarm_fit.mjs");
  const rest=[],deformed=[];
  for(let r=0;r<39;r++)for(let j=0;j<68;j++){
    const v=r/38,theta=(j+.5)*Math.PI/34;
    const p=[.128*Math.sin(theta),1.2+.128*v,.04+.1*Math.cos(theta)];
    rest.push(...p);
    if(Math.cos(theta)<0){
      p[2]-=.013*Math.sin(Math.PI*v);
      p[2]+=.004*Math.exp(-(((v-.84+.03*Math.cos(3*theta))/.055)**2));
    }
    deformed.push(...p);
  }
  const points=Float32Array.from(deformed),original=points.slice();
  const mesh={geometry:{attributes:{position:{array:points}}},getVertexPosition:(i,v)=>v.fromArray(points,3*i)};
  const motion={bones:{Chest:{getWorldQuaternion:q=>q.identity()}}};
  const fit=backFit(motion,{mesh,rest:Float32Array.from(rest)});
  const raw=fit.measure();
  fit.fit(0,0);
  assert.deepEqual(points,original);
  fit.fit(.9,1);
  const final=fit.measure();
  for(const side of ["L","R"]){
    assert.ok(raw[side].bulgeMM>10);
    assert.ok(final[side].bulgeMM<raw[side].bulgeMM*.5);
    assert.ok(final[side].bias95<raw[side].bias95);
  }
  assert.deepEqual(points.slice(-68*3),original.slice(-68*3));
});

test("upper corrections are neutral at loop endpoints and leave finger roots in place",async()=>{
  const {armSide}=await import("../scripts/upper_limb.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  const mesh=(name,xyz)=>({name,geometry:{attributes:{position:new Float32BufferAttribute(xyz,3)}}});
  const torso=mesh("Torso",[.15,1.36,-.01,.11,1.29,-.029,.209,1.185,-.091,.367,1.021,-.16]);
  const fingers=Array.from({length:5},(_,i)=>mesh("Finger_L"+i,[.37,.965,-.16,.37,.923,-.16,.37,.884,-.16]));
  const motion={meshes:[torso,...fingers],rest:m=>m.geometry.attributes.position,
    pivots:{ShoulderL:new Vector3(.117,1.356,-.005),ElbowL:new Vector3(.206,1.198,-.071),WristL:new Vector3(.349,1.012,-.161)},bones:{}};
  for(const k in motion.pivots)motion.bones[k]={quaternion:new Quaternion().setFromAxisAngle(new Vector3(1,0,0),-.65)};
  const arm=armSide(motion,"L");
  const raw=motion.meshes.map(m=>motion.rest(m).array.slice());
  arm.apply({weight:0});
  motion.meshes.forEach((m,i)=>assert.deepEqual(motion.rest(m).array,raw[i]));
  arm.apply({weight:1});
  for(let i=0;i<4;i++)assert.notDeepEqual(motion.rest(torso).array.slice(i*3,i*3+3),raw[0].slice(i*3,i*3+3));
  for(const [i,m] of fingers.entries()){
    const p=motion.rest(m).array;
    assert.deepEqual(p.slice(0,3),raw[i+1].slice(0,3));
    assert.notEqual(p[8],raw[i+1][8]);
  }
});

test("both hands flex toward the actual palm for either thumb direction",async()=>{
  const {armSide}=await import("../scripts/upper_limb.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  const mesh=(name,xyz)=>({name,geometry:{attributes:{position:new Float32BufferAttribute(xyz,3)}}});
  for(const side of ["L","R"])for(const palm of [-1,1]){
    const sign=side==="L"?1:-1;
    const fingers=Array.from({length:5},(_,i)=>{
      const x=sign*(.37+palm*(2-i)*.013);
      return mesh("Finger_"+side+i,[x,.965,-.16,x,.923,-.16,x,.884,-.16]);
    });
    const motion={meshes:[mesh("Torso",[]),...fingers.reverse()],rest:m=>m.geometry.attributes.position,
      pivots:{},bones:{}};
    for(const [key,x,y] of [["Shoulder",.117,1.356],["Elbow",.206,1.198],["Wrist",.349,1.012]]){
      motion.pivots[key+side]=new Vector3(sign*x,y,-.16);
      motion.bones[key+side]={quaternion:new Quaternion().setFromAxisAngle(new Vector3(1,0,0),-.65)};
    }
    armSide(motion,side).apply({weight:1});
    for(const finger of fingers){
      const positions=motion.rest(finger);
      assert.equal(positions.getZ(0),Math.fround(-.16));
      assert.equal(Math.sign(positions.getZ(2)-positions.getZ(0)),palm);
    }
  }
});

test("the two finger joints curl progressively while row width, arc length and roots stay fixed",async()=>{
  const {armSide}=await import("../scripts/upper_limb.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  const mesh=(name,xyz)=>({name,geometry:{attributes:{position:new Float32BufferAttribute(xyz,3)}}});
  const fingers=Array.from({length:5},(_,digit)=>{
    const points=[],x=.34+.013*digit;
    for(let j=0;j<=20;j++)for(const z of [-.004,.004])points.push(x,.95-j*.004,z);
    return mesh("Finger_L"+digit,points);
  });
  const motion={meshes:[mesh("Torso",[]),...fingers],bones:{},rest:m=>m.geometry.attributes.position,
    pivots:{ShoulderL:new Vector3(.11,1.35,0),ElbowL:new Vector3(.19,1.17,0),WristL:new Vector3(.29,.97,0)}};
  const axis=new Vector3(1,0,0);
  for(const [joint,angle] of [["ShoulderL",-.65],["ElbowL",-.72],["WristL",.15]])
    motion.bones[joint]={quaternion:new Quaternion().setFromAxisAngle(axis,angle)};
  const original=fingers.map(finger=>motion.rest(finger).array.slice());
  const arm=armSide(motion,"L");
  arm.apply({weight:1});
  let last=0;
  for(const [digit,finger] of fingers.entries()){
    const pos=motion.rest(finger);
    assert.deepEqual(pos.array.slice(0,5*6),original[digit].slice(0,5*6));
    let length=0,prev;
    const angles=[];
    for(let j=0;j<=20;j++){
      const a=new Vector3().fromBufferAttribute(pos,j*2),b=new Vector3().fromBufferAttribute(pos,j*2+1);
      assert.ok(Math.abs(a.distanceTo(b)-.008)<1e-6);
      const center=a.lerp(b,.5);
      if(prev)length+=center.distanceTo(prev);
      if([4,12,19].includes(j))angles.push(Math.atan2(prev.z-center.z,prev.y-center.y));
      prev=center;
    }
    assert.ok(Math.abs(length-.08)<1e-6);
    if(digit){
      assert.ok(angles[1]>angles[0]+.2);
      assert.ok(angles[2]>angles[1]+.12);
      assert.ok(angles[2]>last);
      last=angles[2];
    }
  }
  const full=motion.rest(fingers[4]).getZ(40);
  fingers.forEach((m,i)=>motion.rest(m).array.set(original[i]));
  armSide(motion,"L",{fingers:-.75}).apply({weight:1});
  assert.ok(motion.rest(fingers[4]).getZ(40)>full+.003);
});

test("raising either arm supports the posterior shoulder and fades into the back",async()=>{
  const {armSide}=await import("../scripts/upper_limb.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  for(const side of ["L","R"]){
    const sign=side==="L"?1:-1;
    const position=new Float32BufferAttribute([sign*.129,1.358,-.026,sign*.05,1.36,-.03],3);
    const torso={name:"Torso",geometry:{attributes:{position}}};
    const motion={meshes:[torso],bones:{},pivots:{},rest:()=>position};
    for(const [joint,x,y] of [["Shoulder",.11,1.35],["Elbow",.19,1.17],["Wrist",.29,.97]]){
      motion.pivots[joint+side]=new Vector3(sign*x,y,0);
      motion.bones[joint+side]={quaternion:new Quaternion()};
    }
    const arm=armSide(motion,side),original=position.array.slice();
    arm.apply({weight:1});
    assert.deepEqual(position.array,original);
    motion.bones["Shoulder"+side].quaternion.setFromAxisAngle(new Vector3(1,0,0),-1.15);
    arm.apply({weight:1});
    assert.ok(sign*(position.getX(0)-original[0])>.001);
    assert.ok(position.getY(0)>original[1]+.002);
    assert.ok(position.getZ(0)<original[2]-.001);
    assert.deepEqual(position.array.slice(3),original.slice(3));
    const normal=position.getX(0);
    position.array.set(original);
    armSide(motion,side,{shoulder:.9}).apply({weight:1});
    assert.ok(sign*(position.getX(0)-normal)>.0006);
    assert.deepEqual(position.array.slice(3),original.slice(3));
  }
});

test("optional hand corrections preserve proximal rows and do not pulse with the frame weight",async()=>{
  const {armSide}=await import("../scripts/upper_limb.mjs");
  const {Quaternion,Vector3,Float32BufferAttribute}=await import("three");
  function mesh(name,xyz,index){
    const rest=new Float32BufferAttribute(xyz,3);
    return {name,rest,geometry:{attributes:{position:rest.clone()},index:{array:index}}};
  }
  const lengths=[.083,.077,.099,.095,.088];
  const fingers=lengths.map((length,digit)=>{
    const xyz=[],indices=[];
    for(let j=0;j<=20;j++)for(let r=0;r<8;r++){
      const a=r*Math.PI/4;
      xyz.push(.276+digit*.016+.004*Math.cos(a),.91-j*length/20,.004*Math.sin(a));
      if(j){
        const i=(j-1)*8+r,k=(j-1)*8+(r+1)%8;
        indices.push(i,k,k+8,i,k+8,i+8);
      }
    }
    return mesh("Finger_L"+digit,xyz,indices);
  });
  const torso=mesh("Torso",[.307,.883,.008]);
  const motion={meshes:[torso,...fingers],bones:{},rest:m=>m.rest,
    pivots:{ShoulderL:new Vector3(.11,1.35,0),ElbowL:new Vector3(.19,1.17,0),WristL:new Vector3(.29,.97,0)}};
  for(const key in motion.pivots)
    motion.bones[key]={quaternion:new Quaternion().setFromAxisAngle(new Vector3(1,0,0),-.5)};
  const run=(brush,weight,index=40,release)=>{
    for(const m of motion.meshes)m.geometry.attributes.position.copy(m.rest);
    armSide(motion,"L",brush).apply({weight,index,fps:30,release});
    const result=motion.meshes.map(m=>m.geometry.attributes.position.array.slice());
    for(let i=0;i<5;i++)assert.deepEqual(result[i+1].slice(0,24),fingers[i].rest.array.slice(0,24));
    return result;
  };
  assert.deepEqual(run({},1),run({proportion:0,settle:0,webbing:0,palmArc:0},1));
  const correction={proportion:1,settle:.3,webbing:.7,fingers:.5};
  const relaxed=run(correction,0),posed=run(correction,1);
  assert.deepEqual(run({...correction,proportion:1.5},0),relaxed);
  assert.deepEqual(run({...correction,proportion:1.5},1),posed);
  assert.ok(Math.abs(relaxed[2][1]-relaxed[2].at(-2)-lengths[1]*1.13)<1e-6);
  assert.ok(Math.abs(relaxed[5][1]-relaxed[5].at(-2)-lengths[4]*.86)<1e-6);
  for(const i of [0,2,3])assert.deepEqual(relaxed[i+1],fingers[i].rest.array);
  assert.ok(posed[0][1]<run({...correction,webbing:0},1)[0][1]-.0005);
  assert.notDeepEqual(posed[4],run({...correction,settle:0},1)[4]);
  const deeper={...correction,settle:1.5,webbing:1.5};
  const peak=run(deeper,1),enter=run(deeper,1,21),leave=run(deeper,1,61);
  assert.deepEqual(run(deeper,0,0),run(deeper,0,90));
  assert.deepEqual(run({...deeper,proportion:0},0),run({},0));
  const arched=run({...deeper,palmArc:1},1);
  assert.deepEqual(arched.slice(1),peak.slice(1));
  assert.ok(arched[0][2]<peak[0][2]-.002);
  assert.ok(arched[0][1]>peak[0][1]+.001);
  assert.deepEqual(arched,run({...deeper,palmArc:1.5},1));
  assert.deepEqual(arched,run({...deeper,palmArc:1,fanGrip:0},1));
  const supported={...deeper,palmArc:1,fanGrip:1};
  const fan=run(supported,1);
  assert.deepEqual(fan,run({...supported,fanGrip:1.5},1));
  assert.deepEqual(fan[1],arched[1]);
  assert.notDeepEqual(fan[5],arched[5]);
  assert.deepEqual(run(supported,0,0),run(supported,0,90));
  assert.deepEqual(run({...supported,looseFist:0},1),fan);
  const curled=run({...supported,looseFist:1},1);
  assert.deepEqual(curled[0],fan[0]);
  assert.deepEqual(curled[1],fan[1]);
  assert.deepEqual(run({...supported,looseFist:1.5},1),curled);
  const tucked={...supported,looseFist:1,pinkyTuck:1};
  assert.deepEqual(run({...tucked,pinkyTuck:0},1),curled);
  assert.deepEqual(run({...supported,pinkyTuck:1},1),fan);
  const together=run(tucked,1);
  assert.deepEqual(together.slice(0,4),curled.slice(0,4));
  for(const i of [4,5]){
    assert.deepEqual(together[i].slice(0,24),curled[i].slice(0,24));
    assert.notDeepEqual(together[i],curled[i]);
  }
  assert.deepEqual(run(tucked,0,0),run(tucked,0,90));
  const staggered={...tucked,fingerLag:1};
  assert.deepEqual(run({...tucked,fingerLag:0},1),together);
  assert.deepEqual(run(staggered,0,0),run(staggered,0,90));
  for(const index of [21,40,61]){
    const squat=run(staggered,1,index),lift=run(staggered,1,index,1);
    assert.deepEqual(squat.slice(0,2),lift.slice(0,2));
    assert.deepEqual(squat.slice(0,2),run(tucked,1,index).slice(0,2));
    for(const digit of [3,4])assert.ok(lift[digit].at(-1)>squat[digit].at(-1)+.004);
  }
  // The proximal, middle, and distal sections turn progressively into the palm.
  const center=row=>{
    const pos=new Vector3();
    for(let j=0;j<8;j++)pos.add(new Vector3().fromArray(curled[3],row*24+3*j));
    return pos.divideScalar(8);
  };
  const angles=[7,13,19].map(row=>{
    const d=center(row).sub(center(row-2));
    return Math.atan2(-d.z,-d.y);
  });
  assert.ok(angles[0]>.1&&angles[1]>angles[0]+.35&&angles[2]>angles[1]+.35);
  assert.ok(center(20).z<-.035);
  // Centerline arc length includes the little finger's turn into the palm.
  const arc=v=>{
    let length=0,prev;
    for(let i=0;i<v.length;i+=24){
      const center=new Vector3();
      for(let k=i;k<i+24;k+=3)center.add(new Vector3().fromArray(v,k));
      center.divideScalar(8);
      if(prev)length+=center.distanceTo(prev);
      prev=center;
    }
    return length;
  };
  assert.ok(Math.abs(arc(run(deeper,0)[5])-lengths[4]*.86)<.0003);
  assert.ok(arc(peak[5])<lengths[4]*.88);
  assert.ok(arc(peak[5])>lengths[4]*.84);
  assert.ok(Math.abs(arc(fan[5])-lengths[4]*.86)<.001);
  assert.ok(enter[4].at(-1)>peak[4].at(-1)+.003);
  assert.ok(enter[5].at(-1)>leave[5].at(-1)+.003);
  const distance=(v,i,j)=>new Vector3().fromArray(v,3*i).distanceTo(new Vector3().fromArray(v,3*j));
  for(const i of [1,4]){
    const finger=fingers[i],index=finger.geometry.index.array;
    for(let k=0;k<index.length;k+=6)for(const [a,b] of [[0,1],[1,2],[2,5],[5,0]]){
      const edge=v=>distance(v,index[k+a],index[k+b]);
      for(const frame of [posed,peak,enter,leave,fan,curled])
        assert.ok(Math.abs(edge(frame[i+1])/edge(finger.rest.array)-1)<.18);
    }
  }
});
