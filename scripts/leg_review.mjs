import {outline,hemGap} from "./profile_review.mjs";
// Fixed material patches read back from the quantized mesh. Rotate out limb
// motion before measuring the surface. No actuator inputs enter the reviewer.
import {Vector3,Quaternion} from "three";
const vec=()=>new Vector3();
const mean=arr=>arr.reduce((a,b)=>a+b,0)/arr.length;
const relief=([a,b,c])=>b-(a+c)*.5;
const round=x=>Math.round(x*1000)/1000;
const mm=x=>round(1000*x);

function sample(mesh,rest,score){
  const ids=[];
  for(let i=0;i<rest.count;i++){
    const d=score(rest.getX(i),rest.getY(i),rest.getZ(i));
    if(d<1)ids.push({i,d});
  }
  ids.sort((a,b)=>a.d-b.d);
  const nearest=ids.slice(0,5);
  if(!nearest.length)throw Error("局部动作审核缺少有效表面采样点");
  const initial=vec(),p=vec(),v=vec();
  for(const {i} of nearest)initial.add(p.fromBufferAttribute(rest,i));
  initial.divideScalar(nearest.length);
  return (rotation,axis)=>{
    v.set(0,0,0);
    for(const {i} of nearest)v.add(mesh.getVertexPosition(i,p));
    return v.divideScalar(nearest.length).applyQuaternion(rotation).sub(initial).dot(axis);
  };
}

function patches(motion,side){
  const sign=side==="L"?1:-1;
  const leg=motion.meshes.find(m=>m.name==="Leg_"+side),cloth=motion.meshes.find(m=>m.name==="Shorts");
  const rest=motion.rest(leg),fabric=motion.rest(cloth);
  const k=motion.pivots["Knee"+side],h=motion.pivots["Hip"+side];
  const size=(h.y-k.y)/.39;
  const knee=[-.022,.004,.030].map(y=>sample(leg,rest,(x,t,z)=>
    z>k.z?((x-k.x)/(.012*size))**2+(((t-k.y)/size-y)/.009)**2:Infinity));
  // Compare the front, medial and lateral heads against the two neighboring
  // sectors at the same height. Cancel translation by using a common axis.
  const heads=[[.18,0],[.085,-.88],[.151,1]].map(([height,angle])=>{
    const y=k.y+height*size;
    let lo=Infinity,hi=-Infinity,near=Infinity,far=-Infinity;
    for(let i=0;i<rest.count;i++)if(Math.abs(rest.getY(i)-y)<.009){
      lo=Math.min(lo,rest.getX(i));hi=Math.max(hi,rest.getX(i));
      near=Math.min(near,rest.getZ(i));far=Math.max(far,rest.getZ(i));
    }
    const cx=(hi+lo)/2,cz=(near+far)/2;
    const probes=[-.66,0,.66].map(offset=>sample(leg,rest,(x,t,z)=>
      ((y-t)/.012)**2+((Math.atan2(sign*(x-cx),z-cz)-angle-offset)/.22)**2));
    const axis=new Vector3(sign*Math.sin(angle),0,Math.cos(angle));
    return q=>mm(relief(probes.map(p=>p(q,axis))));
  });
  let bottom=Infinity;
  for(let i=0;i<fabric.count;i++)bottom=Math.min(bottom,fabric.getY(i));
  // Sample the exposed front lip, excluding the planar cap interior.
  const rim=[];
  for(let i=0;i<fabric.count;i++)if(fabric.getY(i)<bottom+.0001&&sign*fabric.getX(i)>0)rim.push(i);
  const span=Math.max(...rim.map(i=>sign*fabric.getX(i)));
  const cuff=Array.from({length:11},(_,i)=>{
    const x0=span*(.22+.057*i);
    const group=rim.filter(i=>Math.abs(sign*fabric.getX(i)-x0)<.006);
    const outer=Math.max(...group.map(i=>fabric.getZ(i)));
    return sample(cloth,fabric,(x,y,z)=>y>bottom+.0001?Infinity:
      ((sign*x-x0)/.01)**2+((z-outer)/.009)**2);
  });
  // Sample behind the joint and away from the two tendon ridges.
  const pit=[-.021,0,.021].map(y=>sample(leg,rest,(x,t,z)=>
    z<k.z-.014?((x-k.x)/(.011*size))**2+(((t-k.y)/size-y)/.008)**2:Infinity));
  const notch=[-.011,0,.011].map(y=>sample(leg,rest,(x,t,z)=>
    z<k.z-.014?((x-k.x)/(.009*size))**2+(((t-k.y)/size-y)/.006)**2:Infinity));
  // Sagittal depth of short ripples above the cuff. Remove affine drift
  // with a three-point chord, then reject broad curvature shared by all rows.
  const pleats=[.36,.49,.62,.72].map(f=>Array.from({length:11},(_,i)=>{
    const x0=span*f,y0=bottom+span*(.024+.029*i);
    return sample(cloth,fabric,(x,y,z)=>z<.035?Infinity:
      ((sign*x-x0)/.011)**2+((y-y0)/.008)**2);
  }));
  const hip=motion.bones["Hip"+side],joint=motion.bones["Knee"+side];
  const up=new Vector3(0,1,0),front=new Vector3(0,0,1);
  // Scale the silhouette target to the projected knee size of this rig.
  let radius=0;
  for(let i=0;i<rest.count;i++)if(Math.abs(rest.getY(i)-k.y)<.006*size)
    radius=Math.max(radius,k.z-rest.getZ(i));
  const profile=outline(leg,rest,joint,k,size);
  const clearance=hemGap(cloth,fabric,leg,rest,sign,bottom,span);
  let lipRest,pleatRest;
  return parts=>{
    const q=hip.getWorldQuaternion(new Quaternion()).invert();
    const bisect=new Quaternion().slerp(joint.quaternion,.5).invert().multiply(q);
    const lip=cuff.map(p=>p(q,up));
    lipRest??=lip;
    const residual=lip.map((v,i)=>v-lipRest[i]);
    const bends=residual.slice(2,-2).map((v,i)=>v-.5*(residual[i]+residual[i+4]));
    const lobes=heads.map(p=>p(q));
    pleatRest??=pleats.map(line=>line.map(p=>p(q,front)));
    const wrinkle=mean(pleats.map((line,j)=>{
      const depth=line.map((p,i)=>p(q,front)-pleatRest[j][i]);
      const curve=depth.slice(2,-2).map((v,i)=>v-.5*(depth[i]+depth[i+4]));
      return Math.max(...curve)-Math.min(...curve);
    }));
    const {depth,inner,bend}=profile(bisect);
    return {radius,foldAngle:round(bend),turn:round(inner),flexion:2*Math.acos(Math.min(1,Math.abs(joint.quaternion.w))),profile:round(depth),gap:round(clearance(parts[leg.name].pos)),notch:mm(relief(notch.map(p=>p(bisect,front)))),pit:mm(relief(pit.map(p=>p(bisect,front)))),pleat:mm(wrinkle),knee:mm(relief(knee.map(p=>p(bisect,front)))),heads:lobes,
      thigh:round(mean(lobes)),hem:mm((Math.max(...bends)-Math.min(...bends))*.5)};
  };
}

export function legReview(motion,locks){
  const sides=locks==="LR"?["L","R"]:["L"];
  const checks=sides.map(s=>patches(motion,s));
  return parts=>Object.fromEntries(sides.map((s,i)=>[s,checks[i](parts)]));
}

// Art-direction limits in mm for this stylized rig, not anatomical norms.
// Require sustained relief throughout the hold, separate heads and no pops.
export const bounds={turn:[2.4,5.5,.95],waist:[6,18,2],seat:[10,26,3],top:[9,29,3],profile:[5.35,11,1.65],gap:[12,34,4],knee:[4.5,8.5,1.25],thigh:[.65,3,.65],hem:[.5,2.25,.55],pit:[4.6,7.9,1.15],notch:[2.3,4.5,.82],pleat:[3.25,6.8,1.08]};
export function reviewCycle(frames){
  const result={};
  const hold=frames.filter(row=>row.phase==="保持");
  if(!hold.length)throw Error("缺少保持阶段");
  for(const [key,[low,high,stepLimit]] of Object.entries(bounds)){
    if(key==="top"&&!("top" in frames[0].regions.L))continue;
    const values=Object.keys(frames[0].regions).map(side=>{
      const curve=frames.map(row=>row.regions[side][key]);
      if(!curve.every(Number.isFinite))throw Error("局部测量失败");
      const steady=hold.map(row=>row.regions[side][key]);
      const step=Math.max(...curve.slice(1).map((x,i)=>Math.abs(x-curve[i])));
      const minHead=key==="thigh"?Math.min(...hold.flatMap(row=>row.regions[side].heads)):null;
      // A shallower bend has a shallower silhouette. Evaluate the art target
      // in mm/radian, and retain actual millimetres in the public report.
      const floor=["profile","turn"].includes(key)?low*mean(hold.map(r=>r.regions[side].flexion*r.regions[side].radius/.058)):low;
      if(!Number.isFinite(floor))throw Error("缺少关节角度");
      const lowShape=Math.min(...steady)<floor||(minHead!==null&&minHead<.2);
      const highShape=Math.max(...curve)>high||step>stepLimit;
      const neutral=["profile","gap","turn","waist","seat","top"].includes(key)?Math.abs(curve[0]-curve.at(-1))<=.02:Math.max(Math.abs(curve[0]),Math.abs(curve.at(-1)))<=.02;
      const advisory=lowShape&&["profile","turn","pit","notch"].includes(key)?"weak":null;
      return {side,advisory,hold:round(mean(steady)),floor:round(floor),peak:Math.max(...curve),step:round(step),minHead,
        issue:!neutral?"residual":highShape?"excess":lowShape&&!advisory?"weak":null};
    });
    result[key]={values,pass:values.every(v=>!v.issue)};
  }
  return result;
}

// Separate angle gates. Both armholes must pass even on a one-leg lift.
// Degrees are studio shape targets, distinct from the relief checks in mm.
export function reviewContours(frames){
  const result={};
  const hold=frames.filter(f=>f.phase==="保持");
  if(!hold.length)throw Error("缺少保持阶段");
  for(const key of ["foldAngle","armhole"]){
    const knee=key==="foldAngle";
    if(!knee&&!frames[0].fabric.armhole)continue;
    const sides=knee?Object.keys(frames[0].regions):["L","R"];
    const values=sides.map(side=>{
      const read=f=>knee?f.regions[side].foldAngle:f.fabric.armhole[side];
      const curve=frames.map(read),steady=hold.map(read);
      const floor=knee?17+24*mean(hold.map(f=>f.regions[side].flexion)):0;
      const limit=knee?70:19;
      if(!curve.every(Number.isFinite)||!Number.isFinite(floor))throw Error("缺少造型角度证据");
      const step=Math.max(...curve.slice(1).map((x,i)=>Math.abs(x-curve[i])));
      const peak=Math.max(...curve),min=Math.min(...steady);
      const issue=Math.abs(curve[0]-curve.at(-1))>.08?"residual":
        step>(knee?12:4)?"jump":peak>limit?"excess":null;
      return {side,advisory:knee&&min<floor?"weak":null,hold:round(mean(steady)),floor:round(floor),limit,peak,min,step:round(step),issue};
    });
    result[key]={values,unit:"°",pass:values.every(v=>!v.issue)};
  }
  return result;
}
