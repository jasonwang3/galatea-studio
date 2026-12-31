import {pathModel} from "./joint_paths.mjs";
// Independent of candidate fit parameters. The first quantized replay is the
// material reference for every comparison, including virtual interventions.
import {musclePatch} from "./knee_volume.mjs";
import {inverseField} from "./knee_inverse.mjs";
import {createHash} from "node:crypto";
import {MathUtils,Matrix3,Quaternion,Vector3} from "three";
import {anatomicalTarget,sheetWeights} from "./knee_anatomy.mjs";
const guide={fitWidth:1,fitOffset:11,fitSlide:0,fitOuter:3.5,fitInner:2.9,fitCalf:2.55,fitBed:1.45};
const round=x=>Math.round(x*1e5)/1e5;
const rms=a=>Math.sqrt(a.reduce((s,x)=>s+x*x,0)/a.length);
const tail=a=>rms(a.map(Math.abs).sort((x,y)=>y-x).slice(0,Math.ceil(a.length*.05)));

// Signed chord residuals in physical space. A wide transverse groove has
// many same-sign samples at the same height, even if no corner is sharp.
export function surfaceError(samples){
  const zones={bed:[],inner:[],outer:[],calf:[]},bands=new Map(),bends=[],normals=[];
  for(const {u,y,d,chord} of samples){
    if(!Number.isFinite(d+chord))throw Error("膝窝目标误差无效");
    const zone=y< -16?"calf":Math.abs(u)<.32?"bed":u<0?"inner":"outer";
    zones[zone].push(d);
    normals.push(d);
    bends.push(chord);
    if(Math.abs(u)>.94)continue;
    const h=Math.round(y/6);
    if(!bands.has(h))bands.set(h,Array.from({length:6},()=>[]));
    bands.get(h)[Math.min(5,Math.floor((u+.94)*3/.94))].push(chord);
  }
  if(Object.values(zones).some(a=>!a.length))throw Error("缺少膝窝分区证据");
  let ridge=-1,height=null;
  for(const [h,cols] of bands){
    const active=cols.filter(c=>c.length);
    if(active.length<5)continue;
    const mean=active.map(c=>c.reduce((s,x)=>s+x,0)/c.length);
    const coherent=Math.abs(mean.reduce((s,x)=>s+x,0)/mean.length);
    if(coherent>ridge){ridge=coherent;height=h*6;}
  }
  if(height===null)throw Error("缺少横沟覆盖证据");
  const regions=Object.fromEntries(Object.entries(zones).map(([k,a])=>[k,round(rms(a))]));
  const peak=tail(bends),normal=rms(normals);
  return {regions,normal:round(normal),chord:round(peak),ridge:round(ridge),height,
    loss:round(Math.hypot(normal,peak,ridge))};
}

export function fixedTarget(motion,part,all,strips,scale,brush,read,projection){
  const {mesh}=part,attr=mesh.geometry.attributes;
  const joint=motion.bones.KneeL,hip=motion.bones.HipL;
  const mm=1000/scale;
  const links=new Map(strips.map(s=>[s.v,s]));
  const active=all.filter(v=>v.mask);
  for(const v of active){
    if(projection)v.field=inverseField(v,projection);
    v.weights=sheetWeights(v,all,guide.fitOffset);
    if(!v.weights.length)throw Error("膝后目标支撑不足");
  }
  const routes=brush.repairVersion===31?pathModel(motion,mesh,all,mm):null;
  let pathState;
  const muscle=[29,30,31].includes(brush.repairVersion)?musclePatch(all,part.index,projection,mm):null;
  const end=(v,key)=>{
    let n=v;
    while(links.has(n)&&Math.abs(n.y-v.y)<9)n=links.get(n)[key];
    return n;
  };
  const paths=strips.map(({v})=>({v,a:end(v,"a"),b:end(v,"b")}))
    .filter(({a,b,v})=>a.mask&&b.mask&&v.y-a.y>=6&&b.y-v.y>=6);
  const tmp=new Vector3(),m=new Matrix3(),q=new Quaternion(),half=new Quaternion();
  function build(i){
    const flex=2*Math.acos(Math.min(1,Math.abs(joint.quaternion.w)));
    const load=MathUtils.smoothstep(flex,.2,1.18),contact=MathUtils.smoothstep(flex,.68,1.37);
    hip.getWorldQuaternion(q).multiply(half.identity().slerp(joint.quaternion,.5));
    for(const v of all)v.ref=read?mesh.applyBoneTransform(v.i,read(i,v)):v.final.clone();
    for(const v of active){
      const n=v.axis=new Vector3(Math.sin(v.u),0,-Math.cos(v.u)).applyQuaternion(q);
      if(muscle)continue;
      tmp.set(0,0,0);
      for(const s of v.weights)tmp.addScaledVector(s.n.ref,s.w);
      const depth=tmp.sub(v.ref).dot(n)*mm;
      const relief=anatomicalTarget(v.u,v.y,guide,contact).applyQuaternion(q).dot(n);
      // Smooth along the skewed tendon fan; add a shallow signed anatomical
      // prior so that uniformly flattening the pit cannot minimize the loss.
      let shift=2.5*Math.tanh(depth/2.5)+.32*relief;
      if(v.field){
        // Only the geometric part of a transverse fold is faired. Preserve
        // observed tendon crests and separate their peaks along the skew.
        const {fair,pinch,tendon}=v.field;
        const lift=(v.u<0?.88:1.08)*Math.exp(-(((v.y-(v.u<0?7:30))/35)**2));
        shift=fair*2.2*Math.tanh(depth/2.2)+pinch*.45*Math.max(0,Math.tanh(depth))+
          tendon*(lift+.18*relief);
      }
      v.goal=v.ref.clone().addScaledVector(n,v.mask*load*shift/mm);
    }
    pathState=routes?.state();
    muscle?.solve(load,contact,brush.volumeResample,brush.crestRelease,pathState,brush.pitFocus);
  }
  function measure(key){
    for(const v of active)v.d=tmp.subVectors(v[key],v.goal).dot(v.axis)*mm;
    return surfaceError(paths.map(({v,a,b})=>({u:v.u,y:v.y,d:v.d,
      chord:v.d-((b.y-v.y)*a.d+(v.y-a.y)*b.d)/(b.y-a.y)})));
  }
  function correct(i){
    if(!brush.targetNormal)return;
    if(!read)throw Error("缺少固定目标轨道");
    build(i);
    for(const v of active){
      mesh.getVertexPosition(v.i,tmp);
      const d=(v.fitted??v.goal).clone().sub(tmp).dot(v.axis)*v.mask*brush.targetNormal;
      m.elements.fill(0);
      for(let j=v.i*4;j<v.i*4+4;j++){
        const w=attr.skinWeight.array[j],id=attr.skinIndex.array[j];
        for(let c=0;c<3;c++)for(let b=0;b<3;b++)
          m.elements[c*3+b]+=w*mesh.skeleton.boneMatrices[id*16+4*c+b];
      }
      if(Math.abs(m.determinant())<1e-6)throw Error("目标曲面绑定不可逆");
      tmp.copy(v.axis).multiplyScalar(d).applyMatrix3(m.invert()).add(new Vector3().fromBufferAttribute(attr.position,v.i));
      attr.position.setXYZ(v.i,tmp.x,tmp.y,tmp.z);
    }
  }
  function describe(i){
    build(i);
    const actual=measure("final");
    for(const v of active)v.trial=v.final.clone().addScaledVector(v.axis,-.6*v.mask*v.d/mm);
    if(muscle)for(const v of all){
      if(!v.mask)v.trial=v.ref;
      else if(v.fitted)v.trial=v.final.clone().lerp(v.fitted,.6*v.mask);
    }
    let forecast,focusTurn;
    if(muscle&&brush.volumeResample){
      const turns=strips.map(({v,a,b,rest})=>{
        const left=v.trial.clone().sub(a.trial).normalize(),right=b.trial.clone().sub(v.trial).normalize();
        const turn=Math.max(0,180/Math.PI*Math.acos(MathUtils.clamp(left.dot(right),-1,1))-rest);
        if(v.i===brush.pitFocus)focusTurn=round(turn);
        return turn;
      }).sort((a,b)=>b-a).slice(0,Math.ceil(.05*strips.length));
      forecast=round(turns.reduce((s,v)=>s+v,0)/turns.length);
    }
    const reference=createHash("sha256").update(JSON.stringify(active.map(v=>
      [v.i,...v.goal.toArray().map(x=>Math.round(x*1e7))]))).digest("hex");
    return {reference,forecast,focusTurn,kinematics:routes?{...pathState,anchors:routes.ids}:undefined,actual,project:measure("trial"),count:paths.length,
      muscle:muscle?{actual:muscle.inspect("final"),predicted:muscle.inspect("trial")}:undefined};
  }
  return {describe,measure,correct,verify:muscle?.verify};
}
