// Measure the same material strips throughout the bake. Virtual removal of a
// layer is a local sensitivity estimate, not an extra motion or a visual vote.
import {fixedTarget} from "./knee_target.mjs";
import {Vector3,Matrix3,MathUtils} from "three";
import {kneeEnvelope} from "./knee_anatomy.mjs";

const round=x=>Math.round(x*1e5)/1e5;
export function turning(a,b,c){
  const x=new Vector3().subVectors(b,a),y=new Vector3().subVectors(c,b);
  if(x.lengthSq()<1e-14||y.lengthSq()<1e-14)throw Error("膝部纵边塌缩");
  return Math.acos(MathUtils.clamp(x.normalize().dot(y.normalize()),-1,1))*180/Math.PI;
}

export function repairProbe(motion,part,brush,stats,read,projection){
  const {mesh,index}=part,rest=motion.rest(mesh),k=motion.pivots.KneeL;
  const scale=(motion.pivots.HipL.y-k.y)/.39;
  const low=Math.min(70,180*(k.y-motion.pivots.AnkleL.y)/scale-3);
  const position=mesh.geometry.attributes.position;
  const rows=new Map();
  for(let i=0;i<rest.count;i++){
    const base=new Vector3().fromBufferAttribute(rest,i);
    const u=Math.atan2(base.x-k.x,k.z-base.z),y=(base.y-k.y)*1000/scale;
    if(Math.abs(u)>1.65||Math.abs(y)>90)continue;
    const mask=kneeEnvelope(u,y,low);
    rows.set(i,{i,y,u,base,mask,adj:new Set(),prior:base.clone(),work:new Vector3()});
  }
  for(let j=0;j<index.length;j+=6)for(const [a,b] of [[0,1],[1,2],[2,5],[5,0]]){
    const l=rows.get(index[j+a]),r=rows.get(index[j+b]);
    if(!l||!r)continue;
    l.adj.add(r);r.adj.add(l);
  }
  const all=[...rows.values()];
  const strips=[];
  for(const v of all){
    const adjacent=[...v.adj];
    if(v.mask<.35||adjacent.length!==4)continue;
    const ordered=adjacent.sort((a,b)=>a.y-b.y);
    const a=ordered[0],b=ordered[3];
    if(a.y>=v.y||b.y<=v.y||Math.max(Math.abs(a.u-v.u),Math.abs(b.u-v.u))>.125)continue;
    strips.push({a,v,b,rest:turning(a.base,v.base,b.base)});
  }
  if(!strips.length)throw Error("无法追踪膝后纵向环线，请检查拓扑");
  const at=v=>mesh.getVertexPosition(v.i,new Vector3());
  const snapshots=new Map();
  stats.probes={};
  stats.repairVersion=brush.repairVersion;
  const target=[27,28,29,30,31].includes(brush.repairVersion)?
    fixedTarget(motion,part,all,strips,scale,brush,read,projection):null;
  function snapshot(name){
    for(const v of all)v[name]=at(v);
    snapshots.set(name,true);
  }
  // A virtual rebind: sample neighbouring joint distributions at the SAME
  // material point. Map the measured change back through its skin Jacobian.
  // This keeps the external GLB's vertex indices and bind pose immutable.
  function rebind(strength){
    const {skinWeight,skinIndex}=mesh.geometry.attributes,mat=mesh.skeleton.boneMatrices;
    const m=new Matrix3(),point=new Vector3();
    for(const v of all){
      v.bindingDelta=new Vector3();
      if(!v.mask||!v.adj.size)continue;
      for(const n of v.adj)v.bindingDelta.add(mesh.applyBoneTransform(n.i,point.copy(v.base)));
      v.bindingDelta.divideScalar(v.adj.size).sub(mesh.applyBoneTransform(v.i,point.copy(v.base)));
      if(!strength)continue;
      m.elements.fill(0);
      for(let j=4*v.i;j<4*v.i+4;j++){
        const w=skinWeight.array[j],id=skinIndex.array[j];
        for(let c=0;c<3;c++)for(let b=0;b<3;b++)m.elements[3*c+b]+=w*mat[16*id+4*c+b];
      }
      if(Math.abs(m.determinant())<1e-6)throw Error("局部绑定不可逆");
      point.copy(v.bindingDelta).applyMatrix3(m.invert()).multiplyScalar(v.mask*strength);
      point.add(v.work.fromBufferAttribute(position,v.i));
      position.setXYZ(v.i,point.x,point.y,point.z);
    }
  }
  function start(sample){
    snapshots.clear();
    for(const v of all)v.prior.copy(v.base);
    if(sample){
      const saved=position.array.slice();
      position.array.set(rest.array);
      snapshot("skin");
      position.array.set(saved);
    }
    if(sample||brush.repair_skin)rebind(brush.repair_skin);
  }
  function layer(name,sample){
    const strength=brush["repair_"+name]??0;
    // Modify only the increment produced by this operator, at its output.
    // No global weight changes, no pose or mass changes in other limbs.
    if(strength){
      for(const v of all)if(v.mask){
        const p=v.work.fromBufferAttribute(position,v.i);
        p.lerp(v.prior,Math.min(.92,strength)*v.mask);
        position.setXYZ(v.i,p.x,p.y,p.z);
      }
    }
    for(const v of all)v.prior.fromBufferAttribute(position,v.i);
    if(sample)snapshot(name);
  }
  function finish(frame){
    snapshot("final");
    const keys=[...snapshots.keys()];
    const measure=key=>{
      const values=strips.map(({a,v,b,rest})=>({error:Math.max(0,turning(a[key],v[key],b[key])-rest),v}));
      values.sort((a,b)=>b.error-a.error);
      const tail=values.slice(0,Math.max(1,Math.ceil(.05*values.length)));
      const peak=tail[0].v;
      return {tail:round(tail.reduce((s,x)=>s+x.error,0)/tail.length),
        peak:round(tail[0].error),vertex:peak.i,y:round(peak.y),u:round(peak.u)};
    };
    const surface=target?.describe(frame-1);
    const stages=Object.fromEntries(keys.map(key=>[key,measure(key)]));
    for(const v of all)v.trial=v.final.clone().addScaledVector(v.bindingDelta,.6*v.mask);
    const binding=measure("trial");
    const effects={skin:{without60:binding.tail,benefit:round(stages.final.tail-binding.tail),rise:stages.skin.tail}};
    if(target)effects.skin.surface=target.measure("trial");
    for(let j=1;j<keys.length-1;j++){
      const key=keys[j],before=keys[j-1];
      for(const v of all)v.trial=v.final.clone().addScaledVector(v[before],.6*v.mask).addScaledVector(v[key],-.6*v.mask);
      const test=measure("trial");
      effects[key]={without60:test.tail,benefit:round(stages.final.tail-test.tail),
        rise:round(stages[key].tail-stages[before].tail)};
      if(target)effects[key].surface=target.measure("trial");
    }
    stats.probes[frame]={strips:strips.length,stages,effects,surface};
  }
  function measureReference(index){
    snapshot("final");
    return target.describe(index);
  }
  function verify(i){
    if(!target?.verify||!brush.targetNormal)return;
    const audit=stats.volume??={frames:0,peakMM3:0,at:0};
    const error=Math.abs(target.verify(part.pos));
    if(!Number.isFinite(error))throw Error("体积检查异常");
    audit.frames++;
    if(error>audit.peakMM3)Object.assign(audit,{peakMM3:round(error),at:i+1});
  }
  return {start,layer,finish,recordSurface:snapshot,correct:target?.correct,measureReference,verify};
}

// Dirichlet boundary for downstream wide stencils. Apply before contacts,
// quantization, strain, self-intersection and the continuous sweep. Never
// import skeleton, votes, or editable positions from the reference.
function legTrack(bytes,part,last){
  const size=bytes.readUInt32LE();
  const meta=JSON.parse(bytes.subarray(4,4+size));
  let offset=4+size,col=0,start=-1;
  for(const row of meta.parts){
    if(row.name==="Leg_L"){
      if(row.count!==part.ids.length||start!==-1)throw Error("膝后参考网格不匹配");
      start=col;
      for(let i=0;i<row.count;i++)if(bytes.readUInt32LE(offset+4*i)!==part.ids[i])throw Error("膝后索引有变化");
    }
    offset+=row.count*4;
    col+=row.count*3;
  }
  if(start<0||col!==meta.width||meta.frames.length!==last+1||bytes.length!==offset+2*col*(last+1))
    throw Error("膝后约束轨道不完整");
  const data=new Int16Array(bytes.buffer,bytes.byteOffset+offset);
  return (frame,c)=>data[frame*col+start+c];
}
export function targetReader(bytes,part,step,last){
  const delta=legTrack(bytes,part,last);
  return (frame,v)=>{
    const p=v.base.clone();
    for(let c=0;c<3;c++)p.setComponent(c,Math.fround(p.getComponent(c)+delta(frame,3*v.i+c)*step));
    return p;
  };
}
// A position unchanged in real arithmetic can round to the next track
// sample. Lock the entire triangle fan in the integer domain as well.
export function interior(active,index){
  const allowed=new Set(active),keep=new Set(active);
  for(let j=0;j<index.length;j+=3){
    const a=index[j],b=index[j+1],c=index[j+2];
    if(allowed.has(a)&&allowed.has(b)&&allowed.has(c))continue;
    keep.delete(a);keep.delete(b);keep.delete(c);
  }
  return keep;
}
export function posteriorBoundary(bytes,part,stats,step,last){
  const delta=legTrack(bytes,part,last);
  const unlocked=[30,31].includes(stats.repairVersion)?interior(stats.active,part.index):new Set(stats.active);
  const seen=new Set();
  const guard=stats.boundary={vertices:0,frames:0,peakMM:0,peakFrame:null,peakVertex:null};
  const pos=part.mesh.geometry.attributes.position.array;
  return frame=>{
    let touched=false;
    for(const id of part.ids){
      if(unlocked.has(id))continue;
      for(let c=3*id;c<3*id+3;c++){
        const ref=delta(frame,c),raw=Math.round((pos[c]-part.rest[c])/step);
        if(!Number.isFinite(raw)||Math.abs(raw)>32767)throw Error("保护区求解异常");
        if(ref===raw)continue;
        const mm=Math.abs(ref-raw)*1000*step;
        if(mm>guard.peakMM)Object.assign(guard,{peakMM:mm,peakFrame:frame+1,peakVertex:id});
        touched=true;
        seen.add(id);
        pos[c]=part.rest[c]+ref*step;
      }
    }
    if(touched)guard.frames++;
    guard.vertices=seen.size;
  };
}
