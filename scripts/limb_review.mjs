// The critic reads world-space results after quantization. No control gains
// or candidate scores are inputs. The same tests run on both legs every frame.
import {Quaternion} from "three";
import {outline} from "./profile_review.mjs";

export const zones=["hip","thigh","patella","knee","calf","achilles","ankle","arch","toes"];
const round=x=>Math.round(x*10000)/10000;
const distance=(p,i,q,j)=>Math.sqrt((p[i]-q[j])**2+(p[i+1]-q[j+1])**2+(p[i+2]-q[j+2])**2);
function partition(y,z,h,k,a){
  if(y>k.y+.57*(h.y-k.y))return "hip";
  if(y>k.y+.21*(h.y-k.y))return "thigh";
  if(y>k.y-.18*(k.y-a.y))return z<k.z?"knee":"patella";
  if(y>a.y+.32*(k.y-a.y))return "calf";
  if(y<a.y*.65)return "arch";
  return z<a.z&&y>a.y*.84?"achilles":"ankle";
}
function monitor(motion,parts,side,locks){
  const leg=parts["Leg_"+side],{rest,mesh}=leg;
  const k=motion.pivots["Knee"+side],h=motion.pivots["Hip"+side],a=motion.pivots["Ankle"+side];
  const joint=motion.bones["Knee"+side],hip=motion.bones["Hip"+side];
  const contour=outline(mesh,motion.rest(mesh),joint,k,(h.y-k.y)/.39);
  const groups={},seams={},batches=[],sole=[],roots=[];
  const bin=(obj,key)=>obj[key]??={edges:0,min:1,max:1,failedAt:null};
  for(const key of zones)bin(groups,key);
  const pieces=Object.entries(parts).filter(([key])=>key.startsWith("Toe_"+side)).map(([,p])=>p);
  if(pieces.length!==5)throw Error("脚趾审核需要完整的五趾模型");
  let floor=Infinity;
  for(const part of [leg,...pieces]){
    const {rest:r,index,pos}=part,links=[],ids=[],inverse=[];
    const regions=Array.from({length:r.length/3},(_,i)=>part===leg?partition(r[i*3+1],r[i*3+2],h,k,a):"toes");
    let base=0;
    for(let i=0;i<r.length;i+=3){
      if(r[i+1]<a.y*.48){floor=Math.min(floor,r[i+1]);sole.push({part,i});}
      if(r[i+2]<r[base+2])base=i;
    }
    if(part!==leg){
      let nearest=Infinity,at;
      for(let i=0;i<rest.length;i+=3)if(rest[i+1]<a.y*.48){
        const d=distance(rest,i,r,base);
        if(d<nearest){nearest=d;at=i;}
      }
      roots.push({at,base,nearest,pos});
    }
    // Outer quad edges, without the triangulation diagonal.
    for(let j=0;j<index.length;j+=6)for(const [l,r0] of [[0,1],[1,2],[2,5],[5,0]]){
      const u=index[j+l],v=index[j+r0];
      if(u>=v)continue;
      const d=distance(r,3*u,r,3*v);
      if(d<=.001)continue;
      const x=regions[u],y=regions[v];
      const bucket=x===y?groups[x]:bin(seams,[x,y].sort().join("/"));
      bucket.edges++;links.push(bucket);ids.push(3*u,3*v);inverse.push(1/d);
    }
    batches.push({pos,links,ids,inverse});
  }
  let drift=0,depth=0,junction=0;
  const trace=[];
  function observe(index,stage){
    const rot=hip.getWorldQuaternion(new Quaternion()).invert();
    const q=new Quaternion().slerp(joint.quaternion,.5).invert().multiply(rot);
    const {bend,depth,inner}=contour(q);
    if(![bend,depth,inner].every(Number.isFinite))throw Error("膝窝轮廓采样不完整");
    trace.push({frame:index+1,stage,bend:round(bend),depth:round(depth),inner:round(inner)});
  }
  observe(-1,"rest");
  function inspect(frame){
    for(const {pos,links,ids,inverse} of batches)for(let j=0;j<links.length;j++){
      const b=links[j],ratio=distance(pos,ids[j*2],pos,ids[j*2+1])*inverse[j];
      if(!Number.isFinite(ratio))throw Error("下肢伸缩读数无效");
      b.min=Math.min(b.min,ratio);b.max=Math.max(b.max,ratio);
      if(ratio<.6||ratio>1.5)b.failedAt??=frame+1;
    }
    for(const {at,base,nearest,pos} of roots)
      junction=Math.max(junction,Math.abs(distance(leg.pos,at,pos,base)-nearest)*1000);
    for(const {part,i} of sole){
      depth=Math.max(depth,1000*(floor-part.pos[i+1]));
      if(locks.includes(side)&&part.rest[i+1]<floor+.012)
        drift=Math.max(drift,1000*distance(part.rest,i,part.pos,i));
    }
  }
  function report(){
    const failed=[];
    for(const [key,b] of Object.entries({...groups,...seams})){
      b.pass=b.edges>0&&b.failedAt===null;
      b.min=round(b.min);b.max=round(b.max);
      if(!b.pass)failed.push(key);
    }
    if(junction>=1)failed.push("arch/toes");
    if(drift>=1||depth>=1)failed.push("ankle/arch");
    return {groups,seams,trace,driftMM:round(drift),depthMM:round(depth),toeRootMM:round(junction),failed};
  }
  return {observe,inspect,report};
}

export function limbReview(motion,parts,locks){
  const both=["L","R"].map(s=>monitor(motion,parts,s,locks));
  return {
    observe:(i,stage)=>both.forEach(b=>b.observe(i,stage)),
    assisted:i=>both[0].observe(i,"helper"),
    inspect:i=>both.forEach(b=>b.inspect(i)),
    summary(){
      const [L,R]=both.map(b=>b.report());
      return {pass:!L.failed.length&&!R.failed.length,L,R};
    }
  };
}
