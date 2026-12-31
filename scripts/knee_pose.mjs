// Pose-space corrective for Galatea's Y-up leg. Coordinates are mm in a
// femur-scaled material chart. The GLB and exported skeleton stay compatible.
import {MathUtils,Matrix3,Quaternion,Vector3} from "three";
import {kneeTopology} from "./knee_topology.mjs";
const ease=MathUtils.smoothstep, sq=x=>x*x, bell=x=>Math.exp(-sq(x));
const angle=q=>2*Math.acos(Math.min(1,Math.abs(q.w)));

export function poseField(u,y,brush){
  // Two different insertions, plus the proximal heads and the central bed.
  const s=Math.tanh(2.6*u),spread=brush.poseSpan,tilt=brush.poseTilt;
  const line=y-8-tilt*13*s;
  const rim=(c,w,h,l)=>bell((u-c)/w)*bell((y-h)/l);
  const lateral=rim(.75-.0028*y,.31*spread,26+9*tilt,62);
  const medial=rim(-.77+.0034*y,.275*spread,11-9*tilt,59);
  const upper=rim(.34,.62,58,41)+.84*rim(-.43,.56,49,43);
  const heads=rim(.44,.36,-49+9*tilt,39)+1.12*rim(-.36,.35,-41-9*tilt,37);
  const centre=bell(line/(20*spread))*bell(u/.52);
  const bridge=bell((line+21)/30)*bell(u/.64);
  const lift=brush.poseOuter*lateral+brush.poseInner*medial;
  const volume=brush.poseCalf*heads+brush.poseThigh*upper;
  const ridge=lift+volume;
  // Separate tangential travel from radial volume. Avoid a horizontal cut.
  // Shear the entire band in joint coordinates. Moving only the peaks
  // was leaving a level valley cutting across both tendons.
  const shear=(brush.poseShear??0)*Math.tanh(1.9*u)*bell((y-5)/70);
  return [Math.sin(u)*ridge,shear-brush.poseGlide*bridge,
    brush.poseBed*centre-Math.cos(u)*ridge];
}

export function kneePose(motion,part,side,brush){
  const {mesh,index}=part,k=motion.pivots["Knee"+side],hip=motion.bones["Hip"+side];
  const joint=motion.bones["Knee"+side],scale=(motion.pivots["Hip"+side].y-k.y)/.39;
  const rest=motion.rest(mesh),sign=side==="L"?1:-1;
  const {audit,sample}=kneeTopology(mesh,rest,k);
  if(!audit.pass)throw Error("膝窝拓扑或权重异常，退回绑定前网格检查");
  const {position,skinIndex,skinWeight}=mesh.geometry.attributes;
  const nodes=new Map(),moving=[],edges=[];
  for(let i=0;i<rest.count;i++){
    const base=new Vector3().fromBufferAttribute(rest,i);
    const u=sign*Math.atan2(base.x-k.x,k.z-base.z),y=1000*(base.y-k.y)/scale;
    if(Math.abs(u)>2.1||Math.abs(y)>156)continue;
    const upper=brush.poseGuard?ease(y,0,37):0;
    const mask=(1-ease(Math.abs(u),1.06-.15*upper,1.62-.13*upper))*
      (1-ease(Math.abs(y),65-28*upper,121-27*upper));
    const goal=new Vector3(...poseField(u,y,brush)).multiplyScalar(.001*scale);
    goal.x*=sign;
    const v={i,mask,goal,base,p:new Vector3(),start:new Vector3(),target:new Vector3(),
      next:new Vector3(),inverse:new Matrix3(),adj:[],normal:new Vector3(sign*Math.sin(u),0,-Math.cos(u))};
    nodes.set(i,v);
    if(mask)moving.push(v);
  }
  for(let j=0;j<index.length;j+=6)for(const [a,b] of [[0,1],[1,2],[2,5],[5,0]]){
    const l=nodes.get(index[j+a]),r=nodes.get(index[j+b]);
    if(!l||!r||l.i>=r.i||!((l.mask+r.mask)>0))continue;
    const d=l.base.distanceTo(r.base);
    edges.push({l,r,d,f:l.mask/(l.mask+r.mask)});
    l.adj.push(r);r.adj.push(l);
  }
  const q=new Quaternion(),bisect=new Quaternion(),delta=new Vector3(),tmp=new Vector3();
  const stats={audit,ratios:{},peakShiftMM:0};
  const at=i=>mesh.getVertexPosition(i,tmp).toArray();
  function apply(frame){
    const flex=angle(joint.quaternion);
    // Two overlapping pose keys. Intermediate poses keep a soft tendon
    // ramp while the compressed contact shape arrives near full flexion.
    const contact=ease(flex,.74,1.39),load=frame.weight*ease(flex,.22,1.14);
    if(!load)return;
    hip.getWorldQuaternion(q).multiply(bisect.identity().slerp(joint.quaternion,.5));
    for(const v of nodes.values())mesh.getVertexPosition(v.i,v.p);
    for(const v of moving){
      v.start.copy(v.p);
      v.target.copy(v.goal);
      v.target.y*=contact;
      v.target.z*=.57+.43*contact;
      v.target.applyQuaternion(q).multiplyScalar(load*v.mask);
      v.p.add(v.target);
      const m=v.inverse.elements,mat=mesh.skeleton.boneMatrices;
      m.fill(0);
      for(let j=v.i*4;j<v.i*4+4;j++){
        const w=skinWeight.array[j],id=skinIndex.array[j];
        if(w)for(let c=0;c<3;c++)for(let b=0;b<3;b++)m[c*3+b]+=w*mat[id*16+4*c+b];
      }
      if(Math.abs(v.inverse.determinant())<1e-6)throw Error("膝窝蒙皮不可逆");
      v.inverse.invert();
    }
    // Minimise surface curvature and target error, with a first-order
    // volume constraint on signed displacement and projected edge strain.
    for(let pass=0;pass<18;pass++){
      if(pass<9){
        let flux=0,mass=0;
        for(const v of moving){
          const x=v.next.set(0,0,0);
          for(const n of v.adj)x.add(n.p);
          x.divideScalar(v.adj.length).sub(v.p).multiplyScalar(brush.poseFair*load*v.mask);
          x.addScaledVector(tmp.copy(v.start).add(v.target).sub(v.p),.14);
          tmp.copy(v.normal).applyQuaternion(q);
          flux+=tmp.dot(delta.copy(v.p).sub(v.start).add(x));mass+=v.mask;
        }
        for(const v of moving)v.p.add(v.next).addScaledVector(tmp.copy(v.normal).applyQuaternion(q),-.24*flux*v.mask/mass);
      }
      for(const {l,r,d,f} of edges){
        delta.subVectors(r.p,l.p);
        const dist=delta.length();
        if(dist<1e-9)throw Error("膝窝塌边");
        const limit=MathUtils.clamp(dist,.626*d,1.471*d);
        if(limit===dist)continue;
        delta.multiplyScalar((dist-limit)/dist);
        l.p.addScaledVector(delta,f);r.p.addScaledVector(delta,f-1);
      }
    }
    for(const v of moving){
      delta.subVectors(v.p,v.start);
      stats.peakShiftMM=Math.max(stats.peakShiftMM,delta.length()*1000);
      tmp.fromBufferAttribute(position,v.i).add(delta.applyMatrix3(v.inverse));
      position.setXYZ(v.i,tmp.x,tmp.y,tmp.z);
    }
  }
  return {apply,stats,inspect:i=>{stats.ratios[i+1]=sample(at);}};
}
