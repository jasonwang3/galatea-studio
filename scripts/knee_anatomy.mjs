// Pose-space surface reconstruction, in femur-normalised millimetres.
// u goes from the medial to lateral side. y is a material coordinate,
// so the same landmarks follow the leg through the complete motion.
import {MathUtils,Matrix3,Quaternion,Vector3} from "three";
import {kneeTopology} from "./knee_topology.mjs";

const smooth=MathUtils.smoothstep, sq=x=>x*x, bell=x=>Math.exp(-sq(x));
export function kneeEnvelope(u,y,low){
  return (1-smooth(Math.abs(u),.87,1.4))*smooth(y,-low,-low*.53)*(1-smooth(y,42,74));
}

export function anatomicalTarget(u,y,b,contact){
  // Curved paths between the distal insertions and the thigh. The
  // medial fan terminates lower than the narrower lateral tendon.
  const t=MathUtils.clamp((y+42)/115,0,1);
  const arc=(a,c,d)=>a*sq(1-t)+2*c*t*(1-t)+d*sq(t);
  const mound=(x,h,w,l)=>bell((u-x)/(w*b.fitWidth))*bell((y-h)/l);
  const offset=b.fitOffset;
  const outer=mound(arc(.94,.61,.48),21+offset,.275,42);
  const inner=mound(arc(-.88,-.54,-.52),18-offset,.32,36);
  const calf=mound(.45,-42-offset*.48,.35,29)+1.16*mound(-.39,-41+offset*.55,.36,28);
  const skew=Math.tanh(u*2.2);
  const centre=bell(u/.47)*bell((y-10-offset*skew)/24);
  const raised=b.fitOuter*outer+b.fitInner*inner+b.fitCalf*calf;
  const lift=raised*(.5+.5*contact);
  const travel=contact*b.fitSlide*skew*bell((y-6)/59);
  return new Vector3(.68*Math.sin(u)*lift,travel,
    contact*b.fitBed*centre-Math.cos(u)*lift);
}

// Uniform cubic tensor-product B-spline. A masked basis keeps the
// boundary clamped during the solve, including all CG iterations.
const columns=13, size=columns*13;
function cubic(t){
  return [(1-t)**3,4-6*t*t+3*t**3,1+3*t+3*t*t-3*t**3,t**3].map(x=>x/6);
}
export function stencil(u,y,mask){
  const x=(u+1.4)*3,z=(y+70)/15;
  const a=Math.floor(x),b=Math.floor(z),cx=cubic(x-a),cz=cubic(z-b);
  const ids=[],weights=[];
  for(let j=0;j<4;j++)for(let i=0;i<4;i++){
    ids.push((b+j)*columns+a+i);
    weights.push(cx[i]*cz[j]*mask);
  }
  return {ids,weights};
}
function evaluate({weights,ids},c){
  let s=0;
  for(let j=0;j<16;j++)s+=weights[j]*c[ids[j]];
  return s;
}
function scatter({weights,ids},value,c){
  for(let j=0;j<16;j++)c[ids[j]]+=value*weights[j];
}
function dot(a,b){
  let d=0;
  for(let i=0;i<size;i++)d+=a[i]*b[i];
  return d;
}
// Solve (B'B + lambda I)c = B'(target - skinned) without forming B'B.
export function fitSurface(rows,axis){
  const r=new Float64Array(size),c=new Float64Array(size),ap=new Float64Array(size);
  for(const v of rows)scatter(v,v.target[axis]-v.start[axis],r);
  const p=r.slice();
  let rr=dot(r,r);
  for(let iter=0;iter<18&&rr>1e-19;iter++){
    for(let i=0;i<size;i++)ap[i]=.055*p[i];
    for(const v of rows)scatter(v,evaluate(v,p),ap);
    const alpha=rr/dot(p,ap);
    for(let i=0;i<size;i++){
      c[i]+=alpha*p[i];
      r[i]-=alpha*ap[i];
    }
    const next=dot(r,r);
    for(let i=0;i<size;i++)p[i]=r[i]+next/rr*p[i];
    rr=next;
  }
  for(const v of rows)v.p[axis]=v.start[axis]+evaluate(v,c);
}

// Estimate a continuous oblique reference sheet in the material chart.
// Local linear regression reproduces planes exactly even where the ring
// spacing changes. Use only its normal component, preserving skin travel.
export function sheetWeights(v,points,tilt){
  const a=new Matrix3().set(0,0,0,0,0,0,0,0,0),m=a.elements;
  const support=[];
  for(const n of points){
    const x=(n.u-v.u)/.245;
    const y=(n.y-v.y-tilt*(n.u-v.u))/13;
    if(x*x+y*y>5)continue;
    const w=bell(x)*bell(y);
    m[0]+=w;m[1]+=w*x;m[2]+=w*y;
    m[4]+=w*x*x;m[5]+=w*x*y;m[8]+=w*y*y;
    support.push({n,x,y,w});
  }
  m[3]=m[1];m[6]=m[2];m[7]=m[5];
  if(a.determinant()<1e-9)return [];
  a.invert();
  return support.map(({n,x,y,w})=>({n,w:w*(m[0]+m[3]*x+m[6]*y)}));
}

// The fitted displacement alone cannot cancel narrow folds already in
// the input surface. Reduce high local curvature in the actual posed
// coordinates, keeping low curvature, the fit anchor and rim intact.
export function limitCreases(moving,amount,scale){
  if(!amount)return;
  const diff=new Vector3();
  for(const v of moving){
    v.anchor??=new Vector3();
    v.step??=new Vector3();
    v.anchor.copy(v.p);
  }
  for(let j=0;j<10;j++){
    for(const v of moving){
      let mass=0;
      v.step.set(0,0,0);
      for(const n of v.adj){
        diff.subVectors(n.p,v.p);
        const w=1/Math.max(.0005*scale,diff.length());
        mass+=w;
        v.step.addScaledVector(diff,w);
      }
      if(!mass)continue;
      const bend=v.step.length()/v.adj.length;
      v.step.multiplyScalar(.52*amount*v.mask*smooth(bend,.016,.085)/mass);
      v.step.addScaledVector(diff.subVectors(v.anchor,v.p),.065);
    }
    for(const v of moving)v.p.add(v.step);
  }
}

export function kneeAnatomy(motion,{mesh,index},brush){
  const k=motion.pivots.KneeL,hip=motion.bones.HipL,joint=motion.bones.KneeL;
  const scale=(motion.pivots.HipL.y-k.y)/.39;
  const low=Math.min(70,180*(k.y-motion.pivots.AnkleL.y)/scale-3);
  const rest=motion.rest(mesh),{audit,sample}=kneeTopology(mesh,rest,k);
  if(!audit.pass||low<=0)throw Error("膝部拓扑或权重异常，请复核绑定");
  const {position,skinIndex,skinWeight}=mesh.geometry.attributes;
  const nodes=[],moving=[],edges=[];
  for(let i=0;i<rest.count;i++){
    const base=new Vector3().fromBufferAttribute(rest,i);
    const u=Math.atan2(base.x-k.x,k.z-base.z),y=1000*(base.y-k.y)/scale;
    const mask=kneeEnvelope(u,y,low);
    const v={i,mask,base,u,y,p:new Vector3()};
    nodes.push(v);
    if(mask){
      Object.assign(v,stencil(u,y,mask),{start:new Vector3(),target:new Vector3(),inverse:new Matrix3(),adj:[]});
      moving.push(v);
    }
  }
  if(!moving.length)throw Error("缺少左膝后侧曲面");
  const halo=new Set(moving);
  for(let j=0;j<index.length;j+=6)for(const [a,b] of [[0,1],[1,2],[2,5],[5,0]]){
    const l=nodes[index[j+a]],r=nodes[index[j+b]];
    if(l.i>=r.i||!(l.mask+r.mask))continue;
    halo.add(l);halo.add(r);
    edges.push({l,r,d:l.base.distanceTo(r.base),f:l.mask/(l.mask+r.mask)});
    if(l.mask)l.adj.push(r);
    if(r.mask)r.adj.push(l);
  }
  if(brush.fitSheet){
    const support=nodes.filter(v=>Math.abs(v.u)<2&&Math.abs(v.y)<125);
    for(const v of moving){
      v.sheet=sheetWeights(v,support,brush.fitOffset);
      for(const {n} of v.sheet)halo.add(n);
      v.normal=new Vector3(Math.sin(v.u),0,-Math.cos(v.u));
    }
  }
  const q=new Quaternion(),half=new Quaternion(),delta=new Vector3(),tmp=new Vector3();
  const stats={curvatureLimit:true,normalBasis:"posed-fan-v1",audit,ratios:{},peakShiftMM:0,fit:{},active:moving.map(v=>v.i)};
  function apply(frame){
    const flex=2*Math.acos(Math.min(1,Math.abs(joint.quaternion.w)));
    const contact=smooth(flex,.68,1.37),load=frame.weight*smooth(flex,.2,1.18)*brush.fitGain;
    if(!load)return;
    hip.getWorldQuaternion(q).multiply(half.identity().slerp(joint.quaternion,.5));
    for(const v of halo)mesh.getVertexPosition(v.i,v.p);
    for(const v of moving){
      v.start.copy(v.p);
      const guide=anatomicalTarget(v.u,v.y,brush,contact).applyQuaternion(q).multiplyScalar(.001*scale);
      // Include the measured local surface in the target to fair irregular
      // ridges left by skinning without flattening the joint contour.
      const fair=tmp.set(0,0,0);
      for(const n of v.adj)fair.add(n.p);
      if(v.adj.length)guide.addScaledVector(fair.divideScalar(v.adj.length).sub(v.start),brush.fitFair);
      if(v.sheet?.length){
        fair.set(0,0,0);
        for(const {n,w} of v.sheet)fair.addScaledVector(n.p,w);
        const normal=delta.copy(v.normal).applyQuaternion(q);
        const distance=MathUtils.clamp(fair.sub(v.start).dot(normal),-.003*scale,.003*scale);
        guide.addScaledVector(normal,distance*contact*brush.fitSheet);
      }
      v.target.copy(v.start).addScaledVector(guide,load*v.mask);
      const m=v.inverse.elements,mat=mesh.skeleton.boneMatrices;
      m.fill(0);
      for(let j=v.i*4;j<v.i*4+4;j++){
        const w=skinWeight.array[j],id=skinIndex.array[j];
        if(w)for(let c=0;c<3;c++)for(let b=0;b<3;b++)m[c*3+b]+=w*mat[id*16+4*c+b];
      }
      if(Math.abs(v.inverse.determinant())<1e-6)throw Error("膝窝蒙皮不可逆");
      v.inverse.invert();
    }
    for(const axis of "xyz")fitSurface(moving,axis);
    limitCreases(moving,contact*load,scale);
    for(let pass=0;pass<20;pass++){
      let worst=0;
      for(const {l,r,d,f} of edges){
        delta.subVectors(r.p,l.p);
        const dist=delta.length();
        if(dist<1e-9)throw Error("膝窝塌边");
        const limit=MathUtils.clamp(dist,.624*d,1.47*d);
        if(dist===limit)continue;
        worst=Math.max(worst,Math.abs(dist-limit));
        delta.multiplyScalar((dist-limit)/dist);
        l.p.addScaledVector(delta,f);r.p.addScaledVector(delta,f-1);
      }
      if(worst<1e-7)break;
    }
    for(const v of moving){
      delta.subVectors(v.p,v.start);
      stats.peakShiftMM=Math.max(stats.peakShiftMM,delta.length()*1000);
      tmp.fromBufferAttribute(position,v.i).add(delta.applyMatrix3(v.inverse));
      position.setXYZ(v.i,tmp.x,tmp.y,tmp.z);
    }
  }
  function inspect(i){
    stats.ratios[i+1]=sample(j=>mesh.getVertexPosition(j,tmp).toArray());
    let before=0,after=0;
    for(const v of moving){
      before+=v.start.distanceToSquared(v.target);
      after+=mesh.getVertexPosition(v.i,tmp).distanceToSquared(v.target);
    }
    const rms=x=>1000*Math.sqrt(x/moving.length);
    stats.fit[i+1]={beforeMM:rms(before),afterMM:rms(after)};
  }
  return {apply,stats,inspect};
}
