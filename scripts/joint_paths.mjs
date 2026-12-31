// Pose-dependent surface guides. These are material paths on the character,
// not segmented muscles. Coordinates are normalized to a 390 mm thigh.
import {Quaternion,Matrix4,Vector3,MathUtils} from "three";
const round=x=>Math.round(x*1e5)/1e5;
const bell=x=>Math.exp(-x*x);
const zero=()=>new Quaternion(0,0,0,0);
function accumulate(q,p,w){
  q.set(q.x+p.x*w,q.y+p.y*w,q.z+p.z*w,q.w+p.w*w);
}
export function rigidPair(matrix){
  const r=new Quaternion().setFromRotationMatrix(matrix).normalize(),m=matrix.elements;
  const d=new Quaternion(m[12]/2,m[13]/2,m[14]/2,0).multiply(r);
  return {r,d};
}
export function blendPoint(p,pairs,weights){
  const r=zero(),d=zero(),base=pairs[weights.indexOf(Math.max(...weights))].r;
  for(let i=0;i<pairs.length;i++){
    const q=pairs[i],w=q.r.dot(base)<0?-weights[i]:weights[i];
    accumulate(r,q.r,w);accumulate(d,q.d,w);
  }
  const length=r.length();
  if(!(length>1e-7))throw Error("蒙皮刚性混合奇异");
  r.normalize();
  // The component of the dual part parallel to r is scalar after
  // multiplication by its conjugate and drops out of the translation.
  const t=d.multiply(r.clone().conjugate());
  return p.clone().applyQuaternion(r).addScaledVector(new Vector3(t.x,t.y,t.z),2/length);
}
function compareSkin(mesh,anchors,mm){
  const {skinIndex,skinWeight}=mesh.geometry.attributes;
  const {bones,boneInverses}=mesh.skeleton;
  const m=new Matrix4(),cache=new Map();
  let sum=0,max=0;
  for(const v of anchors){
    const pairs=[],weights=[];
    for(let j=v.i*4;j<v.i*4+4;j++){
      const id=skinIndex.array[j],w=skinWeight.array[j];
      if(!w)continue;
      if(!cache.has(id)){
        m.multiplyMatrices(bones[id].matrixWorld,boneInverses[id])
          .premultiply(mesh.bindMatrixInverse).multiply(mesh.bindMatrix);
        cache.set(id,rigidPair(m));
      }
      pairs.push(cache.get(id));weights.push(w);
    }
    const d=blendPoint(v.base,pairs,weights).distanceTo(mesh.applyBoneTransform(v.i,v.base.clone()))*mm;
    sum+=d*d;max=Math.max(max,d);
  }
  return {samples:anchors.length,rmsMM:round(Math.sqrt(sum/anchors.length)),maxMM:round(max)};
}
export function pathModel(motion,mesh,all,mm){
  const anchors=[];
  const route=(sign,knots)=>knots.map(([h,u])=>{
    const cost=v=>((v.u-sign*u)*45)**2+(v.y-h)**2;
    const best=all.reduce((a,b)=>cost(a)<cost(b)?a:b);
    if(cost(best)>100)throw Error("腘窝途经点超出网格覆盖范围");
    anchors.push(best);
    return best;
  });
  const posterior=[[64,.49],[38,.61],[12,.72],[-10,.78],[-34,.84]];
  const calf=[[19,.62],[-4,.56],[-26,.43],[-45,.38],[-64,.34]];
  const paths={inner:route(-1,posterior),outer:route(1,posterior),
               calfInner:route(-1,calf),calfOuter:route(1,calf)};
  if(new Set(anchors).size!==anchors.length)throw Error("膝后路径点重合");
  function state(){
    const angle=k=>round(2*Math.acos(Math.min(1,Math.abs(motion.bones[k].quaternion.w)))*180/Math.PI);
    const lengths={};
    for(const [name,pts] of Object.entries(paths)){
      const arc=key=>pts.slice(1).reduce((sum,v,i)=>sum+v[key].distanceTo(pts[i][key])*mm,0);
      const rest=arc("base"),posed=arc("ref");
      if(!(rest>0&&posed>0))throw Error("组织路径退化");
      lengths[name]={rest:round(rest),posed:round(posed),shortening:round(1-posed/rest)};
    }
    return {angles:{hip:angle("HipL"),knee:angle("KneeL"),ankle:angle("AnkleL")},
      lengths,skin:compareSkin(mesh,anchors,mm)};
  }
  return {state,ids:Object.fromEntries(Object.entries(paths).map(([k,pts])=>[k,pts.map(v=>v.i)]))};
}

// Penalise displacement differences more along longitudinal material
// edges. No transfer across disconnected skin or through the patch rim.
export function guideShift(active,state,load,contact,view){
  const clamp=MathUtils.clamp;
  const travel=key=>clamp(state.lengths[key].rest-state.lengths[key].posed,0,22);
  const inner=travel("inner"),outer=travel("outer");
  const inside=travel("calfInner"),outside=travel("calfOuter");
  const notch=view.medial.peaks[0];
  // Keep the distal tendon support away from an observed medial pinch.
  const distal=notch&&notch.u<-.35?clamp(notch.h-20,-20,0):0;
  for(const v of active){
    const m=v.muscle,{u,y}=v;
    const a=bell((y-distal+inner*.45)/32)*bell(m.rails.inner.transverse/1.08);
    const b=bell((y-19-outer*.45)/39)*bell(m.rails.outer.transverse/1.17);
    const lower=(inside*bell((u+.38)/.36)*bell((y+40-inside*.35)/24)+
                 outside*bell((u-.4)/.35)*bell((y+47-outside*.32)/23))*.043;
    const d=clamp(m.indent,-2,2);
    const release=Math.tanh(d/1.4)*(.98*m.pinch+.56*m.focus);
    m.rawShift=load*((a*(1.22+.035*inner)+b*(1.05+.034*outer))*(.62+.38*contact)+
      lower+release+.45*v.field.fair*Math.tanh(d));
    m.returnWeight=(1-.59*m.pinch)*(.64+.36*m.tissue);
    m.anchor=m.rawShift;
  }
  for(let step=0;step<6;step++){
    for(const v of active){
      let w=1,total=v.muscle.anchor;
      for(const n of v.adj){
        if(!n.mask)continue;
        const longitudinal=Math.abs(v.y-n.y)>.9;
        const weight=(longitudinal?2.5:.35)*Math.min(2,.002/v.base.distanceTo(n.base));
        w+=weight;total+=weight*n.muscle.rawShift;
      }
      v.muscle.prox=total/w;
    }
    for(const v of active)v.muscle.rawShift=v.muscle.prox;
  }
}

// Local, pose-space correction of a traced pit-surface spike. Solve on the
// original ring graph, not a screen-space blur. Arc lengths are frozen during
// the Jacobi solve; reproject volume once after the solve.
export function releaseFold(active,focus,load,mm,rim){
  const center=active.find(v=>v.i===focus);
  if(!center)throw Error("折点不在已核验的膝后区域");
  const rows=[];
  for(const v of active){
    const r=bell((v.u-center.u)/.45)*bell((v.y-center.y)/21);
    if(r<.005||rim.has(v)||v.mask<.2||v.adj.size!==4)continue;
    const ring=[...v.adj].sort((a,b)=>a.y-b.y);
    const a=ring[0],b=ring[3];
    if(!(a.mask&&b.mask&&a.y<v.y&&v.y<b.y)||Math.max(Math.abs(v.u-a.u),Math.abs(v.u-b.u))>.12)continue;
    const l=a.ref.distanceTo(v.ref),h=b.ref.distanceTo(v.ref);
    const t=l/(l+h);
    const chord=a.ref.clone().lerp(b.ref,t).sub(v.ref).dot(v.axis)*mm;
    const factor=.6*v.mask*v.mask;
    rows.push({v,a,b,t,chord,factor,initial:v.muscle.rawShift,gain:load*r*.78});
  }
  const shift=v=>rim.has(v)?0:.6*v.mask*v.mask*v.muscle.rawShift;
  for(let pass=0;pass<10;pass++){
    for(const row of rows){
      const {a,b,v,chord,t,initial,factor,gain}=row;
      const q=chord+(1-t)*shift(a)*v.axis.dot(a.axis)+t*shift(b)*v.axis.dot(b.axis);
      row.next=initial+gain*MathUtils.clamp(q/factor-initial,-.55,.55);
    }
    for(const row of rows)row.v.muscle.rawShift=row.next;
  }
}
