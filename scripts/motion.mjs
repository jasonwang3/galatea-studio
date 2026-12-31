import {physicsSolver} from "./physics.mjs";
// Galatea rigs have metre-space, Y-up vertices, identity bind rotations and no mesh transforms.
// The desktop preview and the offline rig artist run exactly the same solver.
import {Vector3, Quaternion, Matrix3, MathUtils} from "three";

const sides=["L","R"];
const point=bone=>bone.getWorldPosition(new Vector3());
const orientation=bone=>bone.getWorldQuaternion(new Quaternion());
const smooth=t=>MathUtils.smoothstep(t,0,1);
export const defaults={hip:.17,knee:.18};
export const support=label=>label==="抬膝"?"R":label==="迈步"?"L":"LR";

function orient(bone,world){
  bone.quaternion.copy(orientation(bone.parent).invert().multiply(world));
  bone.updateMatrixWorld(true);
}
function aim(bone,child,target){
  const p=point(bone);
  const delta=new Quaternion().setFromUnitVectors(point(child).sub(p).normalize(),target.clone().sub(p).normalize());
  orient(bone,delta.multiply(orientation(bone)));
}

// Two-link IK. Use the requested knee as pole, retaining limb lengths even outside reach.
function reach({hip,knee,ankle},target,rotation){
  const h=point(hip), k=point(knee), axis=target.clone().sub(h);
  const a=knee.position.length(),b=ankle.position.length();
  const d=MathUtils.clamp(axis.length(),Math.abs(a-b)+1e-7,a+b-1e-7);
  axis.normalize();
  const pole=k.sub(h).projectOnPlane(axis);
  if(pole.lengthSq()<1e-10)pole.set(0,0,1).projectOnPlane(axis);
  const along=(a*a-b*b+d*d)/(2*d);
  const bend=Math.sqrt(Math.max(0,a*a-along*along));
  aim(hip,knee,h.clone().addScaledVector(axis,along).addScaledVector(pole.normalize(),bend));
  aim(knee,ankle,h.addScaledVector(axis,d));
  orient(ankle,rotation);
}

// Convert world-space corrective displacements back through the *actual* blended skin.
// Rebuild from neutral each frame so toggling and scrubbing never accumulate offsets.
function sculpt(mesh,neutral,bones,pivots,{hip,knee,muscleBlend=0,kneePose=null}){
  const blend=MathUtils.clamp(muscleBlend,0,1);
  const {position,skinWeight,skinIndex}=mesh.geometry.attributes;
  const {boneMatrices, bones:joints}=mesh.skeleton;
  const leg=mesh.name.startsWith("Leg_"), side=mesh.name.slice(-1);
  const hipY=pivots.HipL.y, kneeY=leg?pivots["Knee"+side].y:0;
  const pelvisQ=orientation(bones.Pelvis), thighQ=leg&&orientation(bones["Hip"+side]);
  const matrix=new Matrix3(), p=new Vector3(), delta=new Vector3(), r=new Vector3(), tmp=new Vector3();
  const arc=new Quaternion(), radial=new Vector3();
  const indices=skinIndex.array, weights=skinWeight.array;
  const lower=joints.map(b=>/^(Knee|Ankle)/.test(b.name));
  const left=joints.map(b=>/^HipL$/.test(b.name)),right=joints.map(b=>/^HipR$/.test(b.name));
  // Blend the circular path of a muscle around its pivot with linear skinning.
  function correct(key,w,old,mix){
    const q=bones[key].quaternion;
    if((!w&&!old)||Math.abs(q.w)>1-1e-12)return;
    r.copy(p).sub(pivots[key]);
    arc.identity().slerp(q,w);
    delta.addScaledVector(tmp.copy(r).applyQuaternion(arc).sub(r),mix);
    delta.addScaledVector(tmp.copy(r).applyQuaternion(q).sub(r),(1-mix)*w-old);
  }
  for(let i=0;i<position.count;i++){
    p.fromBufferAttribute(neutral,i);
    const {x,y,z}=p;
    const atKnee=leg&&Math.abs(y-kneeY)<knee;
    if(!atKnee && (y<hipY-.21||y>hipY+hip))continue;
    let l=0,h=0,k=0;
    const m=matrix.elements;
    m.fill(0);
    for(let j=4*i;j<4*i+4;j++){
      const w=weights[j],id=indices[j];
      if(!w)continue;
      if(left[id])l+=w;
      if(right[id])h+=w;
      if(lower[id])k+=w;
      for(let c=0;c<3;c++)for(let row=0;row<3;row++)m[c*3+row]+=w*boneMatrices[id*16+c*4+row];
    }
    delta.set(0,0,0);
    if(atKnee){
      const key="Knee"+side,t=(y-kneeY)/knee,w=smooth(.5-.5*t);
      // The virtual half-angle joint transports the two posterior bands
      // separately. Encode its displacement through the original skin
      // Jacobian so GLB weights, IK and unbent frames remain identical.
      let guide=w,mix=.8;
      if(kneePose&&side==="L"){
        const joint=pivots[key],u=Math.atan2(x-joint.x,joint.z-z);
        const active=smooth((1-bones[key].quaternion.w**2)/.37)*
          (1-smooth((Math.abs(t)-.22)/.37))*(1-smooth((Math.abs(u)-.94)/.55));
        const shift=.013*kneePose.poseTilt*Math.tanh(2*u)/knee;
        guide+=active*kneePose.poseWeight*(smooth(.5-.5*(t-shift)*1.19)-w);
        mix-=active*kneePose.poseArc*Math.exp(-((t/.27)**2));
      }
      correct(key,guide,k,mix);
      // Quadriceps above the patella and calf below the fold, fading at both ends.
      arc.identity().slerp(bones[key].quaternion,guide);
      const flex=1-bones[key].quaternion.w**2;
      radial.set(x-pivots[key].x,0,z-pivots[key].z);
      // Blend across the flanks so flexion never draws a hard seam along
      // the quadriceps or the calf. Keep prior tracks unchanged at zero.
      const gain=radial.z*t>0?1:.25;
      const soft=.25+.75*smooth(.5+Math.sign(t)*radial.z/(.32*knee));
      const belly=Math.sin(Math.PI*t)**2*(gain+blend*(soft-gain));
      delta.addScaledVector(radial.normalize().applyQuaternion(arc),.007*flex*belly);
      delta.applyQuaternion(thighQ);
    }else{
      // Exclude arms passing the waist. The shorts and underlying skin share one field.
      if(mesh.name==="Torso"&&Math.abs(x)>.21)continue;
      const top=pivots.Pelvis.y+.0589;
      const free=smooth((top-y)/(hip+.106))*
        (1-.055*smooth((y-hipY+.20)/.066)*Math.exp(-((x/.05)**2+((y-hipY+.07)/.09)**2)));
      const split=smooth((hipY-.052-y)/.145);
      const share=smooth(.5+.5*x/.081)*(1-split)+(x>0?split:0);
      correct("HipL",free*share,l,.7);
      correct("HipR",free*(1-share),h,.7);
      delta.applyQuaternion(pelvisQ);
    }
    if(delta.lengthSq()<1e-18||Math.abs(matrix.determinant())<1e-5)continue;
    p.add(delta.applyMatrix3(matrix.invert()));
    position.setXYZ(i,p.x,p.y,p.z);
  }
  position.needsUpdate=true;
  mesh.geometry.computeVertexNormals();
}

export function createMotion(asset){
  const bones={}, pivots={},meshes=[],original=new Map(),legs=[];
  asset.updateMatrixWorld(true);
  asset.traverse(o=>{
    if(o.isBone){bones[o.name]=o;pivots[o.name]=point(o);}
    if(o.isSkinnedMesh){
      meshes.push(o);
      if(["Shorts","Bandeau","Torso","Leg_L","Leg_R"].includes(o.name)||/^(Toe|Finger)_/.test(o.name)){
        const {position,normal}=o.geometry.attributes;
        original.set(o,{position:position.clone(),normal:normal.clone()});
      }
    }
  });
  const rest=m=>original.get(m)?.position||m.geometry.attributes.position;
  const root=bones.Pelvis, origin=root.position.clone();
  for(const side of sides){
    const foot=[],ankle=bones["Ankle"+side],anchor=point(ankle);
    let floor=Infinity;
    for(const mesh of meshes){
      if(mesh.name!=="Leg_"+side&&!mesh.name.startsWith("Toe_"+side))continue;
      const p=rest(mesh);
      for(let i=0;i<p.count;i++){
        if(p.getY(i)>anchor.y*.48)continue;
        const v=new Vector3().fromBufferAttribute(p,i);
        floor=Math.min(floor,v.y);
        foot.push({mesh,i,v});
      }
    }
    if(!foot.length)throw Error("无法采样脚底");
    legs.push({side,hip:bones["Hip"+side],knee:bones["Knee"+side],ankle,anchor,foot,floor});
  }
  // Sample opposing thigh/shin envelopes. Allow neutral contact, including close stances.
  const probes=[];
  for(const [from,to,radii] of [["Hip","Knee",[.118,.111,.099,.092]],["Knee","Ankle",[.087,.085,.066,.058]]]){
    for(const [i,radius] of radii.entries()){
      const t=(i+1)/4;
      const at=(get,s)=>get(from+s).lerp(get(to+s),t);
      const gap=get=>at(get,"L").distanceTo(at(get,"R"));
      const limit=Math.min(radius,gap(key=>pivots[key].clone())-.001);
      probes.push(()=>limit-gap(key=>point(bones[key])));
    }
  }
  const overlap=()=>Math.max(0,...probes.map(p=>p()));
  function contact(leg){
    let low=Infinity,drift=0;
    const p=new Vector3();
    for(const {mesh,i,v} of leg.foot){
      mesh.getVertexPosition(i,p);
      low=Math.min(low,p.y);
      if(v.y<leg.floor+.012)drift=Math.max(drift,p.distanceTo(v));
    }
    return {height:low-leg.floor,drift};
  }
  let dirty=false,solver;
  function apply(angles,{locks="",muscle=true,collision=true,tissue=false,cloth=false,params=defaults,frame,beforeTissue}={}){
    root.position.copy(origin);
    for(const [key,b] of Object.entries(bones))b.rotation.set(...(angles[key]||[0,0,0]).map(MathUtils.degToRad),"XYZ");
    if(dirty)restore();
    dirty=false;
    asset.updateMatrixWorld(true);
    const locked=legs.filter(l=>locks.includes(l.side));
    // Translate the pelvis first to preserve symmetric flexion. Project unreachable
    // targets onto the two reach spheres before solving the individual legs.
    // Read both feet before moving the root. getWorldPosition updates parents.
    const correction=new Vector3();
    for(const l of locked)correction.addScaledVector(l.anchor.clone().sub(point(l.ankle)),1/locked.length);
    root.position.add(correction);
    root.updateMatrixWorld(true);
    for(let pass=0;pass<4;pass++)for(const l of locked){
      const offset=l.anchor.clone().sub(point(l.hip));
      const excess=offset.length()-l.knee.position.length()-l.ankle.position.length();
      if(excess>0){
        root.position.addScaledVector(offset.normalize(),excess+.000001);
        root.updateMatrixWorld(true);
      }
    }
    for(const l of locked)reach(l,l.anchor,new Quaternion());
    // Pin the unloaded foot during weight transfer, then release it gradually.
    // Without this constraint its sole follows the pelvis sideways before lift-off.
    if(frame?.release!=null && frame.release<1){
      const l=legs[0],q=orientation(l.ankle);
      const target=l.anchor.clone().lerp(point(l.ankle),frame.release);
      target.y=Math.max(target.y,l.anchor.y+.003*frame.release);
      reach(l,target,new Quaternion().slerp(q,frame.release));
    }
    let adjustments=0;
    // A floor correction can move the knee into the other leg. Re-test both
    // constraints after each pass, leaving any residual visible to the user.
    for(let cycle=0;collision&&cycle<3;cycle++){
      const start=adjustments;
      for(let pass=0;pass<5 && overlap()>.0001;pass++){
        const angle=Math.min(.06,overlap()*1.9);
        for(const l of legs){
          if(locked.length===1&&locked.includes(l))continue;
          const turn=new Quaternion().setFromAxisAngle(new Vector3(0,0,l.side==="L"?1:-1),angle);
          l.hip.quaternion.premultiply(turn);
          l.hip.updateMatrixWorld(true);
          if(locked.includes(l))reach(l,l.anchor,new Quaternion());
        }
        adjustments++;
      }
      for(const l of legs){
        if(locked.includes(l))continue;
        for(let pass=0;pass<3;pass++){
          const depth=-contact(l).height;
          if(depth < (frame?.release != null ? .000001 : .0001))break;
          const target=point(l.ankle);
          target.y+=depth;
          reach(l,target,orientation(l.ankle));
          adjustments++;
        }
      }
      if(adjustments===start)break;
    }
    if(muscle && legs.some(l=>[l.hip,l.knee].some(b=>Math.abs(b.quaternion.w)<1-1e-10))){
      for(const [mesh,attrs] of original){
        mesh.skeleton.update();
        if(mesh.name!=="Bandeau"&&!/^(Toe|Finger)_/.test(mesh.name))sculpt(mesh,attrs.position,bones,pivots,params);
      }
      dirty=true;
    }
    beforeTissue?.();
    let physics=null;
    if((tissue||cloth)&&(frame||legs.some(l=>[l.hip,l.knee].some(b=>Math.abs(b.quaternion.w)<1-1e-10)))){
      for(const mesh of original.keys())mesh.skeleton.update();
      solver??=physicsSolver(meshes,rest,pivots);
      dirty=true;
      physics=solver(tissue,cloth,params.strength??1,frame,params.kneePose);
    }
    return {physics,adjustments,overlap:overlap(),feet:Object.fromEntries(legs.map(l=>[l.side,contact(l)]))};
  }
  function restore(){
    for(const [mesh,attrs] of original){
      for(const name of ["position","normal"]){
        const a=mesh.geometry.attributes[name];
        a.array.set(attrs[name].array);
        a.needsUpdate=true;
      }
    }
    dirty=true;
  }
  return {apply,rest,pivots,meshes,bones,asset,restore};
}

// Keep material edge IDs fixed across poses. Only count each original quad edge once.
export function sampleEdges({meshes,pivots,rest},key,include,radius=.115){
  const edges=[],pivot=pivots[key],a=new Vector3(),b=new Vector3();
  for(const mesh of meshes){
    if(!mesh.userData.quadPairs)continue;
    const ids=mesh.geometry.index.array,position=rest(mesh);
    for(let i=0;i<ids.length;i+=6){
      const q=[ids[i],ids[i+1],ids[i+2],ids[i+5]];
      for(let k=0;k<4;k++){
        const u=q[k],v=q[(k+1)%4];
        if(u>=v||a.fromBufferAttribute(position,u).distanceToSquared(pivot)>radius**2)continue;
        const d=a.distanceTo(b.fromBufferAttribute(position,v));
        if(d>.001&&(!include||include(mesh,a,b,pivot)))edges.push([mesh,u,v,d]);
      }
    }
  }
  return edges;
}
export function strain(edges,mark){
  const a=new Vector3(),b=new Vector3();
  let min=Infinity,max=0,flags=0,sum=0;
  for(const [mesh,u,v,d] of edges){
    mesh.getVertexPosition(u,a);
    mesh.getVertexPosition(v,b);
    const ratio=a.distanceTo(b)/d;
    sum+=(ratio-1)**2;
    min=Math.min(min,ratio);
    max=Math.max(max,ratio);
    if(ratio>1.5||ratio<.6){flags++;mark?.(a,ratio);}
  }
  return {min,max,flags,count:edges.length,rms:Math.sqrt(sum/edges.length)};
}
