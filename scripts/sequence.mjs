import {surfaceNormals} from "./posed_normals.mjs";
import {panelMesh} from "./panel_mesh.mjs";
// One cycle includes a quiet interval on both ends. All secondary motion is
// integrated in chronological order, independent of the viewer's frame rate.
export const fps=30, last=90;
export const actions=["抬膝","半蹲"];
const ease=(t,a,b)=>{
  const u=Math.max(0,Math.min(1,(t-a)/(b-a)));
  return u*u*u*(10+u*(6*u-15));
};
export function requestFrame(label,index,poses,gain=1){
  const t=index/fps,lift=label==="抬膝";
  const cycle=(start,peak,release,finish)=>ease(t,start,peak)-ease(t,release,finish);
  const bend=lift?cycle(.29,1.08,1.49,2.36):cycle(.16,1.17,1.57,2.68);
  const angles={};
  for(const [key,xyz] of Object.entries(poses[label]))angles[key]=xyz.map(v=>v*bend);
  if(lift){
    // Move centre of mass over the support leg before unloading the left foot.
    const shift=cycle(.04,.70,2.04,2.84);
    // The locked ankle turns support-side adduction into lateral pelvis
    // travel. Keep the trunk above that ankle while the free leg swings.
    angles.HipR=[0,0,5.95*shift];
    angles.Spine=[3*bend,6*bend,3.2*shift];
    angles.Neck=[-2*bend,-4*bend,-2.5*shift];
    angles.KneeL[0]=poses[label].KneeL[0]*cycle(.28,1.01,1.57,2.34);
    angles.AnkleL[0]=-angles.HipL[0]-angles.KneeL[0]+13*bend*bend;
    const swing=cycle(.21,1.13,1.51,2.53);
    const follow=cycle(.28,1.2,1.56,2.63);
    angles.ShoulderL=[12*swing,0,1.5*shift];
    angles.ShoulderR=[-37*swing,0,-1.5*shift];
    angles.ElbowL=[-15*follow,0,0];
    angles.ElbowR=[-42*follow,0,0];
    angles.WristR=[9*follow,0,0];
  }else{
    const reach=cycle(.12,1.09,1.62,2.79);
    const follow=cycle(.18,1.18,1.68,2.86);
    for(const side of ["L","R"]){
      const sign=side==="L"?1:-1;
      angles["Shoulder"+side]=[(poses[label]["Shoulder"+side][0]-20)*reach,0,1.4*sign*reach];
      angles["Elbow"+side]=[-21*follow,0,0];
      angles["Wrist"+side]=[10*follow,0,0];
    }
    angles.Neck=[-11*bend,0,0];
  }
  const frame={index,fps,steps:120/fps,weight:cycle(0,.25,2.77,3),gain};
  if(lift)frame.release=cycle(.29,.86,1.77,2.36);
  return {angles,frame,phase:t<.15?"准备":t<(lift?1.08:1.17)?(lift?"提膝":"下蹲"):
    t<(lift?1.49:1.57)?"保持":t<(lift?2.36:2.68)?(lift?"落脚":"起身"):"回稳"};
}

// One binary track stores only deforming bind-space coordinates and joint
// transforms. Unmodified vertices, materials and skin weights stay in the GLB.
export const unit=.000004;
export function openTrack(bytes,motion){
  const size=new DataView(bytes).getUint32(0,true);
  const info=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,4,size)));
  const extra=info.pattern?panelMesh(motion,info.pattern):null;
  if(extra)motion.asset.add(extra);
  let offset=4+size;
  const parts=info.parts.map(({name,count})=>{
    const mesh=name==="SewnPanels"?extra:motion.meshes.find(m=>m.name===name);
    const ids=new Uint32Array(bytes,offset,count);
    offset+=4*count;
    const rest=mesh===extra?Float32Array.from(info.pattern.position):motion.rest(mesh).array;
    let correct=null;
    const sculpt=info.summary?.shape?.sculpt;
    // The track declares its normal basis. Older evidence remains replayable.
    const basis=info.summary.kneePose?.normalBasis;
    const posterior=sculpt?.anatomyFit&&["posed-fan-v1","posed-fan-v2","posed-fan-v3"].includes(basis);
    const pose=(sculpt?.posePSD||posterior)&&name==="Leg_L";
    if((pose||sculpt?.kneeFair>0||(sculpt?.kneeSling>0&&!sculpt?.deltaFair))&&/^Leg_[LR]$/.test(name)){
      const side=name.slice(-1),knee=motion.pivots["Knee"+side].y;
      const local=pose||sculpt.fibreProfile?motion.pivots["Knee"+side]:null;
      const scale=(motion.pivots["Hip"+side].y-knee)/.39;
      const low=posterior&&pose?Math.min(70,180*(knee-motion.pivots.AnkleL.y)/scale-3):null;
      const update=surfaceNormals(mesh,rest,knee,scale,local,low,basis==="posed-fan-v2"&&pose?info.summary.shape.inverse:null,basis==="posed-fan-v3"&&pose);
      correct=local?()=>{
        const w=Math.abs(motion.bones["Knee"+side].quaternion.w);
        const t=Math.max(0,Math.min(1,(2*Math.acos(Math.min(w,1))-.32)/.34));
        update(t*t*(3-2*t));
      }:update;
    }
    return {mesh,ids,rest,correct};
  });
  const data=new Int16Array(bytes,offset);
  if(info.frames.length*info.width!==data.length)throw Error("动作文件不完整");
  function show(index){
    const row=info.frames[index];
    if(!row)throw Error("动作帧超出范围");
    const bones=motion.bones;
    bones.Pelvis.position.fromArray(row.root);
    info.bones.forEach((name,i)=>bones[name].quaternion.fromArray(row.rotations,i*4));
    motion.asset.updateMatrixWorld(true);
    let at=index*info.width;
    for(const {mesh,ids,rest,correct} of parts){
      const step=mesh===extra?.000025:unit;
      const pos=mesh.geometry.attributes.position;
      for(let j=0;j<ids.length;j++){
        const i=ids[j]*3;
        pos.array[i]=rest[i]+data[at++]*step;
        pos.array[i+1]=rest[i+1]+data[at++]*step;
        pos.array[i+2]=rest[i+2]+data[at++]*step;
      }
      pos.needsUpdate=true;
      mesh.geometry.computeVertexNormals();
      correct?.();
    }
    return row;
  }
  motion.restore();
  return {info,show,dispose(){
    if(!extra)return;
    extra.removeFromParent();extra.geometry.dispose();extra.material.dispose();
  }};
}
