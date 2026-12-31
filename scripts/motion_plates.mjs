import {readAppearance} from "./knee_appearance.mjs";
import {deflateSync} from "node:zlib";
import {hitMap,tracePlate,fanSurface} from "./knee_inverse.mjs";
import {createHash} from "node:crypto";
import {armZones} from "./upper_limb.mjs";
import {zones} from "./limb_review.mjs";
// Orthographic inspection of the exact quantized playback meshes. No
// postprocessing or smoothing. Column 4 of the top isolates the rear rim.
import {PNG} from "pngjs";
import {Vector3,Matrix3,Quaternion} from "three";
import fs from "node:fs";
import path from "node:path";

const size=352;
export function surface(mesh){
  const {normal,skinIndex,skinWeight}=mesh.geometry.attributes;
  const p=new Vector3(),n=p.clone(),w=p.clone();
  const positions=new Float32Array(normal.count*3),normals=positions.slice();
  const rotations=mesh.skeleton.bones.map(b=>new Matrix3().setFromMatrix4(b.matrixWorld));
  for(let i=0;i<normal.count;i++){
    mesh.getVertexPosition(i,p).toArray(positions,3*i);
    n.set(0,0,0);
    for(let j=i*4;j<i*4+4;j++)if(skinWeight.array[j])
      n.addScaledVector(w.fromBufferAttribute(normal,i).applyMatrix3(rotations[skinIndex.array[j]]),skinWeight.array[j]);
    n.normalize().toArray(normals,i*3);
  }
  return {positions,normals,idx:mesh.geometry.index.array,name:mesh.name};
}
export function render(image,col,row,meshes,center,angle,width,reverse=false,hits=null){
  const co=Math.cos(angle*Math.PI/180),si=Math.sin(angle*Math.PI/180);
  const zbuf=new Float32Array(size*size).fill(-Infinity),scale=size/width;
  for(const {positions:p,normals:n,idx,name} of meshes){
    const editable=image.patch&&name==="Leg_L"?image.patch:null;
    const color=name==="Shorts"?[148,148,174]:name==="Bandeau"?[124,163,173]:name==="SewnPanels"?[83,132,110]:[241,210,196];
    const xyz=new Float32Array(p.length),light=new Float32Array(p.length/3);
    for(let i=0;i<p.length;i+=3){
      const x=p[i]-center.x,z=p[i+2]-center.z;
      xyz[i]=size/2+scale*(co*x+si*z);
      xyz[i+1]=size/2+scale*(center.y-p[i+1]);
      xyz[i+2]=co*z-si*x;
      const dot=reverse?
        (.58*co-.75*si)*n[i]-.32*n[i+1]+(.75*co+.58*si)*n[i+2]:
        (-.76*co-.37*si)*n[i]+.53*n[i+1]+(.37*co-.76*si)*n[i+2];
      light[i/3]=.43+.58*(dot+Math.sqrt(dot*dot+.035))*.5;
    }
    for(let j=0;j<idx.length;j+=3){
      const a=idx[j],b=idx[j+1],c=idx[j+2],x=xyz[3*a],y=xyz[3*a+1];
      const l=xyz[3*b],m=xyz[3*b+1],r=xyz[3*c],s=xyz[3*c+1];
      const lo=Math.max(0,Math.ceil(Math.min(x,l,r))),hi=Math.min(size-1,Math.max(x,l,r));
      const top=Math.max(0,Math.ceil(Math.min(y,m,s))),bottom=Math.min(size-1,Math.max(y,m,s));
      const det=(l-x)*(s-y)-(m-y)*(r-x);
      if(Math.abs(det)<1e-10||lo>hi)continue;
      for(let v=top;v<=bottom;v++)for(let u=lo;u<=hi;u++){
        const t=((u-x)*(s-y)-(v-y)*(r-x))/det,k=((l-x)*(v-y)-(m-y)*(u-x))/det,h=1-t-k;
        if(Math.min(h,t,k)<-1e-6)continue;
        const z=h*xyz[3*a+2]+t*xyz[3*b+2]+k*xyz[3*c+2],o=v*size+u;
        if(z<=zbuf[o])continue;
        zbuf[o]=z;
        if(hits){
          hits.face[o]=j/3;
          hits.t[o]=t;
          hits.k[o]=k;
          hits.z[o]=z;
        }
        const start=4*((row*(size+3)+v)*image.width+col*(size+3)+u);
        if(image.coverage)image.coverage[start/4]=editable&&(editable[a]||editable[b]||editable[c])?255:0;
        const intensity=h*light[a]+t*light[b]+k*light[c];
        for(let channel=0;channel<3;channel++)image.data[start+channel]=Math.min(255,Math.round(color[channel]*intensity));
      }
    }
  }
}
export function plates(motion,track,folder,kneeContext=false,kneeLighting=false){
  const top=motion.meshes.find(m=>m.name==="Bandeau");
  const frames=[21,40,61];
  const images=Object.fromEntries([...zones,...armZones,"chain","armChain","overall",...(top?["axilla"]:[])].map(k=>[k,null]));
  for(const key of Object.keys(images)){
    const img=images[key]=new PNG({width:size*4+9,height:key==="knee"&&kneeContext?(kneeLighting?size*9+24:size*6+15):size*3+6});
    for(let i=0;i<img.data.length;i+=4)img.data.writeUInt32BE(0xe7ebebff,i);
  }
  // Record separate visibility masks, never draw them on the judge's PNG.
  const pose=track.info.summary.kneePose;
  if([30,31].includes(pose?.repairVersion)){
    const patch=new Uint8Array(motion.meshes.find(m=>m.name==="Leg_L").geometry.attributes.position.count);
    for(const i of pose.active)patch[i]=1;
    for(const key of ["hip","thigh","patella","calf","knee","chain","overall"]){
      const img=images[key];
      img.patch=patch;
      img.coverage=Buffer.alloc(img.width*img.height);
    }
  }
  const lift=track.info.summary.label==="抬膝";
  for(const [row,index] of frames.entries()){
    track.show(index);
    const scene=motion.meshes.map(surface),extra=motion.asset.getObjectByName("SewnPanels");
    if(extra)scene.push(surface(extra));
    const get=name=>scene.find(m=>m.name===name);
    const joint=name=>motion.bones[name].getWorldPosition(new Vector3());
    const scale=(motion.pivots.HipL.y-motion.pivots.KneeL.y)/.39;
    const base=joint("HipL").lerp(joint("HipR"),.5);
    const pelvis=scene.filter(m=>/^(Leg_|Shorts|Torso|SewnPanels)/.test(m.name));
    const lower=scene.filter(m=>/^(Leg_|Shorts|Torso|Toe_|SewnPanels)/.test(m.name));
    const total=joint("Head").y+.26*scale;
    for(const [col,angle] of [0,-90,145,180].entries()){
      render(images.chain,col,row,lower,new Vector3(0,base.y*.54,base.z*.5),angle,1.23*scale);
      render(images.overall,col,row,scene,new Vector3(0,total/2,base.z*.5),angle,total+.14*scale);
    }
    // Frame the arm chain from the posed hand and shoulder extents.
    const tips=scene.filter(m=>m.name.startsWith("Finger_"));
    const chest=joint("Chest"),body=get("Torso");
    const arms=[body,...tips,...scene.filter(m=>["Bandeau","SewnPanels"].includes(m.name))];
    for(const [col,angle] of [0,-70,140,180].entries()){
      render(images.armChain,col,row,arms,chest,angle,1.08*scale);
    }
    for(const side of ["L","R"]){
      const leg=get("Leg_"+side),start=side==="L"?0:2,sign=side==="L"?-1:1;
      const foot=[leg,...scene.filter(m=>m.name.startsWith("Toe_"+side))];
      const hip=joint("Hip"+side),k=joint("Knee"+side),a=joint("Ankle"+side);
      const toes=new Vector3();
      let count=0;
      for(const {positions:v} of foot.slice(1))for(let i=0;i<v.length;i+=3){
        toes.x+=v[i];toes.y+=v[i+1];toes.z+=v[i+2];count++;
      }
      toes.divideScalar(count);
      const views=(key,meshes,origin,span,angles=[90,35])=>angles.forEach((d,j)=>
        render(images[key],start+j,row,meshes,origin,sign*d,span*scale));
      const sh=joint("Shoulder"+side),el=joint("Elbow"+side),wr=joint("Wrist"+side);
      const hand=tips.filter(m=>m.name.startsWith("Finger_"+side));
      const centerHand=new Vector3();
      let vertices=0;
      for(const {positions:v} of hand)for(let i=0;i<v.length;i+=3){
        centerHand.x+=v[i];centerHand.y+=v[i+1];centerHand.z+=v[i+2];vertices++;
      }
      centerHand.divideScalar(vertices).lerp(wr,.32);
      views("shoulder",arms,sh,.254,[38,132]);
      views("underarm",[body],sh.clone().lerp(chest,.47),.226,[44,145]);
      views("elbow",arms,el,.209,[84,151]);
      views("wrist",[body,...hand],wr,.179,[32,99]);
      views("fingers",[body,...hand],centerHand,.215,[18,156]);
      views("hip",pelvis,hip.clone().lerp(k,.23),.42,[90,145]);
      views("thigh",pelvis,hip.clone().lerp(k,.58),.45);
      views("patella",[leg],k,.231);
      views("calf",[leg],k.clone().lerp(a,.46),.455,[90,145]);
      views("achilles",foot,a.clone().lerp(k,.10),.285,[90,158]);
      views("ankle",foot,a,.272);
      views("arch",foot,a.clone().lerp(toes,.54),.315,[-90,-52]);
      views("toes",foot,toes,.177,[43,0]);
      if(lift&&side==="R")continue;
      const center=kneeCenter(motion,side);
      const angles=lift?[-90,-135,180,90]:side==="L"?[-90,-145]:[90,145];
      // Keep the original close-ups pixel for pixel. A second block
      // shows how the compressed fold meets the full calf and thigh.
      for(const [i,angle] of angles.entries()){
        const col=i+(side==="R"?2:0);
        render(images.knee,col,row,[leg],center,angle,.162);
        if(kneeContext)render(images.knee,col,row+3,[leg],center,angle,.47*scale);
        // A second fixed light reveals structures in the primary shadow.
        // No view, full-leg context or original illumination is replaced.
        if(kneeContext&&kneeLighting)render(images.knee,col,row+6,[leg],center,angle,.162,true);
      }
    }
    if(top){
      const shirt=get("Bandeau"),upper=[shirt,get("Torso"),...(extra?[get("SewnPanels")]:[])];
      const chest=motion.bones.Chest;
      for(const [col,angle] of [-104,-142,142,180].entries()){
        const center=chest.localToWorld(new Vector3([.08,.064,-.064,0][col],.036,-.028));
        render(images.axilla,col,row,col===3?[shirt]:upper,center,angle,col===3?.318:.30);
      }
    }
  }
  for(const [key,image] of Object.entries(images)){
    const bytes=PNG.sync.write(image);
    fs.writeFileSync(path.join(folder,key+".png"),bytes);
    if(image.coverage)fs.writeFileSync(path.join(folder,key+".coverage"),
      Buffer.concat([createHash("sha256").update(bytes).digest(),deflateSync(image.coverage)]));
  }
  return {frames,regions:Object.keys(images)};
}

function kneeCenter(motion,side){
      const center=motion.bones["Knee"+side].getWorldPosition(new Vector3());
      const rot=motion.bones["Hip"+side].getWorldQuaternion(new Quaternion())
        .multiply(new Quaternion().slerp(motion.bones["Knee"+side].quaternion,.5));
      center.add(new Vector3(0,0,-.039).applyQuaternion(rot));
  return center;
}

export function kneeLocator(motion,track){
  const mesh=motion.meshes.find(m=>m.name==="Leg_L");
  const image=new PNG({width:1417,height:3192}),fan=new PNG({width:1417,height:3192});
  for(let i=0;i<image.data.length;i+=4)image.data.writeUInt32BE(0xe7ebebff,i);
  const visual=[30,31].includes(track.info.summary.kneePose?.repairVersion);
  const maps=visual?[hitMap(),hitMap(),hitMap(),hitMap()]:{1:hitMap(),2:hitMap()};
  let evidence;
  for(const [row,index] of [21,40,61].entries()){
    track.show(index);
    const leg=surface(mesh),center=kneeCenter(motion,"L");
    const physical=row===1?fanSurface(leg,mesh):null;
    const scale=(motion.pivots.HipL.y-motion.pivots.KneeL.y)/.39;
    for(const [col,angle] of [-90,-135,180,90].entries()){
      render(image,col,row,[leg],center,angle,.162,false,row===1?maps[col]:null);
      render(image,col,row+3,[leg],center,angle,.47*scale);
      render(image,col,row+6,[leg],center,angle,.162,true);
      if(row===1&&maps[col]){
        render(fan,col,row,[physical],center,angle,.162);
        render(fan,col,row+6,[physical],center,angle,.162,true);
      }
    }
    if(row===1)evidence=tracePlate(motion,mesh,leg,image,maps,fan);
  }
  if(visual)evidence.appearance=readAppearance(image,maps,surface(mesh),motion.rest(mesh),motion.pivots.KneeL,(motion.pivots.HipL.y-motion.pivots.KneeL.y)/.39);
  evidence.image=createHash("sha256").update(PNG.sync.write(image)).digest("hex");
  return evidence;
}
