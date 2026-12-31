import {plates,kneeLocator} from "./motion_plates.mjs";
import {requestFrame,last,fps} from "./sequence.mjs";
import {repairProbe} from "./repair_probe.mjs";
import {bake} from "./bake.mjs";
import {openTrack} from "./sequence.mjs";
import {posedGLB} from "./pose_export.mjs";
import {garmentCrossings} from "./garment_check.mjs";
import fs from "node:fs";
import {Vector3} from "three";
import {GLTFLoader} from "three/addons/loaders/GLTFLoader.js";
import {createMotion,defaults,sampleEdges,strain,support} from "./motion.mjs";
import crossings from "./mesh_intersections.cjs";

// Strip texture references in the temporary input buffer. Geometry is unchanged.
async function readModel(path){
  const raw=fs.readFileSync(path);
  const n=raw.readUInt32LE(12),doc=JSON.parse(raw.subarray(20,20+n));
  for(const m of doc.materials)delete m.pbrMetallicRoughness.baseColorTexture;
  if(doc.buffers.some(b=>b.uri)||doc.images?.some(i=>i.uri))throw Error("需要内嵌资源");
  const meta=Buffer.from(JSON.stringify(doc));
  if(meta.length>n)throw Error("模型头部长度错误");
  raw.fill(32,20,20+n);
  meta.copy(raw,20);
  return (await new GLTFLoader().parseAsync(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.length),"")).scene;
}

function intersections(motion){
  const counts={},parts={},p=new Vector3();
  for(const mesh of motion.meshes){
    if(!["Shorts","Leg_L","Leg_R","Torso"].includes(mesh.name))continue;
    const pos=new Float32Array(mesh.geometry.attributes.position.count*3);
    for(let i=0;i<pos.length;i+=3)mesh.getVertexPosition(i/3,p).toArray(pos,i);
    const part={pos,index:mesh.geometry.index.array,rest:motion.rest(mesh).array};
    parts[mesh.name]=part;
    counts[mesh.name]=crossings(part);
  }
  counts.fabricBody=garmentCrossings(parts);
  return counts;
}

async function run(){
  const motion=createMotion(await readModel(process.argv[2]));
  const poses=JSON.parse(fs.readFileSync(0,"utf8"));
  if(poses.kinematics){
    const {label,params}=poses;
    const frames=Array.from({length:last+1},(_,i)=>{
      const {angles,frame}=requestFrame(label,i,poses.poses);
      motion.apply(angles,{locks:support(label),params,frame,muscle:false});
      const rotations=Object.fromEntries(Object.entries(motion.bones).map(([key,b])=>
        [key,b.rotation.toArray().slice(0,3)]));
      return {rotations,root:motion.bones.Pelvis.position.toArray(),release:frame.release??0};
    });
    const joints=Object.fromEntries(Object.entries(motion.pivots).map(([k,p])=>[k,p.toArray()]));
    const areas={},feet={};
    for(const side of ["L","R"]){
      const leg=motion.rest(motion.meshes.find(m=>m.name==="Leg_"+side));
      for(const [key,a,b] of [["femur","Hip","Knee"],["tibia","Knee","Ankle"]]){
        const samples=[];
        for(const f of [.24,.37,.50,.63,.76]){
          const y=(1-f)*joints[a+side][1]+f*joints[b+side][1];
          const xs=[],zs=[];
          for(let j=0;j<leg.count;j++)if(Math.abs(leg.getY(j)-y)<.006){
            xs.push(leg.getX(j));zs.push(leg.getZ(j));
          }
          if(!xs.length)throw Error("缺少腿部截面");
          samples.push(Math.PI/4*(Math.max(...xs)-Math.min(...xs))*(Math.max(...zs)-Math.min(...zs)));
        }
        areas[key+"_"+side.toLowerCase()]=samples.reduce((a,b)=>a+b)/samples.length;
      }
      const toes=[];
      for(const mesh of motion.meshes)if(mesh.name==="Leg_"+side||mesh.name.startsWith("Toe_"+side)){
        const data=motion.rest(mesh);
        for(let j=0;j<data.count;j++)if(data.getY(j)<joints["Ankle"+side][1])toes.push(data.getZ(j));
      }
      feet[side]=Math.max(...toes)-Math.min(...toes);
    }
    return {fps,frames,profile:{joints,areas,feet}};
  }
  if(process.argv[4]==="sequence"){
    if(process.argv[5])poses.boundaryBytes=fs.readFileSync(process.argv[5]);
    if(process.argv[6])poses.targetBytes=fs.readFileSync(process.argv[6]);
    let {summary,bytes}=bake(motion,poses);
    if([28,29,30,31].includes(summary.kneePose?.repairVersion)){
      // Re-open the exact quantized track. Do not sample an unquantized
      // preview, rerun dynamics or rescale the review images.
      const replay=createMotion(await readModel(process.argv[2]));
      const track=openTrack(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),replay);
      const measured=kneeLocator(replay,track);
      summary.kneePose.projection=measured;
      if(!poses.targetBytes){
        summary.shape.inverse=measured;
        const mesh=replay.meshes.find(m=>m.name==="Leg_L");
        const probe=repairProbe(replay,{mesh,index:mesh.geometry.index.array},
          summary.shape.sculpt,{},null,measured);
        for(const i of [21,40,61]){
          track.show(i);
          const sample=summary.kneePose.probes[i+1];
          sample.surface=probe.measureReference(i);
          // The earlier sensitivity measurements used the generic field.
          // Do not compare their residuals to the new image-based field.
          for(const effect of Object.values(sample.effects))delete effect.surface;
        }
      }
      const body=bytes.subarray(4+bytes.readUInt32LE(0));
      const meta=Buffer.from(JSON.stringify({...track.info,summary}));
      const length=Math.ceil(meta.length/4)*4;
      const head=Buffer.alloc(length+4,32);
      head.writeUInt32LE(length);meta.copy(head,4);
      bytes=Buffer.concat([head,body]);
    }
    fs.writeFileSync(process.argv[3],bytes);
    return summary;
  }
  if(process.argv[3]){
    const {angles,options}=poses;
    if(process.argv[4]){
      const bytes=fs.readFileSync(process.argv[4]);
      const track=openTrack(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),motion);
      if(poses.volumeForecast){
        const {summary}=track.info,shape=summary.shape,mesh=motion.meshes.find(m=>m.name==="Leg_L");
        if(![29,30,31].includes(shape.sculpt.repairVersion)||!shape.inverse?.valid)throw Error("缺少肌腹参考曲面");
        const probe=repairProbe(motion,{mesh,index:mesh.geometry.index.array},
          {...shape.sculpt,volumeResample:1,crestRelease:poses.crestRelease,pitFocus:poses.pitFocus},{},null,shape.inverse);
        const evidence={};
        for(const i of [21,40,61]){
          track.show(i);
          evidence[i+1]=probe.measureReference(i);
        }
        if(Number.isInteger(poses.pitFace)&&poses.pitFace>=0){
          const j=3*poses.pitFace;
          evidence[41].faceIds=Array.from(mesh.geometry.index.array.slice(j,j+3));
        }
        return evidence;
      }
      if(poses.locateKnee)return kneeLocator(motion,track);
      if(poses.plateDir)return plates(motion,track,poses.plateDir,poses.kneeContext,poses.kneeLighting);
      const row=track.show(poses.index);
      poses.angles=row.angles;
      poses.options=track.info.summary;poses.dynamics=row.dynamics;
    }else motion.apply(angles,options);
    fs.writeFileSync(process.argv[3],posedGLB(fs.readFileSync(process.argv[2]),motion,poses));
    return {saved:true};
  }
  const samples=Object.fromEntries(["HipL","HipR","KneeL","KneeR"].map(key=>[key,sampleEdges(motion,key)]));
  // Distinguish the actual leg surface from the clothing and the opposite knee.
  samples.thighL=sampleEdges(motion,"HipL",mesh=>mesh.name==="Leg_L");
  samples.kneeBackL=sampleEdges(motion,"KneeL",(mesh,a,b,pivot)=>
    mesh.name==="Leg_L"&&a.z<pivot.z&&b.z<pivot.z);
  samples.shorts=sampleEdges(motion,"Pelvis",mesh=>mesh.name==="Shorts",Infinity);
  for(const side of ["L","R"]){
    samples["leg"+side]=sampleEdges(motion,"Knee"+side,(mesh,a,b,pivot)=>
      mesh.name==="Leg_"+side&&a.y>pivot.y-.25,Infinity);
  }
  const targets=["抬膝","半蹲","迈步"];
  function check(name,params,verify=false,simulate=true){
    const locks=support(name);
    const result=motion.apply(poses[name],params?{locks,params,tissue:simulate,cloth:simulate}:{muscle:false,collision:false});
    const drift=Math.max(...[...locks].map(s=>result.feet[s].drift));
    const penetration=Math.max(0,...Object.values(result.feet).map(f=>-f.height));
    const joints={};
    if(targets.includes(name)){
      for(const [key,edges] of Object.entries(samples)){
        const row=strain(edges);
        if(!row.count||!Number.isFinite(row.min+row.max))throw Error("关节采样失败");
        joints[key]=row;
      }
      if(verify)result.crossings=intersections(motion);
    }
    return {...result,locks,drift,penetration,joints};
  }
  function score(rows){
    let cost=0;
    for(const row of rows){
      cost+=100*(row.drift+row.penetration+row.overlap);
      for(const j of Object.values(row.joints)){
        cost+=Math.abs(Math.log(Math.max(j.min,1e-8)))+Math.abs(Math.log(j.max))+20*j.flags/j.count;
      }
    }
    if(!Number.isFinite(cost))throw Error("姿势计算失败");
    return cost;
  }
  const before=Object.fromEntries(Object.keys(poses).map(name=>[name,check(name,null)]));
  const trials=[{hip:.155,knee:.165,strength:1},defaults,{...defaults,strength:.55}].map(params=>{
    const rows=targets.map(name=>check(name,params));
    return {params,score:score(rows),flags:rows.flatMap(r=>Object.values(r.joints)).reduce((n,j)=>n+j.flags,0)};
  }).sort((a,b)=>a.flags-b.flags||a.score-b.score);
  for(const trial of trials){
    if(trial.score>score(targets.map(name=>before[name])))continue;
    const after=Object.fromEntries(Object.keys(poses).map(name=>[name,check(name,trial.params,true)]));
    trial.crossings=Object.values(after).flatMap(r=>Object.values(r.crossings||{})).reduce((a,b)=>a+b,0);
    if(trial.crossings||Object.values(after).some(r=>!(r.drift<.001&&r.penetration<.001&&r.overlap<.001)))continue;
    const baseline=Object.fromEntries(targets.map(name=>[name,check(name,trial.params,false,false)]));
    const probes={};
    for(const [key,pose] of Object.entries({
      inward:{HipL:[0,0,-7],HipR:[0,0,7]}, toeDown:{AnkleL:[30,0,0]}
    })){
      const raw=motion.apply(pose,{collision:false,muscle:false});
      const fixed=motion.apply(pose,{params:trial.params});
      probes[key]={pose,raw,fixed};
    }
    return {version:12,params:trial.params,trials,before,baseline,after,probes};
  }
  throw Error("未找到改善形变且通过锁脚、穿地与网格自交检查的补偿参数");
}
run().then(report=>process.stdout.write(JSON.stringify(report))).catch(e=>{console.error(e.message);process.exitCode=1;});
