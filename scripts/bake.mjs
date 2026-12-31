import {repairProbe,posteriorBoundary,targetReader} from "./repair_probe.mjs";
import {kneeFair} from "./knee_fair.mjs";
import {kneeAnatomy} from "./knee_anatomy.mjs";
import {kneePose} from "./knee_pose.mjs";
import {kneeSurface,kneeArc} from "./knee_surface.mjs";
import {armSide} from "./upper_limb.mjs";
import {armReview} from "./upper_review.mjs";
import {backFit} from "./underarm_fit.mjs";
import {limbReview} from "./limb_review.mjs";
import {stressSolver,stressSummary} from "./material_stress.mjs";
import {fineSculpt} from "./fine_sculpt.mjs";
import {localSculpt} from "./local_sculpt.mjs";
import {garmentSweep} from "./continuous.mjs";
import {armhole} from "./armhole.mjs";
import {stitch,simulate,sewOutput} from "./pattern.mjs";
import {panelMesh} from "./panel_mesh.mjs";
import {contactLayer,exterior} from "./contact.mjs";
import {hemFacing} from "./hem_facing.mjs";
import {tailor} from "./tailor.mjs";
import {drape} from "./drape.mjs";
import {swatch,checkKnit} from "./knit.mjs";
import {garment} from "./shell.mjs";
import {legShapes} from "./leg_shapes.mjs";
import {strainRelief} from "./strain_relief.mjs";
import {legReview,reviewCycle,reviewContours} from "./leg_review.mjs";
import {Vector3} from "three";
import {requestFrame,unit,fps,last,actions} from "./sequence.mjs";
import {support} from "./motion.mjs";
import {garmentCrossings} from "./garment_check.mjs";

import selfCrossings from "./mesh_intersections.cjs";

// Scope the self-intersection test to the affected knee bands and the
// exposed cuff shell. Exclude the modelling caps hidden inside the legs.
function surface(name,rest,index,motion,extended){
  if(name==="Torso"||name==="Bandeau"||/^(Toe|Finger)_/.test(name))return null;
  const cloth=name==="Shorts";
  let bottom=Infinity;
  for(let i=1;i<rest.length;i+=3)bottom=Math.min(bottom,rest[i]);
  const knee=cloth?0:motion.pivots["Knee"+name.slice(-1)].y;
  const span=extended&&!cloth?Math.max(.12,.20*(motion.pivots["Hip"+name.slice(-1)].y-knee)/.39):.12;
  const ids=[];
  for(let j=0;j<index.length;j+=3){
    const a=index[j],b=index[j+1],c=index[j+2];
    const y=rest[3*a+1],v=rest[3*b+1],w=rest[3*c+1];
    if(cloth){
      if(Math.max(y,v,w)<=bottom+.00001||Math.min(y,v,w)>bottom+.085)continue;
      if(Math.max(rest[3*a+2],rest[3*b+2],rest[3*c+2])<.015)continue;
    }else if(Math.max(y,v,w)<knee-span||Math.min(y,v,w)>knee+span)continue;
    ids.push(a,b,c);
  }
  return ids;
}

function inspect(parts,clothSelf){
  let min=Infinity,max=0,flags=0;
  const faults={};
  for(const [name,{pos,index,reference:rest}] of Object.entries(parts)){
    const length=(v,i,j)=>Math.sqrt((v[i]-v[j])**2+(v[i+1]-v[j+1])**2+(v[i+2]-v[j+2])**2);
    const custom=name==="SewnPanels",quad=custom?[0,1,2]:[0,1,2,5];
    for(let k=0;k<index.length;k+=custom?3:6)for(let r=0;r<quad.length;r++){
      const i=index[k+quad[r]]*3,j=index[k+quad[(r+1)%quad.length]]*3;
      if(!custom&&(i>=j||rest[i+1]<.33||(rest[i+1]>1.12&&name!=="Bandeau")||Math.abs(rest[i])>.2))continue;
      const d=length(rest,i,j);
      if(d<=.001)continue;
      const ratio=length(pos,i,j)/d;
      if(!Number.isFinite(ratio))throw Error("动作出现无效顶点");
      min=Math.min(min,ratio);max=Math.max(max,ratio);
      if(ratio>1.5||ratio<.6){
        flags++;
        const region=custom?"panels":name==="Bandeau"?"shell":name==="Shorts"?(rest[i+2]<0?"rear":"pleat"):
          name.startsWith("Leg")&&Math.abs(rest[i+1]-parts[name].boundary+.05)<.09&&rest[i+2]<0?"pit":
          name.startsWith("Leg")?
          (rest[i+1]<parts[name].boundary?"knee":"thigh"):"torso";
        faults[region]=(faults[region]||0)+1;
      }
    }
  }
  let self=clothSelf;
  if(clothSelf)faults.inseam=clothSelf;
  for(const [name,{pos,region}] of Object.entries(parts))if(region){
    const count=selfCrossings({pos,index:region});
    self+=count;
    if(count){
      const field=name==="Shorts"?"inseam":"pit";
      faults[field]=(faults[field]??0)+count;
    }
  }
  return {min,max,flags,faults,self,crossings:garmentCrossings(parts)};
}

export function bake(motion,{jointAudit=null,targetBytes=null,boundaryBytes=null,label,poses,params,pattern=null,gain=1,study,mass=study.info.mass,shape={},baseline=null,repairs=0,released=false}){
  if(!actions.includes(label))throw Error("未知动作");
  const p=new Vector3(),parts={},bones=Object.keys(motion.bones),frames=[];
  const chunks=[],locks=support(label);
  const review=legReview(motion,locks);
  const sculpt=legShapes(motion,shape,locks,mass);
  const muscleParams={...params,muscleBlend:shape.sculpt?.muscleBlend??0};
  const armsBySide=["L","R"].map(side=>armSide(motion,side,shape.sculpt));
  const shells={};
  let width=0;
  for(const mesh of motion.meshes){
    const rest=motion.rest(mesh).array;
    if(!["Leg_L","Leg_R","Shorts","Bandeau","Torso"].includes(mesh.name)&&!/^(Toe|Finger)_/.test(mesh.name))continue;
    if(["Shorts","Bandeau"].includes(mesh.name))shells[mesh.name]=garment(mesh,motion.rest(mesh),shape.inseam);
    const ids=[];
    for(let i=0;i<rest.length;i+=3){
      if(mesh.name==="Torso"&&(Math.abs(rest[i])>.21||rest[i+1]>motion.pivots.HipL.y+params.hip)
          &&!armsBySide.some(arm=>arm.labels[i/3]))continue;
      ids.push(i/3);
    }
    width+=3*ids.length;
    parts[mesh.name]={mesh,rest,reference:shells[mesh.name]?.reference??rest,region:surface(mesh.name,rest,mesh.geometry.index.array,motion,shape.sculpt?.longJoin),boundary:motion.pivots.KneeL.y+.05,ids:new Uint32Array(ids),pos:new Float32Array(rest.length),index:mesh.geometry.index.array};
  }
  const garments=[parts.Shorts,parts.Bandeau].filter(Boolean);
  for(const garment of garments){
    garment.region=null;
    garment.exterior=exterior(garment);
  }
  const cuts=garments.map(piece=>tailor(motion,piece,shape));
  const faceHem=parts.Shorts?hemFacing(motion,parts.Shorts,shape,label==="抬膝"):null;
  let extra,solve;
  if(pattern){
    const cut=stitch(pattern);
    const integrate=simulate(cut,motion,pattern.bone,false),output=sewOutput(cut);
    solve=frame=>{integrate(frame);return output.nodes;};
    extra={position:output.nodes.flatMap(n=>n.rest.toArray()),uv:output.nodes.flatMap(n=>n.uv.toArray()),
      index:output.index,bone:pattern.bone};
    const mesh=panelMesh(motion,extra),rest=mesh.geometry.attributes.position.array.slice();
    const index=mesh.geometry.index.array,ids=Uint32Array.from(output.nodes,(_,i)=>i);
    const pins=ids.filter(i=>output.nodes[i].pinned);
    parts.SewnPanels={mesh,rest,index,ids,pins,exterior:index,reference:rest,pos:new Float32Array(rest.length)};
    width+=rest.length;
    garments.push(parts.SewnPanels);
    extra.pieces=pattern.pieces.length;
    extra.stitches=cut.stitches;
  }
  const contacts=contactLayer(garments);
  const relax=shape.relax_shorts?strainRelief(parts.Shorts):null;
  const arms=armhole(parts.Bandeau,shape.armhole);
  const stresses=stressSolver(motion,parts,shape.calibration,shape.sculpt);
  const fine=fineSculpt(motion,parts,shape.sculpt,label);
  const smoothKnees=["L","R"].flatMap(s=>[
    kneeSurface(motion,parts["Leg_"+s],s,shape.sculpt?.pitBlend),
    kneeSurface(motion,parts["Leg_"+s],s,shape.sculpt?.cordBlend,true,shape.sculpt?.cordRelief),
    kneeArc(motion,parts["Leg_"+s],s,shape.sculpt?.kneeArc),
    kneeFair(motion,parts["Leg_"+s],s,shape.sculpt?.kneeFair,shape.sculpt)
  ].map((apply,i)=>({apply,side:s,stage:["pitSurface","cordSurface","arcSurface","fairSurface"][i]}))).filter(x=>x.apply);
  const brushes=localSculpt(motion,parts,shape.sculpt);
  const limb=limbReview(motion,parts,locks);
  const anatomy=label==="抬膝"&&shape.sculpt?.anatomyFit;
  const pose=anatomy?kneeAnatomy(motion,parts.Leg_L,shape.sculpt):label==="抬膝"&&shape.sculpt?.posePSD?kneePose(motion,parts.Leg_L,"L",shape.sculpt):null;
  const diagnostic=anatomy&&[26,27,28,29,30,31].includes(shape.sculpt.repairVersion)?
    repairProbe(motion,parts.Leg_L,shape.sculpt,pose.stats,
      targetBytes?targetReader(targetBytes,parts.Leg_L,unit,last):null,shape.inverse):null;
  if(diagnostic&&[28,29,30,31].includes(shape.sculpt.repairVersion)&&shape.sculpt.targetNormal&&shape.inverse?.normalFault)
    pose.stats.normalBasis=[30,31].includes(shape.sculpt.repairVersion)?"posed-fan-v3":"posed-fan-v2";
  const studyKnee=diagnostic&&shape.sculpt.repairVersion===31;
  if(studyKnee)pose.stats.jointAudit=jointAudit;
  const boundary=diagnostic&&boundaryBytes?posteriorBoundary(boundaryBytes,parts.Leg_L,pose.stats,unit,last):null;
  if(pose&&!anatomy)muscleParams.kneePose=shape.sculpt;
  const upper=armsBySide.map(arm=>armReview(parts,arm));
  const topCut=cuts.find(c=>c.info.name==="Bandeau");
  const back=parts.Bandeau?backFit(motion,parts.Bandeau):null;
  const traces=[];
  let sweep;
  const panels=shape.gap?drape(motion,parts.Shorts.mesh,shape.gap):null;
  for(let i=0;i<=last;i++){
    const {angles,frame,phase}=requestFrame(label,i,poses,gain);
    const sample=[21,40,61].includes(i);
    let assisted;
    const beforeTissue=pose&&(sample||diagnostic)?()=>{
      diagnostic?.start(sample);
      diagnostic?.layer("helper",sample);
      if(sample)assisted=parts.Leg_L.mesh.geometry.attributes.position.array.slice();
    }:undefined;
    const status=motion.apply(angles,{locks,params:muscleParams,frame,tissue:true,cloth:true,beforeTissue});
    const probe=stage=>{
      if(stage!=="skin"&&stage!=="final")diagnostic?.layer(stage,sample);
      if(sample)limb.observe(i,stage);
    };
    const watch=stage=>{if(sample&&back)traces.push({frame:i+1,stage,...back.measure()});};
    for(const judge of upper)judge.before();
    for(const arm of armsBySide)arm.apply(frame);
    watch("skin");
    if(sample){
      for(const side of ["L","R"]){
        const {mesh,rest,pos}=parts["Leg_"+side],buffer=mesh.geometry.attributes.position.array;
        pos.set(buffer);buffer.set(rest);
      }
      probe("skin");
      if(assisted){
        parts.Leg_L.mesh.geometry.attributes.position.array.set(assisted);
        limb.assisted(i);
      }
      for(const side of ["L","R"]){
        const {mesh,pos}=parts["Leg_"+side];
        mesh.geometry.attributes.position.array.set(pos);
      }
    }
    probe("physics");
    const dynamics=sculpt(frame,status.physics.shorts,study.frames[i]);
    probe("shape");
    const fabric={};
    for(const [name,shell] of Object.entries(shells))fabric[name]=shell.solve(frame,shape.shell??.78);
    if(panels){
      fabric.panels=panels.solve(frame);
      if(!i)parts.Shorts.reference=parts.Shorts.mesh.geometry.attributes.position.array.slice();
    }
    for(const cut of cuts)cut.solve(frame);
    watch("cut");
    arms?.shape();
    brushes(frame);
    probe("brush");
    fine(frame,study.frames[i]);
    probe("fine");
    watch("sculpt");
    stresses?.apply(frame);
    if(pose)probe("material");
    for(const {apply,side,stage} of smoothKnees){
      apply(frame);
      if(studyKnee&&side==="L"&&sample)diagnostic.recordSurface(stage);
    }
    watch("stress");
    probe("stress");
    if(pose){
      pose.apply(frame);
      probe("pose");
    }
    diagnostic?.correct?.(i);
    boundary?.(i);
    for(const cut of cuts)cut.finish();
    faceHem?.(frame);
    watch("seam");
    back?.fit(shape.sculpt?.backEase??0,shape.sculpt?.bias??0,topCut?.read);
    if(solve){
      const pos=parts.SewnPanels.mesh.geometry.attributes.position.array;
      solve(frame).forEach((node,j)=>node.local.toArray(pos,j*3));
    }
    for(const {mesh,pos} of garments)for(let j=0;j<pos.length;j+=3)mesh.getVertexPosition(j/3,p).toArray(pos,j);
    fabric.contacts=contacts.apply();
    if(i)relax?.();
    if(!i)for(const piece of garments)piece.reference=piece.mesh.geometry.attributes.position.array.slice();
    const data=new Int16Array(width);
    let offset=0;
    for(const {mesh,ids,rest,pos} of Object.values(parts)){
      const step=mesh.name==="SewnPanels"?.000025:unit;
      const v=mesh.geometry.attributes.position.array;
      for(const id of ids)for(let c=id*3;c<id*3+3;c++){
        const delta=Math.round((v[c]-rest[c])/step);
        if(!Number.isFinite(delta)||Math.abs(delta)>32767)throw Error("动作位移超限");
        data[offset++]=delta;
        v[c]=rest[c]+delta*step;
      }
      for(let j=0;j<pos.length;j+=3)mesh.getVertexPosition(j/3,p).toArray(pos,j);
    }
    diagnostic?.verify(i);
    probe("final");
    if(pose&&sample){pose.inspect(i);diagnostic?.finish(i+1);}
    limb.inspect(i);
    for(const judge of upper)judge.inspect(i);
    if(back)fabric.back=back.measure();
    watch("final");
    for(const [k,piece] of garments.entries())contacts.xyz.set(piece.pos,contacts.offsets[k]*3);
    fabric.intersections=selfCrossings({pos:contacts.xyz,index:contacts.index,spatial:true});
    sweep??=garmentSweep(parts);
    fabric.sweep=sweep();
    if(stresses)fabric.stress=stresses.read();
    if(arms)fabric.armhole=arms.inspect();
    const fit=Object.assign({},...cuts.map(c=>c.read()));
    const regions=review(parts);
    for(const v of Object.values(regions))Object.assign(v,fit);
    chunks.push(Buffer.from(data.buffer));
    const footMM=1000*Math.max(...[...locks].map(side=>status.feet[side].drift));
    const depthMM=1000*Math.max(0,...Object.values(status.feet).map(f=>-f.height));
    const {legs,shorts}=status.physics;
    frames.push({
      angles,phase,root:motion.bones.Pelvis.position.toArray(),
      rotations:bones.flatMap(name=>motion.bones[name].quaternion.toArray()),
      footMM,depthMM,lagMM:Math.max(...legs.map(l=>l.lagMM)),foldMM:shorts.foldMM,
      dynamics,fabric,regions,...inspect(parts,fabric.intersections)
    });
  }
  const peak=key=>Math.max(...frames.map(r=>r[key]));
  const summary={fps,last,label,gain,locks,footMM:peak("footMM"),depthMM:peak("depthMM"),
    min:Math.min(...frames.map(r=>r.min)),max:peak("max"),flags:peak("flags"),lagMM:peak("lagMM"),
    foldMM:peak("foldMM"),crossings:frames.filter(r=>r.crossings).length};
  summary.limb=limb.summary();
  if(pose)summary.kneePose=pose.stats;
  const [L,R]=upper.map(j=>j.report());
  summary.upper={L,R,pass:!L.failed.length&&!R.failed.length,traces};
  if(back){
    const hold=frames.filter(f=>f.phase==="保持");
    summary.upper.back={};
    for(const side of ["L","R"]){
      const row={};
      for(const key of ["bulgeMM","peakMM","bias95","vertical95"]){
        const mean=hold.reduce((s,f)=>s+f.fabric.back[side][key],0)/hold.length;
        row[key]=Math.round(mean*1000)/1000;
      }
      summary.upper.back[side]=row;
    }
  }
  summary.regions={...reviewCycle(frames),...reviewContours(frames)};
  const intervals=frames.slice(1).map(r=>r.fabric.sweep);
  const failures=intervals.flatMap((r,j)=>r.first?[{from:j+1,to:j+2,...r}]:[]);
  summary.ccd={intervals:intervals.length,failures};
  summary.faults={};
  for(const [i,row] of frames.entries())for(const [region,count] of Object.entries(row.faults)){
    if((summary.faults[region]?.count??0)<count)summary.faults[region]={frame:i+1,count};
  }
  summary.self=peak("self");
  const tile=swatch(shape.knit??0);
  if(!shape.knit)tile.roughness=parts.Shorts.mesh.material.roughness;
  summary.material=checkKnit(tile);
  summary.study=study.info;
  summary.shells=Object.fromEntries(Object.entries(shells).map(([key,shell])=>[key,{
    ...shell.info,maxMM:Math.max(...frames.map(f=>f.fabric[key].maxMM)),
    rmsMM:Math.max(...frames.map(f=>f.fabric[key].rmsMM))
  }]));
  if(panels)summary.drape={...panels.info,travelMM:Math.max(...frames.flatMap(f=>f.fabric.panels.map(p=>p.travelMM)))};
  summary.clothing={imported:extra?.pieces??0,stitches:extra?.stitches??0,pieces:cuts.map(c=>c.info),triangles:contacts.index.length/3,
    contacts:frames.reduce((s,f)=>s+f.fabric.contacts,0),
    maxCrossings:Math.max(...frames.map(f=>f.fabric.intersections))};
  summary.mass=mass;
  summary.shape=shape;
  if(stresses)summary.stress=stressSummary(frames);
  summary.baseline=baseline;
  summary.repairs=repairs;
  summary.released=released;
  const rows=Object.entries(parts).map(([name,part])=>({name,count:part.ids.length}));
  const meta=Buffer.from(JSON.stringify({pattern:extra,summary,bones,frames,parts:rows,width}));
  const length=Math.ceil(meta.length/4)*4;
  const header=Buffer.alloc(4+length,32);
  header.writeUInt32LE(length);meta.copy(header,4);
  return {summary,bytes:Buffer.concat([header,...Object.values(parts).map(p=>Buffer.from(p.ids.buffer)),...chunks])};
}
