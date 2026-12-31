// Independent measurements on decoded playback positions. Compare strain
// both to rest and to the same pose before adding upper-limb corrections.
import {Vector3} from "three";
import {armZones} from "./upper_limb.mjs";
const round=n=>Math.round(n*10000)/10000;
const length=(p,i,q,j)=>Math.sqrt((p[i]-q[j])**2+(p[i+1]-q[j+1])**2+(p[i+2]-q[j+2])**2);
const bucket=()=>({edges:0,min:1,max:1,change:0,failedAt:null});
export function armReview(parts,arm){
  const groups=Object.fromEntries(armZones.map(k=>[k,bucket()])),seams={},batches=[],roots=[];
  const p=new Vector3(),body=parts.Torso;
  if(arm.fingers.length!==5)throw Error("上肢复检需要五指网格");
  for(const part of [body,...arm.fingers.map(f=>parts[f.mesh.name])]){
    const {index,rest}=part,labels=part===body?arm.labels:Array(rest.length/3).fill("fingers");
    const edges=[],verts=new Set();
    for(let k=0;k<index.length;k+=6)for(const [l,r] of [[0,1],[1,2],[2,5],[5,0]]){
      const a=index[k+l],b=index[k+r],x=labels[a],y=labels[b];
      if(a>=b||(!x&&!y))continue;
      const i=3*a,j=3*b,d=length(rest,i,rest,j);
      if(d<.001)continue;
      const link=[x??"trunk",y??"trunk"].sort().join("/");
      const row=x===y?groups[x]:(seams[link]??=bucket());
      row.edges++;edges.push({i,j,d,row});verts.add(i);verts.add(j);
    }
    batches.push({part,edges,verts,raw:new Float32Array(rest.length)});
    if(part!==body){
      let root=0,nearest=Infinity,wrist;
      for(let i=0;i<rest.length;i+=3)if(rest[i+1]>rest[root+1])root=i;
      for(let j=0;j<body.rest.length;j+=3)if(arm.labels[j/3]==="wrist"){
        const d=length(rest,root,body.rest,j);
        if(d<nearest){nearest=d;wrist=j;}
      }
      if(wrist===undefined)throw Error("指根缺少手掌参考点");
      roots.push({part,root,wrist,nearest,drift:0});
    }
  }
  function before(){
    for(const {part,raw,verts} of batches)
      for(const i of verts)part.mesh.getVertexPosition(i/3,p).toArray(raw,i);
  }
  function inspect(frame){
    for(const {part,raw,edges} of batches)for(const {i,j,d,row} of edges){
      const ratio=length(part.pos,i,part.pos,j)/d,change=Math.abs(ratio-length(raw,i,raw,j)/d);
      if(!Number.isFinite(change))throw Error("上肢局部网格无效");
      row.min=Math.min(row.min,ratio);row.max=Math.max(row.max,ratio);
      row.change=Math.max(row.change,change);
      if(change>.18||ratio<.25||ratio>2.25)row.failedAt??=frame+1;
    }
    for(const r of roots)
      r.drift=Math.max(r.drift,1000*Math.abs(length(r.part.pos,r.root,body.pos,r.wrist)-r.nearest));
  }
  function report(){
    const failed=[];
    for(const [key,b] of Object.entries({...groups,...seams})){
      b.pass=b.edges>0&&b.failedAt===null;
      if(!b.pass)failed.push(key);
      for(const k of ["min","max","change"])b[k]=round(b[k]);
    }
    const rootMM=roots.map(r=>round(r.drift));
    if(roots.some(r=>r.drift>=1))failed.push("wrist/fingers");
    return {groups,seams,rootMM,failed};
  }
  return {before,inspect,report};
}
