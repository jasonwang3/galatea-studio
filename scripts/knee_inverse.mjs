// Back-project only frontmost samples from the unchanged orthographic judge.
// Material coordinates are interpolated on the hit triangle, never inferred
// from screen height or a nearest point on the hidden side of the leg.
import {Vector3,BufferAttribute,BufferGeometry} from "three";
import {createHash} from "node:crypto";
const side=352,round=x=>Math.round(x*1e4)/1e4;
export function hitMap(n=side*side){
  return {face:new Int32Array(n).fill(-1),t:new Float32Array(n),k:new Float32Array(n),z:new Float32Array(n)};
}
export function materialHit(map,idx,rest,knee,scale,x,y){
  const j=y*side+x,f=map.face[j];
  if(f<0)return null;
  const t=map.t[j],k=map.k[j],p=new Vector3(),ids=[],weights=[1-t-k,t,k];
  for(let b=0;b<3;b++){
    const id=idx[3*f+b];
    ids.push(id);
    p.addScaledVector(new Vector3().fromBufferAttribute(rest,id),weights[b]);
  }
  return {x,y,face:f,ids,weights:weights.map(round),u:round(Math.atan2(p.x-knee.x,knee.z-p.z)),
          h:round((p.y-knee.y)*1000/scale)};
}

export function fanSurface(leg,mesh){
  const g=new BufferGeometry();
  g.setAttribute("position",new BufferAttribute(leg.positions,3));
  g.setIndex(mesh.geometry.index);
  g.computeVertexNormals();
  return {...leg,normals:g.attributes.normal.array};
}

export function tracePlate(motion,mesh,leg,image,maps,fan){
  const k=motion.pivots.KneeL,scale=(motion.pivots.HipL.y-k.y)/.39,rest=motion.rest(mesh);
  const groups={upper:[],lower:[],pinch:[],inner:[],outer:[]};
  const features=[];
  for(const col of [2,1]){
    const map=maps[col],hit=(x,y)=>materialHit(map,leg.idx,rest,k,scale,x,y);
    const lum=(x,y,lamp,source=image)=>{
      const i=4*((355*(1+lamp*6)+y)*source.width+355*col+x);
      return .2126*source.data[i]+.7152*source.data[i+1]+.0722*source.data[i+2];
    };
    function sample(x,y,dx,dy){
      const i=y*side+x,d=dy*side+dx;
      if([i,i-d,i+d].some(j=>map.face[j]<0))return;
      const a=map.z[i-d],b=map.z[i],c=map.z[i+d];
      if(Math.max(Math.abs(a-b),Math.abs(b-c))>.024)return;
      const strength=(lamp,src)=>Math.abs(lum(x,y,lamp,src)-
        .5*(lum(x-dx,y-dy,lamp,src)+lum(x+dx,y+dy,lamp,src)));
      const lights=[strength(0,image),strength(1,image)];
      const visual=Math.sqrt(lights[0]*lights[1]);
      if(visual<.85)return;
      const physical=[strength(0,fan),strength(1,fan)];
      const depth=1000*(b-.5*(a+c));
      const p=hit(x,y);
      return {...p,view:col,lights:lights.map(round),physical:physical.map(round),depth:round(depth),visual};
    }
    // Trace both coherent transverse ridges. Keep separate estimates of
    // real depth curvature and the lighting response of the triangle fan.
    if(col===2){
      for(const [name,lo,hi] of [["upper",58,147],["lower",205,294]]){
        for(let x=120;x<=232;x+=8){
          let best;
          for(let y=lo;y<hi;y++){
            const p=sample(x,y,0,12);
            if(p&&Math.abs(p.u)<1.15&&Math.abs(p.h)<128&&(!best||p.visual>best.visual))best=p;
          }
          if(best)groups[name].push(best);
        }
      }
      // A tendon track is a candidate ridge, not a labelled anatomical
      // landmark. Require a visible convex cross-section on its own side.
      for(const sign of [-1,1])for(let y=100;y<=228;y+=8){
        let best;
        for(let x=76;x<=275;x+=2){
          const p=sample(x,y,12,0);
          if(!p||sign*p.u<.32||sign*p.u>.97||p.depth<=.05||Math.abs(p.h)>62)continue;
          const score=Math.sqrt(p.visual)*Math.min(p.depth,1.8);
          if(!best||score>best.score)best={...p,score};
        }
        if(best)groups[sign<0?"inner":"outer"].push(best);
      }
    }else{
      // Oblique indentation has to be concave in the depth buffer too.
      // Suppress adjacent maxima and exclude the silhouette.
      const peaks=[];
      for(let x=62;x<=240;x+=3)for(let y=100;y<=245;y+=3){
        for(const [dx,dy] of [[0,12],[8,9],[-8,9]]){
          const p=sample(x,y,dx,dy);
          if(!p||p.depth>=-.05||Math.abs(p.h)>48||Math.abs(p.u)>1.13)continue;
          peaks.push({...p,score:Math.sqrt(p.visual)*Math.min(-p.depth,2)});
        }
      }
      for(const p of peaks.sort((a,b)=>b.score-a.score)){
        if(groups.pinch.every(a=>Math.hypot(a.x-p.x,a.y-p.y)>=16))groups.pinch.push(p);
        if(groups.pinch.length===6)break;
      }
    }
  }
  const summary={};
  for(const [name,pts] of Object.entries(groups)){
    const rms=k=>Math.sqrt(pts.reduce((s,p)=>s+p[k][0]**2+p[k][1]**2,0)/(2*pts.length));
    summary[name]={count:pts.length};
    if(!pts.length)continue;
    Object.assign(summary[name],{height:[Math.min(...pts.map(p=>p.h)),Math.max(...pts.map(p=>p.h))],
      visible:round(rms("lights")),fan:round(rms("physical"))});
    for(const {visual,score,...p} of pts)features.push({name,...p});
  }
  const valid=summary.upper.count>=6&&summary.lower.count>=6&&summary.pinch.count>=2&&
    summary.inner.count>=3&&summary.outer.count>=3;
  const normalFault=["upper","lower"].some(n=>summary[n].fan<.7*summary[n].visible);
  return {frame:41,valid,normalFault,summary,features,
    digest:createHash("sha256").update(JSON.stringify(features)).digest("hex")};
}

// Smooth fields in material space. Optical artifacts drive the normal
// calculation only. Purely geometric corrections stay inside the old mask.
export function inverseField(v,projection){
  const response={upper:0,lower:0,pinch:0,outer:0,inner:0};
  for(const p of projection.features){
    const tendon=p.name==="inner"||p.name==="outer";
    const du=(v.u-p.u)/(tendon?.19:.32);
    const dy=(v.y-p.h-10*(v.u-p.u))/(tendon?17:22);
    const confidence=tendon||p.name==="pinch"?1:Math.min(1,Math.abs(p.depth)/.7,
      (p.physical[0]+p.physical[1])/Math.max(.1,p.lights[0]+p.lights[1]));
    response[p.name]=Math.max(response[p.name],confidence*Math.exp(-du*du-dy*dy));
  }
  const tendon=Math.max(response.inner,response.outer);
  const fair=Math.max(response.upper,response.lower,response.pinch);
  return {fair:fair*(1-.55*tendon),tendon,pinch:response.pinch};
}
