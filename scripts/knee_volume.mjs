import {guideShift,releaseFold} from "./joint_paths.mjs";
// Pose-space posterior correction, in femur-normalised millimetres.
// Preserve the signed volume of the measured patch relative to the same
// posed parent. This is a surface model, not a constitutive tissue solver.
import {MathUtils,Vector3} from "three";

const gauss=x=>Math.exp(-x*x),round=x=>Math.round(x*1e5)/1e5;
const clamp=MathUtils.clamp;
export function pathCenter(samples,h){
  let sum=0,mass=0;
  for(const p of samples){
    const w=gauss((h-p.h)/19);
    sum+=w*p.u;mass+=w;
  }
  if(!(mass>0))throw Error("缺少有效腱缘轨迹");
  return sum/mass;
}
export function pressure(rest,posed){
  if(!(rest>0&&posed>0))throw Error("肌腹纵向跨度异常");
  // Transverse expansion of a locally shortened column at fixed volume.
  return Math.min(.24,Math.max(0,Math.sqrt(rest/posed)-1));
}

export function volumeDifference(faces,key,origin){
  // The two shells share their boundary. Subtracting oriented tetrahedra
  // cancels the missing cap. Use a nearby origin for numerical stability.
  let s=0;
  const a=new Vector3(),b=new Vector3(),c=new Vector3();
  function tetra(x,y,z){
    return a.subVectors(x,origin).dot(b.subVectors(y,origin).cross(c.subVectors(z,origin)));
  }
  for(const [x,y,z] of faces){
    s+=tetra(x[key],y[key],z[key])-tetra(x.ref,y.ref,z.ref);
  }
  return s*1e9/6;
}

// Evaluate a material coordinate between rings instead of snapping to the
// first vertex outside the span. Interpolate in the rest chart, even in pose.
export function sampleAt(a,b,h,key,out){
  if(a.y===b.y)return out.copy(a[key]);
  return out.lerpVectors(a[key],b[key],clamp((h-a.y)/(b.y-a.y),0,1));
}

export function musclePatch(all,index,projection,mm){
  if(!projection?.valid)return null;
  const byId=new Map(all.map(v=>[v.i,v])),active=all.filter(v=>v.mask);
  const faces=[],vertices=new Set();
  for(let j=0;j<index.length;j+=3){
    const a=byId.get(index[j]),b=byId.get(index[j+1]),c=byId.get(index[j+2]);
    if(!a?.mask&&!b?.mask&&!c?.mask)continue;
    if(!a||!b||!c)throw Error("膝窝体积边界不完整");
    faces.push([a,b,c]);
    vertices.add(a);vertices.add(b);vertices.add(c);
  }
  // Keep a full fan between moved vertices and any protected vertex.
  const rim=new Set();
  for(const face of faces)if(face.some(v=>!v.mask))for(const v of face)rim.add(v);
  const view=projection.appearance;
  const tracks={};
  for(const key of ["outer","inner","pinch"])tracks[key]=projection.features.filter(p=>p.name===key);
  const span=(v,d)=>{
    let n=v;
    while((n.y-v.y)/d<1){
      const next=[...n.adj].filter(t=>Math.abs(t.u-v.u)<.14&&(t.y-n.y)*d>0)
        .sort((a,b)=>(b.y-a.y)*d)[0];
      if(!next)break;
      if((next.y-v.y)/d>=1)return [n,next];
      n=next;
    }
    return [n,n];
  };
  for(const v of active){
    const y=v.y,u=v.u;
    const [left,a]=span(v,-12),[right,b]=span(v,12);
    const smooth=[];
    for(const {n} of v.weights){
      if(!n.mask)continue;
      const r=((v.u-n.u)/.114)**2+((v.y-n.y)/5.6)**2;
      if(r<6)smooth.push([n,Math.exp(-r)]);
    }
    const rails={};
    for(const key of ["inner","outer"]){
      const lateral=key==="outer";
      // A three-dimensional, tapered cord, with sliding, staggered peaks.
      const center=pathCenter(tracks[key],y);
      const w=lateral?.196:.235;
      const transverse=(u-center)/w;
      rails[key]={transverse,core:gauss(transverse),shoulder:gauss((Math.abs(transverse)-1.65)/.85)};
    }
    const zones=tracks.pinch.map(p=>gauss((u-p.u)/.29)*gauss((y-p.h-12*(u-p.u))/17));
    const pinch=1-zones.reduce((s,x)=>s*(1-x),1);
    const belly=gauss((u-.39)/.32)*gauss((y+41)/21)+1.12*gauss((u+.35)/.34)*gauss((y+33)/22);
    const thigh=gauss((u-.32)/.48)*gauss((y-42)/24)+.92*gauss((u+.34)/.48)*gauss((y-36)/26);
    const tissue=.35+.65*(1-Math.max(rails.outer.core,rails.inner.core));
    let focus=0;
    if(view){
      // Accumulate evidence in material space. An oblique peak can lie on
      // the tendon itself, so broaden support instead of raising its tip.
      for(const name of ["oblique","side","medial","rear"]){
        const {peaks}=view[name];
        let strength=0;
        for(const p of peaks){
          const dx=u-p.u,dy=y-p.h-14*dx;
          strength=Math.max(strength,gauss(dx/.3)*gauss(dy/19)*p.dent/peaks[0].dent);
        }
        focus+=strength*(name==="oblique"?.46:.18);
      }
    }
    v.muscle={a,b,left,right,smooth,focus,rest:a.base.distanceTo(b.base),rails,pinch,belly,thigh,tissue};
    v.next=new Vector3();v.goal=new Vector3();
  }
  for(const v of vertices)if(!v.mask)v.next=v.ref;
  const central=active.filter(v=>v.muscle.pinch>.38&&Math.abs(v.y)<31);
  const tmp=new Vector3();
  function volume(key){return volumeDifference(faces,key,active[0].ref);}
  function field(load,contact,continuous,release=false,paths=null,focus=null){
    for(const v of vertices)if(!v.mask)v.next=v.ref;
    for(const v of active){
      const m=v.muscle;
      if(continuous){
        const l=sampleAt(m.left,m.a,v.y-12,"ref",new Vector3());
        const r=sampleAt(m.right,m.b,v.y+12,"ref",new Vector3());
        const x=sampleAt(m.left,m.a,v.y-12,"base",new Vector3());
        const z=sampleAt(m.right,m.b,v.y+12,"base",new Vector3());
        m.raw=pressure(x.distanceTo(z),l.distanceTo(r));
        m.indent=tmp.lerpVectors(l,r,.5).sub(v.ref).dot(v.axis)*mm;
        continue;
      }
      m.raw=pressure(m.rest,m.a.ref.distanceTo(m.b.ref));
      m.indent=tmp.copy(m.a.ref).lerp(m.b.ref,(v.y-m.a.y)/(m.b.y-m.a.y))
        .sub(v.ref).dot(v.axis)*mm;
    }
    // Filter strain in material coordinates, never over unrelated faces.
    for(const v of active){
      const m=v.muscle;
      let strain=0,depth=0;
      for(const s of v.weights){
        strain+=s.w*(s.n.muscle?.raw??m.raw);
        depth+=s.w*(s.n.muscle?.indent??m.indent);
      }
      const p=clamp(strain/.145,0,1.3);
      const slip=contact*(2+4*p);
      const lateral=m.rails.outer.core*gauss((v.y-21-slip)/29);
      const medial=m.rails.inner.core*gauss((v.y-10+slip)/30);
      const crest=(2.35*lateral+2.05*medial)*(.6+.4*contact);
      const bulge=p*(1.44*m.belly+1.08*m.thigh);
      const support=m.pinch*(1.25*Math.tanh(depth/1.4)+.7*Math.tanh((m.indent-depth)/.65));
      const fair=.72*v.field.fair*Math.tanh(m.indent);
      m.rawShift=load*(crest+bulge+support+fair);
      if(continuous&&view){
        // The two light responses determine which cord lacks visible relief.
        // Keep an elongated transition and spread the support below the dent.
        const ratio=clamp(Math.sqrt(view.rear.outer/view.rear.inner),.72,1.4);
        const fan=gauss((v.y-24-slip)/36)*gauss(m.rails.outer.transverse/1.25)/ratio+
          gauss((v.y-7+slip)/34)*gauss(m.rails.inner.transverse/1.2)*ratio;
        const pressureRelief=(.58*m.pinch+.95*m.focus)*Math.tanh(depth/1.5);
        m.rawShift=load*(1.68*fan*(.6+.4*contact)*(1-.28*m.focus)+
          .86*bulge+pressureRelief+.65*fair);
      }
      m.returnWeight=m.tissue*(1-.78*m.pinch)*(.7+.3*gauss(v.y/48));
      if(continuous&&view&&release){
        // If a new peak reinforces a visible notch on the same triangle,
        // slide the medial attachment distally. Support its inner shoulder
        // with an oblique bridge. No new sharp crest at the knot.
        const knot=view.medial.peaks[0],u=v.u,y=v.y;
        const inner=gauss((y-knot.h+18+slip)/33)*gauss(m.rails.inner.transverse/1.16);
        const outer=gauss((y-21-slip)/44)*gauss(m.rails.outer.transverse/1.3);
        const bridge=gauss((y-knot.h+12*(u-knot.u))/24)*gauss((u-knot.u-.09)/.28);
        const cradle=.92*m.pinch*Math.tanh(depth/1.6)+.45*fair;
        m.rawShift=load*((1.42*inner+1.28*outer+.5*bridge)*(.65+.35*contact)+.54*bulge+cradle);
        // Spread the volume return to avoid digging two channels at
        // the sides of the cords.
        m.returnWeight=(1-.35*m.pinch)*(.96+.04*m.tissue);
      }
    }
    if(continuous&&paths)guideShift(active,paths,load,contact,view);
    if(continuous){
      // Filter the correction and its pressure response together, before
      // conservation. Do not filter the character surface or change markers.
      for(const v of active){
        const m=v.muscle;
        let mass=0,d=0,w=0;
        for(const [n,r] of m.smooth){
          mass+=r;d+=r*n.muscle.rawShift;w+=r*n.muscle.returnWeight;
        }
        m.filtered=d/mass;m.filteredWeight=w/mass;
      }
      for(const {muscle:m} of active){m.rawShift=m.filtered;m.returnWeight=m.filteredWeight;}
    }
    if(continuous){
      // Correct excess turn along the longitudinal material line. Arc-length
      // weights reproduce an affine segment even across a change in spacing.
      for(const v of active){
        const links=[...v.adj].sort((a,b)=>a.y-b.y);
        if(links.length!==4)continue;
        const l=links[0],r=links[3];
        if(l.y>=v.y||r.y<=v.y||Math.max(Math.abs(l.u-v.u),Math.abs(r.u-v.u))>.125)continue;
        const left=v.ref.distanceTo(l.ref),right=v.ref.distanceTo(r.ref);
        const chord=tmp.copy(l.ref).lerp(r.ref,left/(left+right)).sub(v.ref);
        const delta=chord.dot(v.axis)*mm;
        const excess=MathUtils.smoothstep(chord.length()*(1/left+1/right),.042,.13);
        v.muscle.rawShift+=load*excess*clamp(delta,-.12,.12)*.85;
      }
    }
    if(continuous&&paths&&focus!=null)releaseFold(active,focus,load,mm,rim);
    // Project the displacement onto the constant-volume constraint, with
    // compensation distributed away from the two tendon axes and the pinch.
    const set=(lambda)=>{
      for(const v of active){
        const m=v.muscle;
        m.shift=continuous&&view&&rim.has(v)?0:v.mask*(m.rawShift-lambda*m.returnWeight);
        v.next.copy(v.ref).addScaledVector(v.axis,.6*v.mask*m.shift/mm);
      }
      return volume("next");
    };
    let lambda=0,res=set(0);
    for(let pass=0;pass<4&&Math.abs(res)>.0005;pass++){
      const slope=(set(lambda+.01)-res)/.01;
      if(!Number.isFinite(slope)||Math.abs(slope)<1e-5)throw Error("肌腹体积约束奇异");
      lambda-=res/slope;
      res=set(lambda);
    }
    if(!Number.isFinite(res)||Math.abs(res)>.01)throw Error("膝后体积未收敛");
    for(const v of active){
      const key=continuous?"fitted":"goal";
      v[key]??=new Vector3();
      v[key].copy(v.ref).addScaledVector(v.axis,v.muscle.shift/mm);
    }
  }
  function solve(load,contact,resample,release,paths,focus){
    field(load,contact,false);
    if(resample)field(load,contact,true,release,paths,focus);
  }
  function inspect(key){
    let pinch=0,compression=0;
    for(const v of central){
      const {a,b,raw}=v.muscle;
      const d=tmp.copy(a[key]).lerp(b[key],(v.y-a.y)/(b.y-a.y)).sub(v[key]).dot(v.axis)*mm;
      pinch+=Math.max(0,d)**2;compression+=raw;
    }
    const peaks={};
    for(const k of ["inner","outer"]){
      let peak=-Infinity,height=null;
      // Relative elevation of the displaced cord over its two shoulders.
      for(let h=-12;h<=40;h+=2){
        let crest=0,side=0,n=0,mass=0;
        for(const v of active){
          if(Math.abs(v.y-h)>7)continue;
          const r=v.muscle.rails[k],t=gauss((v.y-h)/5);
          const d=tmp.subVectors(v[key],v.ref).dot(v.axis)*mm;
          crest+=t*r.core*d;n+=t*r.core;side+=t*r.shoulder*d;mass+=t*r.shoulder;
        }
        if(n>1&&mass>1&&crest/n-side/mass>peak){peak=crest/n-side/mass;height=h;}
      }
      if(height===null)throw Error("腱峰截面证据不足");
      peaks[k]={gainMM:round(peak),heightMM:peak>.005?height:null};
    }
    return {peaks,samples:central.length,pinchMM:central.length?round(Math.sqrt(pinch/central.length)):null,
      expansion:central.length?round(compression/central.length):null,volumeMM3:round(volume(key))};
  }
  function verify(pos){
    for(const v of vertices){
      v.replay??=new Vector3();
      v.replay.fromArray(pos,3*v.i);
    }
    return volume("replay");
  }
  return {solve,inspect,verify};
}
