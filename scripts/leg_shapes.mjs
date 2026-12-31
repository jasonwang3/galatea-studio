import {lowerLimb} from "./lower_limb.mjs";
// Secondary pose shapes in Galatea's bind space, after the bulk tissue solve.
// All distances are metres. Both sides use the same normalized landmarks.
import {legDrive} from "./leg_dynamics.mjs";
import {cuffs} from "./cuff.mjs";
import {MathUtils} from "three";
const ease=MathUtils.smoothstep;
const bell=x=>Math.exp(-x*x);
const angle=q=>2*Math.acos(Math.min(1,Math.abs(q.w)));
function legShape(motion,side,hem){
  const sign=side==="L"?1:-1,k=motion.pivots["Knee"+side],h=motion.pivots["Hip"+side];
  const scale=(h.y-k.y)/.39;
  const leg=motion.meshes.find(m=>m.name==="Leg_"+side);
  const a=motion.rest(leg),pos=leg.geometry.attributes.position;
  const knee=[],thigh=[],pit=[];
  for(let i=0;i<a.count;i++){
    const x=(a.getX(i)-k.x)*sign/scale,y=(a.getY(i)-k.y)/scale,z=(a.getZ(i)-k.z)/scale;
    if(z>.005&&Math.abs(y)<.092&&Math.abs(x)<.05)
      knee.push({i,x,y,front:ease(z,.005,.035)*scale});
    if(z<-.008&&Math.abs(y)<.11){
      const border=.018+.30*Math.abs(y);
      const ropes=bell((Math.abs(x)-border)/.012)*bell((y-.012)/.052);
      const heads=bell((Math.abs(x)-.02)/.021)*bell((y+.051)/.034);
      const crease=y+.16*x-.21*Math.abs(x);
      const hollow=bell(x/.029)*bell((y+.11*x)/.019);
      // Use overlapping shoulders instead of a narrow triple crease.
      const notch=.40*bell(x/.027)*bell(crease/.015)-.22*hollow;
      const profile=bell((y+.14*x)/.015)*(.53+.42*ease(Math.abs(x),.005,.019));
      const turn=-bell(x/.035)*bell((Math.abs(y)-.015)/.009);
      // Shift the compression shoulders obliquely without sharpening the apex.
      const bias=.006*Math.tanh(x/.019);
      const redirect=bell(x/.034)*(bell((y+bias)/.014)-bell(y/.012));
      pit.push({i,redirect,turn,profile,fade:scale*ease(-z,.008,.043),ropes,heads,hollow,notch});
    }
    if(y<.025||a.getY(i)>=hem)continue;
    const u=MathUtils.clamp(y/.39,0,1);
    const theta=Math.atan2(x-sign*(h.x-k.x)*u/scale,z);
    const fade=ease(y,.025,.063)*ease(hem-a.getY(i),.012,.074)*scale;
    // Medial teardrop, higher lateral belly and central rectus. Redistribute
    // some of the displaced volume into shallow channels between the heads.
    const medial=bell((theta+.92)/.55)*bell((y-.086)/.057);
    const lateral=bell((theta-1.02)/.58)*bell((y-.155)/.091);
    const rectus=bell((theta-.025)/.48)*bell((y-.182)/.094);
    const rear=bell((Math.abs(theta)-2.76)/.61)*bell((y-.165)/.10);
    const relief=fade*(.0036*medial+.0043*lateral+.0042*rectus-.00125*bell((y-.145)/.115));
    thigh.push({i,dx:sign*Math.sin(theta),dz:Math.cos(theta),relief,rear:fade*rear*.0024});
  }
  return (q,forces,shape,weight)=>{
    const flex=ease(angle(q),.02,1.46);
    const {quads,hamstrings,patella}=forces;
    const load=flex*(.51+.72*Math.sqrt(quads.active)+.21*Math.tanh(quads.force/700));
    const drive=flex*(.4+1.9*Math.sqrt(hamstrings.active));
    if(shape.pit&&flex)for(const {i,redirect,turn,profile,fade,ropes,heads,hollow,notch} of pit){
      const change=(shape.sculpt?.oblique??0)*.0017*redirect+.0057*(hollow+(shape.notch??0)*notch)-.0026*ropes*(.55+.5*drive)-.0018*heads*(1+Math.sqrt(forces.calf.active));
      const softness=1-.32*(shape.sculpt?.soften??0);
      const shoulder=(shape.turn??0)*.00085*turn+(shape.profile??0)*.0028*profile;
      const support=side==="L"&&shape.sculpt?.posePSD?shape.sculpt.poseBase:1;
      pos.setZ(i,pos.getZ(i)+support*fade*flex*weight*softness*(shape.pit*change+shoulder));
    }
    if(shape.knee&&flex){
      for(const {i,x,y,front} of knee){
        // A broad proximal base, narrower distal pole, short tendon below.
        // The apex glides distally as the joint bends.
        const offset=patella.arc-.5*angle(q);
        const t=(y-.012+.041*Math.sin(offset)+.009*flex)*Math.cos(patella.pitch-.5*angle(q))
          +.003*Math.sin(patella.pitch);
        const width=.016+.013*ease(t,-.024,.016);
        const plate=Math.exp(-Math.pow(t/.022,4)-Math.pow(x/width,2));
        const tendon=bell(x/.013)*bell((t+.036)/.023);
        const shoulder=bell((Math.abs(x)-.031)/.011)*bell(t/.026);
        pos.setZ(i,pos.getZ(i)+front*shape.knee*(1+.28*(shape.sculpt?.patella??0))*flex*(.005*plate+.0016*tendon-.0007*shoulder));
      }
    }
    if(shape.thigh){
      for(const {i,dx,dz,relief,rear} of thigh){
        const change=weight*shape.thigh*(1+.32*(shape.sculpt?.thigh??0))*(load*relief+drive*rear);
        pos.setXYZ(i,pos.getX(i)+dx*change,pos.getY(i),pos.getZ(i)+dz*change);
      }
    }
  };
}

export function legShapes(motion,shape,locks,mass){
  const cloth=motion.meshes.find(m=>m.name==="Shorts");
  const a=motion.rest(cloth),pos=cloth.geometry.attributes.position;
  let hem=Infinity,span=0;
  for(let i=0;i<a.count;i++)hem=Math.min(hem,a.getY(i));
  for(let i=0;i<a.count;i++)if(a.getY(i)<hem+.001)span=Math.max(span,Math.abs(a.getX(i)));
  const patches=shape.pleat?cuffs(cloth,a,hem,span):null;
  const legs=["L","R"].map(side=>({hip:motion.bones["Hip"+side],joint:motion.bones["Knee"+side],
    local:lowerLimb(motion,side,locks,shape.sculpt),sculpt:legShape(motion,side,hem),drive:legDrive(motion,side,locks,mass),side,pressure:0,rate:0}));
  const rim=[],seam=[];
  for(let i=0;i<a.count;i++){
    const x=Math.abs(a.getX(i))/span,y=(a.getY(i)-hem)/span,z=a.getZ(i)/span;
    if(shape.inseam && x<.25 && y<.15){
      const clearance=.00072*Math.tanh(a.getX(i)/.0004)*bell(x/.078)*bell(y/.045);
      seam.push({i,clearance});
    }
    if(y>.44||x<.065)continue;
    const front=ease(z,.16,.52),back=1-ease(z,-.38,-.09);
    // A continuous field on the underside too, so the rim cannot split.
    const fade=ease(x,.065,.28)*(1-ease(y,.02,.44))*span/.155;
    rim.push({i,leg:legs[a.getX(i)>0?0:1],x,y,fade,axis:front-.52*back*(shape.rear??1)});
  }
  return (frame,clothStats,study)=>{
    const dynamics={};
    for(const leg of legs){
      const hip=ease(angle(leg.hip.quaternion),.04,.95);
      const forces=leg.drive(frame,study[leg.side]);
      dynamics[leg.side]=forces;
      leg.sculpt(leg.joint.quaternion,forces,shape,frame.weight);
      leg.local(frame,forces);
      // A damped cuff response to flexion and measured fabric compression.
      const target=hip*(.78+.32*Math.min(1,clothStats.foldMM/2));
      const dt=1/(frame.steps*frame.fps);
      for(let step=0;step<frame.steps;step++){
        leg.rate+=(980*(target-leg.pressure)-49*leg.rate)*dt;
        leg.pressure+=leg.rate*dt;
      }
    }
    if(shape.hem)for(const {i,leg,x,y,fade,axis} of rim){
      const amp=shape.hem*fade*frame.weight*leg.pressure;
      const phase=18*x+1.3*Math.sin(5*x)+.085*leg.rate;
      const roll=Math.sin(phase+6*y);
      const ridge=.5+.5*Math.cos(26*y+3.4*x+.8*roll+.18*leg.rate);
      const lift=.0021*amp*Math.abs(axis)*roll*Math.exp(-9*y);
      const flare=amp*axis*(.00045+.0028*ridge**2+.0006*roll);
      pos.setXYZ(i,pos.getX(i),pos.getY(i)+lift,pos.getZ(i)+flare);
    }
    if(patches)patches.forEach((solve,i)=>{
      dynamics[legs[i].side].cuff=solve(frame,legs[i].pressure,shape.pleat);
    });
    // Keep the two inner lips apart on narrow stances without changing the waist.
    for(const {i,clearance} of seam)
      pos.setX(i,pos.getX(i)+frame.weight*shape.inseam*clearance);
    return dynamics;
  };
}
