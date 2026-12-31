// Local bind-space corrections on the shared skin. A builder owns a tapered
// displacement field, never a replacement mesh or a second joint transform.
import {MathUtils} from "three";
const bell=x=>Math.exp(-x*x);
const ease=MathUtils.smoothstep;
const bend=b=>2*Math.acos(Math.min(1,Math.abs(b.quaternion.w)));
export function lowerLimb(motion,side,locks,brush={}){
  const hip=motion.pivots["Hip"+side],k=motion.pivots["Knee"+side],a=motion.pivots["Ankle"+side];
  const shin=k.y-a.y,upper=hip.y-k.y,sign=side==="L"?1:-1;
  const leg=motion.meshes.find(m=>m.name==="Leg_"+side);
  const p=motion.rest(leg),out=leg.geometry.attributes.position;
  const fields={hip:[],calf:[],achilles:[],ankle:[],arch:[]},release=[],thigh=[];
  const definition=Math.tanh(1.7*Math.max(0,brush.thigh??0));
  const tendon=Math.max(0,brush.achilles??0);
  // The distal attachment has much less travel than the free tendon.
  // Limit the insertion stroke and taper further shaping into the shank.
  const seated=Math.min(.4,tendon);
  const insertion=Math.tanh(3.2*seated);
  for(let i=0;i<p.count;i++){
    const u=(p.getY(i)-a.y)/shin,t=(p.getY(i)-k.y)/upper;
    const x=sign*(p.getX(i)-a.x)/shin,z=(p.getZ(i)-a.z)/shin;
    const back=1-ease(z,-.052,.006),free=ease(p.getY(i)/a.y,.48,.8);
    if(definition&&t>.105&&t<.54){
      // A planted leg bears load even when its knee is nearly straight.
      // Stagger the higher anterior belly and the lower medial teardrop.
      const cx=k.x+(hip.x-k.x)*t,cz=k.z+(hip.z-k.z)*t;
      const theta=Math.atan2(sign*(p.getX(i)-cx),p.getZ(i)-cz);
      const fade=ease(t,.105,.21)*(1-ease(t,.42,.54));
      const front=.017*bell(theta/.63)*bell((t-.38)/.17);
      const inner=.012*bell((theta+.92)/.55)*bell((t-.23)/.12);
      const outer=.011*bell((theta-1.02)/.65)*bell((t-.345)/.17);
      const rear=.013*bell((Math.abs(theta)-2.9)/.66)*bell((t-.29)/.16);
      const relief=definition*upper*fade*(front+inner+outer+rear);
      thigh.push([i,sign*Math.sin(theta)*relief,Math.cos(theta)*relief]);
    }
    // Fade before reaching the upper cap or the back of the knee.
    if(t>.46&&t<.84)fields.hip.push([i,0,0,-upper*.0035*bell((t-.65)/.082)*(1-ease(z,-.04,.06))]);
    // Release longitudinal strain on the inner back of a flexed thigh.
    // Scale the stroke by femur length and taper it off before either joint.
    if(t>.46&&t<.84&&(brush.hip??0)<0){
      const medial=1-ease(sign*(p.getX(i)-hip.x)/upper,-.10,-.018);
      const rear=1-ease((p.getZ(i)-hip.z)/upper,-.08,.03);
      const v=(t-.64)/.095,fade=ease(t,.46,.51)*(1-ease(t,.78,.84));
      const dy=upper*.095*v*bell(v)*medial*rear*fade;
      if(dy)release.push([i,dy]);
    }
    if(u>.27&&u<.84){
      const belly=bell((u-.635-.042*Math.tanh(24*x))/.152)*ease(u,.27,.46)*(1-ease(u,.72,.84));
      fields.calf.push([i,sign*shin*.0015*Math.tanh(19*x)*belly*back,0,-shin*.0045*belly*back]);
    }
    if(!free)continue;
    if(u>-.16&&u<.48){
      // Recess the flanks above the heel, leaving a narrow cord that fans
      // into the calcaneus. The posterior silhouette follows the same curve.
      const axis=x-.009*ease(u,-.04,.12),rear=1-ease(z,-.07,-.012);
      const neck=bell((u-.104)/.111)*bell(axis/.063);
      const cord=.0036*bell(axis/(.021+.015*bell((u+.044)/.103)))*bell((u-.157)/.181);
      const heel=.005*bell((u+.061)/.061)*bell(axis/.055);
      const taper=free*rear*(1-ease(u,.37,.48));
      const waist=insertion*.018*bell((u+.046)/.068)*bell(axis/.066);
      const freeCord=ease(u,.008,.125);
      const gain=tendon>seated ? (1+.55*(seated+(tendon-seated)*freeCord))/(1+.55*tendon) : 1;
      const contour=(tendon-seated)*freeCord*bell(axis/.06)*
        (.007*bell((u-.142)/.073)-.003*bell((u-.27)/.09));
      fields.achilles.push([i,0,0,shin*taper*gain*(.0135*neck-cord-heel+waist+contour)]);
    }
    if(Math.abs(u)<.18){
      // The outer malleolus sits lower and farther back than the inner one.
      // Keep the dorsal tendon and the sole clear of both prominences.
      const outer=bell((u+.006)/.042)*bell((z+.018)/.046)*ease(x,.012,.06);
      const inner=bell((u-.029)/.038)*bell((z-.008)/.041)*ease(-x,.01,.055);
      const taper=free*(1-ease(Math.abs(u),.12,.18));
      fields.ankle.push([i,sign*taper*shin*(.0125*outer-.011*inner),0,0]);
    }
    if(u<.04&&z>0)fields.arch.push([i,0,free*shin*.0028*bell((z-.169)/.081)*bell((u+.09)/.082)*bell((x+.036)/.08),0]);
  }
  const tips=motion.meshes.filter(m=>m.name.startsWith("Toe_"+side)).map(m=>{
    const r=motion.rest(m);
    let root=Infinity,end=-Infinity;
    for(let i=0;i<r.count;i++){root=Math.min(root,r.getZ(i));end=Math.max(end,r.getZ(i));}
    return {pos:m.geometry.attributes.position,dy:Array.from({length:r.count},(_,i)=>
      (end-root)*.035*ease(r.getZ(i),root+.48*(end-root),end))};
  });
  const gain=key=>1+.55*(brush[key]??0);
  return (frame,forces)=>{
    const flex=ease(bend(motion.bones["Ankle"+side]),.01,.55);
    const calf=Math.sqrt(forces.calf.active);
    const drive={hip:ease(bend(motion.bones["Hip"+side]),.025,.94),calf,
      achilles:.61+.24*calf+.15*flex,ankle:.78+.22*flex,arch:flex};
    for(const [name,nodes] of Object.entries(fields)){
      const w=drive[name]*gain(name)*frame.weight;
      if(w)for(const [i,x,y,z] of nodes)out.setXYZ(i,out.getX(i)+w*x,out.getY(i)+w*y,out.getZ(i)+w*z);
    }
    if(thigh.length){
      const support=locks.includes(side)?1:.4+.24*drive.hip;
      const w=frame.weight*support;
      for(const [i,x,z] of thigh)out.setXYZ(i,out.getX(i)+w*x,out.getY(i),out.getZ(i)+w*z);
    }
    if(release.length){
      const strength=drive.hip*frame.weight*.08*Math.max(-1.5,brush.hip);
      for(const [i,dy] of release)out.setY(i,out.getY(i)+strength*dy);
    }
    // No independent phalange bones on this rig. Preserve the root and
    // every support contact. Only a released foot can use the toe shape.
    const lift=locks.includes(side)?0:(frame.release??0)*gain("toes")*frame.weight;
    if(lift)for(const {pos,dy} of tips)dy.forEach((v,i)=>pos.setY(i,pos.getY(i)+lift*v));
  };
}
