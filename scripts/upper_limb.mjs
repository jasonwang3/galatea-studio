// Corrective shapes on the shared torso and the ten original finger meshes.
// All fields fade before the boundary of their support. No change to skin weights.
import {MathUtils,Quaternion,Vector3} from "three";

export const armZones=["shoulder","underarm","elbow","wrist","fingers"];
const smooth=MathUtils.smoothstep;
const bell=x=>Math.exp(-x*x);
const flex=q=>2*Math.acos(Math.min(1,Math.abs(q.w)));
const gain=(brush,key)=>1+.56*(brush[key]??0);

// Share the strain of bending a length-corrected finger across its skin.
// Keep the entire first ring fixed and work in bind space before quantization.
function fingerSkin(mesh,rest,baseY,loose,rows,tuck){
  const links=[],index=mesh.geometry.index?.array;
  const delta=new Vector3(),end=new Vector3();
  // Partial bends need fewer axial passes. A long axial solve on a
  // shallow curve can pull the tiny end cap through its adjacent ring.
  const axialPasses=loose===1&&!tuck?32:6;
  if(index)for(let k=0;k<index.length;k+=6)for(const [l,r] of [[0,1],[1,2],[2,5],[5,0]]){
    const i=index[k+l],j=index[k+r];
    if(i>=j)continue;
    const d=delta.fromBufferAttribute(rest,i).distanceTo(end.fromBufferAttribute(rest,j));
    const a=rest.getY(i)===baseY?0:1,b=rest.getY(j)===baseY?0:1;
    if(d>1e-6&&a+b)links.push({i,j,d,a:a/(a+b),b:b/(a+b)});
  }
  return out=>{
    const axis=[];
    if(loose&&mesh.name.endsWith("4")){
      const centers=rows.map(({indices})=>indices.reduce((v,i)=>v.add(delta.fromBufferAttribute(out,i)),new Vector3()).divideScalar(indices.length));
      for(const [k,row] of rows.entries()){
        const dir=delta.subVectors(centers[Math.min(centers.length-1,k+1)],centers[Math.max(0,k-1)]).clone().normalize();
        for(const i of row.indices)axis[i]=dir;
      }
    }
    for(let iter=0;iter<(loose?115:50);iter++){
      let moved=false;
      for(const {i,j,d,a,b} of links){
        delta.fromBufferAttribute(out,i).sub(end.fromBufferAttribute(out,j));
        const ratio=delta.length()/d;
        if(ratio<1e-8||Math.abs(ratio-1)<.165)continue;
        moved=true;
        delta.multiplyScalar((MathUtils.clamp(ratio,.836,1.164)-ratio)/ratio);
        if(iter<axialPasses&&axis[i]&&axis[i]!==axis[j]){
          if(a){const w=delta.dot(axis[i]);end.fromBufferAttribute(out,i).addScaledVector(axis[i],a*w);out.setXYZ(i,end.x,end.y,end.z);}
          if(b){const w=delta.dot(axis[j]);end.fromBufferAttribute(out,j).addScaledVector(axis[j],-b*w);out.setXYZ(j,end.x,end.y,end.z);}
          continue;
        }
        if(a)out.setXYZ(i,out.getX(i)+a*delta.x,out.getY(i)+a*delta.y,out.getZ(i)+a*delta.z);
        if(b)out.setXYZ(j,out.getX(j)-b*delta.x,out.getY(j)-b*delta.y,out.getZ(j)-b*delta.z);
      }
      if(!moved)break;
    }
  };
}

// Finger lofts are rows of vertices in the same horizontal plane, including
// both end caps. Rotate whole rows and integrate the centreline between them
// so shortening in a frontal view comes from flexion, not scaling the finger.
function phalanges(mesh,rest,grip,loose,tuck){
  const levels=new Map(),p=new Vector3();
  for(let i=0;i<rest.count;i++){
    const y=rest.getY(i);
    if(!levels.has(y))levels.set(y,{indices:[],center:new Vector3()});
    const row=levels.get(y);
    row.indices.push(i);
    row.center.add(p.fromBufferAttribute(rest,i));
  }
  const rows=[...levels.keys()].sort((a,b)=>b-a).map(y=>levels.get(y));
  const finger=Number(mesh.name.slice(-1)),angle=[.24,.64,.73,.83,.91][finger];
  if(rows.length<2||!angle)throw Error("缺少有效指端");
  let length=0;
  for(const [j,row] of rows.entries()){
    row.center.divideScalar(row.indices.length);
    if(j)length+=row.center.distanceTo(rows[j-1].center);
    row.s=length;
    if(tuck&&finger===4){
      // The GLB numbers vertices by position, not around the knuckle.
      const angle=i=>Math.atan2(rest.getZ(i)-row.center.z,rest.getX(i)-row.center.x);
      row.indices.sort((a,b)=>angle(a)-angle(b));
    }
  }
  const base=rows[0].center,tip=rows.at(-1).center;
  const axis=new Vector3(tip.y-base.y,base.x-tip.x,0).normalize();
  for(const row of rows){
    const t=row.s/length;
    // Spread each hinge across adjacent rings. The thumb has only one IP joint.
    const ramp=(a,b)=>MathUtils.clamp((t-a)/(b-a),0,1);
    row.bend=angle*(finger ? .62*ramp(.21,.60)+.38*ramp(.64,.95) : ramp(.38,.88));
    if(loose&&finger){
      const a=[null,[.26,.78,.52],[.38,.90,.59],[.48,.98,.59],tuck?[.44,.76,.33]:[.35,.78,.49]][finger];
      const hinge=a[0]*ramp(.09,.38)+a[1]*ramp(.38,.73)+a[2]*ramp(.73,.98);
      row.bend=MathUtils.lerp(row.bend,hinge,loose);
    }
    row.cover=finger===4 ? 1-smooth(t,.18-.095*grip,.48+.18*grip) : grip*[0,-.34,-.25,-.35][finger]*(1-smooth(t,.10,.41));
    if(loose)row.cover=MathUtils.lerp(row.cover,finger===4 ? 1-smooth(t,.15,.62) : 0,loose);
    row.pad=finger ? smooth(t,.04,.24)*(1-smooth(t,.30,.57)) : 0;
  }
  const q=new Quaternion(),center=new Vector3(),twist=new Quaternion(),vertical=new Vector3(0,0,1);
  let relax;
  function curl(weight,webbing,stretch,insert,side,splay){
    const out=mesh.geometry.attributes.position;
    center.copy(base);
    for(let j=1;j<rows.length;j++){
      const row=rows[j],prev=rows[j-1];
      // Align the proximal pinky with the heel of the palm before curling
      // the distal joints. Keep the first ring anchored and the arc intact.
      const cover=(row.cover+prev.cover)*.5;
      const t=row.s/length,roll=tuck&&finger===4?.120:0;
      q.setFromAxisAngle(axis,weight*(row.bend+prev.bend)*.5-insert*(.280-.074*grip-roll)*cover);
      const inward=tuck?[0,0,0,.076,.090][finger]*(1-smooth(t,.15,.52)):0;
      const fan=-inward+splay*smooth(t,.23,.62)-(finger===4 ? .088+.018*grip : 0)*Math.abs(insert)*cover;
      if(fan)q.premultiply(twist.setFromAxisAngle(vertical,side*fan));
      center.addScaledVector(p.subVectors(row.center,prev.center).applyQuaternion(q),1+stretch);
      const pad=webbing*row.pad*(1-loose);
      if(!row.bend&&!pad&&!stretch&&!(cover&&insert))continue;
      q.setFromAxisAngle(axis,weight*row.bend-insert*(.20-.095*grip)*row.cover*smooth(row.s/length,0,.16));
      for(const i of row.indices){
        p.fromBufferAttribute(rest,i).sub(row.center);
        // Preserve the close index/middle gap. Only the two outer fingers
        // have lateral room for a wider pad at the proximal joint.
        if(pad){
          if(finger>=3)p.x*=1+.09*pad;
          p.z*=1+.105*pad;
        }
        if(finger===4&&grip){
          const u=MathUtils.lerp(grip,tuck?.2:.6,loose)*smooth(t,0,.19)*(1-smooth(t,.25,.53));
          p.x*=1-.14*u;
          p.z*=1-.13*u;
          if(tuck){
            const pad=smooth(t,.015,.17)*(1-smooth(t,.20,.43));
            p.x*=1+.085*pad*Math.max(0,side*p.x/.005);
            p.z*=1+.06*pad;
          }
        }
        p.applyQuaternion(q).add(center);
        out.setXYZ(i,p.x,p.y,p.z);
      }
    }
    if(stretch||(finger===4&&insert)||(loose&&finger)){
      relax??=fingerSkin(mesh,rest,base.y,loose,rows,tuck);
      if((grip||loose)&&finger===4){
        // Diffuse the correction around each circumference. Re-project
        // after smoothing to keep the little finger clear of buckling.
        const before=out.array.slice(),shift=out.array.slice();
        relax(out);
        for(let pass=0;pass<(tuck?7:3);pass++){
          for(let r=1;r<rows.length-1;r++){
            const {indices,s}=rows[r],lower=rows[r-1],upper=rows[r+1];
            const dt=(s-lower.s)/(upper.s-lower.s);
            for(let k=0;k<indices.length;k++){
              const a=indices[(k+indices.length-1)%indices.length],b=indices[(k+1)%indices.length],v=indices[k];
              for(let u=0;u<3;u++){
                const j=3*v+u;
                const neighbors=out.array[3*a+u]-before[3*a+u]+out.array[3*b+u]-before[3*b+u];
                if(tuck){
                  // Also diffuse along the finger, across unequal ring spacing.
                  const left=3*lower.indices[k%lower.indices.length]+u,right=3*upper.indices[k%upper.indices.length]+u;
                  const avg=MathUtils.lerp(out.array[left]-before[left],out.array[right]-before[right],dt);
                  shift[j]=before[j]+.22*(out.array[j]-before[j])+.15*neighbors+.48*avg;
                }else shift[j]=.45*out.array[j]+.55*before[j]+.275*neighbors;
              }
            }
          }
          out.array.set(shift);relax(out);
        }
      }else relax(out);
    }
  }
  return {mesh,finger,base,tip,length,curl};
}

// Extend the palm slightly between the four proximal pads. Each ray follows
// the actual finger fan, so reversing the palm needs no separate mask.
function palmWeb(ref,labels,fingers,scale){
  const web=[],p=new Vector3();
  for(let i=0;i<ref.count;i++)if(labels[i]==="wrist"){
    p.fromBufferAttribute(ref,i);
    let envelope=0,ridge=0,depth=0;
    for(const {finger,tip,base,length} of fingers){
      if(!finger)continue;
      const t=(base.y-p.y)/(base.y-tip.y);
      if(t<=.06||t>=.57)continue;
      const x=(p.x-MathUtils.lerp(base.x,tip.x,t))/length;
      const w=smooth(t,.06,.34)*(1-smooth(t,.45,.57));
      const pad=w*bell(x/.108);
      envelope=Math.max(envelope,w*bell(x/.235));
      ridge+=pad;
      depth+=pad*(base.z-p.z);
    }
    if(envelope)web.push([i,-(.00093*envelope+.00066*ridge)*scale,.032*depth]);
  }
  return web;
}

export function armSide(motion,side,brush={}){
  const sign=side==="L"?1:-1,sh=motion.pivots["Shoulder"+side],el=motion.pivots["Elbow"+side],wr=motion.pivots["Wrist"+side];
  const body=motion.meshes.find(m=>m.name==="Torso"),ref=motion.rest(body);
  const scale=(sh.distanceTo(el)+el.distanceTo(wr))/.45;
  const lift=1.2*Math.tanh(1.3*Math.max(brush.shoulder??0,0));
  const fields={shoulder:[],underarm:[],elbow:[],wrist:[]};
  const labels=new Array(ref.count),p=new Vector3();
  for(let i=0;i<ref.count;i++){
    p.fromBufferAttribute(ref,i);
    if(p.x*sign<.04*scale)continue;
    const x=(p.x-sh.x)*sign/scale,y=(sh.y-p.y)/scale,z=(p.z-sh.z)/scale;
    const d=p.distanceTo(el)/scale,h=p.distanceTo(wr)/scale;
    if(h<.141)labels[i]="wrist";
    else if(d<.141)labels[i]="elbow";
    else if(x>-.067&&y>-.087&&y<.172&&Math.abs(z)<.124)
      labels[i]=y>.046&&x<.032?"underarm":"shoulder";
    if(!labels[i])continue;
    // Broad deltoid cap, continuous into the hanging upper arm.
    const cap=bell((x-.036)/.050)*bell((y-.007)/.062)*bell(z/.067)*smooth(x,-.037,.028);
    // Lift the posterior deltoid under the acromion and feather into the back.
    const rear=bell((x-.018)/.045)*bell((y+.008)/.055)*bell((z+.026)/.055)
      *smooth(x,-.047,.012)*smooth(y,-.087,-.048);
    // During forward elevation the outer upper arm rotates under the
    // acromion. Carry the added volume down the arm rather than up the neck.
    const crest=lift*bell((x-.026)/.053)*bell((y-.012)/.059)*bell((z-.029)/.053)
      *smooth(x,-.048,.012)*smooth(y,-.087,-.048);
    // After the first correction keep the front roll and spread the
    // additional stroke down the posterior fibres to the upper arm.
    const sweep=smooth(brush.shoulder??0,.3,1.12)*smooth(x,-.056,.017)
      *smooth(y,-.087,-.04)*(1-smooth(y,.094,.165))*bell((z+.032)/.046)
      *bell((y-.009-.39*x)/.082)*bell((x-.025)/.065);
    if(cap+rear+crest+sweep>1e-4)fields.shoulder.push([i,sign*(cap*.0031+rear*.0007+crest*.0028+sweep*.0041),
      cap*.0014+rear*.0023+crest*.0018+sweep*.0024,
      cap*.001*Math.tanh(z/.028)-rear*.0017+crest*.0025-sweep*.0029]);
    // The posterior fold is a separate skin field, independent of clothing.
    const fold=bell((x+.006)/.031)*bell((y-.067)/.031)*bell((z+.025)/.049);
    if(fold>1e-4)fields.underarm.push([i,-sign*.0016*fold,.0011*fold,.0016*fold]);
    if(d<.115){
      const rear=1-smooth((p.z-el.z)/scale,-.034,.016);
      const tip=bell(d/.047)*rear;
      fields.elbow.push([i,sign*.0012*tip,-.0013*tip,-.0039*tip]);
    }
    if(h<.075){
      const u=(p.x-wr.x)*sign/scale,t=(p.z-wr.z)/scale;
      const width=bell(h/.042)*bell(((p.y-wr.y)/scale-.42*u)/.025);
      fields.wrist.push([i,sign*.0011*width*Math.tanh(u/.015),0,.0014*width*Math.tanh(t/.017)]);
    }
  }
  const grip=MathUtils.clamp(brush.fanGrip??0,0,1);
  const loose=MathUtils.clamp(brush.looseFist??0,0,1);
  const tuck=loose===1&&(brush.pinkyTuck??0)>=1;
  const fingerLag=loose===1&&(brush.fingerLag??0)>=1;
  const fingers=motion.meshes.filter(m=>m.name.startsWith("Finger_"+side))
    .map(mesh=>phalanges(mesh,motion.rest(mesh),MathUtils.lerp(grip,1,loose),loose,tuck));
  const tipX=[];
  for(const {finger,tip} of fingers)tipX[finger]=tip.x*sign;
  // In the rest pose a medial thumb means the palm faces away from
  // the front camera. Curl toward the palm on either hand orientation.
  const palm=tipX[0]<tipX[4]?-1:1;
  const webbing=MathUtils.lerp(MathUtils.clamp((brush.webbing??0)/1.5,0,1),.58,grip);
  const stagger=MathUtils.clamp((brush.settle??0)/1.5,0,1);
  const web=webbing?palmWeb(ref,labels,fingers,scale):[];
  // Correct only a short index or long pinky relative to this hand. This
  // adjustment is constant throughout the cycle, including the rest frames.
  const proportion=MathUtils.clamp(brush.proportion??0,0,1);
  const middleFinger=fingers.find(f=>f.finger===2),middle=middleFinger?.length;
  for(const f of fingers){
    const ratio=middle/f.length;
    f.stretch=proportion&&middle ? proportion*(
      f.finger===1 ? MathUtils.clamp(.89*ratio-1,0,.13) :
      f.finger===4 ? MathUtils.clamp(.76*ratio-1,-.14,0) : 0) : 0;
  }
  const cascade=smooth(brush.settle??0,1,1.5);
  const strength=Math.max(grip,smooth(brush.settle??0,.35,.75),smooth(brush.webbing??0,.8,1.25));
  const rim=[],small=fingers.find(f=>f.finger===4),sgn=Math.sign(tipX[4]-tipX[0])*sign;
  if(strength&&small){
    const b=small.base;
    for(let i=0;i<ref.count;i++)if(labels[i]==="wrist"){
      p.fromBufferAttribute(ref,i);
      const y=(b.y-p.y)/scale,x=(p.x-b.x)*sgn/scale;
      const m=smooth(y,-.004-.006*grip,.031+.004*grip)*(1-smooth(y,.04,.062))*smooth(x,-.022-.009*grip,.008);
      if(m)rim.push([i,m*scale]);
    }
  }
  // Bring the low point of the curved palm surface toward the middle
  // phalanx base. A broad falloff moves the fan around the pole as one.
  const arch=[],palmArc=Math.max(grip,MathUtils.clamp(brush.palmArc??0,0,1));
  if(palmArc&&middleFinger){
    const {base}=middleFinger;
    for(let i=0;i<ref.count;i++)if(labels[i]==="wrist"){
      p.fromBufferAttribute(ref,i);
      const y=(base.y-p.y)/scale,x=(p.x-base.x)*sgn/scale;
      const falloff=smooth(y,-.01,.035)*(1-smooth(x,.017,.040))*smooth(x,-.04,-.019);
      if(falloff)arch.push([i,falloff*scale*palmArc]);
    }
  }
  function apply(frame){
    const angle=k=>flex(motion.bones[k+side].quaternion);
    const raise=smooth(angle("Shoulder"),0,.93),bend=smooth(angle("Elbow"),0,1.25);
    const turn=smooth(angle("Wrist"),0,.32),swing=.46*raise+.38*bend+.16*turn;
    const load={shoulder:raise,underarm:raise,elbow:bend,wrist:turn+.16*bend};
    const out=body.geometry.attributes.position;
    for(const [key,nodes] of Object.entries(fields)){
      const w=frame.weight*scale*load[key]*(key==="shoulder"&&lift?1:gain(brush,key));
      if(w)for(const [i,x,y,z] of nodes)out.setXYZ(i,out.getX(i)+x*w,out.getY(i)+y*w,out.getZ(i)+z*w);
    }
    // Even the trailing hand settles as the arm swings. Extra wrist and elbow
    // motion deepen the curl without turning an open hand into a fist.
    const reach=angle("Shoulder")+.78*angle("Elbow")+.55*angle("Wrist");
    const settle=.68*smooth(reach,.015,.20)+.32*smooth(swing,0,.68);
    const pad=webbing*frame.weight*smooth(reach,0,.12);
    if(pad)for(const [i,y,z] of web)out.setXYZ(i,out.getX(i),out.getY(i)+y*pad,out.getZ(i)+z*pad);
    const insert=strength*(small?.stretch?1:frame.weight);
    for(const [i,falloff] of rim){
      const m=falloff*insert;
      out.setXYZ(i,out.getX(i)+m*sgn*(.0028+.0011*grip),out.getY(i)-m*(.0008+.0008*grip),out.getZ(i)+m*palm*(.00165-.0008*grip));
    }
    for(const [i,m] of arch)out.setXYZ(i,out.getX(i),out.getY(i)+m*.002,out.getZ(i)+m*palm*.0038);
    for(const {finger,curl,stretch} of fingers){
      // Shift each finger's response to arm motion without depending on
      // playback order. The same pose can be sampled in either direction.
      const response=stagger?MathUtils.lerp(settle,
        .51*smooth(reach,.025,.24+.045*finger)+.49*smooth(swing,.045,.58+.046*finger),stagger):settle;
      // Relax the trailing digits progressively during the weight transfer.
      const time=frame.index/frame.fps,lag=.075*(finger-1);
      const cycle=Number.isFinite(time)?smooth(time,.27+lag,1.03+lag)*(1-smooth(time,1.57+lag,2.34+lag)):settle;
      const close=finger?MathUtils.lerp(response,.39*settle+.89*cycle,strength):response;
      let weight=frame.weight*MathUtils.clamp(close*(1+.24*(brush.fingers??0)),0,1.15);
      let splay=0;
      if(finger&&cascade){
        const limit=[0,.89,1.07,1.30,1.36][finger];
        const follow=.29*settle+.71*cycle;
        const goal=frame.weight*limit*MathUtils.clamp(follow*(1+.11*(brush.fingers??0)),0,1);
        weight=MathUtils.lerp(weight,goal,cascade);
        splay=frame.weight*cascade*[0,-.066,-.018,.061,.112][finger]*(1-.34*cycle);
      }
      if(grip&&finger){
        const lag=[0,0,.08,.15,.17][finger];
        const phase=Number.isFinite(time)?smooth(time,.20+lag,1.06+lag)*(1-smooth(time,1.53+lag,2.46+lag)):settle;
        const effort=.31*settle+.69*phase;
        weight=MathUtils.lerp(weight,frame.weight*[0,.99,1.16,1.32,1.04][finger]*effort,grip);
        splay=MathUtils.lerp(splay,frame.weight*[0,-.077,-.022,.062,.078][finger]*(1-.19*phase),grip);
      }
      if(loose&&finger){
        const delay=[0,0,.07,.14,.14][finger];
        const phase=Number.isFinite(time)?smooth(time,.14+delay,1.03+delay)*(1-smooth(time,1.54+delay,2.64+delay)):settle;
        const follow=frame.weight*(.36*settle+.64*phase);
        weight=MathUtils.lerp(weight,follow,loose);
        if(fingerLag){
          // The ring finger closes later and releases first. The swinging
          // arms of the knee lift (the sequence with a foot release)
          // need a lighter grip than the sustained reach in the squat.
          if(finger===2||finger===3){
            const trail=finger===2 ? .036 : .13;
            const cycle=Number.isFinite(time)?smooth(time,.14+trail,1+trail)*(1-smooth(time,1.68-trail,2.66-trail)):settle;
            weight=frame.weight*(.34*settle+.66*cycle)*(finger===2 ? .962 : .94);
          }
          const effort=frame.release!==undefined?[1,.68,.61,.58,.61]:[1,.95,.98,.915,.915];
          weight*=effort[finger];
          // The loose grip replaces the generic "fingers" and "settle"
          // channels above. Apply only the reviewed deltas on this path.
          if(frame.release!==undefined&&(brush.posePSD||brush.anatomyFit)&&brush.digitCurl!=null){
            const delay=[0,-.055,-.015,.052,.088][finger]*brush.digitTiming;
            const t=time-delay;
            const pulse=smooth(t,.11,.92)*(1-smooth(t,1.58,2.74));
            weight+=frame.weight*brush.digitCurl*(.25+.75*pulse)*
              [0,.30,.43,.55,.41][finger];
            weight=MathUtils.clamp(weight,0,1.08);
          }
        }
        const fan=tuck?(fingerLag?[0,-.03,0,.009,-.073]:[0,-.03,0,-.020,-.124]):[0,-.03,0,.018,.003];
        splay=MathUtils.lerp(splay,frame.weight*fan[finger],loose);
      }
      const support=MathUtils.lerp(insert,small?.stretch?1:frame.weight,loose);
      if(weight||pad||stretch||(support&&(finger===4||tuck&&finger===3||grip&&finger)))curl(palm*weight,pad,stretch,palm*support,sgn,splay);
    }
  }
  return {labels,fingers,apply};
}
