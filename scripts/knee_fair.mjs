// Fair the folded quad strips in posed space. Include both neighbours of
// each material edge, never cross the fold to the opposite skin surface.
import {MathUtils,Matrix3,Quaternion,Vector3} from "three";
const bell=x=>Math.exp(-x*x), smooth=MathUtils.smoothstep;
export function kneeFair(motion,{mesh,rest},side,amount=0,sculpt={}){
  const join=sculpt.longJoin>0,rings=sculpt.ringShear>0;
  const delta=sculpt.deltaFair>0,sling=sculpt.kneeSling>0;
  if(sling)amount=sculpt.kneeSling;
  if(!(amount>0))return null;
  const k=motion.pivots["Knee"+side],size=(motion.pivots["Hip"+side].y-k.y)/.39;
  const bone=motion.bones["Knee"+side],sign=side==="L"?1:-1;
  const index=mesh.geometry.index.array,pos=mesh.geometry.attributes.position;
  const band=new Map(),core=[],links=[];
  for(let i=0;i<rest.length;i+=3){
    const x=(rest[i]-k.x)/size,y=(rest[i+1]-k.y)/size,z=(k.z-rest[i+2])/size;
    if((join?y<-.226||y>.188:Math.abs(y)>.151)||z<(sling?-.050:-.035))continue;
    const a=Math.atan2(x,z),u=sign*a;
    const mask=join?(1-smooth(Math.abs(y),.084,y<0?.188:.149))*(1-smooth(Math.abs(a),1.38,1.97)):
      delta?(1-smooth(Math.abs(y),.068,.122))*(1-smooth(Math.abs(a),1.38,1.97)):
      (1-smooth(Math.abs(y),.061,.119))*(1-smooth(Math.abs(a),sling?1.65:1.12,sling?2.16:1.82));
    const r={i:i/3,mask,u,t:y*1000,s:Math.sin(a),c:Math.cos(a),n:[],p:new Vector3(),q:new Vector3(),start:new Vector3()};
    if(mask){
      if(delta){
        r.offset=(join?longJoin:rings?ringShear:sculpt.guidedCords?guidedPatch:sculpt.foldContact?contactPatch:skinOffset)(u,y*1000,sculpt).multiplyScalar(.001*size);
        if(join&&sculpt.crestHeight){
          r.offset.addScaledVector(splitRelief(u,y*1000,sculpt),.001*size);
        }
        if(join&&sculpt.railScale){
          r.offset.addScaledVector(railOffset(u,y*1000,sculpt),.001*size*MathUtils.clamp(sculpt.railScale,0,1));
        }
        if(join&&sculpt.hingeScale){
          r.hinge=profilePatch(u,y*1000,sculpt).multiplyScalar(.001*size);
          r.hinge.x*=sign;
        }
        r.offset.x*=sign;
      }else if(sling){
        r.offset=(sculpt.spreadTissue?spread:sculpt.fibreProfile?fibres:insertions)(u,y*1000,sculpt).multiplyScalar(.001*size);
      }else{
        const tilt=.012*Math.tanh(u/.52);
        const longHead=bell((u-.73+.36*Math.tanh(y/.039))/.32)*bell((y-.033)/.064);
        const shortHead=bell((u+.62-.29*Math.tanh((y+.009)/.042))/.36)*bell((y-.012)/.055);
        const calf=bell((y+.061+tilt)/.036)*bell((u-.15)/.95);
        const thigh=bell((y-.068+tilt)/.040)*bell(u/.88);
        const trough=bell((y-.008+tilt)/.031)*bell(u/.70);
        r.depth=.0049*longHead+.0042*shortHead+.0028*calf+.0024*thigh+.002*trough;
        r.glide=.0065*Math.tanh(u/.48)*bell((y-.01)/.085)*bell(u/1.42);
        // In deep flexion the calf and hamstrings come closer. Transfer
        // their displacement into one sloping crease instead of a shelf.
        r.fold=.0022*longHead+.0017*shortHead+.0023*calf+.0008*thigh-
          .0026*bell((y-.005+.022*Math.tanh(u/.57))/.014)*bell(u/.85);
      }
      r.inverse=new Matrix3();
      core.push(r);
    }
    band.set(r.i,r);
  }
  for(let j=0;j<index.length;j+=6)for(const [l,m] of [[0,1],[1,2],[2,5],[5,0]]){
    const a=band.get(index[j+l]),b=band.get(index[j+m]);
    if(!a||!b||a.i>=b.i)continue;
    a.n.push(b);b.n.push(a);
    if(a.mask||b.mask){
      const i=a.i*3,j=b.i*3;
      const d=Math.hypot(rest[i]-rest[j],rest[i+1]-rest[j+1],rest[i+2]-rest[j+2]);
      if(d>.001)links.push({a,b,d,f:a.mask/(a.mask+b.mask)});
    }
  }
  if(delta&&(join||rings||sculpt.guidedCords)){
    fitStrips(band,core,join?sculpt.foldGlide:null);
    if(!join&&(sculpt.pitInset||sculpt.tendonStagger||sculpt.pinchPad||sculpt.calfJoin)){
      const span=core.filter(r=>Math.abs(r.t)<=8).map(r=>rest[3*r.i]);
      if(span.length){
        const width=MathUtils.clamp(Math.max(...span)-Math.min(...span),.064*size,.12*size);
        for(const r of core)r.detail=finishFold(r.u,r.t*size*.001/width,sculpt).multiplyScalar(width);
      }
    }
  }
  const basis=[new Vector3(),new Vector3(),new Vector3()],jac=new Matrix3();
  const diff=new Vector3(),x=new Vector3();
  const q=new Quaternion(),half=new Quaternion();
  const steps=sculpt.archSupport?12:sculpt.spreadTissue?19:sculpt.fibreProfile?12:sling?Math.round(44-24*(sculpt.tendonSweep||0)):21;
  return frame=>{
    const angle=2*Math.acos(Math.min(1,Math.abs(bone.quaternion.w)));
    const w=MathUtils.clamp(amount,0,1)*frame.weight*
      (join||rings?smooth(angle,.03,.82):delta?smooth(angle,.35,1.38):smooth(angle,.32,sculpt.fibreProfile?1.45:sling?1.15+.3*(sculpt.tendonSweep||0):1.15));
    if(!w)return;
    for(const r of band.values())r.start.copy(mesh.getVertexPosition(r.i,r.p));
    const compression=smooth(angle,1.12,1.36);
    if(delta){
      // Smooth displacement gradients instead of absolute positions, so
      // the original skin relief is not shrunk at each relaxation step.
      for(const r of band.values()){
        r.p.fromBufferAttribute(pos,r.i).sub(x.fromArray(rest,r.i*3));
        if(r.mask&&!join)r.p.addScaledVector(r.offset,r.mask*w);
      }
      if(join||rings||sculpt.guidedCords){
        for(const r of core)if(r.kernel){
          r.q.set(0,0,0);
          for(const {v,weight} of r.kernel)r.q.addScaledVector(v.p,weight);
        }
        for(const r of core)if(r.kernel){
          const e=join?bell(r.t/104)*(1-smooth(Math.abs(r.t),85,148)):bell(r.t/64)*(1-smooth(Math.abs(r.t),62,86));
          r.p.lerp(r.q,sculpt.deltaFair*e*w*r.mask);
          if(r.detail){
            diff.copy(r.detail);
            diff.x*=sign;
            r.p.addScaledVector(diff,w*r.mask);
          }
        }
      }else for(let j=0;j<Math.round(8*sculpt.deltaFair);j++){
        for(const r of core){
          r.q.set(0,0,0);
          for(const v of r.n)r.q.add(v.p);
          if(r.n.length)r.q.divideScalar(r.n.length);
        }
        for(const r of core)if(r.n.length>=3)r.p.lerp(r.q,.63*w*r.mask);
      }
      for(const r of band.values()){
        if(join&&r.mask)r.p.addScaledVector(r.offset,w*r.mask);
        if(r.mask)r.p.add(x.fromArray(rest,r.i*3)).sub(diff.fromBufferAttribute(pos,r.i));
        else r.p.copy(r.start);
      }
    }else if(sling){
      // Work in the joint bisector. A displacement along it must rotate
      // with the leg, even when the whole pelvis has moved.
      motion.bones["Hip"+side].getWorldQuaternion(q).multiply(half.identity().slerp(bone.quaternion,.5));
      for(const r of core){
        diff.copy(r.offset);
        diff.x*=sign;
        r.p.addScaledVector(diff.applyQuaternion(q),w*r.mask);
      }
    }
    for(let j=0;!delta&&j<steps;j++){
      const factor=sling?.75*w:j<12?.68:.68*(1-compression);
      for(const r of core){
        if(r.n.length<3)continue;
        r.q.set(0,0,0);
        for(const v of r.n)r.q.add(v.p);
        r.q.divideScalar(r.n.length);
      }
      for(const r of core)if(r.n.length>=3)r.p.lerp(r.q,factor*r.mask);
    }
    for(const r of core){
      const {i,p,start}=r;
      x.fromBufferAttribute(pos,i);
      for(let c=0;c<3;c++){
        pos.setComponent(i,c,x.getComponent(c)+.001);
        mesh.getVertexPosition(i,basis[c]).sub(start).multiplyScalar(1000);
        pos.setComponent(i,c,x.getComponent(c));
      }
      const [a,b,c]=basis;
      jac.set(a.x,b.x,c.x,a.y,b.y,c.y,a.z,b.z,c.z);
      r.inverse.copy(jac).invert();
      if(delta)p.applyMatrix3(jac).add(start);
      if(sling)continue;
      diff.subVectors(p,start).applyMatrix3(r.inverse).clampLength(0,.003*size);
      const depth=MathUtils.lerp(r.depth,r.fold,compression);
      diff.y+=r.glide*size*MathUtils.lerp(1,-.0012/.0065,compression);
      diff.x+=r.s*depth*size;
      diff.z-=r.c*depth*size;
      p.copy(start).addScaledVector(diff.applyMatrix3(jac),w*r.mask);
    }
    // Resist shortening of the already compressed strips on the inside
    // of the bend. Project in posed metres, with room for quantization.
    function projectEdges(){
      for(let sweep=0;sweep<18;sweep++){
        let moved=false;
        for(const {a,b,d,f} of links){
          diff.subVectors(b.p,a.p);
          const current=diff.length();
          if(current<1e-9)continue;
          const target=MathUtils.clamp(current,.622*d,1.479*d);
          if(target===current)continue;
          diff.multiplyScalar((current-target)/current);
          a.p.addScaledVector(diff,f);
          b.p.addScaledVector(diff,f-1);
          moved=true;
        }
        if(!moved)break;
      }
    }
    projectEdges();
    if(join&&sculpt.hingeScale){
      // The centre sets the side silhouette. Move the oblique rim
      // separately and unload the calf in the actual joint bisector.
      motion.bones["Hip"+side].getWorldQuaternion(q).multiply(half.identity().slerp(bone.quaternion,.5));
      const bend=frame.weight*MathUtils.clamp(sculpt.hingeScale,0,1)*smooth(angle,.31,1.38);
      for(const r of core)r.p.addScaledVector(diff.copy(r.hinge).applyQuaternion(q),r.mask*bend);
      projectEdges();
    }
    for(const {i,p,start,inverse} of core){
      diff.subVectors(p,start).applyMatrix3(inverse);
      x.fromBufferAttribute(pos,i).add(diff);
      pos.setXYZ(i,x.x,x.y,x.z);
    }
  };
}

// Two spreading hamstring insertions and the staggered heads of the
// gastrocnemius. Material coordinates (angle, mm) keep the crests attached
// to their respective skin strips. Sweep moves the insertions outwards,
// while glide changes the obliquity without deepening the whole crease.
function insertions(u,t,{tendonSweep=0,calfLift=.65,foldGlide=.55,cordLift=.7,pitDepth=.65}){
  const mix=(a,b)=>MathUtils.lerp(a,b,tendonSweep),side=Math.tanh(u/.63);
  const glide=3*foldGlide-1,cords=1.5*cordLift,body=1.5*calfLift;
  const high=bell((u-mix(1.35,1.48)+mix(.006,.01)*t)/.38)*bell((t-29)/50);
  const low=bell((u+mix(1.41,1.4)-mix(.007,.008)*t)/.38)*bell((t-3)/47);
  const head=bell((u-.53)/.54)*bell((t+62)/36)+.84*bell((u+.42)/.58)*bell((t+47)/32);
  const tip=bell((t+52+9*side)/29)*bell(u/1.09);
  const upper=bell((t-62+12*side)/36)*bell(u/1.08);
  const rim=bell((t+mix(54,62)+10*side)/41)*bell((Math.abs(u)-mix(1.32,1.14))/mix(.48,.52));
  const pit=3.3*pitDepth*bell((t-6-17*side*glide)/17)*bell((u+.06)/mix(1.15,1.45));
  const posterior=cords*(5.9*high+4.4*low)+body*(2.4*head+2.5*tip+2.7*upper)-pit;
  const width=cords*(mix(6.5,7.5)*high+5.4*low)+body*(3*head+1.3*upper+5*rim)-pit;
  const rise=glide*3.5*side*bell(t/68)*bell(u/1.12);
  return new Vector3(Math.sin(u)*width,rise,-posterior);
}

// Transfer compressed tissue into a pair of narrow longitudinal ridges.
// The negative lobe (cut) separates the raised tendon from its flank.
// Flexors and calf heads are centred at different heights on each side.
function fibres(u,t,{tendonSweep,foldGlide,cordLift,calfLift,pitDepth}){
  const a=Math.abs(u),slide=3*foldGlide-1;
  const cords=1.5*cordLift,body=1.5*calfLift,saddle=1.5*pitDepth;
  const side=Math.tanh(u/.5);
  const tendon=bell((u-1.02-.19*tendonSweep+(.005+.002*tendonSweep)*t)/.23)*bell((t-22)/60)+.8*bell((u+.95-.004*t)/.25)*bell((t-3)/50);
  const cut=bell((u-1.31-.23*tendonSweep+(.005+.002*tendonSweep)*t)/.2)*bell((t-6)/41)+bell((u+1.3-.002*t)/.23)*bell((t+18)/45);
  const belly=bell((u-.75)/.53)*bell((t+58)/35)+bell((u+.78)/.55)*bell((t+44)/33);
  const head=bell((t+37-13*side*slide)/36)*bell((a-1.39)/.38);
  const drop=bell((t-6-25*side*slide)/20)*bell((a-1.1)/.67);
  const outer=bell((t-40+11*side)/46)*bell((a-1.53)/.35);
  const anchor=bell((u-.6-.002*t)/.27)*bell((t+34+11*side)/38)+bell((u+.47+.001*t)/.28)*bell((t+29+12*side)/31);
  const flexor=bell((a-.76+.005*t)/.26)*bell((t-46-14*side)/35);
  const root=bell((a-1.18)/.36)*bell((t-4+20*side)/28);
  const z=body*(5*anchor+4*flexor+2*root)+cords*(7*tendon-.8*cut)+body*(3*belly+1.8*head+1.5*outer)-saddle*2.1*drop;
  const d=body*(2.5*anchor+4*flexor+4*root)+cords*(6*tendon-1.1*cut)+body*(4*belly+5*head+4*outer)-saddle*3*drop;
  const dy=slide*3*side*bell(t/57)*bell(u/1.6);
  return new Vector3(Math.sin(u)*d,dy,-z);
}

// Distribute longitudinal compression on both sides of the hollow. Leave
// the centre free to turn, in contrast to stretching the entire shin.
function spread(u,t,{tendonSweep,foldGlide,cordLift,calfLift,pitDepth,archSupport}){
  if(archSupport){
    // Continue the posterior profile into the two muscle bellies. Spread
    // the sides longitudinally while retaining a shorter central radius.
    const a=Math.abs(u),span=bell((a-.79)/.65);
    const shift=(3*foldGlide-1)*11*Math.tanh(u/.48);
    const cord=bell((a-.8+.004*(t-12))/.23)*bell((t-6-shift)/68);
    const head=bell((a-.58-.001*t)/.47)*bell((t+52+shift)/36);
    const ham=bell((a-1.17+.003*t)/.48)*bell((t-39+shift)/52);
    const roll=bell((a-1.02)/.56)*bell((t+2-shift)/34);
    const hollow=bell((a-1.38)/.37)*bell((t+6+shift)/31);
    const arch=archSupport*(4.8*bell((t-41-shift)/19)+3.6*bell((t+48+shift)/21))*bell(u/.63);
    const z=5*cord*cordLift+calfLift*(arch+4*head+1.3*ham)+pitDepth*(2.9*roll-.8*hollow);
    const d=2.5*cord*cordLift+calfLift*(4.6*head+3.8*ham)+pitDepth*(2.8*roll-1.8*hollow);
    return new Vector3(1.5*Math.sin(u)*d,bell(t/48)*span*(.2*t*tendonSweep+shift*.37),-1.5*z);
  }
  const a=Math.abs(u),span=bell((a-.84)/.71);
  const shift=(3*foldGlide-1)*16*Math.tanh(u/.45);
  const cord=bell((a-.65-.008*(t-9))/.24)*bell((t-20-shift)/57);
  const head=bell((a-.64+.004*(t+24))/.41)*bell((t+45+shift)/41);
  const ham=bell((a-1.2+.003*t)/.47)*bell((t-48+shift)/58);
  const roll=bell((a-.87)/.59)*bell((t+3-shift)/31);
  const hollow=bell((a-1.32)/.45)*bell((t+8+shift)/31);
  const z=cordLift*5.6*cord+calfLift*(4.9*head+1.4*ham)+pitDepth*(2.9*roll-1.1*hollow);
  const d=cordLift*5.6*cord+calfLift*(4*head+3.6*ham)+pitDepth*(1.8*roll-1.8*hollow);
  const dy=bell(t/48)*span*(.25*t*tendonSweep+shift*.41);
  return new Vector3(Math.sin(u)*d*1.5,dy,-z*1.5);
}

// A moving least-squares fit in unrolled *material* coordinates. The
// joint is sampled more densely near the bend. Weight by local row spacing
// and reproduce linear fields exactly so neither the fold nor the tendon
// is shifted towards the denser rows. Precompute once per leg and clip.
function fitStrips(band,core,glide=null){
  const rows=new Map();
  for(const v of band.values()){
    v.spacing=Math.max(1,...v.n.map(n=>Math.abs(n.t-v.t)));
    const j=Math.floor(v.t/40);
    if(!rows.has(j))rows.set(j,[]);
    rows.get(j).push(v);
  }
  const matrix=new Matrix3();
  for(const r of core){
    if(Math.abs(r.t)>=(glide===null?86:148))continue;
    // Advect the existing displacement field along the skin. Fit at
    // the new location so a flat or linear displacement stays exact.
    const shift=glide===null?0:18*(2*glide-1)*Math.tanh(r.u/.55)*bell(r.u/1.15)*bell((r.t+12)/72);
    const target=r.t+shift,near=[],row=Math.floor(target/40);
    const m=matrix.elements;
    m.fill(0);
    for(let j=row-1;j<=row+1;j++)for(const v of rows.get(j)??[]){
      const du=(v.u-r.u)/(glide===null?.24:.19),dt=(v.t-target)/18;
      const dist=du*du+dt*dt;
      if(dist>4.5)continue;
      const weight=Math.exp(-dist)*v.spacing;
      near.push({v,weight,du,dt});
      m[0]+=weight;m[1]+=weight*du;m[2]+=weight*dt;
      m[4]+=weight*du*du;m[5]+=weight*du*dt;m[8]+=weight*dt*dt;
    }
    m[3]=m[1];m[6]=m[2];m[7]=m[5];
    if(matrix.determinant()<1e-8)continue;
    const [a,b,c]=matrix.invert().elements;
    for(const v of near)v.weight*=a+b*v.du+c*v.dt;
    r.kernel=near;
  }
}

// Four independent, small corrections after fitting. Longitudinal distances
// and displacements are fractions of the actual knee width. The centre
// cannot pull the supporting ridges down with it. The ordinary posed edge
// constraints still apply after the finish pass.
function finishFold(u,v,{pinchPad=0,pitInset=0,tendonStagger=0,calfJoin=0}){
  const a=Math.abs(u),side=Math.tanh(u/.34);
  const tip=bell((u-.95+.56*v)/.22)*bell((v-.075)/.18);
  const hollow=bell(u/.23)*bell((v-.045)/.2);
  const ridge=bell((a-.61+.3*v)/(.22-.05*side))*bell((v-.12-.04*side)/.26);
  const lip=bell((a-.58)/.42)*bell((v+.39+.11*side)/.4);
  const rise=.01*pinchPad*tip+(.014+.004*side)*tendonStagger*ridge-.008*calfJoin*lip;
  return new Vector3(Math.sin(u)*rise,0,-Math.cos(u)*rise+.02*pitInset*hollow);
}

function guidedPatch(u,t,{tendonSweep,cordLift,calfLift,foldGlide,pitDepth,foldContact,guidedCords}){
  const side=Math.tanh(u/.42),a=Math.abs(u),s=17*(3*foldGlide-1)*side;
  const line=a-1.14+.0055*t;
  const tendon=bell(line/.23)*bell((t-29-s)/56);
  const cut=bell((line-.28)/.26)*bell((t-32-s)/50);
  const upper=bell((t-69+s)/42)*bell((a-1.22)/.49);
  const head=bell((a-.77-.003*t)/.49)*bell((t+61-s)/44);
  const twist=bell((a-1.36)/.44)*bell((t+66+s)/47);
  const flexor=bell((a-.54+.003*t)/.18)*bell((t-9+s)/48);
  const flexor2=bell((a-.31-.003*t)/.21)*bell((t+53-s)/38);
  const profile=bell(u/.45)*(bell((t-44)/27)+.87*bell((t+56)/35));
  const z=t-4+s*.57,centre=bell(u/.46);
  const pressure=2.5*bell(z/13)*centre;
  const radial=cordLift*(5.6*tendon-1.25*cut)+guidedCords*(4.3*flexor+2.3*flexor2+2.2*upper)+
    calfLift*(4*head+3*twist)+foldContact*2.3*profile-pitDepth*pressure;
  const dy=tendonSweep*bell(t/55)*bell((a-.66)/.65)*(.14*t+.24*s)+pitDepth*centre*bell(z/14)*(.08*z);
  return new Vector3(Math.sin(u)*radial,dy,-Math.cos(u)*radial);
}

// Model a short, slanted contact area independently from the much longer
// hamstrings and calf. The two bellies spread on opposite sides of the
// fold. Keep the small central indentation away from the tendon crests.
function contactPatch(u,t,{tendonSweep,cordLift,calfLift,foldGlide,pitDepth,foldContact}){
  const side=Math.tanh(u/.42),a=Math.abs(u),s=13*(3*foldGlide-1)*side;
  const line=a-1.28+.007*t;
  const tendon=bell(line/.32)*bell((t-17-s)/64);
  const upper=bell((t-62+s)/37)*bell((a-.87)/.61);
  const head=bell((a-.87-.002*t)/.52)*bell((t+50-s)/43);
  const twist=bell((a-1.37)/.61)*bell((t+55+s)/39);
  const relief=bell((t-5-s)/29)*bell((a-.74)/.47);
  const profile=bell(u/.43)*(bell((t-38)/24)+.87*bell((t+48)/33));
  const z=t-3+s*.65,centre=bell(u/.45);
  const pressure=3.25*bell(z/11)*centre;
  const radial=cordLift*(4.8+.96*side)*tendon+foldContact*(4*upper+3.3*relief)+
    calfLift*(4*head+3*twist+4*profile)-pitDepth*pressure;
  const dy=tendonSweep*bell(t/55)*bell((a-.86)/.55)*(.14*t+.24*s)+pitDepth*centre*bell(z/14)*(.08*z);
  return new Vector3(Math.sin(u)*radial,dy,-Math.cos(u)*radial);
}

function profilePatch(u,t,{hingeDepth:bed,hingeCord:outer,hingeFill:inner,hingeTilt,hingeCalf:calf,hingeReach:reach,hingeSlide:glide}){
  const a=Math.sqrt(.001+u*u),side=Math.tanh(u/.4),tilt=(2*hingeTilt-1)*side;
  const tip=bell((t-8-10*tilt)/13)*bell(u/.365);
  const cord=bell((a-.62+.0037*t)/.22)*bell((t-12+13*tilt)/65);
  const fill=bell((a-.87+.003*t)/.32)*bell((t-5-12*tilt)/33);
  const head=bell((a-.67-.002*t)/.36)*bell((t+51+18*tilt)/48);
  const ridge=bell((a-.87+.006*t)/.27)*bell((t-38-18*tilt)/59);
  const calfSlope=bell((t+66)/37)*bell(u/.62);
  const groove=bell((t-11-12*tilt)/42)*bell((a-.34)/.22);
  const sideWall=outer*4.4*cord+inner*2.8*fill+calf*3.7*head+reach*2.1*ridge;
  const flank=bell((t-39-17*tilt)/35)*bell((a-.37+.001*t)/.31);
  const rear=bell((t+52-21*tilt)/42)*bell((a-.42-.001*t)/.34);
  const depth=reach*2*flank+calf*1.8*rear-bed*3.7*tip+sideWall*Math.cos(u)-.85*groove;
  return new Vector3(Math.sin(u)*sideWall,-3.7*glide*calfSlope,-depth);
}

// A repairer may draw smooth, oblique strips on the fitted displacement
// field. Bound *combined* travel to keep overlapping strokes local.
// Parameters are normalized. Never evaluate code or coordinates from text.
function railOffset(u,t,brush){
  let depth=0,rise=0;
  for(let n=0;n<5;n++){
    const key="rail"+n;
    if(!(key+"U" in brush))break;
    const a=brush[key+"U"],b=brush[key+"V"],y=90*brush[key+"Y"];
    const span=25+70*brush[key+"Span"],width=.18+.34*brush[key+"Width"];
    const z=(t-y)/span;
    const center=MathUtils.lerp(a,b,smooth(z,-1,1));
    const mask=bell(z)*bell((u-center)/width);
    depth+=brush[key+"Depth"]*mask;
    rise+=brush[key+"Glide"]*mask;
  }
  const m=(1-smooth(Math.abs(u),1.03,1.52))*(1-smooth(Math.abs(t),87,127));
  const d=3.4*m*Math.tanh(depth);
  return new Vector3(Math.sin(u)*d,m*3*Math.tanh(rise),-Math.cos(u)*d);
}

// Distinct long and short insertions over a fitted calf patch. Shift
// each crest along the limb without moving the lateral thigh or patella.
function splitRelief(u,t,{crestHeight,headHeight,crestBalance}){
  const side=Math.tanh(u/.41),a=Math.sqrt(u*u+.01);
  const shift=side*(2*crestBalance-1);
  const lobe=bell((a-.57+.0036*t-.032*side)/.222)*bell((t-16-17*shift)/56);
  const calf=bell((a-.71-.0025*t+.05*side)/.34)*bell((t+57+18*shift)/44);
  const flank=bell((a-.95+.003*t)/.29)*bell((t-27-12*shift)/64);
  const separation=bell((a-.38-.002*t)/.27)*bell((t+23+12*shift)/32);
  const z=crestHeight*(3.2*lobe+1.1*flank)+headHeight*(2.7*calf-.91*separation);
  return new Vector3(Math.sin(u)*z*1.36,0,-Math.cos(u)*z);
}

// Carry each hamstring towards the diagonally opposite calf head. Extend
// the transition beyond the first change in calf curvature. A short radial
// fade at that level produces a visible horizontal shelf after skinning.
function longJoin(u,t,{pitDepth:bed,cordLift:outer,calfLift:calf,foldGlide,tendonSweep:glide,medialCord:inner,cordGap:reach}){
  const a=Math.sqrt(u*u+.0025),side=Math.tanh(u/.52),s=side*(2*foldGlide-1);
  const mark=1-smooth(a,1.02,1.58);
  const pr=bell((a-.96+.005*t)/.30)*bell((t-7-8*s)/63);
  const rear=bell((a-.48+.003*t)/.32)*bell((t-44-13*s)/70);
  const sol=bell((a-1.13)/.58)*bell((t+61-15*s)/63);
  const head=bell((a-.43-.002*t)/.41)*bell((t+100+15*s)/54);
  const rim=bell((a-.85)/.49)*bell((t+25-8*s)/27);
  const glen=bell((a-.69+.004*t)/.23)*bell((t-9+14*s)/45);
  const floor=bell(u/.33)*bell((t-5-5*s)/16);
  const x=mark*(outer*3.5*pr+inner*2.8*rear+calf*(5.2*sol+1.3*rim)-reach*1.5*glen);
  const flank=bell((a-.56-.001*t)/.39)*bell((t+80+13*s)/64);
  const sp=bell(u/.78)*bell((t+15*s+88)/52);
  const band=bell((t-77-12*s)/57)*bell(u/.88);
  const z=mark*(outer*4.2*pr+inner*3.8*rear+calf*(3.4*sol+3.8*head+1.1*rim+
    2.8*flank+2.6*sp+2.2*band)-reach*1.9*glen-bed*2.6*floor);
  const y=mark*glide*(.12*t-5*s)*bell(t/47);
  return new Vector3(Math.sin(u)*x,y,-z);
}

// Apply a tangential shear to successive skin rings. The folds travel
// across the knee with the two insertions, without cutting further into
// the centre. Positions and radial offsets are in reference-leg mm.
function ringShear(u,t,{pitDepth:bed,cordLift:outer,calfLift:calf,foldGlide,tendonSweep:glide,ringTurn,cordGap:inner}){
  const sweep=2*foldGlide-1,reach=2*ringTurn-1;
  const a=Math.sqrt(u*u+.01),side=Math.tanh(u/.44),s=14*side*sweep;
  const gate=bell((t-8)/85);
  const line=a-1.07+.007*t-.003*s;
  const cord=bell(line/(.234-.04*side))*bell((t-15-s)/70);
  const cut=bell((line-.34)/.31)*bell((t-21-s)/52);
  const long=bell((a-1.47+.001*t)/.37)*bell((t-46+s)/52);
  const head=bell((a-.48-.002*t)/.29)*bell((t+35+s)/47);
  const sole=bell((a-1.14-.002*t)/.52)*bell((t+67+s)/34);
  const rim=bell((a-.7-.004*t)/.38)*bell((t+54+s)/41);
  const bite=bell((t-8-.75*s)/27)*bell(u/.49);
  const gap=bell((a-.62+.004*t)/.18)*bell((t-14+s)/49);
  const d=outer*(5.2*cord-1.3*cut+5.3*long)+calf*(2.3*head+5.5*sole+2.8*rim)-
    bed*3.5*bite-inner*1.35*gap-1.7*bell((t-53+s)/51)*bell((a-.55+.002*t)/.21);
  const bend=glide*gate*bell((a-.9)/.68);
  const twist=(t-5)*reach*.125*bell(t/55)*bell((a-.69)/.6);
  return new Vector3(Math.sin(u)*d+Math.cos(u)*twist, bend*(.12*t+.46*s),-Math.cos(u)*d+Math.sin(u)*twist);
}

function skinOffset(u,t,{tendonSweep,foldGlide,cordLift,calfLift,pitDepth,splitCords}){
  if(splitCords){
    // The two crests are separated by a recessed bed, not blurred into
    // the central low point. Distances here are mm on the reference leg.
    const a=Math.abs(u),side=Math.tanh(u/.48),shift=17*(3*foldGlide-1)*Math.tanh(u/.58);
    const line=a-.59+.0035*t;
    const tendon=bell(line/.165)*bell((t-14-shift)/49);
    const pinch=bell((line-.23)/.215)*bell((t+6-shift)/39);
    const calf=bell((a-.62-.003*t)/.32)*bell((t+55+shift)/27);
    const upper=bell((a-.83)/.41)*bell((t-58+shift)/33);
    const base=bell((t-3+shift)/31)*bell((a-1.05)/.53);
    const lift=cordLift*(4*tendon-1.2*pinch)+calfLift*(3*calf+1.8*upper)+pitDepth*base;
    const edge=.43*bell((u-.94)/.24)*bell((t-8)/11);
    const hollow=.68*bell(u/.22)*bell((t-3+4*side)/25);
    const crest=(.68+.17*side)*bell(line/.19)*bell((t-8-2.55*side)/30);
    const change=1.5*lift+splitCords*(edge+crest-hollow);
    const rise=tendonSweep*(t*.17+shift*.29)*bell(t/50)*bell((a-.95)/.53);
    return new Vector3(Math.sin(u)*change,rise,-Math.cos(u)*change);
  }
  const a=Math.abs(u),shift=16*Math.tanh(u/.58)*(3*foldGlide-1);
  const tendon=bell((a-.76+.004*t)/.32)*bell((t-13-shift)/62);
  const pinch=bell((a-1.32+.004*t)/.45)*bell((t+6+shift)/37);
  const calf=bell((a-.58)/.54)*bell((t+58+shift)/34);
  const upper=bell((a-.74)/.6)*bell((t-54+shift)/40);
  const base=bell((t-3+shift)/29)*bell(u/.68);
  const lift=1.5*(cordLift*(4*tendon-1.5*pinch)+calfLift*(3.4*calf+3*upper)+pitDepth*base);
  const rise=tendonSweep*(t*.20+shift*.35)*bell(t/60)*bell(u/1.24);
  return new Vector3(Math.sin(u)*lift,rise,-Math.cos(u)*lift);
}
