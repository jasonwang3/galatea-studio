// Smooth only the posterior skin in a frame aligned to the flexed knee.
// Fit a plane to each patch in its posed coordinates. Transfer the bounded
// depth correction through the actual skinning Jacobian before quantization.
import {MathUtils,Quaternion,Vector3} from "three";

export function kneeSurface(motion,{mesh,rest},side,amount=0,flank=false,cordRelief=0){
  if(!(amount>0||cordRelief>0))return null;
  const joint=motion.pivots["Knee"+side],hip=motion.bones["Hip"+side],knee=motion.bones["Knee"+side];
  const scale=(motion.pivots["Hip"+side].y-joint.y)/.39,points=[],band=[];
  const smooth=MathUtils.smoothstep;
  for(let i=0;i<rest.length;i+=3){
    const x=(rest[i]-joint.x)/scale,y=(rest[i+1]-joint.y)/scale,z=(joint.z-rest[i+2])/scale;
    if(z<(flank?-.024:.007)||Math.abs(y)>.096)continue;
    const theta=Math.atan2(x,z),arc=Math.abs(theta);
    const mask=flank ? (1-smooth(arc,1.15,1.65))*(1-smooth(Math.abs(y),.032,.068))*smooth(arc,.07,.46)
      : smooth(z,.014,.041)*(1-smooth(Math.abs(y),.019,.057))*(1-smooth(Math.abs(x),.024,.055));
    let relief=0,profile=0;
    if(cordRelief>0&&flank){
      // Distal hamstrings diverge towards the two insertions. The two
      // calf heads meet them at slightly different heights.
      const u=side==="L"?theta:-theta, bell=a=>Math.exp(-a*a);
      const lateral=bell((u-.94+.44*Math.tanh((y-.004)/.039))/.285)*bell((y-.021)/.059);
      const medial=bell((u+.85-.38*Math.tanh((y+.012)/.042))/.31)*bell((y-.002)/.053);
      const heads=bell((arc-.57)/.395)*bell((y+.048+.014*Math.tanh(u/.42))/.032);
      const breakLine=bell((y+.018*Math.sin(u*1.5))/.021)*bell((arc-.64)/.49);
      const gain=MathUtils.clamp(cordRelief,0,1);
      relief=gain*(.0028*lateral+.0022*medial+.0025*heads-.00065*breakLine);
      // The flank mask vanishes on the posterior meridian. Fit the calf
      // heads and the distal thigh across that seam as well. Their peaks
      // are offset across the leg and their trough follows the flexion line.
      const channel=bell(u/.72)*(1-smooth(arc,.84,1.2));
      const rise=Math.tanh(u/.41);
      const calf=bell((y+.044+.009*rise)/.029);
      const hamstring=bell((y-.037+.008*rise)/.033);
      const hollow=bell((y+.009*rise)/.023);
      profile=gain*channel*(1-smooth(Math.abs(y),.055,.088))*
        (.0027*calf+.0021*hamstring-.00094*hollow);
    }
    const row={i:i/3,p:new Vector3(),mask,x,y,relief,profile,s:flank?Math.sin(theta):0,t:flank?Math.cos(theta):1};
    points.push(row);
    if(mask||profile)band.push(row);
  }
  for(const row of band)row.near=points.filter(n=>Math.abs(row.x-n.x)<.038&&Math.abs(row.y-n.y)<.045);
  const origin=new Vector3(),q=new Quaternion(),half=new Quaternion(),probe=new Vector3();
  const pos=mesh.geometry.attributes.position;
  return frame=>{
    const flex=2*Math.acos(Math.min(1,Math.abs(knee.quaternion.w)));
    const w=frame.weight*smooth(flex,.3,1.34);
    if(!w)return;
    knee.getWorldPosition(origin);
    hip.getWorldQuaternion(q).multiply(half.identity().slerp(knee.quaternion,.5)).invert();
    const project=(id,v)=>mesh.getVertexPosition(id,v).sub(origin).applyQuaternion(q).divideScalar(scale);
    for(const {i,p} of points)project(i,p);
    for(const {i,p,mask,near,s,t,relief,profile} of band){
      let a=0,b=0,c=0,d=0,e=0,f=0,g=0,h=0,j=0;
      for(const v of near){
        const u=v.p.x-p.x,vz=v.p.z-p.z,depth=t*vz-s*u;
        const x=(t*u+s*vz)/.013,y=(v.p.y-p.y)/.013,r=x*x+y*y;
        if(r>5)continue;
        const wt=Math.exp(-r-(flank?(depth/.016)**2:0)),dz=wt*depth;
        a+=wt;b+=x*wt;c+=y*wt;d+=x*x*wt;e+=x*y*wt;f+=y*y*wt;g+=dz;h+=x*dz;j+=y*dz;
      }
      const A=d*f-e*e,B=e*c-f*b,C=e*b-c*d,det=a*A+b*B+c*C;
      if(det<1e-8)continue;
      const diff=(g*A+h*B+j*C)/det;
      const old=pos.getZ(i),oldX=pos.getX(i);
      const move=d=>{pos.setZ(i,old+t*d);if(flank)pos.setX(i,oldX-s*d);};
      move(.001*scale);
      project(i,probe).sub(p);
      const slope=(t*probe.z-s*probe.x)*1000;
      const fair=MathUtils.clamp(amount,0,1)*MathUtils.clamp(diff/slope,-.0035,.0035);
      move(slope>.45?w*scale*(mask*(fair-relief)-profile):0);
    }
  };
}

// Fit the folded skin in the pose where the crease actually forms. Average
// nearby material points as well as their tangents to avoid pulling opposite
// sides of a tight fold together. Preserve the broad existing curvature.
export function kneeArc(motion,{mesh,rest},side,amount=0){
  if(!(amount>0))return null;
  const joint=motion.pivots["Knee"+side], scale=(motion.pivots["Hip"+side].y-joint.y)/.39;
  const knee=motion.bones["Knee"+side],hip=motion.bones["Hip"+side];
  const pos=mesh.geometry.attributes.position, sign=side==="L"?1:-1;
  const rows=[],active=[],smooth=MathUtils.smoothstep;
  const bell=x=>Math.exp(-x*x);
  for(let i=0;i<rest.length;i+=3){
    const x=(rest[i]-joint.x)/scale, y=(rest[i+1]-joint.y)/scale, z=(joint.z-rest[i+2])/scale;
    if(Math.abs(y)>.133||z<-.037)continue;
    const theta=Math.atan2(x,z),u=sign*theta;
    const mask=(1-smooth(Math.abs(theta),1.09,1.79))*(1-smooth(Math.abs(y),.055,.103));
    const row={i:i/3,t:theta,y,mask,point:new Vector3(),sin:Math.sin(theta),cos:Math.cos(theta)};
    if(mask>0){
      // Two gently diverging insertions, one higher than the other.
      const offset=.012*Math.tanh(u/.6), crest=y+offset;
      const high=bell((u-.8+5*y)/.35)*bell((y-.028)/.06);
      const low=bell((u+.78-4*y)/.34)*bell((y-.008)/.054);
      const middle=bell(u/.8);
      const fold=bell((crest+.002)/.020);
      const bulk=bell((crest+.051)/.033);
      // Spread the two outer ridges laterally. Leave a smaller excursion
      // along the central silhouette, where the bend is already deepest.
      row.lift=.0038*high+.0035*low+.0028*bulk*bell(u/1.15)+
        .0015*bell((crest-.049)/.043)*middle-.00062*fold*middle;
      active.push(row);
    }
    rows.push(row);
  }
  for(const row of active){
    row.near=[];
    for(const n of rows){
      const span=(row.t-n.t)/.39, rise=(row.y-n.y)/.023;
      const r=span*span+rise*rise;
      if(r<4.5)row.near.push([n,Math.exp(-r)]);
    }
  }
  const q=new Quaternion(),half=new Quaternion(),origin=new Vector3(),unit=new Vector3();
  const sample=(i,p)=>mesh.getVertexPosition(i,p).sub(origin).applyQuaternion(q).divideScalar(scale);
  return frame=>{
    const flex=2*Math.acos(Math.min(1,Math.abs(knee.quaternion.w)));
    const gain=MathUtils.clamp(amount,0,1)*frame.weight*smooth(flex,.29,1.2);
    if(!gain)return;
    knee.getWorldPosition(origin);
    hip.getWorldQuaternion(q).multiply(half.identity().slerp(knee.quaternion,.5)).invert();
    for(const row of rows)sample(row.i,row.point);
    for(const {i,mask,point,sin,cos,near,lift} of active){
      // Reject the regular curvature of the rest loop from the average.
      let sum=0,wt=0;
      for(const [n,w] of near){
        const dx=n.point.x-point.x,dz=n.point.z-point.z;
        const depth=dz*cos-dx*sin;
        const along=dx*cos+dz*sin;
        const curvature=.5*along*along/.059;
        const weight=w*bell((depth-curvature)/.021);
        sum+=(depth-curvature)*weight;
        wt+=weight;
      }
      const x=pos.getX(i),z=pos.getZ(i);
      const move=d=>{pos.setX(i,x-sin*d);pos.setZ(i,z+cos*d);};
      move(.001*scale);
      sample(i,unit).sub(point);
      const slope=(cos*unit.z-sin*unit.x)*1000;
      const fair=.0038*Math.tanh((sum/wt)/.0038);
      const target=fair*(.46+.53*Math.abs(sin))-lift;
      const delta=.0056*Math.tanh(target/(.0056*Math.max(slope,.6)));
      move(scale*mask*gain*delta*smooth(slope,.29,.61));
    }
  };
}
