// Bounded brush fields in material coordinates, after the bulk solvers and
// before collision projection, quantization, measurement and export.
import {MathUtils} from "three";
const smooth=MathUtils.smoothstep;
const bell=x=>Math.exp(-x*x);

export function localSculpt(motion,parts,{relief=0,crease=0,wrap=0,slope=0,blend=0,dart=0}={}){
  const patches=[];
  if(relief||crease)for(const side of ["L","R"]){
    const {mesh,rest}=parts["Leg_"+side];
    const k=motion.pivots["Knee"+side],scale=(motion.pivots["Hip"+side].y-k.y)/.39;
    const pos=mesh.geometry.attributes.position.array,sign=side==="L"?1:-1;
    const field=[];
    for(let i=0;i<rest.length;i+=3){
      const x=sign*(rest[i]-k.x)/scale,y=(rest[i+1]-k.y)/scale,z=(k.z-rest[i+2])/scale;
      if(Math.abs(y)>.11||z<.012)continue;
      const mask=scale*smooth(z,.012,.042)*(1-smooth(Math.abs(y),.07,.11));
      const lateral=Math.abs(x),ridge=.024+.22*Math.abs(y);
      const tendon=bell((lateral-ridge)/.010)*bell((y-.006)/.042);
      const calf=bell((lateral-.019)/.016)*bell((y+.042+.18*x)/.028);
      const creaseBand=bell(y/.020)*smooth(lateral,.005,.022)*(1-smooth(lateral,.032,.055));
      const dy=(.28*crease+.07*blend)*creaseBand*(.003-.23*x);
      // A second pass replaces the straight groove with a staggered
      // transition, feathering the ends without cutting the centre deeper.
      const arch=bell((y+.27*x)/.021)*smooth(lateral,.006,.024);
      const shoulder=bell((lateral-.022)/.010)*bell((y+.012)/.034);
      const dz=-blend*(.0013*arch+.0007*shoulder)+crease*(.0013*creaseBand*bell((y+.16*x)/.010)-.00032*bell(x/.014)*bell(y/.005))
        -relief*(.0024*tendon+.003*calf);
      field.push({i,dy:mask*dy,dz:mask*dz});
    }
    patches.push(frame=>{
      const flex=2*Math.acos(Math.min(1,Math.abs(motion.bones["Knee"+side].quaternion.w)));
      const f=frame.weight*smooth(flex,.1,1.38);
      for(const {i,dy,dz} of field){pos[i+1]+=f*dy;pos[i+2]+=f*dz;}
    });
  }
  if(parts.Bandeau&&(wrap||slope)){
    const {rest,mesh}=parts.Bandeau,pos=mesh.geometry.attributes.position.array;
    let high=-Infinity,low=Infinity,width=0;
    for(let i=0;i<rest.length;i+=3){
      high=Math.max(high,rest[i+1]);low=Math.min(low,rest[i+1]);width=Math.max(width,Math.abs(rest[i]));
    }
    const field=[];
    for(let i=0;i<rest.length;i+=3){
      const u=rest[i]/width,v=(rest[i+1]-low)/(high-low);
      const rear=smooth((.04-rest[i+2])/width,-.08,.64);
      const side=smooth(Math.abs(u),.44,.94);
      const extent=width/.128;
      const rim=smooth(v,.18,1),wing=bell((v-.64)/.34);
      const dx=-(.009*wrap+.019*dart*smooth(v,.21,.61))*u*side*wing*(.55+.45*rear);
      const dz=.015*wrap*rear*smooth(v,.4,.98)+dart*rear*(
        .01*smooth(v,.34,.62)*bell((v-.67)/.26)+.011*side*rim);
      const dy=-.043*slope*rear*rim*(1-.42*side)
        +dart*(.012*side*rim-.009*rear*wing*(1-side));
      // Move the interior cap fan with its boundary instead of leaving
      // a raised central vertex after lowering the back neckline.
      if(dart&&v>.999&&Math.hypot(u,(rest[i+2]-.04)/width)<.32){
        field.push({i,dx:0,dy:-.048*slope*extent,dz:0});
        continue;
      }
      field.push({i,dx:dx*extent,dy:dy*extent,dz:dz*extent});
    }
    patches.push(()=>{
      for(const {i,dx,dy,dz} of field){
        pos[i]+=dx;pos[i+1]+=dy;pos[i+2]+=dz;
      }
    });
  }
  return frame=>{for(const apply of patches)apply(frame);};
}
