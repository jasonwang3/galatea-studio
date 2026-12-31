// Bind-space corrections, in metres. Use muscle estimates for the current leg,
// and the original, ordered garment yarns for the local constraint solve.
import {MathUtils} from "three";
import {rows} from "./armhole.mjs";
const smooth=MathUtils.smoothstep;
const bell=x=>Math.exp(-x*x);

// A flexed crease spans non-uniform rows. Fit a local plane in the
// original material coordinates, weighting along the leg more than
// across the tendon. Cache its intercept weights for every pose.
function diffuseFold(samples,pos,scale){
  const band=[];
  for(const n of samples){
    const {x,y,z,i}=n;
    const mask=(1-smooth(Math.abs(x),.02,.042))*(1-smooth(Math.abs(y),.018,.054))*smooth(z,.025,.047);
    if(!mask)continue;
    const neighbors=[];
    let a=0,b=0,c=0,d=0,e=0,f=0;
    for(const m of samples){
      const u=(m.x-x)/.006,v=(m.y-y)/.013;
      if(u*u+v*v>6)continue;
      const w=bell(u)*bell(v);
      a+=w;b+=w*u;c+=w*v;d+=w*u*u;e+=w*u*v;f+=w*v*v;
      neighbors.push({j:m.i+2,u,v,w});
    }
    const A=d*f-e*e,B=e*c-f*b,C=e*b-c*d,det=a*A+b*B+c*C;
    if(det<1e-9)continue;
    for(const m of neighbors)m.w*=(A+B*m.u+C*m.v)/det;
    const lateral=.0021*bell((x-.026-.15*y)/.011)*bell((y-.015)/.049);
    const medial=.00165*bell((x+.021+.18*y)/.012)*bell((y+.004)/.044);
    const crease=.0019*bell(x/.034)*bell((y+.64*x-.002)/.018);
    band.push({i:i+2,mask,neighbors,relief:scale*(crease-lateral-medial),delta:0});
  }
  return weight=>{
    for(const n of band){
      let z=0;
      for(const m of n.neighbors)z+=m.w*pos[m.j];
      n.delta=weight*n.mask*(MathUtils.clamp(z-pos[n.i],-.0025*scale,.0025*scale)+n.relief);
    }
    for(const n of band)pos[n.i]+=n.delta;
  };
}

function tendons(motion,part,side,brush,label){
  const {tendon=0,fan=0,groove=0,oblique=0,soften=0,hollow=0,compression=0,slip=0,
    foldSpread=0,tendonArc=0,flexContour=0}=brush;
  const {mesh,rest}=part,pos=mesh.geometry.attributes.position.array;
  const sign=side==="L"?1:-1,k=motion.pivots["Knee"+side];
  const scale=(motion.pivots["Hip"+side].y-k.y)/.39;
  // A loaded, two-foot bend needs less shear before distributing
  // compression. Blend smoothly into the wider stroke above that range.
  const squat=label==="半蹲";
  const contour=MathUtils.clamp(flexContour,0,1),pull=[];
  const widen=MathUtils.lerp(MathUtils.clamp(foldSpread,0,1),1,contour),bridges=[];
  const arc=.62*MathUtils.clamp(tendonArc,0,1)*(1-contour);
  const diffusion=Math.max(widen,smooth(hollow,squat ? .45 : 1.1,squat ? .85 : 1.4),
    smooth(compression,squat ? .9 : 1,squat ? 1.2 : 1.25),
    smooth(slip,squat ? 1.15 : .8,squat ? 1.4 : 1),
    smooth(soften,0,.3));
  const slide=MathUtils.lerp(MathUtils.clamp(hollow,0,1.5),.75,diffusion);
  const samples=[];
  const nodes=[];
  for(let i=0;i<rest.length;i+=3){
    const x=sign*(rest[i]-k.x)/scale,y=(rest[i+1]-k.y)/scale,z=(k.z-rest[i+2])/scale;
    if(Math.abs(y)>.108||z<-.012)continue;
    if(contour){
      // The proximal bellies broaden above two tapering hamstring tendons.
      // Steer the distal cords towards opposite sides of the knee and
      // offset the calf heads below them, preserving the central hollow.
      const t=Math.atan2(x,z),abs=Math.abs(t);
      const mask=contour*scale*smooth(z,-.012,.022)*(1-smooth(Math.abs(y),.068,.108));
      const outer=.0048*bell((t-.96+.41*Math.tanh(y/.034))/(.20+.14*smooth(y,.005,.063)))*bell((y-.019)/.050);
      const inner=.0039*bell((t+.94-.38*Math.tanh((y+.014)/.043))/(.23+.14*smooth(y,.011,.056)))*bell((y-.003)/.052);
      const bulk=.005*bell((abs-.62)/.47)*bell((y-.071-.23*x)/.037);
      const calf=.0054*bell((abs-.52-.2*Math.tanh((y+.047)/.024))/.38)*bell((y+.049-.34*x)/.039);
      const hollow=.003*bell((abs-.89)/.58)*bell((y+.50*x+.002)/.020);
      const rise=.0005*bell(x/.021)*bell((y+.53*x-.002)/.014);
      pull.push({i,side:x>0,outer,inner,bulk,calf,hollow,
        dx:mask*sign*Math.sin(t),dz:-mask*Math.cos(t)*(.18+.7*smooth(abs,.11,.7)),
        rise:mask*rise,dy:mask*.0027*Math.tanh(x/.020)*bell(y/.057)});
    }
    if(z<.002)continue;
    if(arc){
      // Two oblique hamstring insertions fan into staggered calf heads.
      // Follow the surface radially around the posterior knee.
      const t=Math.atan2(x,z);
      const outer=.0039*bell((t-.83+7*y)/.21)*bell((y-.020)/.043);
      const inner=.0029*bell((t+.78-6*y)/.26)*bell((y-.006)/.036);
      const calf=.0024*bell((Math.abs(t)-.57-5*y)/.26)*bell((y+.033-.28*x)/.027);
      const dip=.0024*bell((Math.abs(t)-.74)/.41)*bell((y+.52*x)/.018);
      const taper=scale*smooth(z,.002,.024)*(1-smooth(Math.abs(y),.063,.108));
      const depth=arc*taper*(outer+inner+calf-dip);
      bridges.push({i,dx:sign*depth*Math.sin(t),dz:-depth*Math.cos(t)});
    }
    if(z<.012)continue;
    if(diffusion)samples.push({x,y,z,i});
    const mask=scale*smooth(z,.012,.044)*(1-smooth(Math.abs(y),.063,.108));
    if(widen){
      // Bridge the two staggered tendon envelopes so that their crossing
      // does not form a sharp point in the side silhouette.
      const pad=.0031*bell(x/.012)*bell((y-.003)/.017);
      const outer=.0022*bell((x-.023-.28*y)/.009)*bell((y-.023)/.043);
      const inner=.0017*bell((x+.025+.21*y)/.010)*bell((y+.011)/.036);
      const slope=.0015*bell(x/.034)*bell((y-.78*x-.004)/.022);
      const dx=.0017*bell((x-.032-.31*y)/.011)*bell((y-.018)/.037)
        -.0012*bell((x+.031-.21*y)/.011)*bell((y+.014)/.037);
      bridges.push({i,dx:sign*mask*widen*dx,dz:mask*widen*(slope-pad-outer-inner)});
    }
    // Narrow lateral cord, broader medial insertion and asymmetric calf heads.
    const lat=bell((x-.026+.19*y)/.009)*bell((y-.021)/.042);
    const med=bell((x+.023-.24*y)/.012)*bell((y-.017)/.039);
    const outer=bell((x-.018-.13*y)/.013)*bell((y+.036)/.026);
    const inner=bell((x+.017+.08*y)/.015)*bell((y+.044)/.034);
    const flank=smooth(Math.abs(x),.005,.021);
    const flat=bell((y+.065*x)/.010),diagonal=bell((y+.35*x-.002)/.013);
    const fade=1-smooth(Math.abs(x),.023,.046);
    const cushion=fan*(.00027*bell((y-.001)/.005)+.00055*bell((Math.abs(y)-.015)/.006))*bell(x/.019);
    const redirect=groove*flank*(.0017*flat-.00084*fade*diagonal);
    // Redistribute the transverse compression into a broader, staggered
    // crease between the hamstring insertions. Preserve its central hollow.
    const offset=(.008+.002*oblique)*Math.tanh(x/.018);
    const spread=.0036*bell(x/.038)*(bell(y/.018)-bell((y+offset)/.023));
    const centre=(.00082+.00024*soften)*bell(x/.021)*bell(y/.014);
    // Move the two insertions along the leg in opposite directions.
    // Spread the upper shoulder along that diagonal and preserve the
    // shallow central hollow.
    const shoulder=slide*bell(x/.035)*(.0019*bell((y-.016)/.012)
      -.002*(bell((y-.011+.52*x)/.017)-bell((y-.011)/.017)));
    const shear=slide*.0055*Math.tanh(x/.023)*bell((y-.004)/.054);
    nodes.push({i,mask,lat,med,outer,inner,fill:cushion+redirect+spread+centre-shoulder,
      shift:-shear-.061*groove*x*flank*bell(y/.027)});
  }
  const diffuse=diffusion?diffuseFold(samples,pos,scale):null;
  return (frame,study)=>{
    const angle=2*Math.acos(Math.min(1,Math.abs(motion.bones["Knee"+side].quaternion.w)));
    const weight=frame.weight*smooth(angle,.08,1.33);
    if(!weight)return;
    const f=study[side].forces;
    const response=n=>.65+.55*Math.tanh(n/85);
    const l=response(f.bflh+f.bfsh),m=response(f.semiten+f.semimem);
    const a=response(f.gaslat),b=response(f.gasmed);
    for(const n of nodes){
      const w=weight*n.mask;
      const ridge=.0021*(n.lat*l+n.med*m)+.0018*(n.outer*a+n.inner*b);
      pos[n.i+1]+=w*n.shift;
      pos[n.i+2]-=w*(n.fill+tendon*ridge);
    }
    diffuse?.(weight*diffusion);
    for(const {i,dx,dz} of bridges){pos[i]+=weight*dx;pos[i+2]+=weight*dz;}
    for(const n of pull){
      const ham=.80+.20*(n.side?l:m),calf=.80+.20*(n.side?a:b);
      const v=(n.outer+n.inner+n.bulk)*ham+n.calf*calf-n.hollow;
      pos[n.i]+=weight*n.dx*v;
      pos[n.i+1]+=weight*n.dy;
      pos[n.i+2]+=weight*(n.dz*v+n.rise);
    }
  };
}

function backPanel({rest,mesh},{tension=0,bend=0,balance=0}){
  const rings=rows(rest),pos=mesh.geometry.attributes.position.array;
  const width=Math.max(...rings.map(row=>Math.max(...row.map(i=>Math.abs(rest[i])))));
  const scale=width/.128,points=[],yarns=[],tmp=pos.slice();
  const length=(p,i,j)=>Math.hypot(p[i]-p[j],p[i+1]-p[j+1],p[i+2]-p[j+2]);
  for(const [r,row] of rings.entries()){
    const v=r/(rings.length-1);
    for(const [j,i] of row.entries()){
      const u=rest[i]/width,back=smooth((.04-rest[i+2])/width,-.40,.64);
      const side=smooth(Math.abs(u),.12,.97);
      const region=smooth(v,.328,.93)*back;
      const left=row.at(j-1),right=row[(j+1)%row.length];
      const near=other=>other.reduce((a,b)=>length(rest,a,i)<length(rest,b,i)?a:b);
      const prev=r?near(rings[r-1]):null,next=r<rings.length-1?near(rings[r+1]):null;
      if(!back)continue;
      // Shorten only the rear weft. The warp stays elastic and resists
      // shortening along the side seam. Rim and hem stay free to bend.
      yarns.push({i,j:right,ratio:1-.19*tension*region,stiffness:.48*region});
      if(next!==null)yarns.push({i,j:next,ratio:1,stiffness:.26*region});
      points.push({i,left,right,prev,next,region,
        x:-scale*.016*tension*u*region,
        y:scale*balance*region*(.01*side-.034*(1-side)*v),
        z:scale*tension*region*(.014*(1-smooth(v,.47,1))+.019*side)});
    }
  }
  return ()=>{
    for(const e of yarns)e.target=length(pos,e.i,e.j)*e.ratio;
    for(const n of points){
      pos[n.i]+=n.x;pos[n.i+1]+=n.y;pos[n.i+2]+=n.z;
    }
    for(let pass=0;pass<12;pass++){
      tmp.set(pos);
      for(const {i,j,target,stiffness} of yarns){
        const strain=1-target/Math.max(1e-8,length(tmp,i,j));
        const w=.5*stiffness*strain;
        for(let k=0;k<3;k++){
          const step=w*(tmp[j+k]-tmp[i+k]);
          pos[i+k]+=step;pos[j+k]-=step;
        }
      }
      for(const {i,left,right,prev,next,region} of points){
        for(let k=0;k<3;k++){
          const across=(tmp[left+k]+tmp[right+k])*.5-tmp[i+k];
          const along=prev===null||next===null?0:(tmp[prev+k]+tmp[next+k])*.5-tmp[i+k];
          pos[i+k]+=region*(.14+.17*bend)*(across+along);
        }
      }
    }
  };
}

export function fineSculpt(motion,parts,brush={},label){
  const legs=["L","R"].filter(side=>parts["Leg_"+side])
    .map(side=>tendons(motion,parts["Leg_"+side],side,brush,label));
  const panel=parts.Bandeau&&(brush.tension||brush.bend||brush.balance)?
    backPanel(parts.Bandeau,brush):null;
  return (frame,study)=>{
    for(const leg of legs)leg(frame,study);
    panel?.();
  };
}
