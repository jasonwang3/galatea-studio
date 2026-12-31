// Reduced surface model. All coordinates are in metres. Passive tissue stress
// is a proxy from skin strain; it is not intramuscular pressure. Fabric uses
// strip engineering stress, with bending handled separately from tension.
import {MathUtils,Vector3} from "three";
import {rows} from "./armhole.mjs";
const smooth=MathUtils.smoothstep;
const bell=x=>Math.exp(-x*x);
const length=(p,i,j)=>Math.hypot(p[i]-p[j],p[i+1]-p[j+1],p[i+2]-p[j+2]);

export function stress(law,strain){
  return law.kPa*Math.min(law.limit,Math.max(0,strain));
}

// Measure the actual skinned span, including skeletal rotations. Sample again
// after contact projection and quantization for the audit.
function gauges(part,edges,laws){
  const {rest,mesh}=part;
  const p=new Vector3(),xyz=rest.slice();
  const ids=new Set();
  for(const e of edges){
    ids.add(e.i);ids.add(e.j);
    e.rest=length(rest,e.i,e.j);
  }
  return final=>{
    if(!final)for(const i of ids)mesh.getVertexPosition(i/3,p).toArray(xyz,i);
    const values=final?part.pos:xyz;
    const totals={};
    for(const e of edges){
      const strain=length(values,e.i,e.j)/e.rest-1;
      if(!Number.isFinite(strain))throw Error("材料应变无效");
      const key=strain<0?e.compress:e.pull;
      e.strain=strain;
      e.load=0;
      if(!key)continue;
      const law=laws[key],s=Math.abs(strain);
      e.load=stress(law,s);
      if(!final)continue;
      const t=totals[key]??={count:0,clamped:0,sum:0,peakKPa:0};
      t.count++;t.sum+=e.load;t.peakKPa=Math.max(t.peakKPa,e.load);
      if(s>law.limit)t.clamped++;
    }
    for(const t of Object.values(totals)){
      t.meanKPa=t.sum/t.count;
      delete t.sum;
    }
    return totals;
  };
}

function knee(motion,part,side,laws,{compression=0,slip=0}){
  const sign=side==="L"?1:-1,k=motion.pivots["Knee"+side];
  const scale=(motion.pivots["Hip"+side].y-k.y)/.39;
  const {rest,index,mesh}=part,pos=mesh.geometry.attributes.position.array;
  const band=new Map(),edges=[];
  for(let i=0;i<rest.length;i+=3){
    const x=sign*(rest[i]-k.x)/scale,y=(rest[i+1]-k.y)/scale,z=(k.z-rest[i+2])/scale;
    if(z<.009||Math.abs(y)>.087)continue;
    const mask=scale*smooth(z,.009,.042)*(1-smooth(Math.abs(y),.041,.08));
    band.set(i,{i,x,y,mask,links:[]});
  }
  for(let j=0;j<index.length;j+=3)for(let h=0;h<3;h++){
    const i=3*index[j+h],b=3*index[j+(h+1)%3];
    if(i>b||!band.has(i)||!band.has(b))continue;
    const n=band.get(i),l=length(rest,i,b);
    if(l<.0004)continue;
    const alignment=Math.abs(rest[i+1]-rest[b+1])/l;
    if(alignment>.42&&alignment<.82)continue;
    const longitudinal=alignment>.82;
    const e={i,j:b,compress:longitudinal?"axial":"cross",
      pull:longitudinal?(n.x>0?"bflh":n.x<-.023?"semimem":"semiten"):null};
    edges.push(e);
    n.links.push(e);band.get(b).links.push(e);
  }
  const measure=gauges(part,edges,laws);
  function apply(frame){
    const angle=2*Math.acos(Math.min(1,Math.abs(motion.bones["Knee"+side].quaternion.w)));
    const weight=frame.weight*smooth(angle,.10,1.29);
    if(!weight||!(compression||slip))return;
    measure(false);
    for(const {i,x,y,links,mask} of band.values()){
      if(!links.length)continue;
      let pressure=0,tension=0;
      for(const edge of links){
        if(edge.strain<0)pressure+=edge.load;else tension+=edge.load;
      }
      const squeeze=Math.tanh(pressure/links.length/.22);
      const drag=1/(1+tension/links.length/15);
      const w=mask*weight;
      // Redistribute compression to the two shoulders. Feather the ends of
      // the groove over a broader patch than the central contact zone.
      const outer=smooth(Math.abs(x),.006,.024);
      const relief=.00057*bell((y-.001)/.006)+.00057*bell((Math.abs(y)-.015)/.006);
      const shear=slip*drag*outer*bell(y/.024);
      pos[i+2]-=w*(compression*(.56+.44*squeeze)*relief*bell(x/.018)
        +shear*(.0018*bell((y+.06*x)/.010)-.0012*bell((y-.36*x)/.015)));
      pos[i+1]+=w*(.052*x*shear+.00022*compression*squeeze*bell(y/.018)*Math.tanh(y/.007));
    }
  }
  return {apply,read:()=>measure(true)};
}

function panel(part,profile,{weft=0,flex=0}){
  const {rest,mesh}=part,pos=mesh.geometry.attributes.position.array,tmp=pos.slice();
  const rings=rows(rest),edges=[],patch=[];
  const width=Math.max(...rings.flatMap(row=>row.map(i=>Math.abs(rest[i]))));
  const scale=width/.128;
  for(const [r,row] of rings.entries()){
    if(!r)continue;
    const v=r/(rings.length-1);
    for(const [j,i] of row.entries()){
      const x=rest[i]/width,back=smooth((.04-rest[i+2])/width,-.47,.56);
      if(!back)continue;
      const a=row.at(j-1),b=row[(j+1)%row.length];
      const near=other=>other.reduce((m,n)=>length(rest,m,i)<length(rest,n,i)?m:n);
      const c=near(rings[r-1]),d=r<rings.length-1?near(rings[r+1]):null;
      const across={i,j:b,pull:"course"},along={i,j:c,pull:"wale"};
      edges.push(across,along);
      const side=smooth(Math.abs(x),.05,.92);
      const w=back*smooth(v,.355,.76);
      patch.push({i,a,b,c,d,across,along,w,x,side,v});
    }
  }
  const measure=gauges(part,edges,profile.laws);
  function apply(){
    if(!weft&&!flex)return;
    measure(false);
    for(const n of patch){
      const {i,across,along,w,x,side,v}=n;
      // kPa times millimetres is membrane force in N/m. Redistribute more
      // slack where the hoop load is low. Taut regions resist the adjustment.
      const nx=profile.thicknessMM*across.load,ny=profile.thicknessMM*along.load;
      const give=1/(1+nx/45);
      n.sx=w*(.11+.16*Math.tanh(nx/25))*flex;
      n.sy=w*(.11+.15*Math.tanh(ny/40))*flex;
      const flank=scale*w*side*weft*give;
      pos[i]-=flank*.012*x*(1-.41*smooth(v,.53,1));
      pos[i+2]+=flank*.011*(1-.35*smooth(v,.62,1));
      pos[i+1]+=scale*w*flex*(.007*side-.009*(1-side))*v;
    }
    // Damped Laplacian in yarn coordinates, with the hem held out.
    for(let pass=0;pass<16;pass++){
      tmp.set(pos);
      for(const {i,a,b,c,d,sx,sy} of patch)for(let h=0;h<3;h++){
        const t=tmp[i+h];
        pos[i+h]+=sx*((tmp[a+h]+tmp[b+h])*.5-t)
          +(d===null?0:sy*((tmp[c+h]+tmp[d+h])*.5-t));
      }
    }
  }
  return {apply,read:()=>measure(true)};
}

export function stressSolver(motion,parts,profile,brush={}){
  if(!profile)return null;
  const zones={};
  for(const side of ["L","R"])zones[side]=knee(motion,parts["Leg_"+side],side,profile.laws,brush);
  if(parts.Bandeau)zones.panel=panel(parts.Bandeau,profile,brush);
  return {
    apply:frame=>Object.values(zones).forEach(zone=>zone.apply(frame)),
    read:()=>Object.fromEntries(Object.entries(zones).map(([k,zone])=>[k,zone.read()]))
  };
}

export function stressSummary(frames){
  const summary={samples:0,clamped:0,peaksKPa:{}};
  for(const row of frames)for(const [zone,data] of Object.entries(row.fabric.stress)){
    if(!Object.keys(data).length)throw Error("缺少材料采样");
    for(const [name,d] of Object.entries(data)){
      const key=zone+"."+name;
      summary.samples+=d.count;
      summary.clamped+=d.clamped;
      summary.peaksKPa[key]=Math.max(summary.peaksKPa[key]??0,d.peakKPa);
    }
  }
  return summary;
}
