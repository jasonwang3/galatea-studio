// Position-based dynamics for static poses and fixed-step motion sequences.
// Distances are in metres. Particle positions are in the same frame as the IK targets.
import {Vector3,Matrix3,MathUtils} from "three";

const vec=()=>new Vector3();
const smooth=(x,a,b)=>MathUtils.smoothstep(x,a,b);
const read=(attr,i)=>vec().fromBufferAttribute(attr,i);
const at=(mesh,i)=>mesh.getVertexPosition(i,vec());
const particle=(rest,index,mass=1)=>({rest,index,w:mass,p:vec(),v:vec(),prev:vec(),goal:vec()});
const spring=(a,b,k)=>({a,b,k,length:a.rest.distanceTo(b.rest)});
const A=vec(),B=vec(),C=vec(),G=vec(),U=vec(),V=vec();

function distance({a,b,length,k}){
  const d=A.subVectors(b.p,a.p).length();
  if(d<1e-8||!(a.w+b.w))return;
  A.multiplyScalar(k*(d-length)/(d*(a.w+b.w)));
  a.p.addScaledVector(A,a.w);
  b.p.addScaledVector(A,-b.w);
}
function volume(a,b,c,d){
  return A.subVectors(b,a).dot(B.subVectors(c,a).cross(C.subVectors(d,a)));
}
function preserve({a,b,c,d,rest}){
  const error=volume(a.p,b.p,c.p,d.p)-rest;
  // Each tetrahedron has a kinematic centreline vertex a.
  G.crossVectors(B.subVectors(c.p,a.p),C.subVectors(d.p,a.p));
  U.crossVectors(C,A);
  V.crossVectors(A,B);
  const scale=-.28*error/(b.w*G.lengthSq()+c.w*U.lengthSq()+d.w*V.lengthSq()+1e-14);
  b.p.addScaledVector(G,b.w*scale);
  c.p.addScaledVector(U,c.w*scale);
  d.p.addScaledVector(V,d.w*scale);
}

const dt=1/120;
function settle(nodes,links,cells,contact,anchor,gravity,steps,damping=.61){
  for(let frame=0;frame<steps;frame++){
    for(const n of nodes){
      n.prev.copy(n.p);
      n.v.y-=gravity*dt;
      n.p.addScaledVector(n.v,dt*n.w);
    }
    for(let iter=0;iter<3;iter++){
      for(const l of links)distance(l);
      for(const cell of cells)preserve(cell);
      for(const n of nodes){
        n.p.lerp(n.goal,1-(1-anchor)*n.w);
        if(contact)contact(n);
        n.p.copy(A.subVectors(n.p,n.goal).clampLength(0,.008)).add(n.goal);
      }
    }
    for(const n of nodes)n.v.subVectors(n.p,n.prev).multiplyScalar(damping/dt);
  }
}

// Carry velocities and offsets in the moving frame of each animated attachment.
// A change of target velocity contributes an opposite impulse to the free mass.
function advance(nodes,links,cells,contact,gravity,frame){
  const fabric=!!contact;
  let peak=0;
  for(const n of nodes){
    if(frame.index===0){
      n.last=n.goal.clone();
      n.speed=vec();n.offset=vec();n.rate=vec();n.lag=vec();n.lagRate=vec();
      n.fold=n.foldRate=0;
    }
    const speed=A.subVectors(n.goal,n.last).multiplyScalar(frame.fps);
    const impulse=B.subVectors(n.speed,speed).clampLength(0,.65);
    n.last.copy(n.goal);
    n.speed.copy(speed);
    n.v.copy(n.rate).addScaledVector(impulse,.42);
    n.p.add(n.offset);
    // A slower, damped elastic mode for the bulk of the muscle/garment.
    n.lagRate.addScaledVector(impulse,(fabric?.23:.35)*n.w);
    for(let k=0;k<frame.steps;k++){
      n.lagRate.addScaledVector(n.lag,-dt*(fabric?620:860)).multiplyScalar(fabric?.86:.84);
      n.lag.addScaledVector(n.lagRate,dt).clampLength(0,.0035);
    }
    peak=Math.max(peak,n.lag.length());
  }
  settle(nodes,links,cells,contact,fabric?.12:.18,gravity,frame.steps,.84);
  for(const n of nodes){
    n.offset.subVectors(n.p,n.goal);
    n.rate.copy(n.v);
    n.p.add(n.lag);
    if(contact)contact(n);
  }
  return peak*1000;
}

// Buckling follows local compressive strain. The fold envelope has its own
// damped response, while the ridges stay attached to material coordinates.
function buckle(nodes,links,frame){
  for(const n of nodes)n.pressure=n.mass=0;
  for(const l of links){
    const w=Math.abs(l.a.rest.y-l.b.rest.y)/l.length;
    const pressure=Math.max(0,1-l.a.p.distanceTo(l.b.p)/l.length)*w*w;
    l.a.pressure+=pressure;l.b.pressure+=pressure;
    l.a.mass+=w*w;l.b.mass+=w*w;
  }
  for(const n of nodes){
    const strain=n.pressure/Math.max(.001,n.mass);
    const target=.0027*smooth(strain,.015,.245);
    for(let k=0;k<frame.steps;k++){
      n.foldRate=(n.foldRate+dt*1450*(target-n.fold))*.82;
      n.fold=MathUtils.clamp(n.fold+dt*n.foldRate,0,.003);
    }
  }
}

// Spatial hash shared by the cloth stencil and smooth transfer back to render vertices.
function grid(nodes,radius){
  const cells=new Map(),key=(x,y,z)=>x*1048576+y*1024+z;
  for(const n of nodes){
    const p=n.rest;
    const id=key(Math.floor(p.x/radius),Math.floor(p.y/radius),Math.floor(p.z/radius));
    if(!cells.has(id))cells.set(id,[]);
    cells.get(id).push(n);
  }
  return (p,add)=>{
    const x=Math.floor(p.x/radius),y=Math.floor(p.y/radius),z=Math.floor(p.z/radius);
    for(let i=x-1;i<=x+1;i++)for(let j=y-1;j<=y+1;j++)for(let k=z-1;k<=z+1;k++){
      const bucket=cells.get(key(i,j,k));
      if(bucket)for(const n of bucket){
        const d=n.rest.distanceToSquared(p);
        if(d<radius*radius)add(n,d);
      }
    }
  };
}

// Precompute compact support weights in material space. Seam duplicates move together.
function stencil(attr,nodes,radius,fade){
  const lookup=grid(nodes,radius),rows=[];
  for(let i=0;i<attr.count;i++){
    const p=read(attr,i),strength=fade(p);
    if(strength<=0)continue;
    const list=[];
    let sum=0;
    lookup(p,(n,d)=>{
      const w=(1-d/(radius*radius))**3;
      sum+=w;
      list.push(n,w);
    });
    if(sum>1e-8)rows.push({i,list,scale:strength/sum});
  }
  return rows;
}

function transfer(mesh,rows,frame,wrinkle){
  const {position,skinIndex,skinWeight}=mesh.geometry.attributes;
  const matrices=mesh.skeleton.boneMatrices,linear=new Matrix3(),d=vec();
  let peak=0,total=0,foldMM=0;
  for(const {i,list,scale} of rows){
    d.set(0,0,0);
    let fold=0;
    for(let j=0;j<list.length;j+=2){
      const n=list[j];
      d.addScaledVector(A.subVectors(n.p,n.goal),list[j+1]);
      if(wrinkle)fold+=n.fold*list[j+1];
    }
    d.multiplyScalar(scale*(frame?.weight??1));
    peak=Math.max(peak,d.length());
    total+=d.lengthSq();
    const m=linear.elements;
    m.fill(0);
    for(let j=4*i;j<4*i+4;j++){
      const w=skinWeight.array[j],offset=skinIndex.array[j]*16;
      if(!w)continue;
      for(let c=0;c<3;c++)for(let r=0;r<3;r++)m[c*3+r]+=w*matrices[offset+c*4+r];
    }
    if(Math.abs(linear.determinant())<1e-6)continue;
    d.applyMatrix3(linear.invert()).add(A.fromBufferAttribute(position,i));
    if(wrinkle){
      const lift=wrinkle(i,d,fold*scale*frame.weight*frame.gain);
      foldMM=Math.max(foldMM,lift*1000);
    }
    if(!Number.isFinite(d.lengthSq()))throw Error("物理求解未收敛");
    position.setXYZ(i,d.x,d.y,d.z);
  }
  position.needsUpdate=true;
  mesh.geometry.computeVertexNormals();
  return {foldMM,peakMM:peak*1000,rmsMM:1000*Math.sqrt(total/rows.length)};
}

function tissue(mesh,attr,pivot){
  const knee=pivot.y;
  const rings=new Map(),nodes=[],links=[],cells=[],sections=[];
  const low=knee-.25;
  // Oblique flexion loops are still one cross-section. Subdivision points
  // are driven through the same stencil, not counted as new tissue masses.
  const levelsById=new Map();
  for(const [y,ids] of mesh.userData.tissueRings??[])for(const i of ids)levelsById.set(i,y);
  for(let i=0;i<(mesh.userData.coarseCount??attr.count);i++){
    const y=levelsById.get(i)??attr.getY(i);
    if(y<low)continue;
    if(!rings.has(y))rings.set(y,[]);
    rings.get(y).push(i);
  }
  const levels=[...rings.keys()].sort((a,b)=>a-b),high=levels.at(-1);
  const count=20;
  for(const y of levels){
    if(y>=high-.001||y-(sections.at(-1)?.center.rest.y??-1)<.016)continue;
    const ids=rings.get(y);
    if(ids.length<count)continue;
    const origin=ids.reduce((v,i)=>v.add(read(attr,i)),vec()).divideScalar(ids.length);
    const center=particle(origin,null,0);
    const ordered=ids.map(i=>({i,angle:Math.atan2(attr.getZ(i)-origin.z,attr.getX(i)-origin.x)}))
      .sort((a,b)=>a.angle-b.angle);
    const ring=Array.from({length:count},(_,j)=>{
      const i=ordered[Math.floor(j*ids.length/count)].i;
      return particle(read(attr,i),i);
    });
    nodes.push(...ring);
    const prev=sections.at(-1);
    for(let j=0;j<count;j++){
      const k=(j+1)%count;
      links.push(spring(ring[j],ring[k],.18));
      if(!prev)continue;
      links.push(spring(prev.ring[j],ring[j],.14));
      // Split the triangular prism between two cross sections into three signed cells.
      const add=(a,b,c,d)=>cells.push({a,b,c,d,rest:volume(a.rest,b.rest,c.rest,d.rest)});
      add(prev.center,prev.ring[j],prev.ring[k],ring[k]);
      add(prev.center,prev.ring[j],ring[j],ring[k]);
      add(prev.center,center,ring[j],ring[k]);
    }
    sections.push({center,ring});
  }
  if(!cells.length)throw Error("缺少腿部软组织截面");
  const rows=stencil(attr,nodes,.046,p=>smooth(p.y,low,low+.065)*smooth(high-p.y,0,.09));
  const error=()=>cells.reduce((sum,t)=>sum+Math.abs(volume(t.a.p,t.b.p,t.c.p,t.d.p)-t.rest),0)/
    cells.reduce((sum,t)=>sum+Math.abs(t.rest),0);
  return (strength,frame,pose)=>{
    for(const {center,ring} of sections){
      center.p.set(0,0,0);
      for(const n of ring){
        n.goal.copy(at(mesh,n.index));
        n.p.copy(n.goal);
        n.v.set(0,0,0);
        center.p.add(n.p);
      }
      center.p.divideScalar(count);
    }
    const before=error();
    const lagMM=frame?advance(nodes,links,cells,null,.8,frame):0;
    if(!frame)settle(nodes,links,cells,null,.18,.8,10);
    for(const n of nodes){
      const follow=pose?pose.poseTissue*frame.weight*smooth(pivot.z-n.rest.z,.01,.05)*
        (1-smooth(Math.abs(n.rest.y-knee),.026,.085)):0;
      n.p.lerp(n.goal,1-strength*(1-follow));
    }
    const after=error();
    return {lagMM,cells:cells.length,before,after,...transfer(mesh,rows,frame)};
  };
}

function garment(mesh,attr,body,rest){
  const nodes=[],links=[],bins=new Set();
  let top=-Infinity,bottom=Infinity;
  for(let i=0;i<attr.count;i++){
    top=Math.max(top,attr.getY(i));bottom=Math.min(bottom,attr.getY(i));
  }
  for(let i=0;i<attr.count;i++){
    const p=read(attr,i);
    if(p.y<=bottom+.0001||p.y>=top-.0001)continue; // closed Boolean caps are not fabric
    const id=[p.x,p.y,p.z].map(x=>Math.floor(x/.011)).join(",");
    if(bins.has(id))continue;
    bins.add(id);
    const n=particle(p,i,smooth(top-p.y,.005,.035)*(.2+.8*smooth(p.y-bottom,0,.03)));
    n.id=nodes.length;
    nodes.push(n);
  }
  const lookup=grid(nodes,.029);
  for(const n of nodes)lookup(n.rest,(other,d)=>{
    if(other.id>=n.id||d<.000002)return;
    if(n.rest.y<bottom+.032&&n.rest.x*other.rest.x<0)return;
    // Short links resist stretch/shear. Longer chords resist bending.
    links.push(spring(n,other,d<.018**2?.13:.025));
  });
  const surface=[];
  for(const part of body){
    const a=rest(part);
    let lo=Infinity,hi=-Infinity;
    for(let i=0;i<a.count;i++){lo=Math.min(lo,a.getY(i));hi=Math.max(hi,a.getY(i));}
    for(let i=0;i<a.count;i++){
      const p=read(a,i);
      if(p.y<bottom-.012||p.y>top+.012||p.y<=lo+.0001||p.y>=hi-.0001||Math.abs(p.x)>.19)continue;
      surface.push({rest:p,part,i});
    }
  }
  const nearby=grid(surface,.024);
  for(const n of nodes){
    let best=Infinity;
    nearby(n.rest,(s,d)=>{
      if(d<best){best=d;n.skin=s;}
    });
  }
  const rows=stencil(attr,nodes,.055,p=>smooth(top-p.y,0,.05)*smooth(p.y-bottom,0,.055));
  const project=n=>{
    if(!n.skin)return;
    const gap=A.subVectors(n.p,n.wall).dot(n.axis);
    if(gap<n.margin)n.p.addScaledVector(n.axis,n.margin-gap);
  };
  const rms=()=>Math.sqrt(links.reduce((sum,l)=>sum+(l.a.p.distanceTo(l.b.p)/l.length-1)**2,0)/links.length);
  const wrinkle=(i,p,amp)=>{
    const x=Math.abs(attr.getX(i)),y=attr.getY(i),z=attr.getZ(i);
    const span=top-bottom;
    const side=smooth(x,.009,.055)*(1-smooth(x,.126,.165));
    const anterior=smooth(z,.035,.085),posterior=1-smooth(z,-.06,-.02);
    const phase=(y-bottom)/span*5.5+.85*Math.sin(x*22)+.36*Math.sin(x*48+z*36);
    const ridge=(.5+.5*Math.cos(2*Math.PI*phase))**2;
    const lift=amp*side*ridge*(anterior-posterior);
    p.z+=lift;
    return Math.abs(lift);
  };
  return (strength,frame)=>{
    for(const n of nodes){
      n.goal.copy(at(mesh,n.index));
      n.p.copy(n.goal);
      n.v.set(0,0,0);
      if(n.skin){
        n.wall=at(n.skin.part,n.skin.i);
        n.axis=n.goal.clone().sub(n.wall);
        n.margin=Math.min(.002,n.axis.length()*.8);
        n.axis.normalize();
      }
    }
    const before=rms();
    const lagMM=frame?advance(nodes,links,[],project,9.81,frame):0;
    if(frame)buckle(nodes,links,frame);
    else settle(nodes,links,[],project,.12,9.81,12);
    for(const n of nodes)n.p.lerp(n.goal,1-strength);
    return {lagMM,particles:nodes.length,links:links.length,before,after:rms(),...transfer(mesh,rows,frame,frame&&wrinkle)};
  };
}

export function physicsSolver(meshes,rest,pivots){
  const part=name=>meshes.find(m=>m.name===name);
  const legs=["L","R"].map(s=>part("Leg_"+s)),shorts=part("Shorts");
  const soft=legs.map((m,i)=>tissue(m,rest(m),pivots[i?"KneeR":"KneeL"]));
  const cloth=garment(shorts,rest(shorts),[...legs,part("Torso")],rest);
  return (tissueOn,clothOn,strength,frame,pose)=>({
    legs:tissueOn?soft.map((solve,i)=>solve(strength,frame,i?null:pose)):[],
    shorts:clothOn?cloth(strength,frame):null
  });
}
