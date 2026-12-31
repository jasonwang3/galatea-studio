// Cosine-weighted visibility on the actual GLB, using a Fibonacci sphere of
// orthographic depth maps. Only short-range head and neck occlusion is baked.
// Directional lighting stays dynamic when the model is rotated.
module.exports = function bake(parts, toon=false, regions=parts, localLashes=false) {
  const head = regions.find(p => p.name === 'Face');
  let top = -Infinity, chin = Infinity;
  for (let i=1; i<head.pos.length; i+=3) {
    top=Math.max(top,head.pos[i]); chin=Math.min(chin,head.pos[i]);
  }
  const size=top-chin, centre=chin+size*.35;
  const surfaces=parts.filter(p=>/^(Face|Ear_|Eye_|Torso)/.test(p.name)).map(p=>({
    ...p, screen:new Float32Array(p.pos.length),
    visible:new Uint8Array(p.pos.length/3), blocked:new Float32Array(p.pos.length/3), total:new Float32Array(p.pos.length/3)
  }));
  const resolution=320, scale=resolution/(size*1.9), samples=56;
  const depth=new Float32Array(resolution**2);
  // Preserve the skin sample behind a thin, detached lash. A single
  // farthest-depth map otherwise casts the tip onto the lips or neck.
  const lash = localLashes && surfaces.some(p=>p.name.startsWith("FaceLash_"))
    ? new Float32Array(depth.length) : null;
  for (let k=0; k<samples; k++) {
    const phi=k*2.399963229728653;
    const ny=1-2*(k+.5)/samples, r=Math.sqrt(1-ny*ny);
    const sn=Math.sin(phi), cs=Math.cos(phi), nx=sn*r, nz=cs*r;
    depth.fill(-Infinity);
    if(lash)lash.fill(-Infinity);
    for (const {pos,screen,index,name} of surfaces) {
      const target=lash && name.startsWith("FaceLash_") ? lash : depth;
      for (let i=0;i<pos.length;i+=3) {
        const x=pos[i], y=pos[i+1]-centre, z=pos[i+2], forward=x*sn+z*cs;
        screen[i]=resolution/2+scale*(x*cs-z*sn);
        screen[i+1]=resolution/2+scale*(y*r-ny*forward);
        screen[i+2]=y*ny+forward*r;
      }
      for (let i=0;i<index.length;i+=3) {
        const a=index[i]*3, b=index[i+1]*3, c=index[i+2]*3;
        if (pos[a+1]<chin-.52*size) continue;
        const x0=screen[a],y0=screen[a+1],x1=screen[b],y1=screen[b+1],x2=screen[c],y2=screen[c+1];
        const den=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);
        if(Math.abs(den)<1e-7)continue;
        const xMin=Math.max(0,Math.ceil(Math.min(x0,x1,x2))),xMax=Math.min(resolution-1,Math.max(x0,x1,x2));
        const yMin=Math.max(0,Math.ceil(Math.min(y0,y1,y2))),yMax=Math.min(resolution-1,Math.max(y0,y1,y2));
        for(let y=yMin;y<=yMax;y++)for(let x=xMin;x<=xMax;x++){
          const v=((x-x0)*(y2-y0)-(y-y0)*(x2-x0))/den;
          const w=((x1-x0)*(y-y0)-(y1-y0)*(x-x0))/den;
          if(v<0||w<0||v+w>1)continue;
          const at=y*resolution+x;
          const z=(1-v-w)*screen[a+2]+v*screen[b+2]+w*screen[c+2];
          target[at]=Math.max(target[at],z);
        }
      }
    }
    for(const {pos,n,screen,blocked,total,visible} of surfaces) {
      for(let i=0;i<pos.length;i+=3) {
        if(pos[i+1]<chin-.36*size)continue;
        const weight=nx*n[i]+ny*n[i+1]+nz*n[i+2];
        if(weight<=0)continue;
        const x=Math.round(screen[i]),y=Math.round(screen[i+1]);
        if(x<0||y<0||x>=resolution||y>=resolution)continue;
        total[i/3]+=weight;
        const at=y*resolution+x;
        const base=depth[at]-screen[i+2];
        const distance=lash ? localDistance(base,lash[at]-screen[i+2],size) : base;
        if(distance<.75/scale)visible[i/3]++;
        if(distance*weight>1.15/scale)blocked[i/3]+=weight/(1+(distance/(size*.39))**2);
      }
    }
  }
  const fused=parts.some(p=>p.regions?.Leg_L);
  for (const part of surfaces) {
    const {pos,blocked,total,index}=part;

    let ao=blocked.map((v,i)=>v/Math.max(.001,total[i]));
    // Diffuse the sample noise over triangle neighbours within each part.
    // Buried surfaces at overlapping UV seams see almost no light. Never
    // diffuse those samples onto a vertex visible in the depth maps.
    const count=new Uint16Array(ao.length);
    const live=part.visible.map(n=>!fused || n>0 ? 1 : 0);
    for(let k=0;k<index.length;k+=3) {
      const a=index[k],b=index[k+1],c=index[k+2];
      count[a]+=live[b]+live[c]; count[b]+=live[a]+live[c]; count[c]+=live[a]+live[b];
    }
    for(let pass=0;pass<5;pass++) {
      const sum=new Float32Array(ao.length);
      for(let k=0;k<index.length;k+=3) {
        const a=index[k],b=index[k+1],c=index[k+2];
        sum[a]+=live[b]*ao[b]+live[c]*ao[c];
        sum[b]+=live[a]*ao[a]+live[c]*ao[c];
        sum[c]+=live[a]*ao[a]+live[b]*ao[b];
      }
      ao=ao.map((v,i)=>count[i] ? .4*v+.6*sum[i]/count[i] : v);
    }
    part.ao=ao;
  }
  if(fused) {
    const skull=surfaces.find(p=>p.name==="Face");
    for(const part of surfaces) {
      if(part.name==="Torso" || part.name.startsWith("Ear_"))
        shareVisibility(skull,part,size*(part.name==="Torso" ? .052 : .025),chin);
    }
  }
  for (const {name,pos,linear,ao,regions:zones,index,visibility} of surfaces) {
    // Diffuse the material boundary across the same welded triangles.
    // The ear ink is continuous baked colour, independent of camera yaw.
    const pinna=zones?.Face && new Float32Array(pos.length/3);
    if(pinna) {
      let offset=0;
      for(const [label,count] of Object.entries(zones)){
        if(label.startsWith("Ear_"))pinna.fill(1,offset,offset+count);
        offset+=count;
      }
      for(let pass=0;pass<6;pass++){
        const total=new Float32Array(pinna.length),degree=new Uint16Array(pinna.length);
        for(let k=0;k<index.length;k+=3)for(let j=0;j<3;j++){
          const a=index[k+j],b=index[k+(j+1)%3];
          total[a]+=pinna[b];degree[a]++;
        }
        for(let i=0;i<pinna.length;i++) pinna[i]=.4*pinna[i]+.6*total[i]/Math.max(1,degree[i]);
      }
    }
    const ear=name.startsWith("Ear_");
    for(let i=0;i<pos.length;i+=3) {
      const fade=Math.max(0,Math.min(1,(pos[i+1]-chin)/size*5+1.8));
      // Thin pinna cartilage stays warmer than the surrounding skin.
      const amount=Math.min(.42,(ear?1.55:.82)*ao[i/3])*fade*(toon && !ear ? .33 : 1);
      if(visibility)visibility[i/3]=1-amount;
      if(pinna) {
        const q=pinna[i/3];
        const a=Math.max(0,Math.min(1,(ao[i/3]-.035)/.18));
        const fold=q*a*a*(3-2*a);
        linear[i]*=1-.125*fold;
        linear[i+1]*=1-.065*q-.24*fold;
        linear[i+2]*=1-.05*q-.18*fold;
      }
      if(ear) {
        linear[i]*=1+.36*amount;
        linear[i+1]*=.964-.35*amount;
        linear[i+2]*=.956-.30*amount;
      }
      linear[i]*=1-.77*amount;
      linear[i+1]*=1-amount;
      linear[i+2]*=1-.96*amount;
    }
  }
  for(const part of surfaces)if(part.name.startsWith("Ear_"))blendRoot(head,part,size,fused);
};

// Match the skin normal and ambient term at the anterior attachment.
// Use signed distance to the local tangent plane, not distance to a vertex.
function blendRoot(head, ear, height, fused) {
  const {pos,n,linear} = ear;
  let low=Infinity, high=-Infinity;
  for(let i=1;i<pos.length;i+=3) {
    low=Math.min(low,pos[i]); high=Math.max(high,pos[i]);
  }
  const patch=[];
  for(let j=0;j<head.pos.length;j+=3) {
    if(head.pos[j]*pos[0]>0 && Math.abs(head.pos[j+2])<height*.2 &&
       head.pos[j+1]>low-height*.03 && head.pos[j+1]<high+height*.03) patch.push(j);
  }
  for(let i=0;i<pos.length;i+=3) {
    const lobe=1-(pos[i+1]-low)/(high-low);
    const anterior=Math.min(1, Math.max(0,pos[i+2]/height*25+0.8));
    const weight=Math.max(fused ? .62 : 0,anterior,Math.min(1,Math.max(0,(lobe-.70)*6)));
    if(weight<=0)continue;
    let nearest=Infinity, k;
    for(const j of patch) {
      const d=(head.pos[j]-pos[i])**2+(head.pos[j+1]-pos[i+1])**2+(head.pos[j+2]-pos[i+2])**2;
      if(d<nearest){nearest=d;k=j;}
    }
    if(k===undefined)continue;
    let distance=0;
    for(let c=0;c<3;c++)distance+=(pos[i+c]-head.pos[k+c])*head.n[k+c];
    const f=weight*Math.exp(-((distance/(height*(fused ? .019 : .010)))**2));
    for(let c=0;c<3;c++) {
      n[i+c]+=f*(head.n[k+c]-n[i+c]);
      linear[i+c]+=f*(head.linear[k+c]-linear[i+c]);
    }
    const len=Math.hypot(n[i],n[i+1],n[i+2])||1;
    for(let c=0;c<3;c++)n[i+c]/=len;
  }
}

// Separate UV charts share a short-range irradiance field. Exchange
// visibility symmetrically using the unmodified samples on both patches.
function shareVisibility(a,b,r,chin) {
  const subset=(p,lo,hi)=>{
    const ids=[];
    for(let i=0;i<p.pos.length;i+=3)if(p.visible[i/3] && p.pos[i+1]>=lo && p.pos[i+1]<=hi)ids.push(i);
    return ids;
  };
  const right=subset(b,chin-r*2,Infinity);
  const y=right.map(i=>b.pos[i+1]);
  const left=subset(a,Math.min(...y)-r,Math.max(...y)+r);
  const sums=[a,b].map(p=>new Float32Array(p.ao.length));
  const weights=sums.map(v=>v.slice());
  for(const i of left)for(const j of right) {
    const dx=a.pos[i]-b.pos[j];
    if(Math.abs(dx)>=r)continue;
    const d2=dx*dx+(a.pos[i+1]-b.pos[j+1])**2+(a.pos[i+2]-b.pos[j+2])**2;
    if(d2>=r*r)continue;
    const w=(1-d2/(r*r))**2;
    sums[0][i/3]+=w*b.ao[j/3]; weights[0][i/3]+=w;
    sums[1][j/3]+=w*a.ao[i/3]; weights[1][j/3]+=w;
  }
  [a,b].forEach((p,k)=>{
    p.ao=p.ao.map((v,i)=>v+.5*(sums[k][i]-weights[k][i]*v)/(1+weights[k][i]));
  });
}

// Only the short-range contribution changes. Never discard a nearer skin
// occluder or extrapolate from an empty depth sample.
function localDistance(base, tip, size) {
  if (!(tip>0 && tip>base) || tip>=.10*size) return base;
  if (tip<=.05*size) return tip;
  const t=(.10-tip/size)/.05;
  const near=Math.max(0,base);
  return near+(tip-near)*t*t*(3-2*t);
}
module.exports.localDistance=localDistance;
