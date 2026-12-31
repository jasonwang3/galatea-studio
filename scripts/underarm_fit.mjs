// A material column keeps its own hem and upper edge. Spread the surplus
// between them, then fair along BOTH bias directions. Operate on the existing
// garment before contact, so final thickness / crossing checks still apply.
import {rows} from "./armhole.mjs";
import {MathUtils,Quaternion,Vector3} from "three";

const smooth=MathUtils.smoothstep;
const rounded=x=>Math.round(x*1000)/1000;
const pct=xs=>xs.sort((a,b)=>a-b)[Math.floor(.95*xs.length)];
const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
export function backFit(motion,part){
  const {mesh,rest}=part,grid=rows(rest),rim=grid.at(-1),last=grid.length-1,n=rim.length;
  if(last<5||grid.some(row=>row.length!==n))throw Error("上衣后片缺少连续衣片环线");
  const width=Math.max(...rim.map(i=>Math.abs(rest[i])));
  const columns=rim.map((i,j)=>{
    const w=smooth((.04-rest[i+2])/width,-.31,.52);
    return {j,w,side:rest[i]>0?"L":"R",read:rest[i+2]<.04&&Math.abs(rest[i])>.297*width};
  });
  const buf=rest.slice(),xyz=rest.slice(),pos=mesh.geometry.attributes.position.array;
  function fit(relax,bias,read){
    if(!relax&&!bias)return;
    for(const {j,w} of columns){
      if(!w)continue;
      const a=grid[0][j],b=rim[j];
      for(let r=1;r<last;r++){
        const i=grid[r][j],v=r/last;
        const t=MathUtils.clamp((pos[i+1]-pos[a+1])/Math.max(.001,pos[b+1]-pos[a+1]),0,1);
        // Reduce transverse flare and posterior sag without moving the rim.
        const fade=smooth(v,0,.28)*(1-smooth(v,.71,1));
        for(const d of [0,2]){
          const gap=MathUtils.lerp(pos[a+d],pos[b+d],t)-pos[i+d];
          pos[i+d]+=w*fade*relax*(d===2?.74:.51)*gap;
        }
      }
    }
    for(let pass=0;pass<12&&bias;pass++){
      buf.set(pos);
      for(const {j,w} of columns)if(w)for(let r=1;r<last;r++){
        const a=grid[r-1],b=grid[r+1],i=grid[r][j],l=(j+n-1)%n,h=(j+1)%n;
        // Balance warp and bias relaxation. Keep a shallow crosswise
        // crown by favouring the vertical fibres over the diagonals.
        for(let d=0;d<3;d++){
          const straight=(buf[a[j]+d]+buf[b[j]+d])*.5;
          const slant=(buf[a[l]+d]+buf[b[h]+d]+buf[b[l]+d]+buf[a[h]+d])*.25;
          pos[i+d]+=bias*w*.44*(.84*straight+.16*slant-buf[i+d]);
        }
      }
    }
    // Redistribute lost ease along the grain to the free hem. A taper
    // anchored at the neckline avoids moving the edge into the raised arm.
    if(read)for(let pass=0;pass<3;pass++){
      const ease=Math.min(.006,Math.max(0,9.85-read().top)*.00138);
      if(ease<.00003)break;
      for(const {j} of columns)for(let r=0;r<last;r++){
        const i=grid[r][j],x=rest[i],z=rest[i+2]-.04;
        const w=ease*(1-r/last)/Math.hypot(x,z);
        pos[i]+=w*x;pos[i+2]+=w*z;
      }
    }
  }
  const q=new Quaternion(),v=new Vector3(),a=v.clone(),b=v.clone(),c=v.clone(),t=v.clone(),u=v.clone();
  function measure(){
    motion.bones.Chest.getWorldQuaternion(q).invert();
    for(let i=0;i<xyz.length;i+=3)mesh.getVertexPosition(i/3,v).applyQuaternion(q).toArray(xyz,i);
    const result={};
    for(const side of ["L","R"]){
      const bulge=[],diagonal=[],along=[];
      for(const col of columns)if(col.read&&col.side===side){
        const j=col.j,lo=grid[0][j],hi=rim[j];
        const dy=xyz[hi+1]-xyz[lo+1],dz=xyz[hi+2]-xyz[lo+2],len=Math.hypot(dy,dz);
        let peak=0;
        for(let r=1;r<last;r++){
          const i=grid[r][j];
          peak=Math.max(peak,1000*((xyz[i+1]-xyz[lo+1])*dz-(xyz[i+2]-xyz[lo+2])*dy)/len);
          if(r<Math.round(.75*grid.length))continue;
          b.fromArray(xyz,i);
          for(const d of [-1,0,1]){
            // A bias sample spans approximately one yarn pitch across
            // and three shorter row steps along the material.
            const span=d?3:1;
            if(r<span||r+span>last)continue;
            a.fromArray(xyz,grid[r-span][(j+n-d)%n]);c.fromArray(xyz,grid[r+span][(j+n+d)%n]);
            const angle=MathUtils.radToDeg(t.subVectors(b,a).angleTo(u.subVectors(c,b)));
            (d?diagonal:along).push(angle);
          }
        }
        bulge.push(peak);
      }
      const metrics={bulgeMM:mean(bulge),peakMM:Math.max(...bulge),bias95:pct(diagonal),vertical95:pct(along)};
      if(!Object.values(metrics).every(Number.isFinite))throw Error("上衣后片测量不完整");
      result[side]=Object.fromEntries(Object.entries(metrics).map(([k,v])=>[k,rounded(v)]));
    }
    return result;
  }
  return {fit,measure};
}
