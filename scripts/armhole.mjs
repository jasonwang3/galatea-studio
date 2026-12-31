import {MathUtils,Vector3} from "three";

// Each row of the original bandeau is a horizontal ring. Preserve the
// centre of its closure disk, and keep material order stable across poses.
export function rows(rest){
  const rings=new Map();
  for(let i=0;i<rest.length;i+=3){
    const key=Math.round(rest[i+1]*1e5);
    if(!rings.has(key))rings.set(key,[]);
    rings.get(key).push(i);
  }
  const ordered=[...rings.entries()].sort(([a],[b])=>a-b);
  return ordered.map(([_,ids])=>{
    const center=ids.reduce((s,i)=>s+rest[i+2],0)/ids.length;
    const angle=i=>Math.atan2(rest[i],rest[i+2]-center);
    return ids.filter(i=>Math.hypot(rest[i],rest[i+2]-center)>.03).sort((a,b)=>angle(a)-angle(b));
  });
}

export function armhole(part,gain){
  if(!part)return null;
  const {mesh,rest,pos}=part,ring=rows(rest),lip=ring.at(-1);
  if(lip.length<16)throw Error("上衣袖窿缺少有效轮廓");
  const width=Math.max(...lip.map(i=>Math.abs(rest[i])));
  const tmp=rest.slice();
  function shape(){
    if(!gain)return;
    const xyz=mesh.geometry.attributes.position.array;
    // Diffuse the dart along circumferential yarns, fading to zero below
    // the armhole. Leave room for the moving arm at the bottom of the U.
    for(let pass=0;pass<9;pass++){
      tmp.set(xyz);
      for(const [r,ids] of ring.entries()){
        const v=r/(ring.length-1),weight=MathUtils.smoothstep(v,.39,.94);
        if(!weight)continue;
        for(let j=0;j<ids.length;j++){
          const i=ids[j],a=ids.at(j-1),b=ids[(j+1)%ids.length];
          const w=weight*MathUtils.smoothstep(Math.abs(rest[i])/width,.04,.32)*gain;
          for(let k=i;k<i+3;k++){
            const d=.5*(tmp[a+k-i]+tmp[b+k-i])-tmp[k];
            xyz[k]+=w*(k===i+1?.68:.24)*d;
          }
          xyz[i+1]-=w*.00055;
        }
      }
    }
  }
  // Three-dimensional turning angle of the quantized edge, on both sides,
  // including front and back transitions. A single sharp corner fails.
  const p=new Vector3(),a=p.clone(),b=p.clone();
  function inspect(){
    const peak={L:0,R:0};
    for(let j=0;j<lip.length;j++){
      const i=lip[j];
      if(Math.abs(rest[i])<.18*width)continue;
      const side=rest[i]>0?"L":"R";
      p.fromArray(pos,i);
      a.fromArray(pos,lip.at(j-1)).sub(p);
      b.fromArray(pos,lip[(j+1)%lip.length]).sub(p);
      if(Math.min(a.lengthSq(),b.lengthSq())<1e-12)throw Error("袖窿边缘坍缩");
      peak[side]=Math.max(peak[side],180-MathUtils.radToDeg(a.angleTo(b)));
    }
    for(const side of ["L","R"])peak[side]=Math.round(peak[side]*100)/100;
    return peak;
  }
  return {shape,inspect};
}
