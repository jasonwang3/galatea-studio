// Sample the unmodified, quantized review plate and its frontmost triangles.
// A crease needs depth support and a response under both lights. Keep a
// distribution over the visible patch so a displaced pinch still counts.
import {materialHit} from "./knee_inverse.mjs";
const round=x=>Math.round(x*1e5)/1e5;
export function upperMean(samples,fraction){
  if(!samples.length)return null;
  const n=Math.max(1,Math.ceil(samples.length*fraction));
  return round(samples.sort((a,b)=>b-a).slice(0,n).reduce((a,b)=>a+b,0)/n);
}
export function readAppearance(image,maps,leg,rest,joint,scale){
  const result={};
  for(const [col,key] of ["side","oblique","rear","medial"].entries()){
    const map=maps[col],dents=[],inner=[],outer=[],hot=[];
    function luma(x,y,lamp){
      const i=4*((355*(1+lamp*6)+y)*image.width+355*col+x);
      return .2126*image.data[i]+.7152*image.data[i+1]+.0722*image.data[i+2];
    }
    for(let y=68;y<284;y+=3)for(let x=22;x<330;x+=3){
      const i=y*352+x;
      if(map.face[i]<0)continue;
      const p=materialHit(map,leg.idx,rest,joint,scale,x,y);
      if(Math.abs(p.h)>46||Math.abs(p.u)>1.13)continue;
      let dent=0,ridge=0,valid=false;
      for(const [dx,dy] of [[0,12],[9,8],[-9,8],[12,0]]){
        const d=dy*352+dx;
        if(map.face[i-d]<0||map.face[i+d]<0)continue;
        const a=map.z[i]-map.z[i-d],b=map.z[i]-map.z[i+d];
        if(Math.max(Math.abs(a),Math.abs(b))>.018*scale)continue;
        const depth=500*(a+b)/scale;
        const contrast=lamp=>Math.abs(luma(x,y,lamp)-
          .5*(luma(x-dx,y-dy,lamp)+luma(x+dx,y+dy,lamp)));
        const response=Math.sqrt(contrast(0)*contrast(1));
        if(dy){
          valid=true;
          dent=Math.max(dent,response*Math.min(1,Math.max(0,-depth)/.8));
        }else if(depth>.05)ridge=response*Math.min(1,depth/.8);
      }
      if(!valid)continue;
      dents.push(dent);
      if(dent>0)hot.push({u:p.u,h:p.h,x,y,dent:round(dent),face:p.face});
      if(Math.abs(p.u)>.35&&Math.abs(p.u)<.91&&p.h>=-24&&p.h<=40)
        (p.u<0?inner:outer).push(ridge);
    }
    const peaks=[];
    for(const p of hot.sort((a,b)=>b.dent-a.dent)){
      if(peaks.every(q=>Math.hypot(q.x-p.x,q.y-p.y)>20))peaks.push(p);
      if(peaks.length===8)break;
    }
    result[key]={samples:dents.length,pinch:upperMean(dents,.05),peaks,
      inner:upperMean(inner,.2),outer:upperMean(outer,.2)};
  }
  return result;
}
