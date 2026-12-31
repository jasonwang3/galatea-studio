// Strict transverse intersections within a part. Sweep the triangle AABBs
// along Y, then test non-neighbouring edges against the opposite triangle.
// Coplanar overlaps, shared vertices and boundary touches are excluded.
function selfCrossings({pos, index, split, spatial=false, onHit}) {
  const boxes = [];
  for(let k=0;k<index.length;k+=3) {
    const a=3*index[k],b=3*index[k+1],c=3*index[k+2];
    boxes.push({a,b,c,
      left:Math.min(pos[a],pos[b],pos[c]), right:Math.max(pos[a],pos[b],pos[c]),
      low:Math.min(pos[a+1],pos[b+1],pos[c+1]), high:Math.max(pos[a+1],pos[b+1],pos[c+1]),
      near:Math.min(pos[a+2],pos[b+2],pos[c+2]),far:Math.max(pos[a+2],pos[b+2],pos[c+2])});
  }
  function pierces(i,j,{a,b,c}) {
    const dx=pos[j]-pos[i],dy=pos[j+1]-pos[i+1],dz=pos[j+2]-pos[i+2];
    const ux=pos[b]-pos[a],uy=pos[b+1]-pos[a+1],uz=pos[b+2]-pos[a+2];
    const vx=pos[c]-pos[a],vy=pos[c+1]-pos[a+1],vz=pos[c+2]-pos[a+2];
    const px=dy*vz-dz*vy,py=dz*vx-dx*vz,pz=dx*vy-dy*vx;
    const det=ux*px+uy*py+uz*pz;
    if(Math.abs(det)<1e-17)return false;
    const sx=pos[i]-pos[a],sy=pos[i+1]-pos[a+1],sz=pos[i+2]-pos[a+2];
    const u=(sx*px+sy*py+sz*pz)/det, eps=1e-5;
    if(u<=eps||u>=1-eps)return false;
    const qx=sy*uz-sz*uy,qy=sz*ux-sx*uz,qz=sx*uy-sy*ux;
    const v=(dx*qx+dy*qy+dz*qz)/det;
    if(v<=eps||u+v>=1-eps)return false;
    const t=(vx*qx+vy*qy+vz*qz)/det;
    return t>eps&&t<1-eps;
  }
  const shared=(a,b)=>a===b.a||a===b.b||a===b.c;
  const hits=(a,b)=>pierces(a.a,a.b,b)||pierces(a.b,a.c,b)||pierces(a.c,a.a,b);
  // Spatial bins for cloth vs body. A stamp suppresses duplicate triangle
  // pairs in adjacent cells. The exact transverse test is the same as above.
  if(split){
    const grid=new Map(),cell=x=>Math.floor(x*100),key=(x,y,z)=>x*1048576+y*1024+z;
    let total=0,stamp=0;
    function bins(b,visit){
      const endX=cell(b.right),endY=cell(b.high),endZ=cell(b.far);
      for(let x=cell(b.left);x<=endX;x++)for(let y=cell(b.low);y<=endY;y++)
        for(let z=cell(b.near);z<=endZ;z++)visit(key(x,y,z));
    }
    for(const a of boxes)if(a.a<split)bins(a,id=>{
      let list=grid.get(id);
      if(!list)grid.set(id,list=[]);
      list.push(a);
    });
    for(const b of boxes)if(b.a>=split){
      stamp++;
      bins(b,id=>{
        const list=grid.get(id);
        if(!list)return;
        for(const a of list){
          if(a.stamp===stamp)continue;
          a.stamp=stamp;
          if(b.low>a.high||a.low>b.high||b.left>a.right||b.right<a.left||b.near>a.far||b.far<a.near)continue;
          if(hits(a,b)||hits(b,a))total++;
        }
      });
    }
    return total;
  }
  if(spatial){
    const grid=new Map(),cell=x=>Math.floor(x/.006);
    let count=0,stamp=0;
    for(const b of boxes){
      stamp++;
      for(let x=cell(b.left);x<=cell(b.right);x++)
        for(let y=cell(b.low);y<=cell(b.high);y++)
          for(let z=cell(b.near);z<=cell(b.far);z++){
            const id=x*4194304+y*2048+z;
            let bucket=grid.get(id);
            if(!bucket)grid.set(id,bucket=[]);
            for(const a of bucket){
              if(a.stamp===stamp)continue;
              a.stamp=stamp;
              if(b.low>a.high||a.low>b.high||b.left>a.right||b.right<a.left||b.near>a.far||b.far<a.near)continue;
              if(shared(a.a,b)||shared(a.b,b)||shared(a.c,b))continue;
              if(hits(a,b)||hits(b,a)){count++;onHit?.(a,b);}
            }
            bucket.push(b);
          }
    }
    return count;
  }
  boxes.sort((a,b)=>a.low-b.low);
  let count=0;
  for(let i=0;i<boxes.length;i++) {
    const a=boxes[i];
    for(let j=i+1;j<boxes.length;j++) {
      const b=boxes[j];
      if(b.low>a.high)break;
      if(b.left>a.right||b.right<a.left||b.near>a.far||b.far<a.near)continue;
      if(shared(a.a,b)||shared(a.b,b)||shared(a.c,b))continue;
      if(hits(a,b)||hits(b,a)){count++;onHit?.(a,b);}
    }
  }
  return count;
}
module.exports=selfCrossings;
