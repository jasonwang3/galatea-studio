// Contact across all garment components in a common world frame. Interior
// body closure disks are not cloth. Use material adjacency rather than IDs
// in the spatial hash to avoid treating the two sides of a seam as neighbours.
import {Triangle,Vector3,Matrix3} from "three";

export function exterior(part){
  const {rest,index}=part;
  let lo=Infinity,hi=-Infinity;
  for(let i=1;i<rest.length;i+=3){lo=Math.min(lo,rest[i]);hi=Math.max(hi,rest[i]);}
  const ids=[];
  for(let i=0;i<index.length;i+=3){
    const a=index[i],b=index[i+1],c=index[i+2];
    const x=rest[a*3+1],y=rest[b*3+1],z=rest[c*3+1];
    if(Math.max(x,y,z)<lo+.00001||Math.min(x,y,z)>hi-.00001)continue;
    ids.push(a,b,c);
  }
  return Uint32Array.from(ids);
}

// Project nearby nonlocal vertex/triangle pairs apart. The final, independently
// quantized mesh still gets a separate triangle intersection test.
export function contactLayer(pieces,thickness=.00055){
  const n=pieces.reduce((s,p)=>s+p.pos.length/3,0);
  const xyz=new Float64Array(n*3),rest=xyz.slice(),delta=xyz.slice();
  const next=new Int32Array(n),used=new Uint8Array(n),part=new Uint8Array(n);
  const ids=[],offsets=[],neighbours=new Map(),fixed=new Set();
  let base=0;
  for(const [k,piece] of pieces.entries()){
    offsets.push(base);
    if(piece.pins){
      for(const id of piece.pins)fixed.add(base+id);
      for(let i=0;i<piece.exterior.length;i+=3)for(let j=0;j<3;j++){
        const v=base+piece.exterior[i+j];
        if(!neighbours.has(v))neighbours.set(v,new Set());
        for(const k of [1,2])neighbours.get(v).add(base+piece.exterior[i+(j+k)%3]);
      }
    }
    rest.set(piece.rest,base*3);
    part.fill(k,base,base+piece.pos.length/3);
    for(const id of piece.exterior){ids.push(id+base);used[id+base]=1;}
    base+=piece.pos.length/3;
  }
  const index=Uint32Array.from(ids);
  const a=new Vector3(),b=a.clone(),c=a.clone(),v=a.clone(),q=a.clone(),normal=a.clone(),ref=a.clone();
  const tri=new Triangle(a,b,c),matrix=new Matrix3();
  const hash=new Map(),cell=x=>Math.floor(x/.004),key=(x,y,z)=>x*4194304+y*2048+z;
  function apply(){
    let contacts=0;
    hash.clear();delta.fill(0);
    for(const [k,piece] of pieces.entries())xyz.set(piece.pos,offsets[k]*3);
    for(let i=0;i<n;i++)if(used[i]){
      const h=key(cell(xyz[i*3]),cell(xyz[i*3+1]),cell(xyz[i*3+2]));
      next[i]=hash.get(h)??-1;hash.set(h,i);
    }
    let budget=3000000;
    for(let i=0;i<index.length;i+=3){
      const u=index[i],w=index[i+1],r=index[i+2];
      a.fromArray(xyz,3*u);b.fromArray(xyz,3*w);c.fromArray(xyz,3*r);
      const x0=Math.min(a.x,b.x,c.x)-thickness,x1=Math.max(a.x,b.x,c.x)+thickness;
      const y0=Math.min(a.y,b.y,c.y)-thickness,y1=Math.max(a.y,b.y,c.y)+thickness;
      const z0=Math.min(a.z,b.z,c.z)-thickness,z1=Math.max(a.z,b.z,c.z)+thickness;
      budget-=(1+cell(x1)-cell(x0))*(1+cell(y1)-cell(y0))*(1+cell(z1)-cell(z0));
      if(!Number.isFinite(budget)||budget<0)throw Error("裁片覆盖范围过大，请调整初始位置或增加细分");
      for(let x=cell(x0);x<=cell(x1);x++)for(let y=cell(y0);y<=cell(y1);y++)
        for(let z=cell(z0);z<=cell(z1);z++)for(let j=hash.get(key(x,y,z))??-1;j>=0;j=next[j]){
          if(j===u||j===w||j===r)continue;
          v.fromArray(xyz,3*j);
          if(v.x<x0||v.x>x1||v.y<y0||v.y>y1||v.z<z0||v.z>z1)continue;
          if(part[j]===part[u]&&neighbours.has(j)){
            const ring=neighbours.get(j);
            if(ring.has(u)||ring.has(w)||ring.has(r))continue;
          }else if(part[j]===part[u]){
            ref.fromArray(rest,3*j);
            if(ref.distanceToSquared(q.fromArray(rest,3*u))<.004**2||
              ref.distanceToSquared(q.fromArray(rest,3*w))<.004**2||
              ref.distanceToSquared(q.fromArray(rest,3*r))<.004**2)continue;
          }
          tri.closestPointToPoint(v,q);
          const dist=normal.subVectors(v,q).length();
          if(dist>=thickness)continue;
          if(dist<1e-10)tri.getNormal(normal);else normal.divideScalar(dist);
          normal.multiplyScalar((thickness-dist)*.55);
          for(const k of [j,u,w,r]){
            if(fixed.has(k))continue;
            const t=k===j?1:-1/3;
            delta[3*k]+=t*normal.x;delta[3*k+1]+=t*normal.y;delta[3*k+2]+=t*normal.z;
          }
          contacts++;
        }
    }
    if(contacts)for(const [k,{mesh,pos}] of pieces.entries()){
      const {position,skinIndex,skinWeight}=mesh.geometry.attributes;
      const matrices=mesh.skeleton.boneMatrices;
      for(let i=0;i<position.count;i++){
        v.fromArray(delta,(offsets[k]+i)*3);
        if(v.lengthSq()===0)continue;
        v.clampLength(0,thickness);
        if(matrices){
          const m=matrix.elements;
          m.fill(0);
          for(let j=4*i;j<4*i+4;j++){
            const o=16*skinIndex.array[j],weight=skinWeight.array[j];
            for(let col=0;col<3;col++)for(let row=0;row<3;row++)m[col*3+row]+=weight*matrices[o+col*4+row];
          }
          v.applyMatrix3(matrix.invert());
        }
        position.setXYZ(i,position.getX(i)+v.x,position.getY(i)+v.y,position.getZ(i)+v.z);
      }
    }
    return contacts;
  }
  return {apply,index,xyz,offsets};
}
