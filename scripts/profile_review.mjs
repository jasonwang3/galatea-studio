import {Vector3,Triangle} from "three";

// Orthographic posterior silhouette in the sagittal plane. Intersect the
// triangle edges with scan lines, taking the rearmost visible point at each
// height, regardless of which tendon or skin vertex forms the outline.
export function outline(leg,rest,joint,k,size){
  const index=leg.geometry.index.array;
  const ids=new Set(),edges=[];
  for(let j=0;j<index.length;j+=3){
    for(let c=0;c<3;c++){
      const a=index[j+c],b=index[j+(c+1)%3];
      if(a>b||Math.abs(rest.getY(a)-k.y)>.09*size)continue;
      ids.add(a);ids.add(b);edges.push(a,b);
    }
  }
  const points=new Float64Array(rest.count*2),v=new Vector3(),origin=v.clone();
  const rim=new Float64Array(49);
  return rotation=>{
    joint.getWorldPosition(origin);
    for(const i of ids){
      leg.getVertexPosition(i,v).sub(origin).applyQuaternion(rotation);
      points[2*i]=v.y*1000/size+24;
      points[2*i+1]=v.z*1000;
    }
    rim.fill(Infinity);
    for(let j=0;j<edges.length;j+=2){
      const a=2*edges[j],b=2*edges[j+1],y=points[a],u=points[b];
      if(Math.abs(u-y)<1e-7)continue;
      const end=Math.min(48,Math.floor(Math.max(u,y)));
      for(let i=Math.max(0,Math.ceil(Math.min(u,y)));i<=end;i++){
        const z=points[a+1]+(i-y)*(points[b+1]-points[a+1])/(u-y);
        if(z<rim[i])rim[i]=z;
      }
    }
    let depth=-Infinity;
    for(let j=12;j<=36;j++)depth=Math.max(depth,rim[j]-(rim[j-12]+rim[j+12])*.5);
    let inner=-Infinity;
    for(let j=16;j<=32;j++)inner=Math.max(inner,rim[j]-(rim[j-6]+rim[j+6])*.5);
    // Change of projected tangent over a short span at the fold, in degrees.
    let bend=-Infinity;
    for(let j=18;j<=30;j++){
      const incoming=Math.atan2(rim[j]-rim[j-3],3*size);
      const outgoing=Math.atan2(rim[j+3]-rim[j],3*size);
      bend=Math.max(bend,(incoming-outgoing)*180/Math.PI);
    }
    return {depth,inner,bend};
  };
}

// Measure actual open space to the posed thigh surface in millimetres.
// Sample outer side and anterior sectors on the lip, excluding the end caps.
export function hemGap(cloth,rest,leg,skin,sign,hem,span){
  const ids=new Set(),index=leg.geometry.index.array;
  const faces=[];
  for(let j=0;j<index.length;j+=3){
    const a=index[j],b=index[j+1],c=index[j+2];
    if(skin.getY(a)<hem-.095)continue;
    faces.push(a,b,c);
  }
  const lip=[];
  for(let i=0;i<rest.count;i++)if(rest.getY(i)<hem+.0001&&sign*rest.getX(i)>.4*span)lip.push(i);
  for(let j=0;j<12;j++){
    const t=(j-3)*Math.PI/13;
    let best=-Infinity,idx;
    for(const i of lip){
      const value=Math.cos(t)*sign*rest.getX(i)+Math.sin(t)*rest.getZ(i);
      if(value>best){best=value;idx=i;}
    }
    ids.add(idx);
  }
  const p=new Vector3(),q=p.clone(),a=p.clone(),b=p.clone(),c=p.clone();
  const tri=new Triangle(a,b,c);
  return pos=>{
    const distances=[];
    for(const id of ids){
      cloth.getVertexPosition(id,p);
      let d=Infinity;
      for(let j=0;j<faces.length;j+=3){
        a.fromArray(pos,faces[j]*3);
        b.fromArray(pos,faces[j+1]*3);
        c.fromArray(pos,faces[j+2]*3);
        tri.closestPointToPoint(p,q);
        d=Math.min(d,p.distanceToSquared(q));
      }
      distances.push(Math.sqrt(d)*1000);
    }
    return distances.sort((a,b)=>a-b)[Math.floor(distances.length/2)];
  };
}
