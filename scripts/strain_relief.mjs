// Project residual shorts strain after skinning and the cloth solve.
// Work on the deformed lattice, then map only the local offsets back into
// bind space. The packed frame is still independently measured and swept.
import {Matrix3,Vector3} from "three";

export function strainRelief(part){
  const {index,mesh}=part;
  const {position,skinWeight,skinIndex}=mesh.geometry.attributes;
  const p=new Vector3(),matrix=new Matrix3(),xyz=new Float64Array(position.count*3);
  const start=xyz.slice(),a=[],b=[],len=[];
  const quad=[0,1,2,5];
  function build(){
    // The shorts take their neutral reference after fitting frame zero.
    const r=part.reference;
    for(let k=0;k<index.length;k+=6)for(let e=0;e<4;e++){
      const i=3*index[k+quad[e]],j=3*index[k+quad[(e+1)%4]];
      // The built-in shorts are a closed, consistently wound quad mesh.
      if(i>=j)continue;
      const d=Math.hypot(r[i]-r[j],r[i+1]-r[j+1],r[i+2]-r[j+2]);
      if(d<.0001)continue;
      a.push(i);b.push(j);len.push(d);
    }
  }
  return function solve(){
    if(!len.length)build();
    for(let i=0;i<position.count;i++)mesh.getVertexPosition(i,p).toArray(xyz,3*i);
    start.set(xyz);
    for(let iter=0;iter<24;iter++){
      let peak=0;
      for(let k=0;k<len.length;k++){
        const i=a[k],j=b[k],x=xyz[i]-xyz[j],y=xyz[i+1]-xyz[j+1],z=xyz[i+2]-xyz[j+2];
        const d=Math.sqrt(x*x+y*y+z*z),lower=.695*len[k],upper=1.415*len[k];
        if((d>=lower&&d<=upper)||d<1e-9)continue;
        const excess=d-(d<lower?lower:upper);
        peak=Math.max(peak,Math.abs(excess));
        const f=.5*excess/d;
        xyz[i]-=f*x;xyz[i+1]-=f*y;xyz[i+2]-=f*z;
        xyz[j]+=f*x;xyz[j+1]+=f*y;xyz[j+2]+=f*z;
      }
      if(peak<1e-6)break;
    }
    const bones=mesh.skeleton.boneMatrices,m=matrix.elements;
    for(let i=0;i<position.count;i++){
      const k=3*i;
      p.set(xyz[k]-start[k],xyz[k+1]-start[k+1],xyz[k+2]-start[k+2]);
      if(p.lengthSq()<1e-14)continue;
      m.fill(0);
      for(let j=4*i;j<4*i+4;j++){
        const w=skinWeight.array[j],o=16*skinIndex.array[j];
        if(!w)continue;
        for(let c=0;c<3;c++)for(let r=0;r<3;r++)m[3*c+r]+=w*bones[o+4*c+r];
      }
      p.applyMatrix3(matrix.invert()).clampLength(0,.0025);
      position.setXYZ(i,position.getX(i)+p.x,position.getY(i)+p.y,position.getZ(i)+p.z);
    }
  };
}
