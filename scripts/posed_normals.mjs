import {MathUtils,Matrix3,Matrix4,Vector3,BufferAttribute,BufferGeometry} from "three";
// Area-weighted normals of the deformed mesh, transformed back through the
// local skin matrix so that they will be correct after vertex shading.
export function surfaceNormals(mesh,rest,height,scale,joint=null,posteriorLow=null,projection=null,bounded=false) {
  const {geometry,skeleton}=mesh;
  const {position,skinWeight,skinIndex,normal}=geometry.attributes;
  const posed=new BufferGeometry(),p=new Vector3(),n=new Vector3();
  const a=new BufferAttribute(new Float32Array(position.count*3),3);
  posed.setAttribute("position",a);
  // One ring beyond the corrected band gives every normal its full fan.
  // Leave distant skin (especially the locked feet) on the original path.
  const mask=new Float32Array(position.count),active=[],faces=[],sample=new Set();
  // In the old track the normal blend crossed the projected ridges.
  // Extend only the triangle fan calculation, never the editable vertices.
  const span=projection?Math.max(90,...["upper","lower"].flatMap(k=>
    projection.summary[k].height.map(h=>Math.abs(h)+20))):0;
  for(let i=0;i<position.count;i++){
    mask[i]=1-MathUtils.smoothstep(Math.abs(rest[3*i+1]-height)/scale,.105,.145);
    if(joint){
      // The new posterior patches stop before the patella. Do not change
      // the shading basis of the front or the unbent supporting leg.
      const a=Math.atan2(rest[3*i]-joint.x,joint.z-rest[3*i+2]);
      if(posteriorLow!==null){
        // The replacement normal comes from the actual triangle fan.
        // Blend back to the unedited mesh strictly inside the fit patch.
        const y=1000*(rest[3*i+1]-height)/scale;
        mask[i]=(1-MathUtils.smoothstep(Math.abs(a),.94,1.4))*
          MathUtils.smoothstep(y,-posteriorLow,-posteriorLow*.7)*
          (1-MathUtils.smoothstep(y,52,74));
        // Longer, staggered fades inside the editable band. Keep the original
        // lateral cutoff and never extend shading onto protected rings.
        if(bounded)mask[i]=(1-MathUtils.smoothstep(Math.abs(a),.94,1.4))*
          MathUtils.smoothstep(y,-posteriorLow,-posteriorLow*(.34+.1*a))*
          (1-MathUtils.smoothstep(y,29+7*a,74));
        if(projection)mask[i]=(1-MathUtils.smoothstep(Math.abs(a),1.05,1.4))*
          (1-MathUtils.smoothstep(Math.abs(y),span,span+64));
      }else mask[i]*=1-MathUtils.smoothstep(Math.abs(a),1.65,2.16);
    }
    if(mask[i]>0)active.push(i);
  }
  const ids=geometry.index.array;
  for(let j=0;j<ids.length;j+=3){
    const a=ids[j],b=ids[j+1],c=ids[j+2];
    if(mask[a]||mask[b]||mask[c]){
      faces.push(a,b,c);
      sample.add(a).add(b).add(c);
    }
  }
  posed.setIndex(faces);
  const blended=new Vector3();
  const matrices=skeleton.bones.map(()=>new Matrix3());
  const transform=new Matrix4(),m=new Matrix3();
  return (amount=1)=>{
    if(amount<=0)return;
    for(let j=0;j<matrices.length;j++){
      transform.multiplyMatrices(skeleton.bones[j].matrixWorld,skeleton.boneInverses[j]);
      transform.premultiply(mesh.bindMatrixInverse).multiply(mesh.bindMatrix);
      matrices[j].setFromMatrix4(transform);
    }
    for(const i of sample){
      mesh.getVertexPosition(i,p);
      a.setXYZ(i,p.x,p.y,p.z);
    }
    posed.computeVertexNormals();
    for(const i of active){
      const values=m.elements;
      values.fill(0);
      for(let j=i*4;j<4*i+4;j++){
        const w=skinWeight.array[j];
        if(!w)continue;
        const basis=matrices[skinIndex.array[j]].elements;
        for(let k=0;k<9;k++)values[k]+=w*basis[k];
      }
      n.fromBufferAttribute(posed.attributes.normal,i).applyMatrix3(m.invert()).normalize();
      if(n.lengthSq()<.8)continue;
      blended.fromBufferAttribute(normal,i).lerp(n,mask[i]*amount).normalize();
      normal.setXYZ(i,blended.x,blended.y,blended.z);
    }
    normal.needsUpdate=true;
  };
}
