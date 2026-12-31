import {BufferGeometry,BufferAttribute,SkinnedMesh,MeshStandardMaterial,Matrix4,DoubleSide} from "three";

export function panelMesh(motion,pattern){
  const {position,uv,index,bone}=pattern;
  const skeleton=motion.meshes[0].skeleton,id=skeleton.bones.indexOf(motion.bones[bone]);
  if(id<0)throw Error("裁片骨骼不存在");
  const g=new BufferGeometry(),count=position.length/3;
  const joints=new Uint16Array(count*4),weights=new Float32Array(count*4);
  for(let i=0;i<count;i++){joints[i*4]=id;weights[i*4]=1;}
  g.setAttribute("position",new BufferAttribute(Float32Array.from(position),3));
  g.setAttribute("uv",new BufferAttribute(Float32Array.from(uv),2));
  g.setAttribute("skinIndex",new BufferAttribute(joints,4));
  g.setAttribute("skinWeight",new BufferAttribute(weights,4));
  g.setIndex(index);g.computeVertexNormals();
  const material=new MeshStandardMaterial({roughness:.86,color:0x598582,side:DoubleSide});
  const mesh=new SkinnedMesh(g,material);
  mesh.name="SewnPanels";mesh.frustumCulled=false;
  mesh.bind(skeleton,new Matrix4());
  return mesh;
}
