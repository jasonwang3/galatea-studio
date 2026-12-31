import {PNG} from "pngjs";
import {pattern,size,swatch} from "./knit.mjs";
import {Vector3,Matrix3} from "three";

// Rebind the posed surface to the current joint transforms. Preserve original
// materials, binary images, quad ordering and skin weights, including all digits.
export function posedGLB(raw,motion,options){
  const size=raw.readUInt32LE(12),doc=JSON.parse(raw.subarray(20,20+size));
  let bin=raw.subarray(28+size);
  function floats(index,width){
    const a=doc.accessors[index],v=doc.bufferViews[a.bufferView];
    if(v.byteStride||a.componentType!==5126||v.byteLength<4*a.count*width)throw Error("姿势顶点格式错误");
    return new Float32Array(bin.buffer,bin.byteOffset+(v.byteOffset||0)+(a.byteOffset||0),a.count*width);
  }
  const skin=doc.skins[0],inv=floats(skin.inverseBindMatrices,16);
  const bones=motion.meshes[0].skeleton.bones;
  const rotations=skin.joints.map((id,i)=>{
    const node=doc.nodes[id],b=bones[i];
    if(node.name!==b.name)throw Error("骨架顺序错误");
    node.translation=b.position.toArray();
    node.rotation=b.quaternion.toArray();
    b.matrixWorld.clone().invert().toArray(inv,i*16);
    return new Matrix3().setFromMatrix4(b.matrixWorld);
  });
  const p=new Vector3(),n=new Vector3(),tmp=new Vector3();
  for(const mesh of motion.meshes){
    const prim=doc.meshes.find(m=>m.name===mesh.name).primitives[0];
    const {POSITION,NORMAL}=prim.attributes;
    const pos=floats(POSITION,3),norm=floats(NORMAL,3);
    const {normal,skinWeight,skinIndex}=mesh.geometry.attributes;
    const min=new Vector3(Infinity,Infinity,Infinity),max=min.clone().negate();
    for(let i=0;i<normal.count;i++){
      mesh.getVertexPosition(i,p).toArray(pos,3*i);
      p.fromArray(pos,3*i);
      min.min(p);max.max(p);
      n.set(0,0,0);
      for(let k=i*4;k<i*4+4;k++){
        const w=skinWeight.array[k];
        if(w)n.addScaledVector(tmp.fromBufferAttribute(normal,i).applyMatrix3(rotations[skinIndex.array[k]]),w);
      }
      if(!Number.isFinite(n.lengthSq()+p.lengthSq()))throw Error("姿势顶点无效");
      if(n.lengthSq()<1e-12)n.set(0,1,0);
      n.normalize().toArray(norm,3*i);
    }
    Object.assign(doc.accessors[POSITION],{min:min.toArray(),max:max.toArray()});
  }
  // Helpers record solved rigid poses without changing the skin joint order.
  for(const [side,{patella}] of Object.entries(options.dynamics??{})){
    const hip=doc.nodes.find(node=>node.name==="Hip"+side);
    const knee=doc.nodes.find(node=>node.name==="Knee"+side);
    const translation=knee.translation.map((n,i)=>n+patella.position[i]);
    hip.children.push(doc.nodes.length);
    doc.nodes.push({name:"Patella"+side,translation,rotation:patella.rotation});
  }
  bin=embedFabric(doc,bin,motion,options.options?.shape?.knit??1);
  doc.asset.extras={...doc.asset.extras,galateaPose:options};
  const json=Buffer.from(JSON.stringify(doc));
  const padded=Math.ceil(json.length/4)*4,header=Buffer.alloc(28+padded,32);
  header.write("glTF");header.writeUInt32LE(2,4);
  header.writeUInt32LE(header.length+bin.length,8);
  header.writeUInt32LE(padded,12);header.write("JSON",16);json.copy(header,20);
  header.writeUInt32LE(bin.length,20+padded);header.write("BIN\0",24+padded);
  return Buffer.concat([header,bin]);
}

// Preserve the source GLB and its original accessor offsets. Append aligned
// material coordinates and lossless repeat tiles to the new pose only.
function embedFabric(doc,bin,motion,strength){
  const chunks=[bin],tile=swatch(strength);
  function append(data){
    const byteOffset=doc.buffers[0].byteLength;
    const pad=(4-data.length%4)%4;
    chunks.push(data,Buffer.alloc(pad));
    doc.buffers[0].byteLength+=data.length+pad;
    return doc.bufferViews.push({buffer:0,byteOffset,byteLength:data.length})-1;
  }
  doc.buffers[0].byteLength=bin.length;
  function image(data){
    const bytes=PNG.sync.write({width:size,height:size,data:Buffer.from(data)});
    const source=(doc.images??=[]).push({bufferView:append(bytes),mimeType:"image/png"})-1;
    return {index:(doc.textures??=[]).push({source})-1};
  }
  const material=doc.materials.push({name:"Mist knit",normalTexture:image(tile.normal),
    pbrMetallicRoughness:{roughnessFactor:tile.roughness,metallicFactor:0,baseColorTexture:image(tile.color)}})-1;
  for(const mesh of motion.meshes){
    if(!["Bandeau","Shorts"].includes(mesh.name))continue;
    const prim=doc.meshes.find(m=>m.name===mesh.name).primitives[0];
    const uv=pattern(motion.rest(mesh));
    prim.attributes.TEXCOORD_0=doc.accessors.push({bufferView:append(Buffer.from(uv.buffer)),
      componentType:5126,count:uv.length/2,type:"VEC2"})-1;
    prim.material=material;
  }
  const panel=motion.asset.getObjectByName("SewnPanels");
  if(panel){
    const g=panel.geometry,{position,uv,skinIndex,skinWeight}=g.attributes;
    const pos=new Float32Array(position.array.length),v=new Vector3();
    const min=new Vector3(Infinity,Infinity,Infinity),max=min.clone().negate();
    for(let i=0;i<position.count;i++){
      panel.getVertexPosition(i,v).toArray(pos,i*3);
      min.min(v);max.max(v);
    }
    function accessor(array,type,count,componentType=5126,limits={}){
      const bytes=Buffer.from(array.buffer,array.byteOffset,array.byteLength);
      return doc.accessors.push({bufferView:append(bytes),componentType,count,type,...limits})-1;
    }
    const attributes={
      POSITION:accessor(pos,"VEC3",position.count,5126,{min:min.toArray(),max:max.toArray()}),
      TEXCOORD_0:accessor(uv.array,"VEC2",uv.count),
      JOINTS_0:accessor(skinIndex.array,"VEC4",skinIndex.count,5123),
      WEIGHTS_0:accessor(skinWeight.array,"VEC4",skinWeight.count)
    };
    const indices=accessor(Uint32Array.from(g.index.array),"SCALAR",g.index.count,5125);
    const material=doc.materials.push({name:"Sewn fabric",doubleSided:true,pbrMetallicRoughness:{
      baseColorFactor:[...panel.material.color.toArray(),1],roughnessFactor:.86,metallicFactor:0}})-1;
    const mesh=doc.meshes.push({name:panel.name,primitives:[{attributes,indices,material}]})-1;
    doc.scenes[doc.scene??0].nodes.push(doc.nodes.push({mesh,name:panel.name,skin:0})-1);
  }
  return Buffer.concat(chunks);
}
