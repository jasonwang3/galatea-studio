import {rows as rowsOfTop} from "./armhole.mjs";
import {Vector3,MathUtils} from "three";
import {stitch,simulate} from "./pattern.mjs";
const smooth=MathUtils.smoothstep;
const rows=12;
// The top has a full front and two mirrored back panels. Parameterize all
// seams bottom to top, including the new centre back seam. The shorts keep
// their original two half turns.
export function block(top,width,low,high,center,amount,contour=0){
  const pieces=[],seams=[],layout=[];
  const spans=top?[24,12,12]:[24,24];
  let offset=0,start=0;
  for(const span of spans){
    const stride=span+1,back=top&&start>=24;
    const uv=[],xyz=[],triangles=[],pins=[];
    layout.push({offset,start,stride,span});
    for(let j=0;j<rows;j++){
      const v=j/(rows-1);
      const radius=width*(top?.72+.28*v:1-.16*v*v);
      const length=Math.PI*radius*(.9+.08*amount*(1-v));
      for(let i=0;i<=span;i++){
        const u=(start+i)/24,t=u*Math.PI;
        const side=Math.abs(Math.cos(t));
        const drop=top?width*.13*side**4*smooth(v,.22,1):0;
        const y=low+(high-low)*v-drop;
        const take=back?backIntake(v,contour)*amount:0;
        const r=radius*(1-take);
        xyz.push([r*Math.cos(t),y,center+r*.78*Math.sin(t)]);
        // Keep the grain parallel to the centre seam. Remove width at
        // the curved side seam instead of scaling the entire front.
        const along=back?(u-1.5)*(1-take):u-start/24-.5;
        uv.push([along*length,y-low]);
        if(j===rows-1)pins.push(j*stride+i);
        if(i&&j){
          const a=(j-1)*stride+i-1,b=a+1,c=a+stride,d=c+1;
          triangles.push([a,b,c],[b,d,c]);
        }
      }
    }
    pieces.push({uv,xyz,pins,triangles});
    offset+=uv.length;start+=span;
  }
  for(let j=1;j<rows;j++)for(const [i,{stride}] of layout.entries()){
    const next=(i+1)%layout.length,n=layout[next].stride;
    seams.push([[i,j*stride-1,(j+1)*stride-1],[next,(j-1)*n,j*n]]);
  }
  const cut=stitch({pieces,seams});
  for(const n of cut.nodes){
    n.dir=new Vector3(n.rest.x,0,n.rest.z-center).normalize();
    n.axis=new Vector3();
  }
  return {...cut,layout};
}

function backIntake(v,contour){
  return (.111+.012*contour)*smooth(v,.34,.66)*(1-.94*smooth(v,.61,.98));
}

export function tailor(motion,part,shape){
  const {mesh,rest}=part,top=mesh.name==="Bandeau";
  const pos=mesh.geometry.attributes.position;
  let low=Infinity,high=-Infinity,width=0;
  for(let i=0;i<rest.length;i+=3){
    low=Math.min(low,rest[i+1]);high=Math.max(high,rest[i+1]);width=Math.max(width,Math.abs(rest[i]));
  }
  const center=top?.04:.016,scale=width/(top?.127:.159);
  const amount=top?(shape.top||0):Math.max(shape.waist||0,shape.seat||0);
  const contour=shape.sculpt?.contour??0;
  const cut=block(top,width,low,high,center,amount,contour);
  const solver=simulate(cut,motion,top?"Chest":"Pelvis",true);
  const map=[];
  for(let i=0;i<rest.length;i+=3){
    const x=rest[i],y=rest[i+1],z=rest[i+2]-center;
    const v=(y-low)/(high-low),radius=Math.hypot(x,z);
    let angle=Math.atan2(z,x);if(angle<0)angle+=2*Math.PI;
    const u=angle/Math.PI*24;
    const {offset,start,stride:cols}=cut.layout.find(p=>u<=p.start+p.span);
    const a=u-start,b=v*(rows-1);
    const col=Math.min(cols-2,Math.floor(a)),row=Math.min(rows-2,Math.floor(b));
    const fade=smooth(radius/width,.22,.65);
    const dx=x/(radius||1),dz=z/(radius||1);
    const base=top?
      (shape.top||0)*(.006+.005*(1-smooth(v,.4,.64))+.012*(1-v)+.009*(1-smooth(v,.02,.4)))*(1-.73*smooth(Math.abs(dx),.65,1)):
      smooth(v,.19,.64)*(1-.5*smooth(dz,.35,.92))*((shape.seat||0)*.018*(1-smooth(v,.58,.90))+
        (shape.waist||0)*.010*smooth(v,.58,.90))*(1-.12*smooth(v,.88,1));
    const band=top?(v>.15&&v<.50?"top":null):v>.8&&v<.91?"waist":v>.48&&v<.62?"seat":null;
    map.push({i,dx,dz,fade,radius,base,v,band,cols,corner:offset+row*cols+col,s:a-col,t:b-row,
      dart:Math.cos(10*angle+.65*Math.sin(4*v+angle))});
  }
  // Relax the very thin triangles where the original waistband closes.
  // Keep the same vertex and face order for skinning and pose export.
  const rim=new Map();
  if(!top&&amount){
    const ids=mesh.geometry.index.array;
    for(let j=0;j<ids.length;j+=3)for(let k=0;k<3;k++){
      const i=ids[j+k]*3;
      if(rest[i+1]<high-.008)continue;
      if(!rim.has(i))rim.set(i,new Set());
      rim.get(i).add(ids[j+(k+1)%3]*3).add(ids[j+(k+2)%3]*3);
    }
  }
  const ripple=new Float64Array(cut.nodes.length),before=new Float32Array(rest.length),d=new Vector3();
  function solve(frame){
    before.set(pos.array);
    if(!amount)return;
    const nodes=solver(frame);
    for(let j=0;j<nodes.length;j++){
      const n=nodes[j];
      ripple[j]=Math.tanh(d.subVectors(n.local,n.rest).dot(n.dir)/.012);
    }
    for(const {i,dx,dz,radius,base,v,fade,cols,corner:j,s,t,dart} of map){
      const swing=(1-t)*((1-s)*ripple[j]+s*ripple[j+1])+t*((1-s)*ripple[j+cols]+s*ripple[j+cols+1]);
      let ease=base*scale*fade*(1+.23*swing+.082*dart);
      if(!top){
        ease*=1-.60*smooth(dz,.5,.92)*(1-smooth(v,.36,.63));
        ease=MathUtils.lerp(ease,(shape.waist||0)*.11*radius,smooth(v,.66,.89));
      }
      pos.array[i]+=ease*dx;
      pos.array[i+2]+=ease*dz;
      if(top)pos.array[i+1]-=(shape.top||0)*scale*.028*(1-smooth(v,.01,.91));
    }
    if(rim.size){
      const copy=pos.array.slice();
      for(const [i,neighbors] of rim){
        const weight=.32*(1-smooth(high-rest[i+1],.003,.008));
        for(let k=0;k<3;k++){
          let sum=0;
          for(const j of neighbors)sum+=copy[j+k];
          pos.array[i+k]+=weight*(sum/neighbors.size-copy[i+k]);
        }
      }
    }
  }
  // Read actual radial gain against this frame's unaltered, moving garment.
  // The fused body does not contain an anatomical surface under the saddle.
  function read(){
    const bands=top?{top:[]}:{waist:[],seat:[]};
    for(const {i,dx,dz,band,fade} of map)if(band&&fade>.95){
      bands[band].push((pos.array[i]-before[i])*dx+(pos.array[i+2]-before[i+2])*dz);
    }
    return Object.fromEntries(Object.entries(bands).map(([name,v])=>{
      if(!v.length)throw Error("裁片采样不足");
      v.sort((a,b)=>a-b);
      return [name,Math.round(1e6*v[Math.floor(v.length/2)])/1000];
    }));
  }
  // Transfer the curved back cut after the shell and stress passes. Ease
  // through the side seam and fair along the grain, preserving both hems.
  const back=top?map.map(({i,v,dx,dz,fade})=>{
    const rear=fade*smooth(-dz,-.32,.58);
    const tuck=width*amount*rear*backIntake(v,contour);
    return {i,dx:-tuck*dx*.64,dz:-tuck*dz*1.14,dy:amount*width*rear*.033*smooth(v,.23,1)*dx*dx};
  }):[];
  const colsOfBack=[];
  if(top){
    const grid=rowsOfTop(rest);
    for(let r=1;r+1<grid.length;r++){
      const ids=grid[r];
      for(const [j,i] of ids.entries()){
        const rear=smooth((center-rest[i+2])/width,-.24,.5);
        if(rear)colsOfBack.push([i,grid[r-1][j],grid[r+1][j],rear]);
      }
    }
  }
  function finish(){
    if(!top||!amount)return;
    const p=pos.array;
    for(const {i,dx,dy,dz} of back){
      p[i]+=dx;p[i+1]+=dy;p[i+2]+=dz;
    }
    for(let pass=0;pass<36;pass++){
      beforeSmooth.set(p);
      for(const [i,a,b,w] of colsOfBack)for(let k=0;k<3;k++)
        p[i+k]+=.72*w*(.5*(beforeSmooth[a+k]+beforeSmooth[b+k])-beforeSmooth[i+k]);
    }
  }
  const beforeSmooth=top?rest.slice():null;
  return {solve,read,finish,info:{name:mesh.name,pieces:cut.layout.length,nodes:cut.nodes.length,stitches:cut.stitches}};
}
