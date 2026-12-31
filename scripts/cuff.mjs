// Embedded high-resolution patch on each anterior cuff. The full garment
// simulation supplies its moving boundary and contact envelope. Solve a
// second 3D layer in world coordinates and transfer the outward component.
import {Vector3,MathUtils} from "three";
const vec=()=>new Vector3();
const smooth=MathUtils.smoothstep;
const cols=35,rows=21;
const dt=1/240;

// XPBD distance constraint. Lambda is accumulated within one substep.
export function projectEdge(link,alpha){
  const {a,b,rest}=link;
  const x=b.p.x-a.p.x,y=b.p.y-a.p.y,z=b.p.z-a.p.z;
  const d=Math.sqrt(x*x+y*y+z*z);
  if(d<1e-9)return;
  const dl=(rest-d-alpha*link.lambda)/(a.w+b.w+alpha);
  link.lambda+=dl;
  const u=dl*a.w/d,v=dl*b.w/d;
  a.p.x-=x*u;a.p.y-=y*u;a.p.z-=z*u;
  b.p.x+=x*v;b.p.y+=y*v;b.p.z+=z*v;
}

function patch(mesh,rest,hem,span,sign){
  const nodes=[],edges=[],bindings=[];
  const a=mesh.geometry.attributes.position;
  const point=(x,y)=>nodes[y*cols+x];
  const width=.70*span,height=.44*span;
  for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
    const w=smooth(Math.min(x,cols-1-x),0,5)*smooth(rows-1-y,0,5)*smooth(y,0,3);
    nodes.push({w,samples:[],rest:vec(),goal:vec(),axis:vec(),p:vec(),v:vec(),last:vec(),
      prev:vec(),anchor:vec(),lift:0});
  }
  for(let i=0;i<rest.count;i++){
    const x=(sign*rest.getX(i)-.165*span)/width*(cols-1),y=(rest.getY(i)-hem)/height*(rows-1);
    const z=rest.getZ(i);
    if(z<.024||x<0||x>=cols-1||y<0||y>=rows-1)continue;
    const j=Math.floor(x),k=Math.floor(y);
    bindings.push({i,j,k,s:x-j,t:y-k,fade:smooth(z,.024,.064),height:(rest.getY(i)-hem)/span});
    if(y<.001)continue; // internal bottom cap
    for(let r=Math.max(0,k-2);r<=Math.min(rows-1,k+3);r++)
      for(let c=Math.max(0,j-2);c<=Math.min(cols-1,j+3);c++)
        point(c,r).samples.push({i,d:(x-c)**2+(y-r)**2});
  }
  for(const node of nodes){
    const sample=node.samples.sort((a,b)=>a.d-b.d).slice(0,6);
    if(!sample.length)throw Error("裤脚表面采样不足");
    const weights=sample.map(s=>1/(s.d+.35)),total=weights.reduce((a,b)=>a+b);
    node.samples=sample.map(({i},j)=>({i,w:weights[j]/total}));
    for(const {i,w} of node.samples)node.rest.addScaledVector(vec().fromBufferAttribute(rest,i),w);
  }
  // Circumferential, lengthwise, diagonal shear and two-edge bending chords.
  for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
    for(const [dx,dy,compliance] of [[1,0,2e-5],[0,1,1.2e-5],[1,1,8e-5],[-1,1,8e-5],[2,0,.0006],[0,2,.0004]]){
      if(x+dx<0||x+dx>=cols||y+dy>=rows)continue;
      const a=point(x,y),b=point(x+dx,y+dy);
      const rest=a.rest.distanceTo(b.rest);
      if(rest>.0003&&(a.w+b.w)>0)edges.push({a,b,rest,lambda:0,alpha:compliance/(dt*dt)});
    }
  }
  const p=vec(),d=vec(),tangent=vec();
  return (frame,load,gain)=>{
    for(const n of nodes){
      n.last.copy(n.goal);
      n.goal.set(0,0,0);
      for(const {i,w} of n.samples)n.goal.addScaledVector(mesh.getVertexPosition(i,p),w);
      if(!frame.index)n.last.copy(n.goal);
    }
    for(let y=1;y<rows-1;y++)for(let x=1;x<cols-1;x++){
      const n=point(x,y),lo=point(x,y-1),hi=point(x,y+1);
      n.axis.subVectors(point(x+1,y).goal,point(x-1,y).goal)
        .cross(tangent.subVectors(hi.goal,lo.goal)).normalize().multiplyScalar(sign);
      const below=point(x,Math.max(y-3,0)),above=point(x,Math.min(y+3,rows-1));
      const strain=1-above.goal.distanceTo(below.goal)/Math.max(.001,above.rest.distanceTo(below.rest));
      const curvature=d.copy(above.goal).add(below.goal).multiplyScalar(-.5).add(n.goal).dot(n.axis);
      // Compression amplifies outward buckling on existing ridges. Avoid
      // indenting folds through the contact barrier on the underlying shell.
      n.lift=load*.0058*smooth(strain,.012,.22)*smooth(curvature,-.0004,.0018);
    }
    const steps=240/frame.fps;
    for(let step=1;step<=steps;step++){
      for(const n of nodes){
        n.anchor.lerpVectors(n.last,n.goal,step/steps);
        if(!n.w){n.p.copy(n.anchor);continue;}
        if(!frame.index)n.p.copy(n.anchor);
        n.prev.copy(n.p);
        n.v.y-=9.81*dt;
        n.p.addScaledVector(n.v,dt);
      }
      for(const link of edges)link.lambda=0;
      for(let iter=0;iter<4;iter++){
        for(const link of edges)projectEdge(link,link.alpha);
        for(const n of nodes)if(n.w){
          d.subVectors(n.p,n.anchor);
          const normal=d.dot(n.axis);
          const gap=MathUtils.clamp(.72*normal+.28*n.lift*n.w,0,.006*n.w);
          n.p.copy(n.anchor).addScaledVector(d,.75).addScaledVector(n.axis,gap-.75*normal);
        }
      }
      for(const n of nodes)if(n.w)n.v.subVectors(n.p,n.prev).multiplyScalar(.90/dt);
    }
    for(const n of nodes)n.offset=n.w?d.subVectors(n.p,n.anchor).dot(n.axis):0;
    // Compact filter suppresses single-cell noise on irregular source quads.
    for(let y=1;y<rows-1;y++)for(let x=1;x<cols-1;x++){
      const n=point(x,y);
      n.smoothed=.5*n.offset+.125*(point(x-1,y).offset+point(x+1,y).offset+
        point(x,y-1).offset+point(x,y+1).offset);
    }
    let maxMM=0;
    const level=(x,y)=>point(x,y).smoothed??0;
    for(const {i,j,k,s,t,fade,height} of bindings){
      // If longitudinal compression fails the edge audit, confine the
      // displaced patch to the lower lip, with a smooth transition above it.
      const strength=gain<1?gain*(1-smooth(height,.145,.27)):gain;
      const z=((1-s)*((1-t)*level(j,k)+t*level(j,k+1))+s*((1-t)*level(j+1,k)+t*level(j+1,k+1)))
        *fade*frame.weight*load*strength;
      a.setZ(i,a.getZ(i)+z);
      maxMM=Math.max(maxMM,1000*z);
    }
    return {maxMM,nodes:nodes.length,edges:edges.length};
  };
}
export function cuffs(mesh,rest,hem,span){
  return [1,-1].map(sign=>patch(mesh,rest,hem,span,sign));
}
