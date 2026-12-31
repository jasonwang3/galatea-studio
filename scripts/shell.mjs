// Tight stretch garments. Simulate the full render lattice, including the
// waistband and interior rim. The moving skinned garment is a contact offset
// surface. Transfer only outward ease through the thickness of this layer.
import {Vector3,MathUtils} from "three";

export function garment(mesh,rest,secureInseam){
  const {position,normal,skinWeight,skinIndex}=mesh.geometry.attributes;
  const n=rest.count, size=3*n, array=()=>new Float64Array(size);
  const top=mesh.name==="Bandeau";
  const seam=new Float64Array(n);
  let low=Infinity,high=-Infinity,width=0;
  for(let v=0;v<n;v++){
    low=Math.min(low,rest.getY(v));high=Math.max(high,rest.getY(v));
    width=Math.max(width,Math.abs(rest.getX(v)));
  }
  // Tailor a curved armhole in material space. The original chest tube
  // extends across the fused arm roots even in neutral stance.
  if(top)rest=rest.clone();
  for(let v=0;v<n;v++){
    const x=rest.getX(v),y=rest.getY(v),z=rest.getZ(v);
    seam[v]=top?1:MathUtils.smoothstep(Math.min(y-low,high-y),.004,.026);
    // A nearly coincident crotch seam needs its own stitch constraint.
    // Stop outward thickness from pushing opposite panels through one another.
    if(!top&&secureInseam)seam[v]*=MathUtils.smoothstep(Math.abs(x),.012,.034);
    if(top){
      const t=MathUtils.smoothstep(y,low,high);
      const f=MathUtils.smoothstep(Math.abs(x)/width,.33,.81)*t;
      rest.setXYZ(v,x+Math.sign(x)*width*.024*f,y-.53*(high-low)*f,
        z+(z-.04)*(.14*f+.06*t));
    }
  }
  const prev=array(),velocity=array(),x=array(),goal=array(),start=array(),axis=array();
  const A=[],B=[],length=[],compliance=[],edges=new Map(),idx=mesh.geometry.index.array;
  const bind=normal.clone(),p=new Vector3();
  const connect=(a,b,alpha)=>{
    const d=Math.hypot(rest.getX(a)-rest.getX(b),rest.getY(a)-rest.getY(b),rest.getZ(a)-rest.getZ(b));
    if(d<1e-7)return;
    A.push(3*a);B.push(3*b);length.push(d);compliance.push(alpha);
  };
  // Membrane edges include the shear diagonal. Opposite vertices across
  // adjacent triangles form longer, softer bending constraints.
  for(let t=0;t<idx.length;t+=3)for(let j=0;j<3;j++){
    const a=idx[t+j],b=idx[t+(j+1)%3],c=idx[t+(j+2)%3];
    const key=Math.min(a,b)*n+Math.max(a,b);
    if(edges.has(key))connect(edges.get(key),c,4.8);
    else{
      edges.set(key,c);
      const warp=Math.abs(rest.getY(a)-rest.getY(b))>Math.abs(rest.getX(a)-rest.getX(b));
      connect(a,b,warp?.28:.52);
    }
  }
  const from=Int32Array.from(A),to=Int32Array.from(B),count=A.length;
  const L=Float64Array.from(length),alpha=Float64Array.from(compliance),lambda=new Float64Array(count);
  const lift=new Float64Array(n),avg=new Float64Array(n),degree=new Uint16Array(n);
  for(let e=0;e<count;e++){degree[from[e]/3]++;degree[to[e]/3]++;}
  const hz=120, dt=1/hz;
  function step(t){
    prev.set(x);
    for(let i=0;i<size;i++)x[i]+=velocity[i]*dt;
    for(let i=1;i<size;i+=3)x[i]-=9.81*dt*dt;
    lambda.fill(0);
    for(let iter=0;iter<3;iter++){
      for(let e=0;e<count;e++){
        const a=from[e],b=to[e],dx=x[a]-x[b],dy=x[a+1]-x[b+1],dz=x[a+2]-x[b+2];
        const d=Math.sqrt(dx*dx+dy*dy+dz*dz);
        if(d<1e-9)continue;
        // Equal particle mass, compliance already divided by dt² and inverse mass.
        const dl=(L[e]-d-alpha[e]*lambda[e])/(2+alpha[e]);
        lambda[e]+=dl;
        const s=dl/d;
        x[a]+=s*dx;x[a+1]+=s*dy;x[a+2]+=s*dz;
        x[b]-=s*dx;x[b+1]-=s*dy;x[b+2]-=s*dz;
      }
      for(let i=0;i<size;i+=3){
        let d=0;
        for(let j=i;j<i+3;j++){
          const target=start[j]+(goal[j]-start[j])*t;
          x[j]+=(target-x[j])*.19;
          d+=(x[j]-target)*axis[j];
        }
        if(d<0)for(let j=i;j<i+3;j++)x[j]-=axis[j]*d;
      }
    }
    for(let i=0;i<size;i++)velocity[i]=.84*(x[i]-prev[i])/dt;
  }
  function solve(frame,gain){
    if(top)position.array.set(rest.array);
    const bones=mesh.skeleton.boneMatrices;
    for(let v=0;v<n;v++){
      const i=3*v;
      mesh.getVertexPosition(v,p).toArray(goal,i);
      const a=bind.getX(v),b=bind.getY(v),c=bind.getZ(v);
      axis[i]=axis[i+1]=axis[i+2]=0;
      for(let j=4*v;j<4*v+4;j++){
        const w=skinWeight.array[j],k=16*skinIndex.array[j];
        if(!w)continue;
        for(let l=0;l<3;l++)axis[i+l]+=w*(bones[k+l]*a+bones[k+l+4]*b+bones[k+l+8]*c);
      }
      p.fromArray(axis,i).normalize().toArray(axis,i);
    }
    if(!frame.index){x.set(goal);start.set(goal);}
    for(let s=1;s<=hz/frame.fps;s++)step(s*frame.fps/hz);
    start.set(goal);
    for(let i=0;i<size;i+=3){
      let gap=0;
      for(let j=i;j<i+3;j++)gap+=(x[j]-goal[j])*axis[j];
      lift[i/3]=.003*Math.tanh(Math.max(0,gap)/.003);
    }
    // Distribute contact response over neighbouring yarns before quantization.
    for(let pass=0;pass<3;pass++){
      avg.fill(0);
      for(let e=0;e<count;e++){
        const a=from[e]/3,b=to[e]/3;
        avg[a]+=lift[b];avg[b]+=lift[a];
      }
      for(let i=0;i<n;i++)lift[i]=.5*(lift[i]+avg[i]/(degree[i]||1));
    }
    let peak=0,total=0;
    for(let i=0;i<n;i++){
      const d=frame.weight*lift[i]*gain*seam[i];
      peak=Math.max(peak,d);
      total+=d*d;
      for(let j=3*i;j<3*i+3;j++)position.array[j]+=d*bind.array[j];
    }
    return {maxMM:peak*1000,rmsMM:Math.sqrt(total/n)*1000};
  }
  return {solve,reference:rest.array,info:{vertices:n,edges:edges.size,bends:count-edges.size,hz,iterations:3}};
}
