// Pattern coordinates are metres. Each 2D node has a corresponding initial
// 3D placement. Outline-only patterns are triangulated, refined on shared
// edges, and stitched along the user-selected edge pairs.
import {ShapeUtils,Vector2,Vector3,Quaternion} from "three";
const vec=()=>new Vector3();
const fail=msg=>{throw Error("裁片 · "+msg);};
const tuple=(v,d)=>Array.isArray(v)&&v.length===d&&v.every(t=>Number.isFinite(t)&&Math.abs(t)<=3);
export function stitch(spec){
  if(!Array.isArray(spec?.pieces)||!spec.pieces.length||spec.pieces.length>32)fail("需要 1 至 32 片");
  const nodes=[],faces=[],seams=[],cuts=[],unique=new Set();
  const steps=spec.subdivide??0;
  if(!Number.isInteger(steps)||steps<0||steps>5)fail("细分应为 0 至 5");
  for(const {uv,xyz,triangles,pins=[]} of spec.pieces){
    if(!Array.isArray(uv)||uv.length<3||uv.length>4096||!Array.isArray(xyz)||xyz.length!==uv.length||
      !uv.every(p=>tuple(p,2))||!xyz.every(p=>tuple(p,3)))fail("平面与空间顶点需一一对应，单位米");
    const base=nodes.length,valid=i=>Number.isInteger(i)&&i>=0&&i<uv.length;
    if(!Array.isArray(pins)||!pins.every(valid))fail("固定点索引无效");
    const ids=uv.map((p,i)=>{
      nodes.push({uv:new Vector2(...p),rest:new Vector3(...xyz[i]),pinned:pins.includes(i)});
      return base+i;
    });
    cuts.push(ids);
    const tris=triangles??ShapeUtils.triangulateShape(uv.map(p=>new Vector2(...p)),[]);
    if(!Array.isArray(tris)||!tris.length||tris.length>8192||(!triangles&&tris.length!==uv.length-2))fail("无法三角化，请检查轮廓");
    for(const tri of tris){
      if(!Array.isArray(tri)||tri.length!==3||!tri.every(valid))fail("三角面索引无效");
      faces.push(tri.map(i=>base+i));
    }
  }
  if(faces.length*4**steps>16000||nodes.length>10000)fail("细分后网格过大");
  if(spec.seams!=null&&(!Array.isArray(spec.seams)||spec.seams.length>4096))fail("接缝列表无效");
  for(const seam of spec.seams??[]){
    if(!Array.isArray(seam)||seam.length!==2)fail("接缝应为两条边");
    const ends=seam.map(line=>{
      if(!Array.isArray(line)||line.length!==3||!line.every(Number.isInteger))fail("接缝格式无效");
      const [p,i,j]=line;
      const a=cuts[p]?.[i],b=cuts[p]?.[j];
      if(a==null||b==null||a===b)fail("缝合索引无效");
      return [a,b];
    });
    seams.push(ends);
  }
  const key=(a,b)=>Math.min(a,b)*65536+Math.max(a,b);
  for(let pass=0;pass<steps;pass++){
    const mid=new Map();
    const split=(a,b)=>{
      const k=key(a,b);
      if(mid.has(k))return mid.get(k);
      const i=nodes.length,x=nodes[a],y=nodes[b];
      nodes.push({uv:x.uv.clone().lerp(y.uv,.5),rest:x.rest.clone().lerp(y.rest,.5),pinned:x.pinned&&y.pinned});
      mid.set(k,i);return i;
    };
    for(const [a,b,c] of faces.splice(0)){
      const u=split(a,b),v=split(b,c),w=split(c,a);
      faces.push([a,u,w],[u,b,v],[w,v,c],[u,v,w]);
    }
    for(const [[a,b],[c,d]] of seams.splice(0)){
      const u=mid.get(key(a,b)),v=mid.get(key(c,d));
      if(u==null||v==null)fail("接缝不是裁片边");
      seams.push([[a,u],[c,v]],[[u,b],[v,d]]);
    }
  }
  const links=[],neighbours=new Map(),index=[];
  const link=(a,b,length,alpha,seam=false)=>links.push({a:nodes[a],b:nodes[b],length,alpha,seam,lambda:0});
  for(const face of faces){
    const [a,b,c]=face.map(i=>nodes[i].uv);
    if(Math.abs((b.x-a.x)*(c.y-a.y)-(c.x-a.x)*(b.y-a.y))<1e-10)fail("存在退化三角面");
    index.push(...face);
    for(let j=0;j<3;j++){
      const a=face[j],b=face[(j+1)%3],c=face[(j+2)%3],k=key(a,b);
      if(neighbours.has(k)){
        const other=neighbours.get(k);
        if(other===-1)fail("存在非流形接缝");
        link(c,other,nodes[c].uv.distanceTo(nodes[other].uv),4);
        neighbours.set(k,-1);
      }else{
        link(a,b,nodes[a].uv.distanceTo(nodes[b].uv),.075);
        neighbours.set(k,c);
      }
    }
  }
  for(const [[a,b],[c,d]] of seams){
    if(!(neighbours.get(key(a,b))>=0&&neighbours.get(key(c,d))>=0))fail("未找到缝合边");
    for(const [i,j] of [[a,c],[b,d]])if(!unique.has(key(i,j))){
      unique.add(key(i,j));link(i,j,0,.002,true);
    }
  }
  const adjacent=new Map(nodes.map(n=>[n,[]]));
  for(const {a,b,length} of links){
    if(length>.16||a.rest.distanceTo(b.rest)>.16)fail("网格过粗或片间距离过大，请增加细分或调整摆放");
    adjacent.get(a).push(b);adjacent.get(b).push(a);
  }
  const queue=nodes.filter(n=>n.pinned),connected=new Set(queue);
  for(const node of queue)for(const n of adjacent.get(node))if(!connected.has(n)){
    connected.add(n);queue.push(n);
  }
  if(connected.size!==nodes.length)fail("每组相连裁片都需要固定点");
  for(const n of nodes)Object.assign(n,{p:n.rest.clone(),prev:vec(),v:vec(),target:n.rest.clone(),last:n.rest.clone()});
  return {nodes,links,index,stitches:unique.size};
}

export function simulate(cut,motion,bone,guide){
  const joint=motion.bones[bone],pivot=motion.pivots[bone];
  if(!joint?.isBone)fail("无法定位绑定骨骼");
  const q=new Quaternion(),inverse=q.clone(),base=vec(),d=vec(),g=vec(),dt=1/120;
  const {nodes,links}=cut;
  function step(f){
    for(const n of nodes){
      n.prev.copy(n.p);
      if(n.pinned)n.p.lerpVectors(n.last,n.target,f);
      else{n.v.y-=dt*9.81;n.p.addScaledVector(n.v,dt);}
    }
    for(const l of links)l.lambda=0;
    for(let it=0;it<5;it++){
      for(const l of links){
        const {a,b,length,alpha}=l;
        const len=d.subVectors(a.p,b.p).length();
        if(len<1e-9)continue;
        const dl=(length-len-alpha*l.lambda)/(Number(!a.pinned)+Number(!b.pinned)+alpha);
        l.lambda+=dl;
        if(!a.pinned)a.p.addScaledVector(d,dl/len);
        if(!b.pinned)b.p.addScaledVector(d,-dl/len);
      }
      if(guide)for(const n of nodes)if(!n.pinned){
        g.lerpVectors(n.last,n.target,f);
        const depth=d.subVectors(n.p,g).dot(n.axis);
        if(depth<0)n.p.addScaledVector(n.axis,-depth);
      }
    }
    for(const n of nodes)n.v.subVectors(n.p,n.prev).multiplyScalar(.88/dt);
  }
  return frame=>{
    joint.getWorldPosition(base);joint.getWorldQuaternion(q);inverse.copy(q).invert();
    for(const n of nodes){
      n.target.copy(n.rest).sub(pivot).applyQuaternion(q).add(base);
      if(guide)n.axis.copy(n.dir).applyQuaternion(q);
      if(!frame.index){n.p.copy(n.target);n.last.copy(n.target);}
    }
    if(!frame.index)for(let j=0;j<30;j++)step(1);
    for(let i=1;i<=120/frame.fps;i++)step(i*frame.fps/120);
    for(const n of nodes){
      n.last.copy(n.target);
      if(!frame.index){n.first=n.p.clone();n.local=vec();}
      n.local.copy(n.p).lerp(n.first,1-frame.weight).sub(base).applyQuaternion(inverse).add(pivot);
    }
    return nodes;
  };
}

// The solver keeps both material coordinates at a stitch. Weld their
// output once, before quantization, so the two sides cannot round apart.
export function sewOutput(cut){
  const roots=new Map(cut.nodes.map(n=>[n,n]));
  function root(n){
    while(roots.get(n)!==n){
      roots.set(n,roots.get(roots.get(n)));n=roots.get(n);
    }
    return n;
  }
  for(const link of cut.links)if(link.seam){
    const a=root(link.a),b=root(link.b);
    if(a.pinned&&b.pinned&&a.rest.distanceTo(b.rest)>.0001)fail("固定的缝合点未对齐");
    if(b.pinned)roots.set(a,b);else roots.set(b,a);
  }
  const nodes=cut.nodes.filter(n=>root(n)===n),ids=new Map(nodes.map((n,i)=>[n,i]));
  const index=cut.index.map(i=>ids.get(root(cut.nodes[i])));
  for(let i=0;i<index.length;i+=3)if(new Set(index.slice(i,i+3)).size!==3)fail("接缝导致面坍缩");
  return {nodes,index};
}
