// Use the real triangle incidence, excluding only the triangulation diagonal
// from the quad spacing statistics. Count holes against the complete mesh.
export function kneeTopology(mesh,rest,knee){
  const {index,attributes:{skinIndex,skinWeight}}=mesh.geometry;
  const sides=new Map(),nodes=new Set(),faces=[],quads=new Set(),seen=new Set();
  const key=(a,b)=>Math.min(a,b)*rest.count+Math.max(a,b);
  const inside=i=>Math.abs(rest.getY(i)-knee.y)<=.080 && rest.getZ(i)<knee.z;
  const xyz=i=>[rest.getX(i),rest.getY(i),rest.getZ(i)];
  const measure=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
  let duplicates=0,degenerate=0,badWeights=0;
  for(let j=0;j<index.count;j+=3){
    const f=[index.getX(j),index.getX(j+1),index.getX(j+2)];
    if(!f.some(inside))continue;
    const id=f.slice().sort((a,b)=>a-b).join('/');
    if(seen.has(id))duplicates++;
    seen.add(id);
    const [a,b,c]=f.map(xyz),ab=b.map((x,i)=>x-a[i]),ac=c.map((x,i)=>x-a[i]);
    if(Math.hypot(...[0,1,2].map((n,i)=>ab[i]*ac[(i+1)%3]-ab[(i+1)%3]*ac[i]))<1e-10)degenerate++;
    faces.push(f);
    for(let i=0;i<3;i++){
      const u=f[i],v=f[(i+1)%3];
      if(inside(u))nodes.add(u);
      if(!inside(u)&&!inside(v))continue;
      const edge=key(u,v);
      if(!sides.has(edge))sides.set(edge,{u,v,count:0,balance:0});
      const s=sides.get(edge);
      s.count++;s.balance+=u<v?1:-1;
      if(i!==(j%6?0:2)&&inside(u)&&inside(v))quads.add(edge);
    }
  }
  const edges=[...sides.values()],links=[...quads].map(id=>sides.get(id));
  const summary=values=>{
    const a=values.sort((a,b)=>a-b);
    return [0,.05,.5,.95,1].map(t=>+a[Math.floor((a.length-1)*t)].toFixed(4));
  };
  if(!links.length)throw Error("膝窝缺少可测网格");
  const weights=new Map();
  for(const i of nodes){
    const row=new Map();let total=0;
    for(let n=0;n<4;n++){
      const w=skinWeight.getComponent(i,n),id=skinIndex.getComponent(i,n);
      total+=w;
      if(w<0||!Number.isFinite(w)||!mesh.skeleton.bones[id])badWeights++;
      row.set(id,(row.get(id)??0)+w);
    }
    if(Math.abs(total-1)>.0001)badWeights++;
    weights.set(i,row);
  }
  const length=({u,v})=>measure(xyz(u),xyz(v));
  const audit={vertices:nodes.size,triangles:faces.length,quadEdges:links.length,duplicates,degenerate,badWeights,
    boundary:edges.filter(e=>e.count===1).length,nonManifold:edges.filter(e=>e.count>2).length,
    inconsistent:edges.filter(e=>e.count===2&&e.balance).length,
    spacingMM:summary(links.map(l=>1000*length(l))),
    weightStep:summary(links.map(({u,v})=>[...weights.get(u)].reduce((s,[id,w])=>s+Math.max(0,w-(weights.get(v).get(id)??0)),0)))};
  audit.pass=!['duplicates','degenerate','badWeights','boundary','nonManifold','inconsistent'].some(k=>audit[k]);
  const sample=at=>{
    const p=new Map([...nodes].map(i=>[i,at(i)]));
    return summary(links.map(l=>measure(p.get(l.u),p.get(l.v))/length(l)));
  };
  return {audit,sample};
}
