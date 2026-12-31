import {Vector3} from "three";
import {exterior} from "./contact.mjs";

// For linear vertex trajectories a fixed separating axis is a certificate
// over the entire interval if the projected order holds at BOTH endpoints.
// Try triangle SAT axes from the midpoint. Where no certificate is found,
// bisect time, treating unresolved contact conservatively as a failure.
const vectors=n=>Array.from({length:n},()=>new Vector3());
function sweptTest(){
  const start=vectors(6),end=vectors(6),edges=vectors(6),normal=vectors(2);
  const axis=new Vector3(),levels=Array.from({length:21},()=>vectors(6));
  function ordered(p){
    const a=p[0].dot(axis),b=p[1].dot(axis),c=p[2].dot(axis);
    const d=p[3].dot(axis),e=p[4].dot(axis),f=p[5].dot(axis);
    return Math.max(a,b,c)<Math.min(d,e,f)?1:Math.max(d,e,f)<Math.min(a,b,c)?-1:0;
  }
  function separates(p,q){
    const sign=ordered(p);
    return sign&&sign===ordered(q);
  }
  function search(p,q,level,t,span){
    const mid=levels[level];
    for(let i=0;i<6;i++)mid[i].lerpVectors(p[i],q[i],.5);
    for(let i=0;i<6;i+=3){
      edges[i].subVectors(mid[i+1],mid[i]);edges[i+1].subVectors(mid[i+2],mid[i+1]);
      edges[i+2].subVectors(mid[i],mid[i+2]);
      axis.crossVectors(edges[i],edges[i+1]);
      if(separates(p,q))return null;
      normal[i/3].copy(axis);
    }
    for(let i=0;i<3;i++)for(let j=3;j<6;j++){
      axis.crossVectors(edges[i],edges[j]);
      if(separates(p,q))return null;
    }
    // Coplanar triangles need axes perpendicular to their edges in the plane.
    for(let i=0;i<6;i++){
      axis.crossVectors(edges[i],normal[i<3?0:1]);
      if(separates(p,q))return null;
    }
    if(level===20)return t;
    return search(p,mid,level+1,t,span/2)??search(mid,q,level+1,t+span/2,span/2);
  }
  return (a,b)=>{
    for(let j=0;j<6;j++){
      const face=j<3?a:b,i=face.ids[j%3]*3;
      start[j].fromArray(face.piece.before,i);end[j].fromArray(face.piece.pos,i);
    }
    return search(start,end,0,0,1);
  };
}

// Refit the hierarchy rather than rebuilding it on each animation frame.
// Maintain *two* boxes per node to reject pairs travelling together.
function hierarchy(piece){
  const ids=piece.index,xyz=piece.pos,faces=[],nodes=[];
  for(let i=0;i<ids.length;i+=3){
    const a=ids[i],b=ids[i+1],c=ids[i+2];
    const center=j=>xyz[a*3+j]+xyz[b*3+j]+xyz[c*3+j];
    faces.push({ids:[a,b,c],piece,face:i/3,x:center(0),y:center(1),z:center(2)});
  }
  if(!faces.length)throw Error("缺少连续碰撞表面");
  const box=()=>new Float64Array(6);
  function build(l,r){
    const node={left:null,right:null,tri:null,start:box(),end:box(),size:r-l};
    if(r-l===1)node.tri=faces[l];
    else{
      let x=Infinity,y=x,z=x,u=-x,v=u,w=u;
      for(let i=l;i<r;i++){
        const f=faces[i];
        x=Math.min(x,f.x);y=Math.min(y,f.y);z=Math.min(z,f.z);
        u=Math.max(u,f.x);v=Math.max(v,f.y);w=Math.max(w,f.z);
      }
      const key=u-x>v-y?(u-x>w-z?"x":"z"):(v-y>w-z?"y":"z");
      const sorted=faces.slice(l,r).sort((a,b)=>a[key]-b[key]);
      for(let i=l;i<r;i++)faces[i]=sorted[i-l];
      const m=(l+r)>>1;
      node.left=build(l,m);node.right=build(m,r);
    }
    nodes.push(node);
    return node;
  }
  const root=build(0,faces.length);
  function update(){
    for(const node of nodes){
      const p=node.start;
      node.start=node.end;node.end=p;
      if(node.tri){
        const ids=node.tri.ids,a=3*ids[0],b=3*ids[1],c=3*ids[2];
        for(let i=0;i<3;i++){
          p[i]=Math.min(xyz[a+i],xyz[b+i],xyz[c+i]);
          p[i+3]=Math.max(xyz[a+i],xyz[b+i],xyz[c+i]);
        }
      }else{
        const a=node.left.end,b=node.right.end;
        for(let i=0;i<3;i++){
          p[i]=Math.min(a[i],b[i]);p[i+3]=Math.max(a[i+3],b[i+3]);
        }
      }
    }
  }
  return {root,update};
}
function apart(a,b){
  for(let i=0;i<3;i++){
    if(a.end[i]>b.end[i+3]&&a.start[i]>b.start[i+3]||
       b.end[i]>a.end[i+3]&&b.start[i]>a.start[i+3])return true;
  }
  return false;
}
export function continuous(pieces){
  const test=sweptTest();
  const surfaces=pieces.map(({name,pos,index,cloth})=>({name,pos,index,cloth,before:pos.slice()}));
  const trees=surfaces.map(hierarchy);
  let ready=false;
  return ()=>{
    for(const tree of trees)tree.update();
    const result={self:0,body:0,first:null};
    function visit(a,b){
      if(a===b){
        if(!a.tri){visit(a.left,a.left);visit(a.right,a.right);visit(a.left,a.right);}
        return;
      }
      if(apart(a,b))return;
      if(a.size>b.size){visit(a.left,b);visit(a.right,b);return;}
      if(b.size>1){visit(a,b.left);visit(a,b.right);return;}
      const u=a.tri,v=b.tri;
      if(u.piece===v.piece&&u.ids.some(i=>v.ids.includes(i)))return;
      const t=test(u,v);
      if(t===null)return;
      result[u.piece.cloth&&v.piece.cloth?"self":"body"]++;
      if(!result.first||t<result.first.t)result.first={t,pair:[u.piece.name,v.piece.name],faces:[u.face,v.face]};
    }
    if(ready)for(let i=0;i<trees.length;i++)for(let j=i;j<trees.length;j++){
      if(surfaces[i].cloth||surfaces[j].cloth)visit(trees[i].root,trees[j].root);
    }
    for(const s of surfaces)s.before.set(s.pos);
    const row=ready?result:null;
    ready=true;
    return row;
  };
}
export function garmentSweep(parts){
  return continuous(Object.values(parts).map(p=>({name:p.mesh.name,pos:p.pos,
    index:p.exterior??exterior(p),cloth:!!p.exterior})));
}
