import crossings from "./mesh_intersections.cjs";

// The torso and legs pass through the garment's hidden planar end caps by design.
// Test the full exposed shell against the body, including the hem boundary.
export function garmentCrossings(parts){
  return (parts.SewnPanels?check([parts.SewnPanels,parts.Leg_L,parts.Leg_R,parts.Torso]):0)+
    check([parts.Shorts,parts.Leg_L,parts.Leg_R,parts.Torso])+
    (parts.Bandeau?check([parts.Bandeau,parts.Torso]):0);
}
function check(pieces){
  const cloth=pieces[0],split=cloth.pos.length;
  const pos=new Float32Array(pieces.reduce((n,p)=>n+p.pos.length,0)),index=[];
  let offset=0;
  // Cull only triangles whose entire world-space bounds miss the garment.
  let xmin=Infinity,xmax=-Infinity,ymin=Infinity,ymax=-Infinity,zmin=Infinity,zmax=-Infinity;
  for(let i=0;i<split;i+=3){
    xmin=Math.min(xmin,cloth.pos[i]);xmax=Math.max(xmax,cloth.pos[i]);
    ymin=Math.min(ymin,cloth.pos[i+1]);ymax=Math.max(ymax,cloth.pos[i+1]);
    zmin=Math.min(zmin,cloth.pos[i+2]);zmax=Math.max(zmax,cloth.pos[i+2]);
  }
  for(const piece of pieces){
    const {pos:xyz,index:ids,rest}=piece;
    pos.set(xyz,offset);
    let bottom=Infinity,top=-Infinity;
    for(let i=1;i<rest.length;i+=3){
      bottom=Math.min(bottom,rest[i]);top=Math.max(top,rest[i]);
    }
    for(let i=0;i<ids.length;i+=3){
      const a=ids[i],b=ids[i+1],c=ids[i+2];
      const x=rest[3*a+1],y=rest[3*b+1],z=rest[3*c+1];
      if(piece.mesh?.name!=="SewnPanels"&&
        (Math.max(x,y,z)<bottom+.00001||Math.min(x,y,z)>top-.00001))continue;
      if(offset){
        const u=a*3,v=b*3,w=c*3;
        if(Math.max(xyz[u+1],xyz[v+1],xyz[w+1])<ymin||Math.min(xyz[u+1],xyz[v+1],xyz[w+1])>ymax||
           Math.max(xyz[u],xyz[v],xyz[w])<xmin||Math.min(xyz[u],xyz[v],xyz[w])>xmax||
           Math.max(xyz[u+2],xyz[v+2],xyz[w+2])<zmin||Math.min(xyz[u+2],xyz[v+2],xyz[w+2])>zmax)continue;
      }
      index.push(a+offset/3,b+offset/3,c+offset/3);
    }
    offset+=xyz.length;
  }
  return crossings({pos,index,split});
}
