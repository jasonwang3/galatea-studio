// Blend the two normal fields at a skin contact. Use only original normals
// so that traversal order cannot affect the result. Positions are in metres.
function blendContact(a, b, radius, include) {
  const vertices = [], edits = [];
  for (const part of [a,b]) {
    for (let i=0; i<part.pos.length; i+=3) {
      const x=part.pos[i], y=part.pos[i+1], z=part.pos[i+2];
      if (include(x,y,z)) vertices.push({part,i,x,y,z});
    }
  }
  for (const {part,i,x,y,z} of vertices) {
    const original = part.n;
    let nx=0, ny=0, nz=0, closest=1;
    for (const v of vertices) {
      const d=((v.x-x)**2+(v.y-y)**2+(v.z-z)**2)/radius**2;
      if (d>=1) continue;
      const normal=v.part.n, j=v.i;
      const dot=normal[j]*original[i]+normal[j+1]*original[i+1]+normal[j+2]*original[i+2];
      // Exclude opposing surfaces such as the inside of the axilla.
      if (dot<-.55) continue;
      if (part!==v.part) closest=Math.min(closest,d);
      const w=(1-d)**2;
      nx+=normal[j]*w;
      ny+=normal[j+1]*w;
      nz+=normal[j+2]*w;
    }
    if (closest===1) continue;
    const blend=1-closest*closest*(3-2*closest);
    const length=Math.hypot(nx,ny,nz)||1;
    const n=[nx,ny,nz].map((v,j)=>blend*v/length+(1-blend)*original[i+j]);
    const mag=Math.hypot(...n);
    if (mag>.001) edits.push([part,i,n.map(v=>v/mag)]);
  }
  for (const [part,i,n] of edits) part.n.set(n,i);
}

function topOf(part) {
  let top=-Infinity;
  for (let i=1;i<part.pos.length;i+=3) top=Math.max(top,part.pos[i]);
  return top;
}

module.exports = (parts, shoulder, thenar, detailed=false, neckJoin=1) => {
  const byName=new Map(parts.map(p=>[p.name,p]));
  if(detailed && neckJoin>1){
    const head=byName.get('Face'), body=byName.get('Torso');
    if(head && body && !head.fused){
      let chin=Infinity;
      for(let i=1;i<head.pos.length;i+=3)chin=Math.min(chin,head.pos[i]);
      const h=topOf(head)-chin;
      // Smooth only the contact band under the skull. Exclude the front
      // chin, ear helix and lower neck. Both parts keep their own UVs.
      blendContact(head,body,h*(.047+.21*(neckJoin-1)),(x,y,z)=>
        y>chin-.035*h && y<chin+.30*h && Math.abs(x)<.28*h && z<.235*h);
    }
  }
  for (const side of ['L','R']) {
    const arm=byName.get('Arm_'+side), thumb=byName.get('Finger_'+side+'0');
    const torso=byName.get('Torso');
    if (!arm || !torso) continue;
    const top=topOf(arm);
    if(!arm.fused) blendContact(arm, torso, .043*shoulder, (x,y)=>
      y>top-.155 && y<top+.06 && x*(side==='L'?1:-1)>.02);
    if(detailed) {
      const leg=byName.get('Leg_'+side);
      for(let digit=0;digit<5;digit++) {
        const finger=byName.get('Finger_'+side+digit), toe=byName.get('Toe_'+side+digit);
        if(finger && !finger.fused && digit) {
          const root=topOf(finger);
          blendContact(arm,finger,.009,(_,y)=>y>root-.035 && y<root+.014);
        }
        if(leg && toe && !toe.fused) {
          const joint=topOf(toe);
          blendContact(leg,toe,.009,(_,y)=>y<joint+.014);
        }
      }
    }
    if (!thumb || thumb.fused) continue;
    const base=topOf(thumb);
    blendContact(arm, thumb, .018*thenar, (_,y)=>y>base-.08 && y<base+.032);
  }
};
