// Open short-leg panels. The yoke and inner seams are sewn, the lower edge
// has no position target. World-space particles travel under gravity with
// unilateral contact against the moving, fitted inner layer.
import {Vector3,Quaternion,MathUtils} from "three";
const smooth=MathUtils.smoothstep;
const vec=()=>new Vector3();
const hz=120,dt=1/hz,cols=49,rows=17;

function panel(motion,cloth,sign,low,width,ease){
  const side=sign>0?"L":"R",hip=motion.bones["Hip"+side];
  const rest=motion.rest(cloth),pos=cloth.geometry.attributes.position;
  const scale=width/.155,cx=width*.50,cz=.015*scale,height=.103*scale;
  const nodes=[],links=[],bindings=[];
  const at=(j,k)=>nodes[j*cols+k];
  const angle=2.12;
  for(let j=0;j<rows;j++)for(let k=0;k<cols;k++){
    const u=j/(rows-1),t=angle*(2*k/(cols-1)-1);
    const normal=new Vector3(sign*Math.cos(t),0,Math.sin(t));
    const radius=scale*(.079+.012*Math.sin(t)**2+.006*u);
    const center=new Vector3(sign*cx,low+height*u,cz);
    const base=center.addScaledVector(normal,radius);
    const flare=(1-u)**1.15*smooth(angle-Math.abs(t),0,.76);
    const extra=ease*scale*flare*(.018+.0026*Math.sin(8*t+u*2));
    const cut=base.clone().addScaledVector(normal,extra);
    cut.y-=ease*.014*scale*flare;
    nodes.push({base,cut,normal,flare,free:j<rows-1&&k!==0&&k!==cols-1,
      x:vec(),v:vec(),prev:vec(),surface:vec(),last:vec(),axis:vec(),shift:vec(),initial:vec()});
  }
  const join=(a,b,alpha)=>{
    if(a.free||b.free)links.push({a,b,length:a.cut.distanceTo(b.cut),alpha,lambda:0});
  };
  for(let j=0;j<rows;j++)for(let k=0;k<cols;k++){
    const a=at(j,k);
    if(j)join(a,at(j-1,k),.025);
    if(k)join(a,at(j,k-1),.035);
    if(j&&k){join(a,at(j-1,k-1),.38);join(at(j,k-1),at(j-1,k),.38);}
    if(j>=2)join(a,at(j-2,k),.87);
    if(k>=2)join(a,at(j,k-2),.93);
    if(k>=8)join(a,at(j,k-8),1.8);
  }
  // Bind the render mesh in material coordinates. Fade continuously into the
  // saddle and the cap interior where opposite inseams must stay separate.
  for(let i=0;i<rest.count;i++){
    const x=sign*rest.getX(i),dy=(rest.getY(i)-low)/height,z=rest.getZ(i)-cz;
    if(x<.014||dy>=1)continue;
    const t=Math.atan2(z,x-cx);
    if(Math.abs(t)>=angle)continue;
    const u=(t/angle+1)*.5*(cols-1),v=dy*(rows-1);
    const j=Math.floor(v),k=Math.floor(u);
    const fade=smooth(angle-Math.abs(t),0,.72)*smooth(x,.014,.064)*
      smooth(Math.hypot(x-cx,z)/scale,.015,.079)*(1-smooth(dy,.69,1));
    bindings.push({i,fade,j,k,u:u-k,v:v-j});
  }
  const q=new Quaternion(),inv=new Quaternion(),origin=vec(),pivot=motion.pivots["Hip"+side];
  const d=vec(),target=vec();
  function integrate(t){
    for(const n of nodes){
      n.prev.copy(n.x);
      n.v.y-=dt*9.81;
      n.x.addScaledVector(n.v,dt);
      if(!n.free)n.x.lerpVectors(n.last,n.surface,t);
    }
    for(const l of links)l.lambda=0;
    for(let pass=0;pass<6;pass++){
      for(let h=0;h<links.length;h++){
        const l=links[pass%2?h:links.length-1-h],{a,b}=l;
        const len=d.subVectors(a.x,b.x).length();
        if(len<1e-8)continue;
        const dl=(l.length-len-l.alpha*l.lambda)/(Number(a.free)+Number(b.free)+l.alpha);
        l.lambda+=dl;
        if(a.free)a.x.addScaledVector(d,dl/len);
        if(b.free)b.x.addScaledVector(d,-dl/len);
      }
      for(const n of nodes)if(n.free){
        target.lerpVectors(n.last,n.surface,t);
        const depth=d.subVectors(n.x,target).dot(n.axis);
        if(depth<0)n.x.addScaledVector(n.axis,-depth);
      }
    }
    for(const n of nodes)n.v.subVectors(n.x,n.prev).multiplyScalar(.952/dt);
  }
  const filtered=nodes.map(vec);
  function solve(frame){
    hip.getWorldQuaternion(q);hip.getWorldPosition(origin);inv.copy(q).invert();
    for(const n of nodes){
      n.axis.copy(n.normal).applyQuaternion(q);
      n.surface.copy(n.base).sub(pivot).applyQuaternion(q).add(origin);
      if(!frame.index){
        n.last.copy(n.surface);
        n.x.copy(n.cut).sub(pivot).applyQuaternion(q).add(origin);
      }
    }
    if(!frame.index)for(let i=0;i<45;i++)integrate(1);
    for(let j=1;j<=hz/frame.fps;j++)integrate(j*frame.fps/hz);
    let drop=0,travel=0;
    for(const [index,n] of nodes.entries()){
      n.last.copy(n.surface);
      n.shift.subVectors(n.x,n.surface).applyQuaternion(inv);
      // A shaped hem facing preserves some radial ease. Limit slip relative
      // to the sewn material coordinate before mapping back to the thin shell.
      const radial=n.shift.dot(n.normal);
      n.shift.addScaledVector(n.normal,-radial);
      n.shift.x*=.45;n.shift.z*=.45;
      n.shift.y=.016*Math.tanh(n.shift.y/.022);
      n.shift.addScaledVector(n.normal,.011*ease*scale*n.flare+.55*radial);
      if(!frame.index)n.initial.copy(n.shift);
      // Crossfade at the two quiet ends of the loop only.
      // A rear reinforcement carries the excess strain below the seat.
      const patch=smooth(-n.normal.z,.16,.79);
      n.shift.lerp(n.initial,1-frame.weight*(1-.83*patch));
      // Rear cloth rides up as the hip flexes. Shorten the loaded back
      // line, keeping the two seam endpoints stationary.
      const bend=1-hip.quaternion.w**2;
      n.shift.y+=.009*scale*n.flare*patch*smooth(bend,.04,.19)*frame.weight;
      if(index<cols){
        drop+=-n.shift.y*1000/cols;
        travel=Math.max(travel,n.shift.distanceTo(n.initial)*1000);
      }
    }
    // Spatial anti-aliasing when transferring this layer onto fine quads.
    for(let pass=0;pass<5;pass++){
      for(let j=0;j<rows;j++)for(let k=0;k<cols;k++){
        const n=at(j,k),s=filtered[j*cols+k].copy(n.shift);
        if(n.free){
          s.multiplyScalar(4).add(at(j,k-1).shift).add(at(j,k+1).shift)
            .add(at(Math.max(j-1,0),k).shift).add(at(j+1,k).shift).multiplyScalar(.125);
        }
      }
      nodes.forEach((n,i)=>n.shift.copy(filtered[i]));
    }
    for(const {i,fade,j,k,u,v} of bindings){
      const s=d.lerpVectors(at(j,k).shift,at(j,k+1).shift,u);
      s.lerp(target.lerpVectors(at(j+1,k).shift,at(j+1,k+1).shift,u),v);
      pos.setXYZ(i,pos.getX(i)+fade*s.x,pos.getY(i)+fade*s.y,pos.getZ(i)+fade*s.z);
    }
    return {dropMM:drop,travelMM:travel};
  }
  return {solve,count:nodes.length,free:nodes.filter(n=>n.free).length};
}

export function drape(motion,cloth,ease){
  const rest=motion.rest(cloth);
  let low=Infinity,width=0;
  for(let i=0;i<rest.count;i++)low=Math.min(low,rest.getY(i));
  for(let i=0;i<rest.count;i++)if(rest.getY(i)<low+.001)width=Math.max(width,Math.abs(rest.getX(i)));
  const panels=[1,-1].map(sign=>panel(motion,cloth,sign,low,width,ease));
  return {solve:frame=>panels.map(panel=>panel.solve(frame)),
    info:{nodes:2*panels[0].count,free:2*panels[0].free,hz}};
}
