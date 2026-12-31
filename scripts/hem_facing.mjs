// Turn the loose front and rear edges of each cuff toward the moving thigh.
// Work in the garment's material coordinates, before contact and strain relief.
import {MathUtils} from "three";
const ease=MathUtils.smoothstep;

export function hemFacing(motion,part,shape,lift=true){
  // The extra flare belongs to the open panels. A fitted shell has no ease
  // to take in, so leave it alone when those panels are disabled.
  const amount=MathUtils.clamp(shape.gap??0,0,1);
  const brush=MathUtils.clamp(shape.sculpt?.rim??0,-1.5,1.5);
  if(!amount||(!lift&&!brush))return ()=>{};
  // The squat starts from a loose cut. Letting it out further has much
  // less usable travel than taking it in, especially below the seat.
  const squatTurn=Math.tanh(1.5*brush)*(brush<0?.22:1);
  const roll=lift?ease(brush,.9,1.38):0;
  const {rest,mesh}=part,pos=mesh.geometry.attributes.position.array;
  let hem=Infinity,span=0;
  for(let i=1;i<rest.length;i+=3)hem=Math.min(hem,rest[i]);
  for(let i=0;i<rest.length;i+=3)if(rest[i+1]<hem+.0001)span=Math.max(span,Math.abs(rest[i]));
  const sides=[motion.bones.HipL,motion.bones.HipR].map(hip=>({hip,rim:[]}));
  const seat=[];
  const tuck=lift?MathUtils.clamp(shape.sculpt?.cornerTuck??0,0,1):0;
  const rollTip=lift?MathUtils.clamp(shape.sculpt?.rollTip??0,0,1):0;
  const facing=lift?MathUtils.clamp(shape.sculpt?.frontFacing??0,0,1):0;
  const cuffTurn=lift?MathUtils.clamp(shape.sculpt?.cuffTurn??0,0,1):0;
  const corners=[],outer=lift?MathUtils.clamp(shape.sculpt?.outerHem??0,0,1):0;
  for(let i=0;i<rest.length;i+=3){
    const x=Math.abs(rest[i])/span,y=(rest[i+1]-hem)/span,z=rest[i+2]/span;
    // A raised thigh pulls on the shared front panel even where the
    // opposite hip barely rotates. Roll only the outer front corners.
    const edge=outer*ease(x,.46,.86)*ease(z,-.04,.42)*(1-ease(y,.015,.235));
    if(cuffTurn&&rest[i]<0&&y<.33){
      const w=cuffTurn*span*ease(x,.29,.68)*ease(z,.08,.52)*(1-ease(y,.01,.33));
      if(w)corners.push({i,panel:sides[1],x:.019*w,y:.011*w,z:-.021*w});
    }
    // Roll the free front lip towards the support thigh. Distribute the
    // take-up along the grain, leaving the loaded side's clearance intact.
    if(tuck && rest[i]<0 && y<.36){
      const turn=tuck*span*ease(x,.28,.72)*ease(z,.04,.44)*(1-ease(y,0,.36));
      if(turn)corners.push({i,panel:sides[1],x:.009*turn,y:.012*turn,z:-.021*turn});
    }
    // The highest front vertex is closer to the middle of the front
    // panel than the lateral corners. Turn its lip and the hidden cap
    // together, fading out above the first few rows of the facing.
    if(facing && y<.29){
      const roll=facing*span*ease(z,.58,.8)*ease(x,.18,.46)*(1-ease(y,0,.29));
      if(roll)corners.push({i,panel:sides[rest[i]>0?0:1],x:0,y:.022*roll,z:-.032*roll});
    }
    // Ease the remaining squared-off ends into the front facing.
    // Tilt only the last strip. Taper the back of the planted cuff
    // separately and keep the inseam and the loaded leg's gap clear.
    if(rollTip&&y<.24&&x>.22){
      const w=rollTip*span*(1-ease(y,0,.24))*ease(x,.22,.5);
      const fore=ease(z,.31,.73),back=rest[i]<0?ease(-z,.26,.57):0;
      if(fore||back)corners.push({i,panel:sides[rest[i]>0?0:1],
        x:-Math.sign(rest[i])*.005*w*fore,
        y:w*(.012*fore+.017*back),
        z:w*(.022*back-.033*fore)});
    }
    if(edge)corners.push({i,panel:sides[rest[i]>0?0:1],x:-Math.sign(rest[i])*.016*span*edge,
      y:.009*span*edge,z:-.022*span*edge});
    // Share the extra support across the rear saddle, including the planted
    // side. The taper stops below the peak and clear of the free edge.
    if(lift&&brush&&y>.19&&y<.83&&z<-.21){
      const support=ease(y,.19,.51)*(1-ease(y,.51,.83))*ease(-z,.21,.53);
      seat.push({i,dz:-.038*span*support});
    }
    if(y>(roll?.96:.42)||x<.21)continue;
    // Preserve the inseam and lateral ease. Continue the field across the
    // hidden cap so the outer edge and its facing move together.
    const front=ease(z,.49,.80)*ease(x,.21,.50);
    const back=ease(-z,.17,.48)*ease(x,.26,.61);
    const side=!lift?ease(x,.94,1)*(1-ease(y,0,.35)):0;
    if(!front&&!back&&!side)continue;
    // A broad taper takes in slack below the seat. A shorter turn rounds
    // the lip without flattening the compression folds above the hem.
    const rearTurn=.087*(1-ease(y,-.17,.42))+.053*(1-ease(y,-.07,.11));
    const frontTurn=.040*(1-ease(y,-.15,.31))+.024*(1-ease(y,-.04,.083));
    const dy=span*(1-ease(y,-.13,.38))*(.030*back-.006*front);
    const dz=span*(back*rearTurn-front*frontTurn);
    const dx=-.017*side*span*Math.sign(rest[i]);
    // The lift already has a facing. Retain the ease at the lateral edge.
    const turn=lift?1+.085*brush*(1-ease(x,.59,.77)):squatTurn;
    // A deep flex needs room along the grain as the lip rolls inward.
    // Spread the take-up over the front panel to preserve the short folds.
    const draw=span*roll*(1-ease(x,.59,.80));
    const rear=draw*back*(1-ease(y,.07,.50)),fore=draw*front*(1-ease(y,.20,.96));
    const rise=.056*rear+.044*fore;
    const curl=.016*rear-.014*fore;
    sides[rest[i]>0?0:1].rim.push({i,dx:dx*turn,dy:dy*turn+rise,dz:dz*turn+curl});
  }
  return frame=>{
    let load=0;
    for(const panel of sides){
      const {hip,rim}=panel;
      const bend=2*Math.acos(Math.min(1,Math.abs(hip.quaternion.w)));
      // The deep bend has already consumed almost all of its clearance.
      // Reserve the stronger corner turn for the slack supporting panel.
      panel.ease=1-.90*ease(bend,.12,.73);
      const w=amount*frame.weight*ease(bend,.11,.90);
      load=Math.max(load,w);
      if(!w)continue;
      for(const {i,dx,dy,dz} of rim){
        if(dx)pos[i]+=w*dx;
        pos[i+1]+=w*dy;
        pos[i+2]+=w*dz;
      }
    }
    if(load)for(const {i,dz} of seat)pos[i+2]+=load*brush*dz;
    if(load)for(const {i,panel,x,y,z} of corners){
      const w=load*panel.ease;
      pos[i]+=w*x;pos[i+1]+=w*y;pos[i+2]+=w*z;
    }
  };
}
