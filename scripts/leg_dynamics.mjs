// Sagittal inverse dynamics for an authored motion. SI throughout. The support
// reaction, segment proportions, mass and actuator properties are estimates.
import {Vector3,MathUtils} from "three";
const clamp=MathUtils.clamp;
const world=b=>b.getWorldPosition(new Vector3());
const bend=b=>2*Math.acos(Math.min(1,Math.abs(b.quaternion.w)));
const g=9.81;

// Rigid-tendon Hill-type actuator. Contractile and passive elements act in
// parallel. Positive fibre velocity denotes lengthening.
export function actuator(capacity,optimal){
  let active=0,previous;
  return (target,length,dt)=>{
    const l=length/optimal,v=clamp((length-(previous??length))/(dt*optimal),-8,8);
    const initial=previous===undefined;
    previous=length;
    const fl=Math.exp(-(((l-1)/.45)**2));
    const fv=v<0?(1+v/10)/(1-v/3):1+.42*v/(1+v);
    const passive=capacity*.6*Math.max(0,l-1.08)**2;
    const potential=capacity*fl*fv;
    const excitation=clamp((target-passive)/potential,0,1);
    if(initial)active=excitation;
    active+=(excitation-active)*(1-Math.exp(-dt/(excitation>active?.025:.055)));
    return {force:active*potential+passive,active,length:l,velocity:v};
  };
}

// Sliding rigid patella with separate pitch inertia. The trochlear track
// removes radial freedom. Extensor tension pulls proximally against the
// patellar tendon. Position is expressed relative to the femoral knee pivot.
export function patellaBody(scale){
  let arc=0,rate=0,pitch=0,spin=0;
  return (flex,tension,dt)=>{
    const radius=.041*scale;
    const distal=.59*flex-.064*Math.tanh(tension/1100)*Math.sin(flex);
    const torque=3600*(distal-arc)-108*rate;
    rate+=torque*dt;
    arc+=rate*dt;
    spin+=(2850*(.62*arc+.24*flex-pitch)-92*spin)*dt;
    pitch+=spin*dt;
    return {arc,pitch,slideMM:1000*arc*radius,position:[0,.012*scale-radius*Math.sin(arc),radius*Math.cos(arc)],
      rotation:[Math.sin(pitch/2),0,0,Math.cos(pitch/2)]};
  };
}

// Muscle forces come from the same post-IK trajectory used by the renderer.
export function legDrive(motion,side){
  const {bones,pivots}=motion;
  const knee=bones["Knee"+side];
  const scale=pivots["Hip"+side].distanceTo(pivots["Knee"+side])/.39;
  const track=patellaBody(scale);
  let previousFlex=0;
  return (frame,forces)=>{
    const flex=bend(knee);
    let patella;
    const steps=frame.steps*2;
    for(let j=1;j<=steps;j++){
      patella=track(previousFlex+(flex-previousFlex)*j/steps,forces.quads.force,1/(frame.fps*steps));
    }
    previousFlex=flex;
    return {...forces,patella};
  };
}
