const test = require('node:test');
const assert = require('node:assert/strict');
const project = require('../scripts/portrait_uv.cjs');
const trace = require('../scripts/temple_trace.cjs');
const info = {center:[.25, .04], unit:[.43,.8], eye:[.18,.63,.15,.15]};
const vertices = new Float32Array([-.18,.37,.413, .18,.37,.413, 0,.15,.45, .20,.37,-.2]);
const rest = new Float32Array([.17,.54, .33,.54, .25,.72, .20,.5]);
const render = (angle, out = rest.slice(), name = "Face") => {
  project(name,vertices,rest,out,1,1,angle,info);
  return out;
};
test('portrait correction preserves the front, posterior, lips and untouched meshes',()=>{
  assert.deepEqual(render(0),rest);
  assert.deepEqual(render(150),rest);
  assert.deepEqual(render(90,rest.slice(), 'Ear_L'),rest);
  assert.deepEqual(render(90).slice(4),rest.slice(4));
  assert.notDeepEqual(render(40),rest);
  assert.deepEqual(render(0,render(40)),rest);
});
test('the same eye coordinates apply across the cornea and both lid margins',()=>{
  for (let angle=1; angle<121; angle++){
    const left = render(angle), right = render(-angle);
    assert.ok(Math.abs(left[0]+right[2]-.5)<1e-6);
    assert.equal(left[1],right[3]);
    assert.ok(left.every(v=>v>=0&&v<=1));
    for (const name of ['FaceSill_L','FaceRim_R','Eye_L'])
      assert.deepEqual(render(angle,rest.slice(),name),left);
  }
});
test('rotation always uses immutable rest UVs and reverses without accumulating drift',()=>{
  const out = render(-80);
  const original = rest.slice();
  for(let i=-180;i<=180;i+=.75) render(i,out);
  assert.deepEqual(out,original);
  assert.deepEqual(rest,original);
  assert.equal(project('Face',vertices,rest,out,1,1,40,null),false);
});
test('temple trace distinguishes a separate fleck, a connected tip and an occlusion',()=>{
  const run=(bridge,occluded)=>{
    const t=trace(8,5,40,info.eye);
    const ink=(i,z)=>t.sample(i,'Face',-.33,.62,z,55);
    ink(7,.15); // Last pixel of row zero must not touch the start of row one.
    ink(8,.26);
    ink(10,.15); ink(11,.14);
    if(bridge) ink(17,.21); // Eight-connected to the projected lid.
    if(occluded) t.sample(8,'Ear_R',-.35,.63,.02,240);
    return t.finish();
  };
  assert.deepEqual(run(false,false),{angle:40,visible:3,ink:3,anchor:1,detached:3,largest:2});
  assert.equal(run(true,false).detached,1);
  assert.equal(run(true,true).detached,null);
  assert.equal(trace(1,1,90,info.eye).finish().detached,null);
});
test('a turning temple never falls back onto the tip of the near lash',()=>{
  // Samples from the orbital fade, ordered from eye to ear. Both the
  // camera tangent and the rest coordinate are in units of head height.
  const ring = [[.312,.219,.297],[.326,.186,.306],[.334,.161,.313],
                [.340,.144,.317],[.350,.111,.327]];
  const pos = new Float32Array([-1,1].flatMap(s=>ring.flatMap(([x,z])=>[s*x,.384,z])));
  const atlas = new Float32Array([-1,1].flatMap(s=>ring.flatMap(([,,x])=>[.25+s*x*.43,.51])));
  const turn = (angle, extra, name="Face")=>{
    const out = atlas.slice();
    project(name,pos,atlas,out,1,1,angle,{...info,...extra});
    return out;
  };
  const fix={temple:[.349,.348]};
  for (const yaw of [-120,0,120,180]) assert.deepEqual(turn(yaw,fix),atlas);
  for (const yaw of [40,47,68,83,90]) for(const sign of [-1,1]){
    const angle=sign*yaw, before=turn(angle,{}), after=turn(angle,fix);
    const margin=(a,j)=>sign*(.25-a[j])/.43;
    const near=sign>0?0:ring.length*2;
    assert.ok(margin(before,near+4)<.324);
    for(let j=0;j<after.length;j+=2){
      assert.equal(before[j+1],after[j+1]);
      if (j>=near && j<near+ring.length*2) assert.ok(margin(after,j)>.33);
      else assert.equal(after[j],before[j]);
    }
    for(const part of ['Eye_L','FaceRim_R','FaceSill_R'])
      assert.deepEqual(turn(angle,fix,part),before);
    assert.deepEqual(turn(angle,{temple:sign>0?[null,.348]:[.349,null]}),before);
    for(const extra of [{profileChart:[1]},{fringe:Array(257).fill(.5)}])
      assert.deepEqual(turn(angle,{...fix,...extra}),turn(angle,extra));
  }
});
test('a shared camera ray through lid and globe samples the same side pigment',()=>{
  const r=83*Math.PI/180;
  const z=.404;
  const p=new Float32Array([.15,.37,z, .18,.37,z+.03/Math.tan(r)]);
  const out=new Float32Array(4);
  project('Eye_L',p,new Float32Array([.31,.54,.33,.54]),out,1,1,-83,info);
  assert.ok(Math.abs(out[0]-out[2]) < .001);
  assert.ok(Math.abs(out[1]-out[3]) < .001);
});
test('side ink edits keep the original front and clay coordinates',()=>{
  const p=new Float32Array([-.18,.37,.41,-.22,.32,.35]);
  const source=new Float32Array([.17,.54,.15,.58]);
  const uv=(angle,adjustment)=>{
    const out=source.slice();
    project('Face',p,source,out,1,1,angle,{...info,...adjustment});
    return out;
  };
  const original=p.slice();
  assert.deepEqual(uv(0,{irisScale:1.1,lowerArc:.9}),source);
  assert.notEqual(uv(90,{irisScale:1.1})[0],uv(90)[0]);
  assert.notEqual(uv(90,{lowerArc:.9})[3],uv(90)[3]);
  assert.deepEqual(p,original);
});

test('measured profile pigment follows the cap without moving frontal landmarks',()=>{
  const calibrated = {...info,coreDepth:.38,coreSpan:.028};
  const pos = new Float32Array([-.17,.397,.37, -.17,.397,.36, -.17,.397,.35]);
  const uv = new Float32Array([.14,.46,.14,.46,.14,.46]);
  const run = (angle, config) => {
    const out = uv.slice();
    project('Eye_R',pos,uv,out,1,1,angle,config);
    return out;
  };
  assert.deepEqual(run(0,calibrated),uv);
  const side = run(90,calibrated);
  assert.ok(side[0]>side[2] && side[2]>side[4]);
  assert.notDeepEqual(side,run(90,{...calibrated,irisScale:1.1}));
  assert.notDeepEqual(side,run(90,{...calibrated,coreDepth:.39}));
});

test('calibrated fringe never changes the rest pose or mirrored profile',()=>{
  const lut = Array.from({length:257},(_,i)=>i/256-.46*i/256*(1-i/256));
  const cfg={...info,coreDepth:.376,coreSpan:.0273,fringe:lut};
  const p=new Float32Array([-.28,.38,.26,.28,.38,.26, -.26,.55,.30,.26,.55,.30]);
  const src=new Float32Array([.12,.5,.38,.5,.12,.4,.38,.4]);
  const draw=(angle)=>{
    const out=src.slice();
    project('Face',p,src,out,1,1,angle,cfg);
    return out;
  };
  assert.deepEqual(draw(0),src);
  for (let i=1;i<121;i++){
    const a=draw(i),b=draw(-i);
    for (const j of [0,4]){
      assert.ok(Math.abs(a[j]+b[j+2]-.5)<1e-6);
      assert.equal(a[j+1],b[j+3]);
    }
  }
});

test('camera tangent anchors side pigment without changing a saved revision or the far eye',()=>{
  const cfg={...info,coreDepth:.38,coreSpan:.027,irisScale:1,axisShift:.012,revision:3};
  const u=.14, x=-.17, y=.62, z=.36;
  for (const yaw of [0,40,47,59,-83,120]) assert.equal(project.limbus(u,x,y,z,yaw,cfg),u);
  assert.equal(project.limbus(u,x,y,z,90,{...cfg,revision:2}),u);
  const a=83*Math.PI/180, step=.04;
  const v=project.limbus(u,x,y,z,83,cfg);
  assert.notEqual(v,u);
  assert.ok(Math.abs(v-project.limbus(u,x-step*Math.sin(a),y,z+step*Math.cos(a),83,cfg))<1e-7);
});

test('visible corneal samples stay ordered across the pupil',()=>{
  const cfg={...info,coreDepth:.38,coreSpan:.027,irisScale:1,axisShift:.012,revision:3};
  for(const angle of [83,87,90]){
    for(const y of [.61,.63,.65]){
      const values=Array.from({length:100},(_,i)=>project.limbus(.16,-.18,y,.38-.027*i/100,angle,cfg));
      assert.ok(values.every((x,i)=>!i||x<values[i-1]));
    }
  }
});

test('lower lid registration stays within the visible side eye',()=>{
  const cfg={...info,revision:3,coreDepth:.38,coreSpan:.027,irisScale:1,axisShift:.012,arcFit:true};
  const at=(yaw,y,z,c=cfg)=>project.lowerLid(.5,-.18,y,z,yaw,c);
  assert.equal(at(47,.7,.335),.5);
  assert.equal(at(-83,.7,.335),.5);
  assert.equal(at(90,.7,.335,{...cfg,arcFit:false}),.5);
  assert.equal(at(90,.7,.38),.5);
  assert.equal(at(90,.58,.335),.5);
  assert.ok(at(90,.7,.335)<.5);
});

test('profile albedo stays on the visible side and out of the cheeks',()=>{
  const c={...info,profileChart:[.78,.04,.35,.70,.16,.398]};
  assert.equal(project.profileSample(c,.14,.59,.30,90),null);
  assert.equal(project.profileSample(c,-.14,.59,.30,40),null);
  assert.equal(project.profileSample(c,-.14,.78,.30,90),null);
  assert.equal(project.profileSample(info,-.14,.59,.30,90),null);
  const sample=project.profileSample(c,-.14,.59,.30,90);
  assert.equal(sample[2],1);
  assert.ok(Math.abs(sample[0]-.885)<1e-6);
  assert.deepEqual(project.profileSample(c,.14,.59,.30,-90),sample);
  assert.ok(project.profileSample(c,-.14,.59,.30,68)[2]<1);
});

test('jaw light respects the front, back, and contralateral turn',()=>{
  const p=new Float32Array([.04,.12,.24, .03,.08,.24, .03,.45,.24]);
  const out=new Float32Array(6);
  const jaw=[[0,.58,.91],[0,.5,.786]];
  const run=(angle, pos=p)=>{project.jawLight(pos,1,1,angle,jaw,out); return Array.from(out)};
  assert.deepEqual(run(90),[1,1,0,1,0,0]);
  assert.deepEqual(run(40),run(-40,p.map((x,i)=>i%3?x:-x)));
  assert.deepEqual(run(0),Array(6).fill(0));
  assert.deepEqual(run(150),Array(6).fill(0));
});

test('lip chart is local and does not wrap around to the front or alter the eye',()=>{
  const map={...info,profileChart:[.79,.04,.35,.7,.15,.4],lipChart:[.025,.016]};
  for(const angle of [0,40,47,115,180])assert.equal(project.profileSample(map,-.1,.85,.39,angle),null);
  for(const angle of [83,90,-90]){
    const [u,v,weight]=project.profileSample(map,-.1,.85,.39,angle);
    assert.ok(Math.abs(u-(.79+.35*.415))<1e-6 && Math.abs(v-(.04+.7*.866))<1e-6);
    assert.equal(weight,1);
    assert.equal(project.profileSample(map,-.1,.785,.39,angle),null);
  }
});
