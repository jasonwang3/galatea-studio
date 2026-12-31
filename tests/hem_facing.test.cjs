const {test}=require("node:test");
const assert=require("node:assert/strict");

function cuff(){
  const left=[
    [.072,0,.105], [.072,0,-.067], [.072,.018,.105], [.072,.018,-.067],
    [.13,0,.016], [.014,0,.08], [.072,.065,-.07],
  ];
  const rest=Float32Array.from([...left,...left.map(([x,y,z])=>[-x,y,z])].flat());
  const position={array:rest.slice()};
  const part={rest,mesh:{geometry:{attributes:{position}}}};
  const bones={HipL:{quaternion:{w:Math.cos(.45)}},HipR:{quaternion:{w:1}}};
  return {part,bones,positions:position.array,side:left.length*3};
}

test("the flexing cuff turns in while the side, saddle, seat and support leg stay fixed",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff(),original=part.rest.slice();
  const solve=hemFacing({bones},part,{gap:1});
  solve({weight:0});
  assert.deepEqual(v,original);
  solve({weight:1});
  assert.deepEqual(part.rest,original);
  const front=original[2]-v[2],rear=v[5]-original[5];
  assert.ok(front>.004&&front<.007);
  assert.ok(rear>.009&&rear<.015);
  assert.ok(v[4]>original[4]);
  assert.ok(original[8]-v[8]>0&&original[8]-v[8]<front);
  assert.ok(v[11]-original[11]>0&&v[11]-original[11]<rear);
  assert.deepEqual(v.slice(12),original.slice(12));
  // Match a bilateral bend with equivalent quaternion signs.
  v.set(original);
  bones.HipR.quaternion.w=-bones.HipL.quaternion.w;
  solve({weight:1});
  for(let j=0;j<side;j+=3){
    assert.equal(v[j],original[j]);
    assert.equal(v[j+1],v[side+j+1]);
    assert.equal(v[j+2],v[side+j+2]);
  }
});

test("the fitted shell is unchanged and cuff take-up cannot exceed the open panel's ease",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v}=cuff();
  const at=gap=>{
    v.set(part.rest);
    hemFacing({bones},part,{gap})({weight:1});
    return v.slice();
  };
  assert.deepEqual(at(0),part.rest);
  assert.deepEqual(at(1),at(1.4));
  const half=at(.5),full=at(1);
  for(let i=0;i<full.length;i++)assert.ok(Math.abs(2*half[i]-full[i]-part.rest[i])<1e-7);
});

test("zero rim keeps both existing actions byte-identical",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v}=cuff();
  const solve=(lift,rim)=>{
    v.set(part.rest);
    const shape={gap:1};
    if(rim!==undefined)shape.sculpt={rim};
    hemFacing({bones},part,shape,lift)({weight:1});
    return Buffer.from(v.slice().buffer);
  };
  assert.deepEqual(solve(true,0),solve(true,undefined));
  assert.deepEqual(solve(false,0),Buffer.from(part.rest.buffer));
  assert.deepEqual(solve(false,undefined),Buffer.from(part.rest.buffer));
});

test("rim supports both sides below the seat in a lift and tucks the edges in a squat",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff();
  const at=(lift,rim,weight=1)=>{
    v.set(part.rest);
    hemFacing({bones},part,{gap:1,sculpt:{rim}},lift)({weight});
    return v.slice();
  };
  const initial=at(true,0),lift=at(true,1);
  for(const j of [20,20+side]){
    const support=initial[j]-lift[j];
    assert.ok(support>.004&&support<.006);
  }
  assert.ok(lift[2]<initial[2]&&lift[5]>initial[5]);
  assert.equal(lift[2+side],initial[2+side]);
  bones.HipR.quaternion.w=bones.HipL.quaternion.w;
  const squat=at(false,1);
  for(const j of [0,side]){
    assert.ok(squat[j+2]<part.rest[j+2]);
    assert.ok(Math.abs(squat[j+12])<Math.abs(part.rest[j+12]));
    assert.equal(squat[j+20],part.rest[j+20]);
  }
  for(const action of [true,false]){
    assert.deepEqual(at(action,1,0),part.rest);
    assert.deepEqual(at(action,1.5),at(action,2));
    assert.deepEqual(at(action,-1.5),at(action,-2));
    assert.ok(at(action,-1)[2]>at(action,0)[2]);
  }
});

test("a strong lift rolls both lips along the grain without raising the seat or the opposite cuff",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff();
  const at=(rim,lift=true)=>{
    v.set(part.rest);
    hemFacing({bones},part,{gap:1,sculpt:{rim}},lift)({weight:1});
    return v.slice();
  };
  const low=at(.9),high=at(1.3);
  assert.ok(high[1]-low[1]>.004&&high[1]-low[1]<.006);
  assert.ok(high[4]-low[4]>.005&&high[4]-low[4]<.008);
  assert.ok(high[2]<low[2]&&high[5]>low[5]);
  assert.equal(high[19],low[19]);
  assert.deepEqual(high.slice(side,side+18),low.slice(side,side+18));
  assert.ok(Math.abs(at(1.3,false)[1]-at(.9,false)[1])<.0002);
});

test("a high step also turns in the outer lip of the opposite front cuff",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff();
  const solve=(lift,amount,weight)=>{
    v.set(part.rest);
    hemFacing({bones},part,{gap:1,sculpt:{rim:1.3,outerHem:amount}},lift)({weight});
    return v.slice();
  };
  const plain=solve(true,0,1),rolled=solve(true,1,1);
  assert.deepEqual(solve(true,1,0),part.rest);
  assert.deepEqual(solve(false,1,1),solve(false,0,1));
  assert.deepEqual(rolled,solve(true,1.2,1));
  assert.ok(rolled[side+2]<plain[side+2]&&rolled[side]>plain[side]);
  assert.ok(plain[side+2]-rolled[side+2]>8*(plain[2]-rolled[2]));
  assert.deepEqual(rolled.slice(side+3,side+6),plain.slice(side+3,side+6));
  assert.deepEqual(rolled.slice(side+15),plain.slice(side+15));
});

test("front facing turns only the front lip and releases with the lift", async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff();
  const solve=(lift,frontFacing,weight)=>{
    v.set(part.rest);
    hemFacing({bones},part,{gap:1,sculpt:{rim:1.5,frontFacing}},lift)({weight});
    return v.slice();
  };
  const old=solve(true,0,1), facing=solve(true,1,1);
  assert.deepEqual(solve(true,1,0),part.rest);
  assert.deepEqual(solve(false,1,1),solve(false,0,1));
  for(const k of [0,side]){
    assert.ok(facing[k+2]<old[k+2]&&facing[k+1]>old[k+1]);
    assert.deepEqual(facing.slice(k+3,k+6),old.slice(k+3,k+6));
  }
});

test("the final facing tilt is capped, fades toward the seat and preserves the loaded rear edge",async()=>{
  const {hemFacing}=await import("../scripts/hem_facing.mjs");
  const {part,bones,positions:v,side}=cuff();
  function apply(rollTip,lift=true,weight=1){
    v.set(part.rest);
    hemFacing({bones},part,{gap:1,sculpt:{rim:1.5,outerHem:1,frontFacing:1,rollTip}},lift)({weight});
    return v.slice();
  }
  const plain=apply(0),tip=apply(1);
  assert.deepEqual(apply(2),tip);
  assert.deepEqual(apply(1,true,0),part.rest);
  assert.deepEqual(apply(1,false),apply(0,false));
  assert.ok(tip[side+2]<plain[side+2]&&tip[side+5]>plain[side+5]);
  assert.ok(plain[side+2]-tip[side+2]>8*(plain[2]-tip[2]));
  assert.deepEqual(tip.slice(3,6),plain.slice(3,6));
  assert.deepEqual(tip.slice(side+15),plain.slice(side+15));
});
