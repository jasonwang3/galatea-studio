const test=require("node:test");
const assert=require("node:assert/strict");
const read=require("../scripts/portrait_look.cjs");
const project=require("../scripts/portrait_uv.cjs");
const look={id:"cn_toon3d",family:"toon",version:1,width:.004,shadow:[.06,.16,.24]};
const info={chartOnly:true,chartLift:.044,centerOffset:.053,eye:[.15,.616,.036,.062],
  profileChart:[.79,.058,.328,.657,.18,.436],
  correspondence:{rect:[.166,.09,.33,.66],front:[[-.16,.588,.092,.061],[.176,.588,.092,.061]],profile:[.33,.596,.036,.062]}};

test("Keep the original style ID and legacy shader isolated",()=>{
  assert.equal(read({galateaStyle:"jp_anime"}).legacy,true);
  assert.equal(read({galateaStyle:"cn_toon3d"}),null);
  assert.equal(read({galateaStyle:"figure_25d"}),null);
  assert.equal(read({galateaStyle:"another",portraitLook:look}),null);
  for(const id of ["cn_toon3d","u-123"]){
    assert.deepEqual(read({galateaStyle:id,portraitLook:{...look,id}}),
      {legacy:false,shadow:look.shadow,width:.004});
  }
  assert.throws(()=>read({galateaStyle:look.id,portraitLook:{...look,shadow:[1,-1,NaN]}}));
});
test("Only the near eye samples the profile, protecting cheek and nose",()=>{
  for(const sign of [-1,1]){
    const sample=(x,y,z)=>project.profileSample(info,x*sign,y,z,90*sign);
    assert.equal(sample(-.132,.62,.37)[2],1);
    assert.equal(sample(.132,.62,.37),null);
    assert.equal(sample(-.132,.72,.215),null);
    assert.equal(sample(-.132,.62,.48),null);
    assert.equal(sample(-.132,.22,.32),null);
  }
});
test("During rotation, align both pupils and return to the original coordinates exactly",()=>{
  const pos=new Float32Array([-.17,.38,.405,.17,.38,.405,0,.57,.17]);
  const rest=new Float32Array([.116,.476,.221,.471,.166,.505]);
  const uv=rest.slice(),shift=rest.slice();
  function at(angle){
    project.match(pos,rest,uv,shift,1,1,angle,info);
    return [Array.from(uv),Array.from(shift)];
  }
  const mid=at(68);
  assert.notEqual(mid[0][0],rest[0]);
  assert.notEqual(mid[1][0],0);
  assert.deepEqual(mid[0].slice(2),Array.from(rest.slice(2)));
  assert.deepEqual(mid[1].slice(2),[0,0,0,0]);
  assert.notEqual(at(-68)[0][2],rest[2]);
  assert.deepEqual(at(68),mid);
  for(const angle of [0,40,56,80,90,-90,114,180,0])
    assert.deepEqual(at(angle),[Array.from(rest),[0,0,0,0,0,0]]);
  let last=at(0);
  for(let n=1;n<=1800;n++){
    const current=at(n/10);
    assert.ok(current.flat().every((v,i)=>Number.isFinite(v)&&Math.abs(v-last.flat()[i])<.0008));
    last=current;
  }
});
