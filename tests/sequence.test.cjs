const {test}=require("node:test");
const assert=require("node:assert/strict");

test("both clips start and finish neutral, with a supported apex",async()=>{
  const {requestFrame,fps,last}=await import("../scripts/sequence.mjs");
  const poses={"抬膝":{HipL:[-52,0,0],KneeL:[79,0,0],AnkleL:[-14,0,0]},
    "半蹲":{KneeL:[65,0,0],KneeR:[65,0,0],ShoulderL:[-48,0,0],ShoulderR:[-48,0,0]}};
  for(const key of Object.keys(poses)){
    for(const i of [0,last]){
      const {angles,frame}=requestFrame(key,i,poses);
      assert.ok(Object.values(angles).flat().every(v=>v===0));
      assert.equal(frame.weight,0);
      assert.equal(frame.steps*fps,120);
    }
    assert.equal(requestFrame(key,40,poses).angles.KneeL[0],poses[key].KneeL[0]);
  }
});

test("cloth crossing ignores internal triangles but finds crossing between pieces",()=>{
  const check=require("../scripts/mesh_intersections.cjs");
  const pos=[0,0,0,.02,0,0,0,.02,0,.005,.005,-.01,.005,.005,.01,.02,.03,.01];
  const index=[0,1,2,3,4,5];
  assert.equal(check({pos,index,split:9}),1);
  assert.equal(check({pos,index,split:18}),0);
});

test("regional checks reject a weak head, unilateral failure, popping and loop residue",async()=>{
  const {reviewCycle}=await import("../scripts/leg_review.mjs");
  const rows=[0,1,2,3,4,5,6,7,6,5,4,3,2,1,0].map(level=>{
    const patch=()=>({turn:.53*level,waist:9,seat:15,top:12,radius:.058,flexion:level*.18,profile:.5+level*1.1,gap:17,notch:level*.43,pit:level*.7,pleat:level*.6,knee:level,heads:[.25,.9,1],thigh:level/4,hem:level/5});
    return {phase:level===7?"保持":"运动",regions:{L:patch(),R:patch()}};
  });
  assert.ok(Object.values(reviewCycle(rows)).every(v=>v.pass));
  rows[7].regions.R.heads[0]=.1;
  rows[4].regions.L.hem=2;
  rows.at(-1).regions.L.knee=.2;
  const {knee,thigh,hem}=reviewCycle(rows);
  assert.deepEqual(thigh.values.map(r=>r.issue),[null,"weak"]);
  assert.equal(knee.values[0].issue,"residual");
  assert.equal(hem.values[0].issue,"excess");
});

test("muscle activation has memory and tensile force varies with fibre length and velocity",async()=>{
  const {actuator}=await import("../scripts/leg_dynamics.mjs");
  const fibre=actuator(1000,.1),dt=1/30;
  assert.equal(fibre(0,.1,dt).force,0);
  const initial=fibre(2000,.1,dt);
  const steady=fibre(2000,.1,dt);
  assert.ok(initial.active>0&&initial.active<steady.active&&steady.force<1000);
  const shortening=fibre(2000,.095,dt),lengthening=fibre(2000,.1,dt);
  assert.ok(shortening.force<steady.force&&lengthening.force>steady.force);
  assert.ok(fibre(0,.1,dt).force>0);
});

test("patellar slide lags the knee, depends on tendon force and preserves track radius",async()=>{
  const {patellaBody}=await import("../scripts/leg_dynamics.mjs");
  const a=patellaBody(1),b=patellaBody(1);
  const start=a(1,0,1/240);
  let free,loaded;
  for(let i=0;i<100;i++){
    free=a(1,0,1/240);
    loaded=b(1,1600,1/240);
  }
  assert.ok(free.arc>loaded.arc&&loaded.arc>start.arc);
  assert.ok(Math.abs(free.pitch-free.arc)>.005);
  assert.ok(Math.abs(Math.hypot(loaded.position[1]-.012,loaded.position[2])-.041)<1e-7);
});

test("XPBD respects pinned edges and cumulative compliance",async()=>{
  const {projectEdge}=await import("../scripts/cuff.mjs");
  const edge={a:{w:0,p:{x:0,y:0,z:0}},b:{w:1,p:{x:2,y:0,z:0}},rest:1,lambda:0};
  projectEdge(edge,1);projectEdge(edge,1);
  assert.equal(edge.a.p.x,0);
  assert.equal(edge.b.p.x,1.5);
});

test("a smooth sample and an excessive knit are rejected independently of geometry",async()=>{
  const {checkKnit,swatch}=await import("../scripts/knit.mjs");
  assert.equal(checkKnit(swatch(0)).issue,"weak");
  assert.equal(checkKnit(swatch(1)).pass,true);
  assert.equal(checkKnit(swatch(1.8)).issue,"excess");
});

test("side silhouette and garment clearance are independent of the rear hollow",async()=>{
  const {reviewCycle}=await import("../scripts/leg_review.mjs");
  const rows=[0,1,2,3,4,5,6,7,6,5,4,3,2,1,0].map(level=>{
    const sample={turn:.53*level,waist:9,seat:15,top:12,radius:.058,flexion:level*.18,profile:level*.83,gap:5.7,notch:level*.43,
      pit:level*.8,pleat:level*.6,knee:level,heads:[.25,.9,1],thigh:level/4,hem:level/5};
    return {phase:level===7?"保持":"运动",regions:{L:sample}};
  });
  const {profile,gap,pit,notch}=reviewCycle(rows);
  assert.ok(pit.pass&&notch.pass);
  assert.equal(profile.values[0].advisory,"weak");
  assert.equal(profile.pass,true);
  assert.equal(gap.values[0].issue,"weak");
  rows[14].regions.L.gap=6.7;
  assert.equal(reviewCycle(rows).gap.values[0].issue,"residual");
});

test("a concave cut can be stitched to a second panel and refined along the seam",async()=>{
  const {stitch,sewOutput}=await import("../scripts/pattern.mjs");
  const uv=[[0,0],[.04,0],[.04,.08],[.02,.04],[0,.08]];
  const a={uv,xyz:uv.map(([x,y])=>[x,y,0]),pins:[0,1]};
  const b={uv,xyz:uv.map(([x,y])=>[x+.04,y,0])};
  const spec={subdivide:2,pieces:[a,b],seams:[[[0,1,2],[1,0,4]]]};
  const cut=stitch(spec);
  assert.equal(cut.index.length,2*3*16*3);
  assert.equal(cut.stitches,5);
  const sewn=sewOutput(cut);
  assert.equal(sewn.nodes.length,cut.nodes.length-5);
  assert.equal(sewn.index.length,cut.index.length);
  assert.throws(()=>stitch({...spec,seams:[]}),/固定点/);
  assert.throws(()=>stitch({...spec,seams:[[[0,1,99],[1,0,4]]]}),/索引/);
  assert.throws(()=>stitch({...spec,subdivide:10}),/细分/);
  assert.throws(()=>stitch({pieces:[{...a,xyz:[]}] }),/顶点/);
});

test("nonlocal cloth contact pushes apart folded surfaces, spatial review counts each crossing once",async()=>{
  const {contactLayer}=await import("../scripts/contact.mjs");
  const {BufferAttribute}=await import("three");
  const check=require("../scripts/mesh_intersections.cjs");
  const pos=Float32Array.from([0,0,0,.02,0,0,0,.02,0,.005,.005,.0001,.005,.005,.01,.02,.03,.01]);
  const rest=pos.slice();rest[11]=.02;
  const index=[0,1,2,3,4,5],position=new BufferAttribute(pos.slice(),3);
  const mesh={geometry:{attributes:{position}},skeleton:{}};
  const contact=contactLayer([{mesh,pos,rest,exterior:index}]);
  assert.ok(contact.apply()>0);
  assert.ok(position.getZ(3)>pos[11]&&position.getZ(0)<0);
  pos[11]=-.01;
  assert.equal(check({pos,index,spatial:true}),1);
  assert.equal(check({pos,index,spatial:true}),check({pos,index}));
});

test("continuous review catches an off-centre crossing, coplanar sliding and preserves separation",async()=>{
  const {continuous}=await import("../scripts/continuous.mjs");
  const index=[0,1,2],pos=Float32Array.from([0,0,0,.02,0,0,0,.02,0]);
  const a={name:"top",pos,index,cloth:true};
  const b={name:"torso",pos:pos.slice(),index,cloth:false};
  const shift=(piece,axis,d)=>{for(let j=axis;j<9;j+=3)piece.pos[j]+=d;};
  shift(b,2,-.009);
  const check=continuous([a,b]);
  assert.equal(check(),null);
  shift(b,2,.04);
  const hit=check();
  assert.equal(hit.body,1);
  assert.ok(Math.abs(hit.first.t-.225)<.000002);
  shift(a,2,.065);shift(b,2,.065);
  assert.equal(check().body,0);
  b.pos.set(a.pos);b.cloth=true;
  shift(b,0,.04);
  const folded=continuous([a,b]);
  folded();shift(b,0,-.10);
  assert.equal(folded().self,1);
  assert.equal(folded().self,0);
});

test("moving neighbours with a shared edge are not counted as cloth crossings",async()=>{
  const {continuous}=await import("../scripts/continuous.mjs");
  const pos=Float32Array.from([0,0,0,1,0,0,0,1,0,1,1,.1]);
  const sample=continuous([{name:"panel",pos,cloth:true,index:[0,1,2,1,2,3]}]);
  sample();pos[11]=-.1;
  assert.equal(sample().self,0);
});

test("contour reviewers warn on a shallow turn but block a sharp armhole or a jump",async()=>{
  const {reviewContours}=await import("../scripts/leg_review.mjs");
  const frames=Array.from({length:5},(_,i)=>({
    phase:i===2?"保持":"运动",
    fabric:{armhole:{L:14,R:24}},
    regions:{L:{foldAngle:42,flexion:1.3},R:{foldAngle:54,flexion:1.3}}
  }));
  const result=reviewContours(frames);
  assert.deepEqual(result.armhole.values.map(v=>v.issue),[null,"excess"]);
  assert.equal(result.foldAngle.pass,true);
  assert.deepEqual(result.foldAngle.values.map(v=>v.advisory),["weak",null]);
  for(const f of frames){delete f.fabric.armhole;f.regions.L.foldAngle=53;}
  assert.equal(reviewContours(frames).foldAngle.pass,true);
  assert.equal(reviewContours(frames).armhole,undefined);
  frames[1].regions.L.foldAngle=68;
  assert.equal(reviewContours(frames).foldAngle.values[0].issue,"jump");
});

test("fine knee relief follows flexion and independent muscle loads",async()=>{
  const {fineSculpt}=await import("../scripts/fine_sculpt.mjs");
  const motion={pivots:{},bones:{}},parts={};
  for(const side of ["L","R"]){
    motion.pivots["Hip"+side]={y:.39};
    motion.pivots["Knee"+side]={x:0,y:0,z:0};
    motion.bones["Knee"+side]={quaternion:{w:Math.cos(.65)}};
    const rest=Float32Array.of(.023,.016,-.05,-.02,.016,-.05,0,.12,0);
    parts["Leg_"+side]={rest,mesh:{geometry:{attributes:{position:{array:rest.slice()}}}}};
  }
  const part=parts.Leg_L,pos=part.mesh.geometry.attributes.position.array;
  const apply=fineSculpt(motion,parts,{tendon:.8});
  const forces={bflh:0,bfsh:0,semiten:0,semimem:0,gaslat:0,gasmed:0};
  const study={L:{forces},R:{forces}};
  apply({weight:0},study);
  assert.deepEqual(pos,part.rest);
  apply({weight:1},study);
  const low=pos.slice();
  pos.set(part.rest);forces.bflh=200;
  apply({weight:1},study);
  assert.ok(pos[2]<low[2] && low[2]<part.rest[2]);
  assert.equal(pos[5],low[5]);
  assert.equal(pos[8],part.rest[8]);
});

test("rear panel tension respects the hem and leaves the centre front free",async()=>{
  const {fineSculpt}=await import("../scripts/fine_sculpt.mjs");
  const coords=[];
  for(let j=0;j<=12;j++)for(let i=0;i<32;i++){
    const a=2*Math.PI*i/32;
    coords.push(.12*Math.sin(a),1.2+j*.01,.04+.1*Math.cos(a));
  }
  const rest=Float32Array.from(coords),array=rest.slice();
  const parts={Bandeau:{rest,mesh:{geometry:{attributes:{position:{array}}}}}};
  fineSculpt({},parts,{tension:.8,balance:.5,bend:.75})();
  assert.deepEqual(array.slice(0,96),rest.slice(0,96));
  assert.deepEqual(array.slice(-96,-93),rest.slice(-96,-93));
  assert.ok(array.every(Number.isFinite));
  assert.ok(array.at(-48+1)<rest.at(-48+1));
  assert.ok(array.at(-72)<rest.at(-72));
});

test("material law clips to the test interval and counts saturated samples",async()=>{
  const {stress,stressSummary}=await import("../scripts/material_stress.mjs");
  const law={kPa:200,limit:.25};
  assert.equal(stress(law,-.1),0);
  assert.equal(stress(law,.2),40);
  assert.equal(stress(law,.45),50);
  const row={fabric:{stress:{panel:{course:{count:9,clamped:2,peakKPa:50}}}}};
  assert.deepEqual(stressSummary([row,row]),{samples:18,clamped:4,peaksKPa:{"panel.course":50}});
});

test("the bandeau closes at both side seams and the centre of the two curved back pieces",async()=>{
  const {block}=await import("../scripts/tailor.mjs");
  const cut=block(true,.13,1.2,1.33,.04,1);
  assert.deepEqual(cut.layout.map(p=>p.stride),[25,13,13]);
  const seams=cut.links.filter(l=>l.seam);
  assert.equal(seams.length,36);
  const back=seams.filter(l=>Math.abs(l.a.rest.x)<1e-6);
  assert.equal(back.length,12);
  assert.ok(back.every(l=>l.a.rest.z<.04&&l.a.rest.distanceTo(l.b.rest)<1e-6));
  const narrower=block(true,.13,1.2,1.33,.04,1,1);
  const i=cut.layout[1].offset+7*13;
  assert.ok(Math.abs(narrower.nodes[i].uv.x)<Math.abs(cut.nodes[i].uv.x));
  assert.equal(narrower.nodes[i+12].uv.x,0);
  assert.equal(block(false,.159,.85,1.05,.016,1).stitches,24);
});

test("lift shifts over the planted ankle before unloading and unwinds after landing",async()=>{
  const {requestFrame}=await import("../scripts/sequence.mjs");
  const poses={"抬膝":{HipL:[-52,0,0],KneeL:[79,0,0],AnkleL:[-14,0,0]}};
  const at=i=>requestFrame("抬膝",i,poses);
  assert.equal(at(8).frame.release,0);
  assert.ok(at(8).angles.HipR[2]>0);
  assert.equal(at(40).frame.release,1);
  const {HipR,Spine,Neck}=at(40).angles;
  assert.ok(HipR[2]>5&&HipR[2]<7);
  assert.ok(Spine[2]>0&&Neck[2]<0);
  assert.ok(Math.abs(Spine[2]+Neck[2])<1);
  assert.equal(at(72).frame.release,0);
  assert.ok(at(72).angles.HipR[2]>0);
});
