const assert=require("node:assert/strict"),test=require("node:test");
test("strip angle detects sharp folds independent of edge spacing",async()=>{
 const {turning}=await import("../scripts/repair_probe.mjs");
 const {Vector3}=await import("three");
 const p=new Vector3(),a=new Vector3(-2,0,0);
 assert.equal(turning(a,p,new Vector3(1,0,0)),0);
 assert.equal(turning(a,p,new Vector3(0,1,0)),90);
 assert.throws(()=>turning(p,p,a));
});
test("boundary enforces packed neighbours without overwriting local edits",async()=>{
 const {posteriorBoundary}=await import("../scripts/repair_probe.mjs");
 const meta=Buffer.from(JSON.stringify({parts:[{name:"Leg_L",count:2}],frames:[{}],width:6}));
 const size=4*Math.ceil(meta.length/4);
 const raw=Buffer.alloc(4+size+8+12,32);
 raw.writeUInt32LE(size);meta.copy(raw,4);raw.fill(0,4+size);raw.writeUInt32LE(1,8+size);
 const array=Float32Array.from([.002,0,0,.006,0,0]);
 const part={ids:[0,1],mesh:{geometry:{attributes:{position:{array}}}},rest:new Float32Array(6)};
 const stats={active:[0]};
 posteriorBoundary(raw,part,stats,.000004,0)(0);
 assert.equal(array[3],0);
 assert.ok(array[0]>.001);
 assert.equal(stats.boundary.vertices,1);
 assert.equal(stats.boundary.peakVertex,1);
 assert.throws(()=>posteriorBoundary(raw.subarray(0,-1),part,stats,.000004,0));
});
