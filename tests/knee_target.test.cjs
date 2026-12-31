const test=require("node:test"),assert=require("node:assert/strict");
const target=import("../scripts/knee_target.mjs");
function grid(fn){
  return [-24,0,24].flatMap(y=>[-.8,-.48,-.15,.15,.48,.8].map(u=>({u,y,d:0,chord:0,...fn(u,y)})));
}
test("coherent transverse groove is not a collection of isolated corners",async()=>{
  const {surfaceError}=await target;
  const groove=surfaceError(grid((u,y)=>({chord:y?0:.3})));
  const corner=surfaceError(grid((u,y)=>({chord:y?0:.3*Math.sign(u)})));
  assert.equal(groove.chord,corner.chord);
  assert.equal(groove.ridge,.3);
  assert.ok(groove.loss>corner.loss);
});
test("missing regions, nonfinite values and smoothing away a tendon",async()=>{
  const {surfaceError}=await target;
  assert.throws(()=>surfaceError([]));
  assert.throws(()=>surfaceError(grid(()=>({d:NaN}))));
  const smooth=surfaceError(grid((u,y)=>({d:u>.32&&y>=0?-.4:0})));
  assert.equal(smooth.regions.outer,.4);
  assert.equal(smooth.regions.bed,0);
  assert.ok(smooth.loss>0);
});
