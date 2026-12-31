const {test}=require("node:test");
const assert=require("node:assert/strict");

test("a compressed shorts panel recovers in posed space without changing its reference",async()=>{
  const {strainRelief}=await import("../scripts/strain_relief.mjs");
  const {Matrix4,Float32BufferAttribute,Vector3}=await import("three");
  const ref=Float32Array.from([0,0,0, .004,0,0, .004,.004,0, 0,.004,0]);
  const position=new Float32BufferAttribute(ref.slice(),3);
  const matrix=new Matrix4().makeRotationZ(Math.PI/2);
  const mesh={
    geometry:{attributes:{position,skinWeight:{array:[1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0]},
      skinIndex:{array:new Uint16Array(16)}}},
    skeleton:{boneMatrices:matrix.elements},
    getVertexPosition:(i,p)=>p.fromBufferAttribute(position,i).applyMatrix4(matrix),
  };
  // As on the closed shorts mesh, each quad edge occurs in both directions.
  const part={mesh,index:[0,1,2,0,2,3,3,2,1,3,1,0],reference:ref};
  const solve=strainRelief(part);
  solve();
  assert.deepEqual(position.array,ref);
  position.setY(2,.0022);
  position.setY(3,.0022);
  solve();
  const at=i=>mesh.getVertexPosition(i,new Vector3());
  for(const [a,b] of [[0,1],[1,2],[2,3],[3,0]]){
    const ratio=at(a).distanceTo(at(b))/.004;
    assert.ok(ratio>.6&&ratio<1.5);
  }
  assert.ok(Math.abs(ref[7]-.004)<1e-9);
  assert.ok(Math.abs(position.getY(0)+position.getY(3)-.0022)<1e-8);
});
