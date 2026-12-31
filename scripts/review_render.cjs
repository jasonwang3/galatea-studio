// Orthographic review of the exported Sculta GLB. Read only the flat, indexed
// primitives and embedded texture produced by finish_glb. No GPU or network.
const {PNG} = require('pngjs');
const fs = require('node:fs');
const portraitUV = require('./portrait_uv.cjs');
const [file,bodyOut,headOut] = process.argv.slice(2);
if (file === "--seam") {
  const raw = fs.readFileSync(0), count = Number(bodyOut);
  if (!Number.isSafeInteger(count) || count <= 0 || raw.length <= count*12 || raw.length%12) {
    throw Error("invalid indexed seam");
  }
  const pos = new Float32Array(raw.buffer,raw.byteOffset,count*3);
  const index = new Uint32Array(raw.buffer,raw.byteOffset+count*12,raw.length/4-count*3);
  const hits = [];
  require("./mesh_intersections.cjs")({pos,index,onHit:(a,b)=>{
    if (hits.length>=8) throw Error("non-local crossing");
    hits.push([a.a,a.b,a.c,b.a,b.b,b.c].map(i=>i/3));
  }});
  fs.writeFileSync(1,JSON.stringify(hits));
  process.exit(0);
}
const bytes = fs.readFileSync(file);
const size = bytes.readUInt32LE(12);
const doc = JSON.parse(bytes.subarray(20,20+size));
const look = require('./portrait_look.cjs')(doc.extras);
const toon = !!look;
const legacy = !!look?.legacy;
const binary = bytes.subarray(28+size);
function view(id) {
  const {byteOffset=0,byteLength} = doc.bufferViews[id];
  return binary.subarray(byteOffset,byteOffset+byteLength);
}
function attribute(id) {
  const a = doc.accessors[id], b = view(a.bufferView);
  if (doc.bufferViews[a.bufferView].byteStride) throw Error('unexpected interleaved buffer');
  const Type = {5126:Float32Array,5125:Uint32Array,5123:Uint16Array}[a.componentType];
  return new Type(b.buffer,b.byteOffset+(a.byteOffset||0),a.count*{SCALAR:1,VEC2:2,VEC3:3}[a.type]);
}
const skin = PNG.sync.read(view(doc.images[0].bufferView));
const parts = doc.meshes.flatMap(mesh => mesh.primitives.map(p => {
  const a = p.attributes;
  return { regions:mesh.extras?.regions, visibility:a._VISIBILITY!=null && attribute(a._VISIBILITY), name:mesh.name, pos:attribute(a.POSITION), n:attribute(a.NORMAL), index:attribute(p.indices),
           uv:a.TEXCOORD_0!=null && attribute(a.TEXCOORD_0),
           linear:a.COLOR_0!=null && attribute(a.COLOR_0) };
}));
// Semantic views share the actual fused vertex and normal buffers.
const regions=parts.flatMap(p=>{
  if(!Object.keys(p.regions||{}).length) return [p];
  let end=0;
  return Object.entries(p.regions).map(([name,count])=>{
    const start=end;
    end+=count*3;
    return {name,fused:true,pos:p.pos.subarray(start,end),n:p.n.subarray(start,end)};
  });
});
if(bodyOut==="--locate-crossings"){
  const check=require('./mesh_intersections.cjs');
  const hits=[];
  for(const part of parts) {
    const pos=part.pos;
    check({...part,onHit:(a,b)=>{
      if(hits.length>=100)throw Error("excessive collisions");
      const ids=[a.a,a.b,a.c,b.a,b.b,b.c];
      hits.push({name:part.name,points:ids.map(i=>Array.from(pos.subarray(i,i+3)))});
    }});
  }
  process.stdout.write(JSON.stringify(hits));process.exit(0);
}
if (bodyOut==='--bake') {
  require('./joint_normals.cjs')(regions,Number(headOut || 1),Number(process.argv[5] || 1),process.argv[6]==="detail",Number(process.argv[7]||1));
  require('./head_occlusion.cjs')(parts,legacy,regions,legacy && (doc.extras?.portraitUV?.revision===3 || !!doc.extras?.portraitUV?.profileChart));
  fs.writeFileSync(file,bytes);
  process.exit(0);
}
const facePart=regions.find(p=>p.name==="Face");
let crown=-Infinity,chin=Infinity;
for(let i=1;i<facePart.pos.length;i+=3){
    crown=Math.max(crown,facePart.pos[i]);chin=Math.min(chin,facePart.pos[i]);
}
const faceSize=crown-chin;
const continuous=parts.some(p=>p.regions?.Face);
for(const p of parts) {
  p.color = p.linear && p.linear.map(v=>p.uv?v**(1/2.2):255*(1.055*v**(1/2.4)-.055));
}
// Reference bands are fractions of the actual limb extent. Derive the
// camera centre from that section so foreshortening does not crop the arm.
const detailViews={
  neck:['Torso',.71,.36],
  shoulder:['Arm',.895,.25],
  upperarm:['Arm',.744,.32],
  forearm:['Arm',.367,.31],
  thigh:['Leg',.795,.44],
  knee:['Leg',.64,.28],
  calf:['Leg',.412,.46]
};
function render(output,portrait,feature,traceAngles) {
  const detail=detailViews[feature];
  const angles=traceAngles || (detail?[0,44,142]:feature==='Hand'?[0,42,-154]:feature==='Foot'?[0,45,-87]:feature==='Trunk'?[0,42,180]:feature==='Eye'?[0,47,-83]:feature==='Ear'?[35,87,-115]:portrait?[0,40,90]:[0,40,90,180]);
  const traces=[];
  const aa=legacy && portrait ? 2 : 1;
  const w=aa*(feature?416:portrait?400:480),h=aa*(feature?372:portrait?456:840);
  const pic=new PNG({width:w*angles.length,height:portrait?h*2:h});
  for(let i=0;i<pic.data.length;i+=4) pic.data.writeUInt32BE(0xe4e9e8ff,i);
  let top=-Infinity, bottom=Infinity;
  for(const part of regions) {
    if(portrait && !detail && part.name!=='Face') continue;
    for(let i=1;i<part.pos.length;i+=3) {
      top=Math.max(top,part.pos[i]); bottom=Math.min(bottom,part.pos[i]);
    }
  }
  const normalScale=h*(feature?2.36:portrait?.79:.93)/(top-bottom);
  for(const [col,angle] of angles.entries()) {
    const trace=traceAngles && require('./temple_trace.cjs')(w,h,angle,doc.extras.portraitUV.eye);
    const co=Math.cos(angle*Math.PI/180),si=Math.sin(angle*Math.PI/180);
    const depth=new Float32Array(w*h).fill(-Infinity);
    const surfaces = new Uint8Array(w*h);
    const eyeInterior=new Uint8Array(w*h);
    let centreX=0, centreY=0, scale=normalScale;
    if(detail){
      const [key,fraction,size]=detail;
      const {pos}=regions.find(p=>p.name===(key==='Torso'?key:key+'_R'));
      let lo=Infinity,hi=-Infinity;
      for(let i=1;i<pos.length;i+=3){
        lo=Math.min(lo,pos[i]); hi=Math.max(hi,pos[i]);
      }
      centreY=lo+fraction*(hi-lo);
      let left=Infinity,right=-Infinity;
      for(let i=0;i<pos.length;i+=3){
        if(Math.abs(pos[i+1]-centreY)>.032*(hi-lo))continue;
        const x=co*pos[i]+si*pos[i+2];
        left=Math.min(left,x);right=Math.max(right,x);
      }
      centreX=(left+right)/2;
      // The calibrated neutral studio is 1.7 m high. The sole is not
      // a zoom control for the head, shoulders or any other detail view.
      scale=continuous ? h/size : h/((top-bottom)*size/1.7);
    } else if(feature==='Lower'){
      // Use the actual front envelope from the mouth up to the nose.
      const {pos}=regions.find(p=>p.name==='Face');
      centreY=top-.817*(top-bottom);
      let front=-Infinity;
      for(let i=0;i<pos.length;i+=3)if(Math.abs(pos[i+1]-centreY)<.125*(top-bottom))front=Math.max(front,pos[i+2]);
      centreX=si*front*.83;
      scale=h*1.93/(top-bottom);
    } else if(['Hand','Foot','Trunk'].includes(feature)){
      const side=angle<0?'L':'R';
      const prefix=feature==='Hand'?'Finger_'+side:feature==='Foot'?'Toe_'+side:'Torso';
      const points=regions.filter(p=>p.name.startsWith(prefix)||(feature==="Trunk"&&p.name==="Shorts"));
      const adjoining=regions.find(p=>p.name===(feature==='Hand'?'Arm_':'Leg_')+side);
      let left=Infinity,right=-Infinity,low=Infinity,high=-Infinity;
      function include({pos},cutoff=Infinity) {
        for(let i=0;i<pos.length;i+=3) {
          if(pos[i+1]>cutoff)continue;
          const x=co*pos[i]+si*pos[i+2];
          left=Math.min(x,left);right=Math.max(x,right);
          low=Math.min(low,pos[i+1]);high=Math.max(high,pos[i+1]);
        }
      }
      points.forEach(p=>include(p));
      if(feature!=='Trunk') include(adjoining,low+(feature==='Foot'?.19:.20));
      if(!Number.isFinite(low))throw Error('missing anatomy '+prefix);
      centreX=(left+right)/2;centreY=(low+high)/2;
      scale=.80*Math.min(w/(right-left),h/(high-low));
    } else if(feature) {
      const {pos}=regions.find(p=>p.name===feature+(angle<0?'_L':'_R'));
      let lo=Infinity,hi=-Infinity,bottom=Infinity,top=-Infinity;
      for(let i=0;i<pos.length;i+=3){
        const x=co*pos[i]+si*pos[i+2];
        lo=Math.min(x,lo);hi=Math.max(x,hi);bottom=Math.min(bottom,pos[i+1]);top=Math.max(top,pos[i+1]);
      }
      centreX=(lo+hi)/2;
      centreY=(top+bottom)/2;
      if(feature==='Eye'){centreX+=si*.5*(top-bottom);centreY+=.13*(top-bottom);}
    }
    for(const {name,pos,n,index,uv:original,color,linear,regions:zones,visibility} of parts) {
      const uv = toon && original ? original.slice() : original;
      if (toon) portraitUV(name,pos,original,uv,crown,faceSize,angle,doc.extras.portraitUV);
      const shift=uv && doc.extras?.portraitUV?.correspondence && /^(Face$|FaceRim|FaceSill|Eye_)/.test(name)
        ? new Float32Array(uv.length) : null;
      if(shift) portraitUV.match(pos,original,uv,shift,crown,faceSize,angle,doc.extras.portraitUV);
      const unified=!!zones?.Face;
      const neck = toon && (unified || name==="Torso") && doc.extras.neckSkin;
      const jaw=toon && unified && doc.extras.portraitUV?.jaw;
      const lights=jaw && new Float32Array(2*pos.length/3);
      if(jaw) portraitUV.jawLight(pos,crown,faceSize,angle,jaw,lights);
      const rampSkin=neck && new Float32Array(pos.length/3);
      const xyz=new Float64Array(pos.length), light=new Float32Array(pos.length/3), clay=new Float32Array(pos.length/3);
      for(let i=0;i<pos.length;i+=3) {
        xyz[i]=w/2+scale*(co*pos[i]+si*pos[i+2]-centreX);
        xyz[i+1]=feature?h/2+scale*(centreY-pos[i+1]):h*(portrait?.066:.035)+scale*(top-pos[i+1]);
        xyz[i+2]=co*pos[i+2]-si*pos[i];
        const dot=(-.44*co-.76*si)*n[i]+.48*n[i+1]+(.76*co-.44*si)*n[i+2];
        const side=(.59*co-.65*si)*n[i]+.47*n[i+1]+(.65*co+.59*si)*n[i+2];
        clay[i/3]=.56+.38*(side+Math.sqrt(side*side+.14))/2;
        const blend=neck ? Math.max(0,Math.min(1,(pos[i+1]-chin)/faceSize*5+1.15)) : 0;
        if (legacy && ((uv && !unified) || blend)) {
          // Combine the actual ambient visibility bake with the side light.
          // Recover the baked visibility from linear vertex colour on the neck.
          const ao=visibility ? visibility[i/3]**(1/2.2) : blend && !unified ? Math.min(1,(linear[i+1]/((neck[1]/255+.055)/1.055)**2.4)**(1/2.2))
            : color ? Math.min(1,color[i+1]) : 1;
          const shadow = Math.pow(ao, name.startsWith("Ear_")?1.35:7.7);
          const portraitClay=(.705+.19*(side+Math.sqrt(side*side+.14))/2+.11*Math.max(0,co*n[i+2]-si*n[i]))*shadow;
          clay[i/3]+= (uv && !unified?1:blend)*(portraitClay-clay[i/3]);
        }
        // Smooth terminator matching the studio's broad key and warm fill.
        light[i/3]=.79+.20*(dot+Math.sqrt(dot*dot+.13))/2;
        if(toon && ((uv && !unified) || blend)){
          // Same two diffuse steps and grazing rim as the studio viewer.
          // Use the volume of the cranium to determine the cel terminator.
          const key = legacy ? .40*pos[i+2]+.64*(pos[i+1]-1.555)+.32*xyz[i+2]
            : (.40*pos[i+2]+.64*(pos[i+1]-crown+.61*faceSize)+.32*xyz[i+2])/faceSize;
          const ramp=Math.max(0,Math.min(1,legacy ? (key+.016)/.003 : (key-.034)/.044));
          if(blend) rampSkin[i/3]=jaw ? ramp+(lights[2*i/3]-ramp)*lights[2*i/3+1] : ramp;
          else light[i/3]=ramp;
        }
      }
      for(let k=0;k<index.length;k+=3){
        const a=index[k],b=index[k+1],c=index[k+2];
        const x0=xyz[a*3],y0=xyz[a*3+1],x1=xyz[b*3],y1=xyz[b*3+1],x2=xyz[c*3],y2=xyz[c*3+1];
        const lo=Math.max(0,Math.ceil(Math.min(x0,x1,x2))), hi=Math.min(w-1,Math.max(x0,x1,x2));
        const end=Math.min(h-1,Math.max(y0,y1,y2));
        const det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);
        if(Math.abs(det)<1e-9)continue;
        for(let y=Math.max(0,Math.ceil(Math.min(y0,y1,y2)));y<=end;y++)for(let x=lo;x<=hi;x++) {
          const v=((x-x0)*(y2-y0)-(y-y0)*(x2-x0))/det;
          const t=((x1-x0)*(y-y0)-(y1-y0)*(x-x0))/det;
          const u=1-v-t;
          if(Math.min(u,v,t)<-1e-7)continue;
          const interp=(arr,s=1,i=0)=>u*arr[a*s+i]+v*arr[b*s+i]+t*arr[c*s+i];
          const z=interp(xyz,3,2);
          if(depth[y*w+x]>=z)continue;
          depth[y*w+x]=z;
          eyeInterior[y*w+x]=continuous && (name.startsWith("Eye_")||name.startsWith("FaceRim_"));
          surfaces[y*w+x]=name==="Face" && (!unified || interp(pos,3,1)>chin-(doc.extras?.portraitInk?.length ? .064 : .01))?1:name.startsWith("Ear_")?2:0;
          const p=4*(y*pic.width+x+col*w), power=interp(light);
          if(portrait) {
            const grey=Math.round(interp(clay)*243);
            pic.data.writeUInt32BE((grey*0x1010100+255)>>>0,p+4*h*pic.width);
          }
          let texU=uv && interp(uv,2), texV=uv && interp(uv,2,1);
          let sideUV;
          if(toon && uv && (doc.extras.portraitUV?.profileChart || doc.extras.portraitUV?.revision===3) && /^(Face$|FaceRim|FaceSill|Eye_)/.test(name)){
            const px=interp(pos,3,0)/faceSize, py=(crown-interp(pos,3,1))/faceSize, pz=interp(pos,3,2)/faceSize;
            sideUV=portraitUV.profileSample(doc.extras.portraitUV,px,py,pz,angle);
            if(sideUV && shift){
              sideUV[0]+=interp(shift,2);
              sideUV[1]+=interp(shift,2,1);
            }
            texU=portraitUV.limbus(texU,px,py,pz,angle,doc.extras.portraitUV);
            texV=portraitUV.lowerLid(texV,px,py,pz,angle,doc.extras.portraitUV);
          }
          const sample=uv && 4*(Math.floor(texV*skin.height)*skin.width+Math.floor(texU*skin.width));
          if (trace) trace.sample(y*w+x,name,interp(pos,3)/faceSize,
            (crown-interp(pos,3,1))/faceSize,interp(pos,3,2)/faceSize,uv ? skin.data[sample+1] : 255);
          const sideTex=sideUV && 4*(Math.floor(sideUV[1]*skin.height)*skin.width+Math.floor(sideUV[0]*skin.width));
          // Foreshortening ink attached to the actual nasal and labial surfaces.
          let brush=0;
          if (toon && uv && name.startsWith("Face") && Math.abs(si)>.15) {
            const fx=interp(pos,3,0)/faceSize,fy=(crown-interp(pos,3,1))/faceSize;
            if (Math.abs(fx)<(doc.extras.smileSpan ? .15 : .098) && fy>.68 && fy<.9 && interp(pos,3,2)>.35*faceSize) {
              const span=doc.extras.smileSpan;
              const t=span ? (fy-.737)/.052 : (fy-.75)/.032;
              const line=.013*(1-t*t)-.014;
              const nasal=Math.max(0,1-Math.abs(fx*Math.sign(si)-line)/.0045)*Math.max(0,1-t*t);
              let smile=Math.max(0,1-Math.abs(fy-.848+.009*(fx/.064)**2)/.005)*Math.max(0,1-(fx/.073)**4);
              let ala=0;
              if (span) {
                const fitted=doc.extras.oralProjection===2;
                const a=fx/(span*((fitted ? .44 : .54)+.27*si**6));
                smile=Math.max(0,1-Math.abs(fy-.85+.010*a*a)/.005)*Math.max(0,1-a**6);
                ala=.55*Math.max(0,1-((Math.abs(fx)-.044)/.021)**2-((fy-.785)/.006)**2)*Math.abs(si);
                if (fitted) {
                  // Avoid a second alar stroke while the atlas is still visible.
                  const reveal=Math.max(0,Math.min(1,(Math.abs(si)-.84)/.155));
                  ala*=reveal*reveal*(3-2*reveal);
                  const edge=Math.min(1,Math.abs(fx)/.039);
                  smile*=edge*edge*(3-2*edge)*Math.abs(si)**3;
                }
              }
              if(doc.extras.portraitUV?.lipChart && fy>.812 && sideUV) smile*=1-sideUV[2];
              brush=Math.min(.82,ala+nasal*Math.sin(Math.abs(si)*Math.PI)*.95+smile*si*si);
            }
          }
          const neckMix=neck ? Math.max(0,Math.min(1,(interp(pos,3,1)-chin)/faceSize*5+1.15)) : 0;
          for(let j=0;j<3;j++){
            const tint=neckMix ? power+neckMix*(1-(1-interp(rampSkin))*look.shadow[j]-power) :toon && uv && !unified ? 1-(1-power)*look.shadow[j] : power;
            const ear=toon && name.startsWith("Ear_");
            const fold=ear?Math.max(0,Math.min(1,(.90-interp(color,3,1))/.008)):0;
            const rim=ear?Math.max(0,1-Math.abs(.896-interp(color,3,1))*140):0;
            const shade=ear?1-fold*[.035,.072,.015][j]-rim*[.35,.56,.47][j]:1;
            pic.data[p+j]=Math.min(255,Math.round(brush*[113,38,56][j]+(1-brush)*shade*tint*(uv?(sideUV ? (1-sideUV[2])*skin.data[sample+j]+sideUV[2]*skin.data[sideTex+j] : skin.data[sample+j])*(color?interp(color,3,j):1):interp(color,3,j))));
          }
        }
      }
    }
    if (look?.width) {
      // Inverted hull silhouette in screen space. Only ink true external
      // outlines and ear attachment edges; never paint over the eye opening.
      const ink=doc.extras?.portraitInk;
      const radius=ink ? Math.max(1,Math.min(6,Math.round(scale*faceSize*look.width))) : aa;
      const at=(x,y)=>4*(y*pic.width+x+col*w);
      for(let y=radius;y<h-radius;y++)for(let x=radius;x<w-radius;x++){
        const i=y*w+x;
        if(!surfaces[i]) continue;
        const below = (feature ? centreY+(h/2-y)/scale : top+(h*(portrait?.066:.035)-y)/scale)<crown-.824*faceSize;
        const edge=[i+radius,i-radius,i+w*radius,i-w*radius].some(j=>
            !eyeInterior[j] && (surfaces[j]!==surfaces[i] || (ink && below && depth[i]-depth[j]>.018))
              && (depth[i]-depth[j]>.008));
        if(edge) {
          const p=at(x,y);
          pic.data[p]=ink?.[0]??111;pic.data[p+1]=ink?.[1]??47;pic.data[p+2]=ink?.[2]??55;
        }
      }
    }
    if(depth.every(z=>!Number.isFinite(z))) throw Error('empty projection');
    if(trace) traces.push(trace.finish());
  }
  if(traceAngles) return traces;
  let result=pic;
  if(aa===2){
    const W=pic.width;
    result=new PNG({width:W/2,height:pic.height/2});
    for(let y=0;y<result.height;y++)for(let x=0;x<result.width;x++)for(let c=0;c<4;c++){
      const i=4*(2*y*W+2*x)+c;
      result.data[(y*result.width+x)*4+c]=Math.round((pic.data[i]+pic.data[i+4]+pic.data[i+4*W]+pic.data[i+4*W+4])/4);
    }
  }
  fs.writeFileSync(output,PNG.sync.write(result));
}
if(bodyOut==='--temple'){
  const map=doc.extras?.portraitUV;
  const angles=headOut ? JSON.parse(headOut) : [-90,-68,-40,40,68,90];
  if (!legacy || !map?.eye || map.profileChart || map.fringe || map.chartOnly ||
      !Array.isArray(angles) || !angles.length || angles.length>24 ||
      angles.some(a=>!Number.isFinite(a) || !a || Math.abs(a)>120)) throw Error('invalid temple trace');
  const original=render(null,true,null,angles);
  if (process.argv[5]) {
    // A trial changes the in-memory camera mapping only. The two sides
    // are independent because the far eye never uses this extension.
    map.temple=JSON.parse(process.argv[5]);
    fs.writeFileSync(1, JSON.stringify([original,render(null,true,null,angles)]));
  } else fs.writeFileSync(1, JSON.stringify(original));
  process.exit(0);
}
if(bodyOut==='--details'){
  for(const key of Object.keys(detailViews))
    render(require('node:path').join(headOut,key+'.png'),true,key);
  process.exit(0);
}
render(bodyOut,false);
render(headOut,true);
if(process.argv[5] && process.argv[6]) {
  render(process.argv[5],true,'Eye');
  render(process.argv[6],true,'Ear');
}
if(process.argv[10]) {
  for(const [i,part] of ['Lower','Hand','Foot','Trunk'].entries()) render(process.argv[7+i],true,part);
}
const crossings = require('./mesh_intersections.cjs');
const stats = {};
for (const part of parts) {
  if (!part.pos.every(Number.isFinite) || !part.n.every(Number.isFinite) ||
      (part.uv && !part.uv.every(x=>x>=0&&x<=1))) throw Error('invalid vertex data');
  stats[part.name] = crossings(part);
}
process.stdout.write(JSON.stringify(stats));
