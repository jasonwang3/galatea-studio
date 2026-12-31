import {playback} from "./playback.js";
import {createMotion,sampleEdges,strain,support} from "./motion.mjs";
import * as THREE from "three";

const get=id=>document.getElementById(id);
const state=(id,value)=>get(id).setAttribute("aria-pressed",String(value));
const on=id=>get(id).getAttribute("aria-pressed")==="true";
const labels={Pelvis:"骨盆",Spine:"腰部",Chest:"胸椎",Neck:"颈部",Head:"头部",
  Shoulder:"肩",Elbow:"肘",Wrist:"腕",Hip:"髋",Knee:"膝",Ankle:"踝"};
const limits={
  Pelvis:[[-20,20],[-60,60],[-20,20]], Spine:[[-20,35],[-28,28],[-20,20]],
  Chest:[[-18,20],[-24,24],[-16,16]], Neck:[[-22,22],[-32,32],[-20,20]],
  Head:[[-25,25],[-45,45],[-18,18]], Shoulder:[[-85,40],[-38,38],[-24,90]],
  Elbow:[[-115,0],[-42,42]], Wrist:[[-40,40],[-30,30],[-25,25]],
  Hip:[[-70,25],[-20,20],[-8,34]], Knee:[[0,105]], Ankle:[[-30,30],[-14,14],[-12,12]]
};
const kind=key=>key.replace(/[LR]$/,"");
const jointName=key=>(key.endsWith("L")?"左":key.endsWith("R")?"右":"")+labels[kind(key)];
const make=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text});
const focusFor={"双臂平举":"ShoulderL","屈肘":"ElbowL","抬手":"ShoulderL","抬膝":"HipL","迈步":"KneeR","半蹲":"KneeL","转身":"Spine"};

// Sample original quad edges near the rest pivot and evaluate those same edges
// with Three's loaded skin. This overlay measures stretch, not collisions.
export function poseEditor(asset,rig,scene,render,focus,save,load) {
  const bones={}, meshes=[];
  asset.traverse(o=>{
    if(o.isBone) bones[o.name]=o;
    if(o.isSkinnedMesh) {o.frustumCulled=false;meshes.push(o);}
  });
  if(!bones.Pelvis || !meshes.length) throw Error("缺少可用的骨骼绑定");
  const helper=new THREE.SkeletonHelper(bones.Pelvis);
  helper.material.depthTest=false;
  helper.material.transparent=true;
  helper.renderOrder=10;
  helper.visible=false;
  const markers=new THREE.Points(new THREE.BufferGeometry(),new THREE.PointsMaterial({
    size:4,sizeAttenuation:false,vertexColors:true,depthTest:false,transparent:true
  }));
  markers.renderOrder=11;
  markers.frustumCulled=false;
  markers.visible=false;
  scene.add(helper,markers);
  const select=get("jointSelect"), sliders=get("jointSliders"), library=get("poseLibrary");
  select.replaceChildren();
  library.replaceChildren();
  const motion=createMotion(asset), lock=get("footLock");
  for(const key of Object.keys(bones))select.add(new Option(jointName(key),key));
  const exportButton=get("poseSave");
  let edges=[],timer,angles={},active,automatic,current,settling,saving=false;
  exportButton.onclick=async()=>{
    if(!current||saving)return;
    player.pause();
    saving=exportButton.disabled=true;
    try{await save(current);}
    finally{
      saving=false;
      if(exportButton.onclick===exportPose)exportButton.disabled=!current;
    }
  };
  const exportPose=exportButton.onclick;
  function measure(){
    const points=[],colors=[];
    const {min:lo,max:hi,flags}=strain(edges,(a,ratio)=>{
      points.push(a.x,a.y,a.z);
      if(ratio>1.5)colors.push(1,.18,.02);else colors.push(.02,.27,1);
    });
    get("poseResult").textContent=edges.length?
      jointName(select.value)+" · "+Math.round(lo*100)+"% – "+Math.round(hi*100)+"% · "+flags+" 条异常":"无有效采样边";
    markers.geometry.dispose();
    markers.geometry=new THREE.BufferGeometry();
    markers.geometry.setAttribute("position",new THREE.Float32BufferAttribute(points,3));
    markers.geometry.setAttribute("color",new THREE.Float32BufferAttribute(colors,3));
    markers.visible=on("poseStrain") && points.length>0;
    render();
  }
  function apply(dragging=false){
    clearTimeout(settling);
    exportButton.textContent="导出当前姿势 GLB";
    const preview=dragging===true;
    const raw=on("poseRaw"),locks=lock.value==="auto"?automatic:lock.value;
    const options={
      locks:raw?"":locks, muscle:!raw&&on("poseMuscle"), collision:!raw&&on("poseCollision"),
      tissue:!raw&&!preview&&on("poseTissue"),cloth:!raw&&!preview&&on("poseCloth")
    };
    const status=motion.apply(angles,{...options,params:rig.motion?.params});
    current=preview?null:{angles:JSON.parse(JSON.stringify(angles)),options};
    exportButton.disabled=saving||preview;
    if(preview)settling=setTimeout(apply,120);
    const physics=status.physics;
    get("posePhysics").textContent=preview?"调整中，松开后求解":[
      physics?.legs.length?"软组织 "+Math.max(...physics.legs.map(m=>m.peakMM)).toFixed(1)+" mm":"",
      physics?.shorts?"短裤 "+physics.shorts.peakMM.toFixed(1)+" mm":""
    ].filter(Boolean).join(" · ");
    const drift=Math.max(0,...[...locks].map(s=>status.feet[s].drift));
    const residual=Math.max(status.overlap,-status.feet.L.height,-status.feet.R.height);
    const foot={LR:"双脚",L:"左脚",R:"右脚"}[locks];
    get("poseContact").textContent=[
      raw?"原始蒙皮":foot?"锁定"+foot:"自由摆动",
      foot?foot+"偏移 "+(1000*drift).toFixed(1)+" mm":"",
      status.adjustments?"避碰 "+status.adjustments+" 次":"",
      residual>.0001?"估计穿入 "+(1000*residual).toFixed(1)+" mm":""
    ].filter(Boolean).join(" · ");
    for(const control of [lock,get("poseMuscle"),get("poseCollision"),get("poseTissue"),get("poseCloth")])control.disabled=raw;
    for(const button of library.children)button.setAttribute("aria-pressed",String(button.textContent===active));
    markers.visible=false;
    render();
    clearTimeout(timer);
    timer=setTimeout(measure,85);
  }
  function edit(){
    const key=select.value;
    sliders.replaceChildren();
    limits[kind(key)].forEach(([min,max],axis)=>{
      const sign=axis>0&&key.endsWith("R")?-1:1;
      const label=make("label",""),head=make("span",["前后屈伸","轴向旋转","侧向抬起"][axis]);
      head.className="poseRow";
      const out=make("output","");
      const input=make("input","");
      Object.assign(input,{type:"range",min,max,step:1,value:sign*(angles[key]?.[axis]||0)});
      input.setAttribute("aria-label",jointName(key)+head.textContent);
      out.textContent=input.value+"°";
      input.oninput=()=>{
        active=null;
        if(["Hip","Knee","Ankle"].includes(kind(key))){
          automatic=on("poseMirror")?"LR":key.endsWith("L")?"R":"L";
        }
        out.textContent=input.value+"°";
        (angles[key]??=[0,0,0])[axis]=sign*Number(input.value);
        if(on("poseMirror") && /[LR]$/.test(key)){
          const other=kind(key)+(key.endsWith("L")?"R":"L");
          angles[other]=angles[key].map((value,i)=>i?-value:value);
        }
        apply(true);
      };
      head.append(out);label.append(head,input);sliders.append(label);
    });
    edges=sampleEdges(motion,key);
  }
  function preset(label){
    automatic=support(label);
    active=label;
    angles=JSON.parse(JSON.stringify(rig.poses[label]));
    select.value=focusFor[label]||"ShoulderL";
    edit();apply();
  }
  for(const label of Object.keys(rig.poses)){
    const b=make("button",label);
    b.onclick=()=>{preset(label);focus(null);};
    library.append(b);
  }
  select.onchange=()=>{edit();measure();};
  get("jointFocus").onclick=()=>focus(bones[select.value]);
  function reset(){
    lock.value="auto";
    state("poseRaw",false);
    state("poseMuscle",true);
    state("poseCollision",true);
    state("poseTissue",true);
    state("poseCloth",true);
    preset("自然站立");
  }
  lock.onchange=apply;
  for(const id of ["poseTissue","poseCloth","poseRaw","poseMuscle","poseCollision"]){
    get(id).onclick=()=>{state(id,!on(id));apply();};
  }
  get("poseReset").onclick=()=>{reset();focus(null);};
  for(const id of ["poseBones","poseStrain","poseMirror"]){
    state(id,false);
    get(id).onclick=()=>{
      state(id,!on(id));
      helper.visible=on("poseBones");measure();
    };
  }
  const player=playback(motion,load,render,()=>{
    clearTimeout(timer);
    clearTimeout(settling);
    current=null;
    exportButton.disabled=true;
    helper.visible=markers.visible=false;
    focus(null);
  },()=>{
    helper.visible=on("poseBones");
    apply();
  },frame=>{
    current=frame;
    exportButton.disabled=saving;
    exportButton.textContent="导出本帧 GLB";
  });
  get("poseToggle").onclick=()=>{
    const open=get("posePanel").hidden;
    get("posePanel").hidden=!open;
    state("poseToggle",open);
    if(open)focus(null);else player.pause();
  };
  reset();
  return ()=>{
    clearTimeout(timer);
    clearTimeout(settling);
    player.dispose();
    exportButton.onclick=null;
    scene.remove(helper,markers);
    helper.dispose();markers.geometry.dispose();markers.material.dispose();
    library.replaceChildren();sliders.replaceChildren();select.onchange=lock.onchange=null;
    for(const id of ["poseTissue","poseCloth","poseRaw","poseMuscle","poseCollision","poseToggle","poseMirror","poseBones","poseStrain","jointFocus","poseReset"]) get(id).onclick=null;
  };
}
