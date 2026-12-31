// Bundled for the offline Tauri webview. All geometry comes from the worker's GLB.
import {stylePortrait,regionBounds} from "./portrait.mjs";
import {pattern,swatch,size} from "./knit.mjs";
import {poseEditor} from "./pose.js";
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const el = id => document.getElementById(id);
const dialog = el("modelDialog");
const canvas = el("modelCanvas");
const notice = el("modelNotice");
const studio = (action, data) => window.__TAURI__.core.invoke("studio", { action, data });
let viewer, ticket = 0;

function dress(asset){
  const tile=swatch(1);
  const texture=data=>{
    const tex=new THREE.DataTexture(data,size,size);
    tex.wrapS=tex.wrapT=THREE.RepeatWrapping;
    tex.generateMipmaps=true;
    tex.minFilter=THREE.LinearMipmapLinearFilter;
    tex.magFilter=THREE.LinearFilter;
    tex.anisotropy=4;
    tex.needsUpdate=true;
    return tex;
  };
  let knit;
  asset.traverse(mesh=>{
    if(!mesh.isMesh||!["Bandeau","Shorts"].includes(mesh.name)||mesh.material.normalMap)return;
    if(!knit){
      knit=mesh.material.clone();
      knit.map=texture(tile.color);
      knit.map.colorSpace=THREE.SRGBColorSpace;
      knit.normalMap=texture(tile.normal);
      knit.roughness=tile.roughness;
    }
    mesh.material=knit;
    mesh.geometry.setAttribute("uv",new THREE.BufferAttribute(pattern(mesh.geometry.attributes.position),2));
  });
}

function createViewer() {
  const renderer = new THREE.WebGLRenderer({canvas, alpha:true, antialias:true});
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio));
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1,1,1,-1,.01,30);
  const controls = new OrbitControls(camera, canvas);
  controls.minZoom = .55;
  controls.maxZoom = 34;
  controls.zoomSpeed = .75;
  controls.autoRotateSpeed = 1.6;
  controls.screenSpacePanning = true;
  const grey = new THREE.MeshStandardMaterial({color:0xe3e3dd,roughness:.8});
  const hemi = new THREE.HemisphereLight(0xfffcfa,0xffe9e0,1.83);
  scene.add(hemi);
  function light(x,y,z,color,intensity) {
    const l = new THREE.DirectionalLight(color,intensity);
    l.position.set(x,y,z);
    scene.add(l);
  }
  // Spread the key across a softbox. A low bounce lifts the chin and
  // nose shadows without flattening the sockets or blowing out the crown.
  light(-4,4,5,0xfff7ef,.62);
  light(-2,6,2,0xfffaf5,.37);
  light(-5,1,4,0xfffaf8,.30);
  light(4,2,3,0xe6f0ff,.54);
  light(1,-4,2,0xffe7d9,.29);
  light(2,2,-5,0xfff6f0,.96);
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(.85,.55), new THREE.ShaderMaterial({
    transparent:true, depthWrite:false,
    vertexShader:"varying vec2 p; void main(){ p=uv-.5; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }",
    fragmentShader:"varying vec2 p; void main(){gl_FragColor=vec4(.08,.12,.1,.26*exp(-22.*dot(p,p)));}",
  }));
  shadow.rotation.x = -Math.PI/2;
  scene.add(shadow);
  let cleanupPose, portraitStyle;
  let portraitHeight = .235, asset, head = false, clay = false, raf = 0, previous = 0;
  const pressed = (id, value) => el(id).setAttribute("aria-pressed", String(value));
  function render() {
    if (!dialog.open || !asset) return;
    const yaw = (Math.round(-controls.getAzimuthalAngle()*180/Math.PI)%360+360)%360;
    el("modelAngle").textContent = yaw + "°";
    portraitStyle?.project(-controls.getAzimuthalAngle()*180/Math.PI);
    renderer.render(scene,camera);
  }
  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w,h,false);
    camera.top = .95;
    camera.bottom = -.95;
    camera.right = .95*w/h;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    render();
  }
  new ResizeObserver(resize).observe(canvas);
  function animate(now) {
    if (!controls.autoRotate || !dialog.open) return;
    controls.update(Math.min(.05, (now-previous)/1000));
    previous = now;
    raf = requestAnimationFrame(animate);
  }
  function spin(on) {
    cancelAnimationFrame(raf);
    controls.autoRotate = on;
    pressed("modelSpin",on);
    el("modelSpin").textContent = on ? "停止旋转" : "自动旋转";
    if (on) { previous = performance.now(); raf = requestAnimationFrame(animate); }
  }
  function pose(face, radians, feature) {
    spin(false);
    head = face;
    pressed("fullFigure", !head);
    pressed("portrait", head && !feature);
    pressed("orbitView", feature==="Eye_R");
    pressed("pinnaView", feature==="Ear_R");
    controls.target.set(0, head ? 1.7 - portraitHeight * .62 : .85,0);
    const mesh = feature && regionBounds(asset,feature);
    if (mesh) {
      mesh.getCenter(controls.target);
      if(feature==="Eye_R") {
        controls.target.y+=portraitHeight*.035;
        controls.target.z+=portraitHeight*.06;
      }
    }
    camera.position.copy(controls.target).add(new THREE.Vector3(-4*Math.sin(radians),0,4*Math.cos(radians)));
    camera.zoom = mesh ? Math.min(26,4.2/portraitHeight) : head ? Math.min(6.3, 1.26 / portraitHeight) : 1;
    camera.updateProjectionMatrix();
    controls.update();
    render();
  }
  function finish(on) {
    clay = on; portraitStyle?.finish(on);
    pressed("modelClay",clay);
    asset?.traverse(o => { if (o.isMesh) o.material = clay ? grey : o.userData.finish; });
    render();
  }
  function clear() {
    spin(false);
    cleanupPose?.(); cleanupPose=null;
    el("posePanel").hidden=el("quadSave").hidden=el("poseToggle").hidden=true;
    pressed("poseToggle",false);
    if (!asset) return;
    portraitStyle?.dispose(); portraitStyle = null;
    scene.remove(asset);
    const materials = new Set();
    asset.traverse(o => {
      if (!o.isMesh) return;
      o.geometry.dispose();
      o.skeleton?.dispose();
      materials.add(o.userData.finish);
    });
    for (const m of materials) {
      m.map?.image?.close?.();
      m.map?.dispose();
      m.normalMap?.dispose();
      m.dispose();
    }
    asset = null;
    renderer.clear();
  }
  controls.addEventListener("change",render);
  controls.addEventListener("start",()=>spin(false));
  canvas.onkeydown = e => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key)) return;
    e.preventDefault();
    spin(false);
    const v = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    if (e.key === "ArrowLeft") v.theta += Math.PI/12;
    if (e.key === "ArrowRight") v.theta -= Math.PI/12;
    if (e.key === "ArrowUp") v.phi -= Math.PI/24;
    if (e.key === "ArrowDown") v.phi += Math.PI/24;
    camera.position.setFromSpherical(v.makeSafe()).add(controls.target);
    controls.update();
  };
  el("fullFigure").onclick = () => pose(false,-controls.getAzimuthalAngle());
  el("portrait").onclick = () => pose(true,-controls.getAzimuthalAngle());
  el("orbitView").onclick = () => pose(true, Math.PI/7, "Eye_R");
  el("pinnaView").onclick = () => pose(true, Math.PI*.45, "Ear_R");
  el("modelFront").onclick = () => pose(head,0);
  el("modelSide").onclick = () => pose(head,Math.PI/2);
  el("modelBack").onclick = () => pose(head,Math.PI);
  el("modelReset").onclick = () => { finish(false); pose(false,0); };
  el("modelSpin").onclick = () => spin(!controls.autoRotate);
  el("modelClay").onclick = () => finish(!clay);
  return { clear, show(gltf, face, rig,save,load) {
    clear();
    portraitStyle = stylePortrait(gltf, scene);
    asset = gltf.scene;
    if(rig)dress(asset);
    asset.traverse(o => { if (o.isMesh) o.userData.finish = o.material; });
    el("orbitView").hidden = !asset.getObjectByName("Eye_R");
    el("pinnaView").hidden = !regionBounds(asset,"Ear_R");
    const faceMesh = regionBounds(asset,"Face");
    if (faceMesh) portraitHeight = faceMesh.getSize(new THREE.Vector3()).y;
    scene.add(asset);
    if(rig){
      el("poseToggle").hidden=el("quadSave").hidden=false;
      cleanupPose=poseEditor(asset,rig,scene,render,bone=>{
        pose(false,-controls.getAzimuthalAngle());
        if(!bone)return;
        const direction=camera.position.clone().sub(controls.target);
        bone.getWorldPosition(controls.target);
        camera.position.copy(controls.target).add(direction);
        camera.zoom=3.6;
        camera.updateProjectionMatrix();
        controls.update();render();
      },save,load);
    }
    resize();
    finish(false);
    pose(face,0);
  }};
}

const regions = {eyes:"眼部",ears:"耳部",nose:"鼻部",mouth:"唇部",contour:"颧骨与下颌",hands:"手部",feet:"足部",trunk:"躯干与肌肉"};
function motionReport({before,after,trials}){
  const rows=["关节修正 · 比较 "+trials.length+" 组补偿参数，以下为客户端自动锁脚时的结果"];
  for(const [label,key,joint] of [["抬膝","HipL","左髋"],["半蹲","KneeL","左膝"],["迈步","KneeR","右膝"]]){
    const range=row=>Math.round(row.min*100)+"% – "+Math.round(row.max*100)+"%";
    const a=before[label], b=after[label];
    rows.push(label+" · "+joint+"　"+range(a.joints[key])+" → "+range(b.joints[key])+
      "　异常边 "+a.joints[key].flags+" → "+b.joints[key].flags+
      "　支撑脚偏移 "+(a.drift*1000).toFixed(1)+" → "+(b.drift*1000).toFixed(1)+" mm");
  }
  const pct=x=>(x*100).toFixed(2)+"%";
  for(const label of ["抬膝","半蹲","迈步"]){
    const {physics,crossings}=after[label];
    if(!physics)continue;
    const leg=physics.legs[label==="迈步"?1:0],fabric=physics.shorts;
    rows.push(label+" · "+(label==="迈步"?"右腿":"左腿")+"体积单元误差 "+pct(leg.before)+" → "+pct(leg.after)+
      "　布料弹簧应变均方根 "+pct(fabric.before)+" → "+pct(fabric.after)+
      "　裤面与身体交叉 "+crossings.fabricBody+" 对");
  }
  rows.push("以上三姿已检查躯干、短裤、左右腿各自的网格自交。布料接触检查排除隐藏封面，手动姿势仍可能穿插。");
  return rows;
}
function describe(report) {
    if (report.mode === "static-formal") {
      const last = report.attempts.at(-1);
      const rows = [["独立脸型",last.face_shape],["角色还原度",last.identity.review],
        ...Object.entries(last.specialists).map(([k,v])=>[regions[k],v])];
      return [
        "正式静态验收通过 · 未绑定骨骼 · 第 "+(last.round || report.attempts.length)+" 轮",
        "整体造型　"+last.vision.note,
        "三角面 "+last.geometry.triangles+"　开口边 "+last.geometry.open_edges+"　自身交叉 "+last.geometry.self_intersections,
        "专项均分 ≥ 85　单项 ≥ 75　无阻断问题",
        ...rows.flatMap(([name,v])=>[
          name+"　"+v.score+" 分",
          Object.entries(v.scores).map(([axis,value])=>axis+" "+value).join("　"),
          v.evidence || [v.front,v.oblique,v.profile].join("\n"), "建议　"+v.advice
        ]),
        "验收批次　"+report.revision, "GLB SHA-256　"+report.sha256
      ].join("\n");
    }
    const design=report.design || report.attempts[0].design;
    const {geometry,iou} = report.attempts.at(-1);
    const percent = x => (x * 100).toFixed(1) + "%";
    return [
      ...(report.rig ? [
        "骨骼绑定 · "+report.rig.bones+" 根骨骼　"+report.rig.quads.toLocaleString("zh-CN")+" 个四边面　最多 4 个权重",
        ...(report.rig.motion ? motionReport(report.rig.motion) : []),
        ...Object.values(report.rig.actions||{}).map(a=>a.label+"连续动作 · "+(a.last+1)+" 帧 · 最大锁脚偏移 "+
          a.footMM.toFixed(2)+" mm · 裤面交叉 "+a.crossings+" 帧 · 单帧最多 "+a.flags+" 条异常边"),
        "原始蒙皮抽测 · 各姿势下长度超过 1 mm 的躯干、衣物和腿部边相对静止的范围。局部压缩和拉伸需结合白模检查。",
        ...Object.entries(report.rig.tests).map(([label,rows])=>{
          const values=Object.values(rows);
          return label+"　"+Math.round(Math.min(...values.map(x=>x[0]))*100)+"% – "+Math.round(Math.max(...values.map(x=>x[3]))*100)+"%";
        }),
        "造型审核针对绑定前的定稿，以下为原模型记录。"
      ]:[]),
      ...(report.reason ? ["未通过 · "+report.reason] : []),
      ...(design ? ["造型方案　"+design.design,"保留特征　"+design.preserve,
        "造型参考　"+(design.reference || "本次角色定稿与解剖要点")] : []),
      ...report.attempts.flatMap((a,i)=>[
        "第 "+(i+1)+" 轮实际参数　"+(Object.keys(a.fit||{}).length ? JSON.stringify(a.fit) : "默认"),
        ...Object.entries(a.geometry.topology||{}).map(([part,op])=>
          (part==="Torso"?"肩臂":"短裤")+"融合　交界点 "+op.cut_vertices+"　局部翻边 "+op.flips+
          "　最大位移 "+op.displacement_mm+" mm"),
        ...(a.repair ? [a.repair.actor+"　"+a.repair.design,
            ...(a.repair.preserve ? ["保留　"+a.repair.preserve] : []),
            a.repair.executed ? "下一轮参数　"+JSON.stringify(a.repair.applied) : "未执行重复修改"] : [])
      ]),
      ...report.attempts.flatMap(({identity},i)=>{
        if(!identity)return [];
        const vote=identity.review;
        const labels={spacing:"虹膜中心距",eye_y:"眼线高度",iris_w:"虹膜宽",iris_h:"虹膜高",canthus:"眼尾高差",lash_w:"睫毛跨度",lip_w:"嘴角间距",lip_y:"唇线位置"};
        const fmt=v=>Number.isFinite(v)?(100*v).toFixed(1)+"%":"未检出";
        return ["第 "+(i+1)+" 轮 · 角色还原度　"+(vote?vote.score+" 分　":"")+(identity.approved?"通过":"退回"),
          "正面测量　定稿 → 模型（占头高比例）",
          ...Object.entries(identity.target).map(([k,v])=>(labels[k]||k)+"　"+fmt(v)+" → "+fmt(identity.measured[k])+
            (identity.failed.includes(k)?"　偏差超限":"")),
          ...(vote?.profile_measurements?.length===2 ? [
            "侧面测量　定稿 → 模型（头高 360 像素）",
            ...Object.entries(vote.profile_measurements[0]).map(([k,v])=>k+"　"+v+" → "+vote.profile_measurements[1][k]+" 像素")
          ]:[]),
          ...(vote?[Object.entries(vote.scores).map(([k,v])=>k+" "+v).join("　"),
                    "正面　"+vote.front,"40°　"+vote.oblique,"90°　"+vote.profile,"建议　"+vote.advice]:[])];
      }),
      ...(report.attempts.some(a=>a.specialists) ? ["专项通过条件　均分 ≥ 85　单项 ≥ 75　无严重问题"] : []),
      ...[...report.attempts].reverse().flatMap((item,i) => {
        if(!item.specialists) return [];
        return Object.entries(item.specialists).sort((a,b)=>a[1].score-b[1].score).flatMap(([key,result])=>[
          "第 "+(report.attempts.length-i)+" 轮 · "+(regions[key]||key)+"　"+result.score+" 分　"+(result.approved?"通过":result.blocking?"结构问题或证据不足":"需返修"),
          Object.entries(result.scores).map(([name,score])=>name+" "+score).join("　"),
          result.evidence,
          "修改建议　"+result.advice
        ]);
      }),
      ...(geometry.trunk?.fused_shorts ? [
        "肩臂与躯干已融合，短裤共用连续网格　足弓最低抬升 "+Math.min(...Object.values(geometry.feet).map(f=>f.arch_height_mm))+" mm"
      ]:[]),
      ...(geometry.trunk?.upper_shorts_overlap_mm != null ? [
        "足底中段相对支撑点最低抬升　"+Math.min(...Object.values(geometry.feet).map(f=>f.arch_height_mm))+
        " mm　裤片上半部最小搭接　"+geometry.trunk.upper_shorts_overlap_mm+" mm"
      ]:[]),
      ...(geometry.eyes ? ["双眼抽测最小值　"+Object.entries({globe_sag_mm:"眼球弧高",lid_cover_mm:"睑缘覆盖深度",brow_socket_mm:"眉弓至眼窝深度差"}).map(([k,label])=>
        label+" "+Math.min(...Object.values(geometry.eyes).map(e=>e[k])).toFixed(1)+" mm").join("　")] : []),
      "全身轮廓重合度（IoU）　" + ["0","40","90"].map(a => a + "° " + percent(iou[a])).join("　"),
      ...(geometry.cheek_bend_deg == null ? [] : ["白模折转角　眶周皮肤 " + geometry.cheek_bend_deg.toFixed(1) + "°　口周至下巴 " + geometry.mouth_bend_deg.toFixed(1) + "°"]),
      ...(geometry.ears ? ["双耳抽测　耳根相接截面占比最低 " +
        percent(Math.min(...Object.values(geometry.ears).map(e=>e.root_fraction))) +
        "　耳窝深度最小 " + Math.min(...Object.values(geometry.ears).map(e=>e.concha_mm)).toFixed(1) + " mm"] : []),
      "非相邻三角面交叉 " + (geometry.self_intersections ?? "未检查") + "　开口边 " + geometry.open_edges + "　悬空部件 " + geometry.detached.length +
      "　最大衣物穿透抽测 " + Math.max(...Object.values(geometry.protrusion_mm)) + " mm" +
      "　最小左右间距 " + Math.min(...Object.values(geometry.midline_gap_mm)) + " mm",
      ...report.attempts.map((item,i) => "第 " + (i+1) + " 轮　" +
        (item.vision ? (item.vision.approved ? "整体造型通过 · " : "AI 退回 · ") + item.vision.note : ["本地检查退回", ...(item.local_issues || [])].join(" · ")))
    ].join("\n");
}

el("modelClose").onclick = () => dialog.close();
dialog.onclose = () => { ticket++; viewer?.clear(); };
window.openFigure = async (body, head, name, target, rebuild = false) => {
  const current = ++ticket;
  const keys = {body, head};
  const selector = el("modelVersion");
  selector.hidden = true;
  selector.onchange = null;
  el("modelSave").textContent = "原始 GLB";
  el("modelSave").title = "导出当前定稿，临时摆姿不写入文件";
  el("modelPrompts").onclick = () => window.showAgentLog(head,name,true);
  if (!dialog.open) dialog.showModal();
  viewer?.clear();
  el("modelAudit").open = false;
  el("quadSave").onclick=async()=>{
    el("quadSave").disabled=true;
    try {
      const file=await studio("model_quads",keys);
      if(ticket===current)notice.textContent="四边面已导出到下载文件夹 · "+file;
    } catch(e) {
      if(ticket===current)notice.textContent=String(e);
    } finally {el("quadSave").disabled=false;}
  };
  el("modelReport").textContent = "";
  el("modelTitle").textContent = name + (body ? " · 3D 模型" : " · 3D 模型（原全身定稿）");
  el("modelBuild").textContent = "重新静态精修";
  el("modelBuild").hidden = !body;
  el("modelBuild").disabled = el("modelSave").disabled = true;
  el("modelTools").hidden = true;
  el("modelChecks").textContent = "Sculta · 建模与质量检查";
  notice.textContent = rebuild ? "正在准备静态精修与验收…" : "正在载入模型…";
  el("modelBuild").onclick = body ? () => window.openFigure(body,head,name,target,true) : null;
  el("modelSave").onclick = async () => {
    el("modelSave").disabled = true;
    try {
      const file = await studio("model_export",keys);
      if (ticket === current) notice.textContent = "已保存到下载文件夹 · " + file;
    } catch(e) {
      if (ticket === current) notice.textContent = String(e);
    } finally {
      if (ticket === current) el("modelSave").disabled = false;
    }
  };
  try {
    let state = await studio(rebuild ? "model_start" : "model_state", keys);
    if (rebuild) document.dispatchEvent(new Event("model-started"));
    if (ticket !== current) return;
    const waiting = rebuild || state.model_busy;
    while (state.model_busy) {
      notice.textContent = state.model_note + " · 可关闭窗口，任务会在后台继续";
      await new Promise(resolve => setTimeout(resolve, 1400));
      if (ticket !== current) return;
      state = await studio("model_state", keys);
      if (ticket !== current) return;
    }
    const failed = waiting && state.model_status !== "ready";
    if (state.versions?.length) {
      selector.replaceChildren(...state.versions.map(v=>new Option(v.label,v.id)));
      selector.value = state.revision;
      selector.disabled = false;
      selector.hidden = false;
      selector.onchange = async () => {
        selector.disabled = true;
        try {
          await studio("model_select", {...keys, revision:selector.value});
          document.dispatchEvent(new Event("model-selected"));
          if (ticket === current) await window.openFigure(body,head,name,target);
        } catch(e) {
          if (ticket !== current) return;
          selector.value = state.revision;
          selector.disabled = false;
          notice.textContent = "未切换定稿 · "+String(e);
        }
      };
    }
    const isStatic = state.revision?.startsWith("static-");
    el("modelBuild").hidden = !body || isStatic;
    const rejection = isStatic || (state.revision && !waiting && state.model_status === "ready") ? null : await studio("model_rejection",keys);
    if (ticket !== current) return;
    if (rejection) {
      el("modelChecks").textContent = "本轮未通过 · 查看专项评分和返修记录";
      el("modelReport").textContent = describe(rejection);
      el("modelAudit").open = true;
    }
    if (!state.model_ready) throw Error(state.model_note || "请重新建模");
    const report = await studio("model_info",keys);
    if (ticket !== current) return;
    if (state.revision && state.revision !== report.revision) throw Error("定稿已切换，请重新打开");
    keys.source = report.sha256;
    const {geometry,ratios,vision,specialists} = report.attempts.at(-1);
    el("modelReport").textContent = (rejection ? "最近一次建模未通过\n" + describe(rejection) + "\n当前保留的模型\n" : "") +
      (vision ? describe(report) : "旧版模型已通过本地检查。重新建模后可查看 AI 造型审核。");
    const error = Math.max(...Object.values(ratios).map(v=>Math.abs(v-1)))*100;
    el("modelChecks").textContent = `${vision ? "AI 通过" : "本地检查"} · Sculta · ${geometry.triangles.toLocaleString("zh-CN")} 三角面 · ${geometry.parts} 个闭合部件 · 抽样宽度最大中位偏差  ${(Math.ceil(error*10)/10).toFixed(1)}%` +
      (report.attempts.length > 1 ? ` · 已返修 ${report.attempts.length-1} 次` : "");
    if (specialists) el("modelChecks").textContent = "眼部 "+specialists.eyes.score+" 分 · 耳部 "+specialists.ears.score+" 分 · "+el("modelChecks").textContent;
    else el("modelChecks").textContent = "旧版 · 未做眼耳专项 · "+el("modelChecks").textContent;
    if (specialists && Object.keys(specialists).length===8)
      el("modelChecks").textContent = "8 项通过 · "+el("modelChecks").textContent;
    const identity=report.attempts.at(-1).identity;
    if (identity?.review) el("modelChecks").textContent = "角色还原度 "+identity.review.score+" 分 · "+el("modelChecks").textContent;
    if (rejection) el("modelChecks").textContent = "最新建模未通过 · 当前保留 "+report.revision+" · "+el("modelChecks").textContent;
    if (isStatic) {
      const a = report.attempts.at(-1);
      el("modelChecks").textContent = "静态专项全部通过 · 脸型 "+a.face_shape.score+" 分 · 角色还原度 "+identity.review.score+
        " 分 · "+geometry.triangles.toLocaleString("zh-CN")+" 三角面 · 查看验收记录";
      el("modelSave").textContent = "导出静态 GLB";
    }
    viewer ||= createViewer();
    const bytes = await window.__TAURI__.core.invoke("model_bytes",keys);
    if (ticket !== current) return;
    const model = await new GLTFLoader().parseAsync(bytes,"");
    if (ticket !== current) return;
    viewer.show(model,target === "head",report.rig,async pose=>{
      notice.textContent="正在保存当前姿势…";
      try{
        const file=await studio("model_pose",{...keys,source:report.sha256,pose});
        if(ticket===current)notice.textContent="姿势已保存到下载文件夹 · "+file;
      }catch(e){
        if(ticket===current)notice.textContent="姿势导出失败 · "+String(e);
      }
    },async (label,pattern,active)=>{
      notice.textContent="";
      const request = {...keys, source: report.sha256};
      const {token} = await studio("action_start", {...request, label, pattern});
      while (ticket === current && active()) {
        const {busy} = await studio("action_state", {token});
        if (ticket !== current || !active()) return;
        if (!busy) {
          const bytes = await window.__TAURI__.core.invoke("model_bytes", {...request, token});
          return {bytes, token};
        }
        await new Promise(resolve => setTimeout(resolve, 500));
      }
    });
    if(report.rig){
      el("modelChecks").textContent=(rejection?"最新建模未通过 · 保留原模型 · ":"")+
        report.rig.bones+" 根骨骼 · "+report.rig.quads.toLocaleString("zh-CN")+" 个四边面 · "+
        Object.keys(report.rig.tests).length+" 组试姿 · 造型 8 项通过 · 查看检查记录";
    }
    el("modelSave").disabled = false;
    el("modelTools").hidden = false;
    notice.textContent = failed ? "已保留原模型 · " + state.model_note : "";
  } catch (error) {
    if (ticket === current) {
      notice.textContent = "模型未载入 · " + String(error);
      if (el("modelSave").disabled) el("modelChecks").textContent = "建模需复核";
    }
  } finally {
    if (ticket === current) el("modelBuild").disabled = !body;
  }
};
