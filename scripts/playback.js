import {stitch,sewOutput} from "./pattern.mjs";
import {actions,openTrack} from "./sequence.mjs";

const el=id=>document.getElementById(id);
const pressed=(node,on)=>node.setAttribute("aria-pressed",String(on));

const titles={overall:"全身总审",armChain:"上肢联动",shoulder:"肩膀",underarm:"腋下人体",axilla:"腋下衣缘",
  elbow:"手肘",wrist:"手腕",fingers:"手指",chain:"下肢联动",hip:"髋部",thigh:"大腿肌群",patella:"髌骨与膝前",
  knee:"膝窝",calf:"小腿",achilles:"跟腱",ankle:"脚踝",arch:"足弓",toes:"脚趾"};

function panelReport(upper,before){
  const card=document.createElement("details"),label=document.createElement("summary");
  label.textContent="腋后外鼓与斜向折角 · 保持阶段";
  card.append(label);
  const stages={skin:"蒙皮",cut:"裁片",sculpt:"雕刻",stress:"应力",seam:"缝合",final:"回放"};
  for(const side of ["L","R"]){
    const row=upper.back[side],start=before?.[side],p=document.createElement("p");
    const metric=(k,unit)=> (start?start[k].toFixed(2)+" → ":"")+row[k].toFixed(2)+unit;
    p.textContent=(side==="L"?"左侧":"右侧")+"　外鼓 "+metric("bulgeMM"," mm")+
      "\n斜向折角 P95　"+metric("bias95","°")+"\n纵向折角 P95　"+metric("vertical95","°")+
      "\n第 41 帧各工序的外鼓与斜向折角";
    for(const r of upper.traces.filter(r=>r.frame===41))
      p.textContent+="\n"+stages[r.stage]+"　"+r[side].bulgeMM.toFixed(2)+" mm · "+r[side].bias95.toFixed(2)+"°";
    card.append(p);
  }
  const note=document.createElement("p");
  note.textContent=(before?"箭头左侧是本次几何返修前的读数。":"")+"外鼓按衣片上下缘之间的后向偏移测量。斜向折角取两种斜向采样的第 95 百分位。";
  card.append(note);
  return card;
}

function renderVisual(visual,limb,upper){
  const box=el("visualReview");
  box.replaceChildren();
  delete box.dataset.pass;
  if(upper?.back)box.append(panelReport(upper,visual?.beforeBack));
  if(!visual){
    box.prepend("AI 审核未完成 · 仅显示几何复检结果");
    return;
  }
  const {history,selected,approved,blocked}=visual;
  const rounds=visual.repairRounds??(history.length-1);
  const budget=visual.repairLimit&&rounds<=visual.repairLimit?rounds+"/"+visual.repairLimit:rounds;
  const counted=history[selected].poseEvidence&&visual.repairLimit;
  const title=document.createElement("strong");
  box.dataset.pass=String(approved);
  title.textContent="多角度 AI 审核 · "+(approved?"通过":"待修");
  box.prepend(title);
  const summary=document.createElement("small");
  const votes=Object.values(history[selected].verdict);
  summary.textContent="3 个阶段 × 4 个视角 · "+votes.filter(v=>v.approved).length+"/"+votes.length+
    " 项通过 · 当前"+history[selected].stage+
    (counted?" · 含首轮 "+(rounds+1)+"/"+(visual.repairLimit+1)+" 轮":" · 自动返修 "+budget+" 轮")+
    (blocked.length?" · 几何退回 "+blocked.length+" 次":"")+
    (!approved&&visual.stop?" · "+visual.stop:"");
  title.after(summary);
  if(visual.calibration){
    const info=document.createElement("details"),caption=document.createElement("summary");
    const fit=visual.calibration,report=history[selected].stress;
    caption.textContent="应力参考标定 · "+(report?"当前预览已应用":"保留原轨道");
    info.append(caption);
    const data=document.createElement("p");
    data.textContent="肌肉　"+fit.muscle+"\n上衣　"+fit.fabric+
      "\n网格应变估算，超出试验应变时取边界值。"+
      (report?"全程限幅 "+(100*report.clamped/report.samples).toFixed(1)+"%":"");
    const names={bflh:"股二头肌长头",semimem:"半膜肌",semiten:"半腱肌",
      axial:"沿肌纤维压缩",cross:"横向压缩",course:"横列拉伸",wale:"纵行拉伸"};
    for(const [key,law] of Object.entries(fit.laws)){
      data.textContent+="\n"+names[key]+"　"+law.kPa.toFixed(2)+" kPa · "+law.count+" 个试验点";
    }
    data.textContent+="\n以上为过原点拟合的等效模量。";
    info.append(data);box.append(info);
  }
  if(limb){
    const chosen=history[selected],issues=Object.keys(chosen.verdict).filter(k=>!chosen.verdict[k].approved);
    const note=document.createElement("small");
    note.textContent=(upper?"上肢五区、下肢九区":"下肢九区")+"与交界复检"+(limb.pass&&upper?.pass!==false?"通过":"未通过")+" · "+
      (issues.length?"待修 "+issues.map(k=>titles[k]).join("、"):"全部通过");
    summary.after(note);
    if(upper){
      const checks=document.createElement("details"),cap=document.createElement("summary");
      cap.textContent="上肢伸缩与指根复检";
      checks.append(cap);
      for(const side of ["L","R"]){
        const row=upper[side],p=document.createElement("p");
        p.textContent=(side==="L"?"左臂":"右臂")+"　"+Object.keys(row.seams).length+" 组交界边"+
          "\n五指根部最大漂移 "+Math.max(...row.rootMM).toFixed(3)+" mm";
        for(const [key,g] of Object.entries(row.groups))
          p.textContent+="\n"+titles[key]+"　"+(100*g.min).toFixed(1)+"% – "+(100*g.max).toFixed(1)+"%";
        checks.append(p);
      }
      const text=document.createElement("p");
      text.textContent="百分比为动作中边长与站姿边长之比，包含蒙皮形变。手指使用局部网格弯曲。";
      checks.append(text);box.append(checks);
    }
    const details=document.createElement("details"),caption=document.createElement("summary");
    caption.textContent="膝窝折角溯源与返修记录";
    details.append(caption);
    const stages={rest:"静态",skin:"蒙皮",physics:"软组织",shape:"膝窝塑形",brush:"局部雕刻",
      fine:"肌腱细化",helper:"辅助关节",material:"材料应力",pose:"姿态校正",stress:"应力调整",final:"回放"};
    if(chosen.poseEvidence){
      const a=chosen.poseEvidence.audit, t=document.createElement("p");
      t.textContent="膝窝网格 · "+a.vertices+" 顶点，"+a.triangles+" 个三角面，边长中位数 "+a.spacingMM[2].toFixed(2)+" mm"+" · "+(a.pass?"拓扑检查通过":"需复查");
      details.append(t);
    }
    const evidence=chosen.poseEvidence;
    if(evidence?.probes?.[41]){
      const info=document.createElement("p"),probe=evidence.probes[41];
      info.textContent="第 41 帧 · "+probe.strips+" 个纵向采样点，折转增量最高的 5% 均值 "+probe.stages.final.tail.toFixed(2)+"°。"+
        "以下为减弱单道工序后的估计改善量，负值表示可能加重。\n"+
        Object.entries(probe.effects).map(([key,v])=>stages[key]+" "+v.benefit.toFixed(2)+"°").join("　");
      if(evidence.boundary)info.textContent+="\n边界约束在 "+evidence.boundary.frames+" 帧中保护了 "+evidence.boundary.vertices+" 个范围外顶点。";
      details.append(info);
    }
    for(const row of chosen.trace.filter(t=>t.frame===41)){
      const text=document.createElement("p");
      text.textContent=(row.side==="L"?"左膝":"右膝")+" · 第 41 帧"+
        (row.source?" · 优先检查"+stages[row.source]:"")+"\n"+
        Object.entries(row.bends).map(([k,v])=>stages[k]+" "+v.toFixed(1)+"°").join(" → ");
      details.append(text);
    }
    for(const h of history){
      const text=document.createElement("p");
      text.textContent=h.stage+(h.veto.length?" · 退回，"+h.veto.map(k=>titles[k]).join("、")+"否决":"")+
        (h.rechecked.length?"\n局部与相邻复检　"+h.rechecked.map(k=>titles[k]).join("、"):"");
      const mapped=h.poseEvidence?.projection;
      if(mapped){
        const groups=mapped.summary;
        text.textContent+="\n第 41 帧反投影　"+(mapped.valid?"已定位":"可见证据不足")+
          " · 上缘 "+groups.upper.count+" · 下缘 "+groups.lower.count+" · 后斜夹点 "+groups.pinch.count+
          " · 内外侧腱缘候选点 "+groups.inner.count+" / "+groups.outer.count;
        if(mapped.valid)text.textContent+="\n下缘亮度反差　回放 "+groups.lower.visible.toFixed(2)+
          " · 三角面法线对照 "+groups.lower.fan.toFixed(2);
        if(mapped.appearance){
          const {side,oblique,rear,medial}=mapped.appearance;
          const value=x=>x==null?"—":x.toFixed(2);
          text.textContent+="\n双光照夹点响应（侧面、后斜、正后、内侧）　"+
            [side,oblique,rear,medial].map(v=>value(v.pinch)).join(" / ")+
            "\n正后腱缘响应　内侧 "+value(rear.inner)+" · 外侧 "+value(rear.outer);
          if(h.verification?.render)text.textContent+="\n"+h.verification.render.reason+
            " · 可见修复面以外变化 "+h.verification.render.outside+" 像素";
          for(const [key,v] of Object.entries(h.visibility??{}))
            text.textContent+="\n"+titles[key]+"　变化 "+v.changed+" 像素 · 区外 "+v.outside+
              " · 独立 "+v.reads.absolute+" / 对照 "+(v.reads.comparison??"—");
        }
        if(h.poseEvidence.normalBasis==="posed-fan-v2")
          text.textContent+="\n按变形后三角面重算法线，膝外顶点保持锁定";
      }
      const motionEvidence=h.poseEvidence?.probes?.["41"]?.surface?.kinematics;
      if(motionEvidence){
        const {angles,skin,lengths}=motionEvidence;
        text.textContent+="\n保持帧关节局部转角　髋、膝、踝 "+
          [angles.hip,angles.knee,angles.ankle].map(a=>a.toFixed(1)+"°").join(" / ")+
          "\n上内、上外、下内、下外路径缩短　"+
          [lengths.inner,lengths.outer,lengths.calfInner,lengths.calfOuter].map(p=>(100*p.shortening).toFixed(1)+"%").join(" / ")+
          "\n线性与双四元数蒙皮差异　"+skin.samples+" 点均方根 "+skin.rmsMM.toFixed(2)+" mm（仅用于诊断）";
      }
      const muscle=h.poseEvidence?.probes?.["41"]?.surface?.muscle?.actual;
      if(muscle?.pinchMM!=null){
        text.textContent+="\n保持帧夹点弦高　"+muscle.pinchMM.toFixed(3)+" mm · "+muscle.samples+" 个材料点";
        const test=h.verification?.muscle;
        if(test?.peaks)text.textContent+="\n腱峰相对两侧抬升　内侧 "+test.peaks.inner.gainMM.toFixed(2)+
          " mm · 外侧 "+test.peaks.outer.gainMM.toFixed(2)+" mm · 峰位纵向差 "+test.peakOffsetMM+" mm";
        const vol=h.poseEvidence.volume;
        if(vol)text.textContent+="\n体积复核　"+vol.frames+" 帧 · 局部净变化最大 "+vol.peakMM3.toFixed(3)+" mm³";
        if(h.protectedScores&&Object.keys(h.protectedScores).length)
          text.textContent+="\n邻区分数下降，拒绝采纳　"+Object.keys(h.protectedScores).map(k=>titles[k]).join("、");
      }
      const surface=h.poseEvidence?.probes?.["41"]?.surface?.actual;
      if(surface)text.textContent+="\n保持帧　法向偏差 "+surface.normal.toFixed(3)+" mm · 局部折痕 "+surface.chord.toFixed(3)+" mm · 横沟 "+surface.ridge.toFixed(3)+" mm";
      for(const [key,entry] of Object.entries(h.attribution??{}))
        text.textContent+="\n"+titles[key]+"　"+entry.reason;
      for(const [key,vote] of Object.entries(h.verdict))if(vote.reads&&Object.keys(vote.reads).length>1)
        text.textContent+="\n"+titles[key]+"　独立 "+vote.reads.absolute.score+
          (vote.reads.blind?" · 盲复核 "+vote.reads.blind.score:"")+
          (vote.reads.comparison?" · 对照 "+vote.reads.comparison.score:"")+(vote.disputed?" · 判定分歧，保留否决":"");
      if(h.diagnosis){
        const d=h.diagnosis;
        if(d.analysis)text.textContent+="\n修模师复盘　"+d.analysis;
        const owner=d.owner??"knee";
        text.textContent+="\n"+titles[owner]+"复盘　"+d.reason+"\n最近 "+d.scores.length+" 轮　"+d.scores.join(" → ")+
          " 分\n工序　"+d.method+" · 本轮 "+h.verdict[owner].score+" 分";
        if(h.verification){
          const result=h.verification;
          if(result.appearance)text.textContent+="\n双光照检查　"+result.appearance.reason;
          if(result.before!=null)text.textContent+="\n纵向折转　"+result.before.toFixed(2)+"° → "+result.after.toFixed(2)+"°";
          text.textContent+="\n"+(result.effective?"缺陷减轻且无否决":"未验证为有效调整");
        }
      }
      for(const plan of h.plans??[])for(const [key,t] of Object.entries(plan))
        text.textContent+="\n"+titles[key]+"　"+t.reason;
      details.append(text);
    }
    box.append(details);
  }
  const brushes={
    hip:{cuffTurn:"支撑侧裤口卷边",hip:"髋后支撑",cuffEase:"裤口收平",rim:"裤缘收拢",outerHem:"裤口外角内卷",cornerTuck:"支撑侧裤缘内收",rollTip:"裤口末端内卷",frontFacing:"裤口前片回卷"},thigh:{thigh:"肌腹起伏",muscleBlend:"肌腹平滑过渡"},patella:{patella:"髌骨起伏"},
    arch:{arch:"足弓上提"},ankle:{ankle:"踝骨起伏"},calf:{calf:"小腿隆起"},achilles:{achilles:"跟腱起伏"},toes:{toes:"趾端上抬"},
    knee:{poseGuard:"膝上区域保护",poseShear:"腘窝斜向滑移",poseWeight:"辅助关节权重",poseArc:"转动半径",poseTissue:"软组织跟随",poseBase:"基础塑形",poseBed:"窝底深度",poseOuter:"外侧腱",poseInner:"内侧腱",poseTilt:"两侧高低差",poseSpan:"腱缘宽度",poseGlide:"滑移",poseFair:"曲率平滑",poseCalf:"小腿肌腹",poseThigh:"大腿肌腹",hingeScale:"屈膝平面分区",hingeDepth:"屈曲线",hingeCord:"双腱峰",hingeSlide:"小腿滑移",railScale:"斜向雕刻行程",crestHeight:"双腱起伏",headHeight:"肌腹上沿",crestBalance:"内外侧错位",longJoin:"延长肌腹衔接",medialCord:"内侧腱峰",ringShear:"沿腿围滑移",ringTurn:"环线转向",cordGap:"腱间分离",kneeArc:"曲面弧度",kneeFair:"网格折点分散",kneeSling:"膝后曲面重塑",fibreProfile:"纵向腱束",spreadTissue:"沿腿长分散压缩",
      archSupport:"上下肌腹承托",deltaFair:"蒙皮位移平滑",splitCords:"双腱分区",foldContact:"屈膝接触区承托",guidedCords:"按网格间距拟合腱缘",pinchPad:"夹点承托",pitInset:"窝心浅凹",tendonStagger:"内外腱峰错位",calfJoin:"小腿上缘过渡",tendonSweep:"腱缘展开",cordLift:"腱峰抬升",calfLift:"腓肠肌支撑",foldGlide:"斜向滑移",pitDepth:"窝底深度",soften:"柔化折角",hollow:"膝窝错位过渡",foldSpread:"腱缘分散",tendonArc:"肌腱弧度",flexContour:"屈膝轮廓",pitBlend:"屈膝曲面平滑",cordBlend:"腱缘曲面平滑",cordRelief:"肌腱与肌腹起伏",groove:"错开横沟",fan:"肌腱分散",crease:"斜向折线",oblique:"斜向屈曲",compression:"压缩分散",slip:"表层滑移"},
    shoulder:{shoulder:"三角肌支撑"},underarm:{underarm:"腋后收束"},elbow:{elbow:"肘后支撑"},
    wrist:{wrist:"腕部体积"},fingers:{digitCurl:"末节追加弯曲",digitTiming:"追加时差",fingers:"指端弯曲",webbing:"掌指过渡",settle:"收指节奏",proportion:"动作指长校正",palmArc:"掌缘弧度",fanGrip:"掌指衔接",looseFist:"放松半握",pinkyTuck:"小指近节收拢",fingerLag:"分指错时放松"},
    axilla:{backEase:"外鼓回收",bias:"斜向平滑",contour:"后片收省",weft:"余量分配",flex:"张力平滑"}
  };
  for(const [key,name] of Object.entries(titles)){
    const active=history[selected].verdict[key];
    if(!active)continue;
    const group=document.createElement("details"),heading=document.createElement("summary");
    heading.textContent=name+"　"+active.score+" 分 · "+(active.approved?"通过":"待修");
    group.append(heading);
    for(const [i,h] of history.entries()){
      const vote=h.verdict[key],text=document.createElement("p");
      text.textContent=h.stage+(i===selected?" · 当前":"")+(vote.reused?" · 画面相同":"")+" · "+vote.score+" 分\n"+
        vote.observations.map((note,j)=>(j+1)+". "+note).join("\n")+
        (vote.issue?"\n返修建议　"+vote.issue:"");
      const applied=Object.entries(brushes[key]??{})
        .filter(([id])=>h.strokes[id])
        .map(([id,label])=>label+" "+h.strokes[id].toFixed(2));
      if(applied.length)text.textContent+="\n本轮累计调整量（相对强度）　"+applied.join(" · ");
      group.append(text);
    }
    box.append(group);
    if(active.issue&&!limb){
      const note=document.createElement("small");
      note.textContent=active.issue;
      summary.after(note);
    if(upper){
      const checks=document.createElement("details"),cap=document.createElement("summary");
      cap.textContent="上肢伸缩与指根复检";
      checks.append(cap);
      for(const side of ["L","R"]){
        const row=upper[side],p=document.createElement("p");
        p.textContent=(side==="L"?"左臂":"右臂")+"　"+Object.keys(row.seams).length+" 组交界边"+
          "\n五指根部最大漂移 "+Math.max(...row.rootMM).toFixed(3)+" mm";
        for(const [key,g] of Object.entries(row.groups))
          p.textContent+="\n"+titles[key]+"　"+(100*g.min).toFixed(1)+"% – "+(100*g.max).toFixed(1)+"%";
        checks.append(p);
      }
      const text=document.createElement("p");
      text.textContent="百分比为动作中边长与站姿边长之比，包含蒙皮形变。手指使用局部网格弯曲。";
      checks.append(text);box.append(checks);
    }
    }
  }
}

function renderReview({visual,limb,upper,regions,baseline,repairs,released,locks,shape,mass,study,shells,material,drape,clothing,ccd}){
  renderVisual(visual,limb,upper);
  const rows=el("regionReport");
  rows.replaceChildren();
  el("reviewTitle").textContent="几何复检通过 · 返修 "+repairs+" 轮";
  for(const [key,label] of [["foldAngle","膝窝折转角"],["armhole","腋下衣缘折角"],["turn","膝窝侧面转折"],["waist","腰部松量"],["seat","臀部松量"],["top","上衣松量"],["profile","侧面弦高"],["gap","裤口离身"],["pit","膝窝凹陷"],["notch","膝窝中心凹陷"],["pleat","裤褶深度差"],["knee","膝前轮廓"],["thigh","肌群起伏"],["hem","裤口起伏"]]){
    if(!regions[key])continue;
    if(regions[key].unit==="°"){
      for(const item of regions[key].values){
        const row=document.createElement("div"),values=document.createElement("b");
        const before=baseline?.[key]?.values.find(v=>v.side===item.side);
        values.textContent=(before?before.hold.toFixed(1)+"° → ":"")+item.hold.toFixed(1)+"°";
        row.append((item.side==="L"?"左":"右")+label,values);
        rows.append(row);
      }
      continue;
    }
    const mean=r=>(r.values.reduce((total,v)=>total+v.hold,0)/r.values.length).toFixed(2);
    const row=document.createElement("div"),values=document.createElement("b");
    values.textContent=(baseline?mean(baseline[key])+" → ":"")+mean(regions[key]);
    row.append(label,values);
    rows.append(row);
  }
  const soft=Object.values(regions).some(r=>r.values.some(v=>v.advisory));
  const back=clothing?.pieces?.find(p=>p.name==="Bandeau"&&p.pieces===3);
  el("repairNote").textContent=(back?"上衣前片与左右后片 · "+back.stitches+" 个缝合点。":"")+"连续碰撞检测 · "+ccd.intervals+" 段，风险 "+ccd.failures.length+" 段。腋下折角越小，衣缘越平滑。毫米项取"+(locks==="LR"?"双腿均值":"抬起的左腿")+"。松量为相对原版衣物的外扩中位数。膝窝侧面两项取自 6 和 12 mm 半弦。"+
    (soft?"膝窝部分读数低于旧版造型参考，已交由多视角复核。":"")+
    (clothing?"全衣 "+clothing.triangles.toLocaleString()+" 面 · 自交峰值 "+clothing.maxCrossings+" 对 · 接触修正 "+clothing.contacts+" 次。":"")+
    (shape.pleat<1?"裤褶已减弱并复检。":"")+
    study.engine+" · 按角色骨长和围度缩放。估重 "+mass.toFixed(1)+" kg，地面反力与肌力为估算值。"+
    (drape?"裤腿自由节点 "+drape.free.toLocaleString()+" 个。":"")+
    "整衣 "+Object.values(shells).reduce((n,s)=>n+s.vertices,0).toLocaleString()+" 顶点 · "+shells.Shorts.hz+" Hz。"+
    (material.pass?"织纹对比度 "+(100*material.contrast).toFixed(1)+"% · 已通过。":"")+
    (released?"裤脚后侧拉伸超限，已减弱后侧褶皱。":"");
}

// A seek reads the same simulated state as uninterrupted playback. The clock
// advances in seconds, so missed display refreshes never change the physics.
export function playback(motion,load,render,enter,exit,selectFrame){
  const bar=el("clipSeek"),button=el("clipPlay"),loop=el("clipLoop"),speed=el("clipSpeed");
  const status=el("clipStatus"),buttons=[el("clipLift"),el("clipSquat")];
  let generation=0,track=null,index=0,playing=false,request=0,previous=0,time=0;
  function pause(){
    cancelAnimationFrame(request);
    playing=false;
    button.textContent=track&&index===track.info.summary.last?"重播":"播放";
  }
  function show(i){
    const {label,fps,last,locks}=track.info.summary;
    const row=track.show(i);
    index=i;
    bar.value=i;
    el("clipTime").textContent=(i/fps).toFixed(2)+" / "+(last/fps).toFixed(2)+" 秒";
    el("clipIndex").textContent=row.phase+" · 第 "+(i+1)+" 帧";
    const {quads,hamstrings,patella,cuff}=row.dynamics.L;
    el("clipStats").textContent=[
      ...(row.fabric.back?["腋后外鼓　左 "+row.fabric.back.L.bulgeMM.toFixed(1)+" · 右 "+row.fabric.back.R.bulgeMM.toFixed(1)+" mm",
        "斜向折角 P95　左 "+row.fabric.back.L.bias95.toFixed(1)+"° · 右 "+row.fabric.back.R.bias95.toFixed(1)+"°"]:[]),
      "左膝窝折转 "+row.regions.L.foldAngle.toFixed(1)+"°",
      ...(row.fabric.armhole?["腋下衣缘折角　左 "+row.fabric.armhole.L.toFixed(1)+"° · 右 "+row.fabric.armhole.R.toFixed(1)+"°"]:[]),
      "侧面弦高 "+row.regions.L.profile.toFixed(2)+" mm · 裤口离身 "+row.regions.L.gap.toFixed(2)+" mm",
      ...(row.fabric.stress?[
        "左膝后平均压应力估算　"+(row.fabric.stress.L.axial?.meanKPa??0).toFixed(2)+" kPa（沿肌纤维）",
        ...(row.fabric.stress.panel?["后片受拉处均值　横 "+(row.fabric.stress.panel.course?.meanKPa??0).toFixed(1)+
          " · 纵 "+(row.fabric.stress.panel.wale?.meanKPa??0).toFixed(1)+" kPa"]:[])
      ]:[]),
      "左膝净伸展力矩 "+row.dynamics.L.moment.toFixed(1)+" N·m",
      "左腿 · 肌力估算",
      "股四头肌 "+quads.force.toFixed(0)+" N · 腘绳肌 "+hamstrings.force.toFixed(0)+" N",
      "髌骨滑移 "+patella.slideMM.toFixed(1)+" mm · 转角 "+(patella.pitch*180/Math.PI).toFixed(1)+"°",
      "膝窝 "+row.regions.L.pit.toFixed(2)+" mm · 裤褶差 "+row.regions.L.pleat.toFixed(2)+" mm",
      ...(cuff?["裤脚加密层抬升 "+cuff.maxMM.toFixed(2)+" mm"]:[]),
      (locks==="LR"?"双脚":"右脚")+"偏移 "+row.footMM.toFixed(2)+" mm",
      "肌肉滞后 "+row.lagMM.toFixed(2)+" mm",
      "衣褶高度 "+row.foldMM.toFixed(2)+" mm",
      "局部边长 "+Math.round(row.min*100)+"% – "+Math.round(row.max*100)+"%",
      "异常边 "+row.flags+" · 穿插 "+row.crossings+" · 全衣自交 "+row.fabric.intersections
    ].join("\n");
    selectFrame({clip:label,index:i,token:track.token});
    render();
  }
  function tick(now){
    if(!playing)return;
    const {fps,last}=track.info.summary;
    if(previous)time+=(now-previous)*Number(speed.value)/1000;
    previous=now;
    if(time>=last/fps){
      if(loop.getAttribute("aria-pressed")!=="true"){show(last);pause();return;}
      time%=last/fps;
    }
    const i=Math.min(last,Math.floor(time*fps));
    if(i!==index)show(i);
    request=requestAnimationFrame(tick);
  }
  function play(){
    if(index===track.info.summary.last)show(0);
    time=index/track.info.summary.fps;
    previous=0;
    playing=true;
    button.textContent="暂停";
    request=requestAnimationFrame(tick);
  }
  function seek(i){
    show(Math.max(0,Math.min(track.info.summary.last,i)));
    pause();
  }
  function clear(){
    generation++;
    pause();
    track?.dispose();
    track=null;
    el("clipControls").hidden=el("clipExit").hidden=true;
    el("stillEditor").hidden=false;
    status.textContent="";
    buttons.forEach(b=>pressed(b,false));
  }
  async function start(label){
    const id=++generation;
    pause();
    track?.dispose();
    track=null;
    enter();
    el("clipControls").hidden=el("stillEditor").hidden=true;
    el("clipExit").hidden=false;
    status.textContent="正在载入"+label+"，首次使用需模拟、AI 审图和局部返修。关闭窗口后仍会继续计算。";
    buttons.forEach((b,i)=>pressed(b,actions[i]===label));
    try{
      const result=await load(label,pattern,()=>id===generation);
      if(id!==generation||!result)return;
      track=openTrack(result.bytes,motion);
      track.token=result.token;
      const {last,fps,crossings,flags}=track.info.summary;
      renderReview(track.info.summary);
      bar.max=last;
      status.textContent=(last+1)+" 帧 · "+fps+" fps · "+
        (crossings?crossings+" 帧穿插":flags?"存在异常伸缩":"未检出衣身穿插");
      el("clipControls").hidden=false;
      show(0);
      if(!el("posePanel").hidden)play();
    }catch(e){
      if(id!==generation)return;
      clear();exit();
      status.textContent="动作未载入 · "+String(e);
    }
  }
  clear();
  let pattern=null,fileId=0;
  const file=el("patternFile"),note=el("patternStatus"),reset=el("patternReset");
  note.textContent="";reset.hidden=true;
  function change(spec,name){
    clear();exit();
    pattern=spec;reset.hidden=!pattern;
    note.textContent=spec?name+" · "+spec.pieces.length+" 片，选择动作后重新求解":"已恢复默认裁片";
  }
  reset.onclick=()=>change(null);
  el("patternLoad").onclick=()=>file.click();
  file.onchange=async()=>{
    const input=file.files[0];file.value="";
    if(!input)return;
    const ticket=++fileId;
    try{
      if(input.size>262144)throw Error("文件过大，最多 256 KB");
      const spec=JSON.parse(await input.text());
      if(ticket!==fileId)return;
      sewOutput(stitch(spec));
      if(!motion.bones[spec.bone]?.isBone)throw Error("请选择有效的绑定骨骼");
      change(spec,input.name);
    }catch(error){
      if(ticket===fileId)note.textContent="裁片未更换 · "+error.message;
    }
  };
  speed.value="1";
  pressed(loop,true);
  buttons.forEach((b,i)=>b.onclick=()=>start(actions[i]));
  button.onclick=()=>playing?pause():play();
  el("clipBack").onclick=()=>seek(index-1);
  el("clipNext").onclick=()=>seek(index+1);
  bar.oninput=()=>seek(Number(bar.value));
  loop.onclick=()=>pressed(loop,loop.getAttribute("aria-pressed")!=="true");
  el("clipExit").onclick=()=>{clear();exit();};
  return {pause,dispose(){
    clear();
    for(const b of [...buttons,button,loop,el("clipExit"),el("clipBack"),el("clipNext")])b.onclick=null;
    fileId++;file.onchange=reset.onclick=el("patternLoad").onclick=null;
    bar.oninput=null;
  }};
}
