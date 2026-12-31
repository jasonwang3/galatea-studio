"""Evidence contracts for the motion director. No scoring or approval here."""
from hashlib import sha256
import json
import math

from limb_director import STAGES, TITLES

# Actual operator output and mechanism. A failed operator cannot be tried
# again merely under a different method name.
NODES = {"skin":"binding", "helper":"binding", "physics":"tissue", "shape":"model",
         "brush":"sculpt", "fine":"sculpt", "material":"tissue",
         "stress":"surface", "pose":"deformation"}
FOLD = ("夹点","夹痕","尖","横沟","横折","折痕","硬折","横带","断层","夹角","横纹","折点",
        "集中","硬线","机械","勒痕","切痕","块状","折线","凹沟","夹挤","折带")
RELIEF = ("圆弧","过平","偏浅","层次不足","不明显","偏匀","偏平")
SPREAD = {"soften","kneeFair","kneeArc","cordBlend","pitBlend","foldSpread","hollow",
          "oblique","compression","slip","flexContour","tendonArc"}


def classify(vote):
    text = vote.get("issue","")
    if any(k in text for k in FOLD):
        return "fold"
    if any(k in text for k in RELIEF):
        return "relief"
    return "unknown"


def initial(shape, row=None):
    """Seed the new baseline from a verified same-mesh trace, never its grade."""
    controls = {k:v for k,v in shape["sculpt"].items() if not k.startswith("repair_")}
    controls["repairVersion"] = 26
    if row and classify(row["verdict"]["knee"]) == "fold":
        samples = {s["frame"]:s["bends"] for s in row.get("trace",[]) if s["side"]=="L"}
        b = samples.get(41,{})
        if all(all(k in samples.get(i,{}) for k in ("shape","physics")) for i in (22,41)):
            # The original skin peak can disappear during tissue relaxation.
            # Only damp extra shaping when the turn returns in both phases.
            if min(samples[i]["shape"]-samples[i]["physics"] for i in (22,41))>=4:
                controls["repair_shape"] = round(min(.8,1-b["physics"]/b["shape"]),4)
        if b.get("pose",0)-b.get("stress",0)>=4 and "stress" in b:
            controls["fitGain"] *= round(max(.15,1-(b["pose"]-b["stress"])/5),4)
    return dict(shape,sculpt=controls)


def signal(row):
    return row.get("poseEvidence",{}).get("probes",{}).get("41",{})


def attribution(current,diagnosis):
    findings={}
    for key in current["veto"]:
        issue=current["verdict"][key]
        if issue.get("disputed"):
            reason="独立评分与复核跨过通过线，保留否决"
        elif diagnosis.get("protected") and diagnosis["owner"]=="knee" and key=="hip":
            reason="髋部及裤口轨道未变，不能认定为髋部网格退化，保留画面否决"
        else:
            reason="需要复核可见缺陷，保留否决"
        findings[key]=dict(reason=reason,changedPixels=current["pixels"][key])
    return findings


def compare_surface(before,after):
    # The 0.01 mm deadband covers quantization. It only governs promotion
    # of a proposed fix. It never grants a visual or geometric approval.
    delta={}
    worse=[]
    for frame in ("22","41","62"):
        a,b=before[frame],after[frame]
        fields=lambda x:dict(normal=x["normal"],chord=x["chord"],ridge=x["ridge"],**x["regions"])
        vals=fields(b)
        for key,x in fields(a).items():
            if not math.isfinite(x+vals[key]) or vals[key]>x+.01:
                worse.append(frame+"/"+key)
        delta[frame]=round(a["loss"]-b["loss"],5)
    improved=not worse and delta["41"]>.01 and max(delta["22"],delta["62"])>.01
    return dict(deltaMM=delta,regressions=worse,improved=improved)


def surfaces(row):
    probes=row.get("poseEvidence",{}).get("probes",{})
    return {f:probes[f]["surface"]["actual"] for f in ("22","41","62")
            if probes.get(f,{}).get("surface",{}).get("actual")}


def volume_ok(report):
    pose=report.get("kneePose") or {}
    if pose.get("repairVersion") not in (29,30,31) or not report.get("shape",{}).get("sculpt",{}).get("targetNormal"):
        return True
    audit=pose.get("volume",{})
    # Quantized playback has 4-micron coordinate steps. Bound the total
    # signed volume drift of the patch to 0.005 mL in every frame.
    return (audit.get("frames")==report.get("last",-1)+1 and audit.get("frames",0)>0 and
            0<=audit.get("peakMM3",math.inf)<=5)


def muscle_response(parent,trial=None):
    evidence={"pass":False,"stages":{}}
    for f in ("22","41","62"):
        old=parent.get("probes",{}).get(f,{}).get("surface",{}).get("muscle",{})
        new=(trial.get("probes",{}).get(f,{}).get("surface",{}).get("muscle",{}).get("actual")
             if trial is not None else old.get("predicted"))
        before=old.get("actual")
        if not before or not new or not before.get("samples") or before["samples"]!=new.get("samples"):
            return evidence
        if any(not isinstance(x,(float,int)) or not math.isfinite(x)
               for x in (before.get("pinchMM"),new.get("pinchMM"),new.get("volumeMM3"))):
            return evidence
        delta=before["pinchMM"]-new["pinchMM"]
        evidence["stages"][f]=dict(before=before["pinchMM"],after=new["pinchMM"],delta=round(delta,5))
        if delta<-.01 or abs(new["volumeMM3"])>5:
            return evidence
        if f=="41":
            peaks=new.get("peaks") or {}
            a,b=peaks.get("inner",{}),peaks.get("outer",{})
            if any(type(v.get(k)) not in (float,int) or not math.isfinite(v[k])
                   for v in (a,b) for k in ("gainMM","heightMM")):
                return evidence
            if min(a["gainMM"],b["gainMM"])<.1:
                return evidence
            evidence["peakOffsetMM"]=b["heightMM"]-a["heightMM"]
            evidence["peaks"]=peaks
            if evidence["peakOffsetMM"]<6:
                return evidence
    evidence["pass"]=evidence["stages"]["41"]["delta"]>.02 and evidence["stages"]["22"]["delta"]>.01
    return evidence


def sampling_defect(history,selected,blocked):
    """Identify the obsolete nearest-ring solve by its two-phase curvature rise
    and the thigh judge's observed hard transition. Allow only one migration.
    """
    if selected!=0 or len(history)!=2 or blocked:
        return False
    base,trial=history
    if base.get("strokes",{}).get("repairVersion")!=29 or trial.get("strokes",{}).get("volumeResample"):
        return False
    if trial.get("diagnosis",{}).get("node")!="targetSurface" or trial.get("basedOn")!=selected:
        return False
    verdict=trial.get("verdict",{}).get("thigh",{})
    if "thigh" not in trial.get("veto",[]) or not any(
            term in verdict.get("issue","") for term in ("硬痕","硬折","断层","折线","尖折")):
        return False
    if trial.get("verification",{}).get("targetMismatch") or base["verdict"]["knee"].get("disputed"):
        return False
    for f in ("22","41"):
        values=[r.get("poseEvidence",{}).get("probes",{}).get(f,{}).get(
            "stages",{}).get("final",{}).get("tail") for r in history]
        if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in values) or values[1]<=values[0]+1:
            return False
    return True


def interpolation_plan(row,proposal,detail,forecast):
    # Keep the original anatomical goals and use an equal-distance
    # discretization only when it predicts a reduction in curvature.
    def stop():
        return None,dict(node="sampling",reason="等距采样未验证夹点、体积和折转改善，停止修形")
    if not proposal:
        return stop()
    probes=row["poseEvidence"]["probes"]
    samples={}
    for f in ("22","41","62"):
        z=forecast.get(f)
        if not z or z["reference"]!=probes[f]["surface"]["reference"] or z["actual"]!=probes[f]["surface"]["actual"]:
            return stop()
        samples[f]=dict(surface=z)
    muscle=muscle_response(dict(probes=samples))
    validation=compare_surface(surfaces(row),{f:v["surface"]["project"] for f,v in samples.items()})
    if not muscle["pass"] or not validation["improved"] or forecast["41"]["forecast"]>=probes["41"]["stages"]["final"]["tail"]:
        return stop()
    if row["strokes"].get("repairVersion")==31:
        basis=motion_basis(row["poseEvidence"])
        if not basis or any(forecast[f]["kinematics"]!=probes[f]["surface"]["kinematics"] for f in forecast):
            return None,dict(node="motionBasis",reason="缺少同姿态路径缩短与绑定证据，暂停返修")
        if detail.get("spike"):
            spike=detail["spike"]
            hold=forecast["41"]
            if (spike["vertex"] not in hold.get("faceIds",[]) or
                    not (0<=hold.get("focusTurn",math.inf)<spike["before"]) or
                    not hold["forecast"]<spike["previous"]):
                return None,dict(node="pitTrace",reason="审图命中面与工序折点不匹配或没有改善，停止返修")
            return dict(proposal,volumeResample=1),dict(detail,node="pitTrace",basis=basis,
                controls=dict(detail["controls"],volumeResample=1),prediction=validation,muscle=muscle,
                method="沿命中三角面的纵向环线约束折转",reason="膝窝曲面处理峰值与侧面凹点重合，复核绑定和双光照",
                forecast={f:v["forecast"] for f,v in forecast.items()},focusTurn=hold["focusTurn"],faceIds=hold["faceIds"])
        return dict(proposal,volumeResample=1),dict(detail,node="guidedPaths",basis=basis,
            controls=dict(detail["controls"],volumeResample=1),prediction=validation,muscle=muscle,
            method="分侧路径驱动与纵向约束",reason="四条路径均在保持期缩短，按内外侧路径分别调整腱缘与肌腹，复核四视角",
            forecast={f:v["forecast"] for f,v in forecast.items()})
    if proposal.get("crestRelease"):
        return dict(proposal,volumeResample=1),dict(detail,node="crestRelease",
            controls=dict(detail["controls"],volumeResample=1),prediction=validation,muscle=muscle,
            method="内侧腱峰沿腱缘下移，分散体积补偿",reason="同一三角面内侧凹陷增强且紧邻新增腱峰，避开凹陷并锁定边界整圈",
            forecast={f:v["forecast"] for f,v in forecast.items()})
    if row["strokes"].get("repairVersion") in (30,31):
        return dict(proposal,volumeResample=1),dict(detail,node="visibleAnatomy",
            controls=dict(detail["controls"],volumeResample=1),prediction=validation,muscle=muscle,
            method="按双光照夹点和腱缘响应重建膝后曲面",reason="以四视角深度与明暗共同定位压缩区，锁定边界法线",
            forecast={f:v["forecast"] for f,v in forecast.items()})
    return dict(proposal,volumeResample=1),dict(detail,node="volumeInterpolation",
        controls=dict(detail["controls"],volumeResample=1),prediction=validation,muscle=muscle,
        method="等距插值与肌腹体积重建",reason="按材料坐标插值肌腹压力，保持原曲面并限制纵向折痕",
        forecast={f:v["forecast"] for f,v in forecast.items()})


def guard_neighbours(prior,current):
    # A score drop can come from a different reading of a shared image.
    # It blocks promotion without assigning a geometric cause to that region.
    losses={}
    for k,old in prior["verdict"].items():
        if k=="knee":
            continue
        vote=current["verdict"][k]
        if vote["score"]<old["score"] or vote["reads"]["absolute"]["score"]<old["reads"]["absolute"]["score"]:
            losses[k]=[old["score"],vote["score"]]
    current["protectedScores"]=losses
    current["veto"]=sorted(set(current["veto"])|set(losses))


def result(parent, current, diagnosis):
    key=diagnosis["owner"]
    old,new=(r["verdict"][key] for r in (parent,current))
    out=dict(owner=key, beforeScore=old["score"], afterScore=new["score"],
             imageChanged=old["sha256"]!=new["sha256"],veto=current.get("veto",[]))
    if key=="knee":
        a,b=(signal(r)["stages"]["final"]["tail"] for r in (parent,current))
        out.update(before=a,after=b,measuredImprovement=b<a-.05)
    out["effective"]=bool(out["imageChanged"] and not out["veto"] and
                          (new["approved"] or (new["score"]>old["score"] and out.get("measuredImprovement",True))))
    if parent["strokes"].get("repairVersion") in (27,28,29,30,31):
        if key=="knee":
            trial=compare_surface(surfaces(parent),surfaces(current))
            out.update(surface=trial,measuredImprovement=trial["improved"])
            if parent["strokes"].get("repairVersion") in (29,30,31):
                out["muscle"]=muscle_response(parent["poseEvidence"],current["poseEvidence"])
                out["measuredImprovement"] &= out["muscle"]["pass"]
        scores=[v["reads"]["absolute"]["score"] for v in (old,new)]
        out.update(absolute=scores)
        out["effective"]=bool(out["imageChanged"] and not out["veto"] and not new.get("disputed") and
                              (new["approved"] or new["score"]>old["score"]) and
                              (new["approved"] or scores[1]>scores[0]) and out.get("measuredImprovement",True))
    return out


def plan(history,selected,blocked,hand_plan):
    """Return a proposal or a persistent stop. References always share a parent."""
    row=history[selected]
    rejected=[k for k,v in row["verdict"].items() if not v["approved"]]
    attempts=[r for r in history+blocked if r.get("diagnosis")]
    used={r["diagnosis"].get("node") for r in attempts if not r.get("verification",{}).get("effective")}
    # A region-specific failure count must survive unrelated successes.
    def failures(key):
        return [r for r in attempts if r["diagnosis"].get("owner")==key and
                not r.get("verification",{}).get("effective")]
    spike=surface_spike(history,selected,blocked)
    collision=crest_collision(history,selected,blocked) or bool(spike)
    migration=sampling_defect(history,selected,blocked) or collision
    audit=dict(parent=row["stage"],pending=rejected,excluded=sorted(k for k in used if k))
    def stop(detail,route="diagnosis"):
        return None,dict(audit,reason=detail,node=route)
    def propose(owner,node,method,controls,detail):
        vote=row["verdict"][owner]
        if spike and node=="volumeInterpolation":
            controls=dict(controls,pitFocus=spike["vertex"])
            audit["spike"]=spike
        elif collision and node=="volumeInterpolation":
            controls=dict(controls,crestRelease=1)
            audit["sourceStage"]=history[-1]["stage"]
            audit["knot"]=view_signature(history[-1])["medial"]["peaks"][0]
        if migration and node=="volumeInterpolation":
            controls=dict(controls,volumeResample=1)
        new=dict(row["strokes"],**controls)
        if new in [r["strokes"] for r in history+blocked]:
            return stop("计算后的修复参数与已有记录重复")
        return new,dict(audit,owner=owner,node=node,method=method,issue=vote["issue"],
                        image=vote["sha256"],advice=vote["strokes"],controls=controls,
                        reason=detail,scores=[r["verdict"][owner]["score"] for r in history[-6:]])
    calibrated=row["strokes"].get("repairVersion") in (27,28,29,30,31)
    if row["strokes"].get("repairVersion") in (30,31):
        previous=history[-1].get("verification",{}).get("render")
        if previous and not collision:
            if previous["outside"]:
                return stop("保护区画面出现未解释变化，退回表面法线检查","shading")
            if not previous["pass"]:
                return stop(previous["reason"],"appearance")
            if history[-1].get("veto"):
                return stop("分区审核否决，缺少新的独立修复依据","review")
        if "knee" in rejected and not view_signature(row):
            return stop("缺少可信的多角度可见面，停止自动修形","appearance")
    if calibrated:
        result=history[-1].get("verification",{})
        if result.get("targetMismatch"):
            return stop("曲面误差已下降，但"+result["appearance"]["reason"]+"，退回目标曲面评价","target")
        for key in ("fingers","hip","knee"):
            if key in rejected and row["verdict"][key].get("disputed"):
                audit.setdefault("disputed",[]).append(key)
        if not migration and history[-1].get("attribution"):
            for key,entry in history[-1]["attribution"].items():
                if key=="hip" and history[-1]["diagnosis"]["owner"]=="knee":
                    return stop(entry["reason"],"review")
    focus_knee=row["strokes"].get("repairVersion") in (30,31) and "knee" in rejected
    for key in (() if migration or focus_knee else ("fingers","hip")):
        if key in audit.get("disputed",[]):
            continue
        if key not in rejected or failures(key):
            continue
        vote=row["verdict"][key]
        if not vote.get("strokes") or not vote.get("issue","").strip():
            continue
        if key=="fingers":
            edits=hand_plan(history,selected,blocked)
            if edits and any(k in vote["issue"] for k in ("屈","伸","弯","直","收势","同步","蜷","僵","握")):
                return propose(key,"upper","独立修正指末与时序",edits,"手指审图与分指控制参数一致")
        if key=="hip" and "裤" in vote["issue"] and "outerHem" in vote["strokes"]:
            old=row["strokes"].get("outerHem",0)
            new=max(0.,min(1.,old+vote["strokes"]["outerHem"]))
            if new!=old:
                return propose(key,"garment","调整裤口外角",dict(outerHem=new),"衣缘退回裁片节点，锁定全部人体网格")
    if "knee" not in rejected:
        return stop("没有能独立定位并安全修改的责任节点 · "+"、".join(TITLES[k] for k in rejected))
    if "knee" in audit.get("disputed",[]):
        return stop("膝窝独立审核与复核结论相反，暂停自动修形","review")
    vote=row["verdict"]["knee"]
    family=classify(vote)
    misses=failures("knee")
    same=[r for r in misses if r["diagnosis"].get("family")==family]
    audit.update(family=family,failures=len(misses),rediagnosed=len(misses)>=2)
    if len(same)>=3:
        return stop("同类缺陷已连续验证失败三次，禁止继续同类修形")
    if len(misses)>=2:
        shared=set(misses[-1].get("veto",())) & set(misses[-2].get("veto",()))
        if shared-{"knee"}:
            return stop("重复触发相邻否决，暂停膝窝操作并复核区域证据 · "+"、".join(TITLES[k] for k in sorted(shared)),"review")
    evidence=row.get("poseEvidence",{})
    if not evidence.get("audit",{}).get("pass"):
        return stop("网格或权重检查失败，退回重拓扑和绑定节点","topology")
    sample=signal(row)
    if not sample or not vote.get("strokes") or family=="unknown":
        return stop("缺少对应工序测量、明确缺陷或有方向的审核建议")
    controls=vote["strokes"]
    signs=[v for k,v in controls.items() if k in SPREAD]
    if family!="fold" or not signs or sum(signs)<=0:
        return stop("没有支持减弱尖折的同向证据，不能从轮廓平淡推断应加深哪条腱")
    if calibrated:
        projected=row["strokes"].get("repairVersion") in (28,29,30,31)
        if projected:
            mapping=evidence.get("projection",{})
            if mapping.get("image")!=vote["sha256"] or not mapping.get("valid"):
                return stop("缺少匹配的可见面或横沟、夹点及肌腱轨迹，退回图像定位","projection")
            if row["strokes"].get("repairVersion") in (29,30,31):
                if "targetNormal" in row["strokes"] or (not migration and used.intersection({"targetSurface","volumeInterpolation","visibleAnatomy","crestRelease","guidedPaths","pitTrace"})):
                    if history[-1].get("protectedScores"):
                        return stop("邻区降分，已拒绝候选。无新的肌腹定位依据，停止重复修形","review")
                    return stop("已验证肌腹挤压与腱峰重建，无新的定位依据，停止重复修形","muscle")
                audit["muscle"]=muscle_response(evidence)
                if not audit["muscle"]["pass"]:
                    return stop("多阶段压缩量或双侧腱峰证据不足，不执行修形","muscle")
            if "targetNormal" in row["strokes"] or (not migration and used.intersection({"targetSurface","volumeInterpolation","visibleAnatomy","crestRelease","guidedPaths","pitTrace"})):
                return stop("已验证当前反投影方案，没有新的缺陷定位依据，停止重复修形","target")
            audit["localization"]=dict(digest=mapping["digest"],groups=mapping["summary"],
                                       normalFault=mapping["normalFault"])
        actual=surfaces(row)
        if len(actual)!=3:
            return stop("三阶段目标曲面证据不完整")
        probes=evidence["probes"]
        options=[]
        audit["predictions"]={}
        for layer,node in [("target","volumeInterpolation" if migration else "targetSurface"),*NODES.items()]:
            if projected and layer!="target":
                continue
            key="targetNormal" if layer=="target" else "repair_"+layer
            if node in used or key in row["strokes"]:
                continue
            if layer=="target":
                predicted={f:probes[f]["surface"]["project"] for f in actual}
            else:
                if any(layer not in probes[f]["effects"] for f in actual):
                    continue
                predicted={f:probes[f]["effects"][layer].get("surface") for f in actual}
            if not all(predicted.values()):
                continue
            check=compare_surface(actual,predicted)
            audit["predictions"][layer]=check
            if check["improved"]:
                options.append((sum(check["deltaMM"].values()),layer,node,key))
        if not options:
            return stop("没有同时改善保持和动态阶段、且各分区无退化的目标曲面方案")
        _,layer,node,key=max(options)
        method="固定目标曲面法向回拟" if layer=="target" else "退回"+STAGES[layer]
        if projected:
            method=("按压缩量重建错位腱峰并约束肌腹体积" if row["strokes"].get("repairVersion") in (29,30,31)
                    else "按可见三角面回拟夹点、横沟与肌腱")
            if mapping["normalFault"]:
                method+="，重算膝后三角面法线"
        audit.update(layer=layer,phase=41,observed=actual["41"],prediction=audit["predictions"][layer])
        return propose("knee",node,method,{key:.6},
                       f"{method}，预测保持帧综合误差降低 {audit['prediction']['deltaMM']['41']:.3f} mm，复查三阶段和相邻区域")
    final=sample["stages"]["final"]
    if final["tail"]<1:
        return stop("保持帧未测得足够的异常折转，停止修改")
    # Estimate sensitivity from the measured deformed strip with just that
    # operator's contribution reduced, then verify the real downstream result.
    candidates=[]
    for layer,effect in sample["effects"].items():
        node=NODES.get(layer)
        if not node or node in used or "repair_"+layer in row["strokes"]:
            continue
        gain=effect["benefit"]
        if not math.isfinite(gain) or gain<max(.12,.035*final["tail"]):
            continue
        # After two failures, require corroboration in another active phase
        # as well as an observed rise at the blamed stage.
        phases=[i for i in ("22","62") if evidence["probes"].get(i,{}).get("effects",{}).get(layer,{}).get("benefit",0)>.03]
        if len(misses)>=2 and (not phases or effect["rise"]<=0):
            continue
        candidates.append((gain,layer,phases))
    if not candidates:
        return stop("排除无效方案后，没有可验证的工序能进一步减轻折痕")
    gain,layer,phases=max(candidates)
    amount=round(min(.88,.6*max(signs)+min(.25,gain/final["tail"])),4)
    audit.update(layer=layer,phase=41,corroboration=phases,observed=final,
                 sensitivity=sample["effects"][layer],prediction="tail decreases")
    return propose("knee",NODES[layer],"退回"+STAGES[layer],{"repair_"+layer:amount},
                   f"第 41 帧纵向折转集中在顶点 {final['vertex']}，局部减量估计可改善 {gain:.2f}°")


def fingerprint(key,label,digests,policy):
    return sha256(json.dumps([key,label,digests,policy],sort_keys=True).encode()).hexdigest()


def image_deltas(root,previous,current):
    """Report changed pixels without cropping, replacing, or exempting any review."""
    from PIL import Image,ImageChops
    result={}
    for key,vote in current["verdict"].items():
        old=previous["verdict"][key]
        if old["sha256"]==vote["sha256"]:
            if any(old[k]!=vote[k] for k in ("approved","score","issue","strokes","observations")):
                raise ValueError("相同审图证据存在判定冲突，停止返修")
            result[key]=0
            continue
        with Image.open(root/previous["stage"]/old["image"]) as a, Image.open(root/current["stage"]/vote["image"]) as b:
            if a.size!=b.size:
                raise ValueError("前后审图画幅不匹配")
            red,green,blue=ImageChops.difference(a.convert("RGB"),b.convert("RGB")).split()
            diff=ImageChops.lighter(red,ImageChops.lighter(green,blue))
            result[key]=1-diff.histogram()[0]/(a.width*a.height)
    return result


def repeated_static(attempts,keys):
    """Block a third identical intervention if its specific evidence did not improve."""
    if len(attempts)<3 or not keys:
        return False
    recent=attempts[-3:]
    if any(set(a.get("repair",{}).get("controls",()))!=set(keys) for a in recent[:-1]):
        return False
    issues=[set(a.get("local_issues",())) for a in recent]
    if issues[0] and issues[0]==issues[1]==issues[2]:
        return True
    def failures(a):
        items={k:v.get("score",0) for k,v in (a.get("specialists") or {}).items() if not v.get("approved")}
        identity=a.get("identity") or {}
        if identity.get("review") and not identity.get("approved"):
            items["identity"]=identity["review"]["score"]
        return items
    first,mid,last=map(failures,recent)
    return bool(first and first.keys()==mid.keys()==last.keys() and
                all(max(mid[k],last[k])<=v for k,v in first.items()))


def save_pending(candidate, root, stage, spent, parent):
    """Persist a geometry-approved track only until the complete vote is saved."""
    from pathlib import Path
    dest=Path(root)/"review-pending.bin"
    temp=candidate.parent/"review-pending.bin"
    if dest.is_symlink() or temp.exists() or temp.is_symlink():
        raise ValueError("待审缓存路径异常")
    temp.hardlink_to(candidate)
    temp.replace(dest)
    return dict(stage=stage,spent=spent,parent=parent,digest=sha256(candidate.read_bytes()).hexdigest())


def restore_pending(record, root, candidate, stage, spent, parent, shape, label):
    path=root/"review-pending.bin"
    if (path.is_symlink() or not path.is_file() or record.get("stage")!=stage or
            record.get("spent")!=spent or record.get("parent")!=parent):
        raise ValueError("待审动作与轮次或父版本不一致")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=record.get("digest"):
        raise ValueError("待审动作摘要不符")
    size=int.from_bytes(raw[:4],"little")
    stats=json.loads(raw[4:4+size])["summary"]
    if stats["shape"]!=shape or stats["label"]!=label:
        raise ValueError("待审参数已改变，拒绝沿用旧判定")
    candidate.write_bytes(raw)
    return stats


def rear_bands(path):
    """Read the original, uncropped posterior hold plates at both lights.
    Estimate visible horizontal contrast, not depth or an anatomical score.
    """
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        if im.size!=(1417,3192) or im.mode not in ("RGB","RGBA"):
            return None
        pixels=np.asarray(im)
    result={}
    for light,row in (("main",1),("reverse",7)):
        # Third column, central third of the 352 px tile. Exclude the
        # blue-gray background and silhouette from all three samples.
        rgb=pixels[row*355:row*355+352,710+117:710+235,:3].astype(float)
        mask=rgb[:,:,0]>rgb[:,:,2]
        lum=rgb @ np.array([.2126,.7152,.0722])
        result[light]={}
        for band,start,end in (("upper",58,147),("lower",205,294)):
            peaks=[]
            for step in (5,12,22):
                above,centre,below=[slice(start+i,end+i) for i in (-step,0,step)]
                valid=mask[above]&mask[centre]&mask[below]
                count=valid.sum(axis=1)
                if count.min()<80:
                    return None
                contrast=np.abs(lum[centre]-(lum[above]+lum[below])*.5)
                line=(contrast*valid).sum(axis=1)/count
                peaks.append(dict(offset=step,y=start+int(line.argmax()),contrast=round(float(line.max()),3)))
            result[light][band]=peaks
    return result


def visible_response(root,parent,current):
    """Only test a reported hold-frame groove. Never override a visual veto."""
    old=parent["verdict"]["knee"]
    text=old["issue"]
    if not ("保持" in text and any(word in text for word in ("横沟","横折","横带","横纹"))):
        return None
    plates=[]
    for row in (parent,current):
        vote=row["verdict"]["knee"]
        path=root/row["stage"]/vote["image"]
        if sha256(path.read_bytes()).hexdigest()!=vote["sha256"]:
            raise ValueError("横沟测量与原审图摘要不符")
        plates.append(rear_bands(path))
    if not all(plates):
        return dict(supported=False,reason="正后方图像覆盖不足，无法验证横沟改善")
    before,after=plates
    delta={light:{band:[round(x["contrast"]-y["contrast"],3)
                          for x,y in zip(before[light][band],after[light][band])]
                  for band in before[light]} for light in before}
    # One 8-bit luma level is the minimum repeatable response. Require
    # support at two scales under both lights on the same anatomical band.
    bands=[b for b in ("upper","lower") if all(sum(v>=1 for v in d[b])>=2 for d in delta.values())]
    worse=any(v< -1 for d in delta.values() for a in d.values() for v in a)
    return dict(before=before,after=after,delta=delta,supported=bool(bands) and not worse,
                reason="双光照横沟反差减弱" if bands and not worse else
                       "局部横沟反差加重" if worse else "未在相同位置的两种光照下测到可靠的横沟改善")


def check_projection(root,parent,current):
    result=current["verification"]
    if result["owner"]!="knee":
        return
    response=visible_response(root,parent,current)
    if response is not None:
        result["appearance"]=response
        if not response["supported"]:
            result["effective"]=False
            result["targetMismatch"]=result.get("measuredImprovement",False)


def view_signature(row):
    mapping=row.get("poseEvidence",{}).get("projection",{})
    if not mapping.get("valid") or mapping.get("image")!=row["verdict"]["knee"]["sha256"]:
        return None
    views=mapping.get("appearance",{})
    def positive(x):
        return type(x) in (int,float) and math.isfinite(x) and x>0
    for name in ("side","oblique","rear","medial"):
        v=views.get(name,{})
        if not positive(v.get("pinch")) or v.get("samples",0)<100 or len(v.get("peaks",[]))<2:
            return None
    if not all(positive(views["rear"].get(key)) for key in ("inner","outer")):
        return None
    return views


def anatomy_response(before,after):
    """Test rendered appearance separately from fit and from human-readable scores."""
    if not before or not after:
        return {"pass":False,"reason":"缺少有效的双光照四视角证据"}
    changes={}
    for key in ("oblique","side","medial","rear"):
        a,b=before[key],after[key]
        if abs(a["samples"]-b["samples"])>.1*a["samples"]:
            return {"pass":False,"reason":"可见面积变化过大，停止比较"}
        changes[key]=round(a["pinch"]-b["pinch"],5)
    ridge={k:round(after["rear"][k]-before["rear"][k],5) for k in ("inner","outer")}
    # Never trade an increased pinch in one projection for improvement in another.
    passed=(changes["oblique"]>0 and min(changes.values())>=0 and min(ridge.values())>=0)
    return {"pass":passed,"pinchReduction":changes,"ridgeGain":ridge,
            "reason":"四视角夹点未加重且两侧腱缘保留" if passed else "夹点或腱缘渲染未同步改善，停止重复修形"}


def plate_changes(root,prior,current):
    """Attribute different RGB pixels to the union of visible editable faces.
    Union includes disocclusion. No masked or cropped image is sent for grading.
    """
    import zlib
    import numpy as np
    from PIL import Image
    result={}
    for key,ratio in current["pixels"].items():
        if not ratio:
            continue
        def load(row):
            vote=row["verdict"][key]
            path=root/row["stage"]/vote["image"]
            with Image.open(path) as im:
                rgb=np.array(im.convert("RGB"))
            mask=path.with_suffix(".coverage")
            if mask.is_symlink() or not mask.is_file():
                return rgb,np.zeros(rgb.shape[:2],dtype=bool)
            data=mask.read_bytes()
            if data[:32].hex()!=vote["sha256"]:
                raise ValueError("可见面与审核图摘要不一致")
            return rgb,np.frombuffer(zlib.decompress(data[32:]),dtype=np.uint8).reshape(rgb.shape[:2])!=0
        a,p=load(prior)
        b,q=load(current)
        changed=(a!=b).any(axis=2)
        reads=current["verdict"][key]["reads"]
        result[key]=dict(changed=int(changed.sum()),outside=int((changed & ~(p|q)).sum()),
                         reads={k:v["score"] for k,v in reads.items()})
    return result


def check_render(root,prior,current):
    result=current["verification"]
    if result["owner"]!="knee":
        return
    response=anatomy_response(view_signature(prior),view_signature(current))
    current["visibility"]=visibility=plate_changes(root,prior,current)
    response["outside"]=sum(x["outside"] for x in visibility.values())
    result["render"]=response
    if response["outside"] or not response["pass"]:
        result["effective"]=False


def crest_collision(history,selected,blocked):
    """Only one distinct response to a localised, aggravated medial notch."""
    if len(history)!=2 or selected!=0 or blocked:
        return False
    base,trial=history
    if base.get("strokes",{}).get("repairVersion")!=30 or trial.get("basedOn")!=selected:
        return False
    if trial.get("diagnosis",{}).get("node")!="visibleAnatomy" or trial.get("strokes",{}).get("crestRelease"):
        return False
    check=trial.get("verification",{})
    render=check.get("render",{})
    if (render.get("outside")!=0 or render.get("pass") is not False or check.get("targetMismatch")
            or render.get("pinchReduction",{}).get("medial",0)>=0
            or render.get("ridgeGain",{}).get("inner",0)>=0):
        return False
    vote=trial["verdict"]["knee"]
    if vote.get("approved") or vote.get("disputed") or classify(vote)!="fold":
        return False
    a,b=view_signature(base),view_signature(trial)
    if not a or not b:
        return False
    old,new=(v["medial"]["peaks"][0] for v in (a,b))
    peak=check.get("muscle",{}).get("peaks",{}).get("inner",{})
    return (old["face"]==new["face"] and new["dent"]>old["dent"] and new["u"]<-.35 and
            peak.get("heightMM") is not None and abs(new["h"]-peak["heightMM"])<6)


def motion_basis(pose):
    """A tracked change in path length is required, not a score plateau."""
    contract=pose.get("jointAudit") or {}
    if set(contract.get("legs",{}))!={"L","R"} or not pose.get("audit",{}).get("pass"):
        return None
    from node_knowledge import knee_sources
    if contract.get("lessons")!=knee_sources():
        return None
    probes=pose.get("probes",{})
    phases=[probes.get(f,{}).get("surface",{}).get("kinematics") for f in ("22","41","62")]
    if not all(phases):
        return None
    anchors=phases[0]["anchors"]
    if any(r["anchors"]!=anchors or r["skin"]["samples"]!=20 for r in phases):
        return None
    angles=[r["angles"]["knee"] for r in phases]
    if not angles[1]>max(angles[0],angles[2]):
        return None
    paths={}
    for name in ("inner","outer","calfInner","calfOuter"):
        if len(set(anchors.get(name,())))!=5:
            return None
        values=[r["lengths"][name]["shortening"] for r in phases]
        if not all(math.isfinite(x) for x in values) or values[1]<=max(0,*values[::2]):
            return None
        paths[name]=values
    effects=probes["41"]["effects"]
    sensitive={k:effects[k]["benefit"] for k in ("pitSurface","cordSurface","arcSurface","fairSurface") if k in effects}
    return dict(angles=angles,shortening=paths,operators=sensitive,source=contract["source"],
                lessons=contract["lessons"]["修复"])


def surface_spike(history,selected,blocked):
    """One alternative after path-only feedback. Require repeatable operator
    sensitivity and a side-view hit, then verify triangle incidence in JS."""
    if len(history)!=2 or selected!=0 or blocked:
        return None
    base,trial=history
    if (base.get("strokes",{}).get("repairVersion")!=31 or trial.get("basedOn")!=selected or
            trial.get("diagnosis",{}).get("node")!="guidedPaths"):
        return None
    verification=trial.get("verification",{})
    render=verification.get("render",{})
    if (render.get("outside")!=0 or render.get("pinchReduction",{}).get("side",0)>=0 or
            verification.get("targetMismatch") or not verification.get("measuredImprovement")):
        return None
    vote=trial["verdict"]["knee"]
    if vote.get("approved") or vote.get("disputed") or classify(vote)!="fold":
        return None
    views=view_signature(base)
    if not views:
        return None
    for r in history:
        phases=r["poseEvidence"]["probes"]
        if any(phases[f]["effects"].get("pitSurface",{}).get("benefit",0)<=0 for f in ("22","41")):
            return None
    hold=signal(base)
    peak=hold["stages"]["pitSurface"]
    hit=views["side"]["peaks"][0]
    if (peak["vertex"]!=hold["stages"]["final"]["vertex"] or
            peak["peak"]<=hold["stages"]["material"]["peak"] or
            abs(peak["y"]-hit["h"])>3 or abs(peak["u"]-hit["u"])>.08):
        return None
    return dict(vertex=peak["vertex"],face=hit["face"],stage=trial["stage"],
                before=hold["stages"]["final"]["peak"],previous=signal(trial)["stages"]["final"]["tail"])
