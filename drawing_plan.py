"""Typed repair operations. Bind evidence, execution limits and views before drawing."""
from hashlib import sha256
import json
import math
import re

from PIL import Image
import numpy as np
import sheet_landmarks
import lid_intent

VIEWS = ("正面","斜侧","正侧")
FACE = ("颏底","颧颊","下颌角")
PARTS = (*FACE,"眼睑","鼻部","耳廓","唇部","上面部")
WIDTH_OPS = ("展宽","收窄")
RULE = """另须返回 ops 数组和 locks 字符串数组。ops 是唯一执行依据，每个操作一行，
格式 {"part":"颏底","op":"展宽","views":["正面","斜侧"],"amount":0.7,"detail":"末端向两侧展开"}。
part 仅限颏底、颧颊、下颌角、眼睑、鼻部、耳廓、唇部、上面部。
颏底横向展开（含向两侧稍展）必须用 展宽，缩小时用 收窄，形成短平底另列 压平。
下颌角加强耳下转折用 转角。以上几何操作固定正面和斜侧两个视角，正侧仅核验原投影。
尺寸、轮廓路径、曲面转折分开叙述。颏底展宽与压平分别指定，不用走向代替尺寸。
下颌角的 detail 写明原颌宽内的转折和从耳下到颏部的轮廓走向。颏部作为路径终点时不等于缩小颏底。
不把光影转面写成增加颧宽。一个操作的 detail 只描述这一项，所有实际尺寸变化都必须另有对应的授权操作。
其余明暗、眼裂、耳部等形态一律用 曲面，逐部位合并列出实际需要编辑的视角，每个部位每种操作只列一次。
眼睑曲面操作单独增加 lid 字段，例如 "lid":{"corner":"重建收口","arch_views":[]}。其他部位不加 lid。
若外眦已有下垂短钩且下睑另有一条贴球边缘，用重建收口，在原外眦交会点消解短钩并连续接回实测下睑。须区分真实短钩和单纯投影。
corner 从 回收悬挑、重建收口、内眦收口、局部曲面 四选一。只有外眦长尖片超出实际交会点时才回收悬挑。残余短尖折或夹缝时在原外眦交会点重建上下睑共同收口并消解残余尖折，不能再次缩短眼裂。靠鼻侧的内眦尖片用内眦收口，在原内眦交会点回贴，锁定外眦。detail 写出对象、具体动作和终点。单纯明暗调整用局部曲面，不能替代悬挑修复。
眼部操作默认联动所列全部视角。arch_views 默认为空数组，仅在允许压低上睑中央弧顶且 detail 明确要求时填写对应视角，禁止扩大授权、移动内外眦或调整远眼。与锁定项矛盾时只保留不冲突的操作。
视角只用正面、斜侧、正侧。眼睑、耳廓的曲面操作必须覆盖盲审明确指出的每一个视角，逐部位合并。amount 为允许局部幅度的比例，0.25 到 1，轻微取 0.5，明确取 0.8。
逐一落实所有已确认的缺陷，严禁扩大整体颌宽、移动颏尖、改变唇缝高度和下脸比例。
锁定条件单列到 locks。修法中不能把保持项写成操作。若不能逐项落实或无法分离冲突，返回 uncertain。
fix 只作摘要，执行内容由 ops 生成。"""


def typed(job):
    return (job.get("target")=="head" and job.get("mode")=="full" and job.get("i")==0
            and "drawing_limit" in job and bool(job.get("body_identity")))


def normalize(data):
    items,locks=data.get("ops"),data.get("locks")
    if not isinstance(items,list) or not 1<=len(items)<=24:
        raise ValueError("缺少结构化几何操作")
    if not isinstance(locks,list) or len(locks)>30 or any(not isinstance(c,str) or not c.strip() or len(c)>240 for c in locks):
        raise ValueError("结构化保护项无效")
    commands={}
    seen=set()
    for row in items:
        if not isinstance(row,dict) or set(row)-{"lid"}!={"part","op","amount","detail","views"}:
            raise ValueError("几何操作字段不完整")
        part,op,amount,detail,views=(row[k] for k in ("part","op","amount","detail","views"))
        if (part not in PARTS or op not in ("展宽","收窄","压平","转角","曲面")
                or not isinstance(detail,str) or not detail.strip() or len(detail)>240
                or type(amount) not in (int,float) or not .25<=amount<=1
                or not isinstance(views,list) or not views or any(v not in VIEWS for v in views)
                or len(set(views))!=len(views)):
            raise ValueError("操作部位、方向、幅度或视角无效")
        lid_intent.validate(row)
        if (part,op) in seen:
            raise ValueError("存在重复的几何操作")
        seen.add((part,op))
        if op!="曲面":
            if part!=("下颌角" if op=="转角" else "颏底") or set(views)!=set(VIEWS[:2]):
                raise ValueError("横向塑形只允许正面与斜侧联合执行")
            key={"压平":"平颏","转角":"转角"}.get(op,"颏底")
            if key in commands:
                raise ValueError("颏底宽度方向冲突")
            commands[key]=-1 if op=="收窄" else 1
        if re.search(r"(?:前移|后移|前推|后推|后缩|拉长)(?:侧面)?(?:颏尖|下巴)|颏尖(?:向前|向后|前移|后移)",detail):
            raise ValueError("指令触及已锁定的侧面颏尖")
    return commands


def _width_locked(locks):
    return any(re.search(r"(?:颏底|下巴)(?:的)?(?:横向|横截|末端)?(?:宽度|截宽)|不再展宽",s) for s in locks)


def resolution(data, raw):
    """Synthesize the artist text from the validated rows, never the reverse."""
    import sheet_guard as guard
    commands=normalize(raw)
    ops,locks=raw["ops"],raw["locks"]
    summary=data["fix"]
    text="。".join("、".join(r["views"])+"："+r["part"]+r["op"]+"，"+r["detail"] for r in ops)
    for original in (summary,text):
        request=guard.controls(original)
        if "颏底" in request and commands.get("颏底")!=request["颏底"]:
            raise ValueError("颏底宽度指令与结构化操作不一致")
    if "颏底" in commands and _width_locked(locks) and len(ops)==1:
        raise ValueError("横向操作与颏底宽度锁冲突")
    return dict(data,summary=summary,fix=text,ops=ops,locks=locks)


def lid_plan(lid,last,locks):
    import sheet_guard as guard
    import medial_lid
    targets=medial_lid.editable(last)
    if lid.get("lid",{}).get("corner")==lid_intent.MEDIAL:
        if not targets or set(targets)!=set(lid["views"]) or last.get("unresolved"):
            raise lid_intent.Conflict("内眦收口与核实的缺陷视角不匹配")
        audit=last.get("medial_evidence")
        if audit and (audit.get("decision") not in ("confirmed","changed","partial") or audit["hashes"][-1]!=last["hash"]):
            raise lid_intent.Conflict("内眦跨轮复核证据不足")
    elif targets:
        raise lid_intent.Conflict("鼻侧尖片必须按内眦收口独立规划，不得回收外眦")
    claims=(last.get("blind") or {}).get("surface_issues",[])
    needs=any("眼睑" in guard.locations(m,"head") and lid_intent.overhang_claim(m) for m in claims)
    plan=lid_intent.compile_action(lid,locks,needs)
    if "正面" in plan["arch_views"]:
        _,bounds,separate=lid_intent.arch_limits(locks,"正面")
        if bounds:
            pair=last.get("aperture_check") or {}
            if (not pair.get("source") or not pair.get("measured")
                    or any(q!=pair.get("opening") for q in bounds)
                    or pair["measured"]<=pair["opening"]):
                raise lid_intent.Conflict("正面弧顶下限与本人实测眼裂不符或无收束余量")
            plan.update(arch_floor=pair["opening"],isolate_arch=separate)
    return plan


def bind(job, last, edit, ruling):
    import sheet_guard as guard
    import medial_lid
    ops=ruling["ops"]
    commands=normalize(ruling)
    frozen=sorted(set(last.get("frozen",[])) | set(last.get("local_edit",{}).get("frozen",[])))
    blocked=[r for r in ops if r["part"] in frozen]
    if blocked:
        ops=[r for r in ops if r["part"] not in frozen]
        if not ops:
            raise ValueError("修法触及独立复核要求冻结的部位")
        commands=normalize(dict(ruling,ops=ops))
        edit["deferred"]=[dict(operation=r,reason="独立复核要求冻结该部位") for r in blocked]
    parts=sorted({r["part"] for r in ops})
    routes=last.get("region_routes",[])
    planned={(o["part"],v) for o in ops for v in o["views"]}
    if hold:=medial_lid.held(last):
        if (("眼睑",hold["view"]) in planned or not any(o["part"]=="眼睑" and
                o.get("lid",{}).get("corner")==lid_intent.MEDIAL for o in ops)):
            raise ValueError("正侧内眦存疑，只允许独立修复已确认的内眦")
        edit["medial_hold"]=hold
    confirmed={(r["owner"],r["view"]) for r in routes}
    claims=(last.get("blind") or {}).get("surface_issues",[])
    if not confirmed.issubset(planned):
        raise ValueError("缺少复核指定的部位或视角")
    for route in routes:
        source=(route["region"],route["view"])
        moved={r["claim"] for r in routes if (r["region"],r["view"])==source and r["owner"]!=source[0]}
        independent=any(msg not in moved and source[1] in guard.claim_views(
            msg,source[0],upper=job.get("finding_scope")==2) for msg in claims)
        if source in planned and source not in confirmed and not independent:
            raise ValueError("不得把邻区缺陷修到未变部位")
    if routes:
        edit["review_sites"]=[{k:r[k] for k in ("owner","view","box","id")} for r in routes]
    # A masked region explicitly reported by the blind reviewer must be accounted for.
    for issue in claims:
        named=set(guard.locations(issue,"head",upper=job.get("finding_scope")==2))-set(frozen)
        for name in list(named):
            moved={r["view"] for r in routes if r["region"]==name and r["claim"]==issue and r["owner"]!=name}
            needed=guard.claim_views(issue,name,upper=job.get("finding_scope")==2)-moved
            if hold and name=="眼睑":
                needed.discard(hold["view"])
            if not needed:
                named.remove(name)
                continue
            if name in ("眼睑","耳廓","上面部") or moved or (job.get("finding_scope")==2 and name=="鼻部" and "上面部" in named):
                required=needed if moved or any(v in issue for v in VIEWS) or "三视" in issue or "各视" in issue else set()
                if name not in parts or any((name,v) not in planned for v in required):
                    raise ValueError(name+"返修未覆盖盲审指出的视角")
        if named and not named.intersection(parts):
            raise ValueError("未落实盲审部位 "+"/".join(sorted(named)))
    if len(ops)==1 and "颏底" in commands and _width_locked([*edit["preserve"],*ruling["locks"]]):
        raise ValueError("展宽指令与已继承宽度锁冲突")
    lid=next((r for r in ops if r["part"]=="眼睑"),None)
    if lid:
        compiled=lid_plan(lid,last,[*edit["preserve"],*ruling["locks"]])
        if ruling.get("lid_plan",compiled)!=compiled:
            raise ValueError("仲裁后眼睑动作或视角发生变化")
        edit["lid_plan"]=compiled
        edit["lid_action"]={lid_intent.SURFACE:"surface",lid_intent.MEDIAL:"medial"}.get(compiled["corner"],"retract")
    edit.update(zones=parts,controls=commands,operations=ops,frozen=frozen)
    edit["preserve"]=list(dict.fromkeys(edit["preserve"]+ruling["locks"]))
    edit["geometry_lock"]=edit.get("geometry_lock") or dict(file=last["file"],sha256=last["hash"])
    if blocked:
        edit.pop("whole",None)
        edit.pop("unbounded",None)
    if not edit.get("whole"):
        edit["reasons"]=[r["detail"] for r in ops]


def _plan_width(edit,ref,origin):
    """Keep independent operations, but never leak a blocked axis into the prompt or masks."""
    import chin_fit
    import sheet_guard as guard
    direction=edit["controls"].get("颏底",0)
    if not direction:
        return 0.
    solution=chin_fit.width_solution(ref,origin,edit,direction)
    if _width_locked(edit.get("preserve",[])):
        solution.update(reason="与颏底宽度锁冲突",step=0.)
    edit["width_solution"]=solution
    if not solution["reason"]:
        return solution["step"]
    ops=edit["operations"]
    blocked=next(r for r in ops if r["op"] in WIDTH_OPS)
    active=[r for r in ops if r is not blocked]
    if not active:
        raise ValueError(solution["reason"]+"，没有可独立执行的操作")
    if any("颏底" in guard.controls(r["detail"]) for r in active):
        raise ValueError("其他操作仍依赖冲突的颏底横移，无法独立执行")
    # Keep all source evidence and locks. The affected axis is fixed for
    # this draw only. check_sites must still cover every confirmed site.
    edit.setdefault("deferred",[]).append(dict(operation=blocked,reason=solution["reason"]))
    edit.update(operations=active,controls=normalize(dict(ops=active,locks=[])),
                zones=sorted({r["part"] for r in active}),reasons=[r["detail"] for r in active])
    edit.pop("whole",None)
    edit.pop("unbounded",None)
    return 0.


def strength(edit, op, part=None, view=None, default=1.):
    return next((r["amount"] for r in edit.get("operations",[]) if r["op"]==op
                 and (not part or part==r["part"]) and (view is None or view in r["views"])),default)


def windows(edit, candidates):
    ops=edit.get("operations")
    if not ops and edit.get("review_views"):
        return [w for w in candidates if VIEWS[w[0]] in edit["review_views"].get(w[1],VIEWS)]
    return [w for w in candidates if not ops or any(
        r["part"]==w[1] and VIEWS[w[0]] in r["views"] for r in ops)]


def _hold_lid(job,edit,collision):
    """A measured lid collision must have its actual trajectory to pin."""
    points=[p for p in edit.get("landmarks",[]) if p["part"]=="眼睑"]
    if not any(p["view"]==collision.view and (not collision.side or p["side"]==collision.side) for p in points):
        raise collision
    _hold_local(job,edit,collision,points,[])


def _hold_local(job,edit,collision,points,boxes):
    """Defer one whole operation. Rebuild the rest only with independent evidence."""
    import sheet_guard as guard
    held=collision.part
    if (held not in ("眼睑","耳廓") or not (points or boxes) or not typed(job)
            or edit.get("lid_hold") or edit.get("ear_hold") or edit.get("switch_basis")):
        raise collision
    event=next((e for e in reversed(job.get("events",[])) if e.get("hash")==edit["sha256"]),None)
    if not event or event.get("unresolved"):
        raise collision
    if event.get("fatal"):
        scope=guard.local_veto(job,event)
        if not scope or held in scope:
            raise collision
    ruling=event.get("arbitration",{})
    if ruling.get("decision")!="resolve" or any(q["owner"]==held for q in edit.get("review_sites",[])):
        raise collision
    blocked=[o for o in edit["operations"] if o["part"]==held]
    if len(blocked)!=1 or collision.view not in blocked[0]["views"] or blocked[0] not in ruling.get("ops",[]):
        raise collision
    active=[o for o in edit["operations"] if o["part"]!=held]
    if not active:
        raise ValueError(str(collision)+"，没有可独立执行的操作")
    # Require separate review evidence and a valid direction for every retained
    # operation. Do not turn an unverified instruction into a new repair.
    claims=(event.get("blind") or {}).get("surface_issues",[])
    findings=[*claims,event.get("note",""),event.get("fix","")]
    retained=[]
    dependent="睑|眦|眼角|眼距|眼裂|眼尾|眼球|眼窝|眼眶" if held=="眼睑" else "耳廓|耳屏|耳甲|耳根|耳轮|耳垂|三角窝"
    for op in active:
        part=op["part"]
        if (op not in ruling.get("ops",[]) or part not in (*FACE,"耳廓","眼睑")
                or re.search(dependent,guard.actionable(op["detail"]))):
            raise collision
        support=[text for text in findings if text and part in guard.locations(text,"head",upper=job.get("finding_scope")==2)]
        if not support:
            raise collision
        if part in ("耳廓","眼睑") and not set(op["views"])<={v for q in claims for v in guard.claim_views(q,part,upper=job.get("finding_scope")==2)}:
            raise collision
        retained.append(dict(part=part,op=op["op"],evidence=support[0]))
    key="lid_hold" if held=="眼睑" else "ear_hold"
    edit[key]=dict(view=collision.view,side=collision.side,point=collision.point,reason=str(collision),
                   metrics=collision.metrics,boxes=boxes,landmarks=points,retained=retained)
    edit.setdefault("deferred",[]).append(dict(operation=blocked[0],reason=str(collision)))
    edit.update(operations=active,controls=normalize(dict(ops=active,locks=[])),
                zones=sorted({r["part"] for r in active}),reasons=[r["detail"] for r in active])
    if held=="眼睑":
        edit.pop("lid_action",None)
        edit.pop("lid_plan",None)
    for key in ("landmarks","site_checks","orbit_preview","ear_preview","cartilage_sections",
                "whole","unbounded","checklist"):
        edit.pop(key,None)


def held_pixels(edit,size,frames):
    import sheet_guard as guard
    blocked=np.zeros(size[::-1],bool)
    if hold:=edit.get("medial_hold"):
        l,t,r,b=hold["box"]
        blocked[t:b,l:r]=True
        for i,_,(x,y,u,v),w in guard.masks(size,frames,["眼睑"],"head"):
            if VIEWS[i]==hold["view"]:
                blocked[y:v,x:u]|=w>0
    if edit.get("surface_lock"):
        blocked[edit["surface_lock"]["frame"]["stop"]:]=True
    zones=set(edit.get("frozen",[]))
    for key,part in (("lid_hold","眼睑"),("ear_hold","耳廓")):
        hold=edit.get(key)
        if not hold:
            continue
        zones.add(part)
        for x,y,r,b in hold.get("boxes",[]):
            blocked[y:b,x:r]=True
        for point in hold["landmarks"]:
            (x,y,r,b),w=sheet_landmarks.envelope(point,size)
            blocked[y:b,x:r]|=w>0
    for _,_,(a,b,c,d),w in guard.masks(size,frames,sorted(zones),"head"):
        blocked[b:d,a:c]|=w>0
    return blocked


def exclude_frozen(edit,fields,size,frames):
    """Apply the same exclusions after adaptive expansion before and after generation."""
    if not any(edit.get(k) for k in ("frozen","surface_lock","lid_hold","ear_hold","medial_hold")):
        return fields
    blocked=held_pixels(edit,size,frames)
    return [(i,n,(a,b,c,d),w*(~blocked[b:d,a:c])) for i,n,(a,b,c,d),w in fields]


def repeated_subset(edit,records):
    """A change in a rejected operation alone cannot justify a new draw."""
    def key(rows):
        return sorted((r["part"],r["op"],tuple(sorted(r["views"])),r["amount"],r["detail"].strip())
                      for r in rows)
    return bool(edit.get("deferred")) and any(
        key(edit["operations"])==key(record.get("local_edit",{}).get("operations",[]))
        for record in records)


def _independent_surfaces(job,edit,source,anchor,reason):
    """Defer lower-face controls, leaving only independently supported upper sites."""
    import chin_fit
    import sheet_guard as guard
    if not typed(job):
        raise ValueError(reason)
    event=next((e for e in reversed(job.get("events",[])) if e.get("hash")==edit["sha256"]),None)
    if not event or event.get("unresolved") or (event.get("fatal") and not guard.local_veto(job,event)):
        raise ValueError("缺少原稿独立缺陷依据")
    frame=chin_fit.surface_frame(source)
    if chin_fit.surface_frame(anchor)!=frame:
        raise ValueError("无法证明首稿和上一稿下脸一致")
    issues=(event.get("blind") or {}).get("surface_issues",[])
    active=[]
    deferred=[]
    for op in edit["operations"]:
        part=op["part"]
        views={v for msg in issues for v in guard.claim_views(msg,part,upper=job.get("finding_scope")==2)}
        if (part in ("眼睑","耳廓") and op["op"]=="曲面" and set(op["views"])<=views
                and not re.search("下颌|颏部|颏底|下巴|颌体|唇缝|颏尖",guard.actionable(op["detail"]))):
            active.append(op)
        else:
            deferred.append(dict(operation=op,reason=reason))
    if not active:
        raise ValueError(reason+"，没有可独立定位的眼睑或耳廓修法")
    edit.update(operations=active,zones=sorted({o["part"] for o in active}),
                controls=normalize(dict(ops=active,locks=[])),reasons=[o["detail"] for o in active],
                surface_lock=dict(reason=reason,frame=frame))
    if deferred:
        edit.setdefault("deferred",[]).extend(deferred)
    for key in ("whole","unbounded","width_solution","chin_trace"):
        edit.pop(key,None)
    return frame


def _preview_lids(job,edit,source,frames,pin):
    """Keep an already feasible fit. Replan a diagnosed collision just once."""
    import orbit_patch
    import sheet_guard as guard
    from artist import stage_candidates
    from copy import deepcopy

    base=np.asarray(source)
    if (job.get("head_registration")==3 and edit.get("reconstruction")=="fit"
            and not edit.get("switch_basis") and not edit.get("inherited_solver")):
        for row in edit.get("landmarks",[]):
            if row.get("orbit") and (shape:=orbit_patch.lower_support(row)):
                row["orbit"]["lower_support"]=shape
    if (edit.get("reconstruction")!="fit" or edit.get("switch_basis")
            or not job.get("events") or job["events"][-1].get("local_edit",{}).get("reconstruction")!="fit"):
        return orbit_patch.dry_run(base,edit,frames,pin)
    alternate=deepcopy(edit)
    try:
        return orbit_patch.dry_run(base,edit,frames,pin)
    except sheet_landmarks.LidConflict as collision:
        if collision.point!="收口保护":
            raise
        history=stage_candidates(job,job["i"])
        if len(history)<2:
            raise
        guard._inherit_solver(job,history[-2],history[-1],alternate)
        if not alternate.get("inherited_solver",{}).get("initial_fit"):
            raise
        # No failed trial may leave marks, holds or solver flags on siblings.
        result=orbit_patch.dry_run(base,alternate,frames,pin)
        alternate["inherited_solver"]["conflict"]=str(collision)
        edit.update(alternate)
        return result


def check(job, edit):
    """Fail before a paid draw. Check actual image support and the remaining budget."""
    import sheet_guard as guard
    import chin_fit
    ops=edit.get("operations")
    edit.pop("plan_hash",None)
    if edit.get("facial_planes"):
        import body_face
        body_face.preflight(job,edit)
        return
    if edit.get("skin_lock"):
        import body_skin
        body_skin.check(job,edit)
        edit["plan_hash"]=sha256(json.dumps(edit,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        return
    if not ops:
        # Existing staged skin, body and colour edits use the registered
        # envelopes or the full-sheet alignment validator, never a chin warp.
        with Image.open(guard.source(job,edit)) as im:
            size=im.size
            if edit.get("whole") and not edit.get("geometry_lock"):
                checks=[dict(part="整图",op="原画幅配准",views=list(VIEWS),value=list(size),
                             unit="px",detail=reason) for reason in edit["reasons"] if reason.strip()]
            elif edit.get("chin_anchor"):
                measured=chin_fit.measure(im,job["target"])
                width=chin_fit.width_step(measured,None,edit,edit["controls"].get("颏底",0))
                checks=[dict(part="颏底",op="横移" if width else "锁定截宽",views=list(VIEWS[:2]),
                             value=width or measured["width"],unit="px")]
            else:
                fields=windows(edit,guard.masks(size,guard.frames(im,job["target"]),edit["zones"],job["target"],edit.get("head_fraction",.138)))
                check_sites(edit,fields)
                checks=[]
                for part in edit["zones"]:
                    boxes=[dict(view=VIEWS[i],box=list(box)) for i,n,box,w in fields if n==part and (w>.5).any()]
                    if not boxes:
                        raise ValueError(part+"缺少可执行区域")
                    checks.append(dict(part=part,op="局部融合",views=list(dict.fromkeys(b["view"] for b in boxes)),
                                       value=1,unit="融合权重",boxes=boxes))
        if not checks:
            raise ValueError("没有可执行的返修指令")
        edit["checklist"]=checks
        edit["plan_hash"]=sha256(json.dumps(edit,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        return
    anchor=edit["geometry_lock"]
    with Image.open(guard.source(job,edit)) as im, Image.open(guard.source(job,anchor)) as original:
        if im.size!=original.size:
            raise ValueError("原图与锁定基准不等大")
        source=im.convert("RGB")
        first=source if edit["sha256"]==anchor["sha256"] else original.convert("RGB")
        try:
            ref=chin_fit.measure(source,"head")
            origin=ref if first is source else chin_fit.measure(first,"head")
        except chin_fit.ChinLocationError as exc:
            ref=_independent_surfaces(job,edit,source,first,str(exc))
            dx=0.
        else:
            if edit.get("surface_lock"):
                raise ValueError("生成前颏部定位状态发生变化")
            chin_fit.check_lock(origin,ref,1)
            if ref.get("trace"):
                edit["chin_trace"]=ref["trace"]
            dx=_plan_width(edit,ref,origin)
        ops=edit["operations"]
        frames=guard.frames(im,"head")
        fields=windows(edit,guard.masks(im.size,frames,edit["zones"],"head"))
        spec=job.get("spec") or {}
        traits=spec.get("traits") or {}
        edit["relief_version"]=1
        edit["attribution_version"]=1
        edit["outline_guard"]=2
        # A request to define the angle inside a locked jaw must not open
        # the outline ramp used by explicit chin-width and flattening edits.
        if (job.get("head_registration")==3 and edit.get("geometry_lock")
                and any(o["part"]=="下颌角" for o in ops)
                and not any(o["op"] in (*WIDTH_OPS,"压平") for o in ops)
                and not any(edit.get("controls",{}).get(k) for k in ("颏底","平颏"))):
            edit["fixed_jaw_rim"]=1
        else:
            edit.pop("fixed_jaw_rim",None)
        if any(o["part"]=="耳廓" for o in ops):
            edit["cartilage_fit"]=2
            if job.get("cartilage_registration") in (1,2):
                edit["cartilage_sections"]=job["cartilage_registration"]
        front={o["part"] for o in ops if "正面" in o["views"]}
        if front.intersection(("颧颊","下颌角")) and "唇部" not in front:
            edit["perioral_guard"]=1
        edit.setdefault("reconstruction","fit")
        if edit["reconstruction"]=="residual" and not any(
                r["part"]==o["part"] and set(r["views"]) & set(o["views"])
                for r in edit.get("switch_basis",[]) for o in ops):
            raise ValueError("切换修法缺少可执行的已核验部位")
        edit["angular_planes"]=bool((spec.get("age") or 0)>=25 and
            (traits.get("bone")=="angular" or traits.get("face_shape")=="defined"))
        if edit["angular_planes"]:
            edit["facial_planes"]=1
        if job.get("plane_registration")==1:
            import facial_planes
            edit.pop("section_fit",None)
            edit.pop("subnasal_lock",None)
            facial_planes.local_plan(job,edit,source,ref)
        try:
            if plan:=edit.get("lid_plan"):
                lid=next((o for o in ops if o["part"]=="眼睑"),None)
                if not lid or plan!=lid_plan(lid,job["events"][-1],edit["preserve"]):
                    raise ValueError("预检眼睑动作与已绑定参数不一致")
            points=sheet_landmarks.locate(im,frames,ops)
            if points:
                if job.get("contact_registration")==1:
                    sheet_landmarks.track_ears(source,first,guard.frames(first,"head"),points,ops)
                edit["landmarks"]=points
                for p in points:
                    if p["part"]=="耳廓" and p["view"]=="斜侧":
                        rx,ry=p["rim"]
                        x,y=p["concha"]
                        # Only the tilt left over after the existing local
                        # frame transform affects the branch projection.
                        residual=abs(x-rx)-.38*max(1,y-ry)
                        p["obliquity"]=round(min(1.,max(0.,residual/(.036*p["h"]))),5)
                    if p["part"]=="眼睑" and plan:
                        p["corner"]=plan["corner"]
                        p["arch_authorized"]=p["view"] in plan["arch_views"]
                        if bool(p.get("rim_path"))!=(plan["corner"] in (lid_intent.RETRACT,lid_intent.JOIN)):
                            raise ValueError("外眦动作与实测轨迹不一致")
                if any(p.get("rim_path") for p in points):
                    sheet_landmarks.track(source,first,guard.frames(first,"head"),points,operations=ops,locks=edit.get("preserve",[]))
                    if job.get("contact_registration")==1:
                        import orbit_patch,clay_relief
                        gray=clay_relief._gray(np.asarray(first))
                        for p in points:
                            if p.get("orbit") and not p["orbit"].get("upper_trace"):
                                ray=orbit_patch.upper_support(gray,p)
                                if ray and abs(ray["offset"])<=.010 and ray["contrast"]>=18:
                                    p["orbit"]["landing_ref"]=ray
                fields=sheet_landmarks.support(fields,points,im.size)
            fields=exclude_frozen(edit,fields,im.size,frames)
            if points:
                pinned=chin_fit.protection(np.asarray(im.convert("RGB")),ref,edit)
                edit["site_checks"]=sheet_landmarks.coverage(points,fields,pinned)
                if edit.get("cartilage_sections") in (1,2):
                    import ear_relief
                    edit["ear_preview"]=ear_relief.preview(source,edit,ref,pinned)
                if any(q.get("orbit") for q in points):
                    import orbit_patch
                    if job.get("canthus_registration")==1:
                        import canthus_fit
                        canthus_fit.inherit(job,edit,np.asarray(source))
                    if edit.get("lid_plan",{}).get("arch_floor") is not None:
                        edit["arch_reference"]=orbit_patch.arch_reference(
                            source,ref,edit,job["events"][-1].get("aperture_check") or {})
                    edit["orbit_preview"]=_preview_lids(job,edit,source,frames,pinned)
                    if job.get("contact_registration")==1:
                        orbit_patch.refine_landings(np.asarray(source),edit,frames,pinned,edit["orbit_preview"],
                                                    protect_shadow=job.get("orbit_registration")==1)
                        if job.get("canthus_registration")==1:
                            canthus_fit.refine(np.asarray(source),edit,frames,pinned,edit["orbit_preview"],
                                               corner_join=job.get("corner_join")==1)
                if any(q.get("medial") for q in points):
                    import medial_lid
                    edit["medial_preview"]=medial_lid.preview(source,edit,frames,pinned)
        except sheet_landmarks.LocalConflict as collision:
            if isinstance(collision,sheet_landmarks.LidConflict):
                edit.pop("arch_reference",None)
                _hold_lid(job,edit,collision)
            else:
                views=[v for op in ops if op["part"]==collision.part for v in op["views"]]
                boxes=sheet_landmarks.search_boxes(collision.part,views,frames,im.size)
                _hold_local(job,edit,collision,[],boxes)
            # Re-authenticate both images and recompute every surviving mask.
            # A second collision cannot recurse.
            return check(job,edit)
    check_sites(edit,fields)
    h=ref["head"]
    checklist=[]
    for item in ops:
        part,op=item["part"],item["op"]
        if any(not any(VIEWS[i]==v and n==part and (w>.5).any() for i,n,_,w in fields)
               for v in item["views"]):
            raise ValueError("几何操作缺少视角或作用范围 · "+part)
        if op in WIDTH_OPS:
            value=dx
        elif op in ("转角","压平"):
            value=round(h*item["amount"]*(.0045 if op=="转角" else .005),4)
        else:
            value=item["amount"]
        if not value or not math.isfinite(value):
            raise ValueError("修改幅度为零或未定义 · "+part)
        checklist.append(dict(part=part,op=op,views=item["views"],value=value,
                              unit="融合权重" if op=="曲面" else "px"))
    edit["checklist"]=checklist
    if job.get("events") and job.get("eye_target") and edit.get("lid_plan"):
        current=job["events"][-1]
        pair=current.get("aperture_check") or {}
        if pair.get("measured") and current["hash"]==edit["sha256"]:
            if any(pair.get(k)!=job["eye_target"][k] for k in ("opening","source")):
                raise ValueError("眼裂开度记录与全身参照不一致")
            edit["aperture_lock"]=dict(pair)
    if (floor:=edit.get("lid_plan",{}).get("arch_floor")) is not None:
        pair=edit.get("aperture_lock",{})
        if (pair.get("opening")!=floor or pair["measured"]<=floor+1/h
                or not edit.get("orbit_preview") and not edit.get("medial_preview")):
            raise ValueError("正面上睑中央缺少独立定位或实测开度余量")
        edit["arch_floor"]=floor
    if job.get("events") and typed(job):
        row=job["events"][-1]
        guard.veto_plan(job,row,edit)
        if scope:=guard.rebuild_scope(job,row,ops):
            key="local_veto" if row.get("fatal") else "corner_evidence"
            previous=row.get("local_edit",{})
            switched=edit.get("medial_preview") and previous.get("orbit_preview") and not previous.get("medial_preview")
            if previous.get("contour_only") and residual_contact(edit):
                from artist import stage_candidates
                history=stage_candidates(job,job["i"])
                if (not previous.get("orbit_preview") or previous.get("reconstruction")!="fit"
                        or guard.switch_basis(history,job["threshold"])!=edit["switch_basis"]):
                    raise ValueError("外眦替代修法缺少同视角连续缺陷和实际作用证据")
                switched=True
            standalone=switched or (not previous.get("contour_only") and edit.get("reconstruction")=="fit")
            if standalone and can_reconstruct(dict(edit,**{key:scope})):
                edit[key]=scope
                edit["contour_only"]=True
    if job.get("events") and typed(job):
        import medial_lid
        held=medial_lid.held(job["events"][-1])
        if held!=edit.get("medial_hold") or (held and not edit.get("medial_preview")):
            raise ValueError("暂缓视角必须与内眦核验和执行范围一致")
    if edit.get("medial_preview"):
        if not edit.get("contour_only"):
            raise ValueError("内眦收口缺少完整的原稿约束，禁止整头重绘")
        medial_lid.authenticate(job,job["events"][-1])
        if edit["lid_plan"]["arch_views"]:
            pair=edit.get("aperture_lock",{})
            if (not pair or "正面" not in edit["lid_plan"]["arch_views"]
                    or pair["measured"]<=pair["opening"]+1/h):
                raise ValueError("上睑中央缺少可量测的开度余量")
    edit["plan_hash"]=fingerprint(edit)


def fingerprint(edit):
    payload={k:v for k,v in edit.items() if k!="plan_hash"}
    return sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def residual_contact(edit):
    """A distinct fillet solver is eligible once, with evidence on every eye."""
    plan=edit.get("lid_plan",{})
    views=set(plan.get("views",[]))
    basis={v for q in edit.get("switch_basis",[]) if q["part"]=="眼睑" for v in q["views"]}
    preview=edit.get("orbit_preview") or []
    return (edit.get("reconstruction")=="residual" and not edit.get("inherited_solver")
            and plan.get("corner")==lid_intent.JOIN
            and bool(views) and views<=basis and bool(edit.get("switch_reason"))
            and sorted(p["view"] for p in preview if p.get("method")=="globe-fillet")==
                sorted([*views,*(["正面"] if "正面" in views else [])]))


def can_reconstruct(edit):
    """Require a registered operator for *every* edit before omitting a material donor."""
    import clay_relief
    if (not (edit.get("local_veto") or edit.get("corner_evidence"))
            or not edit.get("geometry_lock")
            or (edit.get("reconstruction")!="fit" and not residual_contact(edit))
            or edit.get("attribution_version")!=1
            or edit.get("relief_version")!=1):
        return False
    corner=edit.get("lid_plan",{}).get("corner")
    if corner==lid_intent.MEDIAL:
        if not edit.get("medial_preview") or edit.get("orbit_preview"):
            return False
    elif corner not in ("回收悬挑","重建收口") or not edit.get("orbit_preview"):
        return False
    ops=edit["operations"]
    if not any(o["part"]=="眼睑" for o in ops):
        return False
    for op in ops:
        part,kind,views=op["part"],op["op"],set(op["views"])
        if part in ("眼睑","耳廓"):
            points=[p for p in edit["landmarks"] if p["part"]==part]
            if kind!="曲面" or {p["view"] for p in points}!=views:
                return False
            if part=="耳廓" and not all(p.get("inner_only") for p in points):
                return False
        elif (part=="颏底" and kind in (*WIDTH_OPS,"压平")) or (part=="下颌角" and kind=="转角"):
            if views!=set(VIEWS[:2]) or edit.get("surface_lock"):
                return False
        elif (part in ("下颌角","颧颊") and kind=="曲面" and views<=set(VIEWS[:2])
              and sum(o["part"]==part for o in ops)==1
              and edit.get("angular_planes") and edit.get("facial_planes")
              and re.search("明确|强化|加强|转折|朝向差|骨点|转面",op["detail"])
              and clay_relief._plane_requested(op["detail"])):
            continue
        else:
            return False
    return True


def verify(edit, counts, contour):
    if edit.get("ear_preview"):
        import ear_relief
        for check in edit["ear_preview"]:
            result=contour.get("shape_metrics", [])
            if (not ear_relief.verified(result,check["view"]) or
                    (edit.get("cartilage_sections")==2 and not
                     ear_relief.preserves_preview(edit["ear_preview"],result,check["view"]))):
                raise ValueError(check["view"]+"实际返修没有保留预检要求的对耳轮双峰截面")
    if not edit.get("operations"):
        return
    for row in edit.get("checklist",[]):
        for v in row["views"]:
            if not counts.get(row["part"],{}).get(v):
                raise ValueError(v+row["part"]+"没有落实修改")
        if row["op"] in ("展宽","收窄") and (abs(contour["requested"]-row["value"])>.001 or
                                          contour["gain"]*row["value"]<=0):
            raise ValueError("颏底实测宽度变化与计划不符")


def check_sites(edit,fields):
    for site in edit.get("review_sites",[]):
        x,y,r,t=site["box"]
        if not any(n==site["owner"] and VIEWS[i]==site["view"] and min(b,t)>max(v,y) and min(a,r)>max(u,x)
                   and (w[max(y,v)-v:min(t,b)-v,max(x,u)-u:min(r,a)-u]>0).any()
                   for i,n,(u,v,a,b),w in fields):
            raise ValueError("返修范围未覆盖复核定位 · "+site["id"])
