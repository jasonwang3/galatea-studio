"""Local surface construction on a fresh paired clay sheet, before its first review."""

import math
from io import BytesIO
from hashlib import sha256

import numpy as np
from PIL import Image

import chin_fit
import clay_relief
import lid_intent
import orbit_patch
import sheet_guard
import sheet_landmarks as marks
from recognition import SheetIssue


def _operation(part,plan):
    views=plan["actions"][part]["views"]
    if part=="眼睑":
        if set(views)!=set(marks.VIEWS):
            raise SheetIssue("没有三视角共同的外眦记录")
        return dict(part=part,op="曲面",amount=.8,views=list(marks.VIEWS),
                    detail="回收外眦上睑悬挑，沿下睑与眼球表面连续收口。",
                    lid=dict(corner=lid_intent.RETRACT,arch_views=[]))
    if not {"正侧","斜侧"}.issubset(views):
        raise SheetIssue("缺少斜侧和正侧的耳内分叉记录")
    if not {"正侧","斜侧"}.issubset(plan.get("notch_views",[])):
        raise SheetIssue("耳屏切迹缺少跨轮共同证据，保留耳内结构")
    return dict(part=part,op="曲面",amount=.8,views=["斜侧","正侧"],
                detail="塑出对耳轮上下两脚的分叉及三角窝，明确耳甲前缘耳屏和对耳屏之间的切迹。")


def _corners(im,rows,frames,edit):
    gray=clay_relief._gray(np.asarray(im))
    for p in rows:
        if math.dist(p["tip"],p["meeting"])<.012*p["h"]:
            raise SheetIssue("本稿没有四处可共同验证的悬挑")
        p.update(corner=lid_intent.RETRACT,arch_authorized=False)
    marks.track(im,im,frames,rows,operations=edit["operations"],locks=edit["preserve"])
    for p in rows:
        if not p.get("orbit") or clay_relief._wing(p,gray)+clay_relief._seam(p,gray)<=1:
            raise SheetIssue("悬挑下方缺少独立的暗缝证据")
        if shape:=orbit_patch.lower_support(p):
            p["orbit"]["lower_support"]=shape
        if not p["orbit"].get("upper_trace"):
            ray=orbit_patch.upper_support(gray,p)
            if ray and abs(ray["offset"])<=.010 and ray["contrast"]>=18:
                p["orbit"]["landing_ref"]=ray
    edit.update(lid_action="retract",lid_plan=dict(corner=lid_intent.RETRACT,
                views=list(marks.VIEWS),arch_views=[],amount=.8))


def _check_signals(part,metrics):
    """Require the observed defect to improve in each camera. Never use a grade."""
    if part=="眼睑":
        spans=[m for m in metrics if m["feature"]=="上睑尖端至交会点"]
        seams=[m for m in metrics if m["feature"]=="固定外眦区域暗缝与折痕"]
        sites={"正面左","正面右","斜侧","正侧"}
        if (any(len(rows)!=4 or {m["view"] for m in rows}!=sites for rows in (spans,seams))
                or not all(m["after"]<=m["before"]-1 for m in spans)
                or not all(m["after"]<m["before"] for m in seams)):
            raise SheetIssue("没有同时缩短四处悬挑并改善原位折痕")
        return
    required=["对耳轮"+foot+axis for foot in ("上脚","下脚") for axis in ("","横向隆起")]+["耳屏"]
    for view in ("斜侧","正侧"):
        cues={m["feature"]:m for m in metrics if m["view"]==view}
        if not all(n in cues for n in required):
            raise SheetIssue(view+"耳廓缺少两脚、侧向隆起或耳屏测量")
        goal=np.array([clay_relief._ear_target(n) for n in required])
        before,after=(np.array([cues[n][k] for n in required]) for k in ("before","after"))
        if (not np.any(before[:-1]<goal[:-1]-1)
                or not np.all(abs(after-goal)<=abs(before-goal))
                or not np.any(abs(after-goal)[:-1]<abs(before-goal)[:-1])):
            raise SheetIssue(view+"耳廓没有可验证的双脚联合改善")


def _fit(im,frame,part,plan,*,sections=False,canthus=False,protect_shadow=False,corner_join=False):
    op=_operation(part,plan)
    cameras=sheet_guard.frames(im,"head")
    rows=marks.locate(im,cameras,[op])
    edit=dict(landmarks=rows,operations=[op],reconstruction="fit",preserve=["眼距"],
              controls={},outline_guard=2,fixed_jaw_rim=1,perioral_guard=1,cartilage_fit=2)
    base=np.asarray(im)
    if part=="眼睑":
        _corners(im,rows,cameras,edit)
    else:
        edit["initial_contact"]=True
        if sections in (1,2):
            edit["cartilage_sections"]=int(sections)
        marks.track_ears(im,im,cameras,rows,[op])
        for row in rows:
            if not row.get("ear_track"):
                raise SheetIssue("耳内表面缺少独立配准")
            if row["view"]=="斜侧":
                x,y=row["concha"]
                a,b=row["rim"]
                row["obliquity"]=round(min(1.,max(0.,(abs(x-a)-.38*max(1,y-b))/(.036*row["h"]))),5)
    pin=chin_fit.protection(base,frame,edit)
    fields=[(marks.VIEWS.index(r["view"]),part,*marks.envelope(r,im.size)) for r in rows]
    edit["site_checks"]=marks.coverage(rows,fields,pin)
    preview=[]
    if part=="眼睑":
        preview=orbit_patch.dry_run(base,edit,cameras,pin)
        orbit_patch.refine_landings(base,edit,cameras,pin,preview,protect_shadow=protect_shadow)
        if canthus:
            import canthus_fit
            canthus_fit.refine(base,edit,cameras,pin,preview,corner_join=corner_join)
    out=base.copy()
    metrics=clay_relief.fit(base,out,frame,edit,fields,pin)
    _check_signals(part,metrics)
    if sections and part=="耳廓":
        import ear_relief
        if not all(ear_relief.verified(metrics,v) for v in op["views"]):
            raise SheetIssue("未能在斜侧和正侧复现对耳轮双峰截面")
    checks=marks.evidence(edit,base,out)
    changed=(base!=out).any(2)
    allowed=np.zeros_like(changed)
    for row,(_,_,(x,y,r,b),weights) in zip(rows,fields,strict=True):
        allowed[y:b,x:r]|=weights>0
        if part=="眼睑" and orbit_patch.rim_light(out,row)>orbit_patch.rim_light(base,row)+6:
            raise SheetIssue("上睑亮边超出原稿范围")
    if not changed.any() or np.any(changed&(~allowed|(pin>=1))):
        raise SheetIssue("局部构造超出获准范围")
    return Image.fromarray(out),dict(changed=int(changed.sum()),outside=0,views=op["views"],
                        sites=[dict(view=q["view"],point=q["point"],xy=q["xy"],changed=q["changed"])
                               for q in checks],preview=preview,metrics=metrics),allowed


def construct(raw,registered,record,plan,*,sections=False,canthus=False,corner_join=False):
    """A measured first-pass operation, with independent local rollback."""
    import cranial_fit
    confirmation=plan.get("confirmed_by") or {}
    hashes=plan.get("hashes",[])
    if (plan.get("version")!=1 or not plan.get("source") or not plan.get("actions")
            or not confirmation.get("id") or confirmation["id"]==plan["source"]
            or not confirmation.get("identity") or not confirmation.get("sha256")
            or len(hashes)!=2 or not all(hashes) or len(set([*hashes,confirmation["sha256"]]))!=3
            or not record.get("after") or not record.get("changed")
            or record.get("outside")!=0):
        return registered
    image=Image.open(BytesIO(registered)).convert("RGB")
    first=np.asarray(image)
    frame,ratios=cranial_fit.measure(image,"head")
    if ratios!=record["after"]:
        raise SheetIssue("首稿结构预防的输入与配准结果不一致")
    evidence=dict(input=sha256(registered).hexdigest(),source=plan["confirmed_by"],
                  applied={},deferred={})
    allowed=np.zeros(first.shape[:2],bool)
    for part in ("眼睑","耳廓"):
        if part not in plan["actions"]:
            continue
        try:
            trial,proof,mask=_fit(image,frame,part,plan,sections=sections,canthus=canthus,
                                  protect_shadow="orbit_axis" in record,corner_join=corner_join)
            if np.any(mask&allowed):
                raise SheetIssue("眼耳局部范围重叠")
            newer,values=cranial_fit.measure(trial,"head")
            if newer!=frame or values!=ratios:
                raise SheetIssue("局部构造改变了头部标志、眼裂开度或下颌轮廓")
        except SheetIssue as exc:
            evidence["deferred"][part]=str(exc)
        else:
            image=trial
            allowed|=mask
            evidence["applied"][part]=proof
    record["construction"]=evidence
    if not evidence["applied"]:
        return registered
    original=np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
    current=np.asarray(image)
    delta=(first!=current).any(2)
    prior=(original!=first).any(2)
    restored=delta&prior&~(original!=current).any(2)
    overlap=delta&prior
    count=record["changed"]+int(delta.sum()-overlap.sum()-restored.sum())
    if int((original!=current).any(2).sum())!=count or np.any(delta&~allowed):
        raise SheetIssue("首稿结构预防的实际变化范围无法复算")
    record["changed"]=count
    evidence.update(overlap=int(overlap.sum()),restored=int(restored.sum()),outside=0)
    dst=BytesIO()
    image.save(dst,format="PNG")
    return dst.getvalue()
