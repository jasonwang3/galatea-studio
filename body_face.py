"""Inspect the face of a paired standing clay before it becomes the head target.

The small triptych is a lossless crop. It cannot establish age numerically.
A local correction needs a blind veto, visible surface evidence from two
cameras, permission from the design and the exact source of that reading.
"""
from hashlib import sha256
from io import BytesIO
import json
import re

import numpy as np
from PIL import Image, ImageFilter

import facial_frame
import facial_planes as planes
from recognition import SheetIssue

VIEWS = planes.VIEWS
REGIONS = ("眶眉", "颧颊", "下颌角", "面中下庭")


def enabled(job):
    return (job.get("face_screen")==1 and job.get("target")=="body"
            and job.get("mode")=="full" and job.get("i")==0 and "drawing_limit" in job)


def panel(candidate):
    import cranial_fit
    raw = candidate.read_bytes()
    camera = {}
    with Image.open(BytesIO(raw)) as src:
        im = src.convert("RGB")
    frame,_ = cranial_fit.measure(im,"body",camera=camera)
    optical = facial_frame.observe(im,frame,{},None)
    data,info = facial_frame.panel(im,frame,optical,camera["mask"])
    stamp = sha256(data).hexdigest()
    path = candidate.with_name("face-crop-"+stamp+".png")
    if path.is_symlink():
        raise ValueError("头部裁片路径无效")
    if not path.exists():
        with path.open("xb") as file:
            file.write(data)
    if path.read_bytes()!=data:
        raise ValueError("全身白模的头部裁片已改变")
    return path,dict(info,file=path.name,sha256=stamp,source=sha256(raw).hexdigest())


def question(number):
    note = (f"图{number}是从图1按同一行原样裁下的头部三视图。先只观察这三颗头，分别核对眉弓与眼窝、"
            "颧颊和下颌转折、面中与下庭。面部估龄排除身体、体型、职业、发型、画风和单处阴影的影响。"
            "逐项记录具体可见形态及视角，无法辨别的部位略去。再按图1整个人物独立填写原有 age，"
            "保留两种观察范围的真实差异。")
    field = ('"face_reading": {"age": 仅看头部的外观年龄整数，分辨率不足填 null，'
             '"observations": [{"view":"正面/斜侧/正侧三选一","region":"眶眉/颧颊/下颌角/面中下庭四选一",'
             '"detail":"该视角这一部位的具体形态，写明部位名称"}]}')
    return note,field


def parse(answer, record):
    if not isinstance(answer,dict) or "age" not in answer:
        raise ValueError("缺少全身白模的面部读数")
    age = answer["age"]
    rows = answer.get("observations")
    if ((age is not None and (type(age) is not int or not 1<=age<=120))
            or not isinstance(rows,list) or any(not isinstance(r,dict) or r.get("view") not in VIEWS
            or r.get("region") not in REGIONS or not isinstance(r.get("detail"),str)
            or not r["detail"].strip() for r in rows)):
        raise ValueError("头部裁片的视角、部位或估龄无效")
    return dict(panel=record,age=age,observations=rows)


def verify(job,event):
    import sheet_guard
    photo = sheet_guard.source(job,dict(file=event["file"],sha256=event["hash"]))
    path,expected = panel(photo)
    if expected!=event["face_screen"]["panel"]:
        raise ValueError("头部裁片与全身白模或相机记录不符")
    return path


def actions(job,screen):
    """Never turn a young reading alone or a neighbouring feature into a command."""
    import sheet_arbitration
    if not planes.authorized(job["spec"]):
        return {}
    allowed = sheet_arbitration.scope(job)["adjustable"]
    subjects = {"颧颊":r"颧弓|颧峰|颧部|颧骨|颧颊", "下颌角":r"下颌角|下颌转角|下颌转折|耳下转角|颌角"}
    evidence = {}
    for part,pattern in subjects.items():
        if part not in allowed:
            continue
        sites = set()
        for row in screen["observations"]:
            if row["region"]!=part:
                continue
            for clause in re.split(r"[，。；,;、\n]",row["detail"]):
                match = re.search(pattern,clause)
                if not match or re.search("不|无|未|遮|难|无法|清晰|明确|明显|突出|锐利|疑|可能|或|偏强|建议",clause):
                    continue
                rest = clause[match.end():]
                if re.search("眉|眼|鼻|口|唇|下巴|颏|耳屏|面中|下庭|脸型|颧|下颌",rest):
                    continue
                if re.search("偏柔|柔和|圆钝|平滑|平缓|过圆|偏平|偏圆|圆缓|模糊",rest[:14]):
                    sites.add(row["view"])
        if len(sites)>=2:
            evidence[part] = [v for v in VIEWS if v in sites]
    return evidence


def plan(job,history,*,preflight=False):
    if not enabled(job) or not history or (not preflight and not job.get("fix")) or job.get("refine_base"):
        return
    last = history[-1]
    screen = last.get("face_screen",{})
    if not screen.get("veto"):
        return
    if (any(e.get("local_edit",{}).get("facial_planes") for e in history)
            or last.get("unresolved") or last.get("fatal") or last.get("version_review",{}).get("approved") is False
            or last.get("arbitration") or not screen.get("parts")):
        raise SheetIssue("面部估龄否决缺少新的、已定位的可执行转面修法")
    # A facial fit cannot stand in for a different required operation.
    if (not any(issue.startswith("面部盲审") for issue in last["issues"])
            or any(not issue.startswith(("盲审：外观像","面部盲审")) for issue in last["issues"])):
        raise SheetIssue("另有独立否决，颧颌局部修法无法覆盖全部问题")
    return dict(file=last["file"],sha256=last["hash"],zones=["面部轮廓"],
                facial_planes=screen["parts"],panel_hash=screen["panel"]["sha256"])


def _patch(im,frame,i,sign,parts):
    """Use the head solver's projected wedges, away from all silhouette and feature edges."""
    h = frame["head"]
    cx,top = frame["cuts"][i],frame["tops"][i]
    lo,hi = ((-.305,-.103),(-.161,.101),(.052,.302))[i]
    l,r = sorted([round(cx+lo*sign*h),round(cx+hi*sign*h)])
    a,b = (.658 if "颧颊" in parts else .764),(.915 if "下颌角" in parts else .780)
    t,d = round(top+a*h),round(top+b*h)
    if l<2 or t<2 or r>=im.width-2 or d>=im.height-2 or min(d-t,r-l)<7:
        raise SheetIssue("头部局部投影越界或过小")
    yy,xx = np.mgrid[t:d,l:r]
    x,y = (xx-cx)/h,(yy-top)/h
    gate = planes._smooth(np.minimum(xx-l,r-1-xx)/(.045*h))*planes._smooth(np.minimum(yy-t,d-1-yy)/(.035*h))
    # Keep ears, peripheral contours and nasal/labial transitions pinned.
    gray = np.asarray(im.crop((l-2,t-2,r+2,d+2)).convert("L"),float)
    gy,gx = np.gradient(gray)
    edge = Image.fromarray(np.uint8(np.hypot(gx,gy)>5)*255).filter(ImageFilter.MaxFilter(3))
    guard = np.asarray(edge.filter(ImageFilter.GaussianBlur(.9)))[2:-2,2:-2]
    gate *= planes._smooth(1-guard/115)
    if len(parts)==1:
        gate *= planes.plane_boundary(y,parts[0])
    # Derive the largest common gain analytically before any pixel is sampled.
    # Gate derivatives can dominate at small scale, even for the same identity.
    dx = np.zeros_like(x)
    shade = np.zeros_like(x)
    for part in parts:
        off,light = planes.response(x,y,i,sign,part)
        dx += h*off*gate
        shade += light*gate
    bound = max(.001,float(abs(dx).max()/(.008*h)),float(abs(shade).max()/8.))
    for axis in (0,1):
        bound = max(bound,float(abs(np.diff(dx,axis=axis)).max()/.27),
                    float(abs(np.diff(shade,axis=axis)).max()/4.5))
    return (l,t,r,d),x,y,gate,i,sign,parts,1/bound


def _apply(im,frame,entry,gain):
    (l,t,r,d),x,y,gate,i,sign,parts,limit = entry
    h = frame["head"]
    base = np.asarray(im)[t:d,l:r]
    result,metrics = planes.project(base,x,y,gate,h,i,sign,dict.fromkeys(parts,gain))
    changed = np.max(abs(result.astype(int)-base),axis=2)
    if (changed>=2).sum()<max(8,.001*h*h) or changed.max()>9 or np.max(np.abs(np.diff(changed,axis=0)))>6:
        raise SheetIssue("颧颌表面响应不足或局部过渡过陡")
    return result,dict(view=VIEWS[i],side=sign,box=[l,t,r,d],pixels=int(np.count_nonzero(changed)),
                       peak=int(changed.max()),limit=round(limit,5),**metrics)


def render(im,parts):
    import cranial_fit
    initial = {}
    frame,ratios = cranial_fit.measure(im,"body",camera=initial)
    if not 105<=frame["head"]<=320 or not ratios["opening"] or not ratios["jaw"]:
        raise SheetIssue("全身白模缺少稳定的眼裂或下颌参照")
    old = planes.signatures(im,frame)
    out = np.asarray(im).copy()
    proposals = []
    for i,v in enumerate(VIEWS):
        active = [p for p,views in parts.items() if v in views]
        if active:
            for sign in ((1,-1) if i==0 else (1,)):
                proposals.append(_patch(im,frame,i,sign,active))
    gain = round(min([.58]+[a[-1] for a in proposals]),5)
    if gain<.18:
        raise SheetIssue("可用的颧颌局部位移不足以形成可测的转折")
    rows = []
    for entry in proposals:
        patch,row = _apply(im,frame,entry,gain)
        l,t,r,b = row["box"]
        out[t:b,l:r] = patch
        rows.append(row)
    candidate = Image.fromarray(out)
    final = {}
    updated,values = cranial_fit.measure(candidate,"body",camera=final)
    if frame!=updated or ratios!=values or not np.array_equal(initial["mask"],final["mask"]):
        raise SheetIssue("颧颌校正触及锁定的外轮廓、五官或下脸比例")
    new = planes.signatures(candidate,updated)
    for row in rows:
        v,sign = row["view"],row["side"]
        key = planes._key(VIEWS.index(v),sign)
        row["gain"] = {}
        for part,values in old[key].items():
            if v not in parts.get(part,[]) and values!=new[key].get(part):
                raise SheetIssue(key+"转面影响未授权的"+part)
        for part,views in parts.items():
            if v not in views:
                continue
            if part not in old[key] or part not in new[key]:
                raise SheetIssue(key+"缺少可复测的"+part+"截面")
            delta = np.subtract(new[key][part],old[key][part])
            if np.median(delta)<.5 or min(delta)<-.65 or max(delta)>10:
                raise SheetIssue(key+part+"未得到独立的截面响应")
            row["gain"][part] = delta.round(3).tolist()
    data = BytesIO()
    candidate.save(data,format="PNG")
    changed = int(np.any(out!=np.asarray(im),axis=2).sum())
    if not changed or changed!=sum(r["pixels"] for r in rows):
        raise SheetIssue("颧颌局部贡献无法复算")
    lock = {k:frame[k] for k in ("width","head","mouth","lower","setback","profile_height")}
    return data.getvalue(),dict(amplitude=gain,views=rows,changed=changed,outside=0,ratios=ratios,
                                contour=dict(before=lock,after=lock,side_changes=sum(r["pixels"] for r in rows if r["view"]=="正侧"),gain=0))


def checked(job,edit):
    import sheet_guard
    from artist import stage_candidates
    history = stage_candidates(job,0)
    # decide() validates the plan before committing fix and charging a redraw.
    expected = plan(job,history,preflight=True)
    if not expected or any(edit.get(k)!=v for k,v in expected.items()):
        raise SheetIssue("颧颌返修与最近一次面部盲审不符")
    record = history[-1]
    screen = record["face_screen"]
    from agents import age_veto
    age=screen.get("age")
    target=job["spec"]["age"]
    if (type(age) is not int or age>=target or not age_veto(target,age)
            or any(screen[k]!=record["blind"]["face_screen"].get(k) for k in ("observations","age","panel"))
            or actions(job,screen)!=edit["facial_planes"]):
        raise SheetIssue("实际形态描述与颧颌操作不符")
    verify(job,record)
    with Image.open(sheet_guard.source(job,edit)) as src:
        data,proof = render(src.convert("RGB"),edit["facial_planes"])
    inherited=record.get("local_edit",{}).get("contour",{}).get("after")
    if inherited and any(inherited.get(k)!=v for k,v in proof["contour"]["after"].items()):
        raise SheetIssue("颧颌转面与已锁定的颏部测量不一致")
    return data,dict(proof,output=sha256(data).hexdigest())


def preflight(job,edit):
    _,proof = checked(job,edit)
    edit["face_proof"] = proof
    edit["checklist"] = [dict(part=key,op="曲面",views=views,unit="相对厚度",value=proof["amplitude"])
                         for key,views in edit["facial_planes"].items()]
    edit["plan_hash"] = sha256(json.dumps(edit,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def apply(job,edit):
    data,proof = checked(job,edit)
    if proof!=edit.get("face_proof"):
        raise SheetIssue("颧颌局部结果与预检不一致")
    return data,dict(edit,**proof)
