"""Medial canthus evidence in the registered clay camera frame."""
from hashlib import sha256
import re

import numpy as np
from PIL import Image,ImageFilter

from recognition import SheetIssue

VIEWS=("正面","斜侧","正侧")
INNER=r"内眦|内眼角|鼻侧眼头|靠鼻侧|鼻侧上睑"
OUTER=r"外眦|外眼角|眼尾|颞侧"
DEFECT=r"悬挑|尖片|下斜尖|尖折|夹缝|暗缝|尖隙|楔形(?:缝隙|间隙)|薄片|悬空|断阶|伸出|短钩"


def temporal_claim(text):
    """Do not learn a lateral regression from a medial report or a preservation note."""
    if not re.search(INNER,text):
        return True
    return any(re.search(OUTER,c) and not re.search(INNER,c) and re.search(DEFECT,c)
               and not re.search("未见|没有|无明显|已消失",c) for c in re.split("[。；;]",text))


def claims(event):
    import sheet_guard
    result={}
    for text in (event.get("blind") or {}).get("surface_issues",[]):
        # A heading can cover several findings, but an explicit camera
        # on one finding must not absorb the cameras of another.
        heading=re.split("[：:]",text,1)
        inherited=heading[0] if len(heading)>1 else ""
        for clause in re.split(r"[。；;]|[，,](?=(?:而|在|但|另)?(?:正面|斜侧|正侧|三视|各视)"
                               r"(?!(?:尤其|尤为|更|较|最)?(?:明显|清楚)))",text):
            if (not re.search(INNER,clause) or not re.search(DEFECT,clause)
                    or re.search("未见|没有|排除|并无|无明显",clause)):
                continue
            if not re.search("正面|斜侧|正侧|三视|各视",text):
                continue
            core=re.sub(r"[，,](正面|斜侧|正侧)(?:尤其|尤为|更|较|最)?(?:明显|清楚)$","",clause)
            if re.search("正面|斜侧|正侧|三视|各视",core):
                views=sheet_guard.claim_views(clause,"眼睑")
            else:
                views=sheet_guard.claim_views(inherited or text,"眼睑")
                if not views:
                    views=sheet_guard.claim_views(inherited or text)
            for view in VIEWS:
                if view not in views:
                    continue
                result.setdefault(view,[]).append(clause)
    return result


def locate(gray,frame,i,side,arch=False):
    """Trace the nose-side end of the lower contact, not the temporal wing."""
    cx,top,h=frame
    lo,hi=((-0.200,-0.012),(.052,.24),(.223,.422))[i]
    xs=np.arange(round(cx+side*lo*h),round(cx+side*hi*h),side)
    ys=np.arange(round(top+.48*h),round(top+.686*h))
    k=max(2,round(h*.005))
    if (h<120 or xs.min()<0 or xs.max()>=gray.shape[1] or ys[0]<2*k or ys[-1]+2*k>=len(gray)):
        raise SheetIssue("内眦定位画幅不足")
    y=ys[:,None]
    p=gray[y,xs]
    rise=gray[y+2*k,xs]-p
    drop=gray[y-2*k,xs]-p
    valley=np.minimum(drop,rise)
    # In profile the steep upper lid can hide the nasal flank of the valley.
    # Require the rising lower edge to remain continuous instead.
    score=rise.copy() if i==2 else valley.copy()
    score[ys<top+(.578 if i==2 else .566)*h]=-np.inf
    ok=np.flatnonzero(score.max(0)>(19 if i==2 else 10))
    runs=[a for a in np.split(ok,np.flatnonzero(np.diff(ok)>k)+1) if len(a)>.035*h]
    if not runs:
        raise SheetIssue("内眦下缘缺少连续对比")
    n=int(runs[-1][-1])
    if n>=len(xs)-k or len(runs[-1])<k*4 or (i==2 and n<len(xs)*.46):
        raise SheetIssue("内眦终点不明确")
    sample=runs[-1][-k*3:]
    yy=ys[score[:,sample].argmax(0)]
    if np.ptp(yy)>.038*h or abs(yy[-1]-np.median(yy))>.018*h:
        raise SheetIssue("内眦末段与下睑不连续")
    x,y=int(xs[n]),int(yy[-1])
    # Inward tangent to the returning surface. Both anchors are registered
    # against the output and previous frame, independently of the outer lid.
    j=max(2,round(.011*h))
    tx,ty=int(xs[n-j]),int(ys[score[:,n-j].argmax()])
    record=dict(medial=True,tip=[tx,ty],meeting=[x,y],contrast=round(float(score[:,n].max()),3))
    if arch:
        # Fit the intact central arch from the near eye only. Omit the nasal
        # and temporal end bands, which are governed by different operations.
        reach=(.16,.17,.103)[i]
        cols=np.arange(round(x-side*h*reach),round(x-side*h*.036),side)
        if cols.min()<0 or cols.max()>=gray.shape[1]:
            raise SheetIssue("内眦联动弧顶越界")
        upper=gray[ys[:,None]-k,cols]-gray[ys[:,None]+k,cols]
        upper[ys>y-.018*h]=-np.inf
        idx=upper.argmax(0)
        trace=ys[idx]
        good=(upper.max(0)>12)&(idx>0)
        u=np.linspace(0.,1.,len(cols))
        for _ in range(2):
            if np.mean(good)<.72:
                raise SheetIssue("上睑中央弧顶缺少可复核轨迹")
            fit=np.polyval(np.polyfit(u[good],trace[good],3),u)
            good &= abs(fit-trace)<.009*h
        if np.mean(good)<.72 or not good[:k*2].any() or not good[-k*2:].any():
            raise SheetIssue("上睑中央弧顶拟合不连续")
        record["arch"]=np.column_stack((cols,np.rint(fit))).astype(int).tolist()
    return record


def gray(image):
    return np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)


def _contact_delta(left,right):
    """Keep full crop counts, but require visible change at the actual corner."""
    d=np.abs(left.astype(int)-right).max(axis=2)
    r=d.shape[0]//2
    y,x=np.ogrid[-r:r+1,-r:r+1]
    return int(((d>=2)&(x*x+y*y<=r*r)).sum())


def needs_review(site):
    return not site["changed"] or site.get("contact_changed",site["changed"])<3


def profile_hold(audit):
    """Two confirmed cameras and one occluded profile allow a bounded local step."""
    if (not audit or set(audit.get("views",[]))!=set(VIEWS)
            or len(audit.get("reads",[]))!=1 or len(audit.get("hashes",[]))!=2):
        return
    read=audit["reads"][0]
    if (set(read)!=set(VIEWS) or any(not re.search(INNER,v.get("landmark","")) for v in read.values())
            or any(read[v].get("status")!="confirmed" for v in VIEWS[:2])
            or read["正侧"].get("status")!="uncertain"
            or not re.search("投影|重叠|遮挡|遮蔽|遮住",read["正侧"].get("evidence",""))):
        return
    sites=audit.get("sites",[])
    if (sorted((q["view"],q["side"]) for q in sites)!=sorted(
            [("正面",1),("正面",-1),("斜侧",1),("正侧",1)]) or not all(map(needs_review,sites))):
        return
    site=next(q for q in sites if q["view"]=="正侧")
    if site["changed"] or site["hashes"][0]!=site["hashes"][1]:
        return
    return dict(view="正侧",box=site["box"],sha256=site["hashes"][1],source=audit["hashes"][1])


def held(row):
    audit=row.get("medial_evidence",{})
    if audit.get("decision")=="partial":
        hold=profile_hold(audit)
        if (not hold or hold!=audit.get("hold") or hold["source"]!=row.get("hash")
                or row.get("same_identity") is not True or row.get("fatal")):
            raise SheetIssue("内眦分视角证据与当前稿不符")
        return hold


def editable(row):
    views=set(claims(row))
    if hold:=held(row):
        views.discard(hold["view"])
    return views


def check_followup(job,previous,event):
    """Revisit the profile once, only after the other cameras give new evidence."""
    import sheet_guard
    hold=held(previous)
    edit=event.get("local_edit",{})
    if (not hold or edit.get("medial_hold")!=hold or edit.get("sha256")!=previous["hash"]
            or edit.get("output")!=event["hash"] or edit.get("outside")!=0 or edit.get("error")
            or event.get("same_identity") is not True):
        raise SheetIssue("暂缓内眦缺少同身份局部返修记录")
    authenticate(job,previous)
    paths=[sheet_guard.source(job,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
    sites=previous["medial_evidence"]["sites"]
    with Image.open(paths[0]) as a,Image.open(paths[1]) as b:
        if a.size!=b.size:
            raise SheetIssue("暂缓内眦复核画幅发生变化")
        for q in sites:
            old,new=[np.asarray(im.crop(q["box"]).convert("RGB")) for im in (a,b)]
            if q["view"]==hold["view"]:
                if not np.array_equal(old,new) or sha256(new.tobytes()).hexdigest()!=hold["sha256"]:
                    raise SheetIssue("暂缓的正侧内眦发生变化")
            elif _contact_delta(old,new)<3:
                raise SheetIssue("已确认的内眦缺少新的实际作用证据")
    return [s for s in sites if s["view"]==hold["view"]]


def compare(job,previous,event):
    """Check newly alleged medial faults even if lateral pixels were edited."""
    import sheet_guard
    reports=claims(event)
    views=[v for v in VIEWS if v in reports and v not in claims(previous)]
    if not views:
        return
    edit=event.get("local_edit",{})
    if (not edit.get("geometry_lock") or edit.get("error") or edit.get("outside")!=0
            or edit.get("output")!=event["hash"] or edit.get("sha256")!=previous["hash"]):
        raise SheetIssue("新增内眦意见缺少同坐标系的两稿证据")
    paths=[sheet_guard.source(job,dict(file=e["file"],sha256=e["hash"])) for e in (previous,event)]
    with Image.open(paths[0]) as a,Image.open(paths[1]) as b:
        if a.size!=b.size:
            raise SheetIssue("内眦跨轮画幅不一致")
        frames=sheet_guard.frames(a.convert("RGB"),"head")
        old,new=gray(a),gray(b)
        pixels=[np.asarray(im.convert("RGB")) for im in (a,b)]
    sites=[]
    for view in views:
        i=VIEWS.index(view)
        for side in ((1,-1) if i==0 else (1,)):
            x,y=locate(old,frames[i],i,side)["meeting"]
            r=round(.035*frames[i][2])
            box=[x-r,y-r,x+r+1,y+r+1]
            if min(box)<0 or box[2]>old.shape[1] or box[3]>len(old):
                raise SheetIssue("内眦对照范围越界")
            left,right=[im[y-r:y+r+1,x-r:x+r+1] for im in pixels]
            changed=int(np.any(left!=right,axis=2).sum())
            site=dict(view=view,side=side,xy=[x,y],box=box,changed=changed,
                      hashes=[sha256(t.tobytes()).hexdigest() for t in (left,right)])
            if changed:
                site["contact_changed"]=_contact_delta(left,right)
            if needs_review(site) and locate(new,frames[i],i,side)["meeting"]!=[x,y]:
                raise SheetIssue("内眦无明确变化但定位漂移")
            sites.append(site)
    return dict(views=views,claims={v:reports[v] for v in views},sites=sites,
                hashes=[previous["hash"],event["hash"]],reads=[])


def authenticate(job,row):
    """Recompute the comparison, including each crop, before using a cross-round vote."""
    stage=[e for e in job["events"] if e.get("i")==0]
    if not stage or stage[-1]["hash"]!=row["hash"]:
        raise SheetIssue("内眦返修缺少当前稿")
    if len(stage)==1:
        return
    expected=compare(job,stage[-2],row)
    if not expected:
        return
    audit=row.get("medial_evidence") or {}
    if any(audit.get(k)!=v for k,v in expected.items() if k!="reads"):
        raise SheetIssue("内眦定位或对照图已改变")
    if held(row):
        return
    views={q["view"] for q in expected["sites"] if needs_review(q)}
    if views:
        reads=audit.get("reads") or []
        if (len(reads)!=1 or audit.get("decision")!="confirmed" or set(reads[0])!=views
                or any(v.get("status")!="confirmed" or not re.search(INNER,v.get("landmark",""))
                       for v in reads[0].values())):
            raise SheetIssue("缺少同位置的内眦独立复核")


def apply(base,out,row,amount):
    """Resample the upper return in its tangent frame, keeping the endpoint fixed."""
    import orbit_patch
    from clay_relief import _sample_patch
    x,y=row["meeting"]
    tx,ty=row["tip"]
    h=row["h"]
    d=np.hypot(tx-x,ty-y)
    if not .006*h<=d<=.035*h:
        raise SheetIssue("内眦交会点与上睑末端距离不可信")
    radius=round(.032*h)
    l,t,r,b=x-radius,y-radius,x+radius+1,y+radius+1
    if l<1 or t<1 or r>=base.shape[1] or b>=base.shape[0]:
        raise SheetIssue("内眦收口超出画面")
    v,u=np.mgrid[-radius:radius+1,-radius:radius+1]
    a,bx=(tx-x)/d,(ty-y)/d
    # Orient the normal toward the upper lid, independent of the camera side.
    nx,ny=-row["side"]*bx,row["side"]*a
    along=(a*u+bx*v)/h
    normal=(nx*u+ny*v)/h
    roll=np.exp(-((along-.011)/.010)**2-(normal/.008)**2)
    roll*=orbit_patch.ease((.030-np.hypot(along,normal))/.009)
    roll*=orbit_patch.ease((along-.0015)/.004)
    shift=amount*.0038*h*roll
    # Move only samples on the temporal side of the fixed contact. The two
    # nasal coordinates and the one-pixel ring about the endpoint are pinned.
    shift[(u*row["side"]>=-1)|(v>1)]=0
    if pad:=row.get("contact_pad"):
        if type(pad) is not int or pad not in (2,3):
            raise SheetIssue("内眦接触带保护宽度无效")
        shift*=orbit_patch.ease((-u*row["side"]-pad)/max(2.,.004*h))
    patch=base[t:b,l:r]
    revised=_sample_patch(patch,u+radius+nx*shift,v+radius+ny*shift)
    active=shift>0
    out[t:b,l:r][active]=np.rint(revised[active]).clip(0,255).astype(np.uint8)
    if row.get("arch"):
        orbit_patch.arch(base,out,row,amount)


class ContactDrift(SheetIssue):
    pass


def verify(base,out,row,frame):
    """Require an unchanged endpoint and separate evidence at the arch."""
    x,y=row["meeting"]
    if not np.array_equal(base[y-1:y+2,x-1:x+2],out[y-1:y+2,x-1:x+2]):
        raise SheetIssue("内眦锚点发生变化")
    fresh=locate(gray(Image.fromarray(out)),frame,VIEWS.index(row["view"]),row["side"])
    if fresh["meeting"]!=[x,y]:
        raise ContactDrift("内眦交会点位移，无法保护眼距")
    proof=dict(view=row["view"],side=row["side"],anchor=[x,y])
    for name,(u,v) in [("return",row["tip"]),*([("arch",row["arch"][len(row["arch"])//2])] if row.get("arch") else [])]:
        diff=abs(out[v-4:v+5,u-4:u+5].astype(int)-base[v-4:v+5,u-4:u+5])
        proof[name]=int((diff.max(axis=2)>=2).sum())
        if proof[name]<3:
            raise SheetIssue(row["view"]+"内眦回贴或中央弧顶缺少有效变化")
    return proof


def preview(image,edit,frames,pin):
    rows=[p for p in edit["landmarks"] if p.get("medial")]
    base=np.asarray(image.convert("RGB"))
    # A fixed pixel can still move the measured contact through the .9 px
    # derivative filter. Protect its sampled neighbourhood before resampling.
    checks=[]
    for row in rows:
        frame=frames[VIEWS.index(row["view"])]
        row.pop("contact_pad",None)
        for pad in (1,2,3):
            target=base.copy()
            if pad>1:
                row["contact_pad"]=pad
            apply(base,target,row,edit["lid_plan"]["amount"])
            out=np.rint(target*(1-pin[...,None])+base*pin[...,None]).astype(np.uint8)
            try:
                checks.append(verify(base,out,row,frame))
            except ContactDrift:
                if pad==3:
                    raise
            else:
                break
    # Re-measure all eyes together to catch interacting support or protection.
    target=base.copy()
    for row in rows:
        apply(base,target,row,edit["lid_plan"]["amount"])
    out=np.rint(target*(1-pin[...,None])+base*pin[...,None]).astype(np.uint8)
    if checks!=[verify(base,out,row,frames[VIEWS.index(row["view"])]) for row in rows]:
        raise SheetIssue("多处内眦的实际作用互相干扰")
    return checks
