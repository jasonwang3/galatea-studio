"""Crown-relative three-view constraint for transverse chin edits on registered clay sheets."""
from math import cos, radians
from hashlib import sha256

import drawing_plan
import sheet_landmarks
import numpy as np
from PIL import Image

from proportion import silhouette, landmarks
from recognition import SheetIssue


def _tip(mask, mark, target):
    """Profile chin underside is the step from the face back to the throat."""
    top = mark["top"]
    height = mark["bottom"] - top
    left, right = mark["x0"], mark["x1"]
    face = mask[top:mark["bottom"], left:right]
    edge = right - 1 - np.argmax(face[:, ::-1], axis=1)
    lo, hi = (.102, .173) if target == "body" else (.68, .90)
    step = max(1,round(height*(.004 if target=="body" else .018)))
    rows = np.arange(round(lo*height), round(hi*height))
    drops = edge[rows-step]-edge[rows+step]
    n = int(rows[np.argmax(drops)])
    if n < 64 or drops.max() < .055*n:
        raise SheetIssue("正侧面缺少可定位的颏颈转折")
    nose = int(edge[round(.65*n):round(.83*n)].max())
    chin = int(edge[round(.924*n):round(.966*n)].max())
    return n, nose-chin


class ChinLocationError(SheetIssue):
    """Only a missing frontal boundary is eligible for a surface-only plan."""


def _oblique(mask,mark,h,*,gray=None):
    """Find the lower envelope of the protruding chin, excluding the neck."""
    top=mark["top"]
    start=top+round(.90*h)
    end=top+round(1.09*h)
    left=max(mark["x0"],round(mark["cx"]+.16*h))
    right=min(mark["x1"],round(mark["cx"]+.34*h))
    if end>=mark["bottom"] or right-left<.08*h:
        raise SheetIssue("斜侧颏部采样范围不足")
    segment=mask[start:end,left:right]
    occupied=segment.any(axis=0)
    lower=len(segment)-1-np.argmax(segment[::-1],axis=0)
    # Columns ending at the scan limit are neck or cropped, never a tip.
    valid=occupied & (lower<len(segment)-2) & segment[0]
    width=max(5,round(.038*h))
    candidates=[]
    for k in range(len(lower)-width+1):
        block=slice(k,k+width)
        if not valid[block].all():
            continue
        trace=lower[block]
        if np.max(abs(np.diff(trace)))<=max(2,.006*h) and np.ptp(trace)<=.018*h:
            candidates.append(float(np.median(trace))+start-top)
    if not candidates and gray is not None and h>=320:
        # Pale clay can coincide with the backdrop at the first scanline.
        # Require a continuous lower outline, a resolved dark-to-light edge,
        # two descending flanks and visible background beneath the chin.
        axis=np.arange(left,right)
        edge=start+lower
        step=max(2,round(.004*h))
        if end+2*step>=len(gray):
            raise SheetIssue("斜侧颏底下方背景不足")
        inside=segment[(lower[None,:]-np.arange(3*step)[:,None]).clip(0),np.arange(len(axis))]
        good=(occupied & (lower>=3*step) & (lower<len(segment)-2*step-1)
              & inside.all(0) & (gray[edge+step,axis]-gray[edge-step,axis]>=12)
              & (abs(gray[edge+2*step,axis]-gray[edge+step,axis])<=6))
        flank=max(3,width//2)
        for k in range(flank,len(lower)-width-flank+1):
            core=lower[k:k+width]
            region=slice(k-flank,k+width+flank)
            peak=np.max(core)
            if (good[region].all() and np.ptp(core)<=.018*h
                    and abs(np.diff(lower[region])).max()<=max(2,.006*h)
                    and max(lower[k-flank],lower[k+width+flank-1])<=peak-step
                    and np.max(lower[region])==peak):
                candidates.append(float(np.median(core))+start-top)
        if candidates and np.ptp(candidates)>.008*h:
            raise SheetIssue("斜侧颏底有多个不一致的轮廓")
    if not candidates:
        raise SheetIssue("斜侧颏底缺少连续剪影")
    height=max(candidates)
    if abs(height-h)>.065*h:
        raise SheetIssue("斜侧与正侧颏部高度不一致")
    return height


def _track(diff,ys,top,h,oblique,step):
    """Trace one connected jaw, with oblique support and a cost for vertical jumps."""
    rows,cols=diff.shape
    dx=np.arange(cols)-cols//2
    # Downward light steps under the lower lip are real edges. Rank them
    # against the independent cameras and the continuity of both jaw flanks.
    prior=top+oblique-.035*h*(dx/(.105*h))**2
    distance=abs(ys[:,None]-prior)/h
    scale=max(7.,float(np.median(diff.max(axis=0))))
    scores=np.clip(diff/scale,0,1.6)-np.minimum(2.,distance*14)
    scores[(abs(dx)<.023*h)[None,:] & (distance>.048)]=-np.inf
    moves=np.arange(-2,3)
    offsets=np.arange(rows)[None,:]+moves[:,None]
    legal=(offsets>=0)&(offsets<rows)
    prev=offsets.clip(0,rows-1)
    penalty=.066*moves[:,None]**2
    parent=np.empty((cols,rows),int)
    best=scores[:,0]
    for k in range(1,cols):
        paths=np.where(legal,best[prev]-penalty,-np.inf)
        parent[k]=np.arange(rows)+moves[paths.argmax(axis=0)]
        best=paths.max(axis=0)+scores[:,k]
    if not np.isfinite(best.max()):
        raise ChinLocationError("颏底缺少跨视角连续路径")
    path=np.empty(cols,int)
    path[-1]=best.argmax()
    for k in range(cols-1,0,-1):
        path[k-1]=parent[k,path[k]]
    # Refine within the selected band only, retaining subpixel measurements.
    band=abs(np.arange(rows)[:,None]-path)<=max(2,step)
    peak=np.argmax(np.where(band,diff,-np.inf),axis=0)
    signal=diff[peak,np.arange(cols)]
    center=abs(dx)<.10*h
    if (np.median(signal[center])<7 or (signal[center]<5).mean()>.08 or
            np.min(signal[abs(dx)<=step])<5):
        raise ChinLocationError("颏底连续路径边缘证据不足")
    # Two equally plausible, separated edges must not be resolved by the prior alone.
    far=(abs(np.arange(rows)[:,None]-path)>3*step)&(distance<.046)
    rival=np.max(np.where(far,diff,0),axis=0)
    if np.mean(rival[center]>.9*signal[center])>.42:
        raise ChinLocationError("唇下阴影与颏颈边缘无法唯一分离")
    return peak


def _front(gray, x, top, h, *, oblique=None, samples=None):
    """Subpixel jaw boundary from a downward luminance step, above the neck shadow."""
    middle = int(round(x))
    spread = round(.145*h)
    xs = np.arange(middle-spread,middle+spread+1)
    ys = np.arange(round(top+.885*h),round(top+1.055*h))
    step = max(1,round(.012*h))
    if xs[0]<1 or xs[-1]>=gray.shape[1]-1 or ys[-1]+step>=gray.shape[0]:
        raise SheetIssue("正面颏底超出测量范围")
    diff = gray[ys[:,None]-step,xs] - gray[ys[:,None]+step,xs]
    diff = (diff[:,:-2]+2*diff[:,1:-1]+diff[:,2:])/4
    xs = xs[1:-1]
    if np.median(diff.max(axis=0))<7:
        raise ChinLocationError("正面颏底和颈部之间的边缘证据不足")
    raw = np.argmax(diff,axis=0)
    peak=raw if oblique is None else _track(diff,ys,top,h,oblique,step)
    support = np.abs(np.arange(len(ys))[:,None]-peak)<=2*step
    weights = np.maximum(diff,0)**2 * support
    line = (ys[:,None]*weights).sum(axis=0)/np.maximum(1,weights.sum(axis=0))
    mid = len(xs)//2
    bottom = float(np.median(line[mid-step:mid+step+1]))
    if oblique is not None and abs(bottom-top-oblique)>.048*h:
        raise SheetIssue("正面与斜侧颏底高度冲突")
    level = bottom-.035*h
    # Interpolate the two locations where the jaw crosses this elevation.
    edges = []
    for sign in (-1,1):
        seq = line[mid::sign]
        cross = np.flatnonzero(seq < level)
        if not len(cross) or cross[0]<2:
            raise ChinLocationError("无法同时定位颏底两侧边界")
        i = int(cross[0])
        if oblique is not None and (np.max(abs(np.diff(seq[:i+1])))>max(3,.008*h)
                or np.min(diff[peak[mid::sign][:i+1],np.arange(len(xs))[mid::sign][:i+1]])<4):
            raise ChinLocationError("颏底截面穿过断裂或低对比区域")
        dist = i-1+(seq[i-1]-level)/(seq[i-1]-seq[i])
        edges.append(middle+sign*float(dist))
    width = edges[1]-edges[0]
    if not .068*h < width < .30*h or abs(np.mean(edges)-middle)>.048*h:
        raise SheetIssue("颏底截面不对称或宽度异常")
    result=dict(center=round(sum(edges)/2,3), y=round(bottom,3), width=round(width,3))
    if oblique is not None:
        result["trace"]=dict(oblique=oblique,profile=h,front=round(bottom-top,3),
                             changed_columns=int(np.count_nonzero(abs(raw-peak)>2*step)),
                             edges=[round(v,3) for v in edges],level=round(level,3))
    if samples is not None:
        samples.extend(zip(xs.tolist(),line.tolist()))
    return result


def measure(im, target):
    mask, _ = silhouette(im, im.width)
    marks=landmarks(mask,1)
    if not marks or len(marks)!=3:
        raise SheetIssue("无法分离三视角")
    return measure_registered(im,target,mask,marks,recover=target=="head")


def measure_registered(im,target,mask,marks,*,recover=False):
    n, setback = _tip(np.asarray(mask),marks[2],target)
    front=marks[0]
    gray=np.asarray(im.convert("L"),dtype=float)
    oblique=_oblique(np.asarray(mask),marks[1],n,gray=gray if recover else None) if target=="head" else None
    try:
        f=_front(gray,front["cx"],front["top"],n,oblique=oblique)
    except ChinLocationError:
        if not recover or target!="body":
            raise
        # An isolated lip shadow cannot establish frontal head height. Require
        # both other cameras and the full bilateral trace before recovering it.
        oblique=_oblique(np.asarray(mask),marks[1],n)
        f=_front(gray,front["cx"],front["top"],n,oblique=oblique)
    h=f["y"]-front["top"]
    if abs(h/n-1)>.065:
        raise SheetIssue("正面和正侧头高差过大")
    # Mouth crease on the front midline, used only as a vertical constraint.
    x=round(f["center"])
    y=front["top"]+round(.795*h)
    r=max(1,round(.035*h))
    crop=im.crop((x-r,y,x+r+1,front["top"]+round(.897*h)))
    light=np.asarray(crop.convert("L"),dtype=float).mean(axis=1)
    if light.max()-light.min()<5:
        raise SheetIssue("无法可靠定位正面唇缝")
    mouth=int(np.argmin(light))+y
    return dict(**f,head=round(h,3),mouth=mouth,lower=round((f["y"]-mouth)/h,5),
                setback=setback, profile_height=n, cuts=[row["cx"] for row in marks],
                tops=[row["top"] for row in marks], side=marks[2]["x0"])


def surface_frame(im):
    """An independent frame for eyes and ears. No inferred frontal chin or lip."""
    mask,_=silhouette(im,im.width)
    marks=landmarks(mask,1)
    if not marks or len(marks)!=3:
        raise SheetIssue("局部返修无法核对三视角")
    n,setback=_tip(np.asarray(mask),marks[2],"head")
    oblique=_oblique(np.asarray(mask),marks[1],n)
    tops=[m["top"] for m in marks]
    stop=min(tops)+int(.76*min(oblique,n))
    return dict(head=n,oblique=oblique,setback=setback,cuts=[m["cx"] for m in marks],
                tops=tops,stop=stop,lower_sha256=sha256(np.asarray(im)[stop:].tobytes()).hexdigest())


def surface_only(base,out,windows,edit,original):
    import clay_relief
    frame=edit["surface_lock"]["frame"]
    if (edit["controls"] or any(o["part"] not in ("眼睑","耳廓") or o["op"]!="曲面"
                              for o in edit["operations"])):
        raise SheetIssue("颏部未定位，仅允许独立眼睑和耳内曲面操作")
    if not all(surface_frame(im)==frame for im in (original,Image.fromarray(base))):
        raise SheetIssue("局部返修的下脸保护基准变化")
    pin=protection(base,frame,edit)
    metrics=clay_relief.fit(base,out,frame,edit,windows,pin)
    if (np.any(out[frame["stop"]:]!=base[frame["stop"]:]) or
            np.any(out[pin==1]!=base[pin==1]) or surface_frame(Image.fromarray(out))!=frame):
        raise SheetIssue("独立曲面编辑改变了冻结区域或三视角定位")
    return dict(mode="surface_only",anchor=frame,lower_changed=0,peak=[0.,0.,0.],shape_metrics=metrics)


def reference_edit(job, history):
    """Same-design white sheet only. No approved or rejected score is inherited."""
    # The arbitration entry point also loads the cranial and chin solvers.
    from sheet_arbitration import scope
    if (job.get("mode")!="full" or job.get("i")!=0 or job.get("refine_base")
            or "drawing_limit" not in job or not job.get("design_reference")
            or "颏底" not in scope(job)["adjustable"]):
        return
    if history:
        last=history[-1]
        if not job.get("fix") or last.get("fatal") or last.get("unresolved"):
            return
        if last.get("version_review",{}).get("approved") is not False:
            return
        if last.get("arbitration",{}).get("decision")!="resolve":
            return
        if any(msg.startswith("差异审查") for msg in last.get("issues",[])):
            return
    # A vetoed candidate may be compared, never used as the identity anchor.
    zones=["面部轮廓"] if job["target"]=="body" else ["颧颊","下颌角","颏底"]
    # When the identity reviewer rejected a wider outline, fit a narrower
    # transverse increment from the same verified source, without compounding.
    factor = 1.0
    if history:
        previous=last.get("local_edit",{})
        if previous.get("contour"):
            factor=previous.get("gain_factor",1.0)*.65
    measured=job.get("design_measurement")
    return dict(width_lock=measured,gain_factor=round(factor,4),file="design-reference.png",sha256=job["design_reference"]["sha256"],
                zones=zones,chin_anchor=True,controls={"转角":1} if measured else {"颏底":1,"平颏":1,"转角":1})


def _smooth(v):
    v=np.clip(v,0.,1.)
    return v*v*(3-2*v)


def lock_errors(origin, measured, direction):
    h=origin["head"]
    limits=[("profile_height","正侧头高",0),("setback","正侧鼻颏水平差",0),
            ("mouth","正面唇缝纵坐标",0),("head","正面头高",.004*h),
            ("lower","下脸比例",.004)]
    if not direction:
        limits.append(("width","颏底截宽",.002*h))
    return [dict(key=k,label=name,expected=origin[k],actual=measured[k],limit=limit)
            for k,name,limit in limits if abs(origin[k]-measured[k])>limit]


def check_lock(origin, measured, direction):
    if errors:=lock_errors(origin,measured,direction):
        detail="、".join(f'{e["label"]} {e["expected"]}→{e["actual"]}（允许差 {e["limit"]:.4g}）' for e in errors)
        raise SheetIssue("几何锁未通过 · "+detail)


def _edge_pin(distance, left, view, h, edit):
    """Fit the soft transition locally. The outer .009 head heights stay pinned."""
    gap=distance/h-.009
    pin=1-_smooth(gap/.024)
    height,width=gap.shape
    margin=max(1,round(.04*h))
    for row in edit.get("landmarks",[]):
        if row["view"]!=sheet_landmarks.VIEWS[view]:
            continue
        for _,(x,y,r,b) in sheet_landmarks.sites(row):
            x-=left
            r-=left
            if x<0 or y<0 or r>width or b>height:
                raise SheetIssue(row["view"]+"标志位超出对应视角")
            clearance=gap[y:b,x:r].min()
            if clearance>.012:
                continue
            # Leave a smooth ramp at least one sample radius wide. A point
            # too close to the fixed rim will still fail full-box coverage.
            ramp=max(.014,1.4*clearance)
            l,t=max(0,x-margin),max(0,y-margin)
            u,v=min(width,r+margin),min(height,b+margin)
            yy,xx=np.ogrid[t:v,l:u]
            d=np.hypot(np.maximum(0,np.maximum(x-xx,xx-r+1)),
                       np.maximum(0,np.maximum(y-yy,yy-b+1)))
            feather=ramp+(.024-ramp)*_smooth(d/margin)
            local=pin[t:v,l:u]
            np.minimum(local,1-_smooth(gap[t:v,l:u]/feather),out=local)
    return pin


def _outline_distance(region,h):
    """Truncated Euclidean clearance to every visible edge, including ear gaps.

    A row may cross ear, background and temple. The outermost pair alone
    changes abruptly at the first ear row. Minimise over nearby rows too.
    """
    inside=region!=0
    radius=int(np.ceil(.033*h))+1
    x=np.arange(inside.shape[1],dtype=np.int32)
    def run(mask):
        return x-np.maximum.accumulate(np.where(mask,-1,x),axis=1)
    horizontal=np.minimum(run(inside),run(inside[:,::-1])[:,::-1])
    squared=np.minimum(horizontal,radius)**2
    best=squared.copy()
    for dy in range(1,min(radius,len(inside))):
        np.minimum(best[dy:],squared[:-dy]+dy*dy,out=best[dy:])
        np.minimum(best[:-dy],squared[dy:]+dy*dy,out=best[:-dy])
    return np.sqrt(best)-1


def protection(base, ref, edit):
    """Pin the actual silhouette, not just the difference between two moving tips."""
    h=ref["head"]
    y,x=np.ogrid[:base.shape[0],:base.shape[1]]
    # Feather both lip corners while holding the central seam in register.
    if edit.get("surface_lock"):
        lip=np.broadcast_to(_smooth(1+(y-ref["stop"])/(.035*h)),base.shape[:2]).copy()
    else:
        lip=_smooth((.086-abs(x-ref["center"])/h)/.042)*_smooth((.054-abs(y-ref["mouth"])/h)/.024)
        if edit.get("perioral_guard")==1:
            # Keep the commissures and their cheek junction stationary under
            # a mandibular change. Leave a soft shoulder before the jaw plane.
            band=_smooth((.206-abs(x-ref["center"])/h)/.052)
            height=_smooth((.096-abs(y-ref["mouth"])/h)/.033)
            lip=np.maximum(lip,band*height)
    # Freeze the medial canthi when the interocular separation is protected.
    if any("眼距" in c or "内眦间距" in c for c in edit.get("preserve",[])):
        eyes=_smooth((.126-abs(x-ref["cuts"][0])/h)/.034)*_smooth((.125-abs(y-ref["tops"][0]-.59*h)/h)/.035)
        # The registered medial operator alone may model the upper return.
        # Its fixed endpoint is checked again on the final image in each camera.
        if edit.get("lid_action")=="medial":
            for point in edit.get("landmarks",[]):
                if point.get("medial") and point["view"]=="正面":
                    (l,t,r,b),w=sheet_landmarks.envelope(point,(base.shape[1],base.shape[0]))
                    eyes[t:b,l:r]*=1-w
        lip=np.maximum(eyes,lip)
    mask,_=silhouette(Image.fromarray(base),base.shape[1])
    mask=np.asarray(mask)
    # Preserve the skull/face edge in every view. Only the two transverse
    # chin sections can move and are checked independently after the warp.
    for i,cx in enumerate(ref["cuts"]):
        left=0 if i==0 else round((ref["cuts"][i-1]+cx)/2)
        right=base.shape[1] if i==2 else round((cx+ref["cuts"][i+1])/2)
        region=mask[:,left:right]
        if edit.get("outline_guard")==2:
            distance=_outline_distance(region,h)
        else:
            a=np.argmax(region,axis=1)[:,None]+left
            b=right-1-np.argmax(region[:,::-1],axis=1)[:,None]
            xx=x[:,left:right]
            distance=np.minimum(xx-a,b-xx)
        edge=_edge_pin(distance,left,i,h,edit)
        edge[~region.any(axis=1)]=1
        if i<2 and not edit.get("surface_lock") and not edit.get("fixed_jaw_rim"):
            edge*=_smooth((.90-(y-ref["tops"][i])/h)/.055)
        pin=lip[:,left:right]
        np.maximum(pin,edge,out=pin)
    return lip


def pin_features(base, output, ref, edit):
    lip=protection(base,ref,edit)
    for k in range(3):
        output[:,:,k]=np.rint(output[:,:,k]*(1-lip)+base[:,:,k]*lip).astype(np.uint8)


def width_solution(ref,anchor,edit,direction):
    """Project the preferred step onto the signed, bounded feasible interval."""
    h=ref["head"]
    minimum=.003*h
    nominal=min(.018*h,.10*ref["width"])
    scale=drawing_plan.strength(edit,"展宽" if direction>0 else "收窄")
    gain=edit.get("gain_factor",1.)
    # The artist's strength caps the full nominal step. The 40% damping
    # near a boundary is a preference, not another geometric constraint.
    budget=.224*h-ref["width"] if direction>0 else ref["width"]-.10*h
    if anchor:
        delta=ref["width"]-anchor["width"]
        budget=min(budget,.036*anchor["head"]-direction*delta)
    budget=max(0.,budget)
    cap=nominal*gain*scale
    upper=min(cap,budget)
    preferred=min(nominal,max(minimum,.40*budget))*gain*scale if anchor else cap
    reason=""
    if budget<minimum:
        reason="颏底剩余横移空间小于最小有效步长"
    elif cap<minimum:
        reason="颏底授权幅度小于最小有效步长"
    step=0. if reason else direction*min(upper,max(minimum,preferred))
    return dict(direction=direction,minimum=minimum,maximum=upper,remaining=budget,
                preferred=preferred,step=step,reason=reason)


def width_step(ref,anchor,edit,direction):
    if not direction:
        return 0.
    result=width_solution(ref,anchor,edit,direction)
    if result["reason"]:
        raise SheetIssue(result["reason"])
    return result["step"]


def _jaw_trace(base,x,y,ref,i,amount,alternate):
    """Fit the visible mandible to two joined tangents along the actual edge."""
    h=ref["head"]
    cx,top=ref["cuts"][i],ref["tops"][i]
    u=(x-cx)/h
    v=(y-top)/h
    gray=base[y,x].mean(axis=2)
    response=np.abs(np.gradient(gray,axis=1))
    result=np.zeros_like(u)
    for sign in ((-1,1) if not i else (-1,)):
        # In the oblique camera the ramus starts by the lobule, well
        # posterior to the projected chin and the lit cheek plane.
        expected=.25-.84*(v-.84) if not i else .14-.61*(v-.84)-.39*np.maximum(v-.85,0)
        dist=abs(u*sign-expected)
        weights=np.where((v>.766)&(v<.917)&(dist<.094),response*np.exp(-(dist/.068)**2),0.)
        row,col=np.where(weights>np.maximum(1.8,.7*weights.max(axis=1,keepdims=True)))
        if len(np.unique(row))<.055*h:
            continue
        data=np.column_stack((np.ones(len(row)),v[row,col]-.84,np.abs(v[row,col]-.84)))
        values=sign*u[row,col]
        w=weights[row,col]
        for _ in range(3):
            params=np.linalg.lstsq(data*w[:,None],values*w,rcond=None)[0]
            w=weights[row,col]/(1+(abs(values-data@params)/.015)**2)
        a,b,c=params
        if abs(a-(.25 if not i else .14))>.085 or max(abs(b+c),abs(b-c))>3:
            continue
        t=v-.84
        edge=a+b*t+c*np.sqrt(t*t+.00008)
        radius=.075 if alternate else .055
        distance=np.abs(u*sign-edge)
        # Steepen the angle locally and leave width and both end tangents pinned.
        profile=_smooth((.073-abs(t))/.065)
        displacement=.004*h*profile
        if i:
            # Pull isolated steps back towards the robust fit. Never extrapolate
            # a correction across missing rows or reverse the two end tangents.
            support=np.bincount(row,w,minlength=len(y))
            moment=np.bincount(row,w*(values-edge[row,col])*h,minlength=len(y))
            residual=moment/np.maximum(support,1e-6)
            kernel=np.array([1.,2.,3.,2.,1.])
            bias=np.convolve(residual,kernel/9,"same")
            valid=np.convolve((support>0).astype(float),np.ones(5),"same")==5
            correction=np.where(valid,np.clip(bias,-.006*h,.006*h),0)
            displacement-=profile*correction[:,None]*(.85 if alternate else .65)
        result+=sign*displacement*np.exp(-(distance/radius)**2)*amount
    return result


def _render(base,output,windows,edit,target,ref,anchor,pinned=None):
    """Render in the fixed reference frame. Acceptance is checked by constrain."""
    h=ref["head"]
    active={"面部轮廓"} if target=="body" else {"颏底","下颌角","颧颊"}
    donor=output.copy()
    strength=np.zeros(base.shape[:2],dtype=np.float32)
    others=np.zeros_like(strength)
    for i,z,(x,y,r,t),w in windows:
        region=(strength if z in active else others)[y:t,x:r]
        np.maximum(region,w,out=region)
    strength*=1-others
    cmd=edit.get("controls",{})
    direction=cmd.get("颏底",0) if anchor or edit.get("width_lock") else 1
    if measured:=edit.get("width_lock"):
        if any(ref.get(k)!=v for k,v in measured.items()):
            raise SheetIssue("历史通过稿与颏部测量记录不一致")
    if anchor:
        check_lock(anchor,ref,1)
    lower=pinned is None and (direction or np.any(strength>.5))
    if lower and edit.get("contour_only"):
        if not anchor or target!="head" or not drawing_plan.can_reconstruct(edit) or not np.array_equal(donor,base):
            raise SheetIssue("原稿下脸重建缺少有效操作或同一几何基准")
    elif lower and not np.any((strength>.5)&np.any(donor!=base,axis=2)):
        raise SheetIssue("画师没有返回可用的下脸局部变化")
    # A width edit is orthogonal to the profile camera. Leave the entire profile
    # unchanged except for separately authorized (e.g. eyelid) regions.
    # A shared mask contains the full donor even at the first non-zero
    # eyelid weight. Blend its contribution instead of switching by membership.
    if anchor:
        shared=(strength>0)&(others>0)
        weight=others[shared,None]
        output[shared]=np.rint(base[shared]*(1-weight)+donor[shared]*weight).astype(np.uint8)
    output[(strength>0)&(others==0)]=base[(strength>0)&(others==0)]
    desired=width_step(ref,anchor,edit,direction)
    peak=[]
    for i,angle in enumerate((0,40)):
        k=cos(radians(angle))
        mid=ref["center"] if i==0 else ref["cuts"][i]+.24*h
        top=ref["tops"][i]
        # The oblique jaw window extends behind the chin-centred crop.
        # Include its taper so no displacement or donor stops at the crop.
        back=.49 if i and anchor and edit.get("reconstruction") else .40
        x0,x1=round(mid-back*h),round(mid+.36*h)
        y0,y1=round(top+.55*h),round(top+1.075*h)
        if min(x0,y0)<0 or x1>=base.shape[1] or y1>=base.shape[0]:
            raise SheetIssue("颏部塑形范围超出图像")
        y,x=np.mgrid[y0:y1,x0:x1]
        u=(x-mid)/(k*h)
        v=(y-top)/h
        field=strength[y,x]
        # Inverse, horizontal-only resampling. Feather under the lower lip and
        # at the jaw, do not translate the midpoint or move the mouth vertically.
        band=_smooth((v-.886)/.052)*_smooth((1.049-v)/.042)
        radial=_smooth((.206-abs(u))/.081)
        lateral=np.tanh(u/.041)*radial*band
        dx=.5*desired*k*lateral
        if anchor and cmd.get("平颏") and edit.get("operations"):
            # Spread just the lowest arc. The midline height and section at
            # 3.5 percent of head height are independent of this control.
            arc=_smooth((v-.968)/.019)*_smooth((1.029-v)/.025)
            dx+=.005*h*k*drawing_plan.strength(edit,"压平")*arc*np.tanh(u/.018)*_smooth((.096-abs(u))/.048)
        # Give the lower ramus a crisper turn without changing skull breadth.
        if edit.get("controls",{}).get("转角"):
            jaw=np.exp(-((abs(u)-.195)/.057)**2-((v-.838)/.052)**2)
            amount=drawing_plan.strength(edit,"转角")
            fitted=_jaw_trace(base,x,y,ref,i,amount,edit.get("reconstruction")=="residual") if edit.get("reconstruction") else None
            dx+=fitted if fitted is not None and np.any(fitted) else .0045*h*k*jaw*np.sign(u)*amount
        if anchor and cmd.get("颧颊"):
            cheek=np.exp(-((abs(u)-.222)/.064)**2-((v-.721)/.065)**2)
            dx+=.006*h*k*cheek*np.sign(u)*cmd["颧颊"]
        dx*=_smooth((field-.1)/.7)
        if anchor:
            # Distance-limited displacement at the intersection of two masks.
            # Min-plus sweeps can only reduce a requested movement, never invert it.
            dx[others[y,x]>0]=0
            for axis in (0,1):
                rate=.105 if axis==0 and edit.get("reconstruction") and cmd.get("转角") else .32
                ramp=np.arange(dx.shape[axis]).reshape((-1,1) if axis==0 else (1,-1))*rate
                amp=np.abs(dx)
                amp=np.minimum.accumulate(amp-ramp,axis=axis)+ramp
                amp=np.flip(np.minimum.accumulate(np.flip(amp+ramp,axis),axis=axis),axis)-ramp
                dx=np.sign(dx)*np.maximum(amp,0)
        if np.max(abs(np.diff(dx,axis=1)))>.55:
            raise SheetIssue("横向塑形梯度超限")
        sx=x-dx
        ix=np.floor(sx).astype(int)
        f=(sx-ix)[...,None]
        warped=(1-f)*base[y,ix]+f*base[y,ix+1]
        # Keep the artist's registered cheek and mandible shading. Exclude
        # high-contrast outline shifts, eyelids, nose, lip seam and the centreline.
        side=_smooth((abs(u)-.115)/.067)*_smooth((.335-abs(u))/.063)
        detail=side*_smooth((v-.64)/.09)*_smooth((.978-v)/.069)
        delta=donor[y,x].astype(float)-base[y,x]
        if edit.get("reconstruction"):
            # Do not inherit unregistered mouth-corner shadows from a donor.
            detail*=_smooth((abs(u)-.165)/.060)
        tone=np.clip(delta,-14,14)*(.65*detail*field)[...,None]
        change=(field>0)&(others[y,x]==0)
        if anchor:
            change=field>0
            tone+=others[y,x,None]*delta
        output[y[change],x[change]]=np.rint(warped+tone).clip(0,255).astype(np.uint8)[change]
        peak.append(round(float(np.max(abs(dx))),3))
    shape_metrics=[]
    if anchor:
        # A profile surface request has no transverse component. Interior
        # shading may change, but pin the projected silhouette before measuring.
        for i,name,(a,b,c,d),w in windows:
            if i==2 and name in active and drawing_plan.strength(edit,"曲面",name,"正侧",0):
                free=(others[b:d,a:c]==0)&(w>0)
                patch=output[b:d,a:c]
                delta=donor[b:d,a:c].astype(float)-base[b:d,a:c]
                patch[free]=np.rint(base[b:d,a:c]+np.clip(delta,-14,14)*(.65*w[...,None])).clip(0,255).astype(np.uint8)[free]
                region=others[b:d,a:c]
                region[free]=1
        if edit.get("relief_version")==1:
            import clay_relief
            shape_metrics=clay_relief.fit(base,output,ref,edit,windows,protection(base,ref,edit) if pinned is None else pinned)
        else:
            sheet_landmarks.retract_overhang(output,edit)
            pin_features(base,output,ref,edit)
    if lower and edit.get("contour_only") and not np.any((strength>.5)&np.any(abs(output.astype(np.int16)-base)>=2,axis=2)):
        raise SheetIssue("原稿重建没有产生可量测的下脸变化")
    return peak,others,shape_metrics,direction,desired


def constrain(base, output, windows, edit, target, *, anchor=None):
    """Separate projected transverse movement from lower-face height and profile depth."""
    ref=measure(Image.fromarray(base),target)
    h=ref["head"]
    anchored=edit.get("chin_anchor",False)
    peak,others,shape_metrics,direction,desired=_render(base,output,windows,edit,target,ref,anchor)
    after=measure(Image.fromarray(output),target)
    if edit.get("fixed_jaw_rim"):
        if direction or edit.get("controls",{}).get("平颏") or not anchor or target!="head":
            raise SheetIssue("固定颌缘与颏底操作冲突")
        # Recheck the actual foreground/background and visible contour in
        # both cameras, including seams where two edit windows overlap.
        masks=[np.asarray(silhouette(Image.fromarray(p),base.shape[1])[0]) for p in (base,output)]
        for i in (0,1):
            cx=ref["cuts"][i]
            left=0 if not i else round((ref["cuts"][i-1]+cx)/2)
            right=round((ref["cuts"][i+1]+cx)/2)
            top=ref["tops"][i]
            band=np.s_[round(top+.805*h):round(top+.963*h),left:right]
            if not np.array_equal(masks[0][band],masks[1][band]):
                raise SheetIssue("角度塑形改变锁定的下颌轮廓")
    if anchor:
        check_lock(anchor,after,1)
        check_lock(ref,after,direction)
        if abs(after["width"]-anchor["width"])>.036*anchor["head"]:
            raise SheetIssue("多轮颏底横移超出首稿累计范围")
    if edit.get("width_lock"):
        check_lock(ref,after,0)
    gain=after["width"]-ref["width"]
    side=ref["side"]
    changed=np.any(output!=base,axis=2)
    side_changes=int((changed[:,side:]&(others[:,side:]==0)).sum())
    if side_changes or after["setback"]!=ref["setback"] or after["profile_height"]!=ref["profile_height"]:
        raise SheetIssue("横向修形导致侧面颏尖或下脸投影变化")
    if (abs(after["head"]-h)>.004*h or after["mouth"]!=ref["mouth"]
            or abs(after["lower"]-ref["lower"])>.004):
        raise SheetIssue("横向修形导致下脸纵向比例改变")
    if direction and not .35 <= gain/desired <= 1.65:
        raise SheetIssue("正面颏底宽度未落在目标范围内")
    if direction and edit.get("width_solution") and direction*gain>edit["width_solution"]["remaining"]:
        raise SheetIssue("实测颏底横移超出剩余几何范围")
    def metrics(row):
        return {name:row[name] for name in ("width","head","mouth","lower","setback","profile_height")}
    return dict(before=metrics(ref),after=metrics(after),anchor=metrics(anchor) if anchor else None,gain=round(gain,3),requested=round(desired,3),
                peak=peak+[0.0],side_changes=side_changes,reference=anchored,shape_metrics=shape_metrics,
                trace=after.get("trace"))
