"""Match both visible lid margins to the same measured clay corner.

The globe supplies a contact, not necessarily the image-space vertex. Keep its
projection and the original aperture fixed. Transfer only the transverse relief
of the adjacent upper and lower margins, inside the authorised outer corner.
"""
from copy import deepcopy
import math

import numpy as np

import clay_relief as clay
import lid_turn
import orbit_patch as orbit
import sheet_landmarks as marks
from recognition import SheetIssue

# Include both fillets used by orbit_patch.render as well as broader turns.
RADII = (.0055, .007, .010, .014)
STEPS = (1., .8, .7, .6, .4)
LUMA = np.array([.299, .587, .114])


def reference(row):
    model = row["orbit"]
    upper, lower = model.get("landing_ref"), model.get("lower_support")
    if not upper or not lower or row["h"] < 320:
        return
    x, y = row["meeting"]
    cx, cy = model["contact"]
    m = upper["slope"]
    z = cy-y + row["h"]*upper["offset"] + m*(x-cx)*row["side"]
    if abs(z) > .01*row["h"] or abs(m) > .45 or lower["length"] < .045*row["h"]:
        return
    return dict(view=row["view"], side=row["side"], h=row["h"], origin=[x,y],
                upper=[z,m], lower=[lower["start"],lower["curve"]])


def measure(gray, ref):
    """Independent vertical and horizontal scans on the *fixed* original axes."""
    x, y = ref["origin"]
    h, sign = ref["h"], ref["side"]
    z, m = ref["upper"]
    b, c = ref["lower"]
    # Start beyond the turn. End before the native samples used for transfer.
    d = np.arange(round(.009*h), round(.025*h)+1)
    radius, step = round(.013*h), round(.004*h)
    errors = []
    for horizontal, q in enumerate((z+m*d, d*(b+c*d))):
        v = np.rint(q).astype(int) + np.arange(-radius,radius+1)[:,None]
        if horizontal:
            i, j, di, dj = x+sign*v, y+d, sign*step, 0
        else:
            i, j, di, dj = x+sign*d, y+v, 0, step
        if (i.min()<abs(di) or j.min()<abs(dj) or i.max()+abs(di)>=gray.shape[1]
                or j.max()+abs(dj)>=gray.shape[0]):
            return
        drop = gray[j-dj,i-di].astype(float)-gray[j+dj,i+di]
        k = drop.argmax(0)
        peaks = drop == drop.max(0)
        if (k==0).any() or (k==2*radius).any() or (len(drop)-peaks[::-1].argmax(0)-k>2).any():
            return
        idx = np.arange(len(d))
        left, mid, right = drop[k-1,idx], drop[k,idx], drop[k+1,idx]
        curvature = 2*mid-left-right
        if (mid<10).any() or (curvature<=0).any():
            return
        residual = v[k,idx] + .5*(right-left)/curvature - q
        errors.append(round(float(np.sqrt(np.mean(residual**2))),4))
    return errors


def _section(base, ref, upper):
    """Subpixel cross-section from untouched skin to aperture on this same eye."""
    x, y = ref["origin"]
    h, sign = ref["h"], ref["side"]
    d = np.arange(round(.034*h),round(.045*h)+1)
    p, q = ref["upper" if upper else "lower"]
    axis = p+q*d if upper else (p+q*d)*d
    band = np.arange(-round(.020*h),round(.016*h)+1)
    samples = axis[:,None]+band
    i = np.floor(samples).astype(int)
    weight = (samples-i)[...,None]

    def rgb(a):
        ix, iy = (x+sign*d[:,None], y+a) if upper else (x+sign*a, y+d[:,None])
        if ix.min()<0 or iy.min()<0 or ix.max()>=base.shape[1] or iy.max()>=base.shape[0]:
            raise SheetIssue("眼角原生截面超出画幅")
        return base[iy,ix]

    profile = np.median((1-weight)*rgb(i)+weight*rgb(i+1),axis=0)
    edge = (profile-np.median(profile[band<-.009*h],axis=0)) @ LUMA
    step = round(.004*h)
    g = edge[:-2*step]-edge[2*step:]
    k = int(g.argmax())
    if k==0 or k==len(g)-1 or g[k]<10 or np.ptp(np.flatnonzero(g==g[k]))>1:
        raise SheetIssue("眼角缺少唯一可辨的睑缘截面")
    shift = band[k+step]+.5*(g[k+1]-g[k-1])/(2*g[k]-g[k-1]-g[k+1])
    if abs(shift)>.006*h:
        raise SheetIssue("睑缘截面偏离已登记的上下睑")
    edge = np.interp(band+shift,band,edge)
    relief = np.minimum(2.,edge*(.9 if upper else 1.))*orbit.ease((band+.009*h)/(.007*h))
    return band, relief


def _surface(base, row, ref, radius, box, mask, amount):
    if radius not in RADII or reference(row)!=ref:
        raise SheetIssue("外眦曲率或配准基准与预检不符")
    x, y = ref["origin"]
    h, sign = ref["h"], ref["side"]
    z, m = ref["upper"]
    b, c = ref["lower"]
    l,t,r,bottom = box
    yy,xx = np.mgrid[t:bottom,l:r]
    u, v = (xx-x)*sign, yy-y
    # Join the two signed distances with a C1 rounded intersection. Allow a
    # short, bounded turn toward the projected globe when it lies too far out.
    top = (v-z-m*u)/math.hypot(1,m)
    gap = (x-row["orbit"]["contact"][0])*sign
    turn = np.clip(gap-.007*h,0,.004*h)*orbit.ease((.019*h-abs(v))/(.015*h))
    length = np.hypot(1,b+2*c*v)
    low = (u-b*v-c*v*v+turn)/length
    width = radius*h
    blend = np.clip(.5+.5*(low-top)/width,0,1)
    dist = low*(1-blend)+top*blend-width*blend*(1-blend)
    upper = np.interp(dist*math.hypot(1,m), *_section(base,ref,True))
    lower = np.interp(dist*length, *_section(base,ref,False))
    light = orbit.rim_light(base,row)
    flank = (u<-.012*h)&(u>-.035*h)&(v>.012*h)&(v<.030*h)
    if flank.sum()<12:
        raise SheetIssue("外眦缺少同机位皮肤采样")
    color = np.median(base[t:bottom,l:r][flank],axis=0)
    w = orbit.ease(.5+.5*(low-top)/(.015*h))
    target = color+(light+2-color@LUMA)+(w*upper+(1-w)*lower)[...,None]
    taper = orbit.ease((.035*h-np.hypot(u,v))/(.018*h))
    taper *= orbit.ease((dist+.016*h)/(.011*h))*orbit.ease((.012*h-dist)/(.008*h))
    return target, (taper*mask*min(1.,amount*1.25))[...,None]


def _mix(src, target, alpha, step):
    if step not in STEPS:
        raise SheetIssue("外眦局部步长越界")
    return np.rint(src+(target-src)*(alpha*step)).clip(0,255).astype("uint8")


def apply(base, out, row, amount):
    fit = row["orbit"]["canthus_fit"]
    box, mask = marks.envelope(row,(base.shape[1],base.shape[0]))
    l,t,r,b = box
    ref = fit["reference"]
    if "trough" in ref:
        if fit["step"]!=1. or lid_turn.reference(clay._gray(base),row)!=ref:
            raise SheetIssue("眼裂暗谷或转角步长与预检不一致")
        target, alpha = lid_turn.surface(base,ref,fit["radius"],fit["width"],box,mask,amount)
    else:
        target, alpha = _surface(base,row,ref,fit["radius"],box,mask,amount)
    out[t:b,l:r] = _mix(out[t:b,l:r],target,alpha,fit["step"])


def _read(gray, ref):
    edges = measure(gray,ref)
    if edges and "trough" in ref:
        return edges+lid_turn.deviation(gray,ref)
    return edges


def _checked(gray, stamp):
    ref = stamp["reference"]
    current = _read(gray,ref)
    if current is None or any(x>y for x,y in zip(current,stamp["measured"],strict=True)):
        return
    result = dict(stamp,measured=current)
    if "trough" in ref:
        found = marks._eye(gray,stamp["camera"],marks.VIEWS.index(ref["view"]),ref["side"])
        drift = round(math.dist(found["meeting"],ref["origin"]),4)
        if drift>stamp["drift"]:
            return
        result.update(drift=drift)
    return result


def verify(gray, row, quality=None):
    """Check the final pinned pixels, including donor and neighbouring edits."""
    model = row["orbit"]
    fit = model.get("canthus_fit") or model["retained_canthus"]
    ref = fit["reference"]
    result = _checked(gray,fit)
    if ref["side"]!=row["side"] or ref["view"]!=row["view"] or not result:
        raise marks.LidConflict(row,"外眦连续性","上下睑固定截面的改善未能保留")
    if quality is not None and "canthus_fit" in model:
        if not _holds(fit["limits"],quality,gray,row,native="trough" in ref):
            raise marks.LidConflict(row,"外眦连续性","原位悬挑、暗缝或衔接退化")
    return result


def retain(gray, row, stamp):
    ref = stamp["reference"]
    if (_checked(gray,stamp)!=stamp or ref["view"]!=row["view"]
            or ref["side"]!=row["side"] or abs(ref["h"]-row["h"])>.018*ref["h"]
            or math.dist(ref["origin"],row["meeting"])>.034*ref["h"]):
        raise marks.LidConflict(row,"继承定位","无法在同一眼角复现上一稿的截面")
    row["orbit"]["retained_canthus"] = dict(stamp,prior=stamp["measured"])


def _history(job, edit):
    if not job.get("events"):
        return
    event = job["events"][-1]
    if (event.get("hash")!=edit.get("sha256") or event.get("file")!=edit.get("file")
            or event.get("i")!=0 or event.get("same_identity") is not True
            or event.get("fatal") or event.get("unresolved")):
        return
    assembly = event.get("head_assembly",{})
    previous = event.get("local_edit",{})
    if (assembly and assembly==job.get("head_assembly") and assembly.get("output")==event["hash"]
            and assembly.get("outside")==0 and assembly.get("source")==job.get("body_clay",{}).get("sha256")):
        fit = assembly.get("construction",{}).get("applied",{}).get("眼睑",{})
        return [item["canthus"] for item in fit.get("preview",[]) if item.get("canthus")]
    elif (previous and previous.get("output")==event["hash"] and previous.get("outside")==0
          and previous.get("plan_hash") and not previous.get("error")):
        return previous.get("contour",{}).get("canthi",[])


def inherit(job, edit, base):
    """Carry a measured limit, never a command to subtract a second time."""
    stamps = _history(job,edit)
    if not stamps:
        return
    gray = clay._gray(base)
    for row in edit["landmarks"]:
        if not row.get("orbit"):
            continue
        matches = [p for p in stamps if p["reference"]["view"]==row["view"]
                   and p["reference"]["side"]==row["side"]]
        if len(matches)>1:
            raise marks.LidConflict(row,"继承定位","同一相机同侧存在多份转角记录")
        if matches:
            retain(gray,row,matches[0])


def carry(job, edit, base, out, contour):
    """An ear-only or single-view repair must not drop the other corners."""
    stamps = _history(job,edit)
    if not stamps:
        return
    def key(stamp):
        ref = stamp["reference"]
        return ref["view"],ref["side"]
    active = {key(s) for s in contour.get("canthi",[])}
    if len(set(map(key,stamps)))!=len(stamps):
        raise SheetIssue("同一眼角有多份跨轮记录")
    before = after = None
    for stamp in stamps:
        if key(stamp) in active:
            continue
        if before is None:
            before,after = clay._gray(base),clay._gray(out)
        if _checked(before,stamp)!=stamp:
            raise SheetIssue("无法在返修底稿复现上一轮眼角截面")
        updated = _checked(after,stamp)
        if not updated:
            raise SheetIssue("相邻区域返修改变了已保留的眼角衔接")
        contour.setdefault("canthi",[]).append(dict(updated,prior=stamp["measured"]))


def _limits(quality,gray,row):
    values = {k:quality[k][1] for k in ("span","shadow","unsupported")}
    values.update(spur=round(clay._spur(gray,row),4))
    if quality.get("landing") is not None:
        values["landing"] = quality["landing"]
    if row["orbit"].get("inner"):
        values["hook"] = round(orbit.hook(gray,row),4)
    return values


def _holds(limits,quality,gray,row,*,native=False):
    if quality.get("landing") is None and not native:
        return False
    current = _limits(quality,gray,row)
    return current.keys()==limits.keys() and all(current[k]<=v for k,v in limits.items())


def _solve(base, row, op, frame, pin, item, *, corner_join=False):
    ref = reference(row)
    q = item.get("quality",{})
    native = corner_join and not row["orbit"].get("landing_ref")
    if "unsupported" not in q or (not native and (not ref or q.get("landing") is None)):
        raise SheetIssue("缺少可交叉验证的上下睑支撑")
    out = base.copy()
    clay._lid(base,out,row,op,frame,pin,"fit")
    box, mask = marks.envelope(row,(base.shape[1],base.shape[0]))
    l,t,r,b = box
    src = out[t:b,l:r].copy()
    weight = pin[t:b,l:r,None]

    def pinned(rgb):
        return np.rint(rgb*(1-weight)+base[t:b,l:r]*weight).astype("uint8")

    out[t:b,l:r] = pinned(src)
    before = clay._gray(base)
    gray = clay._gray(out)
    if native:
        ref = lid_turn.reference(before,row)
        source = measure(before,ref)
        if not source or max(source)>.003*ref["h"]:
            raise SheetIssue("原生眼裂无法通过上下睑双向截面复核")
        # If the globe lost one of the edges, the displacement is unknown.
        # Require both edges to be resolved again and check the native shadow.
        prior = (measure(gray,ref) or [None,None])+lid_turn.deviation(gray,ref)
        if prior[2]<12:
            raise SheetIssue("上睑原位暗谷无明显缺失，保留原转角")
    else:
        prior = measure(gray,ref)
    if not prior:
        raise SheetIssue("原位截面不连续或存在多个竞争边缘")
    if clay.junction_quality(row,before,gray,frame)!=q:
        raise SheetIssue("原有球面收口无法复现")
    if not native and max(prior)<.75:
        raise SheetIssue("两侧贴合误差均小于 0.75 像素，保留原转角")
    limits = _limits(q,gray,row)
    best = None
    # The filtered patch has a generous halo. Never blend a previous trial into
    # the next probe. Each step is measured against the same globe-only output.
    pad = 6
    if min(l,t,len(out)-b,out.shape[1]-r)<pad:
        raise SheetIssue("眼角距画布边界过近")
    for radius in (lid_turn.RADII if native else RADII):
        if not native:
            target, alpha = _surface(base,row,ref,radius,box,mask,op["amount"])
        for size in (lid_turn.WIDTHS if native else STEPS):
            step = 1. if native else size
            if native:
                target, alpha = lid_turn.surface(base,ref,radius,size,box,mask,op["amount"])
            out[t:b,l:r] = pinned(_mix(src,target,alpha,step))
            gray[t:b,l:r] = clay._gray(out[t-pad:b+pad,l-pad:r+pad])[pad:-pad,pad:-pad]
            errors = _read(gray,ref)
            if not errors or any(y is not None and x>y for x,y in zip(errors,prior,strict=True)):
                continue
            if native:
                if max(errors[:2])>.003*ref["h"] or errors[2]>min(12,prior[2]*.5):
                    continue
            elif max(errors)>max(prior)-.15:
                continue
            try:
                quality = clay.junction_quality(row,before,gray,frame)
                if not _holds(limits,quality,gray,row,native=native):
                    continue
                found = marks._eye(gray,frame,marks.VIEWS.index(row["view"]),row["side"])
                if (math.dist(found["meeting"],row["meeting"])>.034*row["h"]
                        or orbit.rim_light(out,row)>orbit.rim_light(base,row)+6):
                    continue
                arc = marks.lower_arc(gray,row["track"]["origin"],row["side"],row["h"])
            except SheetIssue:
                continue
            root = row["track"]["root"]
            if any(abs(arc["offset"]-root["offset"]+v*row["h"]*(arc["slope"]-root["slope"]))
                   >.012*row["h"] for v in (.025,.068)):
                continue
            loss = max(errors[:2])+.2*sum(errors[:2])+.35*quality["span"][1]
            if native:
                drift = math.dist(found["meeting"],ref["origin"])
                if drift>.008*ref["h"]:
                    continue
                loss += .3*drift+.025*sum(errors[2:])
            if best is None or loss<best[0]:
                best = loss,dict(reference=ref,prior=prior,measured=errors,limits=limits,
                                 radius=radius,step=step)
                if native:
                    best[1].update(width=size,drift=round(drift,4),camera=list(frame))
    if best:
        return best[1]
    raise SheetIssue("没有同时改善双缘贴合并保住原位悬挑、暗带与下睑位置的候选")


def refine(base, edit, frames, pin, preview, *, corner_join=False):
    """Select a bounded refinement independently, after the shared globe solve."""
    if edit.get("reconstruction")!="fit" or edit.get("inherited_solver"):
        return
    rows = [p for p in edit["landmarks"] if p.get("orbit")]
    for row,item in zip(rows,preview,strict=True):
        if (row.get("arch") or item.get("method")!="globe" or any(row["orbit"].get(k)
                for k in ("incremental","preserve_gain","profile_margin","retained_canthus"))):
            continue
        op = next(o for o in edit["operations"] if o["part"]=="眼睑" and row["view"] in o["views"])
        trial = deepcopy(row)
        try:
            fit = _solve(base,trial,op,frames[marks.VIEWS.index(row["view"])],pin,item,
                         corner_join=corner_join)
            trial["orbit"]["canthus_fit"] = fit
            fresh, = orbit._preview(base,dict(edit,landmarks=[trial]),frames,pin)
        except SheetIssue as exc:
            item["canthus_hold"] = str(exc)
            continue
        row["orbit"]["canthus_fit"] = fit
        item.update(fresh)
