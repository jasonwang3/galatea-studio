"""Measure a paired mandibular outline without treating mask dilation as width."""
import numpy as np
from PIL import Image

from proportion import silhouette
from recognition import SheetIssue


class _Obstructed(SheetIssue):
    """Only the visible bilateral tail can still be reported."""


def _edge(band, origin, *, chin=False):
    """Estimate both the line-spread centroid and the half-colour crossing."""
    delta = np.diff(band.astype(float),axis=0)
    strength = -delta.mean(2) if chin else np.linalg.norm(delta,axis=2)
    peak = strength.argmax(0)
    col = np.arange(len(peak))
    signal = strength[peak,col]
    if (peak==0).any() or (peak==len(delta)-1).any() or signal.min()<5:
        raise SheetIssue("下颌边缘缺少完整的明暗过渡")
    distance = abs(np.arange(len(delta))[:,None]-peak)
    rival = np.max(np.where(distance>2,strength,0),axis=0)
    if (rival>.88*signal).mean()>.10:
        raise SheetIssue("下颌附近存在竞争边缘")
    weights = np.maximum(0,strength)**2*(distance<=1)
    centroid = origin + (weights*(np.arange(len(delta))[:,None]+.5)).sum(0)/weights.sum(0)
    # Measure the edge along the local RGB transition. Either side can be
    # brighter and the backdrop need not be neutral.
    first = band[peak-1,col].astype(float)
    direction = band[peak+2,col]-first
    slope = (delta[peak,col]*direction).sum(1)
    if (slope<=0).any():
        raise SheetIssue("下颌截面存在反向折返")
    middle = first+.5*direction
    crossing = origin+peak+((middle-band[peak,col])*direction).sum(1)/slope
    if abs(crossing-centroid).max()>.85:
        raise SheetIssue("下颌截面半高与边缘重心不一致")
    return np.stack([centroid,crossing])


def _poles(rgb, frame):
    h, x = frame["head"], round(frame["center"])
    r = round(.024*h)
    poles = []
    for chin,center in ((False,frame["tops"][0]), (True,round(frame["y"]))):
        t,b = center-round(.021*h)-1,center+round(.023*h)+2
        if t<0 or b>len(rgb) or x-r<0 or x+r>=rgb.shape[1]:
            raise SheetIssue("头顶或颏底缺少邻域")
        band = rgb[t:b,x-r:x+r+1]
        try:
            pts = _edge(band,t,chin=chin)
        except SheetIssue:
            if chin or h>=260:
                raise
            # A low-contrast crown can have a single weak central column.
            # Require a coherent two-pixel transition and independently
            # resolved measurements on both sides of it. Never fill a gap.
            v = band.astype(float)
            wide = np.linalg.norm(v[2:]-v[:-2],axis=2)
            one = np.linalg.norm(np.diff(v,axis=0),axis=2)
            good = one.max(0)>=5
            if (wide.max(0).min()<8 or np.ptp(wide.argmax(0))>1 or good.mean()<.8
                    or not good[:r].any() or not good[r+1:].any()
                    or abs(one.argmax(0)-wide.argmax(0)-.5).max()>.5):
                raise
            pts = _edge(band[:,good],t)
        if np.max(np.ptp(pts,axis=1))>max(2,.007*h):
            raise SheetIssue("头顶或颏底轮廓不连续")
        poles.append(np.median(pts,axis=1))
    height = poles[1]-poles[0]
    if max(abs(height-h))>max(2,.018*h):
        raise SheetIssue("头顶至颏底的两次定位不一致")
    return poles[0],height


def trace(im, mask, frame, levels):
    """Follow both branches from the face interior, using the mask as seed only."""
    rgb = np.asarray(im)
    h, x = frame["head"],round(frame["center"])
    if h<105 or rgb.ndim!=3 or rgb.shape[2]!=3 or mask.shape!=rgb.shape[:2]:
        raise SheetIssue("缺少可量测的下颌轮廓")
    crown,height = _poles(rgb,frame)
    y = np.arange(int(np.floor(min(crown+height*levels[0])))-1,
                  int(np.ceil(max(crown+height*levels[-1])))+2)
    span,r = round(.38*h),max(4,round(.008*h))
    if (x-span<0 or x+span>=im.width or y[0]<0 or y[-1]>=im.height
            or not mask[y,x].all()):
        raise SheetIssue("下颌中轴或相机范围不完整")
    branches = []
    for side in (-1,1):
        strip = mask[y[:,None],x+side*np.arange(span)]>0
        seed = np.argmax(~strip,axis=1)
        if seed.min()<.145*h or seed.max()>=span-r:
            raise _Obstructed("下颌与耳颈边界无法分开")
        u = seed[:,None]+np.arange(-r,r+1)
        band = rgb[y[:,None],x+side*u].transpose(1,0,2)
        branch = _edge(band,u[:,0])
        if abs(np.diff(branch,axis=1)).max()>2.35:
            raise _Obstructed("下颌外缘穿过跳变或耳垂")
        branches.append(branch)
    if abs(branches[0]-branches[1]).max()>.040*h:
        raise SheetIssue("两侧下颌外缘不支持对称配准")
    widths = []
    for a,b,z in zip(crown,height,branches[0]+branches[1],strict=True):
        widths.append(np.interp(levels,(y-a)/b,z)/b)
    widths = np.array(widths)
    slopes = np.diff(widths,axis=1)
    if (slopes.max()>.012 or slopes.min()<-.074 or min(widths[:,0]-widths[:,-1])<.015
            or np.ptp(widths,axis=0).max()*h>1.8):
        raise SheetIssue("下颌分段未形成稳定的收束轮廓")
    return dict(crown=crown.round(4).tolist(),height=height.round(4).tolist(),
                widths=widths.round(7).tolist())


def matched_view(im, frame, scale):
    """Resample the actual front view and carry only search windows, never landmarks."""
    ratio = scale/frame["head"]
    if not .12<=ratio<=.65:
        raise SheetIssue("全身和头部采样密度不支持跨尺度复测")
    w,h = round(im.width*ratio),round(im.height*ratio)
    small = im.resize((w,h),Image.Resampling.LANCZOS)
    # Pixel coordinates denote centres. Redetect both poles in the
    # small image instead of transferring the enlarged mask boundary.
    local = dict(head=frame["head"]*h/im.height,
                 center=(frame["center"]+.5)*w/im.width-.5,
                 tops=[round((frame["tops"][0]+.5)*h/im.height-.5)],
                 y=(frame["y"]+.5)*h/im.height-.5)
    return small,local


def _matched(im, frame, scale, levels):
    small,local = matched_view(im,frame,scale)
    reduced,_ = silhouette(small,small.width)
    return trace(small,np.asarray(reduced),local,levels)


def observe(im, mask, frame, levels, *, scale=None):
    """Also measure the head at the body camera's actual sampling density."""
    result = {}
    try:
        result["native"] = trace(im,np.asarray(mask),frame,levels)
        if scale is not None:
            result["matched"] = _matched(im,frame,scale,levels)
    except SheetIssue as exc:
        result["unavailable"] = str(exc)
        if isinstance(exc,_Obstructed) and len(levels)==5:
            # These two low stations are diagnostic only. Never extrapolate
            # the hidden ramus or promote a partial trace to a shape target.
            try:
                suffix = levels[-2:]
                visible = dict(levels=list(suffix),native=trace(im,np.asarray(mask),frame,suffix))
                if scale is not None:
                    visible["matched"] = _matched(im,frame,scale,suffix)
                result["visible"]=visible
            except SheetIssue:
                pass
    return result


def residual(reference, observed):
    if not reference.get("native") or not observed.get("matched"):
        raise SheetIssue(reference.get("unavailable") or observed.get("unavailable")
                         or "缺少本人的下颌双尺度定位")
    anchor = np.asarray(reference["native"]["widths"])
    return anchor-np.asarray([observed[k]["widths"] for k in ("native","matched")])


def solve(cmd, reference, observed, body_height, levels):
    """Fit one smooth transverse field with a shared displacement in each view."""
    delta = residual(reference,observed)
    direction = np.sign(cmd["ramus"])
    measured = direction*delta.mean(axis=1)
    # A full body pixel of mask expansion can be entirely optical. The two
    # independent scales must agree on a sustained, measurable discrepancy.
    if (not direction or np.min(np.median(measured,axis=1))*body_height<.50
            or np.count_nonzero(measured.min(0)>0)<4 or measured.min()*body_height<-.5
            or np.max(abs(delta))>.05):
        raise SheetIssue("原图与同尺度轮廓未共同支持下颌截宽调整")
    desired = measured.mean(0)/2
    upper = np.clip(.95*measured.min(0),0,.023)
    slope = np.diff(np.eye(len(levels)),axis=0)*(.02/np.diff(levels))[:,None]
    bend = np.diff(slope,axis=0)
    system = np.eye(len(levels))+.42*bend.T@bend
    fit = np.clip(np.linalg.solve(system,desired),0,upper)
    # A station at its limit remains fixed while the neighbours refit.
    for _ in range(16):
        prior = fit.copy()
        for i in range(len(fit)):
            fit[i] = np.clip(fit[i]+(desired[i]-system[i]@fit)/system[i,i],0,upper[i])
        if abs(fit-prior).max()<1e-7:
            break
    return dict(cmd,stations=(direction*fit).round(6).tolist())


def validate(reference, before, after, body_height):
    old,new = (abs(residual(reference,s)) for s in (before,after))
    if (np.any(new.mean(2)>=old.mean(2)) or np.any(new.mean(1)>old.mean(1)+.5/body_height)):
        raise SheetIssue("下颌原图与同尺度截宽未同时收敛")
    return dict(before=old.mean(2).round(7).tolist(),after=new.mean(2).round(7).tolist())


def compare(reference, original, incumbent, proposed, body_height):
    """Replace a valid fit only for a joint gain at native and paired density."""
    source,old,new = [np.abs(residual(reference,v)).mean((1,2))*body_height
                      for v in (original,incumbent,proposed)]
    # A baseline whose independent measurements disagree by more than the
    # sampling precision cannot overrule the two-scale validation.
    protected = bool(np.all(old<=1.) and np.all(old<=source+.5) and np.any(old<source))
    keep = protected and not np.all(new<old)
    return dict(incumbent=old.round(6).tolist(),proposed=new.round(6).tolist(),
                protected=protected,retained=keep)


def widths(trace):
    return np.mean(trace["widths"],axis=0).round(5).tolist()


def review_note(reference, observed):
    note = "五处原始截宽取自二值剪影，低分辨率边界会受到采样影响。"
    if not reference.get("native") or not observed.get("matched"):
        if reference.get("visible") and observed.get("visible"):
            body,head=reference["visible"],observed["visible"]
            if body["levels"]==head["levels"] and head.get("matched"):
                return (note+f'仅在{body["levels"]}处可见双侧下颌，全身白模宽高比{widths(body["native"])}，'
                        f'头稿同尺度复测{widths(head["matched"])}。上段受遮挡，不外推缺测轮廓。')
        return note+"缺少可靠的同尺度轮廓，请以三视图实际转折复核。"
    return (note+f'按原图色差边缘重测五处宽度占头高的比例，全身白模{widths(reference["native"])}，'
            f'头稿原图{widths(observed["native"])}，头稿按全身头高复测{widths(observed["matched"])}。'
            '区分横向尺寸与下颌支至下颌体的转折。方向不一致时核对可见边缘、光影和斜侧体积，勿单凭截宽推断年龄。')
