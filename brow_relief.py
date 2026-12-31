"""Transfer the brow volume of the same character between two clay cameras.

A sagittal silhouette provides the displacement. Three independent visible
brow arcs constrain its sign and the change in the projected surface normal.
Never use colour, a blind age estimate or a previous draft as a depth value.
"""
import re

import numpy as np
from PIL import Image, ImageFilter

from facial_planes import _probe, _smooth
from proportion import silhouette
from recognition import SheetIssue


def enabled(job):
    """A paired clay registration cannot override a brief asking for a soft or fixed brow."""
    from facial_planes import authorized
    if (job.get("brow_registration") != 1 or job.get("head_registration") != 3
            or not authorized(job["spec"])):
        return False
    for clause in re.split("[，。；,;！!\\n]", job.get("brief","")):
        if (re.search("眉弓|眉骨|眼窝|眼眶|眶上|眶眉|眉眼|五官", clause)
                and re.search("保持|沿用|固定|锁|保留|不|禁|勿|避免|浅|柔|平缓|低平", clause)):
            return False
    return True


def _profile(im, frame, mask):
    """Measure the forehead crest and the nasal root with two edge estimators."""
    h = frame["profile_height"]
    rows = np.arange(round(.393*h), round(.692*h))
    y = frame["tops"][2] + rows
    start = frame["side"]
    if h < 105 or y[0] < 0 or y[-1] >= im.height or not 0 <= start < im.width:
        raise SheetIssue("正侧眉弓采样范围不足")
    band = np.asarray(mask)[y, start:] != 0
    if not np.all(band.any(axis=1)):
        raise SheetIssue("正侧眉弓轮廓缺行")
    col = im.width - 1 - np.argmax(band[:, ::-1], axis=1)
    r = max(3, round(.018*h))
    if col.min()-r <= start or col.max()+r >= im.width or np.max(abs(np.diff(col))) > 2:
        raise SheetIssue("正侧前额轮廓不连续")
    offsets = np.arange(-r, r+1)
    rgb = np.asarray(im)[y[:, None], col[:, None]+offsets].astype(float)
    d = np.linalg.norm(rgb - rgb[:, -1:, :], axis=2)
    if np.percentile(d[:, 0], 10) < 9:
        raise SheetIssue("正侧眉弓缺少明暗边界")
    # Centre of the outward intensity fall, and area of the antialias ramp.
    # Both must see the same depth in units of profile height.
    weights = np.maximum(0, -np.diff(d, axis=1))
    x = offsets[:-1]+.5
    weights *= np.exp(-(x/(1+.004*h))**2)
    if weights.sum(1).min() < 2:
        raise SheetIssue("正侧轮廓过弱")
    grad = col + (weights*x).sum(1)/weights.sum(1)
    area = col-r-.5 + np.clip(d/np.maximum(1, d[:, :1]), 0, 1).sum(1)
    z = rows/h
    crest = (z > .44) & (z < .55)
    root = (z > .565) & (z < .66)
    def section(edge):
        a = np.percentile(edge[crest], 90)
        b = np.percentile(edge[root], 10)
        peak = np.median(z[crest & (edge >= a)])
        valley = np.median(z[root & (edge <= b)])
        if (a-b < max(1.15, .006*h) or a-b > .05*h or valley-peak < .07
                or edge[0] > a-.003*h or edge[-1] < b+.006*h):
            raise SheetIssue("眉弓与鼻根缺少两个独立转折")
        return [(a-b)/h, peak, valley, a]
    both = np.array([section(grad), section(area)])
    if np.any(np.ptp(both, axis=0)[:3] > [.0025, .022, .018]):
        raise SheetIssue("正侧眉弓两种边缘测量不一致")
    return dict(zip(("depth","peak","root","x"), np.mean(both, axis=0).round(6).tolist()))


def _arc(gray, frame, level, view, side):
    """Locate a continuous arc with light support above and below the crease."""
    h = frame["head"]
    left, right = (.015, .222) if view else (.106, .203)
    u = np.linspace(left, right, round((right-left)*h)+1)
    v = np.arange(-.185, -.004, .001)[:, None]
    x = frame["cuts"][view]+side*h*u
    y = frame["tops"][view]+(level+v)*h
    light = _probe(gray, x, y)
    j = np.arange(len(x))
    # Stay above the upper lid shadow, even at its elevated temporal end.
    under = np.argmin(np.where((v >= -.14) & (v <= -.055), light, np.inf), axis=0)
    offset = v[under, 0]
    recovery = np.max(np.where((v > offset+.011) & (v < offset+.046), light, 0), axis=0)
    trough = light[under,j]
    forehead = np.mean(light[:18], axis=0)
    valid = ((offset > -.138) & (offset < -.057) & (forehead-trough > 9)
             & (recovery-trough > 8) & (trough > 100) & (forehead < 250))
    index = np.flatnonzero(valid)
    jumps = abs(np.diff(offset[index])) > max(.009, 1.75/h)
    groups = np.split(index, np.flatnonzero((np.diff(index) != 1) | jumps)+1)
    a = max(groups, key=len)
    if len(a) < max(7, .052*h):
        raise SheetIssue("眶上缘缺少连续支撑")
    slope, constant = np.polyfit(u[a], offset[a], 1)
    if (not .12 < slope*(1 if view else -1) < .92
            or np.max(abs(offset[a]-slope*u[a]-constant)) > .012):
        raise SheetIssue("眉弓方向与眼睑或鼻根混淆")
    # Measure the same section of the arc, independent of its horizontal
    # projection. Normalise by forehead luminance to suppress exposure gain.
    mid = a[(offset[a] >= -.112) & (offset[a] <= -.074)]
    if len(mid) < max(4, .026*h):
        raise SheetIssue("眶上缘中段缺测")
    contrast = (recovery-trough)*220/forehead
    return dict(slope=round(float(slope), 6), intercept=round(float(constant+level), 6),
                span=u[a[[0,-1]]].round(6).tolist(),
                contrast=round(float(np.median(contrast[mid])), 4),
                white=round(float(np.median(forehead[mid])), 3))


SITES = {"正面左": (0,-1), "正面右": (0,1), "斜侧": (1,1)}


def observe(im, frame, level, mask=None):
    if not level or not .50 <= level <= .62 or frame["head"] < 105:
        raise SheetIssue("眉弓缺少本人双眼高度参照")
    if mask is None:
        mask = silhouette(im, im.width)[0]
    profile = _profile(im, frame, mask)
    gray = np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(.006*frame["head"])), float)
    arcs = {key: _arc(gray, frame, level, *site) for key,site in SITES.items()}
    return dict(profile=profile, arcs=arcs)


def solve(reference, current, height):
    """A single nonnegative coefficient, with a veto from each camera."""
    ref, now = reference["profile"], current["profile"]
    missing = ref["depth"] - now["depth"]
    if (not max(.003, .65/height) < missing < .019
            or abs(ref["peak"]-now["peak"]) > .046
            or abs(ref["root"]-now["root"]) > .03):
        raise SheetIssue("正侧眉弓无同位置可确认的深度不足")
    limits = [.0065, .86*missing]
    for site in SITES:
        a, b = reference["arcs"][site], current["arcs"][site]
        delta = a["contrast"] - b["contrast"]
        if (abs(a["white"]-b["white"]) > 15 or abs(a["slope"]-b["slope"]) > .2
                or not 2.2 < delta < 20):
            raise SheetIssue(site+"眶上缘光照、走向或起伏不支持同向重建")
        # Maximum slope of the inferior half of the relief, projected to
        # the camera. Leave a margin for the second derivative of the light.
        limits.append(.9*delta/(1350 if site=="斜侧" else 1640))
    return round(float(min(limits)), 7)


def _roof(v, peak, upper, lower):
    """C1 roof with a long frontal transition and short orbital return."""
    return _smooth(1-np.maximum((peak-v)/upper, (v-peak)/lower))


def _patch(original, frame, site, section, thickness):
    """Project depth and its normal. Do not paint a stripe along the crease."""
    profile = site == "正侧"
    i, sign = (2,1) if profile else SITES[site]
    h = frame["profile_height"] if profile else frame["head"]
    top = frame["tops"][i]
    cx = frame["cuts"][i]
    if profile:
        l, r = round(section["x"]-.137*h), round(section["x"]+.043*h)
        t, b = round(top+.28*h), round(top+.596*h)
    else:
        lo, hi = section["span"]
        x1, x2 = sorted((cx+sign*(lo-.057)*h, cx+sign*(hi+.057)*h))
        l, r = round(x1), round(x2)
        t, b = round(top+.13*h), round(top+.62*h)
    if min(l,t) < 1 or r >= original.shape[1]-1 or b >= original.shape[0]-1:
        raise SheetIssue(site+"眉弓局部空间不足")
    y, x = np.mgrid[t:b, l:r]
    v = (y-top)/h
    if profile:
        peak = section["peak"]
        stop = min(.592, section["root"]-.023)
        if stop-peak < .044:
            raise SheetIssue("正侧眉弓与鼻根间过渡过窄")
        weight = _smooth(((x-section["x"])/h+.066)/.041)*_smooth((r-1-x)/(.033*h))
        surface = thickness*weight*_roof(v, peak, .142, stop-peak)
        # The visible boundary moves in the image plane for a lateral view.
        dx, light = surface*h, 0
    else:
        u = sign*(x-cx)/h
        # Continue the fitted tangent, gradually flattening both ends.
        beyond = u-np.clip(u,lo,hi)
        arc = section["intercept"]+section["slope"]*(u-beyond+.016*np.tanh(beyond/.016))
        weight = _smooth((u-lo+.052)/.077)*_smooth((hi+.052-u)/.077)
        surface = thickness*weight*_roof(v, arc-.031, .093, .054)
        sin, cos = (.64278761, .76604444) if i else (0.,1.)
        dx = h*sin*surface
        gy, gx = np.gradient(cos*h*surface)
        light = 78*((.71+.69*gy+.15*gx)/np.sqrt(1+gx*gx+gy*gy)-.71)
        light[surface==0] = 0
    stretch = max(float(abs(g).max()) for g in np.gradient(surface*h))
    if (stretch > .34 or np.max(np.abs(light)) > 12
            or surface[[0,-1]].any() or surface[:,[0,-1]].any()):
        raise SheetIssue(site+"眉弓转折过急或超出连续区")
    src = x-dx
    j = np.floor(src).astype(int)
    f = (src-j)[...,None]
    value = original[y,j]*(1-f)+original[y,j+1]*f
    patch = np.rint(value + np.asarray(light)[...,None]).clip(0,255).astype("uint8")
    delta = (patch!=original[t:b,l:r]).any(2)
    if np.any(delta & (surface==0)) or delta.sum() < .0009*h*h:
        raise SheetIssue(site+"眉弓有效变化范围不符")
    receipt = dict(view=site, box=[l,t,r,b], pixels=int(delta.sum()),
                   gradient=round(stretch, 5), shift=round(float(dx.max()), 4))
    return patch, receipt


def _check(reference, before, after):
    """Each observed depth and light difference must converge independently."""
    errors = {}
    for site in (*SITES, "正侧"):
        def distance(item):
            if site == "正侧":
                return abs(reference["profile"]["depth"]-item["profile"]["depth"])
            return abs(reference["arcs"][site]["contrast"]-item["arcs"][site]["contrast"])
        a, b = distance(before), distance(after)
        if a-b < (.0008 if site=="正侧" else .75):
            raise SheetIssue(site+"眉弓重测未向本人白模收敛")
        errors[site] = [round(a,6),round(b,6)]
    return errors


def protect_lids(im, candidate, frame):
    import medial_lid
    import sheet_landmarks
    before, after = map(medial_lid.gray, (im,candidate))
    delta = np.any(np.asarray(im)!=np.asarray(candidate),axis=2)
    h = frame["head"]
    pad = max(2,round(.007*h))
    for i, (cx,top) in enumerate(zip(frame["cuts"], frame["tops"], strict=True)):
        for sign in ((1,-1) if not i else (1,)):
            arcs = [sheet_landmarks._eye(g,(cx,top,h),i,sign,upper_arc=True) for g in (before,after)]
            if any(arcs[0][k] != arcs[1][k] for k in ("upper_arc","tip","meeting")):
                raise SheetIssue("眉弓重建改变上睑走向或外眦交会点")
            x,y = np.transpose(arcs[0]["upper_arc"])
            if len(x)<.04*h or min(x.min(),y.min()) < pad:
                raise SheetIssue("上睑保护区支撑不足")
            distance = np.arange(-pad,pad+1)
            if delta[y[:,None,None]+distance[:,None], x[:,None,None]+distance].any():
                raise SheetIssue("眉弓重建进入上睑保护区")


def fit(im, frame, level, reference, height, *, before=None):
    if frame["head"] < 320:
        raise SheetIssue("头稿分辨率不足以重建眶缘")
    if before is None:
        before = observe(im, frame, level)
    thickness = solve(reference, before, height)
    base = np.asarray(im)
    out = base.copy()
    views = []
    for site, section in [*before["arcs"].items(), ("正侧",before["profile"])]:
        patch, row = _patch(base, frame, site, section, thickness)
        l,t,r,b = row["box"]
        out[t:b,l:r] = patch
        views.append(row)
    if sum(row["pixels"] for row in views) != int((out!=base).any(2).sum()):
        raise SheetIssue("眉弓区域交叠")
    candidate = Image.fromarray(out)
    protect_lids(im, candidate, frame)
    after = observe(candidate, frame, level)
    errors = _check(reference, before, after)
    return candidate, dict(views=views, before=before, after=after, errors=errors,
                           thickness=thickness, method="paired-brow-v1")
