"""Check the two antihelix branches on the pinned clay, independently of fit weights."""

import math
import re

import numpy as np

from recognition import SheetIssue


def requested(row, detail):
    return bool(row.get("ear_track") and row.get("inner_only") and not row.get("helix_arc")
                and row["view"] in ("正侧", "斜侧")
                and re.search("对耳轮|分叉|两脚|上下脚|三角窝", detail)
                and not re.search("(保留|不改|锁定)(对耳轮|分叉|两脚|上下脚|三角窝)", detail))


def _pairs(section, angles):
    """Two genuine local maxima separated by an interior minimum.

    A lighting ramp or the edge of the concha alone cannot supply an outer flank.
    Keep competing maxima until adjacent radii resolve the branch identity.
    """
    peaks = np.flatnonzero((section[1:-1] > section[:-2])
                           & (section[1:-1] >= section[2:])) + 1
    upper = peaks[(angles[peaks] > -18) & (angles[peaks] < 30)]
    lower = peaks[(angles[peaks] > 48) & (angles[peaks] < 96)]
    for a in upper:
        for b in lower:
            if angles[b] - angles[a] < 35:
                continue
            m = a + np.argmin(section[a:b])
            if min(m-a, b-m) < 5:
                continue
            left = section[a] - section[max(0, a-17):a].min()
            right = section[b] - section[b+1:b+18].min()
            valley = min(section[a], section[b]) - section[m]
            strength = min(left, right, valley)
            if strength >= 3:
                yield (*map(int, angles[[a, m, b]]), round(float(strength), 3))


def _track(sections, angles):
    """Longest continuous pair across radii. A missing section breaks the path."""
    best = (0, 0., [])
    prior = []
    for i, section in enumerate(sections):
        active = []
        for peak in _pairs(section, angles):
            parents = [p for p in prior if max(abs(a-b) for a, b in
                       zip(p[2][-1][1:4], peak[:3], strict=True)) <= 16]
            count, strength, path = max(parents, default=(0, 0., []))
            entry = count + 1, strength + peak[3], [*path, [i, *peak]]
            active.append(entry)
            best = max(best, entry)
        prior = active
    return dict(count=best[0], trace=best[2])


def _profiles(gray, row, box, *, columns=None):
    """Scan toward the bowl, perpendicular to the registered inner ear span."""
    from clay_relief import _sample_patch

    h, sign = row["h"], row["side"]
    fx, fy = row["fork"]
    rx, ry = row["rim"]
    cx, cy = row["concha"]
    if not (h >= 240 and sign in (-1, 1) and ry < fy < cy):
        raise SheetIssue("耳廓标志不足以定位耳甲上缘")
    slope = np.clip((cx-rx)/(cy-ry), -.38, .38)
    cols = np.linspace(.021, .045, 5) if columns is None else np.asarray(columns)
    rows = np.arange(-.018, .062, .002)
    x = fx + h*(sign*cols + slope*rows[:, None]) - box[0]
    y = fy + h*rows[:, None] - box[1]
    if not (0 <= x.min() and x.max() < gray.shape[1]-1 and
            0 <= y.min() and y.max() < gray.shape[0]-1):
        raise SheetIssue("耳甲上缘超出采样范围")
    return cols, rows, _sample_patch(gray[..., None], x, y)[..., 0].T


def _lip(rows, profile):
    # Locate the downward wall first, then its last supported crest. A
    # brighter but more distant ridge is not the upper edge of the concha.
    fall = profile[:-8] - profile[8:]
    j = int(np.argmax(np.where(rows[4:-4] > .014, fall, -np.inf)))
    wall = j + 4
    peaks = np.flatnonzero((profile[1:-1] > profile[:-2])
                           & (profile[1:-1] >= profile[2:])) + 1
    peaks = peaks[(rows[peaks] > -.008) & (peaks < wall) & (profile[peaks] > profile[wall]+3)]
    if not len(peaks) or fall[j] < 10 or rows[wall]-rows[peaks[-1]] > .022:
        return None
    crest = peaks[-1]
    split = any(rows[crest]-rows[i] >= .009 and
                min(profile[crest], profile[i])-profile[i:crest].min() >= 3 for i in peaks[:-1])
    return [round(float(rows[crest]), 5), bool(split)]


def _lip_offset(row, cols, lip):
    h, sign = row["h"], row["side"]
    tilt = row.get("obliquity", 0.)
    gap = np.clip((row["concha"][1]-row["rim"][1])/h, .048, .12)
    reach = np.clip((row["tragus"][0]-row["fork"][0])*sign/h*.70, .044, .061)
    root = .004-.017*tilt
    t = np.clip((cols-root)/(reach*(1-.15*tilt)-root), 0, 1)
    axis = (.014+.002*tilt)*(1-t) + (-.052+.10*tilt)*gap*t + .008*t*(1-t)
    delta = np.array([peak[0]-v for peak, v in zip(lip, axis, strict=True) if peak])
    if len(delta) < 4 or np.ptp(delta) > .012 or abs(np.median(delta)) > .026:
        raise SheetIssue("耳甲上沿没有足够连续的亮脊，保留原有分叉")
    return round(float(np.median(delta)), 6)


def _visible_lip(gray, row, box):
    """Trace an interrupted anterior sampling window back towards the stem.

    Start at the original innermost column. Disconnected peaks beyond an
    occlusion and competing crests cannot extend the visible run.
    """
    grid = np.arange(7,46,2)/1000.
    _, rows, profiles = _profiles(gray,row,box,columns=grid)
    points = [_lip(rows,p) for p in profiles]
    seed = 7  # .021 of head height, the first original sample
    def linked(i,j):
        a,b = points[i],points[j]
        return (a and b and not a[1] and not b[1] and abs(a[0]-b[0])<=.004)
    start = stop = seed
    while start and linked(start-1,start):
        start -= 1
    while stop+1<len(grid) and linked(stop,stop+1):
        stop += 1
    # Four of the original five probes must span at least .018 head
    # heights. Also require a continuous crest at ten distinct locations.
    if stop-start<9 or .002*row["h"]<1:
        raise SheetIssue("耳甲可见上沿过短或断开，保留原有分叉")
    support = grid[start:stop+1]
    path = points[start:stop+1]
    _lip_offset(row,support,path)
    cols = np.linspace(support[0],support[-1],5)
    _, rows, profiles = _profiles(gray,row,box,columns=cols)
    lip = [_lip(rows,p) for p in profiles]
    if not all(p and not p[1] for p in lip):
        raise SheetIssue("耳甲上沿复测出现断点或重影")
    return cols,lip,support.tolist(),path


def register(gray, row, box, *, adaptive=False):
    """Align the lower crus with the observed lip instead of adding a second one."""
    row = dict(row)
    for key in ("lip_columns","lip_support","lip_path","shoulder_fit","shoulder_check",
                "full_sections","relief_step"):
        row.pop(key,None)
    cols, rows, profiles = _profiles(gray, row, box)
    lip = [_lip(rows, p) for p in profiles]
    try:
        offset = _lip_offset(row,cols,lip)
    except SheetIssue:
        if not adaptive:
            raise
        cols,lip,support,path = _visible_lip(gray,row,box)
        offset = _lip_offset(row,cols,lip)
        row = dict(row,lip_columns=cols.tolist(),lip_support=support,lip_path=path)
    fixed = dict(row, concha_offset=offset, lip=lip)
    track = inspect(gray, fixed, box)
    # Follow a reliable inward tilt, never push the upper branch out into the helix.
    angle = np.median([s[1] for s in track["trace"]]) if track["count"] >= 4 else 0.
    lean = math.tan(math.radians(angle))-math.tan(math.radians(6))
    fixed["lean"] = round(max(0., min(.32, lean)), 6)
    return fixed


def inspect(gray, row, box):
    """Follow six arcs in the local rim-to-bowl frame on the actual grayscale image."""
    from clay_relief import _sample_patch

    h, sign = row["h"], row["side"]
    fx, fy = row["fork"]
    rx, ry = row["rim"]
    cx, cy = row["concha"]
    if not (h >= 240 and sign in (-1, 1) and ry < fy < cy):
        raise SheetIssue("耳轮和耳甲之间没有可独立采样的分叉")
    slope = np.clip((cx-rx)/(cy-ry), -.38, .38)
    tilt = row.get("obliquity", 0.)
    # Use the same registered stem as the relief. The possible peaks are
    # searched in a wide sector, without consulting its predicted intensity.
    u0, v0 = .004-.017*tilt, .014+.002*tilt
    reach = min(.045, v0 + (.435-.175*tilt) * (cy-ry)/h)
    v0 += row.get("concha_offset", 0.)
    degrees = np.arange(-40, 126, 2)
    radius = reach * np.linspace(.46, .81, 6)[:, None]
    u = u0 + radius*np.sin(np.deg2rad(degrees))
    v = v0 - radius*np.cos(np.deg2rad(degrees))
    x = fx + h*(sign*u + slope*v) - box[0]
    y = fy + h*v - box[1]
    if not (0 <= x.min() and x.max() < gray.shape[1]-1 and
            0 <= y.min() and y.max() < gray.shape[0]-1):
        raise SheetIssue("耳廓分叉超出实际采样区")
    samples = _sample_patch(gray[..., None], x, y)[..., 0]
    if not np.isfinite(samples).all():
        raise SheetIssue("耳廓分叉截面无效")
    return _track(samples, degrees)


FEATURE = "对耳轮双峰连续截面"


def _shoulder_sections(crest, row):
    """Sample across the superior crus, separately from the six radial tests."""
    h = row["h"]
    ys = np.flatnonzero(crest.max(axis=1) > .7)
    if len(ys) < max(6, .012*h) or np.any(np.diff(ys) != 1):
        return
    cols = np.arange(crest.shape[1])
    weights = crest[ys]/crest[ys].sum(axis=1,keepdims=True)
    center = weights @ cols
    sigma = np.sqrt((weights*(cols-center[:,None])**2).sum(axis=1))
    if (not np.isfinite(sigma).all() or sigma.min() < 1 or sigma.max() > .010*h
            or np.max(abs(np.diff(center))) > 1.5):
        return
    # Positive distance points into the fossa for either orientation.
    u = np.arange(-22,17)/1000.
    x = center[:,None]+row["side"]*h*u
    if x.min() < 0 or x.max() >= crest.shape[1]-1 or ys[-1] >= crest.shape[0]-1:
        return
    return ys, center, sigma, u, x


def _flank_drop(image, sections):
    from clay_relief import _sample_patch
    ys, _, _, u, x = sections
    profile = _sample_patch(image[...,None], x, ys[:,None])[...,0]
    ridge = profile[:,(u>=-.006)&(u<=.003)].max(axis=1)
    outer = profile[:,(u>=-.017)&(u<=-.009)].min(axis=1)
    inner = profile[:,(u>=.008)&(u<=.016)].min(axis=1)
    return ridge-outer, ridge-inner


def separate_shoulder(row, box, crest, weight, prior, correction, limit, render, target):
    """One bounded surface correction when an outer flank merges with the helix.

    Trace the existing branch in its registered frame. The recess and the
    rounded shoulder share a width measured on that branch. Never relocate
    the fork, alter the test arcs or apply successive strokes to the image.
    """
    from clay_relief import _ease, _sample_patch
    initial = render(correction)
    current = inspect(initial,row,box)["count"]
    if current >= max(4,inspect(prior,row,box)["count"]):
        return
    sections = _shoulder_sections(crest,row)
    if sections is None:
        return
    ys, center, sigma, _, x = sections
    outer, inner = _flank_drop(initial,sections)
    support = _sample_patch(weight[...,None],x,ys[:,None])[...,0].min(axis=1)
    # Require a coherent, measurable one-sided loss. A missing inner wall,
    # protected support or isolated low pixel does not identify this cause.
    weak = (outer<target)&(inner>=target)&(support>.8)
    runs = np.split(ys[weak],np.flatnonzero(np.diff(ys[weak])!=1)+1)
    h = row["h"]
    if max(map(len,runs)) < max(5,.010*h):
        return
    smooth = np.exp(-.5*((ys[:,None]-ys)/(.005*h))**2)
    residual = np.where(weak,np.clip(.75*(target-outer),0,6),0)
    amplitude = (smooth @ residual)/smooth.sum(axis=1)
    iy,ix = np.indices(initial.shape)
    z = row["side"]*(ix-np.interp(iy,ys,center))/np.interp(iy,ys,sigma)
    taper = _ease((iy-ys[0]+.007*h)/(.012*h))*_ease((ys[-1]-iy+.007*h)/(.012*h))
    roll = np.exp(-.5*((z+.75)/1.1)**2)-np.exp(-.5*((z+3.3)/1.12)**2)
    delta = roll*taper*np.interp(iy,ys,amplitude)*_ease((weight-.2)/.6)
    candidate = np.clip(correction+delta,-22*limit,22*limit)
    final = render(candidate)
    new_outer,new_inner = _flank_drop(final,sections)
    if (np.any(new_outer[weak]<=outer[weak]) or np.any(new_inner[weak]<target)
            or np.median(new_outer[weak]-outer[weak])<1):
        return
    # Reuse the production verifier on quantized, pinned pixels. The
    # independent full-image check runs again after composing all regions.
    try:
        result = record(row,box,prior,final)
    except SheetIssue:
        return
    if not verified([result],row["view"]):
        return
    original,_ = _flank_drop(prior,sections)
    return candidate,dict(view=row["view"],feature="上脚外侧起伏",unit="灰阶",
                          before=round(float(np.median(original[weak])),3),
                          proposed=round(float(np.median(outer[weak])),3),
                          after=round(float(np.median(new_outer[weak])),3),
                          rows=int(weak.sum()),initial_sections=current,
                          final_sections=result["after"])


def _retained(before, after):
    if len(before) != 5 or len(after) != 5:
        return False
    if any(p is not None and (not isinstance(p, list) or len(p) != 2
           or not isinstance(p[0], (int, float)) or not math.isfinite(p[0])
           or type(p[1]) is not bool) for p in [*before, *after]):
        return False
    aligned = 0
    for p, q in zip(before, after, strict=True):
        if q and q[1] and not (p and p[1]):
            return False
        if p and q and abs(p[0]-q[0]) <= .008:
            aligned += 1
    return aligned >= 4


def record(row, box, before, after):
    a, b = [inspect(gray, row, box) for gray in (before, after)]
    if b["count"] < max(4, a["count"]):
        raise SheetIssue(f'{row["view"]}对耳轮分叉未连续成形（{b["count"]}/6）')
    _, rows, profiles = _profiles(after, row, box,columns=row.get("lip_columns"))
    lip = [_lip(rows, p) for p in profiles]
    if not _retained(row["lip"], lip):
        raise SheetIssue(row["view"]+"耳甲上沿出现重影或原有亮脊移位")
    path={}
    if "lip_support" in row:
        _, rows, profiles = _profiles(after,row,box,columns=row["lip_support"])
        path=dict(columns=row["lip_support"],original=row["lip_path"],
                  revised=[_lip(rows,p) for p in profiles])
        if not _continuous_lip(path):
            raise SheetIssue(row["view"]+"可见耳甲上沿的连续复测未通过")
    return dict(view=row["view"], feature=FEATURE, unit="截面", before=a["count"],
                after=b["count"], prior_trace=a["trace"], trace=b["trace"],
                **({"lip_path":path} if path else {}),
                offset=row["concha_offset"], lean=row["lean"], lip_before=row["lip"], lip_after=lip)


def _continuous_lip(path):
    if not isinstance(path,dict):
        return False
    cols,a,b = (path.get(k) for k in ("columns","original","revised"))
    if (not all(isinstance(x,list) for x in (cols,a,b))
            or not 10<=len(cols)==len(a)==len(b)<=20 or .021 not in cols
            or not all(type(c) is float and .007<=c<=.045 for c in cols)
            or not np.allclose(np.diff(cols),.002,atol=1e-9,rtol=0)):
        return False
    for old,new in zip(a,b,strict=True):
        if (not all(isinstance(p,list) and len(p)==2 and p[1] is False and
                    type(p[0]) in (int,float) and math.isfinite(p[0]) for p in (old,new))
                or abs(old[0]-new[0])>.008):
            return False
    return all(max(abs(np.diff([p[0] for p in samples])))<=tol for samples,tol in ((a,.004),(b,.008)))


def verified(metrics, view):
    """Do not reuse an edit on the strength of contrast against the fossa alone."""
    rows = [m for m in metrics if m["view"] == view and m["feature"] == FEATURE]
    if len(rows) != 1:
        return False
    m = rows[0]
    if "lip_path" in m and not _continuous_lip(m["lip_path"]):
        return False
    trace = m.get("trace", [])
    if not (m.get("unit") == "截面" and isinstance(trace, list)
            and 0 <= m.get("before", -1) <= m.get("after", -1) == len(trace) <= 6
            and len(trace) >= 4 and _retained(m.get("lip_before", []), m.get("lip_after", []))):
        return False
    for i, point in enumerate(trace):
        if len(point) != 5 or not all(math.isfinite(v) for v in point):
            return False
        k, a, mid, b, strength = point
        if not (0 <= k < 6 and -18 < a < 30 and 48 < b < 96 and b-a >= 35
                and min(mid-a, b-mid) >= 10 and strength >= 3):
            return False
        if i and (k != trace[i-1][0]+1 or
                  max(abs(point[j]-trace[i-1][j]) for j in (1, 2, 3)) > 16):
            return False
    return True


def reproduce(before, after, edit, metrics, view):
    """Bind a claimed improvement to the previous and submitted images."""
    import clay_relief
    import sheet_landmarks

    points = [p for p in edit.get("landmarks", []) if p["part"] == "耳廓" and p["view"] == view]
    if len(points) != 1 or before.size != after.size or not verified(metrics, view):
        return False
    row = points[0]
    try:
        box, _ = sheet_landmarks.envelope(row, before.size)
        l, t, r, b = box
        old, new = [clay_relief._gray(np.asarray(im.convert("RGB")))[t:b, l:r]
                    for im in (before, after)]
        expected = record(register(old,row,box,adaptive=edit.get("cartilage_sections")==2),box,old,new)
    except SheetIssue:
        return False
    if expected not in metrics:
        return False
    if edit.get("cartilage_sections")==2 and edit.get("ear_preview"):
        return preserves_preview(edit["ear_preview"],metrics,view)
    return True


def preserves_preview(preview, metrics, view):
    """Bind the result to this camera, the original crests and the same lip."""
    if not all(verified(group,view) for group in (preview,metrics)):
        return False
    a,b = (next(m for m in group if m["view"]==view and m["feature"]==FEATURE)
           for group in (preview,metrics))
    if b["after"]<a["after"] or any(a.get(k)!=b.get(k) for k in
            ("before","prior_trace","offset","lean","lip_before")):
        return False
    return all(a.get("lip_path",{}).get(k)==b.get("lip_path",{}).get(k)
               for k in ("columns","original"))


def recover_preview(base, out, frame, edit, windows, pin, row, box):
    """Recover only an isolated registered fork, never a neighbouring operation."""
    import clay_relief
    import sheet_landmarks as marks
    view = row["view"]
    sources = [m for m in edit["landmarks"] if m["part"]=="耳廓" and m["view"]==view]
    if len(sources)!=1 or not verified(edit["ear_preview"],view):
        raise SheetIssue(view+"缺少可复现的单侧分叉预检")
    original = sources[0]
    bounds,weight = marks.envelope(original,(out.shape[1],out.shape[0]))
    if bounds!=box:
        raise SheetIssue(view+"耳廓预检区域不一致")
    l,t,r,b = box
    active = (weight>0)&(pin[t:b,l:r]<1)
    for i,part,(x,y,u,v),w in windows:
        if part=="耳廓" and marks.VIEWS[i]==view:
            continue
        x0,x1,y0,y1 = max(l,x),min(r,u),max(t,y),min(b,v)
        if (x0<x1 and y0<y1 and np.any(active[y0-t:y1-t,x0-l:x1-l]
                & (w[y0-y:y1-y,x0-x:x1-x]>0))):
            raise SheetIssue(view+"耳内区域与相邻操作重叠，不能独立恢复")
    op = clay_relief._operation(edit,"耳廓",view)
    isolated = dict(edit,landmarks=sources,operations=[op],ear_preview=[])
    trial = base.copy()
    metrics = clay_relief.fit(base,trial,frame,isolated,[],pin)
    expected = next(m for m in edit["ear_preview"] if m["view"]==view and m["feature"]==FEATURE)
    if expected not in metrics:
        raise SheetIssue(view+"无法从原图重现分叉预检")
    region = out[t:b,l:r]
    region[active] = trial[t:b,l:r][active]
    return expected,[m for m in metrics if m["feature"] in ("上脚外侧起伏","分叉连续性保护")]


def preview(source, edit, frame, pin):
    """Check each named inner ear before drawing. Do not apply neighbouring edits."""
    import clay_relief
    from sheet_landmarks import LocalConflict

    evidence = []
    base = np.asarray(source)
    for row in edit["landmarks"]:
        if row["part"] != "耳廓":
            continue
        op = clay_relief._operation(edit, "耳廓", row["view"])
        if not op or not requested(row, op["detail"]):
            continue
        isolated = dict(edit, landmarks=[row], operations=[op], ear_preview=[])
        try:
            metrics = clay_relief.fit(base, base.copy(), frame, isolated, [], pin)
            if not verified(metrics, row["view"]):
                raise SheetIssue("缺少双脚连续截面")
        except SheetIssue as exc:
            raise LocalConflict(row, "分叉预检", exc) from exc
        evidence.extend(m for m in metrics if m["feature"] == FEATURE)
    return evidence
