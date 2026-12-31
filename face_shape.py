"""Register inked turnaround contours to the isolated face, excluding ears and neck."""

import numpy as np

# Crown-to-chin coordinates. Stay clear of lashes, the upper ear and the
# near-horizontal tangent at the chin tip. All widths are fractions of height.
LEVELS = np.array(
    [0.32, 0.39, 0.52, 0.735, 0.76, 0.79, 0.82, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98]
)
NAMES = (
    "额部",
    "颞部",
    "眉弓外缘",
    "颧下",
    "面颊",
    "下颊",
    "下颌角",
    "下颌上段",
    "下颌中段",
    "下颌下段",
    "颏侧",
    "颏缘",
    "颏底",
)
ANGLES = (0, 40, 90)


def _chin_axis(ink, x, y, h):
    """Independent landmark from the lowest connected stroke near the chin tip."""
    radius = round(.065 * h)
    start = round(x) - radius
    strip = ink[:, start:round(x) + radius + 1]
    anchors = []
    for row in range(round(y + h - .026*h), round(y + h + .026*h) + 1):
        if not 0 <= row < len(ink):
            continue
        cols = np.flatnonzero(strip[row]) + start
        for segment in np.split(cols, np.flatnonzero(np.diff(cols) > 1)+1):
            if len(segment) >= max(3, .009*h) and segment[0] > start and segment[-1] < start + 2*radius:
                anchors.append((row, float(segment[0]+segment[-1])/2))
    if not anchors:
        return None
    bottom = anchors[-1][0]
    points = [cx for row, cx in anchors if bottom-row < 3]
    if len(points) < 2 or np.ptp(points) > .012*h or abs(np.median(points)-x) > .035*h:
        return None
    return float(np.median(points))


def trace(guide):
    """Keep signed edges independent. Never centre a test on the pair it tests."""
    ink = np.asarray(guide.head)[:, :, 1] < 145
    audit = guide.outline_audit = {"views": {}, "method": "ink"}
    curves = []

    def reject(reason):
        audit["failure"] = reason
        return None

    for angle, view in zip(ANGLES, guide.faces, strict=True):
        x, y, h = (view.cx/guide.hs, view.top/guide.hs, view.height*guide.chin/guide.hs)
        shift = 0.
        if angle == 0:
            mid = ink[:, round(x-.016*h):round(x+.016*h)]
            ys = np.flatnonzero(mid.mean(axis=1) > .5)
            ends = [ys[abs(ys-pos) < .025*h] for pos in (y, y+h)]
            if any(len(e) == 0 for e in ends):
                return reject("正面头顶或颏底缺少连续边线，补全头顶和下巴的轮廓")
            y, bottom = [float(np.median(e)) for e in ends]
            h = bottom-y
            anchor = _chin_axis(ink, x, y, h)
            if anchor is not None:
                shift = anchor-x
            audit.update(axis=round(x, 3), chin_shift=round(shift, 3), height=h)
        values = []
        # Trace intermediate rows along the mandible, not just the 13 landmarks.
        steps = sorted(set(LEVELS) | set(np.round(np.arange(.74,.98,.01), 3)))
        prev = None
        support = []
        for t in steps:
            samples = []
            offset = shift * np.clip((t-.52)/.48, 0, 1)
            inner = .30 if t < .6 else .20 if t < .86 else .135 if t < .94 else .045
            for row in range(round(y+t*h)-2, round(y+t*h)+3):
                if not 0 <= row < len(ink):
                    continue
                u = (np.flatnonzero(ink[row])-x-offset)/h
                if angle:
                    edge = u[(u > .04) & (u < .55)]
                    if len(edge):
                        samples.append(edge.max())
                    continue
                sides = [v[(v > inner) & (v < .46)] for v in (u, -u)]
                if all(len(v) for v in sides):
                    a, b = (v.min() for v in sides)
                    if abs(a-b) < .024:
                        samples.append(a+b)
            if len(samples) < 3:
                return reject(f"{angle}° 头高 {t:.1%} 处仅 {len(samples)}/5 行有效，保持正面居中，补全颊颌至颏缘的独立连续边线，分开耳廓和颈线")
            value = float(np.median(samples))
            if t >= .735:
                if prev is not None and abs(value-prev) > (.075 if angle else .095):
                    return reject(f"{angle}° 头高 {t:.1%} 处轮廓跳变，分开嘴唇、下颌与颈线")
                prev = value
            if t in LEVELS:
                values.append(value)
                support.append(len(samples))
        curves.append(values)
        audit["views"][str(angle)] = support
    ref = np.asarray(curves)
    if (min(ref[0,:3]) < .65 or np.any(np.diff(ref[0,3:]) > .015)
            or not .07 < ref[0,-1] < .30):
        return reject("正面脸宽或下颌收束异常，分离颊线、耳垂与颈根")
    ref[1:] -= ref[1:,4:5].copy()
    # The oblique support combines transverse width and profile depth.
    # Reject contradictory cheek-to-chin motion, not stylistic foreshortening.
    jaw = ref[:, 6:] - ref[:, 4:5]
    expected = .5*np.cos(np.deg2rad(40))*jaw[0] + np.sin(np.deg2rad(40))*jaw[2]
    residual = np.abs(jaw[1]-expected)
    audit["oblique_residual"] = np.round(residual, 4).tolist()
    if np.median(residual) > .075 or max(residual) > .13:
        return reject("正面、40°、侧面下颌收束不一致，统一三视图颏部高度和下颌弧度")
    return ref


def _chin_columns(rgb, x, y, h, widths):
    """Cross-check the shaded jaw from vertical edges on both sides of the chin."""
    # Row maxima can switch from the jaw to the neck. Query columns at
    # fixed transverse offsets, using the row trace only as a search window.
    radius = np.asarray(widths[6:]) / 2
    if h < 240 or not np.all(np.diff(radius) < 0):
        return None
    offsets = np.arange(.054, .181, .0025)
    offsets = offsets[(offsets < radius[0]) & (offsets > radius[-1])]
    if len(offsets) < 12:
        return None
    estimate = np.interp(-offsets, -radius, LEVELS[6:])
    step = max(1, round(.0035*h))
    span = round(.026*h)
    rows = np.rint(y+h*estimate).astype(int)[:, None] + np.arange(-span, span+1)
    if rows.min() < step or rows.max()+step >= len(rgb):
        return None
    levels = []
    valid = np.ones(len(rows), bool)
    for sign in (-1, 1):
        cols = np.rint(x+sign*h*offsets).astype(int)[:, None]
        if cols.min() < 1 or cols.max()+1 >= rgb.shape[1]:
            return None
        grad = sum(rgb[rows-step, cols+d] - rgb[rows+step, cols+d]
                   for d in (-1, 0, 1)) / 3
        strength = np.linalg.norm(grad, axis=2)
        peaks = strength.max(axis=1)
        # Average the shoulders of one peak. Separated ties have no stable
        # ownership, e.g. when a neck shadow rivals the jaw edge.
        close = strength >= .92*peaks[:, None]
        weight = strength * close
        center = (weight * rows).sum(1) / np.maximum(weight.sum(1), 1e-12)
        spread = (abs(rows-center[:, None]) * close).max(1)
        valid &= (peaks >= 16) & (spread <= 2*step)
        levels.append((center-y)/h)
    mid = np.mean(levels, axis=0)
    valid &= (abs(levels[0]-levels[1]) < .016) & (abs(mid-estimate) < .015)
    if valid.sum() < 12:
        return None
    return dict(height=float(h), samples=np.column_stack((mid[valid], 2*offsets[valid])).tolist())


def shaded(guide):
    """Trace a shaded chin against neck shadow without assuming an ink outline."""
    guide.chin_columns = None
    front = guide.faces[0]
    h = front.height * guide.chin / guide.hs
    x, y = front.cx / guide.hs, front.top / guide.hs
    rgb = np.asarray(guide.head, dtype=float)[:, :, :3]
    # Use both sides of the face. Inside the neck silhouette the edge is
    # the change in light under the chin, not the outer foreground mask.
    step = max(2, round(0.006 * h))
    center = round(x)
    lo, hi = round(y + .944*h), round(y + 1.055*h)
    if lo <= step or hi + step >= len(rgb) or h < 150:
        return None
    band = rgb[:, center-step:center+step+1, 1].mean(axis=1)
    drops = band[lo-step:hi-step] - band[lo+step:hi+step]
    if drops.max() < 12:
        return None
    h = lo + int(drops.argmax()) - y
    widths = []
    for t in LEVELS:
        row = round(y+t*h)
        bound = front.width(t*h*guide.hs/front.height) / (2*h*guide.hs)
        if t <= .39:
            widths.append(2*bound)
            continue
        inner = .27 if t <= .52 else .19 if t < .86 else .104 if t < .94 else .032
        upper = min(bound+.009, widths[-1]/2+.008)
        if t >= .90:
            # Exclude the vertical neck edge beyond the taper of the jaw.
            upper = min(upper, .55*np.sqrt(1-t))
        dx = np.arange(round(inner*h), round(upper*h))
        if len(dx) < 4 or center-dx[-1]-step < 0 or center+dx[-1]+step >= rgb.shape[1]:
            return None
        strip = rgb[row-2:row+3].mean(axis=0)
        sides = []
        for sign in (-1,1):
            cols = center + sign*dx
            edge = np.linalg.norm(strip[cols+sign*step]-strip[cols-sign*step], axis=1)
            sides.append(edge)
        paired = np.minimum(*sides)
        if paired.max() < 5:
            return None
        widths.append(2*dx[paired.argmax()]/h)
    ref = [widths]
    for view in guide.faces[1:]:
        curve = [np.median([view.runs(guide.chin*t+d/view.height)[-1][1] for d in range(-2,3)])
                 / (view.height*guide.chin) for t in LEVELS]
        ref.append(np.array(curve)-curve[4])
    ref = np.asarray(ref)
    if (min(widths[:3]) < .58 or max(widths) > .95 or not .06 < widths[-1] < .30
            or np.any(np.diff(widths[3:]) > .018) or np.any(np.diff(widths[3:]) < -.16)):
        return None
    guide.chin_columns = _chin_columns(rgb, x, y, h, widths)
    return ref


def sample(rows):
    """Orthographic support function of the isolated head in all three views."""
    rings = sorted(rows)
    heights = np.array([k for k, _ in rings])
    height = np.ptp(heights)
    t = (heights - heights[0]) / height
    axis = np.deg2rad(ANGLES)
    axes = np.stack((np.cos(axis), np.sin(axis)))
    edges = []
    for _, ring in rings:
        p = np.asarray(ring) @ axes
        right = p.max(axis=0)
        right[0] -= p[:, 0].min()
        edges.append(right / height)
    out = np.array([np.interp(LEVELS, t, v) for v in np.array(edges).T])
    out[1:] -= out[1:, 4:5].copy()
    return out


def refine(sections, ref, fit):
    """Fit a smooth, bounded lateral residual without moving the facial centre."""
    sx, sz = fit.get("head_width", 1), fit.get("head_depth", 1)
    actual = sample((y, np.asarray(row) * [sx, sz]) for y, row in sections)
    h = sections[-1][0] - sections[0][0]
    # Regularise adjacent offsets together so we don't carve scanline noise.
    t = np.array([(y - sections[0][0]) / h for y, _ in sections])
    delta = np.clip((ref[0] - actual[0]) * 0.5, -0.024, 0.024)
    # Independent static corrections act on residuals only. Do not push
    # a narrow chin past its safe per-side displacement.
    for region, span in (
        ("forehead_fit", slice(0, 3)),
        ("cheek_fit", slice(3, 6)),
        ("jaw_fit", slice(6, 10)),
        ("tip_fit", slice(10, None)),
    ):
        delta[span] *= fit.get(region, 1)
    delta = np.clip(delta, -0.024, 0.024)
    knots = np.r_[0, 0.19, LEVELS[:3], 0.63, LEVELS[3:], 1.0]
    residual = np.r_[0.0, 0.0, delta[:3] * 0.57, delta[3] * 0.54, delta[3:], 0.0]
    kernel = np.exp(-0.5 * ((t[:, None] - t[None, :]) / 0.023) ** 2)
    shift = kernel @ np.interp(t, knots, residual) / kernel.sum(axis=1)
    for (_, row), d, level in zip(sections, shift, t, strict=True):
        points = np.array(row)
        x = points[:, 0]
        # Preserve the lids, nose, lip line and the side profile.
        weight = np.clip((abs(x) / max(abs(x)) - 0.52) / 0.44, 0, 1)
        orbit = np.clip((points[:, 1] / h - 0.10) / 0.19, 0, 1)
        protect = orbit**2 * (3 - 2 * orbit) * np.exp(-(((level - 0.636) / 0.145) ** 4))
        # Keep the orbital rim and the ear root in register with their
        # corresponding separate meshes. Blend below the outer canthus.
        keep = np.exp(-(((level - 0.615) / 0.084) ** 4))
        # Restrict lateral shrinkage at small terminal rings to preserve ordering.
        d = max(d, -.12*max(abs(x))*sx/h)
        x += (
            np.sign(x)
            * weight**2
            * (3 - 2 * weight)
            * (1 - protect)
            * (1 - keep)
            * d
            * h
            * 0.90
            / sx
        )
        row[:] = map(tuple, points)

    # Saturated lateral displacement cannot reshape a narrow end cap.
    # Use a bounded, positive scale per ring, independent of its radius.
    gain = fit.get("contour_residual", 1) - 1
    if gain:
        measured = sample((y, np.asarray(row) * [sx, sz]) for y, row in sections)
        ratios = np.clip(ref[0] / measured[0] - 1, -0.21, 0.08)
        knots = np.r_[0.0, 0.18, LEVELS[:3], 0.59, 0.645, LEVELS[3:], 1.0]
        r = np.r_[
            0.0,
            0.0,
            ratios[:3] * 0.34,
            0.0,
            0.0,
            ratios[3:6] * 0.72,
            ratios[6:],
            ratios[-1],
        ]
        smooth = np.exp(-0.5 * ((t[:, None] - t[None, :]) / 0.018) ** 2)
        strength = min(1.0, max(-1.0, gain * 5))
        scales = 1 + strength * (smooth @ np.interp(t, knots, r)) / smooth.sum(axis=1)
        for (_, row), factor, level in zip(sections, scales, t, strict=True):
            points = np.asarray(row)
            x, z = points.T
            # The orbital plate and the mouth stay fixed while the side
            # wall moves. Below the mouth scale the entire transverse arc.
            lateral = np.clip((abs(x) / max(abs(x)) - 0.56) / 0.44, 0, 1)
            w = lateral**2 * (3 - 2 * lateral)
            front = np.clip((z / h - 0.06) / 0.17, 0, 1)
            w *= 1 - front**2 * (3 - 2 * front) * np.exp(
                -(((level - 0.659) / 0.236) ** 4)
            )
            lower = np.clip((level - 0.888) / 0.06, 0, 1)
            x *= 1 + (factor - 1) * (w + (1 - w) * lower**2 * (3 - 2 * lower))
            row[:] = map(tuple, points)

    roundness = max(0, min(1, (fit.get("chin_arc", 1) - 1) * 5))
    if roundness:
        # Follow a rounded tangent at the terminal two percent. The pole
        # stays at the same height. No additional planar ring or bevel.
        measured = sample((y, np.asarray(row) * [sx, sz]) for y, row in sections)
        correction = np.clip(ref[2, -3:] - measured[2, -3:], -0.012, 0.012)
        advance = np.interp(
            t, [0.91, 0.94, 0.96, 0.98, 1.0], [0, *correction, correction[-1]]
        )
        smooth = np.exp(-0.5 * ((t[:, None] - t[None, :]) / 0.008) ** 2)
        advance = (smooth @ advance) / smooth.sum(axis=1)
        for (_, row), level, d in zip(sections, t, advance, strict=True):
            if level < 0.90:
                continue
            points = np.asarray(row)
            x, z = points.T
            z += roundness * d * h / sz
            taper = np.exp(-(((1 - level) / 0.0034) ** 2))
            x *= 1 - 0.77 * roundness * taper
            z -= (z - np.mean(z)) * 0.69 * roundness * taper
            row[:] = map(tuple, points)

    # Constrain the oblique jaw independently. Make a shallow depth
    # adjustment at the tangent of the 40 degree view, never at the lips.
    updated = sample((y, np.asarray(row) * [sx, sz]) for y, row in sections)
    shift = np.interp(
        t,
        np.r_[LEVELS[4:], 1.0],
        np.r_[np.clip((ref - updated)[1, 4:], -0.016, 0.016), 0.0],
    )
    shift = kernel @ shift / kernel.sum(axis=1)
    for (_, row), d, level in zip(sections, shift, t, strict=True):
        if level < 0.72:
            continue
        points = np.array(row)
        x, z = points.T
        u = abs(x) / max(abs(x))
        arc = np.clip((z - z[x.argmax()]) / (max(z) - z[x.argmax()]), 0, 1)
        weight = (
            np.exp(-(((u - 0.76) / 0.26) ** 2)) * np.clip((u - 0.28) / 0.28, 0, 1) * arc
        )
        z += weight * d * h / sz * np.clip((.998-level)/.016,0,1)
        row[:] = map(tuple, points)


def refine_profiles(sections, ref, fit):
    """Compensate residual oblique and side errors after the final cheek blend."""
    sx, sz = fit.get("head_width", 1), fit.get("head_depth", 1)
    y = np.array([height for height, _ in sections])
    height = np.ptp(y)
    t = (y-y[0])/height
    actual = sample((level, np.asarray(row)*[sx,sz]) for level,row in sections)
    kernel = np.exp(-.5*((t[:,None]-t[None,:])/.014)**2)
    # Follow the profile near the midline, then correct only the two
    # lateral tangencies in the oblique projection. Maintain the cheek anchor.
    for i in (2,1):
        err = np.clip((ref-actual)[i,5:], -.008, .008)
        delta = np.interp(t, np.r_[LEVELS[4:],1], np.r_[0,err,err[-1]])
        delta = kernel @ delta / kernel.sum(axis=1)
        for (_,row),level,d in zip(sections,t,delta,strict=True):
            if level <= LEVELS[4]:
                continue
            coords = np.array(row)
            x,z = coords.T
            span = max(abs(x))
            if span < 1e-6:
                continue
            u = abs(x)/span
            # Preserve lip closure and only move the anterior shell.
            front = np.clip((z-z[x.argmax()])/max(1e-6,z.max()-z[x.argmax()]),0,1)
            if i==2:
                w = np.exp(-(u/.31)**2)*front**2
                gain = .45
            else:
                w = np.exp(-((u-.74)/.29)**2)*np.clip((u-.25)/.25,0,1)*front
                gain = 1.1
            z += w*d*gain*height/sz * np.clip((.995-level)/.015,0,1)
            row[:] = map(tuple,coords)


def inspect(path, ref):
    from mesh_audit import sections

    actual = sample((-y, row) for y, row in sections(path)["Face"].items())
    result = {}
    for i, angle in enumerate(ANGLES):
        start = 0 if not i else 5
        d = actual[i, start:] - ref[i, start:]
        result[str(angle)] = {
            "metric": "宽度" if not i else "相对面颊的前缘位移",
            "mean_abs": round(float(np.mean(abs(d))), 5),
            "max_abs": round(float(max(abs(d))), 5),
            "rows": {
                NAMES[j]: [
                    round(float(v), 5) for v in (LEVELS[j], ref[i, j], actual[i, j])
                ]
                for j in range(start, len(LEVELS))
            },
        }
    return result


def joint_size(guide):
    """Reconcile cranial widths before sculpting. Keep the neck landmark as a prior."""
    if not hasattr(guide, "neutral_height"):
        guide.neutral_height = guide.hh
    base = guide.neutral_height
    estimates = []
    for i, (body, portrait) in enumerate(zip(guide.views, guide.faces, strict=True)):
        widths = []
        for k, level in enumerate(LEVELS[:3]):
            span = (guide.face_outline[0,k] if i == 0 else
                    portrait.width(level * guide.chin) / (portrait.height * guide.chin))
            if .45 < span < 1.25:
                widths.append(body.span(level * base / 945) / span)
        if len(widths) != 3:
            guide.hh = base
            return None
        estimates.append(float(np.median(widths)))
    # Frontal contour is traced inside the ink, the remaining two spans include ink.
    # Clip outlying view scales before pooling. The neck moves with the head.
    ratio = np.clip(np.asarray(estimates)/base, .93, 1.07)
    factor = np.dot(ratio - 1, [.43,.14,.16])
    guide.hh = float(np.clip(base*(1+np.clip(factor,-.032,.032)),90,181))
    return dict(neck_height=base, view_heights=estimates, joint_height=guide.hh)


def fit_static_outline(sections, ref, fit):
    """Fit the remaining frontal silhouette with independent cheek and chin supports."""
    axis = np.array([y for y, _ in sections])
    h = np.ptp(axis)
    t = (axis-axis[0])/h
    xy = np.asarray([row for _,row in sections])
    sx, sz = fit.get("head_width",1), fit.get("head_depth",1)
    actual = sample(zip(axis, xy*[sx,sz]))
    err = ref[0]-actual[0]
    # Keep the outer canthus, centre line, neck and lip seal fixed. Use a
    # multiplicative tip correction to avoid crossing the thin terminal ring.
    gain = np.repeat([fit.get(k,1) for k in ("forehead_fit","cheek_fit","jaw_fit","tip_fit")],
                     [3,3,4,3])
    ratio = np.clip(err/actual[0]*gain, -.235, .105)
    ratio[:3] *= .67
    ratio[3:6] *= .90
    knots = np.r_[0,.15,LEVELS[:3],.613,.675,LEVELS[3:],1.]
    target = np.r_[0,0,ratio[:3],0,.28*ratio[3],ratio[3:],ratio[-1]]
    sigma = np.interp(t,[0,.55,.73,.88,.96,1],[.033,.033,.018,.016,.010,.008])
    kernel = np.exp(-.5*((t[:,None]-t[None,:])/sigma[:,None])**2)*np.gradient(t)
    shift = (kernel @ np.interp(t,knots,target))/kernel.sum(1)
    def ease(a):
        q = np.clip(a,0,1)
        return q*q*(3-2*q)
    x,z = xy.transpose(2,0,1)
    u = abs(x)/np.maximum(1e-6,abs(x).max(1,keepdims=True))
    side = ease((u-.52)/.47)
    protect = ease((z/h-.065)/.20)*np.exp(-((t[:,None]-.625)/.137)**4)
    tip = ease((t[:,None]-.898)/.05)
    x *= 1+shift[:,None]*(tip+(1-tip)*side*(1-protect))
    for (_,row),points in zip(sections,xy,strict=True):
        row[:] = map(tuple,points)


def protect_orbit(sections, fit):
    """Fair in physical x/y coordinates so a changing cheek radius cannot drag the lids."""
    from mesh_audit import band_bend

    y = np.array([level for level,_ in sections])
    h = np.ptp(y)
    t = (y-y[0])/h
    source = np.array([row for _,row in sections])
    x,z = source.transpose(2,0,1)
    lateral = abs(x)/x.max()
    def bends(points):
        scaled = points * [fit.get("head_width",1),fit.get("head_depth",1)]
        face = {-level:list(map(tuple,row)) for level,row in zip(y,scaled,strict=True)}
        mid = (.52,.57,.62,.67,.72)
        return np.array([band_bend(face, mid,41,53), band_bend(face,mid,69,79),
                         band_bend(face,(.77,.785,.80,.815,.83),49,69)])
    initial = bends(source)
    if initial[-1] < 15.5:
        return
    grid = np.linspace(.60,.995,80)
    traces = []
    for row in source:
        front = row[(row[:,0]>0) & (row[:,1]>=row[row[:,0].argmax(),1])]
        if not len(front):
            return
        xx,zz = front[front[:,0].argsort()].T
        traces.append(np.interp(grid,xx/x.max(),zz))
    traces = np.asarray(traces)
    def fade(q):
        a = np.clip(q,0,1)
        return a*a*(3-2*a)
    weight = (fade((lateral-.66)/.115)*fade((.97-lateral)/.12)
              *fade((t[:,None]-.40)/.11)*fade((.758-t[:,None])/.09)
              *fade((z/h+.005)/.13))
    # Solve a bounded set of local smoothing scales, keeping the best
    # geometry only when the neighbouring bands also stay within budget.
    best = initial[-1]
    result = source
    for sigma in (.018,.032,.045):
        kernel = np.exp(-.5*((t[:,None]-t[None,:])/sigma)**2)*np.gradient(t)
        delta = (kernel/kernel.sum(1,keepdims=True))@traces-traces
        corr = np.stack([np.interp(u,grid,d) for u,d in zip(lateral,delta,strict=True)])
        trial = source.copy()
        trial[:,:,1] += .012*h*weight*np.tanh(corr/(.012*h))
        score = bends(trial)
        if score[-1] < best and np.all(score[:2] <= np.maximum(initial[:2],14)):
            result,best = trial,score[-1]
    for (_,row),points in zip(sections,result,strict=True):
        row[:] = map(tuple,points)
