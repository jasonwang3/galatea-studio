"""Small, identity-free relief studies for the artist. No image inputs or target faces."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def _step(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _light(depth, shade):
    # An orthographic clay cast. All distances and derivatives are in the same units.
    dy, dx = np.gradient(depth)
    intensity = (0.79 + 0.44 * dx + 0.58 * dy) / np.sqrt(1 + dx*dx + dy*dy)
    value = (131 + 115 * intensity) * shade
    return np.clip(value[..., None] * [1, .983, .965], 0, 255).astype(np.uint8)


def _eye(shape):
    # Medial (left) to lateral (right). Both lids share the same curved cut.
    tilt, opening = {
        "phoenix": (.155, .305), "tsurime": (.20, .38), "tareme": (-.11, .40),
        "round": (.02, .50), "almond": (.08, .375),
    }.get(shape, (.06, .40))
    y, x = np.mgrid[-180:180, -240:240].astype(float)
    u = x / 148
    v = y + x * tilt
    # Vary the arc centre without moving either canthus.
    v += 9 * (1 - u*u) * (1 - u)
    h = 148 * opening
    # Expand both semi-axes together. A first order implicit distance
    # leaves a second false crease just beyond the corner at high curvature.
    lo, hi = np.full_like(u,-.85*h), np.full_like(u,190)
    for _ in range(15):
        distance = (lo+hi)/2
        w = x/(148+distance)
        outside = w*w + (v/(h+distance))**2*(1+.83*w*w) > 1
        lo, hi = np.where(outside,distance,lo), np.where(outside,hi,distance)
    distance = (lo+hi)/2
    upper = _step(.5 - v / 27)
    envelope = _step((1 - np.abs(u)) / .26)
    bulge = 45 * np.exp(-.82*(u*u + (v/130)**2))
    orbital = 28 * np.exp(-((v+112)/49)**2 - ((x+4)/193)**2)
    skin = orbital + 9*np.exp(-((v-93)/80)**2) + 17*np.exp(-(x/202)**2)
    fold = upper * envelope * np.exp(-((distance-27)/8)**2)
    rim = (6 + 6*upper*envelope)*np.exp(-((distance-8)/13)**2)
    plate = _step((distance+2)/6)
    support = _step((distance-5)/66)
    depth = (1-support) * (bulge + plate*(4+rim) - 3*fold) + support*skin
    shade = 1 - (.12+.10*upper)*np.exp(-((distance+1)/3)**2) - .04*fold
    return _light(depth, shade)


def _ear():
    # Posterior rim on the left. The two antihelix crura and their common stem
    # are merged with a smooth maximum so they cannot pile up at the junction.
    y, x = np.mgrid[-180:180, -156:156].astype(float)
    x = x - .17*y
    def hill(cx, cy, w, h):
        return np.exp(-((x-cx)/w)**2 - ((y-cy)/h)**2)
    def ridge(path, radius):
        a, b, c = np.asarray(path)
        t = np.linspace(0, 1, 41)[:, None]
        curve = (1-t)**2*a + 2*t*(1-t)*b + t*t*c
        d = np.full(x.shape, 1e6)
        for p, r in zip(curve, curve[1:]):
            dx, dy = r-p
            k = np.clip(((x-p[0])*dx+(y-p[1])*dy)/(dx*dx+dy*dy), 0, 1)
            d = np.minimum(d, (x-p[0]-dx*k)**2 + (y-p[1]-dy*k)**2)
        return np.exp(-d/radius**2)
    radius = np.hypot(x/(99-.147*y), (y+4)/154)
    base = _step((1.035-radius)/.33)
    helix = np.exp(-((radius-.85)/.125)**2)*_step((47-x-.32*y)/44 + np.maximum(0,-y-40)/38)
    root = ridge([(79,-71),(75,-39),(24,-22)], 13)
    arms = [ridge(path,r) for path,r in [
        ([(-25,72),(-63,19),(-36,-37)],19),
        ([(-36,-37),(-25,-73),(-20,-90)],15),
        ([(-36,-37),(-14,-58),(26,-54)],14)]]
    fork = (sum(z**2 for z in arms))**.5
    tragus = hill(56,28,20,23)
    antitragus = hill(0,73,19,17)
    cavity = hill(6,22,36,45)
    depth = 27*base + 21*helix + 13*root + 14*fork + 20*tragus + 14*antitragus
    depth += 14*hill(9,112,46,35) - 18*cavity - 6*hill(36,37,18,24)
    return _light(depth, 1 - .15*cavity - .08*hill(30,67,13,19))


def parts(s):
    plan = s.get("head_calibration") or {}
    if (plan.get("version") != 1 or s.get("target") != "head" or s.get("mode") != "full"
            or s.get("i") != 0 or not s.get("body_identity") or "drawing_limit" not in s
            or s.get("local_edit") or s.get("fix") or s.get("design_reference") or s.get("events")):
        return []
    return [p for p in ("眼睑","耳廓") if plan["actions"].get(p,{}).get("variant") == 2]


def render(s):
    panels = [_eye(s["spec"]["traits"].get("eye_shape")) if p == "眼睑" else _ear() for p in parts(s)]
    if not panels:
        raise ValueError("当前阶段不使用曲面构造图")
    out = BytesIO()
    Image.fromarray(np.concatenate(panels, axis=1)).save(out,format="PNG")
    return out.getvalue()


def prepare(s):
    """Record once in the run, never alter an existing attachment on resume."""
    data = render(s)
    path = Path(s["dir"])/"clay-study-v1.png"
    if not path.exists():
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    if path.is_symlink() or path.read_bytes() != data:
        raise ValueError("曲面构造图与本次计算不一致")
    return dict(parts=parts(s), version=1, sha256=sha256(data).hexdigest(), file=path.name)


def attachment(s):
    record = s.get("clay_study")
    if not record or not parts(s):
        return None
    path = Path(s["dir"])/"clay-study-v1.png"
    if (record.get("version") != 1 or record.get("parts") != parts(s) or record.get("file") != path.name
            or path.is_symlink() or not path.is_file() or sha256(path.read_bytes()).hexdigest() != record.get("sha256")):
        raise ValueError("曲面构造图校验失败")
    return path


def aperture(image, marks, *, samples=None):
    """Relative lid separation on the front clay. Reject ambiguous or asymmetric traces."""
    h, cx, top = marks["head"], marks["center"], marks["tops"][0]
    if h < 105:
        return None
    g = np.asarray(image.convert("L"), float)
    y = np.arange(round(top+.46*h), round(top+.75*h))
    step = max(1,round(.005*h))
    if y[0] < step or y[-1]+step >= len(g):
        return None
    views = []
    for side in (-1, 1):
        pairs = []
        for x in np.unique(np.rint(cx+side*h*np.linspace(.123,.189,15)).astype(int)):
            if x-step<0 or x+step>=g.shape[1]:
                return None
            p = np.mean(g[:,x-step:x+step+1],axis=1)
            # Shadow of the upper lid is a narrow valley. A brow forms a
            # broad slope and cannot stand in for the paired lower contact.
            radius = max(2,round(.012*h))
            valley = np.minimum(p[y-radius],p[y+radius]) - p[y]
            valley[(y-top)/h>.607] = -np.inf
            j = np.argmax(valley)
            if valley[j]<8:
                continue
            rise = p[y+step]-p[y-step]
            rise[(y-y[j]<.034*h)|(y-y[j]>.128*h)] = -np.inf
            k = np.argmax(rise)
            if rise[k]<7:
                continue
            pairs.append(((y[j]-top)/h, (y[k]-y[j])/h))
            if samples is not None:
                samples.append([int(x),int(y[j]),int(y[k])])
        if len(pairs)<6:
            return None
        mid = np.median(pairs,axis=0)
        if np.max(np.median(abs(np.asarray(pairs)-mid),axis=0))>.012:
            return None
        views.append(mid)
    if np.max(abs(views[0]-views[1]))>.014:
        return None
    return round(float(np.mean(views,axis=0)[1]),4)


def opening(file, target):
    from chin_fit import measure
    from recognition import SheetIssue
    with Image.open(file) as original:
        image = original.convert("RGB")
    try:
        marks = measure(image, target)
    except SheetIssue:
        return None
    return aperture(image, marks)


def check_opening(prior, measured, height):
    """Allow one resampling pixel, never reverse or increase a measured drift."""
    from recognition import SheetIssue
    start = prior["measured"]
    target = prior["opening"]
    if measured is None:
        raise SheetIssue("修后眼裂开度缺少双侧实测依据")
    if measured < min(start,target)-1/height or measured > max(start,target)+1/height:
        raise SheetIssue(f"眼裂开度越过实测范围 · 原稿 {start:.2%}、全身 {target:.2%}、修后 {measured:.2%}")
    return dict(prior,after=measured)
