"""Crown-normalised, two-sided registration of portrait sheets and rendered evidence."""

import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image


def bone_sheet(head):
    """Resolve the selected bone stage, never the last draft or a named preset."""
    record = head.with_name("run.json")
    if not record.is_file():
        return None
    job = json.loads(record.read_text())
    if job.get("mode", "full") != "full":
        return None
    filename = job.get("accepted", {}).get("0")
    if not filename:
        return None
    if Path(filename).name != filename or not filename.endswith(".png"):
        raise ValueError("骨相图路径无效")
    path = head.with_name(filename)
    event = next(
        (e for e in job["events"] if e["file"] == filename and e["i"] == 0), None
    )
    if (
        not event
        or path.is_symlink()
        or not path.is_file()
        or (
            event.get("hash") and event["hash"] != sha256(path.read_bytes()).hexdigest()
        )
    ):
        raise ValueError("本轮选中的骨相图缺失或已变更")
    return path


def _lash_support(mask, ys, height):
    """Exclude detached flecks below an intact lid when no iris anchor exists."""
    # An isolated nostril or pinna shadow can span enough rows to pass
    # the column threshold while never meeting the row support threshold.
    rows=np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return mask
    bands=np.split(rows,np.flatnonzero(np.diff(rows)>max(2,.006*height))+1)
    if len(bands)==1:
        return mask
    main=max(bands,key=lambda group:mask[group].sum())
    if not (.48<=ys[main[0]]<ys[main[-1]]<=.71 and
            mask[main].sum()>=.96*mask.sum()):
        return mask
    support=np.flatnonzero(mask[main].sum(axis=0)>=max(2,.005*height))
    if len(support)<2 or not .095<(support[-1]-support[0]+1)/height<.30:
        return mask
    clean=mask.copy()
    for band in bands:
        if band[0]<=main[-1]:
            continue
        cols=np.flatnonzero(mask[band].any(axis=0))
        if (max(np.ptp(cols),np.ptp(band))<.024*height and
                (cols[-1]<support[0]-.022*height or cols[0]>support[-1]+.022*height)):
            clean[band]=False
    return clean


def _connected_lash(mask,xs,ys,height):
    """Separate touching *projections* of the brow, temple, ear and actual eyelid."""
    from PIL import ImageDraw
    x=np.abs(xs)
    core=mask & (.083<x) & (x<.235) & (.495<ys[:,None]) & (ys[:,None]<.628)
    if core.sum()<.001*height**2:
        return mask
    # Use a writable image. Mark complete strokes before collapsing onto either axis.
    image=Image.fromarray(mask.astype("uint8")).copy()
    for label in range(2,6):
        remaining=core & (np.asarray(image)==1)
        if remaining.sum()<.001*height**2:
            break
        j=int(np.argmax(remaining.sum(axis=0)))
        i=int(np.flatnonzero(remaining[:,j])[0])
        ImageDraw.floodfill(image,(j,i),label)
    labels=np.asarray(image)
    main=labels==max(range(2,6),key=lambda k:np.count_nonzero((labels==k)&core))
    if main.sum()<.55*mask.sum() or (main&core).sum()<.70*core.sum():
        return mask
    rows,cols=np.nonzero(main)
    if not (.095<np.ptp(x[cols])<.30 and .53<ys[rows].max()<.71):
        return mask
    return main


def temple_limits(texture, mapping):
    """Locate an ink-free strip beyond each connected lash on the baked atlas."""
    from io import BytesIO
    from PIL import ImageDraw

    with Image.open(BytesIO(texture)) as image:
        height = mapping["unit"][0] * image.width
        cx, top = np.array(mapping["center"]) * image.size
        offset, level, span, rise = mapping["eye"]
        if height < 160 or not (.04 < span < .2 and .045 < rise < .23):
            return None
        y0 = round(top + (level - .69 * rise) * height)
        y1 = round(top + (level + .26 * rise) * height)
        if y0 < 0 or y1 > image.height:
            return None
        band = np.asarray(image.crop((0, y0, image.width, y1)).convert("RGB"))

    def measure(sign):
        xs = (np.arange(band.shape[1]) - cx) * sign / height
        cols = np.flatnonzero((xs > offset - .12 * span) & (xs < .414))[::sign]
        if len(cols) < 4 or xs[cols[-1]] < .40:
            return None
        x = xs[cols]
        rgb = band[:, cols].astype(np.int16)
        green = rgb[:, :, 1]
        skin = np.median(green[:, x > .38])
        # Locate the upper stroke over the iris. Follow only touching ink,
        # so a freckle, the brow or the ear cannot set the endpoint.
        ink = (green < min(165, skin - 44)) & (rgb[:, :, 2] - green < 42)
        anchor = (x > offset + .18 * span) & (x < offset + .52 * span)
        if not anchor.any():
            return None
        labels = Image.fromarray(ink.astype(np.uint8)).copy()
        j = int(np.argmax(ink.sum(axis=0) * anchor))
        seed = np.flatnonzero(ink[:, j])
        if len(seed) < .01 * height:
            return None
        # The thick upper lid may have a finer, separate crease above it.
        runs = np.split(seed, np.flatnonzero(np.diff(seed) > 1) + 1)
        ImageDraw.floodfill(labels, (j, int(max(runs, key=len)[0])), 2)
        rows, cols = np.nonzero(np.asarray(labels) == 2)
        end = x[cols.max()]
        if (end < offset + .54 * span or end > .368 or
                x[cols.min()] > offset + .17 * span or len(rows) < .001 * height**2):
            return None
        # Reserve a guard on both sides of the sampling coordinate for
        # filtering and interpolation across the triangles of the temple.
        strip = green[:, (x > end + .009) & (x < end + .04)]
        if not strip.size or strip.min() < skin - 32:
            return None
        return round(float(end + .025), 6)

    limits = [measure(-1), measure(1)]
    return limits if any(limits) else None


def front(rgb, cx, top, height, *, isolate=False):
    """Return fractions of head height. Discard sparse noise and ambiguous pigmentation."""

    def patch(left, right, upper, lower):
        x, x1 = round(cx + left * height), round(cx + right * height)
        y, y1 = round(top + upper * height), round(top + lower * height)
        return (
            rgb[y:y1, x:x1].astype(np.int16).transpose(2, 0, 1),
            (np.arange(x, x1) - cx) / height,
            (np.arange(y, y1) - top) / height,
        )

    def box(mask, xs, ys):
        rows = np.flatnonzero(mask.sum(axis=1) >= max(2, height * 0.005))
        cols = np.flatnonzero(mask.sum(axis=0) >= max(2, height * 0.005))
        if not rows.size or not cols.size:
            return None
        return (
            float(xs[cols[0]] + xs[cols[-1]]) / 2,
            float(ys[rows[0]] + ys[rows[-1]]) / 2,
            float(cols[-1] - cols[0] + 1) / height,
            float(rows[-1] - rows[0] + 1) / height,
        )

    result, irises, angles, wings = {}, [], [], []
    for sign in (-1, 1):
        (r, g, b), xs, ys = patch(*sorted((0.048 * sign, 0.348 * sign)), 0.46, 0.739)
        # The iris may be blue, green or violet. Avoid counting warm skin, lashes
        # or sclera as pigment. Ambiguous brown/grey eyes retain lid-only evidence.
        pigment = ((g - r > 23) | (b - r > 24)) & (
            np.maximum(g, b) - np.minimum(r, g) > 23
        )
        rect = box(pigment, xs, ys)
        if (
            rect
            and 0.04 <= rect[2] <= 0.195
            and 0.047 <= rect[3] <= 0.228
            and 0.5 < rect[2] / rect[3] < 1.65
        ):
            irises.append(rect)
        lash = (g < 102) & ~pigment
        if rect:
            lash[ys > rect[1] + 0.02] = False
        elif isolate:
            lash = _connected_lash(lash,xs,ys,height)
        else:
            lash = _lash_support(lash, ys, height)
        outline = box(lash, xs, ys)
        if outline and 0.095 < outline[2] < 0.30:
            wings.append(outline[2])
            offsets = np.abs(xs) - abs(outline[0])
            ends = []
            for s in (-1, 1):
                rows = np.where(
                    lash[
                        :,
                        (offsets * s > 0.23 * outline[2])
                        & (offsets * s < 0.4 * outline[2]),
                    ]
                )[0]
                if rows.size:
                    ends.append(float(np.median(ys[rows])))
            if len(ends) == 2:
                angles.append(ends[1] - ends[0])
    if len(irises) == 2 and abs(irises[0][1] - irises[1][1]) < 0.035:
        result["spacing"] = irises[1][0] - irises[0][0]
        for i, key in enumerate(("eye_y", "iris_w", "iris_h"), 1):
            result[key] = mean(eye[i] for eye in irises)
    if len(angles) == 2:
        result["canthus"] = mean(angles)
    if len(wings) == 2:
        result["lash_w"] = mean(wings)
    (r, g, b), xs, ys = patch(-0.15, 0.15, 0.786, 0.923)
    mouth = (r - g > 8) & (g < 138)
    rows, cols = np.where(mouth)
    if len(rows) >= height * 0.035:
        x0, x1 = xs[cols.min()], xs[cols.max()]
        if -0.143 < x0 < -0.018 and 0.018 < x1 < 0.143:
            result.update(
                lip_w=float(x1 - x0 + 1 / height), lip_y=float(np.median(ys[rows]))
            )
    return {key: round(value, 5) for key, value in result.items()}


def bone_lids(image, face, scale, chin):
    """Sample the shadow immediately under the upper rim in both sockets."""
    h = face.height * chin / scale
    cx, y = face.cx / scale, face.top / scale
    a = np.asarray(image.convert("L"), dtype=float)
    rows = np.arange(round(y + 0.48 * h), round(y + 0.65 * h))
    curves = []
    for sign in (-1, 1):
        offsets = np.linspace(0.105, 0.285, 13)
        cols = np.rint(cx + sign * h * offsets).astype(int)
        stripe = np.stack([a[rows[:, None], cols + dx] for dx in range(-2, 3)]).mean(
            axis=0
        )
        valid = np.ptp(stripe, axis=0) > 22
        if valid.sum() >= 7:
            trace = (rows[stripe.argmin(axis=0)] - y) / h
            curves.append(np.interp(offsets, offsets[valid], trace[valid]))
    if len(curves) != 2:
        return {}
    curve = np.mean(curves, axis=0)
    from lid_registration import reference
    return {
        "temporal_lower": reference(a, cx, y, h, curve),
        "upper": [round(float(v), 4) for v in curve],
        "tilt": round(
            float(np.clip(curve[-3:-1].mean() - curve[1:3].mean(), -0.04, 0.04)), 4
        ),
        "arch": round(
            float(np.clip(curve[[1, -2]].mean() - curve[5:8].mean(), 0, 0.06)), 4
        ),
    }


def register(guide, bone, style):
    from recognition import chin_fraction, limit, profile_iris_ratio, split_views

    view = guide.faces[0]
    h = view.height * guide.chin / guide.hs
    import portrait_look
    # The Japanese ink loft and its geometry tests are independent of cel lighting.
    key,_,_=portrait_look.describe(style)
    guide.toon = key == "jp_anime"
    portrait_look.register(guide,style)
    marks = front(np.asarray(guide.head), view.cx / guide.hs, view.top / guide.hs, h,
                  isolate=bool(guide.surface_look))
    import face_shape
    guide.face_outline = face_shape.trace(guide) if guide.toon else None
    guide.portrait = marks
    guide.bone = {}
    guide.brow_target = None
    guide.brow_audit = {}
    if bone:
        with Image.open(bone) as image:
            views, scale = split_views(image.convert("RGB"))
            chin = chin_fraction(views[2])
            guide.bone = bone_lids(image, views[0], scale, chin)
            import brow_profile
            guide.brow_target = brow_profile.reference(views[2],chin,guide.faces[2],guide.chin,
                                                       audit=guide.brow_audit)
            # Use the verified bone stage itself. These section samples do
            # not need a shadow at the oblique chin or a previous avatar.
            import facial_planes
            from recognition import SheetIssue
            h=views[0].height*chin/scale
            if h>=260:
                frame=dict(head=h,cuts=[v.cx/scale for v in views],tops=[v.top/scale for v in views])
                try:
                    samples=facial_planes.signatures(image,frame)
                except SheetIssue:
                    samples={}
                if samples:
                    guide.section_target=dict(source=sha256(Path(bone).read_bytes()).hexdigest(),sections=samples)
            # Blend only corresponding view-normalised measurements. Each sheet
            # can have its own size, neck length and margins.
            for index, label in enumerate(("front", "oblique", "profile")):
                v = views[index]
                guide.bone[label] = [
                    round(v.width(chin * r) / (v.height * chin), 4)
                    for r in (0.38, 0.8, 0.87)
                ]
            # Find the onset of pinna flare above the temple, followed by
            # the first abrupt drop in the silhouette at the earlobe.
            spans = {
                r: views[0].width(chin * r / 128) * 128 / (views[0].height * chin)
                for r in range(59, 117)
            }
            start = max(range(62, 87), key=lambda r: spans[r + 2] - spans[r - 1])
            end = max(range(92, 114), key=lambda r: spans[r - 1] - spans[r + 1])
            if (
                spans[start + 2] - spans[start - 1] > 3
                and spans[end - 1] - spans[end + 1] > 6
                and 21 <= end - start <= 38
            ):
                guide.ear_top, guide.ear_height = 19 + start, end - start
                guide.bone.update(ear_top=guide.ear_top, ear_height=guide.ear_height)
            white_jaw = guide.bone["front"][1] / guide.bone["front"][0] / 0.70
            guide.jaw = 0.75 * guide.jaw + 0.25 * limit(white_jaw, 0.77, 1.18)
            mid = guide.faces[1]
            width = mid.width(0.8 * guide.chin) / (mid.height * guide.chin)
            guide.oblique = limit(guide.bone["oblique"][1] / width, 0.94, 1.06)
            side = views[2]

            def edge(t):
                return side.runs(chin * t)[-1][1]

            nose = (
                (max(edge(i / 100) for i in range(69, 78)) - edge(0.59))
                * 110
                / side.width(0.35)
            )
            guide.nose_projection = 0.75 * guide.nose_projection + 0.25 * limit(
                nose, 4, 11
            )
    if "spacing" in marks:
        guide.eye_x = limit(
            marks["spacing"] * h / (2 * guide.radius / guide.hs), 0.30, 0.62
        )
        guide.eye_tilt = limit(
            64 * (0.6 * guide.bone.get("tilt", 0) + 0.4 * marks.get("canthus", 0)),
            -2.5,
            2.5,
        )
        guide.eye_open = limit(64 * marks["iris_h"] + 0.34, 4.6, 10.6)
        guide.profile_iris = profile_iris_ratio(
            guide.head,
            guide.faces[2],
            guide.hs,
            guide.chin,
            guide.face_y,
            guide.iris_lower,
        )
        guide.iris_offset = 0
    guide.summary.update(
        ear_top=guide.ear_top,
        ear_height=guide.ear_height,
        portrait=marks,
        bone=guide.bone,
        toon=guide.toon,
        eye_tilt=guide.eye_tilt,
        eye_open=guide.eye_open,
        eye_offset=guide.eye_x,
        iris_offset=guide.iris_offset,
        jaw=guide.jaw,
    )


def measure_panel(path, *, isolate=False):
    with Image.open(path) as img:
        w, h = img.width // 3, img.height // 2
        return front(np.asarray(img.convert("RGB"))[:h, :w], w / 2, h * 0.066, h * 0.79,
                     isolate=isolate)


# Tolerances in units of head height. A one-pixel change on the 360 px panel
# accounts for about 0.0028. Do not use a silhouette score as a substitute.
LIMITS = {
    "spacing": 0.016,
    "iris_w": 0.013,
    "iris_h": 0.014,
    "eye_y": 0.015,
    "lip_w": 0.014,
    "lip_y": 0.014,
    "lash_w": 0.033,
    "canthus": 0.030,
}
TITLES = dict(
    zip(
        LIMITS,
        (
            "虹膜中心距",
            "虹膜宽度",
            "虹膜高度",
            "眼线高度",
            "嘴角间距",
            "唇线位置",
            "睫毛跨度",
            "眼尾高差",
        ),
        strict=True,
    )
)


def differences(target, measured):
    return [
        k
        for k, tol in LIMITS.items()
        if k in target
        and (
            k not in measured
            or not math.isfinite(measured[k])
            or abs(measured[k] - target[k]) > tol
        )
    ]


def comparison(head, bone, panel):
    """One orthographic scale, no non-uniform stretching, in every comparison."""
    from recognition import chin_fraction, split_views

    width, height = 400, 416
    with Image.open(panel) as model:
        output = Image.new(
            "RGB", (4 * width if bone else 2 * width, 3 * height), (229, 233, 232)
        )
        for row in range(3):
            for column, sheet in enumerate((head, bone)):
                if sheet:
                    x0 = 400 * row
                    y0 = 456 * column
                    output.paste(
                        model.crop((x0, y0, x0 + width, y0 + height)),
                        ((2 * column + 1) * width, row * height),
                    )
    for column, sheet in enumerate((head, bone)):
        if not sheet:
            continue
        with Image.open(sheet) as raw:
            image = raw.convert("RGB")
            views, scale = split_views(image)
            chin = chin_fraction(views[2])
            for row, view in enumerate(views):
                unit = view.height * chin / (scale * 360)
                centre = view.cx / scale
                if row:
                    # Centre the skull and nose together at oblique angles.
                    centre = (
                        max(line[-1][1] for line in view.lines)
                        + min(line[0][0] for line in view.lines)
                    ) / (2 * scale)
                top = view.top / scale - 30 * unit
                start = centre - width * unit / 2
                # Crop to this view so neighbouring silhouettes never intrude.
                left = max(0, int(min(line[0][0] for line in view.lines) / scale) - 6)
                right = min(
                    image.width,
                    int(max(line[-1][1] for line in view.lines) / scale) + 7,
                )
                source = image.crop((left, 0, right, image.height))
                start -= left
                plate = source.transform(
                    (width, height),
                    Image.Transform.AFFINE,
                    (unit, 0, start, 0, unit, top),
                    Image.Resampling.BICUBIC,
                    fillcolor=image.getpixel((0, 0)),
                )
                output.paste(plate, (2 * column * width, row * height))
    path = panel.with_name("identity-pairs.png")
    output.save(path)
    return path


def profile_evidence(pairs):
    """Measure the visible wedge and iris on both registered 360 px side views."""
    with Image.open(pairs) as frame:
        rgb = np.asarray(frame.convert("RGB"), dtype=np.int16)
    result = []
    for x in (200, 600):
        r, g, b = rgb[1052:1128, x + 50 : x + 162].transpose(2, 0, 1)
        colour = ((g - r > 23) | (b - r > 24)) & (
            np.maximum(b, g) - np.minimum(r, g) > 23
        )
        iris = np.flatnonzero(colour.sum(axis=0) >= 3)
        if not iris.size or not 6 <= iris[-1] - iris[0] + 1 <= 42:
            return None
        # Sclera must lie immediately behind the iris. Sparse specks,
        # disconnected highlights and the page background do not count.
        white = (
            (np.minimum(np.minimum(r, g), b) > 217)
            & (abs(r - g) < 14)
            & (abs(b - g) < 14)
        )
        cols = np.flatnonzero(
            (white.sum(axis=0) >= 3) & (np.arange(r.shape[1]) < iris[0])
        )
        if not cols.size or iris[0] - cols[-1] > 7:
            return None
        block = np.split(cols, np.where(np.diff(cols) > 2)[0] + 1)[-1]
        if len(block) < 4 or not 15 <= iris[-1] - block[0] + 1 <= 84:
            return None
        result.append(
            {
                "侧面眼白后缘至虹膜前缘": int(iris[-1] - block[0] + 1),
                "侧面可见虹膜宽": int(iris[-1] - iris[0] + 1),
            }
        )
    return result


def saturated_irises(image, cx, top, height, *, include_axis=False):
    """Bilateral colour cores for blue-violet eyes with lash ink the same hue."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    y0,y1 = (round(top+t*height) for t in (.52,.695))
    x0,x1 = (round(cx+t*height) for t in (-.27,.27))
    r,_,b = rgb[y0:y1,x0:x1].transpose(2,0,1)
    rows,cols = np.nonzero((b-r>53)&(b>102))
    x,y = (cols+x0-cx)/height,(rows+y0-top)/height
    eyes = []
    for sign in (-1,1):
        mask = (.055 < sign*x) & (sign*x < .265)
        if mask.sum() < .001*height**2:
            return {}
        left,right = np.percentile(x[mask],[1,99])
        upper,lower = np.percentile(y[mask],[1,99])
        if not (.04 <= right-left <= .195 and .047 <= lower-upper <= .16):
            return {}
        eyes.append(((left+right)/2,(upper+lower)/2,right-left,lower-upper))
    if abs(eyes[0][1]-eyes[1][1])>.018:
        return {}
    axis={"axis":round(float((eyes[1][0]+eyes[0][0])/2),5)} if include_axis else {}
    return dict(**axis,spacing=round(float(eyes[1][0]-eyes[0][0]),5),**{
        k:round(float((eyes[0][j]+eyes[1][j])/2),5)
        for j,k in enumerate(("eye_y","iris_w","iris_h"),1)})


def core_panel(path):
    with Image.open(path) as img:
        w,h = img.width//3,img.height//2
        return saturated_irises(img, w/2, h*.066, h*.79)


def profile_core_width(image, cx, top, height):
    """Width of a single saturated pupil/iris core, expressed in head heights."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    region = rgb[max(0,round(top+.51*height)):round(top+.70*height),
                 max(0,round(cx+.12*height)):round(cx+.475*height)]
    red, _, blue = region.transpose(2,0,1)
    rows, cols = np.nonzero((blue-red>53)&(blue>102))
    if len(cols) < height**2*.00045:
        return None
    left,right = np.percentile(cols,[1,99])
    width = (right-left+1)/height
    if .012 <= width <= .085 and .04 <= np.ptp(rows)/height <= .17:
        return round(float(width),5)
    return None


def smile_span(image, cx, top, height):
    """Recover a thin ink stroke separately when the full colour fit failed."""
    if height < 100:
        return None
    x, y = round(cx - .12*height), round(top + .822*height)
    patch = np.asarray(image.convert("RGB").crop((x, y, round(cx+.12*height), round(top+.89*height))))
    rows, cols = np.where(patch[:, :, 1] < 138)
    if len(cols) < .09*height:
        return None
    left, right = (np.percentile(cols, [1, 99]) + x - cx)/height
    span = right-left
    if (not .10 < span < .20 or abs(left+right) > .048
            or len(np.unique(cols)) < span*height*.72 or np.std(rows) > height*.012):
        return None
    return round(float(span), 5)


def lash_support(guide):
    """Triangulate a tapered canthus from two frontal strokes and the far 40° stroke."""
    core = getattr(guide, "core_target", None)
    if not (core and getattr(guide, "static_detail", False)
            and (getattr(guide, "arc_fit", False) or getattr(guide, "profile_chart", None)) and len(guide.faces) >= 2):
        return None
    ink = np.asarray(guide.head)[:, :, 1] < 87

    def trace(panel, sign, start, end):
        cx, top = panel.cx / guide.hs, panel.top / guide.hs
        h = panel.height * guide.chin / guide.hs
        if h < 220:
            return
        y0, y1 = (round(top + (core["eye_y"] - u) * h) for u in (.084, .014))
        if y0 < 0 or y1 > len(ink):
            return
        stroke = []
        for u in range(round(start*h), round(end*h)):
            x = round(cx) + sign*u
            if not 0 <= x < ink.shape[1]:
                return
            ys = np.flatnonzero(ink[y0:y1, x])
            if not len(ys):
                if stroke:
                    break
                continue
            bands = np.split(ys, np.flatnonzero(np.diff(ys) > 1)+1)
            line = bands[-1]
            y = (y0 + (line[0]+line[-1])/2 - top)/h
            if stroke and abs(y-stroke[-1][1]) > .009:
                break
            stroke.append((u/h, float(y), len(line)/h))
        if len(stroke) < .018*h:
            return
        x, y, width = stroke[-1]
        if width < .009 and max(p[2] for p in stroke) > .012 and max(p[1] for p in stroke)-y > .005:
            return x, y

    anchor = core["spacing"]/2 + 1.33*core["iris_w"]
    left, right = (trace(guide.faces[0], sign, anchor, .35) for sign in (-1, 1))
    far = trace(guide.faces[1], 1, .410, .47)
    if not (left and right and far):
        return None
    if abs(left[0]-right[0]) > .03 or abs(left[1]-right[1]) > .012:
        return None
    # Stay inside the painted front tips, allowing for the thickness of the loft.
    x = min(left[0], right[0]) - .012
    theta = math.radians(40)
    z = (far[0] - x*math.cos(theta))/math.sin(theta)
    span = (x - core["spacing"]/2)/core["iris_w"]
    if 1.23 <= span <= 1.68 and .275 <= z <= .35 and abs(left[1]-far[1]) < .014:
        return span, z, (left[1]+right[1]+far[1])/3
