"""Cross-camera registration of the visible cranial vault on a paired clay draft.

The standing sheet is the only target. A fitted projection relates the side
and oblique observations, without assuming that every artist drew a 45° view.
"""
import numpy as np
from PIL import Image

import jaw_profile
from proportion import silhouette
from recognition import SheetIssue


LEVELS = np.arange(26, 47, 4) / 100


def _edge(rgb, mask, cx, y, head, sign):
    """Fit a short tangent through individually resolved RGB edge crossings."""
    r = max(4, round(head*.009))
    rows = np.arange(round(y) - 3, round(y) + 4)
    if rows[0] < 0 or rows[-1] >= len(rgb) or cx < r or cx+r >= rgb.shape[1]:
        raise SheetIssue("颅顶截面取样超出画面")
    samples = []
    for row in rows:
        line = mask[row, cx::sign]
        distance = np.argmax(line == 0)
        if not .18*head < distance < .59*head or distance+r >= len(line):
            continue
        u = np.arange(distance-r, distance+r+1)
        try:
            pair = jaw_profile._edge(rgb[row, cx+sign*u, None, :], u[0])
        except SheetIssue:
            continue
        samples.append([row-y, pair.mean()])
    if len(samples) < 4:
        raise SheetIssue("颅顶截面缺少连续的明暗边缘")
    x, v = np.array(samples).T
    slope, intercept = np.polyfit(x, v, 1)
    if (min(x) > 0 or max(x) < 0 or abs(slope) > 1.15
            or np.max(abs(v - (intercept+slope*x))) > .9):
        raise SheetIssue("颅顶截面边缘不连续")
    return intercept/head


def _section(im, frame, mask):
    rgb = np.asarray(im)
    mask = np.asarray(mask, dtype=bool)
    if rgb.shape != (*mask.shape, 3) or min(frame["head"],frame["profile_height"]) < 105:
        raise SheetIssue("颅顶轮廓分辨率不足")
    rows = []
    for i, (cx, top) in enumerate(zip(frame["cuts"], frame["tops"], strict=True)):
        h = frame["profile_height"] if i == 2 else frame["head"]
        branches = [[_edge(rgb, mask, round(cx), top+t*h, h, sign) for t in LEVELS]
                    for sign in (-1, 1)]
        span = np.sum(branches, axis=0)
        if (min(span) < .46 or max(span) > 1.07 or np.min(np.diff(span)) < -.026
                or np.max(abs(np.diff(span, n=2))) > .045):
            raise SheetIssue("颅顶至额颞的截宽出现跳变")
        # The detector centres on different fractions of the *whole*
        # figure for a body and a bust. Locate the same unedited upper
        # cap instead, so camera translation cannot move a branch.
        y = np.arange(round(top+.081*h), round(top+.144*h))
        x = round(cx)
        left = np.argmax(mask[y, x::-1] == 0, axis=1)
        right = np.argmax(mask[y, x:] == 0, axis=1)
        mid = (right-left)/(2*h)
        if (min(left.min(), right.min()) < .08*h or np.ptp(mid) > .032
                or max(abs(mid)) > .10):
            raise SheetIssue("颅顶基线无法稳定定位")
        offset = np.median(mid)
        rows.append(np.array(branches)+np.array([[offset],[-offset]]))
    if len(rows) != 3:
        raise SheetIssue("颅顶缺少独立的三视角")
    return np.array(rows).round(6).tolist()


def observe(im, frame, mask, *, scale=None):
    record = {}
    try:
        record["native"] = _section(im, frame, mask)
        if scale is not None:
            ratio = scale/frame["head"]
            if not .12 <= ratio <= .65:
                raise SheetIssue("颅顶相机采样密度无法比较")
            w, h = round(im.width*ratio), round(im.height*ratio)
            small = im.resize((w,h), Image.Resampling.LANCZOS)
            reduced, _ = silhouette(small, w)
            local = dict(cuts=[(x+.5)*w/im.width-.5 for x in frame["cuts"]],
                         tops=[(y+.5)*h/im.height-.5 for y in frame["tops"]],
                         head=frame["head"]*h/im.height,
                         profile_height=frame["profile_height"]*h/im.height)
            record["matched"] = _section(small, local, reduced)
    except SheetIssue as exc:
        record["unavailable"] = str(exc)
    return record


def _projection(widths):
    # Elliptical cross-section: B² = W² cos²(theta) + D² sin²(theta).
    front, oblique, profile = widths
    if np.min(profile-front) < .065:
        raise SheetIssue("正面和侧面截宽不足以辨别相机投影")
    sine2 = (oblique**2-front**2)/(profile**2-front**2)
    if min(sine2) < .22 or max(sine2) > .80 or np.ptp(sine2) > .19:
        raise SheetIssue("斜侧轮廓无法由正面与正侧共同解释")
    return sine2


def solve(reference, observed, height):
    if "native" not in reference or "matched" not in observed:
        raise SheetIssue(reference.get("unavailable") or observed.get("unavailable")
                         or "缺少跨尺度颅顶轮廓")
    ref = np.array(reference["native"])
    actual = np.array([observed["native"], observed["matched"]])
    widths = actual.sum(2)
    camera = _projection(ref.sum(1))
    angles = np.array([_projection(w) for w in widths])
    if (np.max(abs(angles-camera)) > .18 or np.max(abs(widths[0]-widths[1]))*height > 1.4
            or np.max(abs(actual[0]-actual[1]))*height > 1.5):
        raise SheetIssue("斜侧机位或缩小复测不支持同一颅顶轮廓")
    delta = ref - actual
    gap = delta.sum(2)
    sign = np.sign(np.median(gap[:, 2]))
    if (np.min(np.mean(sign*gap[:, 1:], axis=2))*height < 1.5
            or np.min(sign*gap[:, 1:]) <= 0 or np.max(abs(gap)) > .085
            or np.max(abs(gap[:, 0]))*height > 2.5):
        raise SheetIssue("颅顶深度缺少双视角同向证据或正面宽度未对齐")
    # Joint depth estimate, with the derivative of oblique width w.r.t.
    # sagittal depth. A disagreement can reduce, never enlarge the fit.
    factor = angles * widths[:, 2]/widths[:, 1]
    depth = (gap[:, 2]+factor*gap[:, 1])/(1+factor**2)
    common = np.minimum(sign*gap[:, 2], sign*depth)
    changes = []
    for i in (1, 2):
        travel = common * (factor if i == 1 else 1.)
        limit = np.minimum(sign*gap[:, i], travel)
        support = sign*delta[:, i]
        # Avoid correcting the temporal edge on the strength of the camera
        # width alone. Each moving side needs its own cap-relative deficit.
        valid = ((support.min(axis=(0, 2)) > 0)
                 & (support.mean(axis=2).min(0)*height > 1.))
        distance = np.minimum(support, limit[:, None, :])
        amount = np.minimum(np.median(distance, axis=(0, 2)), [.032, .012])
        amount = np.where(valid, amount, 0.)
        # Enforce the available span at each station as well as each side.
        if not amount.any():
            raise SheetIssue("前额与后颅分支无法独立归属")
        changes.append(sign*amount)
    return dict(offsets=np.array(changes).round(7).tolist(),
                sin2=camera.round(5).tolist(), levels=LEVELS.tolist())


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def _warp(im, frame, mask, solution):
    rgb = np.asarray(im)
    mask = np.asarray(mask, dtype=bool)
    out = rgb.copy()
    reserved = mask.copy()
    patches = []
    for i, offsets in enumerate(solution["offsets"], 1):
        top = frame["tops"][i]
        cx = round(frame["cuts"][i])
        h = frame["profile_height"] if i == 2 else frame["head"]
        for sign, amount in zip((-1, 1), offsets):
            if not amount:
                continue
            # The brow crest and orbital field start below .38. The rear
            # profile has more room, but must stop well behind the ear.
            rear = sign == -1 and i == 2
            end = .655 if rear else .353
            y = np.arange(round(top+.145*h), round(top+end*h))
            t = (y-top)/h
            envelope = (_smooth((t-.15)/.15)*_smooth((.65-t)/.195) if rear
                        else _smooth((t-.15)/.097)*_smooth((.35-t)/.105))
            border = np.argmax(mask[y, cx::sign] == 0, axis=1)
            if (min(border) < .18*h or max(border) > .60*h or np.max(abs(np.diff(border))) > 3):
                raise SheetIssue("颅顶至耳后的轮廓不连续")
            r = max(3, round(.022*h))
            edge = np.convolve(np.pad(border, r, mode="edge"), np.ones(2*r+1)/(2*r+1), "valid")
            # Smoothstep needs at least 1.5 travel / gradient-limit in
            # the exterior. Reserve two pixels beyond the displaced edge.
            # Each side owns only its remaining gutter. Solve for the
            # largest common peak along that branch, without shrinking
            # independent operations or borrowing a neighbouring contour.
            available = reserved[y, cx::sign]
            past = np.arange(available.shape[1]) > border[:, None] + 1
            next_edge = np.argmax(np.column_stack([available & past, np.ones(len(y),bool)]), 1)
            active = envelope > 0
            limit = np.min((next_edge - edge - 7)[active]/(4.1*envelope[active]))
            if limit < 1.:
                raise SheetIssue("相邻相机间没有可用的颅顶过渡宽度")
            amplitude = np.sign(amount)*min(abs(amount)*h, limit)
            travel = abs(amplitude)*envelope
            start = edge + 2 + travel
            width = 3 + 3.1*travel
            u = np.arange(round((.26 if rear else .214)*h), int(max(start+width))+1)
            x = cx + sign*u
            if min(x) < 1 or max(x) >= im.width-1:
                raise SheetIssue("颅顶纵深调整缺少画面边距")
            exterior = (u > border[:, None]+1) & (u < (start+width)[:, None])
            if (mask[y[:, None], x] & exterior).any():
                raise SheetIssue("颅顶局部窗口与相邻相机相交")
            rise = _smooth((u/h-(.27 if rear else .222))/(.12 if rear else .114))
            fade = _smooth(((start+width)[:, None]-u)/width[:, None])
            offset = sign*amplitude*envelope[:, None]*rise*fade
            grad = max(float(np.max(abs(np.diff(offset, axis=j)))) for j in (0,1))
            if grad >= .58:
                raise SheetIssue("颅顶过渡宽度不足以支持位移")
            at = x-offset
            if at.min() < 0 or at.max() >= im.width-1:
                raise SheetIssue("颅顶局部采样超出画面")
            lo = np.floor(at).astype(int)
            a = (at-lo)[..., None]
            q = np.rint(rgb[y[:, None], lo]*(1-a) + rgb[y[:, None], lo+1]*a).astype('uint8')
            target = out[y[:, None], x]
            changed = (q != rgb[y[:, None], x]).any(2)
            if not changed.any() or np.any((target[changed] != rgb[y[:, None], x][changed])):
                raise SheetIssue("颅顶截面重叠或未产生改动")
            target[changed] = q[changed]
            out[y[:, None], x] = target
            xx = x[changed.any(0)]
            yy = y[changed.any(1)]
            box = [int(min(xx)), int(min(yy)), int(max(xx))+1, int(max(yy))+1]
            reserved[:, box[0]:box[2]] = True
            patches.append(dict(view=("正面","斜侧","正侧")[i], side=int(sign), box=box,
                                pixels=int(changed.sum()), gradient=round(grad,5),
                                requested=round(amount*h,4), applied=round(float(amplitude),4)))
    return Image.fromarray(out), patches


def validate(reference, before, after, height):
    """Both image scales and both changed views must independently improve."""
    if "matched" not in after:
        raise SheetIssue(after.get("unavailable", "无法在全身白模的尺度复核颅顶"))
    result = {}
    for key in ("native", "matched"):
        ref, old, new = (np.array(row[k]) for row, k in
                         ((reference, "native"), (before, key), (after, key)))
        _projection(new.sum(1))
        prior = abs((ref-old).sum(1))*height
        now = abs((ref-new).sum(1))*height
        if (not np.array_equal(old[0], new[0])
                or np.any(now[1:].mean(1) >= prior[1:].mean(1))
                or np.max(now-prior) > .5
                or np.max((abs(ref-new)-abs(ref-old))*height) > .5):
            raise SheetIssue("颅顶三视角截宽或独立边缘未共同收敛")
        result[key] = dict(before=prior.mean(1).round(5).tolist(),
                           after=now.mean(1).round(5).tolist())
    return result


def describe(record):
    if "native" not in record:
        return ""
    bands = np.array(record["native"]).sum(1).mean(1)
    return ("从各视角头顶向下，在头高的26%至46%之间核对六处颅顶截宽。"
            f"正面、斜侧平均宽度分别为正面头高的{bands[0]:.1%}、{bands[1]:.1%}，"
            f"正侧平均前后跨度为侧面头高的{bands[2]:.1%}。")


def enabled(job):
    import re
    if job.get("vault_registration") != 1 or job.get("head_registration") != 3:
        return False
    for clause in re.split(r"[，。；,;！!\n]", job.get("brief", "")):
        if not re.search("头形|头型|颅|额头|前额|后脑|头顶|头部轮廓|三视图", clause):
            continue
        if re.search("沿用|照搬|固定|锁|保留|不改|不动|不变|不得|不要|禁止|勿|原样", clause):
            return False
        if "保持" in clause:
            joint = (re.search("三视|各视角|多视角|正侧面|不同视角", clause)
                     or ("正面" in clause and re.search("斜侧|正侧|侧面", clause)))
            if not joint or "一致" not in clause or re.search("原[稿图样有]|历史|上[一版]", clause):
                return False
    return True
