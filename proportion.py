"""Geometry tools: silhouette measurement, measurement grid overlay and PCHIP proportion calibration."""

import io
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
MIN_MEASURE_WIDTH = 600


def silhouette(im: Image.Image, work_width: int = 640):
    """Foreground mask of a light-studio turnaround (handles white clay on light gray backgrounds).

    Pixels count as figure when they differ from the corner background color, or are warmer than it
    (clay and skin are warm, the studio backdrop is neutral). Background is then flood-filled from the
    border so enclosed low-contrast areas (gray shorts, highlights) stay inside the figure.
    Returns (mask, scale) where mask is mode "L" (255 = figure) at reduced resolution.
    """
    w, h = im.size
    scale = min(1.0, work_width / w)
    sm = im.convert("RGB").resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BOX)
    sm = sm.filter(ImageFilter.GaussianBlur(0.8))
    sw, sh = sm.size
    px = sm.load()
    corners = [px[2, 2], px[sw - 3, 2], px[2, sh - 3], px[sw - 3, sh - 3]]
    bg = tuple(sum(c[k] for c in corners) / 4 for k in range(3))
    warm_bg = bg[0] - bg[2]
    mask = Image.new("L", (sw, sh), 0)
    mp = mask.load()
    for y in range(sh):
        for x in range(sw):
            r, g, b = px[x, y]
            if abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2]) > 22 or (r - b) - warm_bg >= 4:
                mp[x, y] = 255
    mask = mask.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    for seed in ((0, 0), (sw - 1, 0), (0, sh - 1), (sw - 1, sh - 1)):
        if mask.getpixel(seed) == 0:
            ImageDraw.floodfill(mask, seed, 128)
    return mask.point(lambda v: 0 if v == 128 else 255), scale


def measure_sheet(png_bytes: bytes):
    """Objective layout facts for a 3-view sheet: per-view top/bottom, alignment and edge contact.

    Returns None for images too small to measure (e.g. synthetic test images).
    """
    with Image.open(io.BytesIO(png_bytes)) as raw:
        w, h = raw.size
        if w < MIN_MEASURE_WIDTH:
            return None
        mask, scale = silhouette(raw)
    mw, mh = mask.size
    mp = mask.load()
    col = [sum(1 for y in range(0, mh, 2) if mp[x, y]) for x in range(mw)]

    def valley(cx):
        span = int(mw * 0.1)
        return min(range(max(1, cx - span), min(mw - 1, cx + span)), key=lambda x: (col[x], abs(x - cx)))

    cuts = [0, valley(mw // 3), valley(2 * mw // 3), mw]
    views = []
    for x0, x1 in zip(cuts, cuts[1:]):
        rows = [y for y in range(mh) if sum(1 for x in range(x0, x1) if mp[x, y]) >= 2]
        if not rows:
            return None
        views.append({"top": int(rows[0] / scale), "bottom": int(rows[-1] / scale)})
    tops = [v["top"] for v in views]
    bots = [v["bottom"] for v in views]
    fig_h = max(1, sum(b - t for t, b in zip(tops, bots)) / 3)
    edge = min(tops) <= 3 or max(bots) >= h - 4 or col[0] > 0 or col[-1] > 0
    marks = landmarks(mask, scale)
    return {
        "size": [w, h],
        "views": views,
        "head_pct": round(head_fraction(marks) * 100, 1) if marks else None,
        "top": min(tops),
        "bottom": max(bots),
        "align_top_pct": round((max(tops) - min(tops)) / fig_h * 100, 1),
        "align_bottom_pct": round((max(bots) - min(bots)) / fig_h * 100, 1),
        "height_pct": round(fig_h / h * 100, 1),
        "touches_edge": bool(edge),
        "views_separated": all(col[c] <= 1 for c in cuts[1:3]),
    }


def layout_issues(m) -> list:
    """Code-detected layout problems that should block a candidate from passing."""
    if not m:
        return []
    issues = []
    worst = max(m["align_top_pct"], m["align_bottom_pct"])
    if worst > 3.0:
        issues.append(
            f"测量工具：三个视角的头顶/脚底没有水平对齐（头顶相差 {m['align_top_pct']}%，脚底相差 {m['align_bottom_pct']}%），三视图必须等高并排。"
        )
    if m["touches_edge"]:
        issues.append("测量工具：人物贴到了画面边缘（头顶、脚底或手指可能被裁切），四周需要留出均匀空白。")
    if not m["views_separated"]:
        issues.append("测量工具：三个视角之间没有空隙（人物互相重叠），三视图必须分开并排。")
    return issues


def _font(size):
    for path in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/PingFang.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_grid(png_bytes: bytes, m: dict) -> bytes:
    """Overlay percent-of-height lines between the measured head top and foot bottom (JPEG)."""
    with Image.open(io.BytesIO(png_bytes)) as raw:
        im = raw.convert("RGB")
    w, h = im.size
    over = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    font = _font(max(12, h // 60))
    # The blind observer reads the front view. Other views can be slightly misaligned.
    front = m["views"][0]
    top, bot = front["top"], front["bottom"]
    for pct in range(0, 101, 5):
        y = round(top + (bot - top) * pct / 100)
        if pct in (0, 100):
            color, width = (20, 150, 70, 230), 2
        elif pct % 10 == 0:
            color, width = (210, 40, 60, 170), 1
        else:
            color, width = (210, 40, 60, 80), 1
        d.line([(0, y), (w, y)], fill=color, width=width)
        if pct % 10 == 0:
            d.text((6, y - font.size - 1), str(pct), fill=(170, 20, 40, 255), font=font)
    out = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _pchip(x_nodes, y_nodes, xq):
    if xq <= x_nodes[0]:
        return y_nodes[0] + (xq - x_nodes[0]) * (y_nodes[1] - y_nodes[0]) / (
            x_nodes[1] - x_nodes[0]
        )
    if xq >= x_nodes[-1]:
        return y_nodes[-1] + (xq - x_nodes[-1]) * (y_nodes[-1] - y_nodes[-2]) / (
            x_nodes[-1] - x_nodes[-2]
        )
    n = len(x_nodes)
    h_s = [x_nodes[i + 1] - x_nodes[i] for i in range(n - 1)]
    d = [(y_nodes[i + 1] - y_nodes[i]) / h_s[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h_s[i] + h_s[i - 1], h_s[i] + 2 * h_s[i]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    for i in range(n - 1):
        if x_nodes[i] <= xq <= x_nodes[i + 1]:
            t = (xq - x_nodes[i]) / h_s[i]
            return (
                (1 + 2 * t) * (1 - t) ** 2 * y_nodes[i]
                + t * (1 - t) ** 2 * h_s[i] * m[i]
                + t**2 * (3 - 2 * t) * y_nodes[i + 1]
                + t**2 * (t - 1) * h_s[i] * m[i + 1]
            )
    return y_nodes[-1]


def landmarks(mask, scale):
    """Per-view head top, foot bottom, head center x and neck row (full-resolution pixels)."""
    mw, mh = mask.size
    mp = mask.load()
    col = [sum(1 for y in range(0, mh, 2) if mp[x, y]) for x in range(mw)]

    def valley(cx):
        span = int(mw * 0.1)
        return min(range(max(1, cx - span), min(mw - 1, cx + span)), key=lambda x: (col[x], abs(x - cx)))

    cuts = [0, valley(mw // 3), valley(2 * mw // 3), mw]
    views = []
    for x0, x1 in zip(cuts, cuts[1:]):
        rows = [y for y in range(mh) if sum(1 for x in range(x0, x1) if mp[x, y]) >= 2]
        if len(rows) < mh * 0.4:
            return None
        top, bot = rows[0], rows[-1]
        fig_h = bot - top
        xs = [x for y in range(top, top + max(3, int(fig_h * 0.03))) for x in range(x0, x1) if mp[x, y]]
        cx = (min(xs) + max(xs)) // 2

        def width(y):
            if not mp[cx, y]:
                return 0
            left = cx
            while left > x0 and mp[left - 1, y]:
                left -= 1
            right = cx
            while right < x1 - 1 and mp[right + 1, y]:
                right += 1
            return right - left + 1

        widths = {y: width(y) for y in range(top, top + int(fig_h * 0.26))}
        head_y = max(range(top, top + int(fig_h * 0.12)), key=lambda y: widths[y])
        neck_rows = [y for y in range(head_y, top + int(fig_h * 0.26)) if widths[y] > 0]
        if not neck_rows:
            return None
        neck = min(neck_rows, key=lambda y: (widths[y], y))
        views.append(
            {
                "x0": int(x0 / scale),
                "x1": int(x1 / scale),
                "top": int(top / scale),
                "bottom": int(bot / scale),
                "cx": cx / scale,
                "neck": int(neck / scale),
            }
        )
    return views


def head_fraction(views) -> float:
    """Front-view bare-head height (crown to chin) as a fraction of figure height."""
    f = views[0]
    return max(0.0, (f["neck"] - f["top"]) / max(1, f["bottom"] - f["top"]) - 0.008)


def crown_measure(im):
    """Estimate front & profile head-to-body ratio directly from clean turnaround silhouette."""
    mask, _ = silhouette(im, im.width)
    views = landmarks(mask, 1.0)
    if not views or len(views) != 3:
        return None
    heights = [m["bottom"] - m["top"] for m in views]
    if min(heights) < 520 or max(heights) > 1.03 * min(heights):
        return None
    fraction = head_fraction(views)
    if not 0.08 < fraction < 0.21:
        return None
    head_px = fraction * heights[0]
    return dict(fraction=fraction, head=head_px, profile=fraction * heights[2], views=views)


def measure_clay(png_bytes):
    result=measure_sheet(png_bytes)
    if result is not None:
        with Image.open(io.BytesIO(png_bytes)) as im:
            info=crown_measure(im.convert("RGB"))
        if info:
            result.update(head_pct=round(100*info["fraction"],1),head_pixels=info["head"],
                          head_method="crown-chin",head_count=round(1/info["fraction"],3))
        else:
            result["head_method"]="neck-estimate"
    return result


def _scale_clay(im,info,ratio):
    """Scale each head uniformly. Blend to the trunk below the jaw, pinning soles."""
    import numpy as np
    base=np.asarray(im)
    out=base.copy()
    for i,mark in enumerate(info["views"]):
        l,r=mark["x0"],mark["x1"]
        if not 0<=l<r<=im.width:
            return
        cx,top,feet=mark["cx"],mark["top"],mark["bottom"]
        h=info["profile"] if i==2 else info["head"]
        rows=np.arange(im.height)
        offset=rows-top
        end=feet-top
        pole=h*ratio
        # A short Hermite transition joins the uniform head scale to
        # the vertical body scale with matching first derivatives.
        t=np.clip((offset-pole)/(.32*pole),0,1)
        blend=t*t*(3-2*t)
        body=h+(offset-pole)*(end-h)/(end-pole)
        sy=np.where(rows>=feet,rows,top+(1-blend)*offset/ratio+blend*body)
        if np.min(np.diff(sy))<.58 or np.max(np.diff(sy))>1.55:
            return
        sx=cx+(np.arange(l,r)-cx)/(ratio+blend[:,None]*(1-ratio))
        sx=np.clip(sx,l,r-1)
        sy=np.clip(sy,0,im.height-1)[:,None]
        j=np.minimum(np.floor(sy).astype(int),im.height-2)
        k=np.minimum(np.floor(sx).astype(int),r-2)
        vy=(sy-j)[...,None]
        vx=(sx-k)[...,None]
        patch=(1-vy)*((1-vx)*base[j,k]+vx*base[j,k+1])+vy*((1-vx)*base[j+1,k]+vx*base[j+1,k+1])
        out[:,l:r]=np.rint(patch).astype("uint8")
    return Image.fromarray(out)


def _literal_clay(im,data,target):
    info=crown_measure(im)
    if not info:
        return data
    ratio=target/info["fraction"]
    if abs(ratio-1)<.012 or not .75<=ratio<=1.24:
        return data
    candidate=_scale_clay(im,info,ratio)
    if candidate is None or not (check:=crown_measure(candidate)):
        return data
    if (abs(check["fraction"]-target)>=min(.003,abs(info["fraction"]-target))
            or abs(check["profile"]-info["profile"]*ratio)>2
            or any(abs(a[key]-b[key])>1 for a,b in zip(info["views"],check["views"])
                   for key in ("top","bottom"))):
        return data
    buf=io.BytesIO()
    candidate.save(buf,format="PNG")
    return buf.getvalue()


def calibrate_body_clay(png_bytes: bytes, prof: dict) -> bytes:
    """Resize the bare head of a white model to the target head fraction, keeping feet and crown in place.

    Diffusion models draw bare heads too small for long-legged anime bodies. The head is scaled
    uniformly around each view's head center; the body below the neck is only compressed vertically
    (no horizontal change below the neck, so arms, hands and shoulders are never sheared).
    Skips images that are too small or cannot be measured.
    """
    with Image.open(io.BytesIO(png_bytes)) as raw_im:
        w, h = raw_im.size
        if w < 900 or h < 600:
            return png_bytes
        im = raw_im.convert("RGB")
    if prof.get("head_unit")=="crown":
        return _literal_clay(im,png_bytes,prof["bare_head_frac"])
    views = landmarks(*silhouette(im))
    if not views:
        return png_bytes
    top = min(v["top"] for v in views)
    bot = max(v["bottom"] for v in views)
    chin_o = head_fraction(views)
    if not 0.05 < chin_o < 0.25:
        return png_bytes
    target = prof["bare_head_frac"]
    ratio = max(0.85, min(1.45, target / chin_o))
    if abs(ratio - 1) < 0.04:
        return png_bytes
    out = _warp_head(im, views, top, bot, chin_o, ratio)
    # The neck blend shifts the measured landmark slightly: re-measure once and correct.
    again = landmarks(*silhouette(out))
    if again:
        got = head_fraction(again)
        if got > 0 and abs(got / target - 1) > 0.03:
            ratio = max(0.85, min(1.45, ratio * target / got))
            out = _warp_head(im, views, top, bot, chin_o, ratio)
    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _warp_head(im, views, top, bot, chin_o, ratio):
    """Scale the head by `ratio` around each view's head center and compress the body vertically to fit."""
    w, h = im.size
    fig_h = bot - top
    chin_t = chin_o * ratio
    body = (1 - chin_o) / (1 - chin_t)
    u_targ = [0.0, chin_t, 0.55, 1.0]
    u_orig = [0.0, chin_o, chin_o + (0.55 - chin_t) * body, 1.0]
    neck_end = chin_t + 0.025

    px = im.load()
    corners = [px[2, 2], px[w - 3, 2], px[2, h - 3], px[w - 3, h - 3]]
    bg = tuple(sum(c[k] for c in corners) // 4 for k in range(3))
    out = Image.new("RGB", (w, h), bg)
    out_px = out.load()

    def sample(sx, sy):
        if sx < 0 or sy < 0 or sx >= w - 1 or sy >= h - 1:
            return bg
        x0, y0 = int(sx), int(sy)
        fx, fy = sx - x0, sy - y0
        c00, c10, c01, c11 = px[x0, y0], px[x0 + 1, y0], px[x0, y0 + 1], px[x0 + 1, y0 + 1]
        return tuple(
            int(
                c00[k] * (1 - fx) * (1 - fy)
                + c10[k] * fx * (1 - fy)
                + c01[k] * (1 - fx) * fy
                + c11[k] * fx * fy
                + 0.5
            )
            for k in range(3)
        )

    for y in range(h):
        u = (y - top) / fig_h
        if u < 0:
            sy = top + u * fig_h / ratio  # above the crown: keep the background continuous
        else:
            sy = top + _pchip(u_targ, u_orig, min(u, 1.0)) * fig_h + max(0.0, u - 1.0) * fig_h
        if u >= neck_end:
            for x in range(w):
                out_px[x, y] = sample(float(x), sy)
            continue
        if u <= chin_t:
            gx = ratio
        else:
            t = (u - chin_t) / (neck_end - chin_t)
            gx = ratio + (1.0 - ratio) * t * t * (3 - 2 * t)
        for v in views:
            cx = v["cx"]
            for x in range(v["x0"], v["x1"]):
                sx = cx + (x - cx) / gx
                out_px[x, y] = sample(sx, sy) if v["x0"] <= sx < v["x1"] else bg
    return out


def register_to_rig(png_bytes: bytes, cam_meta: dict) -> bytes:
    """Deterministically register each of the 3 painted views onto the 3D orthographic camera baseline.

    Eliminates horizontal drift, fingertip collisions between views, and vertical crown/sole mismatch
    introduced by stochastic 2D image editing, while keeping synthetic small test images untouched.
    """
    with Image.open(io.BytesIO(png_bytes)) as raw_im:
        w, h = raw_im.size
        if w < MIN_MEASURE_WIDTH or not cam_meta:
            return png_bytes
        im = raw_im.convert("RGB")

    mask, scale = silhouette(im)
    mw, mh = mask.size
    mp = mask.load()
    col = [sum(1 for y in range(0, mh, 2) if mp[x, y]) for x in range(mw)]

    def valley(cx):
        span = int(mw * 0.10)
        return min(range(max(1, cx - span), min(mw - 1, cx + span)), key=lambda x: (col[x], abs(x - cx)))

    cuts_m = [0, valley(mw // 3), valley(2 * mw // 3), mw]
    cuts = [0, int(cuts_m[1] / scale), int(cuts_m[2] / scale), w]

    tw, th = cam_meta["canvas"]
    pw = cam_meta["panel_w"]
    targ_top = cam_meta["top_px"]
    targ_bot = cam_meta["bottom_px"]
    targ_h = max(20, targ_bot - targ_top)
    centers_x = cam_meta.get("centers_x") or [pw // 2, pw + pw // 2, 2 * pw + pw // 2]

    px = im.load()
    corners = [px[3, 3], px[w - 4, 3], px[3, h - 4], px[w - 4, h - 4]]
    bg = tuple(sum(c[k] for c in corners) // 4 for k in range(3))
    out = Image.new("RGB", (tw, th), bg)

    for idx in range(3):
        x0_m, x1_m = cuts_m[idx], cuts_m[idx + 1]
        rows = [y for y in range(mh) if sum(1 for x in range(x0_m, x1_m) if mp[x, y]) >= 2]
        if len(rows) < mh * 0.25:
            return png_bytes
        top_y = max(0, int(rows[0] / scale))
        bot_y = min(h, int(rows[-1] / scale) + 1)
        fig_h = max(20, bot_y - top_y)

        # Horizontal center from upper head/crown silhouette (immune to asymmetric profile hands/feet)
        head_band_end = rows[0] + max(4, int((rows[-1] - rows[0]) * 0.16))
        head_xs = [x for y in range(rows[0], min(mh, head_band_end)) for x in range(x0_m, x1_m) if mp[x, y]]
        all_xs = [x for y in rows for x in range(x0_m, x1_m) if mp[x, y]]
        if not all_xs:
            return png_bytes
        fg_left = max(cuts[idx], int(min(all_xs) / scale) - 6)
        fg_right = min(cuts[idx + 1], int(max(all_xs) / scale) + 7)
        cx_orig = ((min(head_xs) + max(head_xs)) * 0.5 / scale) if head_xs else ((fg_left + fg_right) * 0.5)

        crop = im.crop((fg_left, max(0, top_y - 6), fg_right, min(h, bot_y + 6)))
        s_factor = targ_h / fig_h
        # Only re-scale within reasonable bounds so severe cropping still gets caught by review
        s_factor = max(0.72, min(1.38, s_factor))
        nw = max(1, int(round(crop.width * s_factor)))
        nh = max(1, int(round(crop.height * s_factor)))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)

        cx_in_crop = (cx_orig - fg_left) * s_factor
        top_in_crop = (top_y - max(0, top_y - 6)) * s_factor
        dest_x = int(round(centers_x[idx] - cx_in_crop))
        dest_y = int(round(targ_top - top_in_crop))

        # Clamp strictly inside this view's panel [idx*pw + 8 .. (idx+1)*pw - 8] so views NEVER collide!
        panel_x0 = idx * pw + 8
        panel_x1 = (idx + 1) * pw - 8
        if nw <= panel_x1 - panel_x0:
            dest_x = max(panel_x0, min(panel_x1 - nw, dest_x))
        else:
            # Trim excess background/margin symmetrically if wider than panel
            trim = (nw - (panel_x1 - panel_x0)) // 2
            resized = resized.crop((trim, 0, trim + (panel_x1 - panel_x0), nh))
            dest_x = panel_x0

        out.paste(resized, (dest_x, dest_y))

    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
