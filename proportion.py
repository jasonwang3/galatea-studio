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
    return {
        "size": [w, h],
        "views": views,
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
    top, bot = m["top"], m["bottom"]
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


def calibrate_body_clay(png_bytes: bytes, prof: dict) -> bytes:
    """
    Gently calibrate Stage 0 full-body white models onto the decoupled 9-head glamour curve:
    - Enforces long 60% slender leg-to-torso vertical distribution (fixing diffusion 7.2-head stocky prior)
    - Adjusts bare-head size smoothly around mid-neck to match the H1/H2 golden head-to-shoulder target
      without warping outstretched A-pose arms.
    Skips synthetic small test images automatically.
    """
    with Image.open(io.BytesIO(png_bytes)) as raw_im:
        w, h = raw_im.size
        if w < 900 or h < 600:
            return png_bytes
        im = raw_im.convert("RGB")

    px = im.load()
    corners = [px[6, 6], px[w - 7, 6], px[6, h - 7], px[w - 7, h - 7]]
    bg = tuple(sum(c[ch] for c in corners) // 4 for ch in range(3))

    # Measure front-view vertical bounds & neck constriction
    fg_rows = []
    for y in range(h):
        xs = [
            x
            for x in range(16, w // 3 - 16)
            if sum(abs(px[x, y][c] - bg[c]) for c in range(3)) > 26
        ]
        if xs:
            fg_rows.append((y, xs[0], xs[-1]))
    if len(fg_rows) < int(h * 0.55):
        return png_bytes

    top_y, bot_y = fg_rows[0][0], fg_rows[-1][0]
    orig_h = bot_y - top_y
    if orig_h < int(h * 0.60):
        return png_bytes

    # Locate true empty-background vertical valleys between the 3 views
    def find_valley(center_x: int) -> int:
        span = int(w * 0.09)
        best_x, best_e = center_x, float("inf")
        for x in range(center_x - span, center_x + span + 1, 2):
            e = sum(
                sum(abs(px[x, y][c] - bg[c]) for c in range(3))
                for y in range(0, h, 6)
                if sum(abs(px[x, y][c] - bg[c]) for c in range(3)) > 24
            )
            score = e + abs(x - center_x) * 0.2
            if score < best_e:
                best_e, best_x = score, x
        return best_x

    cut1 = find_valley(w // 3)
    cut2 = find_valley((2 * w) // 3)
    col_bounds = [(0, cut1), (cut1, cut2), (cut2, w)]

    # Locate head centers for all 3 views
    centers = []
    for x0, x1 in col_bounds:
        xs_all = []
        for y in range(top_y + 12, top_y + int(orig_h * 0.11)):
            xs = [
                x
                for x in range(x0 + 8, x1 - 8)
                if sum(abs(px[x, y][c] - bg[c]) for c in range(3)) > 26
            ]
            if xs:
                xs_all.append((xs[0] + xs[-1]) / 2.0)
        if not xs_all:
            return png_bytes
        centers.append(sum(xs_all) / len(xs_all))

    # Estimate neck narrowest row & chin fraction on front view
    cx0 = int(centers[0])
    neck_rows = []
    for y in range(top_y + int(orig_h * 0.095), top_y + int(orig_h * 0.20)):
        xs = [
            x
            for x in range(max(10, cx0 - 75), min(cut1 - 10, cx0 + 75))
            if sum(abs(px[x, y][c] - bg[c]) for c in range(3)) > 26
        ]
        if xs:
            neck_rows.append((y, xs[-1] - xs[0]))
    if not neck_rows:
        return png_bytes
    neck_y, _ = min(neck_rows, key=lambda t: t[1])
    chin_y = min(top_y + int(orig_h * 0.175), max(top_y + int(orig_h * 0.095), neck_y - 2))
    u_chin_orig = (chin_y - top_y) / orig_h
    u_chin_targ = prof["bare_head_frac"]

    u_orig = [0.0, u_chin_orig, u_chin_orig + 0.045, 0.285, 0.395, 0.505, 0.748, 1.0]
    hip_targ = 1.0 - prof["leg_ratio"] + 0.015
    u_targ = [
        0.0,
        u_chin_targ,
        u_chin_targ + 0.044,
        u_chin_targ + 0.124,
        u_chin_targ + 0.208,
        hip_targ,
        0.696,
        1.0,
    ]

    head_xy_scale = max(0.85, min(1.22, u_chin_targ / u_chin_orig))
    # Transition strictly inside the narrow neck BEFORE shoulders flare out; gx == 1.0 everywhere below neck!
    u_neck_end = u_chin_targ + 0.024
    targ_top = max(36, int(h * 0.045))
    targ_bot = min(h - 36, int(h * 0.955))
    targ_h = targ_bot - targ_top

    out = Image.new("RGB", (w, h), bg)
    out_px = out.load()

    def sample(sx, sy):
        if sx < 0 or sy < 0 or sx >= w - 1 or sy >= h - 1:
            return bg
        x0, y0 = int(sx), int(sy)
        fx, fy = sx - x0, sy - y0
        c00, c10, c01, c11 = (
            px[x0, y0],
            px[x0 + 1, y0],
            px[x0, y0 + 1],
            px[x0, y0 + 1],
        )
        return tuple(
            int(
                round(
                    c00[ch] * (1 - fx) * (1 - fy)
                    + c10[ch] * fx * (1 - fy)
                    + c01[ch] * (1 - fx) * fy
                    + c11[ch] * fx * fy
                )
            )
            for ch in range(3)
        )

    for y in range(h):
        u = (y - targ_top) / targ_h
        uo = _pchip(u_targ, u_orig, u)
        sy = top_y + uo * orig_h
        if u >= u_neck_end:
            # Zero horizontal shear from shoulders to toes — impossible to split wrists, fingers, or shoulders!
            for x in range(w):
                out_px[x, y] = sample(float(x), sy)
            continue
        if u <= u_chin_targ:
            gx = head_xy_scale
        else:
            t = (u - u_chin_targ) / (u_neck_end - u_chin_targ)
            s = t * t * (3 - 2 * t)
            gx = head_xy_scale * (1 - s) + 1.0 * s

        for (x_start, x_end), cx_k in zip(col_bounds, centers):
            for x in range(x_start, x_end):
                sx = cx_k + (x - cx_k) / gx
                if x_start <= sx < x_end:
                    out_px[x, y] = sample(sx, sy)

    buf = io.BytesIO()
    out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
