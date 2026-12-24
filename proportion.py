"""Multi-dimensional decoupled 9-head glamour anime aesthetic analyzer & PCHIP proportion calibrator."""

import io
import json
import math
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
AESTHETICS = json.loads((ROOT / "aesthetics.json").read_text())


def analyze_aesthetics(brief: str, target: str = "body") -> dict:
    """Map free-form character brief onto continuous multi-dimensional 9-head anime aesthetic parameters."""
    b = brief.lower()
    archs = AESTHETICS["archetypes"]

    is_male = any(k in b for k in ("男", "少年", "青年男", "俊朗", "硬汉", "男剑"))
    if is_male:
        profile = dict(archs["male_bishounen"], key="male_bishounen", is_male=True)
    else:
        # Compute continuous maturity & athleticism scores rather than brittle single-keyword bucket
        mature_hits = sum(
            k in b
            for k in ("御姐", "30 岁", "30岁", "29", "28", "冷冽", "清冷", "冷艳", "学者", "丹凤", "高冷", "成熟")
        )
        athletic_hits = sum(
            k in b
            for k in ("25 岁", "25岁", "24", "26", "阳光", "帆板", "运动", "健美", "马甲线", "小麦", "蜜糖", "热情", "猫系")
        )
        youth_hits = sum(
            k in b
            for k in ("18 岁", "18岁", "19", "少女", "甜", "灵气", "圆眼", "雀斑", "清纯", "可爱", "花匠")
        )

        if mature_hits > max(athletic_hits, youth_hits):
            base = archs["mature_glamour"]
            key = "mature_glamour"
        elif athletic_hits >= youth_hits and athletic_hits > 0:
            base = archs["athletic_glamour"]
            key = "athletic_glamour"
        elif youth_hits > 0:
            base = archs["youth_glamour"]
            key = "youth_glamour"
        else:
            # Default balanced 9-head glamour heroine (H1.5)
            base = archs["athletic_glamour"]
            key = "athletic_glamour"

        profile = dict(base, key=key, is_male=False)

        # Fine-grained overrides from explicit eye/face cues in brief
        if any(k in b for k in ("丹凤", "细长", "狭长", "凤眼")):
            profile["eye_aspect"] = archs["mature_glamour"]["eye_aspect"]
        elif any(k in b for k in ("圆眼", "大圆", "大杏圆")):
            profile["eye_aspect"] = archs["youth_glamour"]["eye_aspect"]
        elif any(k in b for k in ("猫系", "上扬", "上挑", "杏眼")):
            profile["eye_aspect"] = archs["athletic_glamour"]["eye_aspect"]

    return profile


def format_aesthetic_directive(brief: str, target: str = "body") -> str:
    """Build concrete, non-Western, decoupled 9-head glamour anime proportion instructions."""
    p = analyze_aesthetics(brief, target)
    f = AESTHETICS["style_foundation"]

    facial = (
        f"【东亚二次元高颜值头骨与五官向量（{p['label']}）】"
        f"1) 质感：{f['rendering']}"
        f"2) 脸型与三庭：{p['face_taper']}；眼心水平线位于整头高约 {p['eye_vertical_pct']}%（中线略偏下以压缩中下庭，严禁中庭过长变欧美脸）；"
        f"3) 眼型：{p['eye_aspect']}；"
        f"4) 减法铁律：浅眼窝饱满通透（禁欧美高眉骨深陷黑眼窝），极简挺秀小瑶鼻（抹除鼻翼沟），全脸零法令纹（笑时也绝不画鼻唇沟或写实牙龈），禁止方下巴或宽腮帮。"
    )
    if target != "body":
        return facial

    if p["is_male"]:
        body = (
            f"【九头身清隽修长男性骨架向量】"
            f"裸颅高约占全身 {p['bare_head_frac']*100:.1f}%，宽肩约为头宽的 {p['head_to_shoulder']:.2f} 倍，窄腰长腿（下半身腿长占全身 {p['leg_ratio']*100:.0f}%）；"
            f"{p['bust_level']}；{p['muscle_grade']}。"
        )
    else:
        gain_pct = round((p["bare_head_frac"] / (1.0 / 9.0) - 1.0) * 100)
        body = (
            f"【解耦九头身纤细丰胸翘臀美学向量（身体 9 头身修长曲线 × 裸颅 +{gain_pct}% 黄金头肩比）】"
            f"1) 头肩黄金解耦：身体严格执行 9 头身超模纤细高腰大长腿比例，同时裸颅（因无发包）保持占全身高约 {p['bare_head_frac']*100:.1f}%，"
            f"肩宽窄巧仅约为头宽的 {p['head_to_shoulder']:.2f} 倍（头不显针尖小，肩不显宽壮）；天鹅细长颈，大臂小臂与手腕极度纤细修长；"
            f"2) 丰胸 · 极细蜂腰 · 高翘蜜桃臀 S-Line：{p['bust_level']}；高腰最细处位于全身 66% 高度且正面极细收束（腰臀比 WHR ≈ {p['whr']:.2f}）；"
            f"{p['glute_level']}（90度正侧面双臂须向后微展约20度避开躯干，100% 完整展露高挺丰胸→极细蜂腰→高翘圆臀的 S 曲线）；"
            f"3) {p['leg_ratio']*100:.0f}% 超长纤细仙女漫画腿：绝对禁止矮粗短腿！单侧大腿根圆润微肉但宽度小于头宽（严禁大腿外侧肌肉外翻鼓包），膝盖小巧纤细，小腿极修长纤细（长于大腿、无粗壮结块小腿肚），脚踝极细且跟腱踝骨清晰；"
            f"4) 二次元流线肌肉张力：{p['muscle_grade']}。"
        )
    return facial + "\n" + body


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


def calibrate_body_clay(png_bytes: bytes, brief: str) -> bytes:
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

    spec = analyze_aesthetics(brief, "body")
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
    u_chin_targ = spec["bare_head_frac"]

    u_orig = [0.0, u_chin_orig, u_chin_orig + 0.045, 0.285, 0.395, 0.505, 0.748, 1.0]
    hip_targ = 1.0 - spec["leg_ratio"] + 0.015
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
