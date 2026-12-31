"""Limb assignments, evidence and arbitration for the motion artist."""

TITLES = {"hip": "髋部", "thigh": "大腿肌群", "patella": "髌骨与膝前", "knee": "膝窝",
          "calf": "小腿", "achilles": "跟腱", "ankle": "脚踝", "arch": "足弓", "toes": "脚趾",
          "shoulder": "肩膀", "underarm": "腋下人体", "elbow": "手肘", "wrist": "手腕", "fingers": "手指",
          "chain": "下肢联动", "armChain": "上肢联动", "overall": "全身总审", "axilla": "腋下衣缘"}
UPPER = ("shoulder", "underarm", "elbow", "wrist", "fingers")
ZONES = ("hip", "thigh", "patella", "knee", "calf", "achilles", "ankle", "arch", "toes")
FOCUS = {
    "shoulder": ("前斜、后斜", "只看肩峰、三角肌向上臂与胸背的衔接，排查抬臂时硬肩、塌陷、断阶。"),
    "underarm": ("前斜、后斜", "衣物已隐藏。检查腋前后壁及胸背到上臂的过渡、局部夹陷与硬折。只审人体，不评价衣物。"),
    "elbow": ("外侧、后斜", "检查肘后骨点、前侧肘窝及前臂转折，屈伸时有无夹扁或球状突出。"),
    "wrist": ("前斜、外侧", "只看前臂收束到腕部和手掌的连接，检查腕部过细、僵直或异常折角。"),
    "fingers": ("前斜、后斜", "逐侧检查拇指方向、五指根部连接、指间节奏和自然屈曲。区分透视遮挡与真实错位，指根与静态指长不能用卷曲修复。"),
    "armChain": ("正面、左前侧、右后斜、背面", "综合检查肩带、手肘、腕与手的传力和动作协调，双臂与身体是否穿插，区分透视遮挡。"),
    "hip": ("外侧、后斜", "只看髋部转折、臀腿衔接和裤口是否穿插或突起。"),
    "thigh": ("外侧、前斜", "检查大腿前后体块、靠膝处内外侧肌腹和裤口衔接，避免管状和断层。"),
    "patella": ("外侧、前斜", "查看膝前滑动轮廓、髌骨上下极和髌腱，排查硬凸圆盘、塌扁或断阶。"),
    "calf": ("外侧、后斜", "关注腓肠肌两头高低、小腿肚向膝后和跟腱的过渡，检查鼓包和压扁。"),
    "achilles": ("外侧、近后", "检查小腿到跟腱再到后跟的收窄与连接，避免漏斗尖折和僵硬直线。"),
    "ankle": ("外侧、前斜", "检查踝部弯折、踝骨体积及小腿到足背的过渡，排查尖角塌陷。"),
    "arch": ("内侧、内前斜", "检查足弓、后跟到前掌的承重轮廓，不根据局部图猜测地面位置。"),
    "toes": ("前斜、正面", "检查脚趾长短节奏、根部连接、交叉或重叠，不能仅因透视重叠判为穿插。"),
    "chain": ("正面、左侧、右后斜、背面", "综合检查髋膝踝对线、负重转移和两侧联动。不要把动作要求的左右差异判为缺陷。"),
    "overall": ("正面、左侧、右后斜、背面", "独立复核整个人体动作轮廓、重心、上下身配合与服装穿插，不推断不可见的局部。"),
}
LOCAL = {
    "shoulder": "增加抬臂时三角肌外上方支撑", "underarm": "柔化腋后皮肤凸起并向上内侧收束，不能改衣物",
    "elbow": "加强屈肘时鹰嘴周围的支撑", "wrist": "保留腕骨两侧的厚度和过渡",
    "fingers": "按各指长度及手腕动作增加指末两节自然弯曲，不改变指长和指根",
    "hip": "增加髋后软组织的宽缓支撑", "thigh": "增强大腿前后肌腹差异",
    "patella": "增强活动髌骨和下方髌腱的浮雕", "calf": "增加小腿后方两头肌腹的隆起",
    "achilles": "增加后跟上方的跟腱纵向起伏", "ankle": "增强内外踝错开的体积",
    "arch": "轻抬足弓上方，保持支撑底面", "toes": "仅在悬空时轻抬趾端，不能改趾长、趾根或支撑脚",
}
NEIGHBORS = {
    "hip": ["thigh"], "thigh": ["hip", "patella", "knee"],
    "patella": ["thigh", "knee", "calf"], "knee": ["thigh", "patella", "calf"],
    "calf": ["patella", "knee", "achilles", "ankle"], "achilles": ["calf", "ankle", "arch"],
    "ankle": ["calf", "achilles", "arch"], "arch": ["achilles", "ankle", "toes"], "toes": ["arch"],
    "shoulder": ["underarm", "elbow", "axilla"], "underarm": ["shoulder", "elbow", "axilla"],
    "elbow": ["shoulder", "underarm", "wrist"], "wrist": ["elbow", "fingers"],
    "fingers": ["wrist"], "axilla": ["shoulder", "underarm"],
}
STAGES = {"rest": "静态模型", "skin": "骨骼蒙皮", "physics": "软组织", "shape": "膝窝塑形",
          "brush": "局部雕刻", "fine": "肌腱细化", "stress": "应力调整", "final": "回放量化",
          "helper": "辅助关节权重", "material": "材料应力", "pose": "姿态空间校正"}


def diagnose(limb):
    """Find the first sustained increase in the sampled posterior turn.

    Pure skinning is measured separately. A sharp transient fully corrected by
    tissue must not trigger a repair on the bind mesh. This is evidence for
    routing a fold complaint, never a verdict on the aesthetic quality.
    """
    traces = []
    for side in ("L", "R"):
        rows = limb[side]["trace"]
        for frame in (22, 41, 62):
            samples = {v["stage"]: v["bend"] for v in rows if v["frame"] in (0, frame)}
            values = list(samples.values())
            # The midpoint must stay crossed after the initial rise. Ignore
            # noise below four degrees and peaks undone by a later solve.
            midpoint = (values[0] + values[-1]) / 2
            source = next((k for j, k in enumerate(samples) if j and
                           min(values[j:]) >= midpoint and min(values[j:]) - values[j-1] >= 4), None)
            traces.append(dict(side=side, frame=frame, source=source, bends=samples))
    return traces


def arbitrate(before, after, changed):
    """No local edit can spend an existing approval or harm a neighbouring pass."""
    protected = {"overall", "chain", "armChain"}
    for key in changed:
        protected.update(NEIGHBORS[key])
    veto = []
    for key, row in after.items():
        old = before[key]
        if (old["approved"] and not row["approved"]) or (
                key in protected and row["score"] < old["score"] - 3):
            veto.append(key)
    return veto


def panel_evidence(upper):
    """Summarize each side separately. The largest material-space change is
    a diagnostic cue only, not evidence that the visible defect is fixed."""
    if not upper.get("back"):
        return {}
    result = {}
    for side in ("L", "R"):
        rows = [r for r in upper["traces"] if r["frame"] == 41]
        phases = {r["stage"]: r[side] for r in rows}
        result[side] = {"hold": upper["back"][side], "frame41": phases}
    return result


def assignments(verdict, traces, label, brushes, panel=None):
    # Only the owning node can open a repair. Global judges can veto, never
    # authorize a broad change to the rest model, joint weights or motion.
    plan = {}
    for key, row in verdict.items():
        if row["approved"] or key not in NEIGHBORS:
            continue
        stage = "局部造型"
        allowed = dict(brushes[key])
        if key == "knee":
            sample = max((r for r in traces if r["frame"] == 41),
                         key=lambda r: r["bends"]["final"])
            source = sample["source"]
            stage = STAGES.get(source, "局部造型")
            if source == "brush":
                allowed = {"crease": "改变两侧斜向折线的强度与错位量"}
            elif source == "fine":
                allowed = {"groove": "减轻横沟，错开折点", "fan": "分散肌腱两侧的夹点"}
            elif source == "stress":
                allowed = {k: allowed[k] for k in ("compression", "slip")}
            elif source in ("skin", "physics", "final"):
                allowed = {}
        elif key == "hip":
            allowed["cuffEase"] = "减小裤口的局部褶皱和外翻，保持髋部体积"
        elif key == "toes" and label == "半蹲":
            allowed = {}  # Both soles are locked.
        elif key == "axilla":
            stage = "腋后衣片回收与斜向平滑"
            if panel:
                # Keep the independent body and garment permissions disjoint.
                allowed = {k: allowed[k] for k in ("backEase", "bias", "contour")}
        plan[key] = dict(stage=stage, allowed=allowed, neighbors=NEIGHBORS[key])
    return plan


def validate_plan(data, tasks):
    if not isinstance(data, dict) or set(data) != set(tasks):
        raise ValueError("工序分配不完整")
    for key, step in data.items():
        if (not isinstance(step, dict) or set(step) != {"reason", "edits"}
                or not isinstance(step["reason"], str) or not 0 < len(step["reason"].strip()) <= 250
                or not isinstance(step["edits"], dict)):
            raise ValueError("局部返修理由无效")
        for name, v in step["edits"].items():
            if name not in tasks[key]["allowed"] or type(v) not in (float, int) or not 0 < abs(v) <= 1:
                raise ValueError("跨部位或超限返修")
    return data
