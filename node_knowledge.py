"""Select short, versioned readings for each studio role. Full notes stay in the library."""

from anatomy_store import lessons

LESSONS = lessons()

# Shared drawing and direction readings. The skin steps have different deliverables.
SHEETS = {
    ("body", "clay"): (
        "anatomy.orientation",
        "skeleton.axial",
        "skeleton.pelvis",
        "skeleton.shoulder",
        "anime.design",
        "sculpture.mass",
    ),
    ("body", "skin"): (
        "anatomy.surface",
        "dimensional.style",
        "anime.color",
        "anime.mask",
        "expression.gaze",
    ),
    ("body", "muscle"): ("muscles.action", "muscles.trunk", "muscles.arm", "muscles.leg", "anime.color"),
    ("head", "shape"): (
        "skeleton.skull",
        "anatomy.face",
        "dimensional.projection",
        "anime.design",
        "sculpture.planes",
    ),
    ("head", "skin"): ("anatomy.surface", "dimensional.style", "anime.color", "texturing.skin"),
    ("head", "eyes"): ("expression.gaze", "anime.mask", "dimensional.projection"),
    ("head", "finish"): ("expression.limits", "expression.eyes", "anime.acting", "anime.ink"),
    ("body", "direct"): (
        "skeleton.pelvis",
        "muscles.trunk",
        "muscles.arm",
        "muscles.leg",
        "anime.design",
        "anime.color",
        "dimensional.identity",
    ),
    ("head", "direct"): (
        "skeleton.skull",
        "anatomy.face",
        "dimensional.identity",
        "anime.design",
        "anime.color",
        "expression.gaze",
        "expression.eyes",
    ),
}
EXPRESSION = (
    "expression.limits",
    "expression.coding",
    "expression.eyes",
    "expression.gaze",
    "expression.mouth",
    "muscles.face",
    "anime.acting",
)
# The blind reader sees generic structural facts only, with no target or style hints.
BLIND = {
    "head": ("skeleton.skull", "anatomy.face"),
    "body": ("anatomy.orientation", "skeleton.pelvis", "skeleton.joints"),
    "render": ("anatomy.surface",),
}
PLANNER = ("dimensional.definition", "anime.production", "expression.limits")
DIVERSITY = ("dimensional.identity", "dimensional.abstraction", "skeleton.skull")
KNEE_PIPELINE = {
    "建模": ("anatomy.fossa", "sculpture.locality"),
    "绑定": ("skeleton.motion", "sculpture.binding"),
    "变形": ("skeleton.load", "muscles.bijoint", "muscles.routing", "muscles.contact"),
    "修复": ("sculpture.feedback", "sculpture.locality", "muscles.routing"),
    "审核": ("anatomy.fossa", "skeleton.load", "texturing.visibility"),
}


def knee_sources():
    return {node: [key + "@" + LESSONS[key]["version"] for key in keys]
            for node, keys in KNEE_PIPELINE.items()}


SCULPT = (
    *KNEE_PIPELINE["建模"],
    "sculpture.mass",
    "sculpture.planes",
    "sculpture.relief",
    "dimensional.projection",
    "skeleton.axial",
    "muscles.trunk",
    "texturing.projection",
)
OVERALL = (
    "dimensional.identity",
    "anime.framing",
    "sculpture.mass",
    "texturing.pbr",
    "texturing.projection",
    "texturing.sampling",
    "texturing.skin",
)
REPAIR = ("sculpture.repair", "sculpture.feedback")
GLOBAL_REPAIR = ("sculpture.topology", "texturing.uv", "texturing.projection", "dimensional.identity")
REGIONAL = {
    "eyes": ("anatomy.face", "expression.gaze", "anime.mask", "texturing.projection"),
    "ears": ("skeleton.skull", "sculpture.relief", "sculpture.planes", "texturing.baking"),
    "nose": ("anatomy.face", "dimensional.abstraction", "sculpture.planes"),
    "mouth": ("muscles.face", "expression.mouth", "sculpture.relief"),
    "contour": ("skeleton.skull", "dimensional.identity", "sculpture.planes"),
    "hands": ("anatomy.hand", "muscles.arm", "skeleton.joints"),
    "feet": ("anatomy.foot", "skeleton.support", "muscles.leg"),
    "trunk": ("skeleton.axial", "skeleton.pelvis", "muscles.trunk", "muscles.shoulder", "sculpture.topology"),
}
MOTION = {
    "hip": ("skeleton.pelvis", "muscles.leg"),
    "thigh": ("muscles.leg", "muscles.action"),
    "patella": ("muscles.knee", "skeleton.joints"),
    "knee": ("muscles.knee", "muscles.leg", *KNEE_PIPELINE["审核"]),
    "calf": ("muscles.leg", "muscles.calf"),
    "achilles": ("muscles.calf", "anatomy.foot"),
    "ankle": ("anatomy.foot", "skeleton.joints", "muscles.calf"),
    "arch": ("anatomy.foot", "skeleton.support"),
    "toes": ("anatomy.foot", "skeleton.support"),
    "shoulder": ("skeleton.shoulder", "muscles.shoulder"),
    "underarm": ("muscles.shoulder", "muscles.trunk"),
    "elbow": ("skeleton.joints", "muscles.arm"),
    "wrist": ("muscles.arm", "anatomy.hand"),
    "fingers": ("anatomy.hand", "skeleton.joints"),
    "chain": ("skeleton.pelvis", "skeleton.support", "anime.timing"),
    "armChain": ("muscles.shoulder", "muscles.arm", "anime.timing"),
    "overall": ("skeleton.axial", "muscles.action", "anime.timing", "anime.framing"),
    "axilla": ("anime.cloth",),
}


def reading(keys):
    """Deduplicate shared concepts across failed regions, keeping the original order."""
    lines = []
    for key in dict.fromkeys(keys):
        row = LESSONS[key]
        lines.append(f"[study/{key}@{row['version']}] {row['name']} · {row['summary']}")
    return "\n".join(lines)


def sheet(target, stage, purpose):
    keys = EXPRESSION if stage == "expression" else SHEETS[target, stage]
    scope = (
        "应用于本步允许修改的内容，保持已锁定的特征。"
        if purpose == "draw"
        else ("只用本步可见证据复核，区分视角、光影和真实形变。")
    )
    if stage == "expression":
        scope += "保留固有眼型，按委托改变瞬时睁闭程度与视线，闭眼时尊重遮挡。"
    if stage == "muscle":
        scope += "顺着肌腹到肌腱的方向组织明暗，结合当前姿势与指定肌理量级，保持原剪影。"
    return f"\n【专业参考】{scope}阶段限制与角色规格优先。\n" + reading(keys)


def repair(regions, global_failure):
    keys = list(REPAIR)
    if global_failure:
        keys.extend(GLOBAL_REPAIR)
    for key in regions:
        keys.extend(REGIONAL[key])
    return reading(keys)


def motion(regions):
    return reading(key for region in regions for key in MOTION[region])


def library(pipelines, cards, motion_titles):
    """Index the planned uses for search. Only an archived prompt proves actual use."""
    uses = {key: [] for key in LESSONS}

    def index(label, keys):
        for key in keys:
            uses[key].append(label)

    for node, keys in KNEE_PIPELINE.items():
        index("膝关节 · " + node, keys)
    index("设定解析", PLANNER)
    for target, stages in pipelines.items():
        for stage in stages:
            index("画师与审图总监 · " + stage["name"], SHEETS[target, stage["id"]])
        title = "头部" if target == "head" else "全身"
        index("画师与审图总监 · " + title + "快速成稿", SHEETS[target, "direct"])
        index("盲审 · " + title + "形体", BLIND[target])
    index("画师与审图总监 · 神态变体", EXPRESSION)
    index("盲审 · 渲染", BLIND["render"])
    index("差异审查", DIVERSITY)
    index("三维造型师", SCULPT)
    index("整体造型审核", OVERALL)
    index("独立修模", REPAIR)
    index("独立修模 · 整体退回", GLOBAL_REPAIR)
    for region, card in cards.items():
        index(card["title"] + "专项审核与修模", REGIONAL[region])
    for region, title in motion_titles.items():
        index("动作审核 · " + title, MOTION[region])
    return [dict(row, nodes=uses[key]) for key, row in LESSONS.items()]
