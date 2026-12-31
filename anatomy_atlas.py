"""Studio form studies. The sheets illustrate style, never the target identity."""

import json

from anatomy_store import REGIONS, catalogue, retrieve
from bridge import ROOT

# Camera choices belong to the renderer, not the anatomy notes.
VIEWS = {
    "eyes": ["eyes", "正面、47°、对侧83°"],
    "ears": ["ears", "35°、87°、对侧115°"],
    "nose": ["lower", "正面、40°、90°"],
    "mouth": ["lower", "正面、40°、90°"],
    "contour": ["head", "正面、40°、90°"],
    "hands": ["hands", "正面、42°、对侧154°"],
    "feet": ["feet", "正面、45°、对侧87°"],
    "trunk": ["trunk", "正面、42°、背面"],
}
STUDIES = catalogue()
FILES = {entry["file"]: ROOT / "knowledge/studies" / entry["file"] for entry in STUDIES}
CARDS = retrieve(REGIONS)
ATLAS = {k: (row["title"], *VIEWS[k], row["structure"], row["ideal"]) for k, row in CARDS.items()}
SOURCES = {k: json.loads(row["sources"]) for k, row in CARDS.items()}
BODY = {"hands", "feet", "trunk"}
PANELS = ("body", "head", "eyes", "ears", "lower", "hands", "feet", "trunk")


FIELDS = {
    "draw": ("structure", "ideal"),
    "review": ("structure", "audit"),
    "blind": ("structure",),
    "sculpt": ("structure", "ideal", "repair"),
    "specialist": ("structure", "ideal", "audit"),
    "repair": ("audit", "repair"),
    "overall": ("audit",),
}


def study(keys, purpose="draw"):
    return "\n".join(
        f"[atlas/{key}@{row['digest'][:12]}] {row['title']} · "
        + " ".join(row[field] for field in FIELDS[purpose])
        for key, row in ((key, CARDS[key]) for key in keys)
    )


def reference(style):
    """Select only an exact style match from the bundled preset sheets."""
    presets = json.loads((ROOT / "presets.json").read_text())
    for item in presets:
        if item["style"] == style:
            root = ROOT / "preset_art" / item["id"]
            return item["name"], [root / "head/shape.png", root / "body/clay.png"]
    return "", []


EXTRA = {
    "nose": (
        {
            "鼻根与鼻背": "眉间至鼻背连续，无台阶。",
            "鼻尖投影": "侧面有清楚的尖端转折，不呈尖刺。",
            "鼻翼与鼻底": "鼻翼、鼻底及唇上方衔接自然。",
            "左右对称": "核对正面中线与斜侧缩短。",
            "风格还原": "与原设定鼻型、投影量一致。",
        },
        {"nose": "鼻部突出量", "ala": "鼻翼的局部起伏", "softness": "纵向平滑程度"},
    ),
    "mouth": (
        {
            "唇峰与唇弓": "上唇轮廓与原稿一致。",
            "下唇体积": "斜侧保留柔和体积。",
            "口角过渡": "口角贴合脸部，唇线没有延展成横沟。",
            "唇颏过渡": "唇下沟不出现多道波纹。",
            "神态与风格": "保留闭合度、笑意和位置。",
        },
        {"lip_pad":"局部雕刻唇峰及下唇体积","lip_cleft":"闭唇间隙的凹陷深度，过大会显硬","lips": "唇部浮雕深度", "lip_arc": "口角上扬弧度", "softness": "纵向平滑程度"},
    ),
    "contour": (
        {
            "颧体承托": "眶下到颧体明暗连续。",
            "颧弓走势": "斜侧颞部不过窄，耳前无深沟。",
            "下颌角": "耳下至颏部有转折，避免刀削。",
            "颏部投影": "侧面不后缩或异常前突。",
            "轮廓一致": "脸宽长比例及风格对照原稿。",
        },
        {"jaw": "下颌宽度", "cheek": "颧体前方饱满度", "chin": "下巴前伸量",
         "malar_smooth": "眼下至耳前局部平滑，增大缓和横向凹带，保留鼻唇与眼睑边界"},
    ),
    "hands": (
        {
            "指列": "结合多角度和计数确认五指，无遮挡时无并指。",
            "拇指与虎口": "掌侧起点自然，虎口可辨。",
            "掌指衔接": "分件搭接稳定，无明显悬空或断口。",
            "指节与指尖": "弯曲、渐细、长短层次协调。",
            "腕掌比例": "腕掌衔接与原稿匹配。以正面全身图对照双手拇指朝向大腿还是外侧。",
        },
        {
            "splay": "手指散开程度",
            "curl": "指尖向掌侧的弯曲量",
            "thenar": "拇指根部向掌内延伸量与大鱼际过渡范围，保留指尖位置",
            "thumb": "拇指根部体积",
            "thumb_reach": "拇指外展幅度",
            "palm_turn": "双手掌向绝对值，0.7 拇指向内靠近大腿，1 自动识别，1.3 向外",
        },
    ),
    "feet": (
        {
            "踝部衔接": "小腿至踝部收窄自然。",
            "足背与足弓": "足背曲线与内侧足弓可读。",
            "脚跟支撑": "脚跟与前掌落地合理。",
            "趾列": "两足大趾方向、长短和分件接合合理。",
            "比例与姿态": "足长、脚宽和站姿符合原稿。",
        },
        {"instep": "足背隆起", "toes": "脚趾前伸量", "arch": "内侧足弓收窄与足底抬升量"},
    ),
    "trunk": (
        {
            "颈肩与锁骨": "颈肩斜率、肩头体积与锁骨走势协调。",
            "胸廓与背部": "背部非平板，手臂接合连续。",
            "腹部肌理": "明暗与原稿量级一致，避免硬刻线。",
            "腰胯过渡": "腰胯无断层，衣物有覆盖。核查正背面裤片中线，区分上部竖缝与自然裤腿分叉。",
            "四肢体块": "结合全身图检查前臂、大腿、膝肘和小腿的过渡。",
        },
        {
            "chest": "胸廓厚度",
            "top_ease": "上衣围度，增加可缓解肩臂融合后的腋下穿透",
            "strap_mode": "上衣肩带绝对值，0.7 无肩带，1 自动识别，1.3 有肩带",
            "hem_back": "裤脚后缘局部余量，减小缓解向后外扩，不改变大腿厚度",
            "inner_thigh": "膝上大腿内缘间隙，减小可填补局部内凹，不改大腿外缘与腿厚",
            "waist": "腰宽",
            "shoulder": "肩臂融合后局部重拓扑和平滑范围，增大可柔化交界，过大会削平三角肌",
            "seam": "裤片布尔融合后中线重拓扑和平滑范围，增大可淡化硬缝，过大会抹平分叉",
            "clavicle": "锁骨浅脊起伏",
            "abdomen": "腹直肌局部起伏",
            "depth": "下肢厚度",
        },
    ),
}


def examples(regions, images, purpose):
    """Append role-specific evidence after the target, preserving its image numbers."""
    regions = tuple(regions)
    candidates = [r for r in STUDIES if any(k in r["regions"] for k in regions)]
    if purpose == "specialist":
        selected = [
            next(r for r in candidates if r["kind"] == kind) for kind in ("艺术解剖", "雕塑案例", "错误案例")
        ]
    elif purpose == "repair":
        selected = [r for r in candidates if r["kind"] == "错误案例"][:4]
    elif purpose == "sculpt":
        selected = [
            r
            for r in candidates
            if r["file"] in {"richer-8.png", "richer-93.png", "cma-1947.188.jpg", "cma-1974.91.jpg"}
        ]
    else:
        raise ValueError("图例用途无效")
    notes = [
        "以下是独立教学图例，严禁当作角色定稿或待审模型。仅学习体积和连接，不能照搬比例、风格、残损或错误。评分证据只能来自本次角色和模型。"
    ]
    for row in selected:
        images.append(FILES[row["file"]])
        notes.append(f"图{len(images)} [{row['kind']} · {row['file']}] {row['name']}。{row['caption']}")
    return "\n".join(notes)


def pitfalls(regions):
    return "\n".join(
        r["caption"] for r in STUDIES if r["kind"] == "错误案例" and set(regions).intersection(r["regions"])
    )
