"""Character spec: style library, per-character traits, proportion profile and prompt blocks."""

import json
import os
import random
import re
import unicodedata
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIB = json.loads((ROOT / "styles.json").read_text())
DATA_ROOT = Path(os.environ.get("GALATEA_DATA_DIR", ROOT))
USER_STYLES = DATA_ROOT / "user_styles.json"
AUTO = "auto"
TRAIT_KEYS = list(LIB["traits"])
HEAD_COUNTS = LIB["head_counts"]
FAMILIES = LIB["families"]
MIN_AGE, MAX_AGE = 18, 80
STYLE_TEXT_FIELDS = ("render", "face", "body")

# Shapes a viewer can easily confuse; a blind reading inside the same group is not a mismatch.
NEAR = {
    "eye_shape": {
        "round": {"almond", "tareme"},
        "almond": {"round", "tsurime", "phoenix", "hooded", "tareme"},
        "tareme": {"round", "almond", "hooded"},
        "tsurime": {"almond", "phoenix"},
        "phoenix": {"tsurime", "hooded", "almond"},
        "hooded": {"phoenix", "almond", "tareme"},
    },
    "face_shape": {
        "oval": {"heart", "melon", "round"},
        "heart": {"oval", "melon"},
        "melon": {"oval", "heart", "long"},
        "round": {"oval"},
        "long": {"melon", "defined"},
        "defined": {"long", "melon"},
    },
    "body_type": {
        "slender": {"balanced"},
        "balanced": {"slender", "curvy", "athletic"},
        "curvy": {"balanced"},
        "athletic": {"balanced"},
    },
}

KEYWORDS = {
    "eye_shape": [
        ("垂眼", "tareme"), ("下垂眼", "tareme"), ("吊梢", "tsurime"), ("猫系", "tsurime"),
        ("上扬", "tsurime"), ("上挑眼", "tsurime"), ("丹凤", "phoenix"), ("凤眼", "phoenix"),
        ("内双", "hooded"), ("半压睑", "hooded"), ("圆眼", "round"), ("杏眼", "almond"),
    ],
    "face_shape": [
        ("鹅蛋", "oval"), ("心形", "heart"), ("瓜子", "melon"), ("娃娃脸", "round"),
        ("圆脸", "round"), ("长脸", "long"), ("修长脸", "long"), ("下颌", "defined"),
    ],
    "brow": [
        ("一字眉", "flat"), ("平眉", "flat"), ("平直眉", "flat"), ("剑眉", "sword"),
        ("挑眉", "raised"), ("弯眉", "arched"), ("短眉", "short"), ("淡眉", "short"),
    ],
    "nose": [("翘鼻", "button"), ("高鼻梁", "high"), ("高挺", "high"), ("挺直", "straight")],
    "lips": [
        ("樱桃", "cherry"), ("樱唇", "cherry"), ("唇峰", "mlip"), ("嘟唇", "pouty"),
        ("薄唇", "thin"), ("宽嘴", "wide"),
    ],
    "aegyo": [("明显卧蚕", "strong"), ("卧蚕", "light")],
    "body_type": [
        ("健美", "athletic"), ("马甲线", "athletic"), ("运动", "athletic"), ("丰满", "curvy"),
        ("翘臀", "curvy"), ("纤细", "slender"), ("骨感", "slender"), ("匀称", "balanced"),
    ],
}


# ---------- style library ----------


def user_styles() -> dict:
    try:
        data = json.loads(USER_STYLES.read_text())
    except (FileNotFoundError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, dict)}


def all_styles() -> dict:
    merged = {k: dict(v, custom=False) for k, v in LIB["styles"].items()}
    merged.update({k: dict(v, custom=True) for k, v in user_styles().items()})
    return merged


_RENDER_CUES = {
    "figure_25d": r"2\.5\s*d|手办(?:感|风|柔光|渲染|质感)?|柔光模型|soft\s*3d|figurine",
    "jp_anime": r"日(?:系|式|本)\s*(?:动漫|动画|二次元|卡通|赛璐璐|画风|风格)|日漫|三渲二|赛璐璐|\banime\b|cel[- ]?shad(?:ed|ing)",
    "kr_semireal": r"韩(?:系|式|国)\s*(?:游戏|次世代|画风|风格|半写实)|半写实|semi[- ]?real(?:istic)?",
    "cn_toon3d": r"国风(?:二游|卡通|渲染|二次元|手游|仙侠)?|中式(?:二游|卡通|二次元)|国产(?:二游|手游|二次元)|chinese\s+(?:gacha|toon)",
}


def prompt_defaults(brief):
    """Local preview and initial job resolution use identical, explicit cues."""
    text=unicodedata.normalize("NFKC",brief or "").lower()
    choices={k:re.escape(unicodedata.normalize("NFKC",s["label"]).lower())
             for k,s in user_styles().items() if s.get("label")}
    style=LIB["default_style"]
    heads="9"
    named_heads=False
    cue=""
    for clause in re.split(r"[，,。；;！!\n、]|改为|改用|换成|而是|但要|只要",text):
        positive=re.split(r"不要|不用|去掉|排除|避免|拒绝|不采用|不是|而非|非(?=日系|韩系|国风|半写实|手办)|\b(?:no|without|avoid|not)\b",clause)[0]
        hits=[]
        for rules,priority in ((choices,3),(_RENDER_CUES,1)):
            for key,pattern in rules.items():
                for match in re.finditer(pattern,positive):
                    # A named rendering family outranks a generic shading technique.
                    family=bool(re.match(r"国风|国产|中式|中国|韩|日",match.group()))
                    hits.append((priority+family,len(match.group()),match.start(),key,match.group()))
        if hits:
            *_,style,cue=max(hits)
        ratio=re.search(r"(?<![\d.])(7\.5|8\.5|8|9|七点五|八点五|八|九)\s*(?:头身|heads?\s+tall)",positive)
        if ratio:
            named_heads=True
            value=ratio.group(1)
            heads={"七点五":"7.5","八点五":"8.5","八":"8","九":"9"}.get(value,value)
    return dict(style=style,head_count=heads,cue=cue,named_heads=named_heads)


def resolve_choices(raw,brief):
    values=dict(raw or {})
    if all(values.get(k) and values[k]!=AUTO for k in ("style","head_count")):
        return values
    hints=prompt_defaults(brief)
    for key in ("style","head_count"):
        if not values.get(key) or values[key]==AUTO:
            values[key]=hints[key]
    return values


def get_style(style_id: str) -> dict:
    styles = all_styles()
    if style_id not in styles:
        raise ValueError(f"未知风格：{style_id}")
    return styles[style_id]


def _clean_checks(raw) -> list:
    items = raw.splitlines() if isinstance(raw, str) else list(raw or [])
    return [str(x).strip()[:120] for x in items if str(x).strip()][:8]


def style_snapshot(style_id: str, override: dict | None = None) -> dict:
    """Freeze the style text used by one run, merged with the user's per-run prompt edits."""
    base = get_style(style_id)
    snap = {
        "id": style_id,
        "label": base["label"],
        "family": base.get("family", "soft3d"),
        "summary": base.get("summary", ""),
        **{k: base.get(k, "") for k in STYLE_TEXT_FIELDS},
        "checks": _clean_checks(base.get("checks")),
        "trait_bias": base.get("trait_bias", {}),
        "edited": False,
    }
    for k in STYLE_TEXT_FIELDS:
        val = (override or {}).get(k)
        if isinstance(val, str) and val.strip() and val.strip() != snap[k]:
            if len(val) > 900:
                raise ValueError("单段风格提示词不能超过 900 字")
            snap[k] = val.strip()
            snap["edited"] = True
    if override and "checks" in override:
        checks = _clean_checks(override["checks"])
        if checks != snap["checks"]:
            snap["checks"] = checks
            snap["edited"] = True
    return snap


def save_user_style(data: dict) -> str:
    label = str(data.get("label", "")).strip()[:24]
    if not label:
        raise ValueError("请填写风格名称")
    family = data.get("family") if data.get("family") in FAMILIES else "soft3d"
    entry = {
        "label": label,
        "family": family,
        "summary": str(data.get("summary", "")).strip()[:80],
        **{k: str(data.get(k, "")).strip()[:900] for k in STYLE_TEXT_FIELDS},
        "checks": _clean_checks(data.get("checks")),
    }
    if not all(entry[k] for k in STYLE_TEXT_FIELDS):
        raise ValueError("渲染、五官与身体三段提示词都需要填写")
    base = LIB["styles"].get(data.get("base") or "")
    if base and base.get("trait_bias"):
        entry["trait_bias"] = base["trait_bias"]
    styles = user_styles()
    sid = data.get("id") or ""
    if sid not in styles:
        sid = "u-" + uuid.uuid4().hex[:8]
    elif styles[sid].get("trait_bias") and "trait_bias" not in entry:
        entry["trait_bias"] = styles[sid]["trait_bias"]
    styles[sid] = entry
    tmp = USER_STYLES.with_suffix(".tmp")
    tmp.write_text(json.dumps(styles, ensure_ascii=False, indent=2))
    tmp.replace(USER_STYLES)
    return sid


def delete_user_style(style_id: str):
    styles = user_styles()
    if style_id not in styles:
        raise ValueError("只能删除自定义风格")
    styles.pop(style_id)
    tmp = USER_STYLES.with_suffix(".tmp")
    tmp.write_text(json.dumps(styles, ensure_ascii=False, indent=2))
    tmp.replace(USER_STYLES)


# ---------- traits ----------


def trait_options(key: str, gender: str) -> list:
    opts = LIB["traits"][key]["options"]
    out = []
    for oid, o in opts.items():
        if gender == "male" and (o.get("female_only") or (key == "body_type" and "male" not in o)):
            continue
        out.append(oid)
    return out


def _clamp_age(age):
    if age is None:
        return None
    return max(MIN_AGE, min(MAX_AGE, int(age)))


def guess(brief: str) -> dict:
    """Cheap keyword fallback used before (or instead of) the LLM spec parser."""
    b = brief or ""
    female = any(k in b for k in ("女", "她", "少女", "御姐"))
    male = any(k in b for k in ("男性", "男子", "少年", "青年男", "男剑", "美少年", "硬汉", "他是"))
    m = re.search(r"(\d{1,2})\s*岁", b)
    traits = {}
    for key, pairs in KEYWORDS.items():
        for word, oid in pairs:
            if word in b:
                traits[key] = oid
                break
    return {
        "gender": "male" if male and not female else ("female" if female else None),
        "age": _clamp_age(int(m.group(1))) if m else None,
        "traits": traits,
    }


def _weights(key, options, style, age, avoid_counts):
    bias = set((style.get("trait_bias") or {}).get(key, []))
    out = []
    for oid in options:
        w = 3.0 if oid in bias else 1.0
        if key == "face_shape" and age is not None:
            if age <= 20 and oid in ("round", "oval", "heart"):
                w *= 2
            if age <= 20 and oid == "defined":
                w *= 0.3
            if age >= 27 and oid in ("melon", "long", "defined"):
                w *= 2
            if age >= 27 and oid == "round":
                w *= 0.3
        w /= 1 + 2 * avoid_counts.get(oid, 0)
        out.append(w)
    return out


def resolve_traits(requested: dict, gender: str, age, style: dict, seed: int, avoid=()) -> dict:
    """Fill every 'auto' trait by a seeded weighted draw that avoids repeating peers' choices."""
    rng = random.Random(seed)
    resolved = {}
    for key in TRAIT_KEYS:
        options = trait_options(key, gender)
        want = requested.get(key, AUTO)
        if want in options:
            resolved[key] = want
            continue
        counts = {}
        for peer in avoid:
            v = (peer or {}).get(key)
            if v:
                counts[v] = counts.get(v, 0) + 1
        # Only draw among the least-used options, so peers never repeat while unused options remain
        least = min(counts.get(o, 0) for o in options)
        pool = [o for o in options if counts.get(o, 0) == least]
        resolved[key] = rng.choices(pool, _weights(key, pool, style, age, counts))[0]
    return resolved


def build(raw: dict | None, brief: str, seed: int, avoid=()) -> dict:
    """Validate the user's request and resolve it into a complete, frozen character spec."""
    requested_heads=(raw or {}).get("head_count")
    literal=bool(requested_heads and requested_heads!=AUTO or prompt_defaults(brief)["named_heads"])
    raw = resolve_choices(raw,brief)
    style_id = raw.get("style") or LIB["default_style"]
    style = style_snapshot(style_id, raw.get("style_prompt"))
    gender = raw.get("gender") or AUTO
    if gender not in (AUTO, "female", "male"):
        raise ValueError("性别只能是 female、male 或 auto")
    age = raw.get("age")
    if age not in (None, "", AUTO):
        try:
            age = int(age)
        except (TypeError, ValueError) as exc:
            raise ValueError("年龄需要是数字") from exc
        if not MIN_AGE <= age <= MAX_AGE:
            raise ValueError(f"年龄范围为 {MIN_AGE}~{MAX_AGE} 岁")
    else:
        age = None
    heads = str(raw.get("head_count") or "9")
    if heads not in HEAD_COUNTS:
        raise ValueError("头身比只能是 " + " / ".join(HEAD_COUNTS))
    requested = {}
    for key, val in (raw.get("traits") or {}).items():
        if key not in LIB["traits"]:
            raise ValueError(f"未知特征：{key}")
        if val != AUTO and val not in LIB["traits"][key]["options"]:
            raise ValueError(f"{LIB['traits'][key]['label']} 不支持「{val}」")
        requested[key] = val

    hint = guess(brief)
    final_gender = gender if gender != AUTO else (hint["gender"] or "female")
    final_age = age if age is not None else (hint["age"] or 22)
    seeded = {k: v for k, v in hint["traits"].items() if requested.get(k, AUTO) == AUTO}
    resolved = resolve_traits(
        {**seeded, **{k: v for k, v in requested.items() if v != AUTO}},
        final_gender,
        final_age,
        style,
        seed,
        avoid,
    )
    return {
        "style": style,
        "gender": final_gender,
        "age": final_age,
        "head_count": heads,
        "head_unit": "crown" if literal else "studio",
        "requested": {"gender": gender, "age": age, "traits": requested},
        "traits": resolved,
        "seed": seed,
        "parsed": False,
    }


def merge_parsed(spec: dict, parsed: dict, avoid=()) -> dict:
    """Apply the spec parser's reading of the brief to fields the user left on auto."""
    req = spec["requested"]
    out = dict(spec, traits=dict(spec["traits"]))
    if req["gender"] == AUTO and parsed.get("gender") in ("female", "male"):
        out["gender"] = parsed["gender"]
    if req["age"] is None and isinstance(parsed.get("age"), int):
        out["age"] = _clamp_age(parsed["age"])
    explicit = {k: v for k, v in req["traits"].items() if v != AUTO}
    for key, val in (parsed.get("traits") or {}).items():
        if key in LIB["traits"] and key not in explicit and val in LIB["traits"][key]["options"]:
            explicit[key] = val
    keep = {k: v for k, v in out["traits"].items() if v in trait_options(k, out["gender"])}
    out["traits"] = resolve_traits(
        {**keep, **explicit}, out["gender"], out["age"], out["style"], spec["seed"], avoid
    )
    out["parsed"] = True
    return out


def needs_parser(spec: dict) -> bool:
    req = spec["requested"]
    traits = req.get("traits", {})
    return (
        req.get("gender") == AUTO
        or req.get("age") is None
        or any(traits.get(k, AUTO) == AUTO for k in TRAIT_KEYS)
    )


# ---------- proportion profile & prompt text ----------

HIP_LANDMARK = "正面左右髋关节中心的平均高度"
HIP_TOLERANCE_PCT = 7


def profile(spec: dict) -> dict:
    heads = float(spec["head_count"])
    male = spec["gender"] == "male"
    age = spec["age"]
    body = spec["traits"]["body_type"]
    # Named head counts measure two lengths on the same unadorned figure.
    # Preserve older silhouettes and the automatic studio proportion preset.
    literal=spec.get("head_unit")=="crown"
    comp = 1. if literal else 1.10 if male else (1.20 if age <= 20 else 1.17 if age <= 26 else 1.14)
    if male:
        whr = {"slender": 0.84, "balanced": 0.80, "athletic": 0.76}.get(body, 0.80)
        shoulder = 2.25 if body == "athletic" else 2.12
    else:
        whr = {"slender": 0.66, "balanced": 0.68, "curvy": 0.56, "athletic": 0.66}.get(body, 0.66)
        shoulder = 1.68 + (0.06 if age > 26 else 0) + (0.06 if body == "athletic" else 0)
    return {
        "heads": heads,
        "head_unit": "crown" if literal else "studio",
        "bare_head_frac": round(comp / heads, 4),
        "head_gain_pct": round((comp - 1) * 100),
        "leg_ratio": round(0.33 + 0.03 * heads - (0.02 if male else 0), 3),
        "whr": whr,
        "head_to_shoulder": round(shoulder, 2),
    }


def hip_target_pct(prof: dict) -> float:
    """Height on the front-view grid, measured down from the crown."""
    return round((1 - prof["leg_ratio"]) * 100, 1)


def trait_text(spec: dict, key: str) -> str:
    opt = LIB["traits"][key]["options"][spec["traits"][key]]
    if key == "body_type":
        return opt["male"] if spec["gender"] == "male" else opt["female"]
    return opt["prompt"]


def muscle_text(spec: dict) -> str:
    opt = LIB["traits"]["body_type"]["options"][spec["traits"]["body_type"]]
    return opt.get("muscle_male", opt["muscle"]) if spec["gender"] == "male" else opt["muscle"]


def label_of(key: str, oid: str) -> str:
    return LIB["traits"][key]["options"].get(oid, {}).get("label", oid)


def summary(spec: dict) -> str:
    sex = "男" if spec["gender"] == "male" else "女"
    traits = "、".join(label_of(k, spec["traits"][k]) for k in TRAIT_KEYS if k in spec["traits"])
    edited = "（已微调）" if spec["style"].get("edited") else ""
    return f"{spec['style']['label']}{edited} · {sex} · {spec['age']} 岁 · {spec['head_count']} 头身 · {traits}"


_MUSCLE_DETAIL = re.compile(
    r"肌肉|肌理量级|马甲线|腹肌|胸肌|三角肌|腹外斜肌|腹部(?:浅沟|中线)|肋弓|锁骨窝"
)


def before_muscle(text: str) -> str:
    """Keep unrelated clauses in mixed style instructions and reviewer feedback."""
    if not _MUSCLE_DETAIL.search(text):
        return text
    parts = re.split(r"[，,。；;！!\n]+", text)
    return "，".join(
        part.strip() for part in parts
        if part.strip() and not _MUSCLE_DETAIL.search(part)
    )


# Once the character has a resolved skeleton and features, the preset supplies
# the paint treatment. Its casting suggestions still participate in selection.
_SURFACE = {
    "jp_anime": dict(
        summary="日系动画的分阶硬边明暗与干净描线",
        face="沿本人眼裂绘制上下睫毛，上睫毛线粗而深，外侧加重，下睫毛稀少。虹膜约占眼裂高度的八成。"
             "鼻部以点或一道短阴影概括，侧面鼻梁与鼻尖按原有轮廓。唇线简练，颊部可带淡斜线红晕。"),
    "figure_25d": dict(
        face="手办的细腻柔光。眼窝以柔和反光表现，鼻部简化为鼻尖高光与淡淡的鼻梁影。"
             "脸颊光洁，没有法令纹，保留原有颧颌转面和颏底轮廓。",
        body="按本人的肩颈和四肢比例铺柔光，表面以柔和的渐变和反光表现体积。"),
    "cn_toon3d": dict(
        face="虹膜保留多层渐变和形状固定的图形化高光。沿眼睑和眉形描细线。"
             "鼻部以侧面一道阴影或鼻尖小高光概括，唇线干净。",
        body="沿既定比例与体块铺色，肌肉以平面化的明暗转折表现。"),
    "kr_semireal": dict(
        summary="接近真人的美化五官、细腻透光与水光肌",
        face="按本人眼睑结构表现眼周层次，眉毛沿眉弓逐根生长。鼻梁与鼻头有水光高光，"
             "唇色内深外浅，唇峰、额头和下颌随原有骨面转折。",
        body="锁骨、肩胛、膝盖的转面按真实解剖柔化，皮肤表面保留细微的体积起伏。"),
}


def applied_style(spec, target):
    """Project untouched built-in fields only. Keep custom text and every check."""
    frozen=spec["style"]
    key=frozen.get("id")
    defaults=LIB["styles"].get(key,{})
    changes={k:v for k,v in _SURFACE.get(key,{}).items()
             if frozen.get(k) and frozen[k]==defaults.get(k) and (k!="body" or target=="body")}
    return dict(frozen,**changes),sorted(changes)


def directive(spec: dict, target: str, render: bool = True, *, muscle: bool = True) -> str:
    st = spec["style"]
    if render:
        st,applied=applied_style(spec,target)
    sex = "男性" if spec["gender"] == "male" else "女性"
    face_keys = ["face_shape", "eye_shape", "aegyo", "nose", "lips"]
    if render:
        face_keys.append("brow")
    lines = [
        f"【角色规格】{sex}，{spec['age']} 岁。风格：{st['label']}" + (f"（{st['summary']}）" if render else ""),
        "【渲染】" + (st["render"] if render else LIB["common"]["clay_render"] + "（本阶段不使用风格渲染）。"),
    ]
    if render:
        lines.append("【五官画法】" + st["face"])
        if applied:
            lines.append("【形体与画法】按本人的骨相、五官、年龄与比例确定三视角形体。已有白模时继承其轮廓和标志点。"
                         "风格规定材质、线色和明暗，鼻部的简化画法不改变鼻梁高度和侧面投影。")
    if "bone" in spec["traits"]:
        lines.append("【骨相】" + trait_text(spec, "bone") + "。三个视角保持同一骨架。")
    lines.append("【本角色五官】" + "；".join(trait_text(spec, k) for k in face_keys) + "。")
    if target == "body":
        p = profile(spec)
        if render:
            body = st["body"] + LIB["common"]["anatomy"] if muscle else before_muscle(st["body"])
            if body:
                lines.append("【身体画法】" + body)
        lines += [
            f"【体型】{trait_text(spec, 'body_type')}。",
            (f"【比例】从裸颅顶到颏底量一个头高，头顶到脚底为 {spec['head_count']} 个头高。"
             if p["head_unit"]=="crown" else "【比例】沿用原有风格化头身比例。")
            + f"裸颅高度约占全身 {p['bare_head_frac'] * 100:.1f}%。"
            f"肩宽约为头宽的 {p['head_to_shoulder']:.2f} 倍；腿长从{HIP_LANDMARK}量到脚底，约占全身 {p['leg_ratio'] * 100:.1f}%。"
            f"以头顶为 0%、脚底为 100%，髋关节中心位于 {hip_target_pct(p):.1f}% 处，向下偏差超过 {HIP_TOLERANCE_PCT} 个百分点才判腿短。",
        ]
        if render and muscle:
            lines.append(f"【肌理量级】{muscle_text(spec)}。")
    return "\n".join(lines)


def judge_checks(spec: dict, *, muscle: bool = True) -> str:
    items = spec["style"].get("checks") or []
    if not muscle:
        items = list(filter(None, map(before_muscle, items)))
    return "；".join(f"{i + 1}) {c}" for i, c in enumerate(items))
