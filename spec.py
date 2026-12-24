"""Character spec: style library, per-character traits, proportion profile and prompt blocks."""

import json
import random
import re
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LIB = json.loads((ROOT / "styles.json").read_text())
USER_STYLES = ROOT / "user_styles.json"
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
    raw = dict(raw or {})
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


def profile(spec: dict) -> dict:
    heads = float(spec["head_count"])
    male = spec["gender"] == "male"
    age = spec["age"]
    body = spec["traits"]["body_type"]
    comp = 1.10 if male else (1.20 if age <= 20 else 1.17 if age <= 26 else 1.14)
    if male:
        whr = {"slender": 0.84, "balanced": 0.80, "athletic": 0.76}.get(body, 0.80)
        shoulder = 2.25 if body == "athletic" else 2.12
    else:
        whr = {"slender": 0.66, "balanced": 0.68, "curvy": 0.56, "athletic": 0.66}.get(body, 0.66)
        shoulder = 1.68 + (0.06 if age > 26 else 0) + (0.06 if body == "athletic" else 0)
    return {
        "heads": heads,
        "bare_head_frac": round(comp / heads, 4),
        "head_gain_pct": round((comp - 1) * 100),
        "leg_ratio": round(0.33 + 0.03 * heads - (0.02 if male else 0), 3),
        "whr": whr,
        "head_to_shoulder": round(shoulder, 2),
    }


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
    traits = "、".join(label_of(k, spec["traits"][k]) for k in TRAIT_KEYS)
    edited = "（已微调）" if spec["style"].get("edited") else ""
    return f"{spec['style']['label']}{edited} · {sex} · {spec['age']} 岁 · {spec['head_count']} 头身 · {traits}"


def directive(spec: dict, target: str, render: bool = True) -> str:
    st = spec["style"]
    sex = "男性" if spec["gender"] == "male" else "女性"
    lines = [
        f"【角色规格】风格：{st['label']}（{st['summary']}）；{sex}，{spec['age']} 岁。",
        "【渲染】" + (st["render"] if render else LIB["common"]["clay_render"] + "（本阶段不使用风格渲染）。"),
        "【五官画法】" + st["face"],
        "【本角色五官】"
        + "；".join(trait_text(spec, k) for k in ("face_shape", "eye_shape", "aegyo", "brow", "nose", "lips"))
        + "。",
    ]
    if target == "body":
        p = profile(spec)
        lines += [
            "【身体画法】" + st["body"] + LIB["common"]["anatomy"],
            f"【体型】{trait_text(spec, 'body_type')}。",
            f"【比例】按 {spec['head_count']} 头身塑造身体；因为是无发光头，裸颅高度约占全身 {p['bare_head_frac'] * 100:.1f}%"
            f"（比严格 1/{spec['head_count']} 大约 {p['head_gain_pct']}%，戴上头发后正好是 {spec['head_count']} 头身）；"
            f"肩宽约为头宽的 {p['head_to_shoulder']:.2f} 倍；从髋关节到脚底的腿长约占全身 {p['leg_ratio'] * 100:.0f}%。",
            f"【肌理量级】{muscle_text(spec)}。",
        ]
    return "\n".join(lines)


def judge_checks(spec: dict) -> str:
    items = spec["style"].get("checks") or []
    return "；".join(f"{i + 1}) {c}" for i, c in enumerate(items))
