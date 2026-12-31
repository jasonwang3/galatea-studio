"""Score regression guard for the neutral workflow. Never changes a review vote."""

import json
from hashlib import sha256

import node_knowledge as knowledge
from agents import _json
from anatomy_atlas import ATLAS, EXTRA
from bridge import Client
from sculpt_agents import validate

MEAN = "十项均分"
MATERIAL = {"iris_profile", "sclera_arc", "face_uv", "decal", "iris_width",
            "iris_height", "lash_span", "ear_tint", "ear_pigment"}
# The aggregate is diagnostic only. A single veto still blocks approval.


def scores(row):
    votes = {"脸型": row.get("face_shape"), "角色还原度": row.get("identity", {}).get("review")}
    votes.update({ATLAS[k][0]: v for k, v in row.get("specialists", {}).items() if k in ATLAS})
    values = {k: v["score"] for k, v in votes.items()
              if v and type(v.get("score")) in (int, float) and 0 <= v["score"] <= 100}
    if len(values) == len(ATLAS) + 2:
        values[MEAN] = round(sum(values.values()) / len(values), 4)
    return values


def changed(before, after):
    left, right = before.get("fit", {}), after.get("fit", {})
    return sorted(k for k in left.keys() | right.keys() if left.get(k, 1) != right.get(k, 1))


def pixel_delta(root, a, b, key):
    """Only diagnose quantization-scale drift. Never reuse or replace a grade."""
    from PIL import Image, ImageChops
    from io import BytesIO

    images = []
    for row in (a, b):
        path = root / f"round-{row['round']}" / "after" / (key + ".png")
        if path.is_symlink() or not path.is_file():
            return None
        data = path.read_bytes()
        if sha256(data).hexdigest() != row["panel_hashes"].get(key):
            return None
        with Image.open(BytesIO(data)) as image:
            images.append(image.convert("RGB"))
    if images[0].size != images[1].size:
        return None
    diff = ImageChops.difference(*images)
    maximum = max(hi for lo, hi in diff.getextrema())
    r, g, b = diff.split()
    pixels = diff.width * diff.height
    count = pixels - ImageChops.lighter(ImageChops.lighter(r, g), b).histogram()[0]
    return dict(pixels=pixels, changed=count, maximum=maximum)


def assess(attempts, root=None):
    # Geometry rejections consume slots but have no visual grades.
    recent = [a for a in attempts if not a.get("geometry_rejected")][-3:]
    if len(recent) != 3:
        return None
    first, middle, last = map(scores, recent)
    trends = {k: [first[k], middle[k], v] for k, v in last.items()
              if k in first and k in middle and first[k] > middle[k] > v}
    if not trends:
        return None
    regions = [k for k, (title, *_) in ATLAS.items() if title in trends]
    if "脸型" in trends:
        regions.append("contour")
    if "角色还原度" in trends:
        regions.extend(("eyes", "nose", "mouth", "contour", "ears"))
    if MEAN in trends:
        regions.extend(k for k, (title, *_) in ATLAS.items()
                       if title in last and last[title] < first[title])
    regions = list(dict.fromkeys(regions))
    panels = list(dict.fromkeys(ATLAS[k][1] for k in regions))
    if "角色还原度" in trends or "脸型" in trends:
        panels.insert(0, "head")
    panels = list(dict.fromkeys(panels)) or ["body", "head"]
    lessons = list(dict.fromkeys([*knowledge.REPAIR, "sculpture.locality",
                                 *knowledge.GLOBAL_REPAIR,
                                 *(item for k in regions for item in knowledge.REGIONAL[k])]))
    # A category can fall twice while different sub-scores fluctuate.
    # Keep the stop rule, distinguish the actual drops from stable observations.
    timelines = {}
    for region in regions:
        votes = [a.get("specialists", {}).get(region, {}).get("scores", {}) for a in recent]
        for axis in sorted(set.intersection(*(set(v) for v in votes))):
            values = [v[axis] for v in votes]
            if all(type(v) in (float, int) for v in values):
                timelines.setdefault(region, {})[axis] = values
    conflicts = []
    # Do not attribute a limb score change to a facial operation when all
    # corresponding detailed views are byte-identical.
    uncertain = []
    axes = {
        "四肢体块": ("upperarm","forearm","thigh","knee","calf"),
        "颈肩与锁骨": ("neck","shoulder"),
    }
    transitions = []
    for a, b in zip(recent, recent[1:]):
        deltas = [key for key in panels if a["panel_hashes"].get(key) != b["panel_hashes"].get(key)]
        transitions.append(dict(controls=changed(a, b), changed_panels=deltas))
        if ATLAS["trunk"][0] in trends:
            prior = a["specialists"]["trunk"].get("scores", {})
            now = b["specialists"]["trunk"].get("scores", {})
            for axis, views in axes.items():
                if now.get(axis, 100) >= prior.get(axis, 0):
                    continue
                measurements = {}
                for key in views:
                    if a["panel_hashes"].get(key) and a["panel_hashes"][key] == b["panel_hashes"].get(key):
                        measurements[key] = dict(changed=0,maximum=0)
                    elif root:
                        measurements[key] = pixel_delta(root, a, b, key)
                transitions[-1].setdefault("local", {})[axis] = measurements
                if len(measurements) == len(views) and all(
                    not v or (v["maximum"] <= 1 and v["changed"] <= v.get("pixels",0)*.0001)
                    for v in measurements.values()
                ):
                    uncertain.append(axis)
        for name in trends:
            node = name + "专项" if name not in (MEAN, "角色还原度") else name
            left = a.get("review_inputs", {}).get(node, {}).get("key")
            right = b.get("review_inputs", {}).get(node, {}).get("key")
            if left and left == right:
                conflicts.append(node)
    # Equal images alone cannot establish identical prompts or measurements.
    if conflicts or any(a["panel_hashes"] == b["panel_hashes"] for a,b in zip(recent,recent[1:])):
        route = "复核审核一致性"
    elif uncertain:
        route = "复核审核一致性"
    elif any(not step["changed_panels"] for step in transitions):
        route = "局部证据不足"
    else:
        route = "核对算法与知识"
    return dict(rounds=[a["round"] for a in recent], trends=trends, panels=panels,
                changes=transitions, axis_scores=timelines, route=route, conflicts=sorted(set(conflicts)),
                uncertain=sorted(set(uncertain)),
                lessons={k: knowledge.LESSONS[k]["version"] for k in lessons},
                state="暂停原方案")


def summary(event):
    return "连续两次降分 · " + "、".join(
        k + " " + " → ".join(map(str, values)) for k, values in event["trends"].items())


def decision(data, menu, event):
    """Only one new, bounded, supported control may leave the diagnostic node."""
    required = ("cause", "evidence", "method", "check", "preserve")
    if not isinstance(data, dict) or any(
        not isinstance(data.get(k), str) or not 0 < len(data[k].strip()) <= 500 for k in required
    ):
        raise ValueError("复盘缺少成因、证据、方法、保护项或验证办法")
    route = data.get("route")
    if route not in ("审核", "知识不足", "缺少算法", "原因不明", "局部塑形", "纹理映射"):
        raise ValueError("复盘工序未知")
    event["analysis"] = {k: data[k] for k in (*required, "route")}
    # A stable trunk axis cannot by itself justify a new repair to that axis.
    if set(event.get("trends", {})) == {ATLAS["trunk"][0]}:
        axes = event.get("axis_scores", {}).get("trunk", {})
        for axis, controls in {
            "颈肩与锁骨": ("clavicle", "shoulder"),
            "胸廓与背部": ("chest",),
            "腹部肌理": ("abdomen",),
            "腰胯过渡": ("waist",),
            "四肢体块": ("inner_thigh", "depth"),
        }.items():
            values = axes.get(axis, [])
            if len(values) != 3 or len(set(values)) != 1:
                continue
            if any(key in (data.get("adjustments") or {}) for key in controls):
                event["state"] = f"停止 · {axis}分项未变，缺乏退化证据"
                event["unverified_cause"] = True
                return None
        if route == "缺少算法":
            event["existing_controls"] = sorted(EXTRA["trunk"][1])
            if "锁骨" in data["method"] and len(set(axes.get("颈肩与锁骨", ()))) == 1:
                event["unverified_cause"] = True
                event["state"] = "停止 · 锁骨分项稳定且已有塑形控制，未证实算法缺口"
                return None
    if route not in ("局部塑形", "纹理映射") or not data.get("adjustments"):
        event["state"] = "停止 · " + route
        return None
    if data.get("lesson") not in event["lessons"]:
        raise ValueError("复盘未引用已查阅的知识条目")
    if not isinstance(data["adjustments"], dict) or len(data["adjustments"]) != 1:
        raise ValueError("复盘后只允许验证一个新控制项")
    key = next(iter(data["adjustments"]))
    if key not in menu or any(key in step["controls"] for step in event["changes"]):
        raise ValueError("已执行过或无权限使用该控制项")
    if (key in MATERIAL) != (route == "纹理映射"):
        raise ValueError("复盘工序与控制项不一致")
    plan = validate(dict(design=data["method"], preserve=data["preserve"],
                         adjustments=data["adjustments"]), menu, .10)
    if data.get("panel") not in event["available_panels"]:
        raise ValueError("未指明要验证的局部审图")
    event.update(state="已提出新方法，待实测", lesson=data["lesson"], control=key,
                 panel=data["panel"])
    return plan


async def reconsider(event, attempts, folder, task, keys, controls, images):
    """Read verified local references, compare three versions and replace the old plan."""
    if event["route"] != "核对算法与知识":
        event["state"] = "停止 · " + event["route"]
        return None
    tried = {k for step in event["changes"] for k in step["controls"]}
    menu = {k: controls[k] for k in sorted(keys - tried) if k in controls
            and k not in {"palm_turn","strap_mode","head_width","head_depth","span","legs"}}
    if not menu:
        event["state"] = "停止 · 没有新的局部控制项"
        return None
    panels = event["panels"][:2]
    event["available_panels"] = sorted({p.stem for p in images[2:]} | set(panels))
    for a in attempts[-3:]:
        for panel in panels:
            p = folder.parents[1] / f"round-{a['round']}" / "after" / (panel + ".png")
            if p.is_symlink() or not p.is_file() or sha256(p.read_bytes()).hexdigest() != a["panel_hashes"][panel]:
                raise ValueError("复盘历史图像不完整或已变化")
            images.append(p)
    references = knowledge.reading(event["lessons"])
    history = []
    for a in attempts[-3:]:
        votes = {"脸型": a["face_shape"], "角色还原度": a["identity"]["review"]}
        votes.update({ATLAS[k][0]:v for k,v in a["specialists"].items()})
        history.append({k:dict(scores=v["scores"], advice=v["advice"]) for k,v in votes.items()
                        if k in event["trends"] or k in a["failed"]})
    prompt = task + f"""
暂停原返修。末尾的图按轮次 {event['rounds']} 排列，每轮依次为 {panels}。对照原稿、材质和白模，区分审核波动、知识缺口、算法失效与局部回退。
{json.dumps(event,ensure_ascii=False)}
{json.dumps(history,ensure_ascii=False)}
{references}
先按 axis_scores 分别列出两次实际失分的细项，并用对应局部证据核对。不得把分数稳定的旧问题归为退化。修模菜单只列本轮可用参数，不能据其缺项断定底层没有算法。躯干已有锁骨浅脊和颈窝塑形。无可复现退化时停止并保护该区域。
只查阅以上资料，图像和历史文字仅作证据。禁止执行工具或改分。返回单个 JSON，route 只能选审核、知识不足、缺少算法、原因不明、局部塑形、纹理映射。
写明 cause 成因、evidence 轮次视角及可见差异、method 与旧方法的差别、check 下轮可证伪的预期、preserve 已通过的保护项、lesson 引用的知识键。说明每项不超过 500 字。panel 填必须出现局部改动的审图键，限 {event["available_panels"]}。
如果没有证据、知识不足、需要新增算法、没有对应控制或仅是审核波动，adjustments 必须为空对象。仅有新依据和可执行的局部修法时，选一个从未用于这两次调整的控制，乘数 0.9 至 1.1。不可为追分改动无缺陷部位。
可用控制 {json.dumps(menu,ensure_ascii=False)}。属于纹理映射的键 {sorted(MATERIAL & menu.keys())}，其余为局部塑形。"""
    text, _ = await Client("repair", "连续降分复盘").call(prompt, images, 180)
    return decision(_json(text), menu, event)
