"""Evidence ledger and independent adjudication. Original vetoes are immutable."""

import json
import re
from hashlib import sha256

import numpy as np

from agents import _json
from anatomy_atlas import ATLAS
from bridge import Client
from mesh_audit import sections
from static_reflection import pixel_delta

# Stable region and symptom tags survive paraphrases and round changes.
REGIONS = {
    "eyes": "眼|睑|眶|眦|虹膜|瞳|睫|眉",
    "ears": "耳(?!前延伸|前可见|前有|前区域)",
    "mouth": "唇|嘴|口周|笑",
    "nose": "鼻",
    "hands": "手|掌(?!骨下)|(?<!脚)指|腕",
    "feet": "足(?!够|感|以|。|，|$)|脚|趾|踝|前掌",
    "trunk": "躯干|裤|腿|膝|腘窝|胫骨|髌骨|腓肠肌|臂|肘|肩|颈|锁骨|腰|胸|胯|裆|背部",
    "contour": "颧|颊|额|颞|下巴|颌|颏|脸型",
}
KINDS = {
    "眶下转折": "眼下|眼睛?下方|睑下|横沟|横向[浅凹沟带]|下睑至",
    "虹膜": "虹膜|瞳",
    "拇指": "拇指",
    "趾根": "趾|前掌",
    "腿间距": "腿缝|腿根|腿间|裆",
    "耳根": "耳根|耳后",
    "唇形": "唇|嘴",
    "鼻翼": "鼻翼",
}
EXTRA = {
    "trunk": {"gap", "legs", "span"},
    "contour": {"head_width", "head_depth"},
    "eyes": {"face_uv", "decal", "softness", "malar_smooth"},
}


def classify(text):
    clean = (
        text.replace("前掌", "足底")
        .replace("裤脚", "裤边")
        .replace("耳前", "")
        .replace("不足", "")
        .replace("指出", "")
    )
    if re.search(KINDS["眶下转折"], clean) and re.search("眼|睑", clean):
        clean = clean.replace("颧", "").replace("颊", "")
    return [k for k, pattern in REGIONS.items() if re.search(pattern, clean)]


def vertices(path, *, detail=None):
    """Hash actual positions by anatomical group, independent of GLB ordering."""
    parts = sections(path)
    if detail is not None:
        detail.update(_limb_positions(parts))
    groups = {
        "hands": "Arm_|Finger_",
        "feet": "Leg_|Toe_",
        "trunk": "Torso|Shorts",
        "eyes": "Eye_|FaceRim|FaceSill",
        "ears": "Ear_[LR]$",
        "mouth": "FaceLip|FaceVermilion",
    }
    output = {}
    for region in REGIONS:
        digest = sha256()
        for key, rows in sorted(parts.items()):
            facial = key == "Face" and region in {"eyes", "mouth", "nose", "contour"}
            if not facial and not re.match(groups.get(region, r"(?!)"), key):
                continue
            if facial:
                top = max(rows)
                span = top - min(rows)
                low, high = {
                    "eyes": (0.43, 0.79),
                    "mouth": (0.81, 0.92),
                    "nose": (0.65, 0.82),
                    "contour": (0, 1),
                }[region]
            for y, row in sorted(rows.items()):
                if facial and not low * span <= top - y <= high * span:
                    continue
                digest.update(key.encode())
                digest.update(np.array([y, len(row)], dtype="<f8").tobytes())
                digest.update(np.array(sorted(row), dtype="<f8").tobytes())
        output[region] = digest.hexdigest()
    return output


# Match the camera centres and vertical extents in scripts/review_render.cjs.
# Section heights from mesh_audit are in millimetres. Preserve the whole-mesh
# signatures above for older journals and isolated UV-only edit checks.
_BANDS = {
    "thigh": ("Leg_", .795, 440),
    "knee": ("Leg_", .64, 280),
    "calf": ("Leg_", .412, 460),
    "shoulder": ("Arm_", .895, 250),
    "upperarm": ("Arm_", .744, 320),
    "forearm": ("Arm_", .367, 310),
}


def _limb_positions(parts):
    out = {}
    def digest(label, groups):
        h = sha256()
        for key,lo,hi in groups:
            rows = parts.get(key,{})
            levels = [y for y in sorted(rows) if lo<=y<=hi]
            if not levels:
                return
            h.update(key.encode())
            for y in levels:
                h.update(np.asarray([y,len(rows[y])],dtype="<f8").tobytes())
                h.update(np.asarray(sorted(rows[y]),dtype="<f8").tobytes())
        out[label] = h.hexdigest()

    for label,(prefix,fraction,size) in _BANDS.items():
        axis = parts.get(prefix+"R")
        if axis:
            center = min(axis)+fraction*(max(axis)-min(axis))
            digest(label,[(prefix+s,center-size/2,center+size/2) for s in "LR"])
    for label,prefix,digits,reach in (("hands","Arm_","Finger_",200),("feet","Leg_","Toe_",190),
                                      ("forefoot","Leg_","Toe_",80)):
        groups = []
        for side in "LR":
            keys = [digits+side+str(i) for i in range(5)]
            if not all(parts.get(k) for k in keys):
                break
            base = min(min(parts[k]) for k in keys)
            groups.extend((k,-np.inf,np.inf) for k in keys)
            groups.append((prefix+side,-np.inf,base+reach))
        else:
            digest(label,groups)
    return out


def _details(item):
    text = " ".join(claim for claims in item["claims"].values() for claim in claims)
    if item["zone"]=="feet":
        if re.search("趾|前掌|跖骨",text) and not re.search("踝|跟腱|足跟|脚跟",text):
            return ["forefoot"]
        return ["feet"]
    if item["zone"]=="hands":
        return ["hands"]
    if item["zone"]!="trunk":
        return []
    keys = [k for k,p in (("thigh","大腿|股四头|腿根|裤脚|裆"),
                          ("knee","膝|腘窝|髌骨"),("calf","小腿|胫骨|腓肠肌|跟腱"),
                          ("shoulder","肩|锁骨|三角肌"),("upperarm","上臂|大臂|肘"),
                          ("forearm","前臂|小臂|肘")) if re.search(p,text)]
    if re.search("腿间|腿缝|双腿|两腿",text) or ("腿" in text and not set(keys)&{"thigh","knee","calf"}):
        keys.extend(("thigh","knee","calf"))
    return list(dict.fromkeys(keys))


def collect(row):
    cases = {}

    def record(zone, text, source):
        kind = next(
            (
                label
                for label, pat in KINDS.items()
                if {
                    "眶下转折": "eyes",
                    "虹膜": "eyes",
                    "拇指": "hands",
                    "趾根": "feet",
                    "腿间距": "trunk",
                    "耳根": "ears",
                    "唇形": "mouth",
                    "鼻翼": "nose",
                }[label]
                == zone
                and re.search(pat, text)
            ),
            zone,
        )
        key = zone + "/" + kind
        case = cases.setdefault(
            key,
            dict(
                zone=zone, claims={}, panel=ATLAS[zone][1] if zone in ATLAS else "body"
            ),
        )
        case["claims"].setdefault(source, []).append(text[:520])

    vision = row["vision"]
    if not vision["approved"]:
        for text in vision["issues"] or [vision["note"]]:
            for zone in classify(text) or ["overall"]:
                record(zone, text, "overall")
    for k, v in row["specialists"].items():
        if not v["approved"]:
            record(k, v["evidence"], "specialist")
    for k, label in (("identity", "角色还原度"), ("face_shape", "脸型")):
        if label in row["failed"]:
            review = row[k].get("review", row[k])
            for clause in re.split("[。；，]", review.get("advice", "")):
                if not clause or re.search(
                    "保留|保持|保护|维持|不动|勿|复核|通过|检查", clause
                ):
                    continue
                for zone in classify(clause):
                    record(zone, clause, k)
    return cases


def ledger(root, row, history):
    folder = root / f"round-{row['round']}" / "after"
    if sha256((folder / "portrait.glb").read_bytes()).hexdigest() != row["sha256"]:
        raise ValueError("仲裁模型与原票不一致")
    detail = {}
    positions = vertices(folder / "portrait.glb",detail=detail)
    cases = collect(row)
    prior = history[-1] if history else None
    last = prior.get("evidence_log", {}) if prior else {}
    old = last.get("cases", {})
    seen = {k for a in history for k in a.get("evidence_log", {}).get("cases", {})}
    for key, item in cases.items():
        zone, panel = item["zone"], item["panel"]
        scopes = _details(item)
        panels = list(dict.fromkeys([panel]+[p for p in scopes if p in _BANDS]))
        item["panels"] = {p:row["panel_hashes"][p] for p in panels}
        specialist = row["specialists"].get(zone, {})
        sources = item["claims"]
        item.update(
            stage="持续" if key in old else "再现" if key in seen else "首次记录",
            panel_sha256=row["panel_hashes"][panel],
            conflict=bool(
                (
                    specialist.get("approved")
                    and sources.keys() & {"overall", "identity", "face_shape"}
                )
                or ("specialist" in sources and row["vision"]["approved"])
            ),
        )
        if prior:
            changes = {p:pixel_delta(root,prior,row,p) for p in panels}
            item["panel_changes"] = changes
            if all(changes.values()):
                item["pixels"] = dict(changed=sum(x["changed"] for x in changes.values()),
                                      pixels=sum(x["pixels"] for x in changes.values()),
                                      maximum=max(x["maximum"] for x in changes.values()))
            if scopes:
                previous = last.get("detail_positions",{})
                local = {s:detail[s]==previous[s] for s in scopes if s in previous and s in detail}
                item["same_sections"] = local
                if len(local)==len(scopes):
                    item["same_positions"] = all(local.values())
                    if zone=="trunk":
                        item["same_positions"] &= positions[zone]==last.get("positions",{}).get(zone)
                elif zone in ("hands","feet") and positions[zone]==last.get("positions",{}).get(zone):
                    # A legacy signature can still prove the entire limb unchanged.
                    item["same_positions"] = True
            elif zone in last.get("positions", {}):
                item["same_positions"] = positions[zone] == last["positions"][zone]
            if item.get("same_positions") and key not in old:
                item.update(conflict=True,recheck="同一部位网格未变，复核新增否决及邻区遮挡")
    return dict(
        positions=positions, detail_positions=detail, cases=cases, unreported=sorted(old.keys() - cases.keys())
    )


def validate(data, conflicts):
    votes = data["cases"]
    if not isinstance(votes, dict) or votes.keys() != conflicts.keys():
        raise ValueError("冲突证据不完整")
    for key, v in votes.items():
        if not isinstance(v, dict) or v.get("status") not in (
            "可复现",
            "证据不足",
            "无法定位",
        ):
            raise ValueError("缺少裁定")
        if not all(
            isinstance(v.get(k), str) and v[k].strip()
            for k in ("view", "evidence", "cause", "prediction")
        ):
            raise ValueError("缺少视角、原因或验证目标")
        if v["status"] == "可复现" and re.search(
            "不明|无法|不确定|待查|未知|未定位", v["cause"]
        ):
            v["status"] = "无法定位"
        item = conflicts[key]
        if item.get("recheck") and (not isinstance(v.get("history"),str) or not v["history"].strip()):
            raise ValueError("网格未变的新增否决缺少跨轮依据")
        if (
            item.get("same_positions")
            and item.get("pixels", {})
            and item["pixels"]["changed"] == 0
        ):
            v["history"] = "局部坐标与图像未变，不能归因为本轮新增形变"
    return votes


async def arbitrate(root, body, head, bone, row, history):
    from model_flow import digest

    folder = root / f"round-{row['round']}" / "after"
    await _arbitrate(root, body, head, bone, row, history)
    if digest(folder / "portrait.glb") != row["sha256"] or any(
        digest(folder / (k + ".png")) != v for k, v in row["panel_hashes"].items()
    ):
        raise ValueError("仲裁期间模型或证据发生变化")


async def _arbitrate(root, body, head, bone, row, history):
    log = row["evidence_log"] = ledger(root, row, history)
    conflicts = {k: v for k, v in log["cases"].items() if v["conflict"]}
    if not conflicts or not row["failed"]:
        return
    folder = root / f"round-{row['round']}" / "after"
    images = [body, head] + ([bone] if bone else [])
    panels = list(
        dict.fromkeys(["body", "head"] + [p for v in conflicts.values() for p in v["panels"]])
    )
    images.extend(folder / (p + ".png") for p in panels)
    changed = []
    if history:
        prior = history[-1]
        prev = root / f"round-{prior['round']}" / "after"
        if (sha256((prev/"portrait.glb").read_bytes()).hexdigest()!=prior["sha256"]
                or any(not change for v in conflicts.values() for change in v["panel_changes"].values())):
            raise ValueError("上轮仲裁模型或对照图不完整")
        changed = list(
            dict.fromkeys(
                p
                for v in conflicts.values()
                for p,change in v["panel_changes"].items()
                if change and change["changed"]
            )
        )
        images.extend(prev / (p + ".png") for p in changed)
    for case in conflicts.values():
        case["specialist"] = row["specialists"][case["zone"]]["evidence"][:450]
    prompt = f"""独立审核冲突仲裁。原始否决全部保留，不重评分。先逐图核对，再判断不同意见。前两张为全身及头部定稿，{"再一张为骨相，" if bone else ""}本轮图{panels}，上轮变化局部{changed}。相同图像上新意见可能是旧漏审或误判，不能据此认定模型退化。还原度建议也可能只要求保护。检查跨角度白模、材质、遮挡和轮廓。局部坐标摘要不是拓扑结论。只有确证问题、有具体原因与可检验方向才允许标可复现，推测一律无法定位。
多张局部图时逐张核对 panel_changes，same_sections 只表示对应部位坐标是否一致。手足图里可能同时出现大腿或踝部。明确指出变化落点，区分材质、遮挡和邻区，不能凭整张图像变化认定手指或脚趾变形。若判定原有漏审，说明前后两稿均可辨的同一缺陷。
逐一裁定 {json.dumps(conflicts, ensure_ascii=False)}
仅输出 JSON 对象，cases 为以所有上述原始键为键的对象。每项写 status（可复现、证据不足、无法定位三选一）、view（图名与视角位置）、evidence（白模和材质对照）、cause（成因）、prediction（修后可验证目标）、history（新增、漏审或不确定的依据），字段均为非空字符串，每字段不超过70字。"""
    try:
        text, _ = await Client("judge", "审核冲突仲裁").call(prompt, images, 300)
        if history and (sha256((prev/"portrait.glb").read_bytes()).hexdigest()!=prior["sha256"]
                or any(sha256((prev/(p+".png")).read_bytes()).hexdigest()!=prior["panel_hashes"][p]
                       for p in changed)):
            raise ValueError("仲裁期间上轮证据发生变化")
        log["rulings"] = validate(_json(text), conflicts)
    except Exception as exc:
        log["error"] = str(exc)[:200]
        log["rulings"] = {}


def disputed(row, region):
    log = row.get("evidence_log", {})
    return any(
        item["zone"] == region
        and item["conflict"]
        and log.get("rulings", {}).get(key, {}).get("status") != "可复现"
        for key, item in log.get("cases", {}).items()
    )


def frozen(row, controls, local):
    log = row.get("evidence_log", {})
    blocked = set()
    for key, item in log.get("cases", {}).items():
        if (
            item["conflict"]
            and log.get("rulings", {}).get(key, {}).get("status") != "可复现"
        ):
            region = item["zone"]
            blocked.update(controls[region])
            blocked.update(local.get(region, {}))
            blocked.update(EXTRA.get(region, ()))
            if region == "contour":
                blocked.update(local["face_shape"])
    return blocked


def scoped_plan(row, plan, controls, local):
    """A negative finding in one clause cannot justify or veto an unrelated edit."""
    uncertain = r"原因不明|成因不明|无法定位成因|不能确定成因|盲试"
    text = plan.get("design", "")
    if not re.search(uncertain, text):
        return plan
    clauses = re.split("[。；\\n]", text)
    allowed = set()
    blocked = frozen(row, controls, local)
    log = row.get("evidence_log", {})
    confirmed = {
        item["zone"]
        for k, item in log.get("cases", {}).items()
        if log.get("rulings", {}).get(k, {}).get("status") == "可复现"
    }
    preceding = set()
    for clause in clauses:
        zones = set(classify(clause))
        if re.search(r"thigh|calf|\[leg\]", clause):
            zones.add("trunk")
        if (
            "研发缺口" in clause
            and "材质" in clause
            and re.search("白模未见|白模无", clause)
        ):
            # Pigment uncertainty cannot authorize a sculpt or invalidate
            # independently confirmed silhouette evidence for a different cause.
            preceding = set()
            continue
        earlier, preceding = preceding, zones
        if re.search(uncertain, clause):
            if not zones:
                return dict(plan, adjustments={}, withheld=plan["adjustments"])
            for zone in zones:
                blocked.update(controls[zone])
                blocked.update(local.get(zone, {}))
                blocked.update(EXTRA.get(zone, ()))
                if zone == "contour":
                    blocked.update(local["face_shape"])
        elif "研发缺口" not in clause and not re.search(
            "不调整|不重复|不修改|暂停", clause
        ):
            for key in plan["adjustments"]:
                if not re.search(
                    r"(?<![a-z_])" + re.escape(key) + r"(?![a-z_])", clause
                ):
                    continue
                for zone in (zones or earlier) & confirmed:
                    group = (
                        set(controls[zone])
                        | set(local.get(zone, {}))
                        | EXTRA.get(zone, set())
                    )
                    if zone == "contour":
                        group.update(local["face_shape"])
                    if key in group:
                        allowed.add(key)
    allowed -= blocked
    edits = plan["adjustments"]
    return dict(
        plan,
        adjustments={k: v for k, v in edits.items() if k in allowed},
        withheld={k: v for k, v in edits.items() if k not in allowed},
    )


def previous_proposal(folder, row, images, keys):
    """Recover a pending proposal only on the exact same round and input images."""
    from sculpt_agents import validate as check

    plan = row.get("repair", {})
    if (
        plan.get("executed") is not False
        or not plan.get("adjustments")
        or plan.get("applied") != {}
        or "controls" in plan
        or "withheld" in plan
    ):
        return None
    root = folder.parent.parent
    attachments = [
        dict(name=p.name, sha256=sha256(p.read_bytes()).hexdigest()) for p in images
    ]
    stage = f"3D 静态 · 第 {row['round']} 轮诊断"
    for p in sorted((root.parent / "prompts").glob("*.json"), reverse=True)[:100]:
        if p.is_symlink():
            continue
        archived = json.loads(p.read_text())
        if (
            archived.get("batch") == root.name
            and archived.get("stage") == stage
            and archived.get("node") == "独立修模"
            and archived.get("role") == "repair"
            and archived.get("status") == "已返回"
            and archived.get("attachments") == attachments
        ):
            data = check(_json(archived["response"]), keys, 0.3)
            if all(plan.get(k) == v for k, v in data.items()):
                return dict(data, source=archived["id"])
    raise ValueError("待执行方案与同轮归档证据不一致")
