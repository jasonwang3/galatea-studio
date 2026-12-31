"""Read-only Codex research and bounded, replayable static mesh programs."""

import json
import math
import os
import re
import struct
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np

from mesh_repair import attribute, triangles

REFERENCE = "https://www.open3d.org/docs/release/tutorial/geometry/mesh.html"
TARGETS = {
    "leg": (
        "大腿至膝部材质斜纹",
        "thigh",
        (
            "白模无相应起伏。三角网格线性顶点色出现斜向暗纹。可选 inverse 逆边长一环平均、"
            "mean 一环均值、median 逐通道一环中值。必须保留大色阶和平均肤色。"
        ),
    ),
    "orbit": (
        "眼下至耳前白模凹带",
        "head",
        (
            "眼下至颞侧的白模存在横向凹带。仅修正纵向截面的前后深度。可选 chord 上下等距弦插值、"
            "gaussian 纵向高斯平均。尺度 scale 为头高比例，0.012 到 0.055。锁定眼睑和耳根，保护凸起。"
        ),
    ),
}


def validate(target, recipe):
    """No source code, arbitrary control flow, paths or mutable review parameters."""
    if (
        target not in TARGETS
        or not isinstance(recipe, dict)
        or set(recipe) != {"source", "lesson", "steps"}
    ):
        raise ValueError("研发结果格式不符")
    if (
        recipe["source"] != REFERENCE
        or not isinstance(recipe["lesson"], str)
        or not 10 <= len(recipe["lesson"]) <= 420
    ):
        raise ValueError("缺少来源或技能说明")
    steps = recipe["steps"]
    if not isinstance(steps, list) or not 1 <= len(steps) <= 4:
        raise ValueError("算法步骤越界")
    for s in steps:
        keys = {"op", "gain", "mode", "repeat"}
        ops = (
            ("mean", "median", "inverse") if target == "leg" else ("chord", "gaussian")
        )
        if target == "orbit":
            keys.add("scale")
        if (
            not isinstance(s, dict)
            or set(s) != keys
            or s["op"] not in ops
            or s["mode"] not in ("raise", "both", "lower")
            or type(s["repeat"]) is not int
            or not 1 <= s["repeat"] <= 4
            or any(
                type(v) not in (float, int) or not lo <= v <= hi
                for v, lo, hi in [
                    (s["gain"], 0.05, 0.95),
                    (s.get("scale", 0.02), 0.012, 0.055),
                ]
            )
        ):
            raise ValueError("局部算子或作用强度越界")
    return recipe


def research(target):
    title, _, problem = TARGETS[target]
    prompt = f"""只做图形学研究。必须先用 web_search 在 {REFERENCE} 查找 Laplacian，查阅原文。
{title}。{problem}
根据文献设计可复现的局部滤波程序。步骤顺序自定，step 的操作以当前值为输入，按 gain 混合目标，
mode 为 raise 只增加、lower 只降低或 both 双向，repeat 次重复。边界渐隐和位移上限由宿主实施。
只输出 JSON 对象，字段 source 原样填上述 URL，lesson 中文 100 至 280 字说明依据、自拟扩展、风险和验证，
steps 为1至4个对象，每个严格含 op 算子名、gain 数值0.05至0.95、mode、repeat 整数1至4{("、scale 数值" if target == "orbit" else "，不含scale")}。
不要执行命令，禁止使用其他工具。无法确认依据就返回空对象。"""
    proposal = lookup(prompt, REFERENCE)
    validate(target, proposal["recipe"])
    return proposal


def lookup(prompt, source):
    from urllib.parse import urlsplit

    import bridge

    binary = bridge.env()["CODEX_PATH"]
    env = {k: os.environ[k] for k in ("HOME", "TMPDIR", "LANG") if k in os.environ}
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin"
    with tempfile.TemporaryDirectory(prefix="galatea-research-") as tmp:
        result = Path(tmp) / "answer.json"
        proc = subprocess.run(
            [
                binary,
                "--search",
                "exec",
                "--ignore-user-config",
                "--enable",
                "respect_system_proxy",
                "--no-subagents",
                "--disable",
                "shell_tool",
                "--disable",
                "image_generation",
                "--ephemeral",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "-c",
                'model_reasoning_effort="low"',
                "-c",
                'approval_policy="never"',
                "--json",
                "-o",
                str(result),
                "-",
            ],
            input=prompt,
            text=True,
            cwd=tmp,
            env=env,
            capture_output=True,
            timeout=150,
            check=False,
        )
        if proc.returncode or not result.is_file():
            raise ValueError("Codex 调研未完成")
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        answer = result.read_text().strip().removeprefix("```json").removesuffix("```")
        recipe = json.loads(answer)
        if not isinstance(recipe, dict) or not isinstance(recipe.get("source"), str):
            raise TypeError("调研未提供原文来源")
        cited = recipe["source"].split("#")[0]
        if (
            urlsplit(cited).scheme != "https"
            or urlsplit(cited).netloc != urlsplit(source).netloc
        ):
            raise ValueError("未能核验来源站点")
        refs = [
            r
            for e in events
            if e.get("type") == "item.completed" and e["item"]["type"] == "web_search"
            for r in e["item"].get("results", [])
            if r.get("url", "").split("#")[0] == cited and r.get("snippet")
        ]
        if not refs or not any(e.get("type") == "turn.completed" for e in events):
            raise ValueError("未能核验 Codex 原始检索记录")
        return {
            "recipe": recipe,
            "title": refs[0]["title"],
            "references": len(refs),
            "prompt": prompt,
            "trace": sha256(proc.stdout.encode()).hexdigest(),
        }


def fade(a):
    w = np.clip(a, 0, 1)
    return w * w * (3 - 2 * w)


def mix(delta, step):
    if step["mode"] == "raise":
        delta = np.maximum(delta, 0)
    elif step["mode"] == "lower":
        delta = np.minimum(delta, 0)
    return delta * step["gain"]


def improve(before, after, ratio, maximum):
    if not (
        math.isfinite(maximum)
        and maximum > 0
        and before > 1e-7
        and 0 <= after < ratio * before
    ):
        raise ValueError(f"局部回放未达到改善要求 {before:.6g} → {after:.6g}")
    return {"before": float(before), "after": float(after), "max_delta": float(maximum)}


def pigment(vertices, faces, colors, recipe):
    # Local edges only, no diffusion across strong boundaries, seams or garment edges.
    edges = np.unique(
        np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        ),
        axis=0,
    )
    i, j = edges.T
    allowed = np.max(abs(colors[i] - colors[j]), axis=1) < 0.155
    lo, hi = edges[allowed].T
    src, dst = np.r_[lo, hi], np.r_[hi, lo]
    size = len(colors)
    degree = np.bincount(src, minlength=size)
    if degree.max() > 64:
        raise ValueError("邻域异常")
    start = np.cumsum(degree) - degree
    ids = np.full((size, degree.max()), size)
    order = src.argsort()
    ids[src[order], np.arange(len(src)) - start[src[order]]] = dst[order]
    y = (vertices[:, 1] - vertices[:, 1].min()) / np.ptp(vertices[:, 1])
    mask = fade((y - 0.395) / 0.08) * fade((0.955 - y) / 0.08) * (degree >= 3)
    mask[edges[~allowed].ravel()] = 0
    active = mask > 0
    if active.sum() < 80:
        raise ValueError("腿部选区不足")

    def mean(c, inverse=False):
        w = (
            1 / np.maximum(1e-6, np.linalg.norm(vertices[src] - vertices[dst], axis=1))
            if inverse
            else np.ones(len(src))
        )
        sums = np.bincount(src, w, minlength=size)
        return np.stack(
            [np.bincount(src, channel[dst] * w, minlength=size) for channel in c.T], 1
        ) / np.maximum(sums[:, None], 1e-9)

    def noise(c):
        return np.sqrt(np.mean((c - mean(c))[active] ** 2))

    base = colors.astype(float)
    c = base.copy()
    for step in validate("leg", recipe)["steps"]:
        for _ in range(step["repeat"]):
            if step["op"] == "median":
                target = c.copy()
                target[active] = np.nanmedian(
                    np.vstack([c, [np.nan] * 3])[ids[active]], axis=1
                )
            else:
                target = mean(c, step["op"] == "inverse")
            c += mask[:, None] * mix(target - c, step)
            c = np.clip(c, base - 0.085, base + 0.085)
    if (
        not np.isfinite(c).all()
        or not np.array_equal(c[~active], base[~active])
        or abs((c - base)[active].mean(0)).max() > 0.012
    ):
        raise ValueError("材质边界或均色保护未通过")
    proof = improve(noise(base), noise(c), 0.80, abs(c - base).max())
    colors[:] = c
    return proof


def legs(raw, recipe):
    out = bytearray(raw)
    n = struct.unpack_from("<I", out, 12)[0]
    doc = json.loads(out[20 : 20 + n])
    data = memoryview(out)[28 + n :]
    proof = {}
    for node in doc["nodes"]:
        if node.get("name") in ("Leg_L", "Leg_R") and "mesh" in node:
            primitive = doc["meshes"][node["mesh"]]["primitives"][0]
            v, f = triangles(doc, data, primitive)
            colors = attribute(doc, data, primitive["attributes"]["COLOR_0"])
            proof[node["name"]] = pigment(v, f, colors, recipe)
    if len(proof) != 2:
        raise ValueError("缺少独立双腿材质")
    return bytes(out), proof


def orbit(sections, recipe):
    levels = np.array([y for y, _ in sections])
    h = np.ptp(levels)
    t = (levels - levels.min()) / h
    points = np.array([row for _, row in sections], float)
    x, z = points.transpose(2, 0, 1) / h
    u = abs(x)
    y = t[:, None]
    rim = np.hypot((u - 0.18) / 0.133, (y - 0.626) / 0.075)
    w = (
        fade((rim - 0.98) / 0.25)
        * fade((y - 0.605) / 0.08)
        * fade((0.825 - y) / 0.075)
        * fade((u - 0.082) / 0.075)
        * fade((0.38 - u) / 0.064)
        * fade((z - 0.09) / 0.10)
    )
    base = z.copy()

    def chord(data, scale):
        def trace(k):
            return np.stack([np.interp(t + k, t, col) for col in data.T], axis=1)

        return (trace(-scale) + trace(scale)) / 2 - data

    def trough(data):
        return np.linalg.norm(w * np.maximum(0, chord(data, 0.033))) / np.linalg.norm(w)

    for step in validate("orbit", recipe)["steps"]:
        scale = step["scale"]
        kernel = np.exp(-0.5 * ((y - t) / scale) ** 2) * np.gradient(t)
        kernel /= kernel.sum(1, keepdims=True)
        for _ in range(step["repeat"]):
            delta = kernel @ z - z if step["op"] == "gaussian" else chord(z, scale)
            z += w * mix(delta, step)
            z = base + 0.009 * np.tanh((z - base) / 0.009)

    def roughness(data):
        return np.linalg.norm(
            np.diff(np.diff(data, axis=0) / np.diff(y, axis=0), axis=0)[w[1:-1] > 0]
        )

    if (
        not np.isfinite(z).all()
        or not np.array_equal(z[w == 0], base[w == 0])
        or roughness(z) > roughness(base) * 1.01
    ):
        raise ValueError("眼下边界或切线保护未通过")
    proof = improve(trough(base), trough(z), 0.95, abs(z - base).max())
    points[:, :, 1] += (z - base) * h
    for (_, row), values in zip(sections, points, strict=True):
        row[:] = map(tuple, values)
    return proof


def gaps(rows):
    """A score drop is never an anatomical diagnosis."""
    if not rows or not rows[-1].get("failed"):
        return {}
    last = rows[-1]
    analysis = last.get("reflection", {}).get("analysis", {})
    if analysis and analysis.get("route") not in ("知识不足", "缺少算法"):
        return {}

    def match(row, region, defect):
        return next(
            (
                s
                for s in row.get("vision", {}).get("issues", [])
                if re.search(region, s)
                and re.search(defect, s)
                and not re.search("未见|已消失|无需|不再|没有异常", s)
            ),
            "",
        )

    found = {}
    for target, region, defect, cause in (
        (
            "leg",
            "腿|膝",
            "斜纹|斜向|斑驳|斑纹|暗纹",
            "白模.{0,8}(?:无|没有).{0,6}起伏|材质采样|顶点色",
        ),
        ("orbit", "眼下|睑下|下睑|颧面", "凹带|横沟|横向沟|横向凹|横纹", "白模"),
    ):
        from static_disputes import disputed
        if disputed(last,"eyes" if target=="orbit" else "trunk"):
            continue
        evidence = match(last, region, defect)
        if not evidence:
            continue
        why = analysis.get("cause", "") + analysis.get("evidence", "")
        explicit = bool(analysis and re.search(region, why) and re.search(cause, why))
        repeated = len(rows) >= 2 and match(rows[-2], region, defect)
        plans = "。".join(a.get("repair", {}).get("design", "") for a in rows)
        if re.search(
            "原因不明|无法定位|不能确定成因",
            why + last.get("repair", {}).get("design", ""),
        ):
            continue
        if not re.search(cause, evidence + "。" + why + "。" + plans):
            continue
        blocked = re.search(
            "无法安全|缺少|没有对应|缺乏|不可用|现有参数|研发缺口", plans
        )
        tried = any(
            {"infra_fill", "malar_smooth"}
            & a.get("repair", {}).get("adjustments", {}).keys()
            for a in rows[:-1]
        )
        reported = f"研发缺口[{target}]" in last.get("repair", {}).get("design", "")
        if (
            explicit
            or reported
            or (repeated and (blocked if target == "leg" else tried))
        ):
            found[target] = evidence
    return found


def fixture(folder, row, target):
    panel = TARGETS[target][1]
    for filename, digest in (
        ("portrait.glb", row["sha256"]),
        (panel + ".png", row["panel_hashes"][panel]),
    ):
        p = folder / filename
        if p.is_symlink() or sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError("研发回放样本已改变")


def replay(target, recipe, folder, row, guide):
    fixture(folder, row, target)
    if target == "leg":
        _, proof = legs((folder / "portrait.glb").read_bytes(), recipe)
        return proof
    import copy

    import face_shape
    import sculta_model

    test = copy.copy(guide)
    test.static_detail = True
    test.research_methods = {"orbit": recipe}
    test.research_metrics = {}
    face_shape.joint_size(test)
    sculta_model.scene(row["fit"], test)
    if "orbit" not in test.research_metrics:
        raise ValueError("未找到兼容的静态眼下截面")
    return test.research_metrics


def fingerprint(report):
    keys = ("body", "head", "bone", "fit_version")
    return sha256(json.dumps([report.get(k) for k in keys]).encode()).hexdigest()


def save_skill(base, target, data):
    import prompt_archive

    path = base / target
    if base.parent.is_symlink() or base.is_symlink() or path.is_symlink():
        raise ValueError("技能目录异常")
    path.mkdir(parents=True, exist_ok=True)
    skill = path / "SKILL.md"
    text = (
        f"---\nname: static-{target}\ndescription: {TARGETS[target][0]}的限定修复，仅用于同源图稿。\n---\n\n"
        + data["recipe"]["lesson"]
        + "\n\n"
        + REFERENCE
        + "\n\n"
        + "局部回放通过后仍须按原标准重新验收。不得改变审核票、额度或动作。\n"
    )
    with tempfile.NamedTemporaryFile("w", dir=path, delete=False) as f:
        f.write(text)
    Path(f.name).replace(skill)
    prompt_archive.save(path / "method.json", data)


def develop(base, target, rows, batch, guide):
    last = rows[-1]
    folder = batch / f"round-{last['round']}" / "after"
    fixture(folder, last, target)
    path = base / target / "method.json"
    cached = path.is_file()
    proposal = json.loads(path.read_text()) if cached else research(target)
    recipe = validate(target, proposal["recipe"])
    if (
        not re.fullmatch("[a-f0-9]{64}", proposal["trace"])
        or proposal["references"] < 1
    ):
        raise ValueError("缺少可核查的研发记录")
    proof = {}
    for row in rows[-2:]:
        folder = batch / f"round-{row['round']}" / "after"
        proof[row["sha256"]] = replay(target, recipe, folder, row, guide)
    if not cached:
        save_skill(base, target, dict(proposal, proof=proof))
    return {
        "recipe": recipe,
        "proof": proof,
        "trace": proposal["trace"],
        "source": proposal["title"],
        "reused": cached,
        "batch": batch.name,
        "state": "局部回放通过",
    }


def prior_case(root, report):
    if "fit_version" not in report:
        return
    paths = [
        p
        for p in root.parent.glob("static-*/review.json")
        if p.parent != root
        and re.fullmatch(r"static-[0-9a-f]{32}", p.parent.name)
        and p.is_file()
        and not p.is_symlink()
        and not p.parent.is_symlink()
    ]
    for p in sorted(paths, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        try:
            old = json.loads(p.read_text())
            if old.get("mode") != "static-formal" or fingerprint(old) != fingerprint(
                report
            ):
                continue
            rows = old["attempts"]
            if (
                old["approved"]
                or not 2 <= len(rows) <= 4
                or old["sha256"] != rows[-1]["sha256"]
                or any(
                    type(x["round"]) is not int or not 1 <= x["round"] <= 4
                    for x in rows
                )
            ):
                return
            return p.parent, rows
        except (KeyError, ValueError, TypeError, OSError):
            continue


def activate(report, guide):
    guide.research_methods = {}
    guide.research_metrics = {}
    for target, entry in report.get("research", {}).items():
        if entry["state"] == "局部回放通过" and entry.get("proof"):
            guide.research_methods[target] = validate(target, entry["recipe"])


async def investigate(root, report, guide, update=None, *, history=False):
    import asyncio

    import prompt_archive

    source = prior_case(root, report) if history else (root, report["attempts"])
    if not source:
        return False
    batch, rows = source
    n = 0 if history else rows[-1]["round"]
    learned = False
    if history:
        old = json.loads((batch / "review.json").read_text())
        for key, entry in old.get("research",{}).items():
            if (key not in TARGETS or not entry.get("proof") or entry.get("state")!="局部回放通过"
                    or key not in rows[-1].get("research_metrics",{})):
                continue
            # A previous method is applied once to a fresh mesh, never stacked on its output.
            fixture(batch / f"round-{rows[-1]['round']}"/"after",rows[-1],key)
            recipe = validate(key,entry["recipe"])
            saved = root.parent/"static-skills"/fingerprint(report)/key/"method.json"
            if saved.is_file() and json.loads(saved.read_text()).get("recipe")==recipe:
                report.setdefault("research",{})[key]=dict(entry,round=0,reused=True)
    for target, reason in gaps(rows).items():
        if target in report.get("research", {}):
            continue
        entry = report.setdefault("research", {}).setdefault(
            target,
            {
                "state": "研发中",
                "evidence": reason,
                "round": n,
                "panel": TARGETS[target][1],
            },
        )
        if not history:
            prompt_archive.save(root / "review.json", report)
        if update:
            update(
                n or 1, "Codex 调研与离线回放 · " + TARGETS[target][0], None, "repair"
            )
        base = root.parent / "static-skills" / fingerprint(report)
        try:
            result = await asyncio.to_thread(develop, base, target, rows, batch, guide)
            entry.update(result)
            learned = True
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            OSError,
            ArithmeticError,
            subprocess.SubprocessError,
        ) as exc:
            entry.update(state="停止 · 研发未验证", reason=str(exc)[:160])
            break
    if report.get("research"):
        activate(report, guide)
        if history:
            prompt_archive.save(root / "review.json", report)
    return learned


def blocked(report):
    for key, entry in report.get("research", {}).items():
        if entry["state"] != "局部回放通过":
            return (
                TARGETS[key][0] + " · " + entry["state"] + " " + entry.get("reason", "")
            )


# Research for other operators is quarantined until a local verifier exists.
# Only constant, public domain questions leave the studio. No prompt fragments,
# screenshots, character names, local paths or mesh data are sent to search.
TOPICS = {
    "projection": (
        "投影|贴图|虹膜|睫毛|遮挡|映射",
        "三视图眼眉纹理重投影、远眼遮挡和边缘拖尾",
        "https://www.pbr-book.org/4ed/Textures_and_Materials/Image_Texture",
    ),
    "lines": (
        "描边|阴影分区|线稿|轮廓线",
        "卡通渲染中外轮廓与内部线的可见性，避免材质断线",
        "https://docs.blender.org/manual/en/latest/render/freestyle/introduction.html",
    ),
    "topology": (
        "拓扑|自交|挤压|流形",
        "多片三角网格接缝处的拓扑和自交修复",
        REFERENCE,
    ),
    "surface": (
        ".",
        "静态角色局部曲面重建，保持周围特征边与轮廓",
        "https://igl.ethz.ch/projects/Laplacian-mesh-processing/Laplacian-mesh-editing/",
    ),
}


def missing_operators(row):
    analysis = row.get("reflection", {}).get("analysis", {})
    if (
        not row.get("failed")
        or analysis
        and analysis.get("route") not in ("知识不足", "缺少算法")
    ):
        return {}
    text = row.get("repair", {}).get("design", "")
    if analysis:
        text = "研发缺口 " + analysis["cause"] + " " + analysis["evidence"]
    topics = {}
    for sentence in re.split("[。；\\n]", text):
        if not re.search(
            "研发缺口|知识不足|缺少算法|缺少.{0,40}(?:算子|参数|控制|算法)", sentence
        ):
            continue
        if re.search(
            r"原因不明|成因不明|无法定位|未定位|研发缺口\[(leg|orbit)\]", sentence
        ):
            continue
        for key, (pattern, _, _) in TOPICS.items():
            if re.search(pattern, sentence):
                topics.setdefault(key, sentence[:220])
                break
    return topics


def draft(topic):
    _, title, url = TOPICS[topic]
    prompt = f"""只用 web_search 检索和查阅 {title} 的官方资料。首选 {url}，打不开可搜索同域名的同一主题文档。
严格返回一个 JSON 对象，source 填原始检索结果中真实查阅的完整 https 网址。另有三个中文字符串字段，各 40 到 300 字。
lesson 概述原文依据与局限。method 提出明确标为假设的局部建模算法，说明输入、处理步骤和输出。
test 给出包含对照组、失败例、量化改善和区域保护条件的离线验证设计。不得宣称已验证，禁止执行代码。
如果未能访问原文，返回空对象。"""
    item = lookup(prompt, url)
    obj = item["recipe"]
    if (
        not isinstance(obj, dict)
        or not obj.get("source")
        or set(obj) != {"source", "lesson", "method", "test"}
        or any(
            not isinstance(obj[key], str) or not 40 <= len(obj[key]) <= 300
            for key in ("lesson", "method", "test")
        )
    ):
        raise ValueError("未获得完整的研发假设与验证条件")
    return item


async def study_gaps(root, report, update=None):
    import asyncio

    import prompt_archive

    row = report["attempts"][-1]
    for topic, evidence in missing_operators(row).items():
        notes = report.setdefault("research_notes", {})
        if topic in notes:
            continue
        record = notes[topic] = {
            "round": row["round"],
            "evidence": evidence,
            "state": "调研中",
        }
        prompt_archive.save(root / "review.json", report)
        if update:
            update(row["round"], "Codex 调研 · " + TOPICS[topic][1], None, "repair")
        try:
            item = await asyncio.to_thread(draft, topic)
            record.update(item, state="仅限研究 · 待实现局部验证")
        except (
            ValueError,
            TypeError,
            KeyError,
            OSError,
            subprocess.SubprocessError,
        ) as exc:
            record.update(state="调研未验证", reason=str(exc)[:160])
        prompt_archive.save(root / "review.json", report)
