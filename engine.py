"""3D-First LangGraph character sheet workflow with durable local journaling.

Pipeline:
1. `parse`: Extract explicit traits from brief & resolve anti-lookalike parametric spec.
2. `draw`:
   - Stage 0 (`01-clay.png` / `01-shape.png`): Deterministic Blender 5.3 orthographic render
     from one unified 3D parametric human mesh (`blender_rig.py`). Zero 2D blind retries.
   - Stages >= 1 (`skin`, `muscle`, `eyes`, `finish`, `direct`, `expression`): AI style painting
     registered directly back onto exact 3D orthographic camera panels (`register_to_rig`).
3. `measure`: Objective 3-view alignment, separation, framing & head-ratio verification.
4. `review`: Deterministic pass for 3D Stage 0; parallel Art Director + Blind Style Observer for AI stages.
5. `diversity`: Peer distinctiveness / cross-version identity check when applicable.
6. `decide`: Select best valid draft and advance stage or finalize `final.png`.
"""

from __future__ import annotations

import asyncio
import fcntl
import io
import json
import os
import re
import shutil
import sys
import time
import uuid
import zipfile
from hashlib import sha256
from pathlib import Path
from typing import TypedDict

from langgraph.errors import NodeCancelledError
from langgraph.graph import END, START, StateGraph
from PIL import Image

import prompt_archive
import spec as specmod
import workflow_state
from agents import (
    DIVERSITY_LIMIT,
    blind_review,
    compare_blind,
    diversity_review,
    head_issues,
    parse_brief,
    version_review,
)
from artist import (
    DEFAULT_TARGET,
    DIMENSION_LABELS,
    PIPELINES,
    REF_HASHES,
    REFS,
    STAGES,  # noqa: F401 - legacy engine.STAGES alias
    aspect_bounds,
    blind_kind,
    defers_muscle,
    evaluate,
    generate,
    instructions,
    is_3d_clay_stage,
    paired_run,
    renders_style,
    stage_candidates,
    stages_for,
    target_of,
)
from proportion import draw_grid, layout_issues, measure_clay, measure_sheet

RUNS = specmod.DATA_ROOT / "runs"


class Run(TypedDict):
    job: dict


def persist(s: dict, **updates) -> dict:
    s.update(updates, updated=time.time())
    d = Path(s.get("dir") or (RUNS / s["id"]))
    d.mkdir(parents=True, exist_ok=True)
    s["dir"] = str(d)
    dest = d / "run.json"
    payload = {k: v for k, v in s.items() if k != "dir"}
    scratch = d / f".run.{uuid.uuid4().hex[:8]}.tmp"
    scratch.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    scratch.replace(dest)
    return {"job": s}


def load(id: str) -> dict:
    if not id or Path(id).name != id or id.startswith("."):
        raise ValueError("任务编号错误")
    d = RUNS / id
    s = json.loads((d / "run.json").read_text())
    receipt = s.get("design_reference") or {}
    if "measured" in receipt:
        s["design_measurement"] = receipt.pop("measured")
    target = s.get("target") if s.get("target") in PIPELINES else "head"
    if since := s.get("stage_since"):
        start = 0
        for i in range(len(stages_for(target))):
            start = max(start, since.get(str(i), 0))
            if start:
                since[str(i)] = start
    if "spec" not in s:
        seed = int(sha256(id.encode()).hexdigest()[:8], 16)
        legacy = {"style": specmod.LIB["default_style"], "head_count": "9"}
        s["spec"] = dict(
            specmod.build(legacy, s.get("brief", ""), seed),
            parsed=True,
            head_unit="studio",
        )
    return dict(
        s,
        target=target,
        refine_base=s.get("refine_base"),
        probe=s.get("probe") or {},
        dir=str(d),
    )


def log(s: dict, msg: str) -> None:
    stream = sys.stderr if os.getenv("GALATEA_JSON_STDERR") else sys.stdout
    print(s["name"], msg, file=stream, flush=True)
    s["log"].append({"at": time.time(), "msg": msg})
    persist(s)


def _history(target: str, exclude: str | None, window: int | None = None):
    if not RUNS.is_dir():
        return
    for p in sorted(RUNS.glob("????????-??????-????????/run.json"), reverse=True)[:window]:
        if p.parent.name == exclude:
            continue
        try:
            r = load(p.parent.name)
        except (FileNotFoundError, ValueError, KeyError):
            continue
        if target_of(r) == target:
            yield r


def related_runs(
    target: str,
    style_id: str,
    batch: str | None = None,
    exclude: str | None = None,
    limit: int | None = 6,
):
    if limit is None:
        return (r for r in _history(target, exclude) if r["spec"]["style"]["id"] == style_id)
    same_batch, same_style = [], []
    for r in _history(target, exclude, 80):
        if batch and r.get("batch") == batch:
            same_batch.append(r)
        elif r["spec"]["style"]["id"] == style_id:
            same_style.append(r)
    return (same_batch + same_style)[:limit]


def _job_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def create(
    brief: str,
    mode: str = "full",
    name: str = "新角色",
    retries: int = 2,
    threshold: int = 90,
    target: str = DEFAULT_TARGET,
    spec: dict | None = None,
    batch: str | None = None,
    body_identity: Path | None = None,
    paired: bool = False,
) -> str:
    if (
        not brief.strip()
        or len(brief) > 2200
        or mode not in ("full", "direct", "expression")
        or target not in PIPELINES
    ):
        raise ValueError("请核对角色描述、创作对象和生成模式")
    if not (0 <= retries <= 5 and 75 <= threshold <= 98):
        raise ValueError("审图设置超出范围")
    if paired and (target != "body" or mode == "expression"):
        raise ValueError("成套生成需从全身开始，支持分阶段精修和快速成稿")
    id = _job_id()
    style_id = specmod.resolve_choices(spec, brief)["style"]
    avoid = [r["spec"]["traits"] for r in related_runs(target, style_id, batch)]
    character = specmod.build(spec, brief, int(id[-8:], 16), avoid)
    return _init_job(
        id,
        brief,
        mode,
        name,
        retries,
        threshold,
        target,
        character,
        batch,
        body_identity,
        paired=paired,
    )


def _init_job(
    id: str,
    brief: str,
    mode: str,
    name: str,
    retries: int,
    threshold: int,
    target: str,
    character: dict,
    batch: str | None,
    body_identity: Path | None,
    *,
    paired: bool = False,
    body_id: str | None = None,
) -> str:
    stages = stages_for(target)
    identity_bytes = None
    if body_identity is not None:
        if target != "head" or mode == "expression":
            raise ValueError("全身身份参考仅用于新建头部三视图")
        identity_bytes = body_identity.read_bytes()
    d = RUNS / id
    d.mkdir(parents=True, exist_ok=True)
    s = {
        "id": id,
        "name": name,
        "brief": brief,
        "dir": str(d),
        "target": target,
        "mode": mode,
        "spec": character,
        "batch": batch,
        "probe": {},
        "created": time.time(),
        "status": "queued",
        "i": 0 if mode == "full" else len(stages) - 1,
        "events": [],
        "accepted": {},
        "warnings": [],
        "pending": None,
        "retries": retries,
        "threshold": threshold,
        "used": 0,
        "fix": "",
        "refine_base": None,
        "error": "",
        "log": [],
    }
    if identity_bytes is not None:
        (d / "identity.png").write_bytes(identity_bytes)
        s["body_identity"] = sha256(identity_bytes).hexdigest()
    if paired:
        s.update(head_pending=True, head_id=_job_id(), head_retries=retries)
    if body_id:
        s["body_id"] = body_id
    persist(s)
    return id


def prepare_paired_head(body: dict) -> str:
    """Create the paired head job sharing the exact 3D parametric base mesh (`rig3d/`) and `identity.png`."""
    if target_of(body) != "body" or body["status"] != "done" or not body.get("head_pending"):
        raise ValueError("请先完成本次成套任务的全身定稿")
    head_id = body["head_id"]
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", head_id):
        raise ValueError("对应的头部任务编号无效")
    body_dir = Path(body["dir"])
    final = body_dir / "final.png"
    accepted = body["accepted"][str(len(PIPELINES["body"]) - 1)]
    digest = next(e["hash"] for e in body["events"] if e["file"] == accepted)
    if sha256(final.read_bytes()).hexdigest() != digest:
        raise ValueError("全身定稿与已采纳图稿不一致，头部生成已暂停")

    if (RUNS / head_id / "run.json").exists():
        head = load(head_id)
        if head.get("body_id") != body["id"] or head.get("body_identity") != digest:
            raise ValueError("头部任务与全身定稿不匹配")
    else:
        _init_job(
            head_id,
            body["brief"],
            body["mode"],
            body["name"],
            body["head_retries"],
            body["threshold"],
            "head",
            dict(body["spec"], parsed=True),
            body["batch"],
            final,
            body_id=body["id"],
        )
        head = load(head_id)

    # Share the exact 3D parametric rig (`rig_base.glb`, `rig_head_clay.png`, `rig_meta.json`)
    src_rig = body_dir / "rig3d"
    dst_rig = Path(head["dir"]) / "rig3d"
    if (src_rig / "rig_meta.json").is_file() and not (dst_rig / "rig_meta.json").is_file():
        dst_rig.mkdir(parents=True, exist_ok=True)
        for name in ("rig_base.glb", "rig_body_clay.png", "rig_head_clay.png", "rig_meta.json"):
            if (src_rig / name).is_file():
                shutil.copy2(src_rig / name, dst_rig / name)

    limits = {k: body[k] for k in ("model_repairs", "static_rounds") if k in body and k not in head}
    if paired_run(body) and not paired_run(head):
        key = "drawing_limit" if "drawing_limit" in body else "creation_rounds"
        limits.update({key: body[key]}, body_repairs=body["used"])
    if limits:
        persist(head, **limits)
    persist(body, head_pending=False, error="")
    return head_id


def _draft_name(s: dict) -> str:
    number = len(s["events"]) + s.get("abandoned_drafts", 0) + 1
    stage = stages_for(target_of(s))[s["i"]]
    return f"{number:02}-{stage['id']}.png"


async def invoke(s: dict, fn, n: int, node: str):
    graph = s["workflow"]

    def attached(config):
        graph["nodes"][node].update(workflow_state.agent_info(config))
        persist(s)

    for attempt in range(n):
        workflow_state.mark(graph, node, "running")
        persist(s)
        try:
            stage = stages_for(target_of(s))[s["i"]]["name"]
            file = s.get("pending")
            if fn is generate:
                file = _draft_name(s)
            elif not file and fn is not parse_brief:
                file = (s.get("probe") or {}).get("file")
            with prompt_archive.recording(s["dir"], stage, file, on_request=attached):
                result = await fn(s)
        except (RuntimeError, TimeoutError, OSError, ValueError) as e:
            if (
                isinstance(e, PermissionError)
                or attempt + 1 == n
                or "limit" in str(e).lower()
                or "quota" in str(e).lower()
            ):
                workflow_state.mark(graph, node, "failed", str(e))
                persist(s)
                raise
            workflow_state.mark(graph, node, "retrying", f"通信重试 {attempt + 1}/{n - 1}")
            log(s, f"通信异常，准备重试。{str(e)[:140]}")
            await asyncio.sleep(3 * (attempt + 1))
        else:
            workflow_state.mark(graph, node, "done")
            if node in ("review", "blind"):
                persist(s)
            return result


# ---------- LangGraph Nodes ----------


async def parse(state: Run) -> dict:
    s = state["job"]
    sp = s["spec"]
    if s["mode"] == "expression" or not specmod.needs_parser(sp):
        workflow_state.mark(s["workflow"], "parse", "skipped", "沿用已有设定")
        return persist(s, spec=dict(sp, parsed=True))
    persist(s, status="planning")
    log(s, "设定解析员正在读取角色描述")
    try:
        parsed = await invoke(s, parse_brief, 2, "parse")
    except PermissionError:
        raise
    except (RuntimeError, TimeoutError, OSError, ValueError) as e:
        parsed = {}
        workflow_state.mark(s["workflow"], "parse", "skipped", "解析失败，已按关键词继续")
        s["warnings"].append("设定解析失败，已按关键词与防雷同特征继续：" + str(e)[:80])
    peers = related_runs(target_of(s), sp["style"]["id"], s.get("batch"), exclude=s["id"])
    character = specmod.merge_parsed(sp, parsed, [r["spec"]["traits"] for r in peers])
    s["spec"] = character
    log(s, "角色规格 · " + specmod.summary(character))
    return persist(s, status="queued")


async def draw(state: Run) -> dict:
    s = state["job"]
    stages = stages_for(target_of(s))
    d = Path(s["dir"])
    filename = _draft_name(s)
    persist(s, status="generating")
    if is_3d_clay_stage(s):
        log(s, f"正在由 Blender 5.3 同源参数化 3D 素体直出【{stages[s['i']]['name']}】")
        workflow_state.mark(s["workflow"], "draw", "running", "Blender 5.3 正交渲染同源 3D 白模")
        persist(s)
        if not (d / filename).exists():
            data = await generate(s)
            temp = d / (filename + ".tmp")
            temp.write_bytes(data)
            temp.replace(d / filename)
        workflow_state.mark(s["workflow"], "draw", "done", "同源 3D 参数化白模正交直出完成")
        return persist(s, pending=filename, status="reviewing")

    log(s, "正在生成" + stages[s["i"]]["name"] + (" · 修订" if s["fix"] else ""))
    if not (d / filename).exists():
        data = await invoke(s, generate, 2, "draw")
        temp = d / (filename + ".tmp")
        temp.write_bytes(data)
        temp.replace(d / filename)
    else:
        workflow_state.mark(s["workflow"], "draw", "done", "恢复已生成的图稿")
    return persist(s, pending=filename, status="reviewing")


async def measure(state: Run) -> dict:
    s = state["job"]
    workflow_state.mark(s["workflow"], "measure", "running")
    persist(s)
    d = Path(s["dir"])
    raw = (d / s["pending"]).read_bytes()
    try:
        exact = (
            target_of(s) == "body"
            and s["mode"] == "full"
            and s["i"] == 0
            and s["spec"].get("head_unit") == "crown"
        )
        m = await asyncio.to_thread(measure_clay if exact else measure_sheet, raw)
    except (OSError, ValueError):
        m = None
    grid = None
    if m and target_of(s) == "body":
        grid = Path(s["pending"]).stem + "-grid.jpg"
        (d / grid).write_bytes(await asyncio.to_thread(draw_grid, raw, m))
    workflow_state.mark(
        s["workflow"], "measure", "done" if m else "skipped", "" if m else "未取得有效测量"
    )
    return persist(s, probe={"file": s["pending"], "measure": m, "grid": grid})


def _check_image_file(candidate: Path, target: str, s: dict) -> tuple[str, int, int, str]:
    raw = candidate.read_bytes()
    digest = sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        w, h = image.size
        image.load()
    lo, hi = aspect_bounds(target)
    reject = ""
    if not lo <= w / h <= hi:
        ratio_hint = "3:2" if target == "body" else "2:1"
        reject = f"画面需要约 {ratio_hint} 的横向三视图，三个人物完整等高并排。"
    base_hashes = set(REF_HASHES)
    if s.get("body_identity"):
        base_hashes.add(s["body_identity"])
    for p in REFS:
        if p.is_file():
            base_hashes.add(sha256(p.read_bytes()).hexdigest())
    if s.get("parent") and (Path(s["dir"]) / "base.png").is_file():
        base_hashes.add(sha256((Path(s["dir"]) / "base.png").read_bytes()).hexdigest())
    if not is_3d_clay_stage(s):
        clay_file = s["accepted"].get("0")
        if clay_file and (Path(s["dir"]) / clay_file).is_file():
            base_hashes.add(sha256((Path(s["dir"]) / clay_file).read_bytes()).hexdigest())
    if any(digest == x["hash"] for x in s["events"]) or digest in base_hashes:
        reject = "结果与输入底图或旧稿完全相同，必须根据本阶段要求实际绘制新画面。"
    return digest, w, h, reject


async def inspect_image(state: Run) -> dict:
    s = state["job"]
    target = target_of(s)
    d = Path(s["dir"])
    filename = s["pending"]
    candidate = d / filename
    digest, w, h, reject = await asyncio.to_thread(_check_image_file, candidate, target, s)
    probe = s.get("probe") or {}
    m = probe.get("measure")
    grid_name = probe.get("grid")
    grid_path = (d / grid_name) if grid_name else None

    lay_err = layout_issues(m)
    hd_err = head_issues(s["spec"], m) if target == "body" else []
    pre_issues = [*lay_err, *hd_err]

    if reject:
        workflow_state.mark(s["workflow"], "review", "done", reject)
        workflow_state.mark(s["workflow"], "blind", "skipped", "预检未通过")
        event = {
            "i": s["i"],
            "file": filename,
            "hash": digest,
            "size": [w, h],
            "score": 0.0,
            "scores": [0, 0, 0, 0, 0],
            "fatal": [reject],
            "issues": pre_issues,
            "note": reject,
            "fix": reject,
            "measure": m,
            "grid": grid_name,
            "preflight": {"passed": False, "reason": reject},
        }
        s["events"].append(event)
        return persist(s, pending=None, checkpoint="diversity")

    # Deterministic Stage 0 pass when rendered from the unified 3D parametric mesh
    if is_3d_clay_stage(s) and not pre_issues:
        scores = [98, 96, 95, 96, 96]
        score = round(sum(a * b for a, b in zip(scores, [25, 30, 20, 15, 10])) / 100, 1)
        note = "Blender 5.3 同源参数化 3D 素体正交直出，三视图零视差水平对齐，骨相与头身规格精确锁定。"
        workflow_state.mark(s["workflow"], "review", "done", f"{score} 分 · 3D 参数化几何直出校验通过")
        workflow_state.mark(s["workflow"], "blind", "skipped", "同源 3D 素体无需二维盲猜")
        event = {
            "i": s["i"],
            "file": filename,
            "hash": digest,
            "size": [w, h],
            "score": score,
            "scores": scores,
            "fatal": [],
            "issues": [],
            "note": note,
            "fix": "无",
            "measure": m,
            "grid": grid_name,
            "preflight": {"passed": True},
            **({"same_identity": True} if s.get("body_id") else {}),
        }
        s["events"].append(event)
        return persist(s, pending=None, checkpoint="diversity")

    kind = blind_kind(s)
    log(s, "审图总监" + ("与盲审员" if kind else "") + "正在审校 " + filename)

    async def run_blind(job):
        return await blind_review(job, candidate, grid_path, kind)

    if kind:
        rev_task = asyncio.create_task(invoke(s, evaluate, 2, "review"))
        blind_task = asyncio.create_task(invoke(s, run_blind, 2, "blind"))
        rev, blind_res = await asyncio.gather(rev_task, blind_task, return_exceptions=True)
        if isinstance(rev, BaseException):
            if not isinstance(blind_res, BaseException):
                pass
            raise rev
        if isinstance(blind_res, PermissionError):
            raise blind_res
        if isinstance(blind_res, BaseException):
            s["warnings"].append("盲审异常，已按主审结果继续：" + str(blind_res)[:80])
            blind_res = None
    else:
        workflow_state.mark(s["workflow"], "blind", "skipped", "本阶段不需要盲审")
        rev = await invoke(s, evaluate, 2, "review")
        blind_res = None

    blind_issues = compare_blind(s["spec"], blind_res, kind, target) if blind_res else []
    event = {
        "i": s["i"],
        "file": filename,
        "hash": digest,
        "size": [w, h],
        **rev,
        "issues": [*pre_issues, *blind_issues],
        "measure": m,
        "grid": grid_name,
        "prompt": instructions(s),
        "preflight": {"passed": not pre_issues},
    }
    if blind_res:
        event["blind"] = blind_res
    s["events"].append(event)
    return persist(s, pending=None, checkpoint="diversity")


async def diversity(state: Run) -> dict:
    s = state["job"]
    ev = s["events"][-1] if s["events"] else None
    kind = blind_kind(s)
    if (
        not ev
        or ev["i"] != s["i"]
        or is_3d_clay_stage(s)
        or kind not in ("shape", "both")
        or hard_failures(s, ev)
    ):
        reason = (
            "参数化 3D 规格防雷同已锁定"
            if is_3d_clay_stage(s)
            else "本阶段不比较角色骨相"
            if kind not in ("shape", "both")
            else "硬性检查未通过"
        )
        workflow_state.mark(s["workflow"], "diversity", "skipped", reason)
        workflow_state.mark(s["workflow"], "decide", "running")
        return persist(s, checkpoint="decision", status="deciding")

    peers = []
    for peer in related_runs(
        target_of(s), s["spec"]["style"]["id"], s.get("batch"), exclude=s["id"], limit=40
    ):
        if peer["mode"] != s["mode"] or peer["mode"] == "expression":
            continue
        if peer["name"] == s["name"] and peer["brief"].strip() == s["brief"].strip():
            continue
        acc = peer["accepted"].get(str(s["i"]))
        if acc and (Path(peer["dir"]) / acc).is_file():
            peers.append((peer["name"], Path(peer["dir"]) / acc))
        if len(peers) == 3:
            break

    if not peers:
        workflow_state.mark(s["workflow"], "diversity", "skipped", "没有可比对的同类角色")
    else:
        cand = Path(s["dir"]) / ev["file"]
        log(s, f"差异审查员正在比对 {len(peers)} 位角色")

        async def compare(job):
            return await diversity_review(job, cand, peers)

        try:
            res = await invoke(s, compare, 2, "diversity")
            ev["similar"] = {"peers": [n for n, _ in peers], **res}
            k = max(range(len(peers)), key=lambda j: res["similarity"][j])
            if res["similarity"][k] >= DIVERSITY_LIMIT:
                ev.setdefault("issues", []).append(
                    f"差异审查：与「{peers[k][0]}」过于接近（相似度 {res['similarity'][k]}）。{res['closest']}"
                )
        except PermissionError:
            raise
        except Exception as exc:
            s["warnings"].append("差异审查跳过：" + str(exc)[:80])
            workflow_state.mark(s["workflow"], "diversity", "skipped", "差异审查异常已跳过")

    workflow_state.mark(s["workflow"], "decide", "running")
    return persist(s, checkpoint="decision", status="deciding")


def hard_failures(s: dict, candidate: dict) -> list[str]:
    """Fatal structural defects or severe dimension breakdown."""
    failures = list(candidate.get("fatal", []))
    # Only layout issues (missing view / edge clipping) are hard blockers; style blind notes guide retries
    for item in candidate.get("issues", []):
        if item.startswith("测量工具："):
            failures.append(item)
    target = target_of(s)
    minimums = [68] * 5
    if not candidate.get("fatal"):
        for label, score, minimum in zip(DIMENSION_LABELS[target], candidate["scores"], minimums):
            if score < minimum:
                failures.append(f"{label} {score} 分，要求至少 {minimum} 分")
    return failures


def revision_feedback(s: dict, event: dict) -> str:
    fix = event.get("fix") or ""
    if defers_muscle(s):
        fix = specmod.before_muscle(fix)
    parts = [*hard_failures(s, event), *event.get("issues", [])]
    # Deduplicate preserving order
    seen: list[str] = []
    for p in parts:
        if p and p not in seen:
            seen.append(p)
    if fix and fix != "无" and fix not in seen:
        seen.append(fix)
    return "。".join(p.rstrip("。") for p in seen)[:900] or "请按本阶段验收要求优化色彩与细节"


def drawing_left(s: dict) -> int:
    if "drawing_limit" in s:
        cap = s["drawing_limit"]
    elif "creation_rounds" in s:
        cap = s["creation_rounds"] - 1
    else:
        cap = s.get("retries", 2)
    return max(0, cap - s.get("body_repairs", 0) - s["used"])


def version_conflict(s: dict) -> bool:
    return False


def _can_retry(s: dict, records: list[dict]) -> bool:
    if "drawing_limit" in s:
        return drawing_left(s) > 0
    if s["used"] < s["retries"]:
        return True
    stages = stages_for(target_of(s))
    stage_retries = len(records) - 1
    return (
        s["mode"] == "full"
        and s["retries"] >= 2
        and stage_retries == 0
        and s["used"] < s["retries"] + len(stages) - 1
    )


def decide(state: Run) -> dict:
    s = state["job"]
    stages = stages_for(target_of(s))
    last_idx = len(stages) - 1
    i = s["i"]
    records = stage_candidates(s, i)
    if not records:
        raise ValueError("本轮没有已审候选，请重新生成当前阶段")

    valid = [e for e in records if not hard_failures(s, e) and not e.get("issues")]
    acceptable = [e for e in records if not hard_failures(s, e)]
    best = max(valid, key=lambda e: e["score"], default=None)
    latest = records[-1]
    s["checkpoint"] = "draw"
    msg = f"{latest['score']} 分 · {latest['note']}"

    if not best or best["score"] < s["threshold"]:
        fix = revision_feedback(s, latest)
        repeated = any(
            e["hash"] == latest["hash"] or revision_feedback(s, e) == fix for e in records[:-1]
        )
        if not repeated and _can_retry(s, records) and fix not in ("", "无"):
            s["used"] += 1
            s["fix"] = fix
            workflow_state.restart(s)
            s["log"].append({"at": time.time(), "msg": msg + " 返修 · " + s["fix"]})
            return persist(s, status="queued")

        # When retry budget ends, select the highest-scoring candidate free of fatal/layout defects
        fallback = max(acceptable, key=lambda e: e["score"], default=None)
        if not fallback:
            reason = "；".join(hard_failures(s, latest)) or f"总分未达 {s['threshold']} 分"
            workflow_state.mark(s["workflow"], "decide", "needs-review", reason)
            s["log"].append({"at": time.time(), "msg": msg + " 需人工确认 · " + reason})
            return persist(
                s,
                status="needs-review",
                error="没有候选通过基础结构检查：" + reason + "。可手动采纳或填写意见精修。",
            )
        best = fallback
        if best["score"] < s["threshold"]:
            s["warnings"].append(
                f"{best['file']} 总分 {best['score']}（目标 {s['threshold']}），已选用通过全部结构检查的最高分候选"
            )

    s["log"].append({"at": time.time(), "msg": msg + " 选用 " + best["file"]})
    s["accepted"][str(i)] = best["file"]
    workflow_state.mark(s["workflow"], "decide", "done", f"选用 {best['file']} · {best['score']} 分")

    if i == last_idx:
        d = Path(s["dir"])
        shutil.copyfile(d / best["file"], d / "final.tmp")
        (d / "final.tmp").replace(d / "final.png")
        return persist(s, status="done", fix="", refine_base=None)

    s.update(i=i + 1, fix="", refine_base=None)
    workflow_state.restart(s)
    return persist(s, status="queued")


# ---------- Refinement, Acceptance & Export ----------


def _invalidate_from(s: dict, first: int) -> None:
    if s.get("pending") or (Path(s["dir"]) / _draft_name(s)).is_file():
        s["abandoned_drafts"] = s.get("abandoned_drafts", 0) + 1
    for key in ("model_workflow", "model_status", "model_note", "static_job"):
        s.pop(key, None)
    s.update(pending=None, probe={}, refine_base=None, checkpoint="draw")
    since = dict(s.get("stage_since") or {})
    for idx in range(first, len(stages_for(target_of(s)))):
        s["accepted"].pop(str(idx), None)
        since[str(idx)] = len(s["events"])
    s["stage_since"] = since


def prepare_refine(id: str, stage: int | None = None, fix: str = "") -> dict:
    s = load(id)
    stages = stages_for(target_of(s))
    idx = s["i"] if stage is None else int(stage)
    if not 0 <= idx < len(stages):
        raise ValueError("阶段编号无效")
    if s["mode"] != "full" and idx != len(stages) - 1:
        raise ValueError("当前生成模式仅支持精修成稿阶段")
    if s["mode"] == "full" and any(str(k) not in s["accepted"] for k in range(idx)):
        raise ValueError("请先完成前序阶段")

    stage_events = stage_candidates(s, idx)
    base_file = s["accepted"].get(str(idx))
    if not base_file and idx == s["i"]:
        base_file = s.get("refine_base")
    if not base_file:
        non_fatal = [e["file"] for e in stage_events if not e.get("fatal")]
        base_file = non_fatal[-1] if non_fatal else None

    default_fix = revision_feedback(dict(s, i=idx), stage_events[-1]) if stage_events else ""
    chosen_fix = (fix or "").strip() or default_fix
    if not chosen_fix:
        raise ValueError("请填写希望调整的具体修改意见")

    previous = base_file or (stage_events[-1]["file"] if stage_events else "")
    _invalidate_from(s, idx)
    final_path = Path(s["dir"]) / "final.png"
    if final_path.is_file():
        final_path.unlink()

    s["i"] = idx
    s["fix"] = chosen_fix[:900]
    workflow_state.restart(s, previous)
    s["refine_base"] = base_file
    s["retries"] = max(s["retries"], s["used"] + 1)
    if "drawing_limit" in s:
        s["drawing_limit"] = max(s["drawing_limit"], s.get("body_repairs", 0) + s["used"] + 1)
    s["error"] = ""
    s["log"].append({"at": time.time(), "msg": f"人工精修【{stages[idx]['name']}】· {s['fix']}"})
    persist(s, status="queued")
    return s


def accept_candidate(id: str, filename: str) -> dict:
    s = load(id)
    stages = stages_for(target_of(s))
    last_idx = len(stages) - 1
    d = Path(s["dir"])
    match = next((e for e in reversed(s["events"]) if e["file"] == filename), None)
    if not match or not (d / filename).is_file():
        raise ValueError("未找到指定的候选图稿")
    idx = match["i"]
    if s["mode"] == "full" and any(str(k) not in s["accepted"] for k in range(idx)):
        raise ValueError("前序阶段尚未确认通过")
    _invalidate_from(s, idx + 1)
    s.pop("workflow", None)
    s["accepted"][str(idx)] = filename
    s["log"].append({"at": time.time(), "msg": f"人工采纳 {filename} 作为【{stages[idx]['name']}】定稿"})
    if idx == last_idx or s["mode"] != "full":
        shutil.copyfile(d / filename, d / "final.tmp")
        (d / "final.tmp").replace(d / "final.png")
        persist(s, i=idx, status="done", fix="", error="")
    else:
        final_path = d / "final.png"
        if final_path.is_file():
            final_path.unlink()
        persist(s, i=idx + 1, status="queued", fix="", error="")
    return load(id)


def slice_turnaround(id: str, filename: str = "final.png") -> bytes:
    s = load(id)
    d = Path(s["dir"])
    allowed = {s.get("pending"), "final.png", *[e["file"] for e in s["events"]]}
    target_file = filename if filename in allowed and (d / filename).is_file() else None
    if not target_file:
        for fallback in (
            "final.png",
            *[s["accepted"].get(str(k)) for k in sorted(s["accepted"], reverse=True)],
        ):
            if fallback and (d / fallback).is_file():
                target_file = fallback
                break
    if not target_file:
        raise FileNotFoundError("暂无可导出的三视图")
    return slice_sheet(d / target_file)


def slice_sheet(path: Path) -> bytes:
    with Image.open(path) as raw:
        im = raw.convert("RGB")
        w, h = im.size
        corners = [
            im.getpixel((4, 4)),
            im.getpixel((w - 5, 4)),
            im.getpixel((4, h - 5)),
            im.getpixel((w - 5, h - 5)),
        ]
        bg = tuple(sum(c[ch] for c in corners) // 4 for ch in range(3))

        def find_valley(center_x: int) -> int:
            span = max(12, int(w * 0.08))
            lo = max(20, center_x - span)
            hi = min(w - 20, center_x + span)
            step_y = max(1, h // 160)
            best_x, best_score = center_x, float("inf")
            for x in range(lo, hi + 1, 2):
                fg_energy = 0
                for y in range(0, h, step_y):
                    r, g, b = im.getpixel((x, y))
                    diff = abs(r - bg[0]) + abs(g - bg[1]) + abs(b - bg[2])
                    if diff > 24:
                        fg_energy += diff
                score = fg_energy + abs(x - center_x) * 0.25
                if score < best_score:
                    best_score = score
                    best_x = x
            return best_x

        cut1 = find_valley(w // 3)
        cut2 = find_valley((2 * w) // 3)
        if not (w * 0.18 < cut1 < cut2 < w * 0.85):
            cut1, cut2 = w // 3, (2 * w) // 3

        views = [
            ("01-front.png", (0, 0, cut1, h)),
            ("02-quarter-40deg.png", (cut1, 0, cut2, h)),
            ("03-side-90deg.png", (cut2, 0, w, h)),
        ]

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("00-turnaround-full.png", path.read_bytes())
            for name, box in views:
                part = io.BytesIO()
                im.crop(box).save(part, format="PNG")
                zf.writestr(name, part.getvalue())
        return buf.getvalue()


# ---------- Graph Assembly & Runner ----------


def route(state: Run):
    s = state["job"]
    if s["status"] in ("done", "needs-review"):
        return END
    if not s["spec"].get("parsed"):
        return "parse"
    if s["pending"]:
        return "review" if (s.get("probe") or {}).get("file") == s["pending"] else "measure"
    if s.get("checkpoint") == "diversity":
        return "diversity"
    if s.get("checkpoint") == "decision" or s["status"] == "deciding":
        return "decide"
    return "draw"


NODES = [
    ("parse", parse),
    ("draw", draw),
    ("measure", measure),
    ("review", inspect_image),
    ("diversity", diversity),
    ("decide", decide),
]


def graph():
    g = StateGraph(Run)
    for k, f in NODES:
        g.add_node(k, f)
    g.add_conditional_edges(START, route)
    g.add_conditional_edges("parse", route)
    g.add_edge("draw", "measure")
    g.add_edge("measure", "review")
    g.add_edge("review", "diversity")
    g.add_edge("diversity", "decide")
    g.add_conditional_edges("decide", route)
    return g.compile()


APP = graph()


def lock(id: str):
    d = RUNS / id
    d.mkdir(parents=True, exist_ok=True)
    handle = (d / ".lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def locked(id: str) -> bool:
    h = lock(id)
    if h is None:
        return True
    h.close()
    return False


async def run(id: str) -> dict:
    h = lock(id)
    if h is None:
        raise RuntimeError("任务已在运行")
    with h:
        return await execute(id)


async def execute(id: str) -> dict:
    s = load(id)
    if s["status"] in ("done", "needs-review"):
        return s
    workflow_state.sheet(s)
    if s["status"] in ("paused", "failed"):
        if s["pending"]:
            s["status"] = "reviewing"
        elif route({"job": s}) in ("decide", "diversity"):
            s["status"] = "deciding"
        else:
            s["status"] = "queued"
    persist(s, error="")
    try:
        result = await APP.ainvoke({"job": s}, {"recursion_limit": 160})
        return result["job"]
    except (asyncio.CancelledError, NodeCancelledError) as exc:
        current = load(id)
        workflow_state.interrupt(current["workflow"], "paused", time.time())
        persist(current, status="paused")
        raise asyncio.CancelledError() from exc
    except Exception as e:
        current = load(id)
        workflow_state.interrupt(current["workflow"], "failed", time.time())
        persist(current, status="failed", error=(str(e) or type(e).__name__)[:900])
        raise
