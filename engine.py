"""LangGraph workflow with a durable local journal for every completed operation."""

import asyncio
import io
import json
import os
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

from artist import (
    DEFAULT_TARGET,
    PIPELINES,
    REF_HASHES,
    REFS,
    ROOT,
    STAGES,
    aspect_bounds,
    evaluate,
    generate,
    instructions,
    stages_for,
    target_of,
)

RUNS = ROOT / "runs"


class Run(TypedDict):
    job: dict


def persist(s, **updates):
    s.update(updates, updated=time.time())
    d = Path(s.get("dir") or (RUNS / s["id"]))
    s["dir"] = str(d)
    dest = d / "run.json"
    payload = {k: v for k, v in s.items() if k != "dir"}
    scratch = d / f".run.{uuid.uuid4().hex[:8]}.tmp"
    scratch.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    scratch.replace(dest)
    return {"job": s}


def create(
    brief,
    mode="full",
    name="新角色",
    retries=2,
    threshold=90,
    target=DEFAULT_TARGET,
):
    if (
        not brief.strip()
        or len(brief) > 2200
        or mode not in ("full", "direct", "expression")
        or target not in PIPELINES
    ):
        raise ValueError("请核对角色描述、创作对象和生成模式")
    if not (0 <= retries <= 5 and 75 <= threshold <= 98):
        raise ValueError("审图设置超出范围")
    stages = stages_for(target)
    id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    d = RUNS / id
    d.mkdir(parents=True)
    s = {
        "id": id,
        "name": name,
        "brief": brief,
        "dir": str(d),
        "target": target,
        "mode": mode,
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
    persist(s)
    return id


def load(id):
    if not id or Path(id).name != id or id.startswith("."):
        raise ValueError("任务编号错误")
    d = RUNS / id
    s = json.loads((d / "run.json").read_text())
    # Backward compatibility: pre-upgrade runs without 'target' are 4-stage head runs
    target = s.get("target") if s.get("target") in PIPELINES else "head"
    return dict(s, target=target, refine_base=s.get("refine_base"), dir=str(d))


def log(s, msg):
    stream = sys.stderr if os.getenv("GALATEA_JSON_STDERR") else sys.stdout
    print(s["name"], msg, file=stream, flush=True)
    s["log"].append({"at": time.time(), "msg": msg})
    persist(s)


async def invoke(s, fn, n):
    for attempt in range(n):
        try:
            return await fn(s)
        except PermissionError:
            raise
        except (RuntimeError, TimeoutError, OSError, ValueError) as e:
            if (
                attempt + 1 == n
                or "limit" in str(e).lower()
                or "quota" in str(e).lower()
            ):
                raise
            log(s, f"通信异常，准备重试。{str(e)[:140]}")
            await asyncio.sleep(4 * (attempt + 1))


async def draw(state: Run):
    s = state["job"]
    stages = stages_for(target_of(s))
    d = Path(s["dir"])
    filename = f"{len(s['events']) + 1:02}-{stages[s['i']]['id']}.png"
    persist(s, status="generating")
    log(s, "正在生成" + stages[s["i"]]["name"] + (" · 修订" if s["fix"] else ""))
    if not (d / filename).exists():
        data = await invoke(s, generate, 2)
        temp = d / (filename + ".tmp")
        temp.write_bytes(data)
        temp.replace(d / filename)
    return persist(s, pending=filename, status="reviewing")


def _check_image_file(candidate: Path, target: str, s: dict):
    raw = candidate.read_bytes()
    digest = sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        w, h = image.size
        image.load()
    if s.get("mode") == "expression" and not (Path(s["dir"]) / "base.png").is_file():
        pass
    lo, hi = aspect_bounds(target)
    reject = ""
    if not lo <= w / h <= hi:
        ratio_hint = "3比2（或横向宽幅）" if target == "body" else "2比1（或横向宽幅）"
        reject = f"画面需要约{ratio_hint}的横向三视图，三个人物完整等高并排。"
    base_hashes = set(REF_HASHES)
    for p in REFS:
        if p.is_file():
            base_hashes.add(sha256(p.read_bytes()).hexdigest())
    if s.get("parent") and (Path(s["dir"]) / "base.png").is_file():
        base_hashes.add(sha256((Path(s["dir"]) / "base.png").read_bytes()).hexdigest())
    if any(digest == x["hash"] for x in s["events"]) or digest in base_hashes:
        reject = "结果与输入底图或旧稿完全相同，必须根据本阶段要求实际编辑生成新画面。"
    return digest, w, h, reject


async def inspect_image(state: Run):
    s = state["job"]
    target = target_of(s)
    persist(s, status="reviewing")
    log(s, "独立审图 · " + s["pending"])
    candidate = Path(s["dir"]) / s["pending"]
    digest, w, h, reject = await asyncio.to_thread(_check_image_file, candidate, target, s)
    if reject:
        report = {
            "score": 0,
            "scores": [0] * 5,
            "note": reject,
            "fix": reject,
            "fatal": [reject],
        }
    else:
        report = await invoke(s, evaluate, 3)
    event = dict(
        i=s["i"],
        file=s["pending"],
        hash=digest,
        size=[w, h],
        prompt=instructions(s),
        **report,
    )
    s["events"].append(event)
    return persist(
        s,
        status="deciding",
        pending=None,
        refine_base=None,
        checkpoint="decision",
    )


def _meets_quality_gate(s, candidate):
    if not candidate or candidate["score"] < s["threshold"]:
        return False
    scores = candidate["scores"]
    # Stage 0 hard gate: bone/body distinctiveness (scores[1]) MUST strictly reach threshold (cannot be averaged out!)
    if s["mode"] == "full" and s["i"] == 0:
        if scores[1] < s["threshold"]:
            return False
    # Final stage hard gate: muscle/expression delivery (scores[3]) must also be strong
    stages = stages_for(target_of(s))
    if s["i"] == len(stages) - 1:
        if scores[3] < max(80, s["threshold"] - 4):
            return False
    return True


def _can_retry(s, records):
    if s["used"] < s["retries"]:
        return True
    # Prevent early stages from starving later stages of basic 1-retry fault tolerance in full mode
    stages = stages_for(target_of(s))
    stage_retries = len(records) - 1
    if (
        s["mode"] == "full"
        and s["retries"] >= 2
        and stage_retries == 0
        and s["used"] < s["retries"] + len(stages) - 1
    ):
        return True
    return False


def decide(state: Run):
    s = state["job"]
    stages = stages_for(target_of(s))
    last_idx = len(stages) - 1
    i = s["i"]
    since = (s.get("stage_since") or {}).get(str(i), 0)
    records = [e for idx, e in enumerate(s["events"]) if e["i"] == i and idx >= since]
    if not records:
        records = [e for e in s["events"] if e["i"] == i]
    valid = [
        (idx, e)
        for idx, e in enumerate(records)
        if not e["fatal"] and min(e["scores"]) >= 68
    ]
    best_pair = max(
        valid,
        key=lambda pair: (_meets_quality_gate(s, pair[1]), pair[1]["score"], pair[0]),
        default=None,
    )
    best = best_pair[1] if best_pair else None
    latest = records[-1]
    s["checkpoint"] = "draw"
    msg = f"{latest['score']} 分 · {latest['note']}"
    if not _meets_quality_gate(s, best):
        if _can_retry(s, records):
            s["used"] += 1
            s["fix"] = " ".join(latest["fatal"] + [latest["fix"]])[:900]
            s["log"].append({"at": time.time(), "msg": msg + " 返修 · " + s["fix"]})
            return persist(s, status="queued")
        if not best:
            s["log"].append({"at": time.time(), "msg": msg})
            return persist(
                s,
                status="needs-review",
                error="返修次数用完且没有通过基本检查的候选。已保留全部图稿，可手动选用或输入意见继续精修。",
            )
        s["warnings"].append(
            f"{best['file']} 未达 {s['threshold']} 分（或骨相/体态单项待加强），已选用无严重问题的最高分候选"
        )
    s["log"].append({"at": time.time(), "msg": msg + " 选用 " + best["file"]})
    s["accepted"][str(i)] = best["file"]
    if i == last_idx:
        d = Path(s["dir"])
        shutil.copyfile(d / best["file"], d / "final.tmp")
        (d / "final.tmp").replace(d / "final.png")
        return persist(s, status="done", fix="", refine_base=None)
    return persist(s, i=i + 1, status="queued", fix="", refine_base=None)


def prepare_refine(id: str, stage: int | None = None, fix: str = ""):
    s = load(id)
    stages = stages_for(target_of(s))
    idx = s["i"] if stage is None else int(stage)
    if not 0 <= idx < len(stages):
        raise ValueError("阶段编号无效")
    if s["mode"] != "full" and idx != len(stages) - 1:
        raise ValueError("当前生成模式仅支持精修成稿阶段")
    if s["mode"] == "full" and any(str(k) not in s["accepted"] for k in range(idx)):
        raise ValueError("请先完成前序阶段")

    stage_events = [e for e in s["events"] if e["i"] == idx]
    base_file = None
    if not (s["mode"] == "full" and idx == 0):
        base_file = s["accepted"].get(str(idx))
        if not base_file:
            non_fatal = [e["file"] for e in stage_events if not e.get("fatal")]
            base_file = non_fatal[-1] if non_fatal else None

    default_fix = ""
    if stage_events:
        last = stage_events[-1]
        default_fix = " ".join(last.get("fatal", []) + [last.get("fix", "")]).strip()
    chosen_fix = (fix or "").strip() or default_fix
    if not chosen_fix:
        raise ValueError("请填写希望调整的具体修改意见")

    for k in list(s["accepted"]):
        if int(k) >= idx:
            s["accepted"].pop(k, None)
    final_path = Path(s["dir"]) / "final.png"
    if final_path.is_file():
        final_path.unlink()

    s["i"] = idx
    s["fix"] = chosen_fix[:900]
    s["refine_base"] = base_file
    stage_since = dict(s.get("stage_since") or {})
    stage_since[str(idx)] = len(s["events"])
    s["stage_since"] = stage_since
    s["retries"] = max(s["retries"], s["used"] + 1)
    s["checkpoint"] = "draw"
    s["error"] = ""
    s["log"].append(
        {"at": time.time(), "msg": f"人工精修【{stages[idx]['name']}】· {s['fix']}"}
    )
    persist(s, status="queued")
    return s


def accept_candidate(id: str, filename: str):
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
    for k in list(s["accepted"]):
        if int(k) > idx:
            s["accepted"].pop(k, None)
    s["accepted"][str(idx)] = filename
    s["log"].append(
        {"at": time.time(), "msg": f"人工采纳 {filename} 作为【{stages[idx]['name']}】定稿"}
    )
    if idx == last_idx or s["mode"] != "full":
        shutil.copyfile(d / filename, d / "final.tmp")
        (d / "final.tmp").replace(d / "final.png")
        persist(
            s,
            i=idx,
            status="done",
            fix="",
            error="",
            pending=None,
            refine_base=None,
            checkpoint="draw",
        )
    else:
        final_path = d / "final.png"
        if final_path.is_file():
            final_path.unlink()
        persist(
            s,
            i=idx + 1,
            status="queued",
            fix="",
            error="",
            pending=None,
            refine_base=None,
            checkpoint="draw",
        )
    return load(id)


def slice_turnaround(id: str, filename: str = "final.png") -> bytes:
    """Split a 3-view horizontal sheet into height-locked front / 40-deg / side PNGs in a ZIP."""
    s = load(id)
    d = Path(s["dir"])
    allowed = {s.get("pending"), "final.png", *[e["file"] for e in s["events"]]}
    target_file = filename if filename in allowed and (d / filename).is_file() else None
    if not target_file:
        for fallback in ("final.png", *[s["accepted"].get(str(k)) for k in sorted(s["accepted"], reverse=True)]):
            if fallback and (d / fallback).is_file():
                target_file = fallback
                break
    if not target_file:
        raise FileNotFoundError("暂无可导出的三视图")

    with Image.open(d / target_file) as raw:
        im = raw.convert("RGB")
        w, h = im.size
        # Sample studio background color from corners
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
                # Slight tie-breaker preferring near-third split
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
            zf.writestr("00-turnaround-full.png", (d / target_file).read_bytes())
            for name, box in views:
                part = io.BytesIO()
                im.crop(box).save(part, format="PNG")
                zf.writestr(name, part.getvalue())
        return buf.getvalue()


def route(state: Run):
    s = state["job"]
    if s["status"] in ("done", "needs-review"):
        return END
    if s["pending"]:
        return "review"
    if s.get("checkpoint") == "decision" or s["status"] == "deciding":
        return "decide"
    return "draw"


def graph():
    g = StateGraph(Run)
    for k, f in [("draw", draw), ("review", inspect_image), ("decide", decide)]:
        g.add_node(k, f)
    g.add_conditional_edges(START, route)
    g.add_edge("draw", "review")
    g.add_edge("review", "decide")
    g.add_conditional_edges("decide", route)
    return g.compile()


APP = graph()


def lock(id):
    import fcntl

    d = RUNS / id
    handle = (d / ".lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle
    except BlockingIOError:
        handle.close()
        return None


def locked(id):
    h = lock(id)
    if h is None:
        return True
    h.close()
    return False


async def run(id):
    h = lock(id)
    if h is None:
        raise RuntimeError("任务已在运行")
    with h:
        return await execute(id)


async def execute(id):
    s = load(id)
    if s["status"] in ("done", "needs-review"):
        return s
    persist(s, error="")
    try:
        result = await APP.ainvoke({"job": s}, {"recursion_limit": 56})
        return result["job"]
    except (asyncio.CancelledError, NodeCancelledError) as exc:
        persist(load(id), status="paused")
        raise asyncio.CancelledError() from exc
    except Exception as e:
        current = load(id)
        persist(current, status="failed", error=(str(e) or type(e).__name__)[:900])
        raise
