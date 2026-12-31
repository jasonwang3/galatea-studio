"""LangGraph workflow with a durable local journal for every completed operation."""

import asyncio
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
from bridge import EmptyArbitration
import clay_study
import body_face
import cranial_fit
import drawing_plan
import sheet_guard
import sheet_arbitration
import spec as specmod
import workflow_state
from agents import (
    age_pair,
    age_veto,
    DIVERSITY_LIMIT,
    blind_review,
    compare_blind,
    verify_regions,
    eyelid_evidence,
    diversity_review,
    version_review,
    head_issues,
    parse_brief,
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
    paired_run,
    renders_style,
    stage_candidates,
    stages_for,
    target_of,
)
from proportion import draw_grid, layout_issues, measure_sheet, measure_clay

RUNS = specmod.DATA_ROOT / "runs"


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


def _history(target,exclude,window=None):
    for p in sorted(RUNS.glob("????????-??????-????????/run.json"), reverse=True)[:window]:
        if p.parent.name == exclude:
            continue
        try:
            r = load(p.parent.name)
        except (FileNotFoundError, ValueError, KeyError):
            continue
        if target_of(r)==target:
            yield r


def related_runs(target, style_id, batch=None, exclude=None, limit=6):
    """Recent peers for diversity, or lazy full history for an identity lookup."""
    if limit is None:
        return (r for r in _history(target,exclude) if r["spec"]["style"]["id"]==style_id)
    same_batch, same_style = [], []
    for r in _history(target,exclude,80):
        if batch and r.get("batch") == batch:
            same_batch.append(r)
        elif r["spec"]["style"]["id"] == style_id:
            same_style.append(r)
    return (same_batch + same_style)[:limit]


def _job_id():
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]


def create(
    brief,
    mode="full",
    name="新角色",
    retries=2,
    threshold=90,
    target=DEFAULT_TARGET,
    spec=None,
    batch=None,
    body_identity: Path | None = None,
    paired=False,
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
    if paired and (target != "body" or mode == "expression"):
        raise ValueError("成套生成需从全身开始，支持分阶段精修和快速成稿")
    id = _job_id()
    style_id = specmod.resolve_choices(spec,brief)["style"]
    avoid = [r["spec"]["traits"] for r in related_runs(target, style_id, batch)]
    character = specmod.build(spec, brief, int(id[-8:], 16), avoid)
    return _init_job(id, brief, mode, name, retries, threshold, target, character, batch,
                     body_identity, paired=paired)


def _init_job(id, brief, mode, name, retries, threshold, target, character, batch,
              body_identity, *, paired=False, body_id=None):
    stages = stages_for(target)
    if body_identity is not None:
        if target != "head" or mode == "expression":
            raise ValueError("全身身份参考仅用于新建头部三视图")
        identity = body_identity.read_bytes()
    d = RUNS / id
    # A crash before run.json was committed can leave just the reference file.
    d.mkdir(parents=True, exist_ok=body_id is not None)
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
    if body_identity is not None:
        (d / "identity.png").write_bytes(identity)
        s["body_identity"] = sha256(identity).hexdigest()
    if paired:
        if mode=="full":
            s["face_screen"]=1
        s.update(head_pending=True, head_id=_job_id(), head_retries=retries)
    if body_id:
        s["body_id"] = body_id
    persist(s)
    return id


def prepare_paired_head(body):
    """Hand off the accepted pixels and the resolved spec, including all automatic choices."""
    if target_of(body) != "body" or body["status"] != "done" or not body.get("head_pending"):
        raise ValueError("请先完成本次成套任务的全身定稿")
    head_id = body["head_id"]
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", head_id):
        raise ValueError("对应的头部任务编号无效")
    final = Path(body["dir"]) / "final.png"
    accepted = body["accepted"][str(len(PIPELINES["body"]) - 1)]
    digest = next(e["hash"] for e in body["events"] if e["file"] == accepted)
    if sha256(final.read_bytes()).hexdigest() != digest:
        raise ValueError("全身定稿与已采纳图稿不一致，头部生成已暂停")
    # The child may already exist if the app exited between the two journal writes.
    if (RUNS / head_id / "run.json").exists():
        head = load(head_id)
        if head.get("body_id") != body["id"] or head.get("body_identity") != digest:
            raise ValueError("头部任务与全身定稿不匹配")
    else:
        _init_job(head_id, body["brief"], body["mode"], body["name"], body["head_retries"],
                  body["threshold"], "head", dict(body["spec"], parsed=True), body["batch"],
                  final, body_id=body["id"])
        head = load(head_id)
    limits = {k: body[k] for k in ("model_repairs", "static_rounds") if k in body and k not in head}
    if paired_run(body) and not paired_run(head):
        key = "drawing_limit" if "drawing_limit" in body else "creation_rounds"
        limits.update({key: body[key]}, body_repairs=body["used"])
    # Carry measured ratios from the accepted clay only, never a rejected head.
    if (body["mode"]=="full" and "drawing_limit" in body and not head.get("events")
            and not head.get("pending") and "body_clay" not in head):
        _,path,stamp=_qualified_reference(body,0)
        limits["head_registration"]=3
        limits["finding_scope"]=2
        limits["plane_registration"]=1
        limits["plane_feedback"]=1
        limits["contact_registration"]=1
        limits["construction_registration"]=1
        limits["cartilage_registration"]=2
        limits["canthus_registration"]=1
        limits["corner_join"]=1
        limits["jaw_registration"]=1
        limits["orbit_registration"]=1
        limits["face_frame_version"]=1
        limits["vault_registration"]=1
        limits["age_evidence_version"]=1
        limits["brow_registration"]=1
        clay=cranial_fit.snapshot(dict(head,**limits),path,stamp)
        limits["body_clay"]=clay
        _,event=_accepted_image(body,0)
        screen=event.get("face_screen",{})
        if screen.get("panel"):
            if (screen["panel"].get("source")!=stamp or screen.get("veto")
                    or screen["panel"]["sha256"]!=clay.get("head_views",{}).get("sha256")):
                raise ValueError("面部盲审和头部身份底图不一致，停止传递白模")
            body_face.verify(body,event)
            limits["body_face_source"]=dict(body=body["id"],source=stamp,panel=screen["panel"]["sha256"])
        proof=event.get("local_edit",{})
        if proof.get("contour"):
            if proof.get("output")!=stamp:
                raise ValueError("颏部测量与已采纳白模不一致")
            limits["chin_target"]=dict(proof["contour"]["after"],source=stamp)
        elif clay.get("chin"):
            limits["chin_target"]=dict(clay["chin"],source=stamp)
        if "chin_target" in limits and (opening:=clay.get("sample",{}).get("opening")):
            limits["eye_target"]=dict(opening=opening,source=stamp)
    if limits:
        persist(head, **limits)
    persist(body, head_pending=False, error="")
    return head_id


def load(id):
    if not id or Path(id).name != id or id.startswith("."):
        raise ValueError("任务编号错误")
    d = RUNS / id
    s = json.loads((d / "run.json").read_text())
    # The identity receipt has exactly two fields. Migrate the initial
    # nested measurement without changing the reference or review event.
    receipt=s.get("design_reference") or {}
    if "measured" in receipt:
        s["design_measurement"]=receipt.pop("measured")
    # Backward compatibility: pre-upgrade runs without 'target' are 4-stage head runs
    target = s.get("target") if s.get("target") in PIPELINES else "head"
    # Older unfinished refinements only recorded the boundary for the edited stage.
    if since := s.get("stage_since"):
        start = 0
        for i in range(len(stages_for(target))):
            start = max(start, since.get(str(i), 0))
            if start:
                since[str(i)] = start
    if "spec" not in s:
        # Pre-style runs: rebuild a spec from the brief so prompts stay well-formed
        seed = int(sha256(id.encode()).hexdigest()[:8], 16)
        legacy = {"style":specmod.LIB["default_style"], "head_count":"9"}
        s["spec"] = dict(specmod.build(legacy, s.get("brief", ""), seed), parsed=True,head_unit="studio")
    return dict(
        s,
        target=target,
        refine_base=s.get("refine_base"),
        probe=s.get("probe") or {},
        dir=str(d),
    )


def log(s, msg):
    stream = sys.stderr if os.getenv("GALATEA_JSON_STDERR") else sys.stdout
    print(s["name"], msg, file=stream, flush=True)
    s["log"].append({"at": time.time(), "msg": msg})
    persist(s)


def _draft_name(s):
    number = len(s["events"]) + s.get("abandoned_drafts", 0) + 1
    stage = stages_for(target_of(s))[s["i"]]
    return f"{number:02}-{stage['id']}.png"


async def invoke(s, fn, n, node):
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
                file = s.get("reviewing_version") or (s.get("probe") or {}).get("file")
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
            await asyncio.sleep(4 * (attempt + 1))
        else:
            workflow_state.mark(graph, node, "done")
            # The other reviewer may still be running.
            if node in ("review", "blind"):
                persist(s)
            return result


async def parse(state: Run):
    """设定解析员: read the brief into structured fields the user left on auto."""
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
        s["warnings"].append("设定解析失败，已按关键词与防雷同随机特征继续：" + str(e)[:80])
    peers = related_runs(target_of(s), sp["style"]["id"], s.get("batch"), exclude=s["id"])
    character = specmod.merge_parsed(sp, parsed, [r["spec"]["traits"] for r in peers])
    s["spec"] = character
    log(s, "角色规格 · " + specmod.summary(character))
    return persist(s, status="queued")


async def draw(state: Run):
    s = state["job"]
    stages = stages_for(target_of(s))
    d = Path(s["dir"])
    filename = _draft_name(s)
    if blind_kind(s) in ("shape","both"):
        original = _prior_version(s)
        if original:
            source, path, stamp = original
            snapshot = d/"design-reference.png"
            if not snapshot.exists():
                shutil.copyfile(path, snapshot)
            if sha256(snapshot.read_bytes()).hexdigest()!=stamp:
                raise ValueError("身份参照已变更，停止生成")
            s["design_reference"] = dict(source=source, sha256=stamp)
            s.pop("design_measurement",None)
            # A repeated design is not a second authorization to expand an
            # already measured chin. Trust only proof for the accepted bytes.
            peer=load(source)
            if target_of(s)=="body":
                # An approved silhouette remains the scale reference on
                # recreation. A new convention cannot resize it retroactively.
                s["spec"]["head_unit"]=peer["spec"].get("head_unit","studio")
            accepted=peer["accepted"].get(str(s["i"]))
            record=next((e for e in peer["events"] if e["file"]==accepted and e["hash"]==stamp),{})
            proof=record.get("local_edit",{})
            if proof.get("output")==stamp and proof.get("contour",{}).get("after"):
                s["design_measurement"]=proof["contour"]["after"]
            if body_face.enabled(s) and not stage_candidates(s,0) and not (d/filename).exists():
                signal=await asyncio.to_thread(_body_warning,s,peer)
                if s.get("head_warning") and signal!=s["head_warning"]:
                    raise ValueError("同角色头部复核依据发生变化")
                if signal:
                    s["head_warning"]=signal
                    log(s,"同角色头部反复低估年龄，全身白模先复核本人颧颌转面")
    if "drawing_limit" in s:
        history = stage_candidates(s,s["i"])
        edit = sheet_guard.plan(s, history)
        if edit and edit.get("skin_lock") and not history:
            await asyncio.to_thread(drawing_plan.check,s,edit)
        if edit and history and (edit.get("facial_planes") or edit.get("operations") or history[-1].get("repair_check",{}).get("plan_hash")):
            await asyncio.to_thread(drawing_plan.check,s,edit)
            if edit["plan_hash"]!=history[-1].get("repair_check",{}).get("plan_hash"):
                raise ValueError("生成前审核指令或几何参数发生变化")
        if history:
            sheet_guard.veto_plan(s,history[-1],edit)
        if sheet_guard.lost_lock(history,edit):
            raise ValueError("不能继承已锁定的几何参数，停止无约束重绘")
        if edit:
            if edit.get("geometry_lock"):
                sheet_guard.source(s,edit["geometry_lock"])
            s["local_edit"] = edit
        else:
            s.pop("local_edit",None)
        if (drawing_plan.typed(s) and not history and not edit and not s.get("design_reference")
                and not (d/filename).exists() and "head_calibration" not in s):
            s["head_calibration"]=await asyncio.to_thread(_head_calibration,s)
            if keys:=s["head_calibration"].get("actions"):
                basis="上次首稿与已核验的同角色两稿" if s["head_calibration"].get("confirmed_by") else "同角色连续两稿"
                log(s,"首稿结构预防 · 仅使用"+basis+"重复出现的问题 · "+"、".join(keys))
        elif (cranial_fit.initial(s) and not (d/filename).exists()
              and (s.get("head_calibration") or {}).get("confirmed_by")
              and s["head_calibration"]!=await asyncio.to_thread(_head_calibration,s)):
            raise ValueError("恢复任务时首稿结构依据已改变，停止使用旧记录")
        if (not (d/filename).exists() and clay_study.parts(s) and not s.get("clay_study")):
            s["clay_study"]=await asyncio.to_thread(clay_study.prepare,s)
            log(s,"局部构造图 · 按角色眼型与软骨结构计算 · "+"、".join(s["clay_study"]["parts"]))
    persist(s, status="generating")
    log(s, "正在生成" + stages[s["i"]]["name"] + (" · 修订" if s["fix"] else ""))
    if not (d / filename).exists():
        if s.get("local_edit",{}).get("facial_planes"):
            data=sheet_guard.source(s,s["local_edit"]).read_bytes()
            log(s,"面部盲审返修 · 按原稿的独立视角重建"+"、".join(s["local_edit"]["facial_planes"]))
            workflow_state.mark(s["workflow"],"draw","done","锁定眼鼻唇和全身轮廓，重建颧颌转面")
        elif s.get("local_edit",{}).get("contour_only"):
            data=sheet_guard.source(s,s["local_edit"]).read_bytes()
            log(s,"局部返修 · 在原稿上重建已定位的曲面 · "+"、".join(s["local_edit"]["zones"]))
            workflow_state.mark(s["workflow"],"draw","done","固定原有身份与三视角，按实测位置重建")
        elif s.get("local_edit",{}).get("skin_mode") in ("restore","limbs"):
            # Geometry-only corrections consume a redraw, but need no new palette.
            data=sheet_guard.source(s,s["local_edit"]).read_bytes()
            log(s,"依据配准实测值修正 · "+"、".join(s["local_edit"]["zones"]))
            workflow_state.mark(s["workflow"],"draw","done","根据已测偏差恢复锁定几何")
        elif cranial_fit.initial(s) and s.get("head_raw"):
            data=sheet_guard.source(s,s["head_raw"]).read_bytes()
            workflow_state.mark(s["workflow"],"draw","done","恢复已归档的头部原稿")
        else:
            data = await invoke(s, generate, 2, "draw")
        if cranial_fit.initial(s):
            raw=cranial_fit.archive(s,filename,data)
            persist(s,head_raw=raw)
            *_,reject=await asyncio.to_thread(_check_image_file,d/raw["file"],"head",s)
            data,record=await asyncio.to_thread(cranial_fit.build,s,filename,data,reject=reject)
            persist(s,head_assembly=record)
            if record.get("changed"):
                log(s,"头部首稿 · 已按本次全身白模配准并复测，保留画师原图")
            for reason in record["deferred"].values():
                log(s,"保留原稿对应区域 · "+reason)
            if construction:=record.get("construction"):
                if construction["applied"]:
                    log(s,"首稿实测并重建 · "+"、".join(construction["applied"]))
                for part,reason in construction["deferred"].items():
                    log(s,"首稿保留原有"+part+" · "+reason)
        if edit := s.get("local_edit"):
            try:
                data,proof = await asyncio.to_thread(sheet_guard.protect,s,edit,data)
                registration=proof.get("skin_evidence",{})
                plans=registration.get("preflight",[])
                if plans:
                    views="、".join(dict.fromkeys(r["view"] for r in plans))
                    log(s,f"上色配准 · {views}采样前已调整局部过渡与位移，几何锁复测通过")
                if any(step.get("interval") for step in registration.get("steps",[])):
                    log(s,"正侧配准 · 已按实测边界联合求解，整数与连续几何锁复测通过")
            except sheet_guard.SheetIssue as exc:
                # Keep the returned bytes for diagnosis, never approve an unregistered draft.
                proof = dict(edit, error=str(exc), output=sha256(data).hexdigest())
                if hasattr(exc,"diagnostic"):
                    proof["skin_evidence"]=exc.diagnostic
                log(s,"保护诊断 · "+str(exc))
            persist(s,local_proof=proof)
        temp = d / (filename + ".tmp")
        temp.write_bytes(data)
        temp.replace(d / filename)
    else:
        workflow_state.mark(s["workflow"], "draw", "done", "恢复已生成的图稿")
    return persist(s, pending=filename, status="reviewing")


async def measure(state: Run):
    """测量工具: objective layout measurement plus a percent grid the blind reviewer reads landmarks from."""
    s = state["job"]
    workflow_state.mark(s["workflow"], "measure", "running")
    persist(s)
    d = Path(s["dir"])
    raw = (d / s["pending"]).read_bytes()
    try:
        exact=(target_of(s)=="body" and s["mode"]=="full" and s["i"]==0
               and s["spec"].get("head_unit")=="crown")
        m = await asyncio.to_thread(measure_clay if exact else measure_sheet, raw)
    except (OSError, ValueError):
        m = None
    grid = None
    if m and target_of(s) == "body":
        grid = Path(s["pending"]).stem + "-grid.jpg"
        (d / grid).write_bytes(await asyncio.to_thread(draw_grid, raw, m))
    workflow_state.mark(s["workflow"], "measure", "done" if m else "skipped", "" if m else "未取得有效测量")
    return persist(s, probe={"file": s["pending"], "measure": m, "grid": grid})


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
    if s.get("body_identity"):
        base_hashes.add(s["body_identity"])
    for key in ("body_clay","clay_study","head_raw"):
        if ref:=s.get(key):
            if key!="head_raw" or not cranial_fit.initial(s):
                base_hashes.add(ref["sha256"])
    if views:=(s.get("body_clay") or {}).get("head_views"):
        base_hashes.add(views["sha256"])
    for row in s["events"]:
        if board:=(row.get("shape_comparison") or {}).get("face_board"):
            base_hashes.add(board["sha256"])
    if s.get("design_reference"):
        base_hashes.add(s["design_reference"]["sha256"])
    for p in REFS:
        if p.is_file():
            base_hashes.add(sha256(p.read_bytes()).hexdigest())
    if s.get("parent") and (Path(s["dir"]) / "base.png").is_file():
        base_hashes.add(sha256((Path(s["dir"]) / "base.png").read_bytes()).hexdigest())
    if any(digest == x["hash"] for x in s["events"]) or digest in base_hashes:
        reject = "结果与输入底图或旧稿完全相同，必须根据本阶段要求实际编辑生成新画面。"
    return digest, w, h, reject


async def _visual_check(s, previous, event):
    """An independent visual check resolves the warning, never an existing veto."""
    async def check(job):
        return await sheet_arbitration.visual_review(job, previous, event)

    try:
        result = await invoke(s, check, 1, "blind")
    except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
        result = dict(decision="uncertain", evidence=str(exc)[:250], fix="")
    event["visual_check"] = result
    decision = result["decision"]
    if decision=="worse":
        event["issues"].append(f'跨轮视觉退化 · {result["view"]} · {result["evidence"]}。{result["fix"]}')
    elif decision!="stable":
        event["unresolved"] = True
        event["issues"].append("跨轮视觉证据不足 · " + (result.get("reason") or result["evidence"]))
    log(s, "跨轮视觉取证 · " + result["evidence"])


async def _arbitrate(s, row):
    if ("drawing_limit" not in s or "arbitration" in row or row.get("unresolved")
            or not drawing_left(s)
            or (not hard_failures(s,row) and row["score"] >= s["threshold"])
            or not sheet_arbitration.requires_resolution(s,row)):
        return
    if row.get("fatal"):
        scope=sheet_guard.local_veto(s,row)
        if not scope:
            return
        row["local_veto"]=scope
        log(s,"保留否决 · 仅规划已交叉核实的局部缺陷 · "+"、".join(scope))

    async def resolve(job):
        return await sheet_arbitration.resolve(job, row)

    log(s, "协调返修方向 · " + row["file"])
    try:
        result = await invoke(s, resolve, 1, "diversity")
    except EmptyArbitration:
        result = dict(decision="interrupted",evidence="仲裁服务中断，未收到有效的修法判断",fix="")
    except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
        result = dict(decision="uncertain", evidence=str(exc)[:250], fix="")
    row["arbitration"] = result
    if result["decision"] != "resolve":
        row["unresolved"] = True
        row["issues"].append("审核修法无法协调 · " + result["evidence"])
    log(s, "修法仲裁 · " + result["evidence"])


async def _eyes(s, previous, event, changes):
    """A disputed draft never passes. Freeze only after two specific negative readings."""
    claims=[c for c in event["blind"]["surface_issues"] if "眼睑" in sheet_guard.locations(c,"head",upper=s.get("finding_scope")==2)]
    views=[v for v in sheet_guard.VIEWS if v in sheet_guard.reported_views(event,"眼睑","head",upper=s.get("finding_scope")==2)]
    samples=[r for r in changes if r["region"]=="眼睑" and r["view"] in views]
    if (not claims or not views or any(r["before"]!=r["after"] for r in samples)
            or set(views)!={r["view"] for r in samples}):
        raise ValueError("眼睑跨轮像素证据不足")
    evidence=event["eyelid_evidence"]=dict(claims=claims,views=views,reads=[],
        hashes=[previous["hash"],event["hash"]])
    def files():
        return [sheet_guard.source(s,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]

    for second in (False,True):
        async def check(job):
            return await eyelid_evidence(*files(),claims,views,second=second)
        reading=await invoke(s,check,1,"diversity" if second else "blind")
        files()
        evidence["reads"].append(reading)
        if any(v["status"]=="uncertain" for v in reading.values()):
            raise ValueError("眼睑复核存在无法定位的视角")
        confirmed=[v for v in views if reading[v]["status"]=="confirmed"]
        if confirmed and second:
            raise ValueError("两次眼睑复核未取得一致证据")
        if confirmed:
            view=confirmed[0]
            event.setdefault("region_verification",{})["眼睑"]=dict(
                both=True,view=view,evidence=reading[view]["evidence"])
            evidence["decision"]="confirmed"
            return
    evidence["decision"]="freeze"
    event["frozen"]=["眼睑"]
    event.setdefault("region_verification",{})["眼睑"]=dict(
        both=False,view="、".join(views),evidence="两次逐视角核验均未证实。保留本稿否决，冻结眼睑。")
    # Never spend an attempt solely to see if an unchanged veto disappears.
    other=[c for c in event["blind"]["surface_issues"] if c not in claims]
    if not other and (event["scores"][1]>=s["threshold"] or
            not set(sheet_guard.locations(sheet_guard.actionable(event.get("fix","")),"head")).intersection(sheet_guard.FACE)):
        raise ValueError("眼睑未证实，缺少可独立执行的其他修复依据")
    log(s,"两次逐视角复核均排除眼睑缺陷，保留否决，仅修复其他已确认部位")


def _confirmed_age_veto(s,previous,event,audit):
    """An uncertain old reading cannot cancel two matching current vetoes.

    Allow a *negative* finding only. No passing grade, attribution of change
    or evidence for training is derived from the disputed comparison.
    """
    old,now=audit["raw"]
    pair=audit["paired"]
    target=s["spec"]["age"]
    read=audit["reading"]
    proof=event.get("local_edit",{})
    if not (s.get("head_registration")==3 and target>=26 and old==now+1
            and not age_veto(target,old) and age_veto(target,now) and pair==[now,now]
            and any("盲审：外观像" in issue for issue in event["issues"])
            and read.get("change")=="stable" and audit["location"].get("status")=="stable"
            and previous.get("same_identity") is True and event.get("same_identity") is True
            and previous["hash"]!=event["hash"] and proof.get("outside")==0
            and proof.get("sha256")==previous["hash"] and proof.get("output")==event["hash"]
            and not proof.get("error") and not event.get("unresolved")
            and len(read.get("cues",[]))==2):
        return
    current=read["cues"][audit["order"].index(1)]
    cues=set(_maturity_cues(event,s)) & set(_maturity_cues(dict(blind=dict(age_basis=current)),s))
    if len(cues)>=2:
        return sorted(cues)


async def _check_age(s,previous,event):
    """Resolve a threshold crossing or a large swing without averaging away a veto."""
    standing=body_face.enabled(s)
    if not standing and not drawing_plan.typed(s):
        return
    key="face_screen" if standing else "blind"
    ages=[(e.get(key) or {}).get("age") for e in (previous,event)]
    if any(type(v) is not int for v in ages):
        if standing and previous.get(key,{}).get("veto") and not event.get("fatal"):
            event["unresolved"]=True
            event["issues"].append("面部盲审返修后缺少可对照的面部读数，保留上一稿否决")
        return
    target=s["spec"]["age"]
    old,new=[age_veto(target,v) for v in ages]
    if old==new and abs(ages[0]-ages[1])<3:
        return
    import region_evidence
    hashes=[previous["hash"],event["hash"]]
    if standing:
        hashes=[e[key]["panel"]["sha256"] for e in (previous,event)]
    order=sorted(range(2),key=hashes.__getitem__)
    audit=event["age_audit"]=dict(raw=ages,hashes=hashes,order=order)
    if standing:
        audit["scope"]="face_crop"
        if hashes[0]==hashes[1] and old!=new:
            audit["decision"]="unresolved"
            event["unresolved"]=True
            event["issues"].append("面部裁片未变化但估龄跨越门槛，不能据此消除或新增修法")
            return
    if any(r.get("same_identity") is False for r in (previous,event)):
        # A new identity cannot establish a maturity change on the original.
        reason="存在身份未确认的头稿，不能作为同一人的跨轮估龄依据"
        audit.update(decision="unresolved",reason=reason)
        event["unresolved"]=True
        event["issues"].append("年龄感复核未取得一致证据 · "+reason)
        log(s,event["issues"][-1])
        return
    def files():
        if standing:
            return [body_face.verify(s,r) for r in (previous,event)]
        return [sheet_guard.source(s,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
    async def check(job):
        paths=await asyncio.to_thread(files)
        return await age_pair([paths[i] for i in order])
    log(s,"跨轮估龄波动，独立复核骨相依据")
    try:
        read=audit["reading"]=await invoke(s,check,1,"blind")
        pair=audit["paired"]=[read["ages"][order.index(i)] for i in range(2)]
        change=read["change"]
        if order[0]==1:
            change={"older":"younger","younger":"older"}.get(change,change)
        paths=await asyncio.to_thread(files)
        checked=audit["location"]=region_evidence.age_change(paths,previous,event,dict(read,change=change),
                                                            **({"standing":True} if standing else {}))
        if change!="stable" and ((pair[1]-pair[0])*(1 if change=="older" else -1)<=0):
            raise ValueError("年龄感方向与复核读数冲突")
        if cues:=_confirmed_age_veto(s,previous,event,audit):
            audit.update(decision="current_veto",comparison="unresolved",regions=cues)
            log(s,"本稿两次年龄盲审均否决，上一稿估龄有分歧，不认定跨轮变化，仅仲裁本稿修法")
            return
        if [age_veto(target,v) for v in pair]!=[old,new]:
            raise ValueError("两次盲审对年龄门槛意见不一致")
        if old!=new and (checked["status"]=="stable" or (ages[1]-ages[0])*(pair[1]-pair[0])<=0):
            raise ValueError("年龄判定跨越门槛，复核未证实相应的形态变化")
        audit["decision"]="stable" if change=="stable" else "confirmed"
    except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
        audit.update(decision="unresolved",reason=str(exc))
        event["unresolved"]=True
        event["issues"].append("年龄感复核未取得一致证据 · "+str(exc))
        log(s,event["issues"][-1])


async def _held_profile_check(s,previous,event,hold):
    """One follow-up after verified edits. Treat both corners independently."""
    import medial_lid
    sites=await asyncio.to_thread(medial_lid.check_followup,s,previous,event)
    view=hold["view"]
    audit=event["medial_followup"]=dict(hold=hold,hashes=[previous["hash"],event["hash"]],
                                         decision="unresolved",reads={})
    def temporal(row):
        return [msg for msg in (row.get("blind") or {}).get("surface_issues",[])
                if view in sheet_guard.claim_views(msg,"眼睑",upper=s.get("finding_scope")==2) and medial_lid.temporal_claim(msg)]
    checks=[("内眦",medial_lid.INNER,previous["medial_evidence"]["claims"][view],
             view in medial_lid.claims(event),sites)]
    if temporal(previous) or temporal(event):
        checks.append(("外眦",medial_lid.OUTER,temporal(previous) or temporal(event),
                       bool(temporal(event)),None))
    log(s,"正面与斜侧内眦已实修，独立核查暂缓的正侧位置")
    remaining=[]
    for part,pattern,claims,reported,focus in checks:
        readings=audit["reads"][part]=[]
        expected="confirmed" if reported else "absent"
        # A prior finding can disappear from consideration only with two
        # concordant negatives and no current report. Never retry uncertainty.
        for second in ([True] if reported else [False,True]):
            async def recheck(job):
                paths=[sheet_guard.source(s,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
                return await eyelid_evidence(*paths,{view:claims},[view],second=second,medial=focus)
            read=await invoke(s,recheck,1,"diversity" if second else "blind")
            readings.append(read)
            if (set(read)!={view} or read[view].get("status")!=expected
                    or not re.search(pattern,read[view].get("landmark",""))):
                raise ValueError("正侧遮挡仍缺乏一致证据，禁止重复修图")
        if reported:
            remaining.append(part)
    await asyncio.to_thread(medial_lid.check_followup,s,previous,event)
    audit["decision"]="confirmed" if remaining else "absent"
    if remaining:
        event["issues"].append("独立复核确认正侧"+"、".join(remaining)+"缺陷仍在")


async def _medial_check(s,previous,event):
    """An unchanged nasal corner cannot inherit a temporal edit as its cause."""
    import medial_lid
    if hold:=medial_lid.held(previous):
        await _held_profile_check(s,previous,event,hold)
    proof=await asyncio.to_thread(medial_lid.compare,s,previous,event)
    if not proof:
        return
    event["medial_evidence"]=proof
    views=[v for v in proof["views"] if any(q["view"]==v and medial_lid.needs_review(q) for q in proof["sites"])]
    if not views:
        proof["decision"]="changed"
        return
    sites=[q for q in proof["sites"] if q["view"] in views]
    def files():
        return [sheet_guard.source(s,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
    async def check(job):
        return await eyelid_evidence(*files(),proof["claims"],views,medial=sites)
    log(s,"内眦首次报告 · 原位独立取证 · "+"、".join(views))
    read=await invoke(s,check,1,"blind")
    files()
    proof["reads"].append(read)
    if (event.get("same_identity") is True and previous.get("same_identity") is True
            and not event.get("fatal") and (hold:=medial_lid.profile_hold(proof))):
        proof.update(decision="partial",hold=hold)
        event["issues"].append("正侧内眦投影存疑，保留否决，锁定正侧眼睑。仅正面与斜侧内眦已双稿确认。")
        log(s,event["issues"][-1])
        return
    if (set(read)!=set(views) or any(r["status"]!="confirmed" or not re.search(medial_lid.INNER,r["landmark"])
                                     for r in read.values())):
        proof["decision"]="unconfirmed"
        raise ValueError("未变化的内眦未取得同视角双稿一致证据")
    proof["decision"]="confirmed"


async def _check_regions(s, previous, event):
    """Record differences separately from scores. A conflict never clears a veto."""
    def block(message):
        event["issues"].append(message)
        event["unresolved"] = True
        log(s, message)

    try:
        changes = await asyncio.to_thread(sheet_guard.compare, s, previous, event)
    except (ValueError,OSError) as exc:
        event["comparison_error"] = str(exc)
        block(f"无法核实跨轮缺陷区域 · {exc}")
        return
    if not changes:
        if previous.get("medial_evidence",{}).get("decision")=="partial":
            block("暂缓视角缺少跨轮对照")
        return
    event["region_history"] = changes
    import region_evidence
    disputed,unchanged=region_evidence.disputes(changes)
    if drawing_plan.typed(s):
        try:
            await _medial_check(s,previous,event)
        except (ValueError,RuntimeError,OSError,TimeoutError) as exc:
            block("内眦证据未解决 · "+str(exc))
            return
        if proof:=event.get("medial_evidence"):
            disputed=[(n,v) for n,v in disputed if n!="眼睑" or v not in proof["views"]]
    for name,view in unchanged:
        follow=event.get("medial_followup",{})
        if (name=="眼睑" and view=="正侧" and follow.get("decision") in ("confirmed","absent")
                and follow.get("hashes")==[previous.get("hash"),event.get("hash")]):
            continue
        if (name=="眼睑" and previous.get("eyelid_evidence",{}).get("decision")=="freeze"
                and "眼睑" in event.get("local_edit",{}).get("frozen",[])
                and not any(view in sheet_guard.claim_views(msg,name,s["target"],upper=s.get("finding_scope")==2)
                            for msg in (event.get("blind") or {}).get("surface_issues",[]))):
            continue
        deferred=[r for r in event.get("local_edit",{}).get("deferred",[])
                  if r.get("operation",{}).get("part")==name and view in r["operation"].get("views",[])]
        if deferred:
            reason=deferred[0]["reason"]
            event.setdefault("unresolved_holds",[]).append(dict(part=name,view=view,reason=reason))
            block(view+name+"因保护冲突暂缓，原否决保留 · "+reason)
        else:
            block(view+name+"像素未变，原阻断缺陷尚未证实修复")
    if not disputed:
        return

    eyes={v for n,v in disputed if n=="眼睑"}
    if eyes and drawing_plan.typed(s) and eyes==sheet_guard.reported_views(event,"眼睑",s["target"],upper=s.get("finding_scope")==2):
        try:
            await _eyes(s,previous,event,changes)
        except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
            block("眼睑证据不足，停止自动返修 · "+str(exc))
        disputed=[key for key in disputed if key[0]!="眼睑"]
        if not disputed:
            return

    def check_files(job):
        paths=[sheet_guard.source(job,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
        for q in cases.values():
            sheet_guard.source(job,q["plate"])
        return paths

    async def verify(job):
        return await verify_regions(*check_files(job),cases)

    log(s,"同位置独立复核 · "+"、".join(v+n for n,v in disputed))
    try:
        cases,supports=await asyncio.to_thread(region_evidence.prepare,s,previous,event,disputed)
        event["region_cases"]=cases
        answers=await invoke(s,verify,1,"blind")
        event["region_answers"]=answers
        check_files(s)
        audit=region_evidence.audit_boxes(cases,answers,supports)
        event["region_audit"]=audit
        retry,second={},None
        if event.get("local_edit",{}).get("attribution_version")==1 and all(q["registered"] for q in cases.values()):
            if isinstance(answers,dict) and set(answers)==set(cases):
                for key,case in cases.items():
                    try:
                        retry.update(region_evidence.conflicts({key:case},{key:answers[key]},supports))
                    except ValueError:
                        # Adjudicate the original vote below. An invalid box
                        # never authorises a second search in a new location.
                        continue
        if retry:
            log(s,"复核框内操作贡献与视觉归属冲突，独立核实原位置 · "+"、".join(retry))
            async def focused(job):
                return await verify_regions(*check_files(job),retry)
            second=await invoke(s,focused,1,"blind")
            event["region_second"]=second
            check_files(s)
            event["region_second_audit"]=region_evidence.audit_boxes(retry,second,supports)
        routes,conflicts=region_evidence.adjudicate(cases,answers,supports,retry,second)
        event["region_routes"]=routes
        if conflicts:
            event["region_conflicts"]=conflicts
            for key,q in conflicts.items():
                block(f'{key} · {q["view"]}{q["region"]}归属未证实，保留否决 · {q["reason"]}')
    except (RuntimeError,TimeoutError,OSError,ValueError) as exc:
        block(f"独立复核未完成 · {exc}")
        return
    for route in routes:
        owner,view=route["owner"],route["view"]
        if owner==route["region"]:
            event.setdefault("region_verification",{})[owner]=dict(both=True,view=view,evidence=route["evidence"])
            if owner in sheet_guard.OBSERVATIONS:
                block(view+owner+"两稿均有同一缺陷，保留否决，当前没有已验证的局部修法")
        log(s,f'{view}{route["region"]}复核定位至{owner} · {route["landmark"]} · {route["evidence"]}')


async def inspect_image(state: Run):
    s = state["job"]
    target = target_of(s)
    workflow_state.mark(s["workflow"], "review", "running", "检查文件与画幅")
    persist(s, status="reviewing")
    log(s, "独立审图 · " + s["pending"])
    candidate = Path(s["dir"]) / s["pending"]
    digest, w, h, reject = await asyncio.to_thread(_check_image_file, candidate, target, s)
    assembly=cranial_fit.verify(s,s["pending"],digest) if cranial_fit.initial(s) else None
    probe = s.get("probe") if (s.get("probe") or {}).get("file") == s["pending"] else {}
    proof = None
    if edit := s.get("local_edit"):
        proof = s.get("local_proof") or {}
        sheet_guard.source(s,edit)
        if edit.get("skin_lock"):
            sheet_guard.source(s,edit["skin_lock"])
            evidence=proof.get("skin_evidence",{})
            if not proof.get("error") and (evidence.get("stage")!="复测通过" or
                    evidence.get("anchor")!=edit["skin_lock"] or not evidence.get("after")):
                raise ValueError("上色缺少白模继承复测证据")
        if edit.get("geometry_lock"):
            sheet_guard.source(s,edit["geometry_lock"])
            if not proof.get("error") and not proof.get("contour",{}).get("anchor"):
                raise ValueError("缺少跨轮几何复测证据")
        if proof.get("output")!=digest or any(proof.get(k)!=v for k,v in edit.items()):
            raise ValueError("局部返修证据与图稿不匹配，停止审图")
        if proof.get("error"):
            reject = proof["error"]
    issues, blind = [], None
    if reject:
        workflow_state.mark(s["workflow"], "review", "skipped", reject)
        workflow_state.mark(s["workflow"], "blind", "skipped", "文件检查未通过")
        report = {
            "score": 0,
            "scores": [0] * 5,
            "note": reject,
            "fix": reject,
            "fatal": [reject],
        }
    else:
        issues += layout_issues(probe.get("measure"))
        kind = blind_kind(s)
        if target == "body" and kind in ("shape", "both"):
            issues += head_issues(s["spec"], probe.get("measure"))
        grid = Path(s["dir"]) / probe["grid"] if probe.get("grid") else None

        async def observe(job):
            return await blind_review(job, candidate, grid, kind)

        if kind:
            # Finish both calls before releasing the job lock. On failure keep pending
            # so a resume retries review on the same image without spending a redraw.
            report, blind = await asyncio.gather(
                invoke(s, evaluate, 3, "review"), invoke(s, observe, 2, "blind"), return_exceptions=True
            )
            if isinstance(report, BaseException):
                raise report
            if isinstance(blind, BaseException):
                raise blind
            if not blind:
                workflow_state.mark(s["workflow"], "blind", "failed", "盲审未返回结果")
                persist(s)
                raise ValueError("盲审未返回结果，请继续运行以重试审图。")
            issues += compare_blind(s["spec"], blind, kind, target)
        else:
            report = await invoke(s, evaluate, 3, "review")
    if defers_muscle(s):
        report = dict(report, fix=specmod.before_muscle(report["fix"]) or "无")
    event = dict(
        i=s["i"],
        file=s["pending"],
        hash=digest,
        size=[w, h],
        prompt=("原稿颧颌转面重建 · "+json.dumps(proof["facial_planes"],ensure_ascii=False)
                if proof and proof.get("facial_planes") else "原稿局部曲面重建 · "+json.dumps(proof["operations"],ensure_ascii=False)
                if proof and proof.get("contour_only") else instructions(s)),
        measure=probe.get("measure"),
        grid=probe.get("grid"),
        blind=blind,
        issues=issues,
        **report,
    )
    if assembly:
        event["head_assembly"]=assembly
    if body_face.enabled(s) and blind and "face_screen" in blind:
        _record_face_screen(s,event)
    if renders_style(s):
        _,fields=specmod.applied_style(s["spec"],target)
        if fields:
            event["style_application"]=dict(preset=s["spec"]["style"]["id"],fields=fields,
                                            traits=dict(s["spec"]["traits"]),version=1)
    if target=="head" and blind and blind.get("surface_issues"):
        event["attribution"]=[q for claim in blind["surface_issues"]
                              for q in sheet_guard.attribution(claim,target,upper=s.get("finding_scope")==2)]
    if drawing_plan.typed(s) and not reject and (ref:=s.get("eye_target")):
        measured=await asyncio.to_thread(clay_study.opening,candidate,"head")
        event["aperture_check"]=dict(ref,measured=measured)
    if (drawing_plan.typed(s) and (plan:=s.get("head_calibration",{})).get("actions")
            and not stage_candidates(s,0)):
        event["calibration_check"]=_check_calibration(s,plan,event)
        if s.get("clay_study"):
            event["study_parts"]=s["clay_study"]["parts"]
        if plan.get("maturity"):
            event["maturity_reference"]=plan["maturity"]
    if proof:
        event["local_edit"] = proof
    if "drawing_limit" in s and not reject and (prior := stage_candidates(s, s["i"])):
        await _check_regions(s, prior[-1], event)
        await _check_age(s,prior[-1],event)
        if risk := sheet_guard.regression(s, prior, event):
            event["regression"] = risk
            log(s,"跨轮退化检查 · " + "、".join(risk["losses"] + risk["reopened"]))
            if risk["losses"] and not event.get("unresolved"):
                await _visual_check(s,prior[-1],event)
    s.pop("local_edit",None)
    s.pop("local_proof",None)
    # A model-input failure is a hard gate even if the art judges liked it.
    if (paired_run(s) and not hard_failures(s, event)
            and s["i"] in (0, len(stages_for(target))-1)):
        from recognition import SheetIssue
        from static_review import preflight
        try:
            evidence = await asyncio.to_thread(preflight, s, candidate)
            event["preflight"] = {"passed": True, "evidence": evidence}
            log(s, "建模预检通过 · " + event["file"])
        except SheetIssue as exc:
            event["preflight"] = {"passed": False, "reason": str(exc)}
            event["issues"].append("建模预检退回画师 · " + str(exc))
            log(s, event["issues"][-1])
    s["events"].append(event)
    return persist(
        s,
        status="deciding",
        pending=None,
        refine_base=None,
        checkpoint="diversity",
    )


def _same_design(s, peer):
    """Match resolved character specifications independently of progress and grades."""
    if (not s.get("brief", "").strip() or not s.get("name", "").strip()
            or s.get("batch") or peer.get("batch")
            or any(s.get(k) != peer.get(k) for k in ("name", "brief", "mode", "target"))
            or (s["name"]=="新角色" and not all(
                x.get("body_id" if target_of(s)=="head" else "head_id") for x in (s,peer)))):
        return False
    keys = ("style", "gender", "age", "head_count", "traits", "requested")
    return all(k in s["spec"] and k in peer["spec"] and s["spec"][k] == peer["spec"][k] for k in keys)


def _observed_regions(basis):
    """Require a named structure with a description in the same clause.

    Prompts require all three headings. They are neither observations nor
    explanations for a young estimate. No age is inferred from these terms.
    """
    parts={"眶眉":"眉弓|眼眶|眼窝|眶缘|眶上缘|眶下缘|眶周",
           "颧颌":"下颌|颧部|颧弓|颧颊|颏部|颏尖|面颊",
           "面中下庭":"面中|下庭|鼻底|鼻根|颏底"}
    attribute=r"短|长|紧凑|舒展|深|浅|突出|前突|前凸|饱满|窄|宽|内收|外展|收束|起伏|隆起|柔和|圆钝|清晰|明确|平滑|平顺|转折|陡|平缓|倾斜|平直|方正|后缩"
    missing=r"无法|难以|遮挡|不可见|看不清|不清楚|无从|未见|不确定|不易|没有证据|无明显|不明显|不能|缺少依据|未知|看不到"
    found=set()
    for clause in re.split(r"[。！？；，、：:,\n;]",basis):
        if not clause or re.search(missing,clause):
            continue
        # Do not lend a neighbouring structure's observation to its heading.
        hits=[(m.end(),k) for k,p in parts.items() for m in re.finditer(p,clause)]
        if hits:
            end,key=max(hits)
            if re.search(attribute,clause[end:end+16]):
                found.add(key)
    return sorted(found)


def _maturity_cues(event,job=None):
    basis=(event.get("blind") or {}).get("age_basis")
    if isinstance(basis,dict):
        basis="，".join(v for v in basis.values() if isinstance(v,str))
    if not isinstance(basis,str):
        return []
    if (job or {}).get("age_evidence_version")==1:
        return _observed_regions(basis)
    return [k for k,p in (("眶眉","眉弓|眼眶|眼窝|眶缘"),("颧颌","下颌|颧部|颧弓|颏部"),
                          ("面中下庭","面中|下庭|鼻底|鼻根|颏底")) if re.search(p,basis)]


def _record_face_screen(job,event):
    """Keep the whole figure reading and the facial reading as separate evidence."""
    blind=event["blind"]
    screen=event["face_screen"]=dict(blind["face_screen"])
    if "unavailable" in screen:
        log(job,"全身白模缺少独立面部裁片 · "+screen["unavailable"])
        return
    if screen["panel"]["source"]!=event["hash"]:
        raise ValueError("全身白模与面部盲审记录不一致")
    sheet_guard.source(job,screen["panel"])
    age=screen["age"]
    if age is None:
        log(job,"全身白模裁片无法单独估龄，保留完整头部盲审")
        return
    target=job["spec"]["age"]
    screen["veto"]=age_veto(target,age)
    log(job,f'同稿盲审 · 全身 {blind["age"]} 岁 · 面部 {age} 岁')
    if not screen["veto"]:
        return
    groups={"颧颊":"颧颌","下颌角":"颧颌","眶眉":"眶眉","面中下庭":"面中下庭"}
    visible={groups[r["region"]] for r in screen["observations"]
             if groups[r["region"]] in _observed_regions(r["detail"])}
    parts=body_face.actions(job,screen) if age<target and len(visible)>=2 else {}
    screen.update(parts=parts,regions=sorted(visible))
    issue=f"面部盲审 · 仅看头部外观像 {age} 岁，与设定 {target} 岁不符"
    if parts:
        issue+="，按独立视角复核"+"、".join(parts)+"的转面"
    else:
        event["unresolved"]=True
        issue+="，没有足够证据支持安全的局部修改"
    event["issues"].append(issue)


def _head_signals(job,event):
    """Only count explicit same-view findings, never inferred default cameras."""
    import medial_lid
    blind=event.get("blind") or {}
    signals={}
    age=blind.get("age")
    target=job["spec"]["age"]
    # A consistent under-read is a construction signal. Only age_veto decides
    # acceptance. Missing evidence and unresolved blind comparisons do not train.
    regions=_maturity_cues(event,job)
    if (type(age) is int and target>=26 and blind.get("age_basis")
            and (job.get("age_evidence_version")!=1 or len(regions)>=2)
            and (age_veto(target,age) or (target-age>=5 and len(regions)>=2))
            and event.get("age_audit",{}).get("decision") not in ("unresolved","current_veto")):
        signals["成年骨相"]=["整头"]
    for part,pattern in (("眼睑","悬挑|尖片|外眦|眼尾|外眼角"),("耳廓","分叉|三角窝|上下脚|两脚"),
                         ("颈根","截面|断线|台阶|折线")):
        views={view for claim in blind.get("surface_issues",[]) if re.search(pattern,claim)
               and (part!="眼睑" or medial_lid.temporal_claim(claim))
               for view in sheet_guard.claim_views(claim,part,"head",upper=job.get("finding_scope")==2)}
        if views:
            signals[part]=sorted(views)
    return signals


def _confirmed_construction(job,peer,event):
    """One additional independent observation can confirm a prior pair, never seed a chain."""
    prior=peer.get("head_calibration") or {}
    if (job.get("construction_registration")!=1 or prior.get("confirmed_by")
            or not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}",prior.get("source",""))
            or not prior.get("actions")
            or peer.get("drawing_limit",0)<1 or drawing_left(peer)!=0
            or event.get("unresolved") or event.get("same_identity") is not True
            or not event.get("blind") or event.get("local_edit")
            or event["hash"] in prior.get("hashes",[])):
        return {}
    origin=load(prior["source"])
    if (origin["id"] in (peer["id"],job["id"]) or not _same_design(job,origin)
            or prior!=_head_calibration(peer,_source=origin)):
        return {}
    sheet_guard.source(peer,dict(file=event["file"],sha256=event["hash"]))
    cranial_fit.verify(peer,event["file"],event["hash"])
    signal=_head_signals(job,event)
    result={}
    maturity=prior.get("maturity",{})
    for name in ("成年骨相","眼睑","耳廓"):
        if event.get("calibration_check",{}).get(name)!="repeated":
            continue
        common=sorted(set(signal.get(name,[])) & set(prior["actions"].get(name,{}).get("views",[])))
        if not common:
            continue
        if name=="成年骨相":
            ages=maturity.get("ages",[])
            if (len(ages)!=2 or not all(age_veto(job["spec"]["age"],n)
                    for n in [*ages,event["blind"]["age"]])):
                continue
            if job.get("age_evidence_version")==1:
                common_regions=set(maturity.get("regions",[]))
                for row in [*stage_candidates(origin,0)[:2],event]:
                    common_regions.intersection_update(_maturity_cues(row,job))
                if len(common_regions)<2:
                    continue
                maturity=dict(maturity,regions=sorted(common_regions))
        result[name]=dict(views=common,variant=2)
    if not result:
        return {}
    plan=dict(version=1,source=origin["id"],hashes=prior["hashes"],body=prior["body"],actions=result,
              confirmed_by=dict(id=peer["id"],sha256=event["hash"],identity=peer["body_identity"]))
    if "耳廓" in result:
        common=set(result["耳廓"]["views"])
        for item in [*stage_candidates(origin,0)[:2],event]:
            common &= {v for s in item["blind"]["surface_issues"]
                       if re.search("耳屏|屏间切迹",s)
                       for v in sheet_guard.claim_views(s,"耳廓","head")}
        if common:
            plan["notch_views"]=sorted(common)
    if "成年骨相" in result:
        plan["maturity"]=maturity
    return plan


def _head_calibration(job,*,_source=None):
    """A failed pair supplies negative observations only, never an image or prose."""
    if not drawing_plan.typed(job) or job.get("batch") or job.get("design_reference"):
        return {}
    for peer in ([_source] if _source is not None else _history("head",job["id"],window=80)):
        try:
            if not _same_design(job,peer):
                continue
            if peer["status"]!="needs-review" or not peer.get("body_id"):
                return {}
            body=load(peer["body_id"])
            final=_qualified_reference(body,len(stages_for("body"))-1)
            if (not final or body.get("head_id")!=peer["id"] or final[2]!=peer.get("body_identity")):
                return {}
            sheet_guard.source(peer,dict(file="identity.png",sha256=final[2]))
            events=stage_candidates(peer,0)
            if len(events)==1 and _source is None:
                return _confirmed_construction(job,peer,events[0])
            if len(events)<2:
                return {}
            first,second=events[:2]
            edit=second.get("local_edit",{})
            if (edit.get("outside")!=0 or edit.get("error") or edit.get("sha256")!=first["hash"]
                    or edit.get("output")!=second["hash"] or first["hash"]==second["hash"]
                    or edit.get("file")!=first["file"] or not edit.get("plan_hash")
                    or edit["plan_hash"]!=first.get("repair_check",{}).get("plan_hash")):
                return {}
            for event in (first,second):
                if event.get("same_identity") is not True or not event.get("blind"):
                    return {}
                sheet_guard.source(peer,dict(file=event["file"],sha256=event["hash"]))
            a,b=(_head_signals(job,e) for e in (first,second))
            actions={}
            evidence={}
            for name,views in a.items():
                common=sorted(set(views)&set(b.get(name,[])))
                if not common:
                    continue
                # An exhausted action can only advance on a new measured cause.
                # Never stack a correction on the last draft.
                old=peer.get("head_calibration",{}).get("actions",{}).get(name,{})
                variant=2 if old.get("variant")==1 else 1
                check=first.get("calibration_check",{}).get(name)
                if name=="成年骨相":
                    ages=[r["blind"]["age"] for r in (first,second)]
                    target=job["spec"]["age"]
                    common_cues=sorted(set(_maturity_cues(first,job)) & set(_maturity_cues(second,job)))
                    if job.get("age_evidence_version")==1 and len(common_cues)<2:
                        continue
                    audit=second.get("age_audit") or {}
                    if not all(age_veto(target,v) for v in ages):
                        if len(common_cues)<2 or abs(ages[0]-ages[1])>=3:
                            continue
                        if audit and (audit.get("decision") not in ("confirmed","stable")
                                      or not all(target-v>=5 for v in audit.get("paired",[]))):
                            continue
                        # Older journals only checked the hard veto in calibration.
                        if check=="not_reported" and not age_veto(target,ages[0]):
                            check="repeated"
                if old and check!="repeated":
                    continue
                retained=None
                if (name=="成年骨相" and old.get("variant")==3 and job.get("head_registration") in (2,3)):
                    prior=peer["head_calibration"]["maturity"]
                    if (len(common_cues)!=3 or any(age_veto(target,v) for v in ages)
                            or len(prior.get("ages",[]))!=2 or min(ages)<=max(prior["ages"])
                            or not all(age_veto(target,v) for v in prior["ages"])):
                        continue
                    retained=cranial_fit.retained_orbit(peer,(first,second))
                    if not retained:
                        continue
                    # Keep the original low-orbit diagnostic separate from the
                    # new, corrected heights. Never stack lifts or copy pixels.
                    levels=prior["levels"]
                    variant=3
                elif old and old.get("variant")!=1:
                    if (name!="成年骨相" or old.get("variant")!=2
                            or not all(age_veto(target,v) for v in ages)
                            or len(common_cues)!=3 or abs(ages[0]-ages[1])>=3):
                        continue
                    levels=cranial_fit.orbit_history(peer,(first,second))
                    if not levels:
                        continue
                    variant=3
                actions[name]=dict(views=common,variant=variant)
                if name=="成年骨相":
                    evidence["maturity"]=dict(target=target,ages=ages,regions=common_cues)
                    if variant==3:
                        evidence["maturity"]["levels"]=levels
                        if retained:
                            evidence["maturity"]["retained"]=retained
            if actions:
                return dict(version=1,source=peer["id"],body=final[2],actions=actions,
                            hashes=[first["hash"],second["hash"]],**evidence)
        except (KeyError,ValueError,OSError,TypeError,AttributeError):
            return {}
        return {}
    return {}


def _body_warning(job,body):
    """Route repeated head findings back to the originating design, never a grade."""
    import facial_planes
    if (not body_face.enabled(job) or not facial_planes.authorized(job["spec"])
            or not _same_design(job,body) or not body.get("head_id") or job.get("batch")):
        return
    _,_,stamp=_qualified_reference(body,0)
    if job.get("design_reference")!=dict(source=body["id"],sha256=stamp):
        return
    # Reuse the existing evidence verifier. A failed head never becomes a
    # reference image or a positive vote. Only its original parent can benefit.
    probe=dict(job,target="head",body_identity=_qualified_reference(body,len(stages_for("body"))-1)[2],body_id=body["id"],
               construction_registration=1,age_evidence_version=1,head_registration=3,finding_scope=2)
    probe.pop("design_reference",None)
    plan=_head_calibration(probe)
    origin=plan.get("confirmed_by",{}).get("id",plan.get("source"))
    basis=plan.get("maturity",{})
    if (origin!=body["head_id"] or "颧颌" not in basis.get("regions",())
            or len(basis.get("ages",[]))!=2
            or not all(age_veto(job["spec"]["age"],n) for n in basis["ages"])):
        return
    return dict(body=body["id"],clay=stamp,head=origin,inputs=plan["hashes"],
                confirmation=plan.get("confirmed_by",{}).get("sha256"),regions=basis["regions"])


def _check_calibration(job,plan,event):
    blind=event.get("blind") or {}
    observed=_head_signals(job,event)
    result={}
    for name,action in plan["actions"].items():
        if (event.get("same_identity") is not True or not blind or
                (name=="成年骨相" and (not blind.get("age_basis") or type(blind.get("age")) is not int
                    or (job.get("age_evidence_version")==1 and len(_maturity_cues(event,job))<2)))):
            result[name]="unverified"
        elif set(action["views"]).intersection(observed.get(name,[])):
            result[name]="repeated"
        else:
            result[name]="not_reported"
    return result


def _accepted_image(peer, index):
    """Bind an accepted stage to the active journal and exact bytes, never to a name."""
    filename=peer["accepted"].get(str(index))
    if not filename or Path(filename).name!=filename:
        raise ValueError("缺少可核对的已采纳图稿")
    event=next((e for e in stage_candidates(peer,index) if e["file"]==filename),None)
    if not event or not event.get("hash"):
        raise ValueError("已采纳图稿缺少本阶段记录")
    path=sheet_guard.source(peer,dict(file=filename,sha256=event["hash"]))
    return path,event


def _qualified_reference(peer,index):
    """Only completed sheets can supply positive identity evidence."""
    if peer.get("status")!="done":
        return None
    last=len(stages_for(target_of(peer)))-1
    for i in dict.fromkeys((last,index)):
        path,event=_accepted_image(peer,i)
        if (event["score"]<peer["threshold"] or hard_failures(dict(peer,i=i),event)
                or event.get("version_review",{}).get("approved") is False
                or event.get("preflight",{}).get("passed") is False):
            raise ValueError("同角色历史版本缺少合格的身份稿")
        if i==last:
            sheet_guard.source(peer,dict(file="final.png",sha256=event["hash"]))
    return peer["id"],path,event["hash"]


def _prior_version(s):
    if ticket:=s.get("design_reference"):
        peer=load(ticket["source"])
        if (peer["id"]!=s["id"] and _same_design(s,peer)
                and (ref:=_qualified_reference(peer,s["i"])) and ref[2]==ticket["sha256"]):
            return ref
        raise ValueError("锁定的同角色身份参照已改变，停止复核")
    if s.get("batch"):
        return
    for peer in related_runs(target_of(s),s["spec"]["style"]["id"],exclude=s["id"],limit=None):
        if _same_design(s,peer) and (ref:=_qualified_reference(peer,s["i"])):
            return ref


def _body_version(s,ev):
    """A first head of a recreated body inherits only its approved identity chain."""
    if target_of(s)!="head" or not s.get("body_id"):
        return
    body=load(s["body_id"])
    if body.get("head_id")!=s["id"] or body["id"]!=s["body_id"]:
        raise ValueError("头部与本次全身任务不匹配")
    if not body.get("design_reference"):
        return
    index=0 if body["mode"]=="full" else len(stages_for("body"))-1
    ref=_prior_version(dict(body,i=index))
    _,stage=_accepted_image(body,index)
    vote=stage.get("version_review",{})
    final=_qualified_reference(body,len(stages_for("body"))-1)
    if (not ref or not final or final[2]!=s.get("body_identity")
            or vote.get("approved") is not True or vote.get("source")!=ref[0]
            or vote.get("sha256")!=ref[2] or ev.get("same_identity") is not True):
        raise ValueError("重创头部缺少全身定稿或同一身份的核验证据")
    sheet_guard.source(s,dict(file="identity.png",sha256=final[2]))
    sheet_guard.source(s,dict(file=ev["file"],sha256=ev["hash"]))
    return dict(source=body["id"],sha256=final[2],historical=ref[0])


def version_conflict(s):
    """Each historical draft gets at most one identity verdict."""
    if (s.get("status") != "needs-review" or not paired_run(s)
            or not s["events"] or s["i"] != 0 or s.get("accepted")):
        return False
    return any(_misrouted(s, ev) for ev in stage_candidates(s,s["i"]))


def _misrouted(s, ev):
    prior = ev.get("similar", {})
    issues = ev.get("issues", [])
    if (ev["i"]!=s["i"] or "version_review" in ev or "misrouted" in ev
            or not ev.get("preflight", {}).get("passed") or len(issues)!=1
            or not issues[0].startswith("差异审查：")
            or hard_failures(s, dict(ev, issues=[])) or ev["score"] < s["threshold"]):
        return False
    vetoes = [n for n,v in zip(prior.get("peers",[]),prior.get("similarity",[]),strict=True)
              if v >= DIVERSITY_LIMIT]
    if vetoes != [s["name"]] or not _prior_version(s):
        return False
    # A matching display name is not proof of a routing error. Check the
    # exact rejected peer, especially for unrelated namesakes.
    if not ev.get("identity_audit"):
        # Legacy verdicts do not identify the compared job. A name alone
        # cannot annul a diversity veto, even for a recurring character.
        return False
    selected=ev["identity_audit"]["selected"]
    if len(selected)!=len(prior["peers"]):
        return False
    for record,score in zip(selected,prior["similarity"],strict=True):
        if score<DIVERSITY_LIMIT:
            continue
        try:
            peer=load(record["id"])
            if not _same_design(s,peer):
                return False
            sheet_guard.source(peer,record)
        except (ValueError,KeyError,OSError):
            return False
    return sha256((Path(s["dir"])/ev["file"]).read_bytes()).hexdigest()==ev["hash"]


def _diversity_peers(s,audit=None):
    """Exclude all versions of this character before allocating the three comparison slots."""
    if audit is None:
        audit={}
    audit.update(excluded=[],selected=[])
    unique,alternate=[],[]
    for peer in related_runs(target_of(s),s["spec"]["style"]["id"],s.get("batch"),exclude=s["id"],limit=80):
        if peer["mode"]!=s["mode"] or peer["mode"]=="expression":
            continue
        if _same_design(s,peer):
            audit["excluded"].append(dict(id=peer["id"],status=peer["status"],reason="同一设定"))
            continue
        if s.get("body_identity") and peer.get("body_identity")==s["body_identity"]:
            audit["excluded"].append(dict(id=peer["id"],status=peer["status"],reason="同一全身底稿"))
            continue
        if not peer["accepted"].get(str(s["i"])):
            continue
        # Prefer distinct characters. Where fewer than three exist, retain
        # additional eligible views of other designs to preserve coverage.
        if any(_same_design(peer,x) for x in unique):
            alternate.append(peer)
        else:
            unique.append(peer)
        if len(unique)==3:
            break
    out=[]
    for peer in (unique+alternate)[:3]:
        path,event=_accepted_image(peer,s["i"])
        audit["selected"].append(dict(id=peer["id"],name=peer["name"],file=path.name,
                                      sha256=event["hash"],status=peer["status"]))
        out.append((peer["name"],path))
    return out


def _verify_comparison(candidate,event,peers,rows):
    if candidate.is_symlink() or sha256(candidate.read_bytes()).hexdigest()!=event["hash"]:
        raise ValueError("差异审查候选已改变")
    for (name,path),row in zip(peers,rows,strict=True):
        if (path.parent.name!=row["id"] or name!=row["name"] or path.name!=row["file"]
                or path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=row["sha256"]):
            raise ValueError("差异审查对照稿已改变")


async def diversity(state: Run):
    """Review identity for recreations and distinctiveness for new designs."""
    s = state["job"]
    if s.get("recheck_version"):
        for ev in stage_candidates(s,s["i"]):
            if _misrouted(s, ev):
                index = s["events"].index(ev)
                s["reviewing_version"] = ev["file"]
                checked = await _review_design(s, ev)
                if not checked.get("version_review"):
                    raise ValueError("没有有效的跨版本身份复核证据")
                s["events"][index] = checked
                s.pop("reviewing_version", None)
                persist(s)
        s.pop("recheck_version")
    elif s["events"]:
        await _review_design(s, s["events"][-1])
        await _arbitrate(s, s["events"][-1])
    workflow_state.mark(s["workflow"], "decide", "running")
    return persist(s, checkpoint="decision", status="deciding")


async def _review_design(s, ev):
    if ev and s.get("recheck_version"):
        # Keep the old verdict attached to the reviewed image. Commit the
        # reclassification only after the fresh identity review has returned.
        ev = dict(ev, misrouted=dict(similar=ev["similar"], issues=ev["issues"], audit=ev.get("identity_audit")), issues=[])
        ev.pop("similar")
    skip = "本阶段不比较角色骨相" if blind_kind(s) not in ("shape", "both") else "硬性检查未通过"
    if (
        ev
        and ev["i"] == s["i"]
        and blind_kind(s) in ("shape", "both")
        and not hard_failures(s, ev)
    ):
        original = _prior_version(s)
        if s.get("recheck_version") and not original:
            raise ValueError("原版本身份依据缺失，停止复核")
        parent = _body_version(s,ev) if not original else None
        if original:
            version, path, stamp = original
            if s.get("design_reference") and s["design_reference"] != dict(source=version,sha256=stamp):
                raise ValueError("版本参考已改变，停止复核")
            cand = Path(s["dir"]) / ev["file"]
            log(s, "同角色版本独立核对 · " + version)
            async def compare_version(job):
                return await version_review(job, cand, path)
            vote = await invoke(s, compare_version, 2, "diversity")
            if sha256(path.read_bytes()).hexdigest()!=stamp or sha256(cand.read_bytes()).hexdigest()!=ev["hash"]:
                raise ValueError("复核图稿已变化")
            ev["version_review"] = dict(vote, source=version, sha256=stamp)
            if not vote["approved"]:
                ev["issues"].append("同角色跨版本身份未通过 · " + (vote["fix"] or vote["note"]))
        if original or parent:
            reference=original[0] if original else parent["source"]
            ev["identity_audit"]=dict(mode="self",reference=reference,selected=[],excluded=[])
            if parent:
                ev["identity_audit"]["body"]=parent
                log(s,"同角色头部核对本套全身定稿 · "+reference)
            workflow_state.mark(s["workflow"],"diversity","done","已有角色 · 仅核对自身身份")
            return ev
        audit=ev["identity_audit"]=dict(mode="new",reference=None,selected=[],excluded=[])
        peers = _diversity_peers(s,audit)
        if audit["excluded"]:
            log(s,f'差异审查排除同角色记录 {len(audit["excluded"])} 份')
        skip = "没有可比对的同类角色"
        if peers:
            skip = ""
            log(s, f"差异审查员正在比对 {len(peers)} 位角色")
            cand = Path(s["dir"]) / ev["file"]

            async def compare(job):
                _verify_comparison(cand,ev,peers,audit["selected"])
                result=await diversity_review(job,cand,peers)
                _verify_comparison(cand,ev,peers,audit["selected"])
                return result

            res = await invoke(s, compare, 2, "diversity")
            if not res or len(res.get("similarity", [])) != len(peers):
                workflow_state.mark(s["workflow"], "diversity", "failed", "差异审查结果不完整")
                persist(s)
                raise ValueError("差异审查结果不完整，请继续运行以重试比对。")
            ev["similar"] = {"peers": [n for n, _ in peers], **res}
            k = max(range(len(peers)), key=lambda j: res["similarity"][j])
            if res["similarity"][k] >= DIVERSITY_LIMIT:
                keys = ["face_shape", "eye_shape"]
                if s["mode"] == "direct":
                    keys.append("brow")
                if target_of(s) == "body":
                    keys.append("body_type")
                traits = "、".join(specmod.label_of(t, s["spec"]["traits"][t]) for t in keys)
                ev.setdefault("issues", []).append(
                    f"差异审查：与「{peers[k][0]}」骨相过于接近（相似度 {res['similarity'][k]}）。{res['closest']} 请按本角色规格拉开差异：{traits}。"
                )
    if skip:
        workflow_state.mark(s["workflow"], "diversity", "skipped", skip)
    return ev


def hard_failures(s, candidate):
    """Only the weighted target can be relaxed when the retry budget runs out."""
    failures = [*candidate.get("fatal", []), *candidate.get("issues", [])]
    target = target_of(s)
    minimums = [68] * 5
    if s["mode"] == "full" and s["i"] == 0:
        minimums[1] = s["threshold"]
    if s["i"] == len(stages_for(target)) - 1:
        minimums[3] = max(80, s["threshold"] - 4)
    if not candidate.get("fatal"):
        for label, score, minimum in zip(DIMENSION_LABELS[target], candidate["scores"], minimums):
            if score < minimum:
                failures.append(f"{label} {score} 分，要求至少 {minimum} 分")
    return failures


def revision_feedback(s, event):
    ruling = event.get("arbitration", {})
    if ruling.get("decision") == "resolve":
        return ruling["fix"]
    fix = event.get("fix") or ""
    if defers_muscle(s):
        fix = specmod.before_muscle(fix)
    parts = hard_failures(s, event)
    if fix and fix != "无" and fix not in parts:
        parts.append(fix)
    for name, finding in event.get("region_verification", {}).items():
        if finding["both"]:
            parts.append(f'独立复核 · {finding["view"]}{name} · {finding["evidence"]}')
    return "。".join(p.rstrip("。") for p in parts)[:900] or "请按本阶段验收要求优化细节"


def drawing_left(s):
    """New pairs share only redraws. Legacy journals reserved one build."""
    if "drawing_limit" in s:
        cap = s["drawing_limit"]
    else:
        cap = s["creation_rounds"] - 1
    return max(0, cap - s.get("body_repairs", 0) - s["used"])


def _can_retry(s, records):
    if "drawing_limit" in s:
        return drawing_left(s) > 0
    if "creation_rounds" in s:
        # Reserve one initial static build, share subsequent repairs across the pair.
        # A migrated run may have spent the whole drawing allowance trying
        # to *avoid* its own identity. A first source-guided correction uses
        # the shared budget, never another reset of the stage.
        recovery = (s["retries"] > 0 and records and not s.get("design_reference")
                    and all(e.get("misrouted") and not e["version_review"]["approved"]
                            and e["version_review"]["fix"].strip() not in ("", "无", "无。")
                            for e in records))
        return (bool(s["used"] < s["retries"] or recovery)
                and s.get("body_repairs", 0)+s["used"]+1 < s["creation_rounds"])
    if s["used"] < s["retries"]:
        return True
    # Prevent early stages from starving later stages of basic 1-retry fault tolerance in full mode
    stages = stages_for(target_of(s))
    stage_retries = len(records) - 1
    return (
        s["mode"] == "full"
        and s["retries"] >= 2
        and stage_retries == 0
        and s["used"] < s["retries"] + len(stages) - 1
    )


def decide(state: Run):
    s = state["job"]
    stages = stages_for(target_of(s))
    last_idx = len(stages) - 1
    i = s["i"]
    records = stage_candidates(s, i)
    if not records:
        raise ValueError("本轮没有已审候选，请重新生成当前阶段")
    valid = (e for e in reversed(records) if not hard_failures(s, e))
    best = max(valid, key=lambda e: e["score"], default=None)
    latest = records[-1]
    s["checkpoint"] = "draw"
    msg = f"{latest['score']} 分 · {latest['note']}"
    if not best or best["score"] < s["threshold"]:
        paired = paired_run(s)
        fix = revision_feedback(s, latest)
        stop = ""
        if paired:
            vote = latest.get("version_review")
            if latest.get("arbitration",{}).get("decision")=="interrupted":
                stop="仲裁服务未返回判断，已保留原稿和剩余轮次"
            elif latest.get("arbitration",{}).get("decision")=="uncertain":
                stop = "意见冲突未解决，停止自动返修"
            elif latest.get("unresolved_holds"):
                parts="、".join(dict.fromkeys(item["part"] for item in latest["unresolved_holds"]))
                stop=parts+"的返修未通过保护检查，缺少安全的新修法"
            elif latest.get("unresolved"):
                stop = "跨轮证据不足，停止自动返修"
            elif ("drawing_limit" in s and s["mode"]=="full" and target_of(s)=="head"
                  and i==0 and sheet_guard.switch_reason(records,s["threshold"]) and not sheet_guard.switch_basis(records,s["threshold"])):
                stop = sheet_guard.switch_reason(records,s["threshold"])+"，缺少可核实的新修法，停止沿用当前修法"
            elif latest.get("local_edit",{}).get("error"):
                stop = "局部保护未通过，停止重复生成"
            elif vote and not vote["approved"] and not latest.get("arbitration") and vote["fix"].strip() in ("", "无", "无。"):
                stop = "跨版本身份未确认，缺少修法"
            elif (not latest.get("fatal") and not latest.get("issues")
                  and (latest.get("fix") or "").strip() in ("", "无", "无。", "按角色规格微调细节")):
                stop = "未获得具体修法"
            elif any(e["hash"] == latest["hash"] or revision_feedback(s, e) == fix
                     or (latest.get("preflight", {}).get("reason") and e.get("preflight") == latest["preflight"])
                     for e in records[:-1]):
                stop = "图稿或修法重复"
        if (not stop and "drawing_limit" in s and not s.get("refine_base")
                and _can_retry(s,records) and s["mode"]=="full"):
            try:
                proposed = sheet_guard.plan(dict(s,fix=fix),records)
                sheet_guard.veto_plan(s,latest,proposed)
                if sheet_guard.lost_lock(records,proposed):
                    raise ValueError("没有可继承几何约束的返修方案，停止无约束重绘")
                if (i==0 and target_of(s)=="head" and sheet_guard.switch_reason(records,s["threshold"])
                        and (proposed or {}).get("reconstruction")!="residual"):
                    raise ValueError("未完成低分修法切换")
                if latest.get("arbitration",{}).get("ops") and not (proposed or {}).get("operations"):
                    raise ValueError("无法映射仲裁操作到可验证的编辑区域")
                if proposed:
                    drawing_plan.check(s,proposed)
                    sheet_guard.veto_plan(s,latest,proposed)
                    if drawing_plan.repeated_subset(proposed,records):
                        raise ValueError("隔离冲突后剩余操作与已执行修法重复")
                    check=dict(plan_hash=proposed["plan_hash"],checks=proposed["checklist"],sites=proposed.get("site_checks",[]))
                    for key in ("width_solution","deferred","chin_trace","surface_lock","reconstruction","switch_basis","switch_reason","inherited_solver","lid_hold","ear_hold","lid_plan","orbit_preview","medial_preview"):
                        if key in proposed:
                            check[key]=proposed[key]
                    tracks=[dict(view=p["view"],side=p["side"],**p["track"]) for p in proposed.get("landmarks",[]) if "track" in p]
                    if tracks:
                        check["lid_tracks"]=tracks
                    latest["repair_check"]=check
                    if check.get("switch_basis"):
                        action="沿用修法" if check.get("inherited_solver") else "已切换局部重建算法"
                        log(s,check["switch_reason"]+"，"+action+" · "+"、".join(r["defect"] for r in check["switch_basis"]))
                    if proposed.get("deferred"):
                        log(s,"局部重规划 · 暂缓"+"、".join(q["operation"]["part"]+q["operation"]["op"] for q in proposed["deferred"])
                            +f'，独立执行 {len(proposed["operations"])} 项，返修后重新审核')
            except (ValueError,OSError) as exc:
                stop="生成前核验未通过 · "+str(exc)
                latest["repair_check"]=dict(error=stop)
        if not stop and _can_retry(s, records):
            s["used"] += 1
            s["fix"] = fix
            workflow_state.restart(s)
            s["log"].append({"at": time.time(), "msg": msg + " 返修 · " + s["fix"]})
            return persist(s, status="queued")
        if paired:
            reason = (stop or ("图稿返修次数已用完" if "drawing_limit" in s else "已到图稿或整套返修上限")) + "，未通过，保留图稿。"
            detail = "；".join(hard_failures(s, latest)) or f"总分未达 {s['threshold']} 分"
            workflow_state.mark(s["workflow"], "decide", "needs-review", reason)
            s["log"].append({"at": time.time(), "msg": msg + " " + reason})
            return persist(s, status="needs-review", error=reason+detail)
        if not best:
            workflow_state.mark(s["workflow"], "decide", "needs-review", "没有候选通过硬性检查")
            s["log"].append({"at": time.time(), "msg": msg})
            return persist(
                s,
                status="needs-review",
                error="返修次数用完，没有候选通过全部硬性检查。末稿问题："
                + "；".join(p.rstrip("。") for p in hard_failures(s, latest))
                + "。已保留全部图稿，可手动采纳或继续精修。",
            )
        s["warnings"].append(
            f"{best['file']} 总分 {best['score']} 未达目标 {s['threshold']}，已选用通过硬性检查的最高分候选"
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


def _invalidate_from(s, first):
    """Preserve the review history but retire all drafts downstream of a change."""
    # A paused review has a numbered PNG but no event. The same can happen if
    # the process exited after saving the PNG and before journaling 'pending'.
    if s.get("pending") or (Path(s["dir"]) / _draft_name(s)).is_file():
        s["abandoned_drafts"] = s.get("abandoned_drafts", 0) + 1
    for key in ("model_workflow", "model_status", "model_note", "static_job"):
        s.pop(key, None)
    s.pop("local_edit",None)
    s.pop("local_proof",None)
    s.update(pending=None, probe={}, refine_base=None, checkpoint="draw")
    since = dict(s.get("stage_since") or {})
    for i in range(first, len(stages_for(target_of(s)))):
        s["accepted"].pop(str(i), None)
        since[str(i)] = len(s["events"])
    s["stage_since"] = since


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

    stage_events = stage_candidates(s, idx)
    base_file = None
    if not (s["mode"] == "full" and idx == 0):
        base_file = s["accepted"].get(str(idx))
        if not base_file and idx == s["i"]:
            base_file = s.get("refine_base")
        if not base_file:
            non_fatal = [e["file"] for e in stage_events if not e.get("fatal")]
            base_file = non_fatal[-1] if non_fatal else None

    default_fix = ""
    if stage_events:
        default_fix = revision_feedback(dict(s, i=idx), stage_events[-1])
    chosen_fix = (fix or "").strip() or default_fix
    if not chosen_fix:
        raise ValueError("请填写希望调整的具体修改意见")

    previous = base_file or s["accepted"].get(str(idx)) or (stage_events[-1]["file"] if stage_events else "")
    _invalidate_from(s, idx)
    final_path = Path(s["dir"]) / "final.png"
    if final_path.is_file():
        final_path.unlink()

    s["i"] = idx
    s["fix"] = chosen_fix[:900]
    workflow_state.restart(s, previous)
    s["refine_base"] = base_file
    s["retries"] = max(s["retries"], s["used"] + 1)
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
    _invalidate_from(s, idx + 1)
    s.pop("workflow", None)
    s["accepted"][str(idx)] = filename
    s["log"].append(
        {"at": time.time(), "msg": f"人工采纳 {filename} 作为【{stages[idx]['name']}】定稿"}
    )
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
    return slice_sheet(d / target_file)


def slice_sheet(path: Path) -> bytes:
    with Image.open(path) as raw:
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
            zf.writestr("00-turnaround-full.png", path.read_bytes())
            for name, box in views:
                part = io.BytesIO()
                im.crop(box).save(part, format="PNG")
                zf.writestr(name, part.getvalue())
        return buf.getvalue()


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
    ("parse", parse),  # 设定解析员
    ("draw", draw),  # 画师
    ("measure", measure),  # 测量工具
    ("review", inspect_image),  # 审图总监 + 盲审员
    ("diversity", diversity),  # 差异审查员
    ("decide", decide),  # 调度（纯代码）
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
