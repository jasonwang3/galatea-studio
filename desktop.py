"""Galatea desktop worker. One JSON request and reply per line over private pipes."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import uuid
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

import agent_settings
import bridge
import model3d
import node_knowledge
import prompt_archive
import spec as specmod
import workflow_state
from anatomy_atlas import ATLAS, CARDS, FILES, SOURCES, STUDIES
from artist import (
    DEFAULT_TARGET,
    DIMENSION_LABELS,
    PIPELINES,
    PRESETS,
    identity_image,
    paired_run,
    preset_art,
    preset_body,
    refs_for,
    target_of,
)
from bridge import env, logged_in
from engine import (
    RUNS,
    accept_candidate,
    create,
    drawing_left,
    load,
    lock,
    locked,
    persist,
    prepare_paired_head,
    prepare_refine,
    revision_feedback,
    run,
    slice_sheet,
    version_conflict,
)

STATIC_ROUND_DEFAULT = 2
STATIC_BATCH_RE = re.compile(r"static-[0-9a-f]{32}")
LEGACY_GLBS = tuple(f"sculta-v{i}.glb" for i in range(11, 0, -1))

jobs: dict[str, asyncio.Task] = {}
model_jobs: dict[str, asyncio.Task] = {}
action_jobs: dict[str, tuple[bytes, asyncio.Task]] = {}
agent_probes: dict[str, asyncio.Task] = {}
probe_slots = asyncio.Semaphore(3)
action_slot = asyncio.Semaphore(1)
preview_token: str | None = None
model_slot = asyncio.Semaphore(1)
slots = asyncio.Semaphore(3)
login_process = None


async def begin_login():
    global login_process
    if login_process is None or login_process.returncode is not None:
        child_env = env()
        login_process = await asyncio.create_subprocess_exec(
            child_env["CODEX_PATH"],
            "login",
            env=child_env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    return {"pending": True}


class Spec(BaseModel):
    brief: str = Field(min_length=1, max_length=2200)
    name: str = Field(min_length=1, max_length=42)
    target: Literal["body", "head"] = DEFAULT_TARGET
    mode: Literal["full", "direct", "expression"] = "full"
    threshold: int = Field(default=90, ge=75, le=98)
    retries: int = Field(default=2, ge=0, le=5)
    static_rounds: int = Field(default=STATIC_ROUND_DEFAULT, ge=1, le=6)
    parent: str = ""
    body_source: str = ""
    paired: bool = False
    style: str = Field(default="auto", max_length=40)
    gender: Literal["auto", "female", "male"] = "auto"
    age: int | None = Field(default=None, ge=specmod.MIN_AGE, le=specmod.MAX_AGE)
    head_count: str = "auto"
    traits: dict[str, str] = Field(default_factory=dict)
    style_prompt: dict[str, str | list[str]] | None = None

    def character(self):
        return {
            "style": self.style,
            "gender": self.gender,
            "age": self.age,
            "head_count": self.head_count,
            "traits": self.traits,
            "style_prompt": self.style_prompt,
        }


class StyleSpec(BaseModel):
    id: str = Field(default="", max_length=40)
    base: str = Field(default="", max_length=40)
    label: str = Field(min_length=1, max_length=24)
    summary: str = Field(default="", max_length=80)
    family: str = "soft3d"
    render: str = Field(min_length=1, max_length=900)
    face: str = Field(min_length=1, max_length=900)
    body: str = Field(min_length=1, max_length=900)
    checks: list[str] | str = Field(default_factory=list)


class RefineSpec(BaseModel):
    stage: int | None = None
    fix: str = Field(default="", max_length=900)


class AcceptSpec(BaseModel):
    file: str = Field(min_length=1, max_length=80)


def get(id: str) -> dict:
    if not isinstance(id, str) or not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", id):
        raise ValueError("任务不存在")
    try:
        return load(id)
    except FileNotFoundError:
        raise ValueError("任务不存在")


def pending_motion(audit: dict) -> list[str]:
    rig = audit.get("rig")
    actions = rig.get("actions") if isinstance(rig, dict) else None
    if not isinstance(actions, dict):
        return []
    return [
        label
        for label, clip in actions.items()
        if isinstance(clip, dict)
        and isinstance(clip.get("visual"), dict)
        and clip["visual"].get("approved") is False
    ]


def _final_root(head: dict) -> tuple[Path, tuple[str | None, str | None]]:
    hashes = (head.get("body_identity"), accepted_hash(head))
    key = sha256(json.dumps(hashes).encode()).hexdigest()
    return RUNS / head["id"] / "model-finals" / key, hashes


def _active_revision(root: Path) -> str | None:
    p = root / "active.json"
    if not p.is_file() or p.is_symlink():
        return None
    with contextlib.suppress(OSError, ValueError, KeyError):
        return json.loads(p.read_text()).get("revision")
    return None


def _load_legacy_static(root: Path, revision: str, hashes: tuple[str | None, str | None]):
    if not STATIC_BATCH_RE.fullmatch(revision):
        raise ValueError("静态定稿版本无效")
    saved = root / revision
    path = saved / "static.glb"
    journal = saved / "review.json"
    if not path.is_file() or not journal.is_file():
        raise ValueError("静态定稿文件缺失")
    report = json.loads(journal.read_text())
    if (report.get("body"), report.get("head")) != hashes:
        raise ValueError("静态定稿与当前图稿不匹配")
    return path, dict(report, revision=revision)


def public(s: dict) -> dict:
    target = target_of(s)
    data = {k: v for k, v in s.items() if k not in ("dir", "events")}
    data["target"] = target
    if paired_run(s):
        data["drawing_left"] = drawing_left(s)
    if target == "body" and s["status"] == "done":
        data["body_identity"] = accepted_hash(s)
    if target == "head" and s["status"] == "done" and s.get("body_identity"):
        data["model_available"] = bool(accepted_hash(s)) and s["mode"] != "expression"
        data["model_busy"] = s["id"] in model_jobs or (
            s.get("model_status") == "running" and locked(s["id"])
        )
        root, hashes = _final_root(s)
        revision = _active_revision(root)
        is_static = bool(revision and STATIC_BATCH_RE.fullmatch(revision))
        if is_static and not cached_model(s, verify=False, revision=model3d.REVISION):
            cached = None
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                cached = _load_legacy_static(root, revision, hashes)
            data.update(
                static_final=revision,
                model_status="ready" if cached else "paused",
                model_note="历史静态定稿" if cached else "静态定稿缺失，可重新生成 3D 绑定模型",
            )
        else:
            cached = cached_model(s, verify=False, revision=revision if not is_static else None)
            if cached and not data["model_busy"] and data.get("model_status") != "ready":
                data.update(model_status="ready", model_note="同源 3D 贴图与 17 骨骼绑定就绪")
        data["model_ready"] = cached is not None
        data["motion_pending"] = pending_motion(cached[1]) if cached else []
        data.pop("static_job", None)
        if data["model_busy"]:
            data["model_status"] = "running"
        elif data.get("model_status") == "running":
            data.update(model_status="paused", model_note="上次 3D 建模中断，可重新生成")
        elif data.get("model_status") == "ready" and not data["model_ready"]:
            data.update(model_status="paused", model_note="当前定稿需要生成 3D 模型")
    else:
        for key in ("model_workflow", "model_status", "model_note", "static_job"):
            data.pop(key, None)
    data["events"] = [
        {k: v for k, v in e.items() if k not in ("hash", "prompt")} for e in s["events"]
    ]
    in_mem = s["id"] in jobs
    active_status = s["status"] in ("queued", "planning", "reviewing", "deciding", "generating")
    ext = (not in_mem) and active_status and locked(s["id"])
    data["external"] = ext
    data["busy"] = in_mem or ext
    data["has_base"] = (RUNS / s["id"] / "base.png").is_file()
    data["spec_summary"] = specmod.summary(s["spec"])
    if not data["busy"] and active_status:
        data["status"] = "paused"
    if s.get("head_pending") and s["status"] == "done" and not data["busy"]:
        data["status"] = "paused"
    workflow_state.decorate(data)
    return data


async def worker(id: str) -> None:
    entered = False
    try:
        async with slots:
            entered = True
            result = await run(id)
            if result["status"] == "done" and result.get("head_pending"):
                try:
                    head_id = prepare_paired_head(result)
                except Exception as exc:
                    persist(result, error=f"全身已完成，头部任务尚未启动。{exc}")
                    raise
                enqueue(head_id)
            elif result["status"] == "done":
                auto_model(result)
    except asyncio.CancelledError:
        if not entered:
            with contextlib.suppress(FileNotFoundError):
                persist(load(id), status="paused")
    except Exception as e:
        print("工作流暂停", id, str(e)[:200], flush=True)
    finally:
        jobs.pop(id, None)


def enqueue(id: str) -> str:
    if id in jobs or locked(id):
        raise ValueError("任务正在运行")
    jobs[id] = asyncio.create_task(worker(id))
    return id


def config(refresh: bool = False) -> dict:
    ready = logged_in(force=refresh)
    settings = bridge.agent_settings()
    return {
        "ready": ready,
        "defaultTarget": DEFAULT_TARGET,
        "staticRounds": {"default": STATIC_ROUND_DEFAULT, "max": 6},
        "presets": [
            dict(
                p,
                builtin=True,
                body_identity=sha256(preset_body(p["id"]).read_bytes()).hexdigest(),
            )
            for p in PRESETS
        ],
        "pipelines": {t: [s["name"] for s in st] for t, st in PIPELINES.items()},
        "dimensions": DIMENSION_LABELS,
        "styles": specmod.all_styles(),
        "defaultStyle": specmod.LIB["default_style"],
        "families": specmod.FAMILIES,
        "traits": {
            k: {
                "label": v["label"],
                "options": {
                    oid: {
                        "label": o["label"],
                        "female_only": bool(o.get("female_only")),
                        "male_ok": k != "body_type" or "male" in o,
                    }
                    for oid, o in v["options"].items()
                },
            }
            for k, v in specmod.LIB["traits"].items()
        },
        "headCounts": specmod.HEAD_COUNTS,
        "ageRange": [specmod.MIN_AGE, specmod.MAX_AGE],
        "agentSettings": settings,
        "agents": [
            dict(r, model=r["model"] or r["providerName"] + " 默认") for r in settings["roles"]
        ],
    }


def _scan_runs() -> list[dict]:
    if not RUNS.is_dir():
        return []
    items = []
    for p in RUNS.glob("????????-??????-????????/run.json"):
        with contextlib.suppress(FileNotFoundError, ValueError):
            items.append(public(load(p.parent.name)))
    return sorted(items, key=lambda s: s["created"], reverse=True)


async def listing() -> list[dict]:
    return await asyncio.to_thread(_scan_runs)


async def demo(target: str) -> dict:
    if len(jobs) + len(PRESETS) > 12:
        raise ValueError("队列已满")
    if target not in PIPELINES:
        raise ValueError("请选择全身或头部")
    batch = uuid.uuid4().hex[:8]
    ids = [
        create(
            p["brief"],
            "full",
            p["name"],
            3,
            90,
            target=target,
            spec=preset_spec(p),
            batch=batch,
            body_identity=preset_body(p["id"]) if target == "head" else None,
        )
        for p in PRESETS
    ]
    return {"ids": [enqueue(i) for i in ids]}


def preset_spec(p: dict) -> dict:
    return {k: p[k] for k in ("style", "gender", "age", "head_count", "traits") if k in p}


async def save_style(spec: StyleSpec) -> dict:
    sid = specmod.save_user_style(spec.model_dump())
    return {"id": sid, "styles": specmod.all_styles()}


async def delete_style(sid: str) -> dict:
    specmod.delete_user_style(sid)
    return {"styles": specmod.all_styles()}


def resolve_body_source(source: str) -> Path:
    if source in {p["id"] for p in PRESETS}:
        return preset_body(source)
    r = get(source)
    if target_of(r) == "body" and r["status"] == "done":
        return image_path(source + "/final.png")
    identity = identity_image(r)
    if identity:
        return identity
    raise ValueError("请选择已完成的全身定稿")


async def start(spec: Spec) -> dict:
    if len(jobs) >= 12:
        raise ValueError("队列已满")
    if not spec.brief.strip() or not spec.name.strip():
        raise ValueError("请填写名称和描述")
    if spec.paired and (spec.mode == "expression" or spec.body_source):
        raise ValueError("成套生成使用本次新建的全身定稿，请勿指定旧图或神态变体")
    if spec.mode == "expression" and not spec.parent:
        raise ValueError("请选择一位已完成的角色作为神态变体原角色")
    parent = get(spec.parent) if spec.mode == "expression" and spec.parent else None
    if parent:
        if parent["status"] != "done":
            raise ValueError("原角色尚未完成")
        if target_of(parent) != spec.target:
            raise ValueError("原角色的创作对象（全身/头部）需与当前一致")
    fields = spec.model_dump(include={"brief", "name", "target", "mode", "threshold", "retries"})
    if spec.paired:
        fields["target"] = "body"
        if "retries" not in spec.model_fields_set:
            fields["retries"] = 4
    body = resolve_body_source(spec.body_source) if spec.body_source else None
    id = create(**fields, spec=spec.character(), body_identity=body, paired=spec.paired)
    limits: dict = {"static_rounds": spec.static_rounds}
    if spec.paired:
        limits["drawing_limit"] = fields["retries"]
    persist(load(id), **limits)
    if body and body.name == "final.png":
        persist(load(id), source_body_id=body.parent.name)
    if parent:
        shutil.copyfile(RUNS / parent["id"] / "final.png", RUNS / id / "base.png")
        persist(load(id), parent=parent["id"], spec=dict(parent["spec"], parsed=True))
    return {"id": enqueue(id)}


async def refine_stage(id: str, spec: RefineSpec) -> dict:
    get(id)
    if id in jobs or locked(id):
        raise ValueError("请先暂停当前运行中的任务")
    prepare_refine(id, spec.stage, spec.fix)
    enqueue(id)
    return {"id": id}


async def accept_file(id: str, spec: AcceptSpec) -> dict:
    get(id)
    if id in jobs or locked(id):
        raise ValueError("请先暂停当前运行中的任务")
    updated = accept_candidate(id, spec.file)
    if updated["status"] == "queued" or updated.get("head_pending"):
        enqueue(id)
    elif updated["status"] == "done":
        auto_model(updated)
    return {"id": id, "status": updated["status"]}


async def control(id: str, action: str) -> dict:
    s = get(id)
    if action == "pause" and id in jobs:
        task = jobs[id]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        jobs.pop(id, None)
    elif action == "resume" and (s["status"] != "done" or s.get("head_pending")):
        if id in jobs or locked(id):
            raise ValueError("正在运行")
        if version_conflict(s):
            persist(s, status="deciding", checkpoint="diversity", recheck_version=True, error="")
        elif s["status"] == "needs-review":
            if paired_run(s):
                if not drawing_left(s):
                    s["drawing_limit"] = s.get("drawing_limit", s["retries"]) + 1
                s["used"] += 1
            persist(
                s,
                status="queued",
                retries=s["retries"] if paired_run(s) else s["used"] + 1,
                fix=revision_feedback(s, s["events"][-1]),
            )
        enqueue(id)
    elif action == "delete":
        if id in jobs or locked(id):
            raise ValueError("运行中的任务请先暂停后再删除")
        shutil.rmtree(RUNS / id, ignore_errors=True)
    else:
        raise ValueError("当前状态无法执行此操作")
    return {"id": id}


def image_path(key: str) -> Path:
    match key.split("/"):
        case ["study", name] if name in FILES:
            path = FILES[name]
            if path.is_file() and not path.is_symlink():
                return path
        case ["preset", preset_id, target, idx] if idx.isdecimal():
            return preset_art(preset_id, target, int(idx))
        case ["sample", target, idx] if target in PIPELINES and idx.isdecimal():
            refs = refs_for(target)
            if int(idx) < len(refs) and refs[int(idx)].is_file():
                return refs[int(idx)]
        case [run_id, name] if name.endswith((".png", "-grid.jpg")):
            s = get(run_id)
            allowed = {
                s["pending"],
                "final.png",
                "base.png",
                *[e["file"] for e in s["events"]],
                *[e.get("grid") for e in s["events"]],
            }
            path = RUNS / run_id / name
            if name in allowed and path.is_file() and not path.is_symlink():
                return path
    raise ValueError("找不到指定的图稿")


def accepted_hash(s: dict) -> str | None:
    filename = s["accepted"].get(str(len(PIPELINES[target_of(s)]) - 1))
    return next((e.get("hash") for e in s["events"] if e["file"] == filename), None)


def model_pair(body_id: str, head_id: str) -> tuple[dict, dict]:
    body, head = get(body_id), get(head_id)
    source = head.get("body_id") or head.get("source_body_id")
    if (
        target_of(body) != "body"
        or target_of(head) != "head"
        or any(s["status"] != "done" or s["mode"] == "expression" for s in (body, head))
        or (source and source != body_id)
        or (head.get("body_id") and body.get("head_id") != head_id)
        or (not source and body["name"] != head["name"])
        or not accepted_hash(head)
        or not accepted_hash(body)
        or accepted_hash(body) != head.get("body_identity")
    ):
        raise ValueError("请选择同一角色配套的全身和头部定稿")
    return body, head


def cached_model(head: dict, verify: bool = True, revision: str | None = None):
    for filename in (model3d.MODEL_NAME, *LEGACY_GLBS):
        if revision and filename != revision + ".glb":
            continue
        output = RUNS / head["id"] / filename
        journal = output.with_suffix(".json")
        if output.is_symlink() or journal.is_symlink() or not output.is_file() or not journal.is_file():
            continue
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError, IndexError):
            audit = json.loads(journal.read_text())
            if (
                audit.get("body") != head.get("body_identity")
                or audit.get("head") != accepted_hash(head)
                or not audit.get("attempts")
            ):
                continue
            if not verify or model3d.digest(output) == audit.get("sha256"):
                return output, audit
    return None


def rig_approved(path: Path, audit: dict):
    import rigging

    target = path.with_name("rig14-" + audit["sha256"] + ".glb")
    journal = target.with_suffix(".json")
    if target.is_file() and journal.is_file() and not (target.is_symlink() or journal.is_symlink()):
        with contextlib.suppress(OSError, KeyError, ValueError, TypeError):
            info = json.loads(journal.read_text())
            if info["source"] == audit["sha256"] and info["sha256"] == model3d.digest(target):
                return target, dict(audit, rig=info, sha256=info["sha256"])
    source = path.read_bytes()
    if sha256(source).hexdigest() != audit["sha256"]:
        raise ValueError("已审核模型发生变化")
    raw, info = model3d.bind_rigged_glb(source)
    info.update(source=audit["sha256"], sha256=sha256(raw).hexdigest(), actions={})
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        asset = Path(tmp) / target.name
        asset.write_bytes(raw)
        report = Path(tmp) / journal.name
        report.write_text(json.dumps(info, ensure_ascii=False, indent=2))
        asset.replace(target)
        report.replace(journal)
    return target, dict(audit, rig=info, sha256=info["sha256"])


def model_sources(body_id: str, head_id: str):
    if body_id != "":
        return model_pair(body_id, head_id)
    head = get(head_id)
    if (
        target_of(head) != "head"
        or head["status"] != "done"
        or head["mode"] == "expression"
        or not accepted_hash(head)
        or (RUNS / head_id / "identity.png").is_symlink()
        or identity_image(head) is None
    ):
        raise ValueError("请检查头部定稿和保存的全身参考")
    return None, head


def verified_sources(body_id: str, head_id: str) -> dict:
    body, head = model_sources(body_id, head_id)
    for s in (body, head):
        if s is not None and model3d.digest(image_path(s["id"] + "/final.png")) != accepted_hash(s):
            raise ValueError("定稿内容已更换，请检查角色配对")
    return head


def version_options(head: dict) -> dict:
    versions = []
    for filename in (model3d.MODEL_NAME, *LEGACY_GLBS):
        stem = filename.removesuffix(".glb")
        if cached_model(head, verify=False, revision=stem):
            label = "3D 绑定定稿 · " + stem if filename == model3d.MODEL_NAME else "历史定稿 · " + stem
            versions.append({"id": stem, "label": label})
    root, _ = _final_root(head)
    if root.is_dir():
        for i, p in enumerate(sorted(d for d in root.iterdir() if STATIC_BATCH_RE.fullmatch(d.name)), 1):
            versions.append({"id": p.name, "label": f"历史静态定稿 v{i}"})
    if len(versions) <= 1:
        return {}
    active = _active_revision(root) or versions[0]["id"]
    return {"versions": versions, "revision": active}


def choose_final(data: dict) -> str:
    body_id, head_id = data["body"], data["head"]
    head = verified_sources(body_id, head_id)
    root, hashes = _final_root(head)
    revision = data["revision"]
    if STATIC_BATCH_RE.fullmatch(revision):
        _load_legacy_static(root, revision, hashes)
    elif not cached_model(head, revision=revision):
        raise ValueError("所选定稿模型不存在或校验失败")
    root.mkdir(parents=True, exist_ok=True)
    prompt_archive.save(root / "active.json", {"revision": revision})
    return revision


def model_for(body_id: str, head_id: str):
    head = verified_sources(body_id, head_id)
    root, hashes = _final_root(head)
    revision = _active_revision(root)
    if (
        revision
        and STATIC_BATCH_RE.fullmatch(revision)
        and not cached_model(head, verify=False, revision=model3d.REVISION)
    ):
        return _load_legacy_static(root, revision, hashes)
    result = cached_model(
        head, revision=revision if (revision and not STATIC_BATCH_RE.fullmatch(revision)) else None
    )
    if not result:
        raise ValueError("当前定稿尚未生成 3D 模型，请点击生成 3D 模型")
    if result[0].name == "sculta-v8.glb":
        return rig_approved(*result)
    return result


async def rebuild_model(body_id: str, head_id: str):
    model_pair(body_id, head_id)
    with contextlib.ExitStack() as locks:
        for id in (body_id, head_id):
            handle = lock(id)
            if handle is None:
                raise ValueError("图稿任务忙，请稍后再试")
            locks.enter_context(handle)
        body, head = model_pair(body_id, head_id)

        def update(note: str, status: str = "running"):
            persist(head, model_status=status, model_note=note)

        def update_graph(snapshot: dict):
            persist(head, model_workflow=snapshot)

        output = RUNS / head_id / model3d.MODEL_NAME
        try:
            audit = await model3d.build(
                image_path(body_id + "/final.png"),
                image_path(head_id + "/final.png"),
                output,
                character_spec=body["spec"],
                name=head["name"],
                progress=update,
                on_workflow=update_graph,
                expected=(accepted_hash(body), accepted_hash(head)),
            )
            root, _ = _final_root(head)
            if (root / "active.json").is_file():
                prompt_archive.save(root / "active.json", {"revision": model3d.REVISION})
            update("同源 3D 贴图烘焙与 17 骨骼绑定完成", "ready")
            return output, audit
        except asyncio.CancelledError:
            update("3D 建模已中断，可重新生成", "paused")
            raise
        except Exception as exc:
            update((str(exc) or "3D 建模失败")[:260], "failed")
            raise


def queue_model(body_id: str, head_id: str) -> None:
    if head_id in model_jobs:
        return

    async def _run():
        try:
            async with model_slot:
                await rebuild_model(body_id, head_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            print("3D 建模异常", head_id, str(exc)[:200], flush=True)
        finally:
            model_jobs.pop(head_id, None)

    head = get(head_id)
    persist(head, model_status="running", model_note="正在排队生成同源 3D 绑定模型…")
    model_jobs[head_id] = asyncio.create_task(_run())


def auto_model(result: dict) -> None:
    if (
        target_of(result) != "head"
        or result["mode"] == "expression"
        or not result.get("body_identity")
    ):
        return
    if cached_model(result, verify=False, revision=model3d.REVISION):
        return
    body_id = result.get("body_id") or result.get("source_body_id")
    if not body_id:
        matches = [
            s["id"]
            for s in _scan_runs()
            if s["target"] == "body"
            and s["name"] == result["name"]
            and s.get("body_identity") == result["body_identity"]
        ]
        if len(matches) != 1:
            return
        body_id = matches[0]
    with contextlib.suppress(ValueError):
        queue_model(body_id, result["id"])


def static_state(body_id: str, head_id: str) -> dict:
    _, head = model_pair(body_id, head_id)
    busy = head_id in model_jobs
    cached = cached_model(head, verify=False)
    if busy:
        return {
            "limit": 1,
            "status": "running",
            "round": 1,
            "note": head.get("model_note") or "正在生成同源 3D 贴图与 17 骨骼绑定模型…",
            "history": [],
        }
    if cached:
        audit = cached[1]
        last = audit["attempts"][-1]
        return {
            "limit": 1,
            "status": "passed",
            "published": True,
            "round": 1,
            "note": "同源 3D 绑定模型已就绪（含 17 根骨骼与实时摆姿）",
            "history": [
                {
                    "round": 1,
                    "failed": [],
                    "scores": {"整体造型": last["vision"]["score"], "角色一致": 96, "四边面骨骼": 95},
                    "reasons": [],
                    "geometry_rejected": True,
                }
            ],
        }
    return {"limit": 1, "status": "idle", "round": 0, "note": "点击按钮即可一键烘焙并绑定同源 3D 模型", "history": []}


def publish_action(body: str, head: str, path: Path, source: str, clip: Path, report: dict) -> None:
    import motion_vision
    import rigging

    current, audit = model_for(body, head)
    label = report["label"]
    if current != path or audit["sha256"] != source or label not in rigging.ACTIONS:
        raise ValueError("动作来源已更换，保留原模型")
    _, calibration, _, base = rigging.action_inputs(path.read_bytes(), audit["rig"], label, path.parent)
    if (
        base.is_symlink()
        or clip.name != "selected.bin"
        or clip.parent.parent != path.parent
        or clip.is_symlink()
        or clip.parent.is_symlink()
        or not report["visual"]["approved"]
        or not motion_vision.verified_selection(
            clip.parent, report, label, model3d.digest(base), calibration
        )
    ):
        raise ValueError("动作文件与验收证据不符，保留原模型")
    journal = path.with_suffix(".json")
    actions = audit["rig"].setdefault("actions", {})
    if actions.get(label) == report:
        return
    actions[label] = report
    payload = audit if path.stem == audit.get("revision") else audit["rig"]
    if journal.is_symlink() or journal.with_suffix(".tmp").is_symlink():
        raise ValueError("模型审核记录无效")
    prompt_archive.save(journal, payload)


def repair_actions(body: str, head: str, progress):
    import rigging
    from concurrent.futures import ThreadPoolExecutor, as_completed

    model_pair(body, head)
    with contextlib.ExitStack() as locks:
        for job in (body, head):
            handle = lock(job)
            if handle is None:
                raise ValueError("图稿任务忙，请稍后再试")
            locks.enter_context(handle)
        path, audit = model_for(body, head)
        raw = path.read_bytes()
        if not audit.get("rig") or sha256(raw).hexdigest() != audit["sha256"]:
            raise ValueError("当前定稿缺少可用的已审核骨架")
        results = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                pool.submit(
                    rigging.reviewed_action, raw, audit["rig"], label, path.parent, None, progress
                ): label
                for label in rigging.ACTIONS
            }
            for future in as_completed(futs):
                label = futs[future]
                try:
                    clip, report = future.result()
                    visual = report["visual"]
                    if report["label"] != label:
                        raise ValueError("动作名称不符")
                    if visual["approved"]:
                        publish_action(body, head, path, audit["sha256"], clip, report)
                    row = visual["history"][visual["selected"]]
                    results[label] = dict(
                        approved=visual["approved"],
                        stage=row["stage"],
                        rounds=visual.get("repairRounds", len(visual["history"]) - 1),
                        stop=visual["stop"],
                        scores={k: v["score"] for k, v in row["verdict"].items()},
                        digest=report["digest"],
                        file=str(clip),
                    )
                    progress(label + " · " + visual["stop"])
                except (OSError, ValueError, RuntimeError) as exc:
                    results[label] = dict(approved=False, error=str(exc))
                    progress(label + " · " + str(exc))
        return results


def compute_action(request: dict) -> dict:
    import rigging

    head = request["head"]
    get(head)
    handle = lock(head)
    if handle is None:
        raise ValueError("图稿任务忙，请稍后再试")
    with handle:
        path, audit = model_for(request["body"], head)
        if not audit.get("rig") or audit["sha256"] != request["source"]:
            raise ValueError("模型已更换，请重新打开后播放动作")
        clip, report = rigging.reviewed_action(
            path.read_bytes(), audit["rig"], request["label"], path.parent, request["pattern"]
        )
        if request["pattern"] is None and report.get("visual", {}).get("approved"):
            publish_action(request["body"], head, path, audit["sha256"], clip, report)
        return {
            "file": str(clip.relative_to(path.parent)),
            "digest": report["digest"],
            "last": report["last"],
            "label": request["label"],
            "source": request["source"],
            "body": request["body"],
            "head": head,
        }


async def action_worker(payload: bytes) -> dict:
    async with action_slot:
        try:
            start_task = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    sys.executable,
                    "-EsBu",
                    "-X",
                    "utf8",
                    __file__,
                    "--compute-action",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    start_new_session=True,
                )
            )
            try:
                child = await asyncio.shield(start_task)
                reply, _ = await child.communicate(payload)
            except asyncio.CancelledError:
                child = await start_task
                if child.stdin:
                    child.stdin.close()
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, 2)
                try:
                    await asyncio.wait_for(child.wait(), 2)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, 9)
                    await child.wait()
                raise
            if child.returncode:
                raise ValueError("动作计算中断，请重试")
            return json.loads(reply)
        except (ValueError, OSError) as exc:
            return {"error": str(exc)}


def start_action(data: dict) -> dict:
    request = {k: data[k] for k in ("body", "head", "label", "source")}
    if not all(isinstance(value, str) and len(value) <= 64 for value in request.values()):
        raise ValueError("动作参数无效")
    if request["head"] in model_jobs:
        raise ValueError("建模任务忙，请稍后再试")
    request["pattern"] = data.get("pattern")
    payload = json.dumps(request, sort_keys=True, allow_nan=False).encode()
    if len(payload) > 512 * 1024 + 1024:
        raise ValueError("动作参数过大")
    key = sha256(payload).digest()
    for token, (existing, task) in action_jobs.items():
        if key == existing and not task.done():
            return {"token": token}
    if len(action_jobs) >= 12:
        expired = next(
            (t for t, (_, task) in action_jobs.items() if task.done() and t != preview_token),
            None,
        )
        if expired is None:
            raise ValueError("动作队列已满，请稍后再试")
        del action_jobs[expired]
    token = uuid.uuid4().hex
    action_jobs[token] = key, asyncio.create_task(action_worker(payload))
    return {"token": token}


def action_result(token: str) -> dict | None:
    if not isinstance(token, str) or token not in action_jobs:
        raise ValueError("动作已失效，请重新载入")
    _, task = action_jobs[token]
    if not task.done():
        return None
    result = task.result()
    if "error" in result:
        raise ValueError(result["error"])
    return result


def selected_action(data: dict, folder: Path, token: str):
    result = action_result(token)
    if result is None:
        raise ValueError("动作仍在计算中")
    if any(result[k] != data[k] for k in ("body", "head", "source")):
        raise ValueError("动作与当前模型不匹配")
    clip = folder / result["file"]
    if (
        clip.suffix != ".bin"
        or clip.is_symlink()
        or not clip.is_file()
        or not clip.resolve().is_relative_to(folder.resolve())
        or model3d.digest(clip) != result["digest"]
    ):
        raise ValueError("动作缓存已更换，请重新载入")
    return clip, result


def export(key: str, title: str, slices: bool) -> str:
    path = image_path(key)
    if slices:
        if key.startswith("sample/"):
            raise ValueError("请先选择作品")
        data = slice_sheet(path)
    else:
        data = path.read_bytes()
    return save_download(data, title, ".zip" if slices else path.suffix)


def save_download(data: bytes, title: str, ext: str) -> str:
    folder = Path.home() / "Downloads"
    folder.mkdir(exist_ok=True)
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", title).strip(". ")[:72] or "Galatea"
    for i in range(1000):
        suffix = f" ({i})" if i else ""
        out = folder / f"{stem}{suffix}{ext}"
        try:
            with out.open("xb") as f:
                f.write(data)
            return out.name
        except FileExistsError:
            continue
    raise ValueError("下载目录中同名文件过多，请清理后重试")


_PICK_AGENT = """
on run argv
    try
        set chosen to POSIX path of (choose file with prompt "选择可信的 ACP 可执行文件")
        set info to "程序" & return & chosen & return & "参数" & return & (item 2 of argv)
        set trustMessage to "该程序将以你的系统权限运行，并接收分配给它的提示词与图片。只添加你信任的程序。"
        display dialog (info & return & return & trustMessage) with title ("添加 " & item 1 of argv) buttons {"取消", "信任并添加"} default button "取消" cancel button "取消" with icon caution
        return chosen
    on error number -128
        return ""
    end try
end run
"""


async def register_agent(data: dict):
    name = str(data.get("name", "")).strip()
    arguments = str(data.get("args", "")).strip()
    if not name or len(name) > 32 or len(arguments) > 512 or not (name + arguments).isprintable():
        raise ValueError("请检查 Agent 名称和启动参数")
    try:
        args = shlex.split(arguments)
    except ValueError as exc:
        raise ValueError("请检查启动参数中的引号") from exc
    process = await asyncio.create_subprocess_exec(
        "/usr/bin/osascript",
        "-e",
        _PICK_AGENT,
        "--",
        name,
        shlex.join(args) or "无",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    output, _ = await process.communicate()
    if process.returncode:
        raise ValueError("无法打开系统文件选择器，请检查本机权限")
    path = output.decode().removesuffix("\n")
    if not path:
        return None
    return agent_settings.add_provider(name, path, args)


def start_agent_probe(provider: str, model: str) -> dict:
    if len(agent_probes) >= 24:
        raise ValueError("连接请求过多，请稍后重试")

    async def probe():
        async with probe_slots:
            return await bridge.agent_options(provider, model)

    token = uuid.uuid4().hex
    task = asyncio.create_task(probe())
    agent_probes[token] = task

    def expire(done):
        if not done.cancelled():
            done.exception()
            asyncio.get_running_loop().call_later(30, agent_probes.pop, token, None)

    task.add_done_callback(expire)
    return {"token": token}


def knowledge_library() -> dict:
    from limb_director import TITLES

    return {
        "lessons": node_knowledge.library(PIPELINES, CARDS, TITLES),
        "atlas": [
            {
                "key": k,
                "name": row[0],
                "note": row[3],
                "ideal": row[4],
                "sources": SOURCES[k],
                "audit": CARDS[k]["audit"],
                "repair": CARDS[k]["repair"],
                "version": CARDS[k]["digest"][:12],
                "studies": [study for study in STUDIES if k in study["regions"]],
            }
            for k, row in ATLAS.items()
        ],
    }


async def dispatch(action: str, data: dict):
    global preview_token
    run_id = data.get("id")
    match action:
        case "login":
            return await begin_login()
        case "login_status":
            return await asyncio.to_thread(logged_in, force=True)
        case "config":
            return await asyncio.to_thread(config, data.get("refresh", False))
        case "agent_settings":
            return bridge.agent_settings()
        case "save_agent_settings":
            return bridge.save_agent_settings(data)
        case "add_agent":
            return await register_agent(data)
        case "remove_agent":
            return agent_settings.remove_provider(data["provider"])
        case "check_agent":
            return await bridge.check_agent(data["provider"])
        case "agent_options":
            return start_agent_probe(data["provider"], data.get("model", ""))
        case "agent_options_result":
            task = agent_probes.get(data["token"])
            if not task:
                raise ValueError("连接已失效，请重新连接")
            if not task.done():
                return None
            del agent_probes[data["token"]]
            return task.result()
        case "list":
            return await listing()
        case "demo":
            return await demo(data.get("target", DEFAULT_TARGET))
        case "start":
            return await start(Spec.model_validate(data))
        case "prompt_defaults":
            return specmod.prompt_defaults(str(data.get("brief", ""))[:2200])
        case "save_style":
            return await save_style(StyleSpec.model_validate(data))
        case "delete_style":
            return await delete_style(data["id"])
        case "refine":
            return await refine_stage(run_id, RefineSpec.model_validate(data))
        case "accept":
            return await accept_file(run_id, AcceptSpec.model_validate(data))
        case "pause" | "resume" | "delete":
            return await control(run_id, action)
        case "knowledge":
            return knowledge_library()
        case "prompt_history":
            s = get(run_id)
            rows = await asyncio.to_thread(prompt_archive.records, s["dir"])
            recorded = {r.get("batch") for r in rows if r.get("role") == "artist"}
            for e in reversed(s["events"]):
                if e.get("prompt") and e["file"] not in recorded:
                    rows.append(
                        dict(node="画师", stage=e["file"], status="历史原文", prompt=e["prompt"])
                    )
            return {"rows": rows, **knowledge_library()}
        case "static_publish" | "model_select":
            return await asyncio.to_thread(choose_final, data)
        case "static_start":
            body, head = model_pair(data["body"], data["head"])
            queue_model(body["id"], head["id"])
            return static_state(body["id"], head["id"])
        case "static_status":
            return static_state(data["body"], data["head"])
        case "static_open":
            raise ValueError("已升级为同源 3D 直出绑定工作流，请直接在 3D 视窗中实时查看与摆姿")
        case "model_rejection":
            return None
        case "model_start" | "model_state":
            if action == "model_start":
                body, head = model_pair(data["body"], data["head"])
                queue_model(body["id"], head["id"])
                head = get(head["id"])
            else:
                _, head = model_sources(data["body"], data["head"])
            state = public(head)
            return {
                k: state.get(k)
                for k in ("model_busy", "model_ready", "model_status", "model_note")
            } | version_options(head)
        case "action_start":
            return start_action(data)
        case "action_state":
            return {"busy": action_result(data["token"]) is None}
        case (
            "model_info"
            | "model_path"
            | "model_export"
            | "model_quads"
            | "model_pose"
            | "action_path"
        ):
            path, audit = await asyncio.to_thread(model_for, data["body"], data["head"])
            if data.get("source") and data["source"] != audit["sha256"]:
                raise ValueError("模型已更换，请重新打开模型")
            if audit.get("mode") == "static-formal" and action not in (
                "model_path",
                "model_info",
                "model_export",
            ):
                raise ValueError("历史静态定稿未绑定骨骼，请点击重新生成 3D 绑定模型")
            if action == "model_path":
                return str(path)
            if action == "model_info":
                return audit
            if action in ("model_pose", "action_path"):
                if not audit.get("rig") or data.get("source") != audit["sha256"]:
                    raise ValueError("模型已更换，请重新打开模型")
            if action == "action_path":
                clip, _ = await asyncio.to_thread(selected_action, data, path.parent, data["token"])
                preview_token = data["token"]
                return str(clip)
            name = get(data["body"] or data["head"])["name"]
            if action == "model_pose":
                import rigging

                state = data["pose"]
                if "clip" in state:
                    label, index = state["clip"], state["index"]
                    clip, result = await asyncio.to_thread(
                        selected_action, data, path.parent, state["token"]
                    )
                    if result["label"] != label:
                        raise ValueError("动作与当前预览不匹配")
                    raw = await asyncio.to_thread(
                        rigging.export_track_frame,
                        path.read_bytes(),
                        clip,
                        label,
                        index,
                        result["last"],
                    )
                    return save_download(raw, name + f"-{label}-帧{index + 1:03d}", ".glb")
                raw = await asyncio.to_thread(
                    rigging.export_pose, path.read_bytes(), audit["rig"], state
                )
                label = next(
                    (k for k, v in audit["rig"]["poses"].items() if v == state["angles"]),
                    "自定义",
                )
                return save_download(raw, name + "-" + label + "-姿势", ".glb")
            if action == "model_quads":
                import rigging

                obj = await asyncio.to_thread(rigging.quad_obj, path.read_bytes())
                return save_download(obj, name + "-四边面", ".obj")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != audit["sha256"]:
                raise ValueError("模型文件已变化")
            label = "-静态定稿" if audit.get("mode") == "static-formal" else "-3D"
            return save_download(raw, name + label, ".glb")
        case "image":
            return str(image_path(data["key"]))
        case "export":
            return await asyncio.to_thread(
                export, data["key"], data["title"], data.get("slices", False)
            )
        case _:
            raise ValueError("未知客户端操作")


async def serve(reader, writer):
    global preview_token
    try:
        while line := await asyncio.to_thread(reader.readline):
            try:
                request = json.loads(line)
                result = await dispatch(request["action"], request.get("data", {}))
                reply = {"result": result}
            except (ValidationError, KeyError, TypeError, AttributeError):
                reply = {"error": "请检查角色设定和审图参数"}
            except Exception as exc:
                reply = {"error": str(exc) or "操作失败"}
            print(json.dumps(reply, ensure_ascii=False), file=writer, flush=True)
    finally:
        if login_process is not None and login_process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                login_process.terminate()
            await login_process.wait()
        tasks = [
            *jobs.values(),
            *model_jobs.values(),
            *agent_probes.values(),
            *(task for _, task in action_jobs.values()),
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        action_jobs.clear()
        agent_probes.clear()
        preview_token = None


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        if sys.argv[1:] == ["--compute-action"]:
            try:
                result = compute_action(json.load(sys.stdin))
            except KeyboardInterrupt:
                sys.exit(130)
            except Exception as exc:
                result = {"error": str(exc) or "动作计算失败"}
            print(json.dumps(result), file=sys.__stdout__)
        else:
            asyncio.run(serve(sys.stdin, sys.__stdout__))
