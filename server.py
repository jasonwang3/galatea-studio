"""Loopback-only character studio."""

import asyncio
import contextlib
import os
import re
import shutil
import sys
import urllib.parse
import uuid
import webbrowser
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from artist import (
    DEFAULT_TARGET,
    DIMENSION_LABELS,
    PIPELINES,
    PRESETS,
    REFS,
    ROOT,
    STAGES,
    refs_for,
    target_of,
)
import spec as specmod
from bridge import ROLES, logged_in, role_config
from engine import (
    RUNS,
    accept_candidate,
    create,
    load,
    locked,
    persist,
    prepare_refine,
    run,
    slice_turnaround,
)

jobs = {}
slots = asyncio.Semaphore(3)


@contextlib.asynccontextmanager
async def lifespan(app):
    yield
    current = list(jobs.values())
    for t in current:
        t.cancel()
    await asyncio.gather(*current, return_exceptions=True)


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)


@app.middleware("http")
async def local(request: Request, call_next):
    host = request.headers.get("host", "")
    if not re.fullmatch(r"(localhost|127\.0\.0\.1)(:\d+)?", host):
        return JSONResponse({"detail": "本机访问"}, 403)
    if request.method in ("POST", "DELETE") and (
        request.headers.get("x-galatea") != "studio"
        or request.headers.get("origin", "http://" + host) != "http://" + host
    ):
        return JSONResponse({"detail": "请从工作台提交"}, 403)
    r = await call_next(request)
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; base-uri 'none'"
    )
    return r


class Spec(BaseModel):
    brief: str = Field(min_length=1, max_length=2200)
    name: str = Field(min_length=1, max_length=42)
    target: Literal["body", "head"] = DEFAULT_TARGET
    mode: Literal["full", "direct", "expression"] = "full"
    threshold: int = Field(default=90, ge=75, le=98)
    retries: int = Field(default=2, ge=0, le=5)
    parent: str = ""
    style: str = Field(default=specmod.LIB["default_style"], max_length=40)
    gender: Literal["auto", "female", "male"] = "auto"
    age: int | None = Field(default=None, ge=specmod.MIN_AGE, le=specmod.MAX_AGE)
    head_count: str = "9"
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


def get(id):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[a-f0-9]{8}", id):
        raise HTTPException(404)
    try:
        return load(id)
    except FileNotFoundError:
        raise HTTPException(404)


def public(s):
    target = target_of(s)
    data = {k: v for k, v in s.items() if k not in ("dir", "events")}
    data["target"] = target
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
    return data


async def worker(id):
    entered = False
    try:
        async with slots:
            entered = True
            await run(id)
    except asyncio.CancelledError:
        if not entered:
            with contextlib.suppress(FileNotFoundError):
                persist(load(id), status="paused")
    except Exception as e:  # noqa: BLE001 — isolate each background job
        print("工作流暂停", id, str(e)[:200], flush=True)
    finally:
        jobs.pop(id, None)


def enqueue(id):
    if id in jobs or locked(id):
        raise HTTPException(409, "任务正在运行")
    jobs[id] = asyncio.create_task(worker(id))
    return id


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/config")
def config(refresh: bool = False):
    ready = logged_in(force=refresh)
    return {
        "ready": ready,
        "defaultTarget": DEFAULT_TARGET,
        "presets": PRESETS,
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
        "agents": [
            {"role": r, "name": n, "model": role_config(r)["model"] or "Codex 默认", "effort": role_config(r)["effort"]}
            for r, (n, _) in ROLES.items()
        ],
        # Keep 'stages' with head stages for backward compatibility
        "stages": [s["name"] for s in STAGES],
    }


def _scan_runs():
    if not RUNS.is_dir():
        return []
    items = []
    for p in RUNS.glob("????????-??????-????????/run.json"):
        with contextlib.suppress(FileNotFoundError, ValueError):
            items.append(public(load(p.parent.name)))
    return sorted(items, key=lambda s: s["created"], reverse=True)


@app.get("/api/runs")
async def listing():
    return await asyncio.to_thread(_scan_runs)


@app.post("/api/demo")
async def demo(request: Request):
    if len(jobs) > 9:
        raise HTTPException(429, "队列已满")
    target = DEFAULT_TARGET
    with contextlib.suppress(Exception):
        body = await request.json()
        if isinstance(body, dict) and body.get("target") in PIPELINES:
            target = body["target"]
    batch = uuid.uuid4().hex[:8]
    ids = [
        create(p["brief"], "full", p["name"], 3, 90, target=target, spec=preset_spec(p), batch=batch)
        for p in PRESETS
    ]
    return {"ids": [enqueue(i) for i in ids]}


def preset_spec(p):
    return {k: p[k] for k in ("style", "gender", "age", "head_count", "traits") if k in p}


@app.post("/api/styles")
async def save_style(spec: StyleSpec):
    try:
        sid = specmod.save_user_style(spec.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"id": sid, "styles": specmod.all_styles()}


@app.post("/api/styles/{sid}/delete")
async def delete_style(sid: str):
    try:
        specmod.delete_user_style(sid)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return {"styles": specmod.all_styles()}


@app.post("/api/runs")
async def start(spec: Spec):
    if len(jobs) >= 12:
        raise HTTPException(429, "队列已满")
    if not spec.brief.strip() or not spec.name.strip():
        raise HTTPException(422, "请填写名称和描述")
    if spec.mode == "expression" and not spec.parent:
        raise HTTPException(400, "请选择一位已完成的角色作为神态变体原角色")
    parent = get(spec.parent) if spec.mode == "expression" and spec.parent else None
    if parent:
        if parent["status"] != "done":
            raise HTTPException(400, "原角色尚未完成")
        if target_of(parent) != spec.target:
            raise HTTPException(400, "原角色的创作对象（全身/头部）需与当前一致")
    fields = spec.model_dump(include={"brief", "name", "target", "mode", "threshold", "retries"})
    try:
        id = create(**fields, spec=spec.character())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if parent:
        shutil.copyfile(RUNS / parent["id"] / "final.png", RUNS / id / "base.png")
        persist(load(id), parent=parent["id"], spec=dict(parent["spec"], parsed=True))
    return {"id": enqueue(id)}


@app.post("/api/runs/{id}/refine")
async def refine_stage(id: str, spec: RefineSpec):
    get(id)
    if id in jobs or locked(id):
        raise HTTPException(409, "请先暂停当前运行中的任务")
    try:
        prepare_refine(id, spec.stage, spec.fix)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    enqueue(id)
    return {"id": id}


@app.post("/api/runs/{id}/accept")
async def accept_file(id: str, spec: AcceptSpec):
    get(id)
    if id in jobs or locked(id):
        raise HTTPException(409, "请先暂停当前运行中的任务")
    try:
        updated = accept_candidate(id, spec.file)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    if updated["status"] == "queued":
        enqueue(id)
    return {"id": id, "status": updated["status"]}


@app.post("/api/runs/{id}/{action}")
async def control(id: str, action: str):
    s = get(id)
    if action == "pause" and id in jobs:
        task = jobs[id]
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        jobs.pop(id, None)
    elif action == "resume" and s["status"] != "done":
        if id in jobs or locked(id):
            raise HTTPException(409, "正在运行")
        if s["status"] == "needs-review":
            last = s["events"][-1] if s["events"] else {}
            fix_text = " ".join(
                last.get("fatal", []) + ([last["fix"]] if last.get("fix") else [])
            )[:900]
            persist(
                s,
                status="queued",
                retries=s["used"] + 1,
                fix=fix_text,
            )
        enqueue(id)
    elif action == "delete":
        if id in jobs or locked(id):
            raise HTTPException(409, "运行中的任务请先暂停后再删除")
        shutil.rmtree(RUNS / id, ignore_errors=True)
    else:
        raise HTTPException(409, "当前状态无法执行此操作")
    return {"id": id}


@app.get("/api/runs/{id}/slices")
async def download_slices(id: str, file: str = "final.png"):
    s = get(id)
    try:
        archive = await asyncio.to_thread(slice_turnaround, id, file)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    safe_name = urllib.parse.quote(f"{s['name']}-{target_of(s)}-三视切片.zip")
    return Response(
        content=archive,
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{safe_name}"},
    )


@app.get("/image/sample/{target}/{idx}")
def sample_by_target(target: str, idx: int):
    if target not in PIPELINES:
        raise HTTPException(404)
    refs = refs_for(target)
    if not (0 <= idx < len(refs)) or not refs[idx].is_file():
        raise HTTPException(404)
    return FileResponse(refs[idx])


@app.get("/image/{id}/{name}")
def image(id: str, name: str):
    if id == "sample" and name in ["0", "1", "2", "3"]:
        return FileResponse(REFS[int(name)])
    s = get(id)
    allowed = {
        s["pending"],
        "final.png",
        "base.png",
        *[e["file"] for e in s["events"]],
        *[e["grid"] for e in s["events"] if e.get("grid")],
    }
    if name not in allowed or not (RUNS / id / name).is_file():
        raise HTTPException(404)
    return FileResponse(RUNS / id / name)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True))
if __name__ == "__main__":
    import threading

    port = int(os.getenv("GALATEA_PORT", "8749"))
    url = f"http://127.0.0.1:{port}"
    if "--open" in sys.argv:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False)
