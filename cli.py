"""Galatea Studio CLI · 3D-First parametric clay + AI style sheets + 17-bone rigged GLB."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import shutil
import sys
import uuid
import zipfile
from pathlib import Path

import blender_rig
import spec as specmod
from artist import DEFAULT_TARGET, PRESETS, preset_body, stages_for, target_of
from bridge import ACP, ROLES, env, logged_in, role_config
from engine import (
    RUNS,
    create,
    load,
    persist,
    prepare_paired_head,
    prepare_refine,
    run,
    slice_turnaround,
)


def result_review(job: dict) -> dict:
    events = job.get("events", [])
    if job["status"] != "done":
        return events[-1] if events else {}
    final_stage = len(stages_for(target_of(job))) - 1
    filename = job["accepted"].get(str(final_stage))
    return next((event for event in reversed(events) if event["file"] == filename), {})


def export_slices_to_disk(job_id: str) -> dict:
    archive = slice_turnaround(job_id)
    d = Path(load(job_id)["dir"])
    zip_path = d / "slices.zip"
    zip_path.write_bytes(archive)
    out_dir = d / "slices"
    out_dir.mkdir(exist_ok=True)
    extracted = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        for name in zf.namelist():
            dest = out_dir / name
            dest.write_bytes(zf.read(name))
            extracted[name] = str(dest)
    return {"slices_zip": str(zip_path), "slices_dir": str(out_dir), "slices": extracted}


def _record_for(r: dict, export_slices: bool) -> dict:
    d = Path(r["dir"])
    review = result_review(r)
    item = {
        "id": r["id"],
        "name": r["name"],
        "target": r["target"],
        "mode": r["mode"],
        "spec": specmod.summary(r["spec"]),
        "status": r["status"],
        "score": review.get("score"),
        "scores": review.get("scores"),
        "accepted": {k: str(d / v) for k, v in r.get("accepted", {}).items()},
        "final_png": str(d / "final.png") if (d / "final.png").is_file() else None,
        "warnings": r.get("warnings", []),
        "error": r.get("error", ""),
    }
    if export_slices and item["final_png"]:
        item.update(export_slices_to_disk(r["id"]))
    return item


async def main() -> int:
    cli = argparse.ArgumentParser(
        description="Galatea Studio (伽拉忒亚) · 3D 参数化素体先行 + AI 自动角色三视图与 17 骨骼 GLB 工坊"
    )
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--model",
        nargs=2,
        metavar=("BODY_ID", "HEAD_ID"),
        help="用配套的全身和头部定稿一键正交烘焙贴图并绑定 17 骨骼 GLB",
    )
    g.add_argument(
        "--repair-actions",
        nargs=2,
        metavar=("BODY_ID", "HEAD_ID"),
        help="对已绑定的 3D 模型生成与复核抬膝、半蹲连续动作轨道",
    )
    g.add_argument("--check", action="store_true", help="检查本机 Codex 登录、ACP 与 Blender 5.3/Sculta 就绪状态")
    g.add_argument("--demo", action="store_true", help="批量生成晴芽、绯夏、霜岚三位预设角色")
    g.add_argument("--prompt", help="新角色的美术、骨相与体态描述")
    g.add_argument("--resume", nargs="+", help="继续暂停、失败或待精修的任务编号")
    g.add_argument("--list-styles", action="store_true", help="列出可选风格与五官/体型特征")

    cli.add_argument(
        "--target",
        choices=["body", "head"],
        default=DEFAULT_TARGET,
        help="body: 全身三阶段；head: 头部四阶段",
    )
    cli.add_argument(
        "--paired",
        action="store_true",
        help="全自动成套流水线：同源 3D 白模 → 全身彩稿 → 高精头部彩稿 → 贴图烘焙与 17 骨骼绑定 GLB",
    )
    cli.add_argument("--mode", choices=["full", "direct", "expression"], default="full")
    cli.add_argument("--parent", default="", help="expression 模式下引用的已完成原角色编号")
    cli.add_argument("--fix", default="", help="配合 --resume 对指定任务附加的精修意见")
    cli.add_argument("--stage", type=int, default=None, help="配合 --resume --fix 指定要精修的阶段索引(0起始)")
    cli.add_argument("--name", default="自定义")
    cli.add_argument("--threshold", default=90, type=int)
    cli.add_argument("--retries", default=2, type=int)
    cli.add_argument("--style", default="auto", help="按描述识别画风，也可指定 --list-styles 中的编号")
    cli.add_argument("--gender", choices=["auto", "female", "male"], default="auto")
    cli.add_argument("--age", type=int, default=None, help=f"年龄（{specmod.MIN_AGE}~{specmod.MAX_AGE}）")
    cli.add_argument("--heads", choices=["auto", *specmod.HEAD_COUNTS], default="auto", help="头身比")
    cli.add_argument(
        "--trait",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="指定五官/体型特征，可重复，例如 --trait eye_shape=tareme",
    )
    cli.add_argument("--slices", action="store_true", help="完成后自动导出正/斜侧/正侧等高切片 PNG 与 slices.zip")
    cli.add_argument("--json", action="store_true", help="向 stdout 输出纯 JSON 结果（进度日志走 stderr）")
    a = cli.parse_args()

    if a.json:
        os.environ["GALATEA_JSON_STDERR"] = "1"

    if a.repair_actions:
        from desktop import repair_actions

        try:
            results = repair_actions(
                *a.repair_actions, progress=lambda msg: sys.stderr.write(msg + "\n")
            )
            passed = all(v["approved"] for v in results.values())
            print(json.dumps(dict(ok=passed, actions=results), ensure_ascii=False, indent=2))
            return 0 if passed else 1
        except (OSError, ValueError, RuntimeError) as exc:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
            return 1

    if a.model:
        from desktop import rebuild_model

        try:
            path, audit = await rebuild_model(*a.model)
        except (OSError, ValueError, RuntimeError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            return 1
        print(json.dumps({"ok": True, "glb": str(path), "review": audit}, ensure_ascii=False, indent=2))
        return 0

    if a.list_styles:
        info = {
            "styles": {
                k: {"label": v["label"], "family": v.get("family"), "summary": v.get("summary", "")}
                for k, v in specmod.all_styles().items()
            },
            "traits": {
                k: {oid: o["label"] for oid, o in v["options"].items()}
                for k, v in specmod.LIB["traits"].items()
            },
            "head_counts": specmod.HEAD_COUNTS,
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if a.check:
        ready = logged_in(force=True)
        rig_env = blender_rig.blender_ready()
        info = {
            "ok": ready and rig_env["ready"],
            "ready": ready,
            "codex_path": env().get("CODEX_PATH", ""),
            "acp_installed": ACP.is_file(),
            "rig3d": rig_env,
            "agents": {r: role_config(r) for r in ROLES},
        }
        if a.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print("就绪" if info["ok"] else "未就绪", info)
        return 0 if info["ok"] else 1

    if a.resume:
        ids = a.resume
        for id in ids:
            s = load(id)
            if a.fix or a.stage is not None or s["status"] == "needs-review":
                prepare_refine(id, stage=a.stage, fix=a.fix)
    else:
        if a.mode == "expression" and not a.parent:
            raise SystemExit("expression 模式需通过 --parent 指定已完成角色编号")
        parent = load(a.parent) if a.mode == "expression" and a.parent else None
        if parent:
            if parent["status"] != "done":
                raise SystemExit("原角色尚未完成")
            if target_of(parent) != a.target:
                raise SystemExit("原角色的 target（body/head）需与当前一致")
        traits = {}
        for item in a.trait:
            key, _, val = item.partition("=")
            traits[key.strip()] = val.strip()
        custom = {
            "style": a.style,
            "gender": a.gender,
            "age": a.age,
            "head_count": a.heads,
            "traits": traits,
        }
        if a.demo:
            specs = [
                dict(
                    p,
                    character={
                        k: p[k]
                        for k in ("style", "gender", "age", "head_count", "traits")
                        if k in p
                    },
                )
                for p in PRESETS
            ]
        else:
            specs = [{"name": a.name, "brief": a.prompt, "character": custom}]
        target = "body" if a.paired else a.target
        retries = (
            (4 if a.paired else 3)
            if (a.paired or a.demo) and "--retries" not in sys.argv
            else a.retries
        )
        batch = uuid.uuid4().hex[:8] if len(specs) > 1 else None
        ids = []
        for p in specs:
            try:
                id = create(
                    p["brief"],
                    a.mode,
                    p["name"],
                    retries,
                    a.threshold,
                    target=target,
                    spec=p["character"],
                    batch=batch,
                    body_identity=preset_body(p["id"])
                    if a.demo and target == "head" and not parent
                    else None,
                    paired=a.paired,
                )
            except ValueError as e:
                raise SystemExit(str(e)) from e
            if a.paired:
                persist(load(id), drawing_limit=retries)
            if parent:
                shutil.copyfile(RUNS / parent["id"] / "final.png", RUNS / id / "base.png")
                persist(load(id), parent=parent["id"], spec=dict(parent["spec"], parsed=True))
            ids.append(id)

    log_out = sys.stderr if a.json else sys.stdout
    print("任务", *ids, file=log_out, flush=True)
    sem = asyncio.Semaphore(3)

    async def guarded(job_id: str):
        async with sem:
            res = await run(job_id)
            if res["status"] == "done" and res.get("head_pending"):
                head_id = prepare_paired_head(res)
                print("启动成套高精头部任务", head_id, file=log_out, flush=True)
                head_res = await run(head_id)
                glb_info = None
                if head_res["status"] == "done":
                    from desktop import rebuild_model

                    print("正在烘焙并绑定 17 骨骼 3D 模型…", file=log_out, flush=True)
                    glb_path, audit = await rebuild_model(res["id"], head_id)
                    glb_info = {
                        "glb": str(glb_path),
                        "sha256": audit["sha256"],
                        "bones": audit["rig"]["bones"],
                        "quads": audit["rig"]["quads"],
                        "score": audit["attempts"][-1]["vision"]["score"],
                    }
                    print("3D 模型完成", glb_path, file=log_out, flush=True)
                return (res, head_res, glb_info)
            return res

    results = await asyncio.gather(*(guarded(i) for i in ids), return_exceptions=True)
    records = []
    has_failure = False

    for id, r in zip(ids, results):
        if isinstance(r, Exception):
            has_failure = True
            if not a.json:
                print(id, repr(r), file=sys.stderr)
            records.append({"id": id, "status": "failed", "error": str(r)})
            continue

        if isinstance(r, tuple):
            body_r, head_r, glb_info = r
            if body_r["status"] != "done" or head_r["status"] != "done" or not glb_info:
                has_failure = True
            body_rec = _record_for(body_r, a.slices)
            head_rec = _record_for(head_r, a.slices)
            head_rec["model_3d"] = glb_info
            records.extend([body_rec, head_rec])
            if not a.json:
                print(body_r["id"], "body", body_r["status"], body_r["dir"])
                print(head_r["id"], "head", head_r["status"], head_r["dir"], glb_info)
            continue

        if r["status"] != "done":
            has_failure = True
        rec = _record_for(r, a.slices)
        records.append(rec)
        if not a.json:
            print(id, r["target"], r["status"], r["warnings"], r["error"], r["dir"])

    if a.json:
        print(json.dumps({"ok": not has_failure, "runs": records}, ensure_ascii=False, indent=2))
    return int(has_failure)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
