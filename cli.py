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

import spec as specmod
from artist import DEFAULT_TARGET, PRESETS, target_of
from bridge import ACP, ROLES, env, logged_in, role_config
from engine import RUNS, create, load, persist, prepare_refine, run, slice_turnaround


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


async def main():
    cli = argparse.ArgumentParser(
        description="Galatea Studio (伽拉忒亚) · 2.5D/3D 九头身角色三视图生成工坊"
    )
    g = cli.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="检查本机 Codex 登录与 ACP 环境就绪状态")
    g.add_argument("--demo", action="store_true", help="批量生成晴芽、绯夏、霜岚三位预设角色")
    g.add_argument("--prompt", help="新角色的美术、骨相与体态描述")
    g.add_argument("--resume", nargs="+", help="继续暂停、失败或待精修的任务编号")
    g.add_argument("--list-styles", action="store_true", help="列出可选风格与五官/体型特征")
    cli.add_argument(
        "--target",
        choices=["body", "head"],
        default=DEFAULT_TARGET,
        help="body: 全身三阶段（2.5D白模→全身肌肤→流线肌肉体态）；head: 头部四阶段",
    )
    cli.add_argument("--mode", choices=["full", "direct", "expression"], default="full")
    cli.add_argument("--parent", default="", help="expression 模式下引用的已完成原角色编号")
    cli.add_argument("--fix", default="", help="配合 --resume 对指定任务附加的精修意见")
    cli.add_argument("--stage", type=int, default=None, help="配合 --resume --fix 指定要精修的阶段索引(0起始)")
    cli.add_argument("--name", default="自定义")
    cli.add_argument("--threshold", default=90, type=int)
    cli.add_argument("--retries", default=2, type=int)
    cli.add_argument("--style", default=specmod.LIB["default_style"], help="风格编号，见 --list-styles")
    cli.add_argument("--gender", choices=["auto", "female", "male"], default="auto")
    cli.add_argument("--age", type=int, default=None, help=f"年龄（{specmod.MIN_AGE}~{specmod.MAX_AGE}），缺省时从描述中解析")
    cli.add_argument("--heads", choices=specmod.HEAD_COUNTS, default="9", help="头身比")
    cli.add_argument(
        "--trait",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="指定五官/体型特征，可重复，例如 --trait eye_shape=tareme；未指定的特征自动防雷同",
    )
    cli.add_argument("--slices", action="store_true", help="完成后自动导出正/斜侧/正侧等高切片 PNG 与 slices.zip")
    cli.add_argument("--json", action="store_true", help="向 stdout 输出纯 JSON 结果（进度日志改走 stderr，供 Agent 调用）")
    a = cli.parse_args()

    if a.json:
        os.environ["GALATEA_JSON_STDERR"] = "1"

    if a.list_styles:
        info = {
            "styles": {k: {"label": v["label"], "family": v.get("family"), "summary": v.get("summary", "")} for k, v in specmod.all_styles().items()},
            "traits": {k: {oid: o["label"] for oid, o in v["options"].items()} for k, v in specmod.LIB["traits"].items()},
            "head_counts": specmod.HEAD_COUNTS,
        }
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if a.check:
        ready = logged_in(force=True)
        info = {
            "ok": ready,
            "ready": ready,
            "codex_path": env().get("CODEX_PATH", ""),
            "acp_installed": ACP.is_file(),
            "agents": {r: role_config(r) for r in ROLES},
        }
        if a.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            print("就绪" if ready else "未就绪：请执行 codex login 登录 ChatGPT", info)
        return 0 if ready else 1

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
                dict(p, character={k: p[k] for k in ("style", "gender", "age", "head_count", "traits") if k in p})
                for p in PRESETS
            ]
        else:
            specs = [{"name": a.name, "brief": a.prompt, "character": custom}]
        retries = 3 if a.demo and "--retries" not in sys.argv else a.retries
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
                    target=a.target,
                    spec=p["character"],
                    batch=batch,
                )
            except ValueError as e:
                raise SystemExit(str(e)) from e
            if parent:
                shutil.copyfile(RUNS / parent["id"] / "final.png", RUNS / id / "base.png")
                persist(load(id), parent=parent["id"], spec=dict(parent["spec"], parsed=True))
            ids.append(id)

    log_out = sys.stderr if a.json else sys.stdout
    print("任务", *ids, file=log_out, flush=True)
    sem = asyncio.Semaphore(3)

    async def guarded(job_id):
        async with sem:
            return await run(job_id)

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

        if r["status"] != "done":
            has_failure = True
        d = Path(r["dir"])
        last_ev = r["events"][-1] if r.get("events") else {}
        item = {
            "id": id,
            "name": r["name"],
            "target": r["target"],
            "mode": r["mode"],
            "spec": specmod.summary(r["spec"]),
            "status": r["status"],
            "score": last_ev.get("score"),
            "scores": last_ev.get("scores"),
            "accepted": {k: str(d / v) for k, v in r.get("accepted", {}).items()},
            "final_png": str(d / "final.png") if (d / "final.png").is_file() else None,
            "warnings": r.get("warnings", []),
            "error": r.get("error", ""),
        }
        if a.slices and item["final_png"]:
            item.update(export_slices_to_disk(id))
        records.append(item)
        if not a.json:
            print(id, r["target"], r["status"], r["warnings"], r["error"], r["dir"])

    if a.json:
        print(json.dumps({"ok": not has_failure, "runs": records}, ensure_ascii=False, indent=2))
    return int(has_failure)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
