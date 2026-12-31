"""Immutable approved static exports, separate from mutable review and rig work."""
import json
import re
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path

import face_fit
import model_flow as flow
import prompt_archive
import static_review as review

BATCH = re.compile(r"static-[0-9a-f]{32}")


def folder(base, hashes):
    key = sha256(json.dumps(hashes).encode()).hexdigest()
    root = base / "model-finals" / key
    if root.parent.is_symlink() or root.is_symlink():
        raise ValueError("定稿目录无效")
    return root


def active(root):
    path = root / "active.json"
    if not path.is_file() or path.is_symlink():
        return None
    return json.loads(path.read_text())["revision"]


def revisions(root):
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if BATCH.fullmatch(p.name) and not p.is_symlink()
         and p.is_dir() and (p / "receipt.json").is_file()),
        key=lambda p: p.stat().st_mtime_ns,
    )


def checked(root, *names):
    p = root.joinpath(*names)
    if root.is_symlink() or p.resolve() != root.resolve().joinpath(*names) or not p.is_file():
        raise ValueError("验收文件缺失或路径无效")
    return p


def validate(report, hashes):
    last = report["attempts"][-1]
    if (
        report["mode"] != "static-formal" or report["approved"] is not True
        or (report["body"], report["head"]) != hashes or "rig" in report
        or last["failed"] or last["sha256"] != report["sha256"]
        or not last["vision"]["same_identity"] or last["vision"]["issues"]
        or last["projection"]["failed"] or flow.physical_defects(last) or flow.defects(last)
        or review.failures(last, last["projection"]["target"])
    ):
        raise ValueError("静态定稿未通过全部审核或图稿已变化")
    return last


def load(root, revision, hashes):
    if not BATCH.fullmatch(revision):
        raise ValueError("静态定稿版本无效")
    saved = root / revision
    receipt = json.loads(checked(saved, "receipt.json").read_text())
    journal = checked(saved, "review.json")
    path = checked(saved, "static.glb")
    if (receipt["batch"] != revision or flow.digest(journal) != receipt["review"]
            or flow.digest(path) != receipt["model"]):
        raise ValueError("静态定稿或验收记录已变化")
    report = json.loads(journal.read_text())
    validate(report, hashes)
    if report["sha256"] != receipt["model"]:
        raise ValueError("定稿与审核模型不一致")
    return path, dict(report, revision=revision)


def publish(base, hashes, batch, expected):
    """Save the exact approved bytes. A later review may replace static-latest.json."""
    if not BATCH.fullmatch(batch):
        raise ValueError("静态验收批次无效")
    source = base / batch
    state = json.loads(checked(source, "status.json").read_text())
    journal = checked(source, "review.json")
    report = json.loads(journal.read_text())
    last = validate(report, hashes)
    n = state["round"]
    row = state["history"][-1]
    limit = review.round_limit(report.get("limit", review.LIMIT))
    if (
        state.get("limit", review.LIMIT) != limit or state["status"] != "passed" or state["batch"] != batch
        or (state["body"], state["head"]) != hashes
        or not 1 <= n <= limit or row["round"] != n or n != len(state["history"])
        or last.get("round", len(report["attempts"])) != n or row["failed"]
        or row["model"] != expected or last["sha256"] != expected
    ):
        raise ValueError("所选批次与已通过的静态验收不一致")
    bone = face_fit.bone_sheet(base / "final.png")
    if (flow.digest(bone) if bone else None) != report["bone"]:
        raise ValueError("骨相参考已变化")
    stage = f"round-{n}"
    model = checked(source, stage, "static.glb")
    if (flow.digest(model) != expected
            or flow.digest(checked(source, stage, "after", "portrait.glb")) != expected
            or flow.digest(checked(source, stage, "index.html")) != row["page"]
            or review.evidence(model.parent / "after") != last["panel_hashes"]):
        raise ValueError("静态模型、审核图或对照页已变化")
    root = folder(base, hashes)
    root.mkdir(parents=True, exist_ok=True)
    saved = root / batch
    receipt = dict(batch=batch, model=expected, review=flow.digest(journal), round=n)
    if not saved.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage_dir = Path(tmp) / batch
            stage_dir.mkdir()
            for src in (model, journal):
                shutil.copyfile(src, stage_dir / src.name)
            prompt_archive.save(stage_dir / "receipt.json", receipt)
            load(Path(tmp), batch, hashes)
            stage_dir.rename(saved)
    if json.loads(checked(saved, "receipt.json").read_text()) != receipt:
        raise ValueError("该批次已有不同的定稿，保留原文件")
    return load(root, batch, hashes)
