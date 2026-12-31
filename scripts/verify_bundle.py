"""Verify the macOS bundle in an empty home with no development tools on PATH."""

import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

target = Path(os.environ.get("CARGO_TARGET_DIR", "src-tauri/target"))
app = (Path(sys.argv[1]) if len(sys.argv) > 1 else target / "release/bundle/macos/Galatea Studio.app").resolve()
runtime = app / "Contents/Resources/runtime"
bin_dir = runtime / "bin"


def run(command, *, env, cwd, requests):
    payload = "".join(json.dumps(item) + "\n" for item in requests)
    result = subprocess.run(command, env=env, cwd=cwd, text=True, input=payload,
                            stdout=subprocess.PIPE, check=True, timeout=45)
    return [json.loads(line) for line in result.stdout.splitlines()]


async def verify_acp(env, cwd):
    # ACP closes immediately on EOF. Keep stdin open until initialization completes.
    child = await asyncio.create_subprocess_exec(
        bin_dir / "node", bin_dir / "codex-acp.mjs", env=env, cwd=cwd,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
    )
    try:
        request = {"id": 1, "jsonrpc": "2.0", "method": "initialize",
                   "params": {"protocolVersion": 1, "clientCapabilities": {}}}
        child.stdin.write((json.dumps(request) + "\n").encode())
        while line := await asyncio.wait_for(child.stdout.readline(), timeout=20):
            reply = json.loads(line)
            if reply.get("id") == 1:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                assert reply["result"]["agentCapabilities"]["promptCapabilities"]["image"]
                return
        raise RuntimeError("ACP exited before initialization")
    finally:
        child.stdin.close()
        try:
            await asyncio.wait_for(child.wait(), timeout=5)
        except asyncio.TimeoutError:
            child.kill()
            await child.wait()


def verify():
    subprocess.run(["codesign", "--verify", "--deep", "--strict", app], check=True)
    for path in runtime.rglob("*"):
        if path.is_symlink() or path == runtime / "runs" or path.name in (
            "auth.json", "user_styles.json", "run.json", "agent_settings.json", "agent_providers.json", ".env", ".venv",
        ):
            raise RuntimeError(f"Unexpected bundle content: {path}")
    with tempfile.TemporaryDirectory(prefix="Galatea test ") as tmp:
        data = Path(tmp)
        (data / ".codex").mkdir()
        env = {
            "HOME": tmp, "CODEX_HOME": str(data / ".codex"), "GALATEA_DATA_DIR": tmp,
            "CODEX_PATH": str(bin_dir / "codex"), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        }
        worker = [bin_dir / "python3.12", "-EsBu", "-X", "utf8", runtime / "desktop.py"]
        replies = run(worker, env=env, cwd=data, requests=[
            {"action": "config"},
            {"action": "list"},
            {"action": "knowledge"},
            {"action": "export", "data": {"key": "sample/body/2", "title": "预览"}},
            {"action": "save_style", "data": {
                "label": "独立测试", "base": "kr_semireal", "family": "semireal",
                "render": "柔光", "face": "五官", "body": "体型",
            }},
        ])
        config, runs, library, export, style = [reply["result"] for reply in replies]
        assert len(library["atlas"]) == 8
        assert len({lesson["subject"] for lesson in library["lessons"]}) == 8
        assert any("动作审核 · 膝窝" in lesson["nodes"] for lesson in library["lessons"])
        assert not config["ready"] and "body" in config["pipelines"] and runs == []
        assert {r["role"] for r in config["agentSettings"]["roles"]} >= {
            "artist", "judge", "planner", "blind", "diversity", "sculptor", "repair"
        }
        builtin, *local = config["agentSettings"]["providers"]
        assert builtin["id"] == "codex" and builtin["builtin"]
        assert all(p["discovered"] and "command" not in p for p in local)
        keys = [f"preset/{p['id']}/{target}/{i}" for p in config["presets"]
                for target, stages in config["pipelines"].items() for i in range(len(stages))]
        images = run(worker, env=env, cwd=data, requests=[
            {"action": "image", "data": {"key": key}} for key in keys
        ])
        paths = [Path(reply["result"]) for reply in images]
        assert len(paths) == len(keys) >= 21
        assert len({sha256(path.read_bytes()).digest() for path in paths}) == len(paths)
        assert all(path.is_relative_to(runtime / "preset_art") for path in paths)
        assert (data / "Downloads" / export).read_bytes().startswith(b"\x89PNG")
        assert style["id"] in json.loads((data / "user_styles.json").read_text())
        # ACP initialization alone succeeds even when image tools can't start.
        subprocess.run([bin_dir / "codex-code-mode-host", "--listen", "grpc+stdio://"],
                       env=env, cwd=data, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       check=True, timeout=10)
        probe = subprocess.run([bin_dir / "sculta", "eval", "--strict", "--json", "--out",
                                data / "check.glb", "-"], env=env, cwd=data, check=True, text=True,
                               input="part = sphere(1)", capture_output=True, timeout=10)
        assert json.loads(probe.stdout)["parts"]["part"]["watertight"]
        assert (data / "check.glb").read_bytes().startswith(b"glTF")
        # Reconstruct, texture-bake, and 17-bone rig a bundled preset character
        # in an isolated empty HOME with no project venv, network, or saved login.
        subprocess.run([*worker[:-1],"-c","""
import asyncio, shutil, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
import blender_rig, model3d, proportion, rigging, spec as specmod

sp = specmod.build(
    {"style": "figure_25d", "age": 30, "head_count": "9"},
    "霜岚，30岁成熟冷静御姐，修长鹅蛋脸，高鼻梁，凤眼，九头身流线体态。",
    seed=3003,
)
work = Path.cwd() / "bundle_check"
(work / "body").mkdir(parents=True)
(work / "head").mkdir(parents=True)
meta = blender_rig.ensure_shared_rig(work / "body", sp)
assert (work / "body/rig3d/rig_base.glb").is_file()
assert proportion.layout_issues(proportion.measure_sheet((work / "body/rig3d/rig_body_clay.png").read_bytes())) == []
assert proportion.layout_issues(proportion.measure_sheet((work / "body/rig3d/rig_head_clay.png").read_bytes())) == []

preset = root / "preset_art" / "winter-30"
shutil.copy2(preset / "body/muscle.png", work / "body/final.png")
shutil.copy2(preset / "head/finish.png", work / "head/final.png")
out_glb = work / "head" / model3d.MODEL_NAME
audit = asyncio.run(model3d.build(
    work / "body/final.png",
    work / "head/final.png",
    out_glb,
    character_spec=sp,
    name="霜岚",
    run_ai_review=False,
))
raw = out_glb.read_bytes()
assert audit["rig"]["bones"] == 17 and len(audit["rig"]["tests"]) == 8
assert rigging.quad_obj(raw).count(b"\\nf ") == audit["rig"]["quads"]
opts = dict(locks="R", muscle=True, collision=True, tissue=True, cloth=True)
baked = rigging.export_pose(raw, audit["rig"], dict(angles=audit["rig"]["poses"]["抬膝"], options=opts))
assert rigging.unpack(baked)[0]["asset"]["extras"]["galateaPose"]["options"]["cloth"]

assert (root / "anatomy.sqlite3").is_file()
from anatomy_atlas import ATLAS, FILES, STUDIES, study
from hashlib import sha256
from PIL import Image
assert len(ATLAS) == 8 and "atlas/eyes@" in study(["eyes"])
assert len(FILES) == len(STUDIES) >= 24
for item in STUDIES:
    p = FILES[item["file"]]
    assert p.is_relative_to(root) and sha256(p.read_bytes()).hexdigest() == item["sha256"]
    with Image.open(p) as pic:
        pic.verify()
""",runtime],env=env,cwd=data,check=True,timeout=360)
        asyncio.run(verify_acp(env, data))
    print(f"Verified standalone macOS app: {app}")


if __name__ == "__main__":
    verify()
