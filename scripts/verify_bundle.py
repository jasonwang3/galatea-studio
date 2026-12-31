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
        # Reconstruct and render a real bundled reference without a project,
        # system Node, developer Sculta, network or saved login.
        subprocess.run([*worker[:-1],"-c","""
import sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
import model_flow as m
folder=root/"preset_art"/"spring-18"
guide=m.Guide(folder/"body/muscle.png",folder/"head/finish.png","female")
fit={}
for _ in range(m.MAX_REPAIRS+1):
    path,source,report=m.sculpt(Path.cwd(),fit,guide)
    if not m.clay_defects(report["clay"]):
        break
    fit=m.repair_clay(fit,report["clay"])
assert not m.clay_defects(report["clay"])
assert not m.check_geometry(path,report)["detached"]
import rigging
raw,rig=rigging.bind_best(path.read_bytes())
assert len(rig["motion"]["after"])==8 and rig["motion"]["after"]["半蹲"]["drift"]<.001
opts=dict(locks="R",muscle=True,collision=True,tissue=True,cloth=True)
baked=rigging.export_pose(raw,rig,dict(angles=rig["poses"]["抬膝"],options=opts))
assert rigging.unpack(baked)[0]["asset"]["extras"]["galateaPose"]["options"]["cloth"]
track,stats=rigging.action_track(raw,rig,"半蹲",Path.cwd())
assert stats["last"]==90 and stats["footMM"]<1 and stats["crossings"]==0
assert stats["self"]==0 and len(stats["regions"])==14 and stats["clothing"]["maxCrossings"]==0 and stats["flags"]==0 and all(v["pass"] for v in stats["regions"].values())
assert stats["ccd"]=={"intervals":90,"failures":[]}
assert stats["study"]["engine"]=="OpenSim" and stats["material"]["pass"]
import motion_vision
import material_fit
reference = material_fit.profile(Path.cwd())
assert reference["laws"]["bflh"]["kPa"] == 796.25 and not reference["custom"]
plate = rigging._motion_worker(raw, {"plateDir": str(Path.cwd())}, export=True, track=track)
assert stats["limb"]["pass"] and len(stats["limb"]["L"]["groups"]) == 9
assert stats["upper"]["pass"] and len(stats["upper"]["R"]["groups"]) == 5
assert len(stats["upper"]["traces"]) == 18 and stats["upper"]["back"]["L"]["bias95"] > 0
assert len(plate["regions"]) == 18 and plate["regions"] == list(motion_vision.TITLES) and all(Path(k+".png").stat().st_size > 10000 for k in plate["regions"])
assert stats["study"]["calibration"]["estimatedKg"]>0 and stats["drape"]["free"]>1000
assert stats["shells"]["Shorts"]["vertices"]>10000
assert len(stats["regions"]["hem"]["values"])==2
assert stats["lagMM"]>.01 and stats["foldMM"]>.01
frame=rigging.export_frame(raw,rig,Path.cwd(),"半蹲",40)
assert {n.get("name") for n in rigging.unpack(frame)[0]["nodes"]} >= {"PatellaL","PatellaR"}
assert rigging.unpack(frame)[0]["asset"]["extras"]["galateaPose"]["index"]==40
assert rig["bones"]==17 and len(rig["tests"])==8
assert rigging.quad_obj(raw).count(b"\\nf ")==rig["quads"]
panels,crossings=m.render(path)
assert len(crossings)==30 and {"Shorts","Torso"} <= crossings.keys() and len(panels)==8 and not sum(crossings.values())
assert all(p.stat().st_size>10000 for p in panels)
assert (root/"anatomy.sqlite3").is_file() and "atlas/eyes@" in m.study(["eyes"])
from anatomy_atlas import FILES,STUDIES
from hashlib import sha256
from PIL import Image
assert len(FILES)==len(STUDIES)>=24
for study in STUDIES:
    p=FILES[study["file"]]
    assert p.is_relative_to(root) and sha256(p.read_bytes()).hexdigest()==study["sha256"]
    with Image.open(p) as pic: pic.verify()
assert len(m.ATLAS)==8 and set(m.BOUNDS)==set(m.sculpt_agents.CONTROL_MAP)
assert all(p.is_file() for p in m.sculpt_agents.reference("jp_anime")[1])
""",runtime],env=env,cwd=data,check=True,timeout=360)
        asyncio.run(verify_acp(env, data))
    print(f"Verified standalone macOS app: {app}")


if __name__ == "__main__":
    verify()
