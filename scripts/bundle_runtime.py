"""Stage only redistributable runtime files. Never copy the source tree or a venv."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src-tauri" / "target"
RUNTIME = ROOT / "src-tauri" / "runtime"
MODULES = ROOT / "node_modules"
PYTHON = "3.12.16"


def uv(*args):
    subprocess.run(["uv", *args], cwd=ROOT, check=True)


def main():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        sys.exit("当前打包目标为 Apple Silicon Mac，请使用 arm64 环境。")
    subprocess.run([MODULES / ".bin/esbuild", "scripts/viewer.js", "--bundle", "--minify",
                    "--target=safari16", "--outfile=ui/viewer.bundle.js"], cwd=ROOT, check=True)
    cache = TARGET / "python"
    uv("python", "install", "--no-bin", "--install-dir", cache, PYTHON)
    python = cache / f"cpython-{PYTHON}-macos-aarch64-none"
    if RUNTIME.exists():
        shutil.rmtree(RUNTIME)
    binaries = RUNTIME / "bin"
    binaries.mkdir(parents=True)
    shutil.copy2(python / "bin/python3.12", binaries / "python3.12")
    stdlib = RUNTIME / "lib/python3.12"
    shutil.copytree(
        python / "lib/python3.12", stdlib,
        ignore=shutil.ignore_patterns("site-packages", "ensurepip", "idlelib", "tkinter",
                                      "_tkinter.*", "__pycache__", "config-*-darwin"),
    )
    # uv writes the absolute installation prefix into this generated module.
    for config in stdlib.glob("_sysconfigdata_*.py"):
        source = config.read_text().replace(str(python), "@APP_RUNTIME@")
        config.write_text(source + """
import sys
build_time_vars = {
    key: value.replace("@APP_RUNTIME@", sys.base_prefix) if isinstance(value, str) else value
    for key, value in build_time_vars.items()
}
""")
    requirements = TARGET / "requirements.txt"
    uv("export", "--quiet", "--frozen", "--no-dev", "--no-emit-project", "-o", requirements)
    packages = stdlib / "site-packages"
    uv("pip", "install", "--quiet", "--python", python / "bin/python3.12",
       "--target", packages, "--link-mode", "copy", "--only-binary", ":all:",
       "--require-hashes", "-r", requirements)
    # Wheel entry points contain absolute shebangs and are not used by the worker.
    if (packages / "bin").exists():
        shutil.rmtree(packages / "bin")

    # Ship the independent CLI, not a link into the developer's HOME.
    sculta = os.environ.get("SCULTA_BIN") or shutil.which("sculta")
    if not sculta or sha256(Path(sculta).read_bytes()).hexdigest() != (
        "948c5125fcdc3b8473f246f49e9f5b563396d56e692bfddc27ec218aa2c3c556"
    ):
        sys.exit("请用 SCULTA_BIN 指定官方 sculta v0.4.7 macOS arm64 可执行文件")
    shutil.copy2(sculta, binaries / "sculta")
    shutil.copytree(ROOT / "licenses", RUNTIME / "licenses")
    shutil.copy2(MODULES / "three/LICENSE", RUNTIME / "licenses/Three-MIT.txt")
    node = MODULES / "node-bin-darwin-arm64"
    acp = MODULES / "@agentclientprotocol/codex-acp"
    codex = MODULES / "@openai/codex-darwin-arm64/vendor/aarch64-apple-darwin"
    shutil.copy2(node / "bin/node", binaries / "node")
    # Image generation launches the code mode host next to the Codex executable.
    for executable in ("codex", "codex-code-mode-host"):
        shutil.copy2(codex / "bin" / executable, binaries / executable)
    shutil.copy2(acp / "dist/index.js", binaries / "codex-acp.mjs")
    shutil.copy2(node / "LICENSE", RUNTIME / "LICENSE-node")
    shutil.copy2(acp / "LICENSE", RUNTIME / "LICENSE-ACP-Apache-2.0")
    shutil.copy2(MODULES / "@openai/codex-darwin-arm64/package.json", RUNTIME / "codex-package.json")

    subprocess.run([MODULES / ".bin/esbuild", "scripts/review_render.cjs","--bundle","--platform=node",
                    f"--outfile={RUNTIME / 'review_render.cjs'}"],cwd=ROOT,check=True)
    subprocess.run([MODULES / ".bin/esbuild", "scripts/motion_check.mjs", "--bundle", "--platform=node",
                    "--format=cjs", f"--outfile={RUNTIME / 'motion_check.cjs'}"], cwd=ROOT, check=True)
    shutil.copy2(MODULES / "pngjs/LICENSE",RUNTIME / "LICENSE-pngjs")
    subprocess.run([sys.executable, ROOT / "anatomy_store.py", RUNTIME / "anatomy.sqlite3"], check=True)
    for entry in json.loads((ROOT/"knowledge/studies.json").read_text()):
        src = ROOT/"knowledge/studies"/entry["file"]
        if src.name != entry["file"] or src.is_symlink() or sha256(src.read_bytes()).hexdigest()!=entry["sha256"]:
            raise ValueError("图例文件校验失败")
        dest = RUNTIME/"knowledge/studies"/src.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    (RUNTIME / "scripts").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "scripts/static_detail.html", RUNTIME / "scripts/static_detail.html")
    for name in ("static_reflection.py", "static_research.py", "static_kernel.py", "static_disputes.py", "static_joint.py", "static_registration.py", "static_detail.py", "static_finals.py", "static_review.py", "static_relief.py", "face_shape.py", "face_fit.py", "portrait_look.py", "identity_review.py", "node_knowledge.py", "limb_director.py","repair_diagnosis.py", "material_fit.py", "motion_vision.py", "anatomy_store.py","anatomy_atlas.py", "sculpt_agents.py", "prompt_archive.py", "anatomy_review.py","recognition.py","mesh_audit.py","mesh_repair.py","neck_join.py","biomechanics.py","rigging.py","desktop.py", "sculta_model.py", "model_flow.py", "agents.py", "artist.py", "bridge.py", "engine.py",
                 "limb_registration.py", "body_skin.py", "profile_contour.py", "region_evidence.py", "shape_contribution.py", "clay_relief.py", "clay_study.py", "orbit_patch.py", "medial_lid.py", "cranial_fit.py", "brow_relief.py", "brow_profile.py", "facial_planes.py", "draft_contact.py", "ear_relief.py", "canthus_fit.py", "lid_turn.py", "leg_sections.py", "body_face.py", "jaw_profile.py", "facial_frame.py", "lid_registration.py", "cranial_vault.py", "sheet_landmarks.py", "lid_intent.py", "drawing_plan.py", "sheet_guard.py", "sheet_arbitration.py", "chin_fit.py", "agent_settings.py", "acp_options.py", "workflow_state.py", "proportion.py", "spec.py", "styles.json", "stages.json", "presets.json", "LICENSE"):
        shutil.copy2(ROOT / name, RUNTIME / name)
    stages = json.loads((ROOT / "stages.json").read_text())
    for preset in json.loads((ROOT / "presets.json").read_text()):
        for target, steps in stages.items():
            folder = Path("preset_art") / preset["id"] / target
            (RUNTIME / folder).mkdir(parents=True)
            for step in steps:
                shutil.copy2(ROOT / folder / (step["id"] + ".png"), RUNTIME / folder)
    refs = RUNTIME / "references"
    refs.mkdir()
    shutil.copy2(ROOT / "references/Rajagopal2016.osim", refs)
    for image in (ROOT / "references").glob("*.png"):
        shutil.copy2(image, refs / image.name)


if __name__ == "__main__":
    main()
