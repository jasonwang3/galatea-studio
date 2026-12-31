"""3D-First parametric anime character base mesh & Blender 5.3 orthographic clay renderer.

Generates ONE unified, watertight, fused 3D human mesh directly from the structured character spec
(zero 2D image recognition required), renders pixel-aligned orthographic 3-view white clay sheets
for both `body` (1536x1024) and `head` (1536x768) in headless Blender 5.3, and saves `rig_base.glb`
+ exact orthographic projection metadata for downstream AI style texturing & 17-bone rigged GLB export.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import mesh_repair
import recognition
import sculta_model as sm
import spec as specmod

ROOT = Path(__file__).resolve().parent
RENDER_SCRIPT = ROOT / "scripts" / "blender_render_clay.py"
LEGACY_BUILD_SCRIPT = ROOT / "scripts" / "blender_build.py"

BODY_CANVAS = (1536, 1024)
HEAD_CANVAS = (1536, 768)
BG_RGB = (226, 228, 227)  # #E2E4E3

curve = recognition.curve
limit = recognition.limit


def find_blender() -> Path | None:
    """Locate Blender 4.2+/5.x executable reliably even inside Tauri's minimal PATH."""
    candidates = [
        os.getenv("GALATEA_BLENDER_PATH", "").strip(),
        shutil.which("blender") or "",
        "/opt/homebrew/bin/blender",
        "/usr/local/bin/blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        str(Path.home() / "Applications/Blender.app/Contents/MacOS/Blender"),
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c)
    return None


def blender_ready() -> dict:
    b = find_blender()
    sc = None
    try:
        sc = str(sm.sculta())
    except ValueError:
        pass
    return {
        "blender": str(b) if b else "",
        "sculta": sc or "",
        "ready": bool(sc),
    }


class ParametricGuide:
    """Pure 3D-first parametric character guide driven directly by `spec` (zero 2D image input)."""

    orbit_x = recognition.Guide.orbit_x
    face_scales = recognition.Guide.face_scales
    facial_depth = recognition.Guide.facial_depth
    deformation = recognition.Guide.deformation

    def register_profile(self, sections, fit):
        return

    def __init__(self, character_spec: dict):
        prof = specmod.profile(character_spec)
        traits = character_spec.get("traits") or {}
        self.gender = character_spec.get("gender", "female")
        male = self.gender == "male"
        self.toon = character_spec["style"].get("family") == "toon"
        self.static_detail = False
        self.lashes = {}
        self.lash_support = None
        self.bone = {}

        # 1. Cranial scale & face shape (Sculta rig crown->chin is ~112/128 of `hh`)
        self.hh = limit(945.0 * prof["bare_head_frac"] * 1.15, 118.0, 152.0)
        face_cfg = {
            "round":   (1.05, 1.00, 1.06, 1.10, -2.0),
            "oval":    (1.00, 1.00, 0.96, 1.00, -3.2),
            "heart":   (1.03, 0.99, 0.85, 1.06, -4.4),
            "melon":   (0.97, 0.98, 0.83, 0.96, -4.0),
            "long":    (0.94, 1.01, 0.87, 0.92, -2.2),
            "defined": (1.00, 1.02, 1.05, 0.96, -1.5),
        }
        fw, fd, jaw_k, ob_k, chin_p = face_cfg.get(traits.get("face_shape", "oval"), face_cfg["oval"])
        head_scale = self.hh / 128.0
        self.hx = head_scale * fw * (1.03 if male else 1.0)
        self.hz = head_scale * fd * (1.04 if male else 1.0)
        self.jaw = jaw_k * (1.05 if male else 1.0)
        self.oblique = ob_k

        # 2. Orbital opening & canthal tilt (`eye_x` kept inside temporal skull wall)
        eye_cfg = {
            "round":   (7.9,  0.20, 0.396, 0.545, 0.150, 0.146),
            "almond":  (6.6, -0.55, 0.388, 0.535, 0.140, 0.125),
            "tareme":  (7.3,  1.80, 0.396, 0.545, 0.146, 0.136),
            "tsurime": (6.3, -2.10, 0.386, 0.530, 0.142, 0.118),
            "phoenix": (5.3, -1.95, 0.382, 0.525, 0.138, 0.100),
            "hooded":  (5.5, -0.40, 0.384, 0.525, 0.136, 0.102),
        }
        eo, et, ex, ey, iw, ih = eye_cfg.get(traits.get("eye_shape", "almond"), eye_cfg["almond"])
        self.eye_open = eo
        self.eye_tilt = et
        self.eye_x = ex
        self.eye_spread = 0.18 if self.toon else 0.08
        self.profile_iris = 0.21

        # 3. Nose & lips
        nose_cfg = {
            "dot":      (506, 4.6),
            "button":   (500, 6.2),
            "straight": (512, 8.0),
            "high":     (514, 9.6),
        }
        self.nose_height, self.nose_projection = nose_cfg.get(traits.get("nose", "button"), (506, 6.5))
        lip_cfg = {
            "cherry": (1.2, 0.095, 0.842),
            "mlip":   (1.5, 0.114, 0.845),
            "pouty":  (2.3, 0.108, 0.846),
            "thin":   (0.2, 0.116, 0.848),
            "wide":   (1.1, 0.135, 0.845),
        }
        mp, lw, ly = lip_cfg.get(traits.get("lips", "mlip"), (1.2, 0.114, 0.845))
        self.mouth_projection = mp
        self.chin_projection = chin_p
        self.portrait = {
            "spacing": ex * 0.93,
            "eye_y": ey,
            "iris_w": iw,
            "iris_h": ih,
            "lip_w": lw,
            "lip_y": ly,
        }

        self.ear_top = 87
        self.ear_height = 30
        self.ear_flare = 0.05

        # 4. Body silhouette (`body_type` + `gender`)
        if male:
            b_cfg = {
                "slender":  (1.06, 0.88, 0.84, 0.85, 0.88, 0.88, 0.88),
                "balanced": (1.14, 0.92, 0.88, 0.91, 0.94, 0.95, 0.94),
                "athletic": (1.22, 0.90, 0.91, 0.98, 1.00, 1.04, 1.02),
            }
        else:
            b_cfg = {
                "slender":  (0.88, 0.80, 0.84, 0.84, 0.88, 0.82, 0.84),
                "balanced": (0.94, 0.82, 0.93, 0.96, 0.97, 0.90, 0.92),
                "curvy":    (0.95, 0.77, 1.01, 1.10, 1.10, 0.93, 0.96),
                "athletic": (1.01, 0.84, 0.95, 0.98, 1.02, 1.00, 1.00),
            }
        bkey = traits.get("body_type", "balanced")
        sh, wa, hi, cd, gd, lt, ld = b_cfg.get(bkey, b_cfg["balanced"])
        self.shoulders = sh
        self.waist = wa
        self.hips = hi
        self.trunk = curve([
            (107, self.hx), (150, self.hx), (199, sh),
            (241, sh * (0.96 if not male else 1.02)),
            (323, wa), (389, hi * 0.97), (430, hi), (490, hi),
        ])
        self.arm = curve([(182, sh), (224, lt), (280, lt * 0.96), (340, lt * 0.92), (392, lt * 0.90), (418, lt * 0.90)])
        belly = 0.84 if bkey in ("slender", "athletic") else 0.89
        self.depth = curve([
            (107, self.hz), (155, self.hz), (230, cd),
            (274, cd * 0.45 + belly * 0.55), (320, belly),
            (396, gd), (424, gd), (475, ld),
        ])

        leg_pts = [
            (487, 42, 1.00), (526, 36, 0.98), (558, 31, 0.96), (596, 27, 0.94),
            (636, 24, 0.90), (680, 24, 0.88), (715, 29, 0.84), (745, 29, 0.83),
            (800, 21, 0.82), (843, 15, 0.82), (880, 13, 0.84), (914, 14, 0.88),
        ]
        self.outer = curve([(y, half * lt * tg * 2.0 * hi ** 0.35 + 5.5) for y, half, tg in leg_pts])
        self.thick = curve([(y, lt * tg) for y, _, tg in leg_pts])
        self.leg_depth = curve([(y, ld * (0.90 if y >= 680 else 1.0)) for y in (510, 560, 620, 680, 735, 800, 872)])
        s_pelvis = -4.8 if bkey == "curvy" else -2.2
        self.spine = curve([(320, 0), (360, 0), (396, s_pelvis), (425, s_pelvis * 1.1), (475, -1.8), (510, -1.8), (595, -0.8), (720, 0.0), (868, 0.0)])
        self.arm_length = 1.0
        self.straps = False
        self.hem_lift = 14
        self.thigh_opening = 176.0 * hi
        self.skin = (238, 218, 208)
        self.cloth = (205, 206, 208)
        self.summary = {"straps": self.straps}


def fit_for_spec(character_spec: dict) -> dict:
    traits = character_spec.get("traits") or {}
    return {
        "globe": 0.78,
        "eye_plane": 1.10,
        "eye_width": 0.88,
        "lips": 1.15 if traits.get("lips") in ("pouty", "cherry") else (0.72 if traits.get("lips") == "thin" else 1.0),
        "lip_width": 0.84 if traits.get("lips") == "cherry" else (1.16 if traits.get("lips") == "wide" else 1.0),
        "brow": 1.15 if traits.get("brow") in ("sword", "raised") else 0.92,
        "nose": 0.72 if traits.get("nose") == "dot" else (1.18 if traits.get("nose") == "high" else 1.0),
    }


def _pack_glb(doc: dict, data: bytearray) -> bytes:
    doc["buffers"][0]["byteLength"] = len(data)
    jb = json.dumps(doc, separators=(",", ":")).encode()
    jb += b" " * (-len(jb) % 4)
    total = 12 + 8 + len(jb) + 8 + len(data)
    return b"".join([
        struct.pack("<4sII", b"glTF", 2, total),
        struct.pack("<I4s", len(jb), b"JSON"),
        jb,
        struct.pack("<I4s", len(data), b"BIN\x00"),
        bytes(data),
    ])


def build_fused_base_glb(character_spec: dict) -> tuple[bytes, dict, float]:
    """Generate the watertight Manifold-fused 3D base GLB directly from `character_spec`."""
    guide = ParametricGuide(character_spec)
    fit = fit_for_spec(character_spec)
    src = sm.scene(fit, guide)
    with tempfile.TemporaryDirectory(prefix="galatea-sculta-") as tmp:
        raw_glb = Path(tmp) / "raw.glb"
        proc = subprocess.run(
            [str(sm.sculta()), "eval", "--strict", "--no-fs", "--unit", "mm", "--scene", "--out", str(raw_glb), "--json", "-"],
            input=src,
            text=True,
            capture_output=True,
            timeout=45,
            check=False,
        )
        if proc.returncode != 0 or not raw_glb.is_file():
            raise RuntimeError("3D 参数化网格生成失败：" + (proc.stderr or proc.stdout)[:300])
        report = json.loads(proc.stdout)
        raw_bytes = raw_glb.read_bytes()

    size = struct.unpack_from("<I", raw_bytes, 12)[0]
    doc = json.loads(raw_bytes[20 : 20 + size])
    data = bytearray(raw_bytes[28 + size :])

    def add_buffer(blob, target=None):
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": len(blob)}
        if target:
            view["target"] = target
        doc["bufferViews"].append(view)
        data.extend(blob)
        data.extend(bytes(-len(data) % 4))
        return len(doc["bufferViews"]) - 1

    topology = mesh_repair.rebuild(doc, data, add_buffer, fit, False, False, False)
    for mesh in doc["meshes"]:
        if mesh["name"].startswith("Leg_"):
            for prim in mesh["primitives"]:
                attrs = prim["attributes"]
                pos = doc["accessors"][attrs["POSITION"]]
                view = doc["bufferViews"][pos["bufferView"]]
                start = view.get("byteOffset", 0) + pos.get("byteOffset", 0)
                sm.lift_arch(doc, data, attrs, pos, start, view.get("byteStride", 12), fit, guide)
    report["topology"] = topology
    # Neck cut height in meters (just above clavicles so head sheet ends in a clean neck column)
    neck_rig_y = 19.0 + guide.hh + 36.0
    z_neck_cut = round((964.0 - neck_rig_y) * sm.MM / 1000.0, 4)
    return _pack_glb(doc, data), report, z_neck_cut


def _software_render_fallback(glb_bytes: bytes, z_neck_cut: float, out_dir: Path) -> dict:
    """Fast vectorized NumPy Lambertian orthographic Z-buffer fallback when Blender CLI is unavailable."""
    import rigging

    doc, buf = rigging.unpack(glb_bytes)
    parts = []
    z_max, z_min = -1e9, 1e9
    for mesh in doc["meshes"]:
        mname = mesh["name"]
        for prim in mesh["primitives"]:
            v = rigging.read(doc, buf, prim["attributes"]["POSITION"]).astype(np.float32)
            n = rigging.read(doc, buf, prim["attributes"]["NORMAL"]).astype(np.float32)
            f = rigging.read(doc, buf, prim["indices"]).reshape(-1, 3)
            z_max = max(z_max, float(v[:, 1].max()))
            z_min = min(z_min, float(v[:, 1].min()))
            parts.append((mname, v, n, f))

    def render_sheet(canvas_wh, y_top, y_bot, pad_frac, head_only: bool):
        tw, th = canvas_wh
        pw = tw // 3
        span = y_top - y_bot
        ortho_h = span / (1.0 - 2.0 * pad_frac)
        y_mid = 0.5 * (y_top + y_bot)
        ppm = th / ortho_h
        sheet = np.full((th, tw, 3), BG_RGB, dtype=np.uint8)
        light_dir = np.array([-0.42, 0.45, 0.79], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        for idx, yaw_deg in enumerate((0.0, 40.0, 90.0)):
            rad = math.radians(yaw_deg)
            cy, sy = math.cos(rad), math.sin(rad)
            zbuf = np.full((th, pw), -1e9, dtype=np.float32)
            panel = np.full((th, pw, 3), BG_RGB, dtype=np.uint8)
            for mname, v, n, f in parts:
                if head_only and mname in ("Bandeau", "Shorts") or (head_only and mname.startswith(("Leg_", "Toe_"))):
                    continue
                # Rotate around Y axis by -yaw_deg so character turns toward image-right (+X)
                vx = v[:, 0] * cy + v[:, 2] * sy
                vy = v[:, 1]
                vz = -v[:, 0] * sy + v[:, 2] * cy
                nx = n[:, 0] * cy + n[:, 2] * sy
                ny = n[:, 1]
                nz = -n[:, 0] * sy + n[:, 2] * cy
                if head_only and mname == "Torso":
                    keep = (vy[f[:, 0]] >= y_bot) & (vy[f[:, 1]] >= y_bot) & (vy[f[:, 2]] >= y_bot)
                    faces = f[keep]
                else:
                    faces = f
                if not len(faces):
                    continue
                # Centroid splatting + vertex sampling for fast clean preview fallback
                pts_x = np.concatenate([vx[faces[:, 0]], vx[faces[:, 1]], vx[faces[:, 2]], vx[faces].mean(1)])
                pts_y = np.concatenate([vy[faces[:, 0]], vy[faces[:, 1]], vy[faces[:, 2]], vy[faces].mean(1)])
                pts_z = np.concatenate([vz[faces[:, 0]], vz[faces[:, 1]], vz[faces[:, 2]], vz[faces].mean(1)])
                p_nx = np.concatenate([nx[faces[:, 0]], nx[faces[:, 1]], nx[faces[:, 2]], nx[faces].mean(1)])
                p_ny = np.concatenate([ny[faces[:, 0]], ny[faces[:, 1]], ny[faces[:, 2]], ny[faces].mean(1)])
                p_nz = np.concatenate([nz[faces[:, 0]], nz[faces[:, 1]], nz[faces[:, 2]], nz[faces].mean(1)])

                sx = np.rint(pw * 0.5 + pts_x * ppm).astype(np.int32)
                sy_px = np.rint(th * 0.5 - (pts_y - y_mid) * ppm).astype(np.int32)
                valid = (sx >= 0) & (sx < pw) & (sy_px >= 0) & (sy_px < th)
                sx, sy_px, pts_z = sx[valid], sy_px[valid], pts_z[valid]
                ndotl = np.clip(p_nx[valid] * light_dir[0] + p_ny[valid] * light_dir[1] + p_nz[valid] * light_dir[2], 0.0, 1.0)
                base_col = 186.0 if mname in ("Bandeau", "Shorts") else (238.0 if mname.startswith("Eye_") else 218.0)
                shade = np.clip(base_col * (0.72 + 0.30 * ndotl), 0, 250).astype(np.uint8)
                order = np.argsort(pts_z)
                panel[sy_px[order], sx[order]] = np.stack([shade[order]] * 3, axis=-1)
            sheet[:, idx * pw : (idx + 1) * pw] = panel

        return Image.fromarray(sheet), {
            "canvas": [tw, th],
            "panel_w": pw,
            "z_top": round(y_top, 5),
            "z_bot": round(y_bot, 5),
            "z_mid": round(y_mid, 5),
            "ortho_h": round(ortho_h, 5),
            "px_per_m": round(ppm, 4),
            "top_px": round((0.5 * ortho_h - (y_top - y_mid)) * ppm),
            "bottom_px": round((0.5 * ortho_h - (y_bot - y_mid)) * ppm),
            "centers_x": [pw // 2, pw + pw // 2, 2 * pw + pw // 2],
        }

    b_im, b_cam = render_sheet(BODY_CANVAS, z_max, z_min, 0.048, head_only=False)
    h_im, h_cam = render_sheet(HEAD_CANVAS, z_max, z_neck_cut, 0.075, head_only=True)
    b_im.save(out_dir / "rig_body_clay.png", format="PNG", optimize=True)
    h_im.save(out_dir / "rig_head_clay.png", format="PNG", optimize=True)
    return {"z_max": z_max, "z_min": z_min, "z_neck_cut": z_neck_cut, "body": b_cam, "head": h_cam}


def spec_fingerprint(character_spec: dict) -> dict:
    return {
        "gender": character_spec.get("gender"),
        "age": character_spec.get("age"),
        "head_count": character_spec.get("head_count"),
        "family": character_spec.get("style", {}).get("family"),
        "traits": character_spec.get("traits"),
    }


def build_rig_assets(character_spec: dict, out_dir: Path) -> dict:
    """Build unified 3D manifold mesh (`rig_base.glb`) + Blender 5.3 orthographic clay sheets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "rig_meta.json"
    body_png = out_dir / "rig_body_clay.png"
    head_png = out_dir / "rig_head_clay.png"
    glb_path = out_dir / "rig_base.glb"
    fp = spec_fingerprint(character_spec)

    if meta_path.is_file() and body_png.is_file() and head_png.is_file() and glb_path.is_file():
        cached = json.loads(meta_path.read_text())
        if cached.get("fingerprint") == fp:
            return cached

    glb_bytes, sculta_report, z_neck_cut = build_fused_base_glb(character_spec)
    glb_path.write_bytes(glb_bytes)

    blender = find_blender()
    if blender is not None:
        with tempfile.TemporaryDirectory(prefix="galatea-blender-") as tmp:
            tmp_p = Path(tmp)
            cfg_p = tmp_p / "job.json"
            out_m = tmp_p / "cam_meta.json"
            cfg_p.write_text(json.dumps({
                "glb_path": str(glb_path),
                "tmp_dir": str(tmp_p),
                "out_meta": str(out_m),
                "z_neck_cut": z_neck_cut,
                "body_canvas": list(BODY_CANVAS),
                "head_canvas": list(HEAD_CANVAS),
                "bg_rgb": list(BG_RGB),
            }))
            proc = subprocess.run(
                [str(blender), "-b", "--factory-startup", "-P", str(RENDER_SCRIPT), "--", str(cfg_p)],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            if proc.returncode != 0 or not out_m.is_file():
                tail = (proc.stderr or proc.stdout)[-800:]
                raise RuntimeError(f"Blender 正交白模渲染失败：{tail}")
            cam_info = json.loads(out_m.read_text())
            for key, dest in (("body", body_png), ("head", head_png)):
                c = cam_info[key]
                tw, th = c["canvas"]
                pw = c["panel_w"]
                sheet = Image.new("RGB", (tw, th))
                for idx, fpath in enumerate(c.pop("files")):
                    with Image.open(fpath) as pim:
                        sheet.paste(pim.convert("RGB"), (idx * pw, 0))
                sheet.save(dest, format="PNG", optimize=True)
        renderer_used = "blender"
    else:
        cam_info = _software_render_fallback(glb_bytes, z_neck_cut, out_dir)
        renderer_used = "software"

    meta = {
        "version": 2,
        "renderer": renderer_used,
        "fingerprint": fp,
        "z_max": cam_info["z_max"],
        "z_min": cam_info["z_min"],
        "z_neck_cut": cam_info["z_neck_cut"],
        "cameras": {"body": cam_info["body"], "head": cam_info["head"]},
        "topology": sculta_report.get("topology", {}),
        "parts_count": len(sculta_report.get("parts", {})),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    if LEGACY_BUILD_SCRIPT.is_file():
        LEGACY_BUILD_SCRIPT.unlink(missing_ok=True)
    return meta


def ensure_shared_rig(run_dir: Path, character_spec: dict, source_body_dir: Path | None = None) -> dict:
    """Ensure `run_dir/rig3d` contains the unified 3D mesh & clay renders (sharing paired body's rig)."""
    rig_dir = run_dir / "rig3d"
    if source_body_dir and (source_body_dir / "rig3d" / "rig_meta.json").is_file():
        src = source_body_dir / "rig3d"
        if rig_dir.resolve() != src.resolve():
            rig_dir.mkdir(parents=True, exist_ok=True)
            for name in ("rig_meta.json", "rig_body_clay.png", "rig_head_clay.png", "rig_base.glb"):
                if (src / name).is_file():
                    shutil.copyfile(src / name, rig_dir / name)
        return json.loads((rig_dir / "rig_meta.json").read_text())
    return build_rig_assets(character_spec, rig_dir)


def clay_sheet_bytes(run_dir: Path, character_spec: dict, target: str, source_body_dir: Path | None = None) -> bytes:
    """Return the deterministic 3-view orthographic clay PNG bytes for `body` or `head`."""
    ensure_shared_rig(run_dir, character_spec, source_body_dir=source_body_dir)
    fname = "rig_body_clay.png" if target == "body" else "rig_head_clay.png"
    return (run_dir / "rig3d" / fname).read_bytes()
