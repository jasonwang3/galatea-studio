"""Headless Blender 5.3 orthographic 3-view studio clay renderer for fused parametric GLB meshes.

Invoked via:
    blender -b --factory-startup -P scripts/blender_render_clay.py -- /path/to/job.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def make_material(name: str, rgb_linear: tuple[float, float, float], roughness: float):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb_linear, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22
    return mat


def setup_scene(bg_rgb: list[int]):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 32

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    lin_bg = [srgb_to_linear(c / 255.0) for c in bg_rgb]
    world.node_tree.nodes["Background"].inputs[0].default_value = (*lin_bg, 1.0)

    rig = bpy.data.objects.new("CameraRig", None)
    bpy.context.collection.objects.link(rig)

    cam_d = bpy.data.cameras.new("OrthoCam")
    cam_d.type = "ORTHO"
    cam_d.clip_start = 0.05
    cam_d.clip_end = 20.0
    cam = bpy.data.objects.new("OrthoCam", cam_d)
    bpy.context.collection.objects.link(cam)
    cam.location = (0.0, -4.0, 0.0)
    cam.rotation_euler = Euler((math.pi / 2.0, 0.0, 0.0), "XYZ")
    cam.parent = rig
    scene.camera = cam

    for nm, rot, eng, col in [
        ("Key",  (math.radians(54),  0.0, math.radians(-32)), 1.32, (1.00, 0.985, 0.965)),
        ("Fill", (math.radians(78),  0.0, math.radians(46)),  0.64, (0.93, 0.965, 1.00)),
        ("Lift", (math.radians(122), 0.0, 0.0),               0.35, (0.98, 0.975, 0.96)),
    ]:
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = eng
        ld.color = col
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.rotation_euler = Euler(rot, "XYZ")
        lo.parent = rig

    return scene, rig, cam_d


def trim_neck_bust_for_head(torso_obj, z_cut: float):
    """Trim Torso cleanly horizontally at base of neck (`z_cut`) for head turnaround framing."""
    bpy.context.view_layer.objects.active = torso_obj
    bm = bmesh.new()
    bm.from_mesh(torso_obj.data)
    bmesh.ops.bisect_plane(
        bm,
        geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
        plane_co=(0.0, 0.0, z_cut),
        plane_no=(0.0, 0.0, 1.0),
        clear_inner=True,
        clear_outer=False,
    )
    # Fill flat base cap cleanly
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    if boundary_edges:
        bmesh.ops.contextual_create(bm, geom=boundary_edges)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(torso_obj.data)
    bm.free()
    torso_obj.data.update()


def main():
    argv = sys.argv
    cfg = json.loads(Path(argv[argv.index("--") + 1]).read_text())
    glb_path = cfg["glb_path"]
    tmp_dir = Path(cfg["tmp_dir"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    mat_skin = make_material("ClaySkin", (0.575, 0.562, 0.548), roughness=0.74)
    mat_eye = make_material("ClayEye", (0.685, 0.680, 0.675), roughness=0.46)
    mat_cloth = make_material("ClayCloth", (0.445, 0.452, 0.466), roughness=0.86)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    z_max = -1e9
    z_min = 1e9
    for o in meshes:
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.shade_smooth()
        o.data.materials.clear()
        if o.name in ("Bandeau", "Shorts", "Hem_L", "Hem_R"):
            o.data.materials.append(mat_cloth)
        elif o.name.startswith("Eye_"):
            o.data.materials.append(mat_eye)
        else:
            o.data.materials.append(mat_skin)
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            z_max = max(z_max, wc.z)
            z_min = min(z_min, wc.z)

    scene, rig, cam_d = setup_scene(cfg["bg_rgb"])

    # 1. Render Full-Body 3-view panels (1536x1024 -> 3 x 512x1024)
    bw, bh = cfg["body_canvas"]
    bpw = bw // 3
    b_span = z_max - z_min
    b_ortho_h = b_span / (1.0 - 2.0 * 0.048)
    b_mid = 0.5 * (z_max + z_min)
    cam_d.ortho_scale = b_ortho_h
    scene.render.resolution_x = bpw
    scene.render.resolution_y = bh
    scene.render.resolution_percentage = 100

    body_files = []
    for tag, yaw in [("b0", 0.0), ("b40", -40.0), ("b90", -90.0)]:
        rig.location = (0.0, 0.0, b_mid)
        rig.rotation_euler = Euler((0.0, 0.0, math.radians(yaw)), "XYZ")
        fp = tmp_dir / f"{tag}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        body_files.append(str(fp))

    # 2. Render Head Close-Up 3-view panels (1536x768 -> 3 x 512x768)
    z_neck_cut = cfg["z_neck_cut"]
    for o in meshes:
        if o.name == "Torso":
            trim_neck_bust_for_head(o, z_neck_cut)
        elif not o.name.startswith(("Face", "Eye_", "Ear_")):
            o.hide_render = True

    hw, hh = cfg["head_canvas"]
    hpw = hw // 3
    h_span = z_max - z_neck_cut
    h_ortho_h = h_span / (1.0 - 2.0 * 0.075)
    h_mid = 0.5 * (z_max + z_neck_cut)
    cam_d.ortho_scale = h_ortho_h if hh >= hpw else h_ortho_h * (hpw / hh)
    scene.render.resolution_x = hpw
    scene.render.resolution_y = hh

    head_files = []
    for tag, yaw in [("h0", 0.0), ("h40", -40.0), ("h90", -90.0)]:
        rig.location = (0.0, 0.0, h_mid)
        rig.rotation_euler = Euler((0.0, 0.0, math.radians(yaw)), "XYZ")
        fp = tmp_dir / f"{tag}.png"
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        head_files.append(str(fp))

    b_ppm = bh / b_ortho_h
    h_ppm = hh / h_ortho_h
    out_meta = {
        "z_max": round(z_max, 5),
        "z_min": round(z_min, 5),
        "z_neck_cut": round(z_neck_cut, 5),
        "body": {
            "canvas": [bw, bh],
            "panel_w": bpw,
            "files": body_files,
            "z_top": round(z_max, 5),
            "z_bot": round(z_min, 5),
            "z_mid": round(b_mid, 5),
            "ortho_h": round(b_ortho_h, 5),
            "px_per_m": round(b_ppm, 4),
            "top_px": round((0.5 * b_ortho_h - (z_max - b_mid)) * b_ppm),
            "bottom_px": round((0.5 * b_ortho_h - (z_min - b_mid)) * b_ppm),
            "centers_x": [bpw // 2, bpw + bpw // 2, 2 * bpw + bpw // 2],
        },
        "head": {
            "canvas": [hw, hh],
            "panel_w": hpw,
            "files": head_files,
            "z_top": round(z_max, 5),
            "z_bot": round(z_neck_cut, 5),
            "z_mid": round(h_mid, 5),
            "ortho_h": round(h_ortho_h, 5),
            "px_per_m": round(h_ppm, 4),
            "top_px": round((0.5 * h_ortho_h - (z_max - h_mid)) * h_ppm),
            "bottom_px": round((0.5 * h_ortho_h - (z_neck_cut - h_mid)) * h_ppm),
            "centers_x": [hpw // 2, hpw + hpw // 2, 2 * hpw + hpw // 2],
        },
    }
    Path(cfg["out_meta"]).write_text(json.dumps(out_meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
