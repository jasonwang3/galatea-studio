"""Isolated neutral previews. No publishing, rigging, action jobs or remote calls."""

import json
import shutil
import tempfile
from pathlib import Path

import face_fit
import model_flow as flow

DETAILS = ("neck", "shoulder", "upperarm", "forearm", "thigh", "knee", "calf")


def check_digits(contacts):
    pairs = {
        frozenset((c["a"], c["b"]))
        for c in contacts
        if c["kind"] in ("Touching", "Intersecting")
    }
    for side in ("L", "R"):
        for group, root in (("Finger_", "Arm_"), ("Toe_", "Leg_")):
            for i in range(5):
                name = group + side + str(i)
                if frozenset((root + side, name)) not in pairs:
                    raise ValueError(f"{name} 未接入掌部")
                if any(
                    name in pair
                    and any(k != name and k.startswith(group) for k in pair)
                    for pair in pairs
                ):
                    raise ValueError(f"{name} 与相邻指趾接触")


class LocalReject(ValueError):
    """Only failures with measured, reproducible inputs can be auto-corrected."""
    def __init__(self, reason, state):
        super().__init__(reason)
        self.state = state


def verify_temple(candidate, limits):
    """Enable each side only on a measured, repeatable reduction of split ink."""
    angles = [-90, -68, -40, 40, 68, 90]
    original, trial = json.loads(flow.run_renderer(
        candidate, "--temple", json.dumps(angles), json.dumps(limits)))
    if any([v["angle"] for v in panel] != angles for panel in (original, trial)):
        raise ValueError("眼尾至太阳穴缺少双侧投影证据")
    selected = [None, None]
    views = original.copy()
    for side, limit in enumerate(limits):
        # A positive yaw exposes the negative-X side of the source atlas.
        indices = [i for i, a in enumerate(angles) if (a < 0) == bool(side)]
        pairs = [(original[i], trial[i]) for i in indices]
        if not limit or not all(
            a["visible"] == b["visible"] and a["visible"] > 0
            and a["anchor"] > 0 and abs(b["anchor"] - a["anchor"]) <= .02 * a["anchor"]
            and a["detached"] is not None and b["detached"] is not None
            and b["detached"] <= a["detached"] and b["largest"] <= a["largest"]
            for a, b in pairs
        ):
            continue
        # Require a coherent island, not one antialiasing sample, and
        # corroboration from at least two independent camera directions.
        if sum(a["largest"] >= max(4, .001 * a["visible"])
               and b["largest"] < a["largest"] and b["detached"] < a["detached"]
               for a, b in pairs) >= 2:
            selected[side] = limit
            for i in indices:
                views[i] = trial[i]
    if any(selected):
        raw = candidate.read_bytes()
        size = int.from_bytes(raw[12:16], "little")
        doc = json.loads(raw[20:20+size])
        doc["extras"]["portraitUV"]["temple"] = selected
        candidate.write_bytes(flow.model.pack_portrait(doc, raw[28+size:]))
    return dict(limits=limits, selected=selected, original=original, trial=trial, views=views)


def generate(folder, guide, fit, detail):
    folder.mkdir()
    guide.static_detail = detail
    joint = None
    if detail and getattr(guide, "toon", False) and getattr(guide, "face_outline", None) is not None:
        import face_shape
        joint = face_shape.joint_size(guide)
        if getattr(guide, "core_target", None):
            profile = guide.faces[2]
            guide.side_core = face_fit.profile_core_width(
                guide.head, profile.cx/guide.hs, profile.top/guide.hs,
                profile.height*guide.chin/guide.hs)

    import static_registration as registration
    guide.profile_chart = registration.profile_chart(guide) if joint else None
    guide.foot_target = registration.sole_targets(guide.views) if joint and hasattr(guide, "views") else None
    guide.landmarks = registration.features(guide) if guide.profile_chart else None
    if guide.landmarks:
        guide.lip_planes = guide.landmarks["mouth"]
        guide.trace_ear = True
    guide.foot_proof = {}
    guide.leg_proof = {}
    guide.edge_samples = {}
    guide.chin_proof = None
    guide.chin_seam = None
    guide.section_proof=None
    guide.brow_proof=None
    candidate, source, report = flow.sculpt(folder, fit, guide)
    trace = None
    if detail and (limits := report.get("temple_limits")):
        trace = verify_temple(candidate, limits)
    s = {
        "folder": folder,
        "guide": guide,
        "fit": fit,
        "candidate": candidate,
        "source": source,
        "report": report,
    }
    s.update(flow.geometry_reviewer(s))
    s.update(flow.shape_reviewer(s))
    if "lid_registration" in report:
        s["geometry"]["lid_registration"] = report["lid_registration"]
    if guide.chin_proof:
        s["geometry"]["chin_registration"] = guide.chin_proof
    if guide.chin_seam:
        s["geometry"]["chin_seam"] = guide.chin_seam
    if guide.section_proof:
        s["geometry"]["plane_registration"]=guide.section_proof
    if guide.brow_proof:
        s["geometry"]["brow_registration"]=guide.brow_proof
    elif detail and getattr(guide,"brow_audit",None):
        s["geometry"]["brow_registration"]=guide.brow_audit
    # A rejected raw loft has no UVs, ear seam samples or sole registration
    # yet. Return its real geometry defect to the bounded repair node first.
    if report.get("clay") and (reasons:=flow.clay_defects(report["clay"])):
        raise LocalReject("静态几何检查退回 " + str(reasons),s)
    if guide.leg_proof:
        import leg_sections
        s["geometry"]["leg_sections"] = leg_sections.verify(candidate,guide)
    if joint:
        s["geometry"]["joint_fit"] = joint
        if guide.landmarks:
            s["geometry"]["landmarks"] = guide.landmarks
        if guide.edge_samples:
            if set(guide.edge_samples)!={"L","R"}:
                raise ValueError("耳轮描线缺少双侧证据")
            s["geometry"]["ear_edge"]=guide.edge_samples
        if guide.foot_target:
            if set(guide.foot_proof) != {"Leg_L","Leg_R"}:
                raise ValueError("双足比例校验不完整")
            s["geometry"]["feet_registration"] = guide.foot_proof
        if guide.profile_chart:
            s["geometry"]["profile_chart"] = guide.profile_chart
        if proof := getattr(guide,"joint_proof",None):
            s["geometry"]["surface_fit"] = proof
        if support := getattr(guide, "lash_support", None):
            s["geometry"]["lash_support"] = support
    if reasons := flow.physical_defects(s) or flow.defects(s):
        raise LocalReject("静态几何检查退回 " + str(reasons), s)
    if detail:
        check_digits(report["lint"]["contacts"])
    s.update(flow.portrait_projection(s))
    if trace:
        s["projection"]["temple_trace"] = trace
    if guide.brow_proof:
        import brow_profile
        from recognition import SheetIssue
        try:
            s["projection"]["brow_profile"]=brow_profile.inspect(
                folder/"portrait.glb",guide.brow_target,guide.brow_proof)
        except SheetIssue as exc:
            s["geometry"]["brow_export_error"]=str(exc)
            raise LocalReject("静态眉弓复测退回 "+str(exc),s) from exc
    if (look:=getattr(guide,"surface_look",None)) and look["eyes"]:
        import portrait_look
        from PIL import Image
        with Image.open(folder/"head.png") as panel:
            side=portrait_look.amber(panel, panel.width*5/6, panel.height*.033, panel.height*.395, 0)
        s["projection"]["amber_profile"]=dict(target=look["eyes"]["profile"][2],
                                               measured=side[2] if side else None)
    if detail and getattr(guide, "core_target", None):
        measured = face_fit.core_panel(folder/"head.png")
        s["projection"].update(target=guide.core_target, measured=measured,
                               method="saturated-iris", offset=getattr(guide, "core_offset", 0),
                               failed=face_fit.differences(guide.core_target, measured))
        if getattr(guide, "side_core", None):
            from PIL import Image
            with Image.open(folder/"head.png") as image:
                width, height = image.width/3, image.height/2
                side = face_fit.profile_core_width(image,width*2.5,height*.066,height*.79)
            s["projection"]["profile_core"] = dict(target=guide.side_core, measured=side)
    if failed := s["projection"]["failed"]:
        raise LocalReject("静态五官还原检查退回 " + "、".join(failed), s)
    if guide.landmarks:
        s["projection"]["joint_errors"] = registration.joint_errors(
            folder/"head.png",guide.landmarks,s["projection"])
    if guide.brow_proof:
        from PIL import Image
        with Image.open(folder/"head.png") as panel:
            brow_profile.protect(s["projection"],panel.height)
    flow.run_renderer(candidate, "--details", folder)
    if not all((folder / (key + ".png")).is_file() for key in DETAILS):
        raise ValueError("局部渲染不完整")
    return {k: s[k] for k in ("geometry", "ratios", "iou", "projection")}


def preview(body_id, head_id, output):
    import face_shape
    from desktop import accepted_hash, image_path, model_pair

    body, head = model_pair(body_id, head_id)
    images = [image_path(k + "/final.png") for k in (body_id, head_id)]
    hashes = tuple(accepted_hash(job) for job in (body, head))
    if tuple(map(flow.digest, images)) != hashes:
        raise ValueError("定稿校验失败")
    if output.exists():
        raise ValueError("预览目录已存在，保留原文件")
    bone = face_fit.bone_sheet(images[1])
    bone_hash = flow.digest(bone) if bone else None
    fit = flow.repair_seed(images[1].parent / flow.MODEL_NAME, hashes).get("fit", {})
    import static_review
    guide = static_review.register_pair(*images, bone, body["spec"]["gender"],body["spec"]["style"])
    ref = guide.face_outline
    if ref is None:
        raise ValueError("未能稳定提取三视图脸型，已停止自动改脸")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "preview"
        stage.mkdir()
        guide.face_outline = None
        before = generate(stage / "before", guide, fit, False)
        old = before["projection"]["face_shape"] = face_shape.inspect(
            stage / "before/portrait.glb", ref
        )
        guide.face_outline = ref
        after = generate(stage / "after", guide, fit, True)
        new = after["projection"]["face_shape"]
        for view in old:
            if (
                new[view]["mean_abs"] > old[view]["mean_abs"]
                or new[view]["max_abs"] > old[view]["max_abs"]
            ):
                raise ValueError(view + "° 脸型误差增大，已停止导出")
        dest = stage / "static.glb"
        (stage / "after/portrait.glb").rename(dest)
        for p in stage.glob("*/*.glb"):
            p.unlink()
        report = {
            "mode": "static-preview",
            "approved": False,
            "body": hashes[0],
            "head": hashes[1],
            "bone": bone_hash,
            "sha256": flow.digest(dest),
            "fit": fit,
            "before": before,
            "after": after,
            "digit_contacts": "20 个指趾均直接接入掌部，无相邻指趾接触",
        }
        (stage / "review.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2)
        )
        shutil.copyfile(images[1], stage / "original.png")
        if (
            tuple(map(flow.digest, images)) != hashes
            or flow.digest(stage / "original.png") != hashes[1]
            or face_fit.bone_sheet(images[1]) != bone
            or (bone and flow.digest(bone) != bone_hash)
        ):
            raise ValueError("定稿已改变，请重新检查")
        write_page(stage, guide, head["name"], report)
        stage.rename(output)
    return {
        "ok": True,
        "mode": report["mode"],
        "path": str(output),
        "sha256": report["sha256"],
    }


def write_page(stage, guide, name, report):
    import base64

    frames = []
    for i, v in enumerate(guide.faces):
        left = min(row[0][0] for row in v.lines) / guide.hs
        right = max(row[-1][1] for row in v.lines) / guide.hs
        cx = (left + right) / 2 if i else v.cx / guide.hs
        frames.append(
            [
                cx,
                v.top / guide.hs,
                v.height * guide.chin / guide.hs,
                left - 3,
                right + 3,
            ]
        )
    data = {
        "name": name,
        "formal": report.get("mode") == "static-formal",
        "approved": report.get("approved", False),
        "frames": frames,
        "old": report["before"]["projection"]["face_shape"],
        "new": report["after"]["projection"]["face_shape"],
        "files": {
            str(p.relative_to(stage).with_suffix("")): "data:image/png;base64,"
            + base64.b64encode(p.read_bytes()).decode()
            for p in stage.rglob("*.png")
        },
    }
    template = (Path(__file__).parent / "scripts/static_detail.html").read_text()
    (stage / "index.html").write_text(
        template.replace(
            "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
