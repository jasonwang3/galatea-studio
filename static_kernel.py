"""Compile Codex-authored numerical source in isolation. No host-language execution."""

import ast
from hashlib import sha256

import numpy as np

SOURCE = "https://www.pbr-book.org/4ed/Textures_and_Materials/Image_Texture"


def compile_curve(source):
    """One scalar function of normalized position. Emit a bounded table for both renderers."""
    if not isinstance(source, str) or len(source) > 400 or not source.isascii():
        raise ValueError("映射函数源代码越界")
    try:
        root = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ValueError("不是合法的映射表达式") from exc
    if sum(1 for _ in ast.walk(root)) > 90:
        raise ValueError("表达式超出运算预算")
    x = np.linspace(0, 1, 257)

    def lower(node):
        match node:
            case ast.Name(id="x"):
                return x
            case ast.Constant(value=v) if type(v) in (int, float) and abs(v) <= 16:
                return float(v)
            case ast.BinOp(left=a, op=op, right=b):
                fn = {
                    ast.Add: np.add,
                    ast.Sub: np.subtract,
                    ast.Mult: np.multiply,
                    ast.Div: np.divide,
                }.get(type(op))
                if fn:
                    return fn(lower(a), lower(b))
            case ast.UnaryOp(op=ast.USub(), operand=v):
                return -lower(v)
        raise ValueError("映射源代码只能使用 x 和四则运算")

    with np.errstate(all="ignore"):
        curve = np.asarray(lower(root.body))
        slopes = np.diff(curve) * 256 if curve.shape == x.shape else []
    if (
        curve.shape != x.shape
        or not np.isfinite(curve).all()
        or abs(curve[0]) > 1e-6
        or abs(curve[-1] - 1) > 1e-6
        or not (0.25 < min(slopes) and max(slopes) < 2.5)
        or np.max(abs(np.diff(slopes))) > 0.04
        or np.max(abs(curve - x)) > 0.20
    ):
        raise ValueError("非单调、边界漂移或局部拉伸越界")
    # Lower-level mapping must fit the measured sclera and eyelash transition.
    # Anchors are fractions of the exposed interval after the iris.
    anchors = [0.20, 0.48, 0.75]
    landmarks = [0.135, 0.365, 0.66]

    def error(values):
        return float(np.max(abs(np.interp(anchors, x, values) - landmarks)))

    if error(curve) >= 0.45 * error(x):
        raise ValueError("眼角映射未能改善标定误差")
    return {
        "source": source,
        "digest": sha256(source.encode()).hexdigest(),
        "lut": curve.round(7).tolist(),
        "before": error(x),
        "after": error(curve),
    }


def propose():
    from static_research import lookup

    prompt = f"""你是静态建模引擎研发者。用 web_search 打开 {SOURCE} 查阅纹理坐标与滤波。
修改局部 UV 投影底层算法。虹膜后缘到外眼角以归一化深度 x 表示，写一个连续单调非线性映射的源代码表达式。
拟合 (0,0),(.2,.135),(.48,.365),(.75,.66),(1,1)，内部锚点最大误差小于.04。
端点严格固定，导数在 .25 至2.5 间，绝对位移小于.2。考虑使用二次或三次多项式。
只输出 JSON，source 为以上链接，code 为单行 ASCII 数学表达式，只含变量 x、小数、括号和 + - * /，
不允许幂、调用或赋值。lesson 用中文明确哪些是文献方法、哪些是项目假设、适用边界和风险。
禁止执行命令，禁止使用其他工具。"""
    item = lookup(prompt, SOURCE)
    data = item["recipe"]
    if (
        data.get("source") != SOURCE
        or not isinstance(data.get("lesson"), str)
        or not 15 <= len(data["lesson"]) <= 600
    ):
        raise ValueError("未获得投影研发说明")
    return dict(item, compiled=compile_curve(data.get("code")))


def outline(guide):
    # Sample the actual crown stroke; keep unsupported or uninked styles unchanged.
    f = guide.faces[0]
    cx, y, h = f.cx / guide.hs, f.top / guide.hs, f.height * guide.chin / guide.hs
    patch = np.asarray(
        guide.head.crop(
            (
                int(cx - 0.17 * h),
                max(0, int(y - 0.015 * h)),
                int(cx + 0.17 * h),
                int(y + 0.105 * h),
            )
        ).convert("RGB")
    )
    dark = patch[(patch.max(axis=2) < 142) & (patch.min(axis=2) > 10)]
    if len(dark) >= 40:
        return np.median(dark, axis=0).astype(int).tolist()
    return None


def inject(raw, ink=None, curve=None, axis=None):
    """Update the GLB metadata only. All numeric buffers remain byte-identical."""
    import json
    import struct

    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + length])
    extra = doc["extras"]
    if extra.get("galateaStyle") != "jp_anime" or "neckSkin" not in extra:
        raise ValueError("不适用该角色风格")
    if ink:
        extra["portraitInk"] = ink
    if "portraitUV" in extra:
        extra["portraitUV"].pop("fringe", None)
        extra["portraitUV"].pop("arcFit",None)
        extra["portraitUV"].pop("revision",None)
        extra["portraitUV"].pop("axisShift",None)
    if curve:
        extra["portraitUV"]["fringe"] = curve
        extra["portraitUV"]["revision"] = 2
        if axis is not None:
            extra["portraitUV"].update(revision=3,axisShift=axis,arcFit=True)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (
        raw[:8]
        + struct.pack("<II", len(raw) + len(text) - length, len(text))
        + raw[16:20]
        + text
        + raw[20 + length :]
    )


def feature_marks(image, cx, top, h):
    """Measure the outer and inner endpoints separately, in units of head height."""
    import face_fit

    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    marks = []
    for start, end, threshold in ((0.40, 0.507, 152), (0.518, 0.662, 97)):
        field = rgb[
            round(top + start * h) : round(top + end * h),
            round(cx + 0.125 * h) : round(cx + 0.46 * h),
            1,
        ]
        active = np.flatnonzero((field < threshold).any(0))
        runs = np.split(active, np.flatnonzero(np.diff(active) > 1) + 1)
        core = max(runs, key=len)
        if len(core) < 0.088 * h:
            raise ValueError("无法稳定识别侧面眉眼")
        marks.extend([float(core[0] / h + 0.125), float(core[-1] / h + 0.125)])
    width = face_fit.profile_core_width(image, cx, top, h)
    if not width:
        raise ValueError("缺少侧视色芯")
    return [*marks, width]


def validate_render(reference, before, after):
    from PIL import Image, ImageChops

    with Image.open(before) as a, Image.open(after) as b:
        a, b = a.convert("RGB"), b.convert("RGB")
        if a.size != b.size or a.size != (1200, 912):
            raise ValueError("审图机位不一致")
        diff = ImageChops.difference(a, b)
        for box in [(0, 456, 1200, 912), (98, 165, 301, 282)]:
            if diff.crop(box).getbbox():
                raise ValueError("局部投影改变了白模或正面眉眼")
        old, new = (feature_marks(im, 1000, 456 * 0.066, 456 * 0.79) for im in (a, b))

    def error(v):
        return np.abs(np.subtract(v, reference))

    early, late = error(old), error(new)
    if (
        late[-1] > early[-1] + 0.0001
        or late[:4].mean() >= early[:4].mean() * 0.80
        or late[2:4].sum() > early[2:4].sum()
        or late[:2].sum() > early[:2].sum()
    ):
        raise ValueError("局部投影未同时保护眉眼边界与虹膜宽度")
    return {
        "before": float(early[:4].mean()),
        "after": float(late[:4].mean()),
        "frontal_unchanged": True,
        "clay_unchanged": True,
        "core": new[-1],
    }


def optical_axis(guide):
    from face_fit import saturated_irises
    f=guide.faces[0]
    marks=saturated_irises(guide.head, f.cx/guide.hs, f.top/guide.hs, f.height*guide.chin/guide.hs,include_axis=True)
    if "axis" in marks and abs(marks["axis"])<.035:
        return marks["axis"]


def taper(path):
    from PIL import Image
    with Image.open(path) as im:
        rgb=np.asarray(im.convert("RGB"),dtype=np.int16)
    if rgb.shape!=(744,1248,3):
        raise ValueError("局部眼图机位不一致")
    r,_,b=rgb[:372,832:].transpose(2,0,1)
    mask=(b-r>53)&(b>102)
    rows=np.flatnonzero(mask.sum(1)>4)
    if len(rows)<25:
        raise ValueError("无法核验侧眼下缘")
    widths=mask[rows].sum(1)
    mid=np.median(widths[len(rows)//3:len(rows)*3//5])
    low=np.median(widths[len(rows)*3//4:len(rows)*9//10])
    return round(float(low/mid),4)


def replay(guide, batch, rows, compiled):
    import tempfile
    from pathlib import Path

    import model_flow as flow
    from static_research import fixture

    f = guide.faces[2]
    ref = feature_marks(
        guide.head, f.cx / guide.hs, f.top / guide.hs, f.height * guide.chin / guide.hs
    )
    axis=optical_axis(guide)
    proofs = {}
    with tempfile.TemporaryDirectory(prefix="galatea-projection-") as tmp:
        path = Path(tmp)
        for row in rows[-2:]:
            folder = batch / f"round-{row['round']}" / "after"
            fixture(folder, row, "orbit")
            raw = (folder / "portrait.glb").read_bytes()
            model = path / "test.glb"
            # Control and trial share the exact mesh, lighting and outline.
            for label, curve in (("before", None), ("after", compiled["lut"])):
                model.write_bytes(inject(raw, outline(guide), curve,axis))
                extra=[path/"eyes.png",path/"ears.png"] if label=="after" and axis is not None else []
                flow.run_renderer(model, path / "body.png", path / (label + ".png"),*extra)
            proofs[row["sha256"]] = validate_render(
                ref, path / "before.png", path / "after.png"
            )
            if axis is not None:
                if flow.digest(folder/"eyes.png")!=row["panel_hashes"]["eyes"]:
                    raise ValueError("侧眼回放证据已变化")
                before,after=taper(folder/"eyes.png"),taper(path/"eyes.png")
                if abs(1-after)>=abs(1-before) or not .67<=after<=1.11:
                    raise ValueError("侧视虹膜下缘收束没有改善")
                proofs[row["sha256"]].update(lower_before=before,lower_after=after)
    return proofs


def prepare(guide, report, batch, rows, base, supplied=None):
    """Versioned source and trial, with no writes to the currently published model."""
    import json
    import re

    import prompt_archive

    if not rows or not getattr(guide, "toon", False):
        return False
    texts = [
        a.get("identity", {}).get("review", {}).get("advice", "") for a in rows[-2:]
    ]
    if not all(
        re.search("侧面|90°|侧视", t) and re.search("眉|虹膜|眼尾|眼睑", t)
        for t in texts
    ):
        return False
    if not any(re.search("贴图|投影|拖尾|映射|变形", t) for t in texts):
        return False
    if base.is_symlink() or base.parent.is_symlink():
        raise ValueError("研发目录异常")
    base.mkdir(parents=True, exist_ok=True)
    saved = base / "projection-trial.json"
    if saved.is_symlink():
        raise ValueError("研发记录异常")
    proposal = supplied or (
        json.loads(saved.read_text()) if saved.is_file() else propose()
    )
    recipe = proposal["recipe"]
    if (
        recipe["source"] != SOURCE
        or proposal["references"] < 1
        or not re.fullmatch("[0-9a-f]{64}", proposal["trace"])
    ):
        raise ValueError("研发来源未核验")
    compiled = compile_curve(recipe["code"])
    proof = replay(guide, batch, rows, compiled)
    if not proof:
        raise ValueError("缺少验证记录")
    if not saved.exists() or supplied:
        prompt_archive.save(saved, dict(proposal, compiled=compiled, proof=proof))
    report["kernel"] = {
        "revision": 3 if optical_axis(guide) is not None else 2,
        "axis": optical_axis(guide),
        "code": compiled["source"],
        "digest": compiled["digest"],
        "proof": proof,
        "trace": proposal["trace"],
        "batch": batch.name,
        "state": "回放通过，隔离试用",
    }
    guide.optical_axis = report["kernel"]["axis"]
    if guide.optical_axis is not None:
        guide.arc_fit = report["kernel"]["arc_fit"] = True
    guide.profile_curve = compiled["lut"]
    return True


def restore(guide, report):
    item = report.get("kernel", {})
    if item.get("proof") and item.get("state") == "回放通过，隔离试用":
        checked = compile_curve(item["code"])
        if checked["digest"] != item["digest"]:
            raise ValueError("研发函数校验不一致")
        guide.profile_curve = checked["lut"]
        guide.optical_axis = item.get("axis")
        guide.arc_fit = item.get("arc_fit",False)


def finish(root, passed):
    """The published GLB owns the active LUT. Failed trials cannot change it."""
    import json

    import prompt_archive

    path = root / "review.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text())
    trial = data.get("kernel")
    if trial and trial.get("proof") and not passed:
        trial.update(state="未通过，已回滚试用映射，保留既有模型")
        prompt_archive.save(path, data)


async def stage(root, report, guide, update=None, *, history=False):
    import asyncio
    import subprocess

    import static_research

    if "kernel" in report or not getattr(guide, "toon", False):
        return False
    pair = (
        static_research.prior_case(root, report)
        if history
        else (root, report["attempts"])
    )
    if not pair or not pair[1]:
        return False
    batch, rows = pair
    from static_disputes import disputed
    # Treat uncertain eyelid anatomy separately from confirmed pigment distortion.
    finding=rows[-1].get("evidence_log",{}).get("rulings",{}).get("eyes/虹膜",{})
    if disputed(rows[-1],"eyes") and not (history and finding.get("status")=="可复现" and optical_axis(guide) is not None):
        return False
    if not history and "projection" not in static_research.missing_operators(rows[-1]):
        return False
    if history:
        import json

        old = json.loads((batch / "review.json").read_text())
        if old.get("kernel", {}).get("proof") and old["kernel"].get("revision") == (3 if optical_axis(guide) is not None else 2) and not old.get("approved"):
            return False
    base = root.parent / "static-skills" / static_research.fingerprint(report)
    try:
        if update:
            update(
                1 if history else rows[-1]["round"],
                "检查眉眼投影，隔离验证源代码与同网格渲染",
                None,
                "repair",
            )
        return await asyncio.to_thread(prepare, guide, report, batch, rows, base)
    except (
        KeyError,
        TypeError,
        IndexError,
        OSError,
        ValueError,
        ArithmeticError,
        subprocess.SubprocessError,
    ) as exc:
        report["kernel"] = {"state": "隔离验证未通过，未加载", "reason": str(exc)[:170]}
        return False


def oral_replay(folder, row):
    """Isolate a second alar stroke on older smile-span meshes before resuming."""
    import json
    import struct
    import tempfile
    from pathlib import Path
    from PIL import Image
    import model_flow as flow

    issues = " ".join(row.get("vision", {}).get("issues", []))
    if "鼻" not in issues or not any(word in issues for word in ("暗斑","重复阴影","双影")):
        return None
    raw = (folder/"portrait.glb").read_bytes()
    if sha256(raw).hexdigest() != row["sha256"] or flow.digest(folder/"head.png") != row["panel_hashes"]["head"]:
        raise ValueError("鼻唇投影回放的输入已改变")
    length = struct.unpack_from("<I",raw,12)[0]
    doc = json.loads(raw[20:20+length])
    ex = doc["extras"]
    if not ex.get("smileSpan") or "oralProjection" in ex:
        return None
    ex["oralProjection"] = 2
    header = json.dumps(doc,separators=(",",":")).encode()
    header += bytes([32]) * (-len(header)%4)
    trial = (raw[:8]+struct.pack("<II",len(raw)+len(header)-length,len(header))
             +raw[16:20]+header+raw[20+length:])
    with tempfile.TemporaryDirectory(prefix="galatea-oral-") as tmp:
        model = Path(tmp)/"sample.glb"
        model.write_bytes(trial)
        flow.run_renderer(model,Path(tmp)/"body.png",Path(tmp)/"head.png")
        with Image.open(folder/"head.png") as ref, Image.open(Path(tmp)/"head.png") as sample:
            before,after = [np.asarray(im.convert("RGB")) for im in (ref,sample)]
        if before.shape != (912,1200,3) or after.shape != before.shape:
            return None
        changed = np.any(before!=after,axis=2)
        keep = changed.copy()
        keep[299:354,620:752] = False
        keep[322:352,1090:1195] = False
        if keep.any():
            return None
        # Disconnected dark runs on the oblique nasal floor. A valid repair
        # must retain the central nostril and remove the separate lateral mark.
        def groups(data):
            line = data[310:317,645:720,1].min(0)<195
            return int(np.count_nonzero(np.diff(np.r_[0,line,0])==1))
        if not 0 < groups(after) < groups(before):
            return None
        return dict(source=row["sha256"],candidate=sha256(trial).hexdigest(),
            pixels=sha256(after.tobytes()).hexdigest(),
            before=groups(before),after=groups(after),changed=int(changed.sum()),
            front_unchanged=True,clay_unchanged=True,revision=2)


def lid_fold(path):
    """Upper excursion relative to the chord just behind the side iris."""
    from PIL import Image

    with Image.open(path) as image:
        if image.size!=(1248,744):
            raise ValueError("侧视眼部机位不一致")
        rgb=np.array(image.convert("RGB"),dtype=np.int16)[:372,832:]
    y,x=np.where((rgb[:,:,2]-rgb[:,:,0]>53)&(rgb[:,:,2]>102))
    core=x[(y>184)&(y<238)]
    if len(core)<150:
        raise ValueError("侧眼色芯证据不足")
    left,right=np.percentile(core,[4,96])
    width=right-left
    end=int(np.percentile(y,99))
    cols=np.arange(round(right+.18*width),round(right+2.3*width),2)
    if len(cols)<12 or cols[-1]>=416 or not 185<end<310:
        raise ValueError("无法测量下眼线")
    band=rgb[end-15:end+8,cols,1]
    if np.max(band.min(0))>208:
        raise ValueError("无法跟踪下眼线")
    curve=np.median(np.lib.stride_tricks.sliding_window_view(band.argmin(0),3),axis=1)
    chord=np.linspace(curve[0],curve[-1],len(curve))
    return round(float(max(chord-curve)),4)


def arc_replay(folder,row,guide):
    """Localize a *material* fold by changing only the GLB mapping revision."""
    import json,struct,tempfile
    from pathlib import Path
    from PIL import Image,ImageChops
    import model_flow as flow

    if getattr(guide,"optical_axis",None) is None:
        return None
    rulings=row.get("evidence_log",{}).get("rulings",{})
    evidence=" ".join(v.get("evidence","") for k,v in rulings.items() if k.startswith("eyes/"))
    if "材质" not in evidence or not any(k in evidence for k in ("凹折","回折","上拱","锯齿")):
        return None
    raw=(folder/"portrait.glb").read_bytes()
    if sha256(raw).hexdigest()!=row["sha256"]:
        raise ValueError("眼部回放输入变化")
    n=struct.unpack_from("<I",raw,12)[0]
    doc=json.loads(raw[20:20+n])
    info=doc["extras"].get("portraitUV",{})
    if info.get("revision")!=3 or info.get("arcFit"):
        return None
    info["arcFit"]=True
    header=json.dumps(doc,separators=(",",":")).encode()
    header+=b" "*(-len(header)%4)
    updated=raw[:8]+struct.pack("<II",len(raw)+len(header)-n,len(header))+raw[16:20]+header+raw[20+n:]
    with tempfile.TemporaryDirectory(prefix="galatea-lid-") as tmp:
        p=Path(tmp)
        model=p/"same.glb"
        model.write_bytes(updated)
        flow.run_renderer(model,*[p/(k+".png") for k in ("body","head","eyes","ears")])
        for k in ("eyes","head"):
            file=folder/(k+".png")
            if flow.digest(file)!=row["panel_hashes"][k]:
                raise ValueError("眼部审图发生变化")
            with Image.open(file) as a, Image.open(p/file.name) as b:
                width,height=a.size
                diff=ImageChops.difference(a.convert("RGB"),b.convert("RGB"))
                if diff.crop((0,0,2*width//3,height)).getbbox() or diff.crop((0,height//2,width,height)).getbbox():
                    return None
                if k=="head":
                    old,new=[feature_marks(x,1000,456*.066,456*.79) for x in (a,b)]
                    if new!=old:
                        return None
        before,after=lid_fold(folder/"eyes.png"),lid_fold(p/"eyes.png")
        if before<2 or after>.60*before or abs(taper(p/"eyes.png")-1)>abs(taper(folder/"eyes.png")-1):
            return None
        return dict(before=before,after=after,source=row["sha256"],core=new[-1],
                    clay_unchanged=True,front_unchanged=True,oblique_unchanged=True)
