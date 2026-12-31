"""Independent checks on the exported GLB and orthographic projections."""

import json
import struct
from bisect import bisect_left
from collections import defaultdict
from math import atan, cos, degrees, pi, sin
from statistics import median

from PIL import Image, ImageChops, ImageDraw


def overlap(picture, view):
    """Whole-mask IoU after registering crown, sole and horizontal translation."""
    mask = picture.getchannel("R").point(lambda r: 255 if r < 224 else 0)
    ref = Image.new("L", mask.size)
    draw = ImageDraw.Draw(ref)
    scale = 945 / view.height
    for y in range(946):
        for left, right in view.runs(y / 945):
            draw.line(
                (
                    round(300 + (left - view.cx) * scale),
                    19 + y,
                    round(300 + (right - view.cx) * scale),
                    19 + y,
                ),
                fill=255,
            )

    def centre(im, y):
        box = im.crop((0, y, im.width, y + 1)).getbbox()
        return (box[0] + box[2]) / 2 if box else 300

    shift = round(median(centre(mask, y) - centre(ref, y) for y in range(30, 958, 7)))
    aligned = Image.new("L", mask.size)
    aligned.paste(ref, (shift, 0))
    union = ImageChops.lighter(mask, aligned).histogram()[255]
    return round(ImageChops.darker(mask, aligned).histogram()[255] / max(1, union), 4)


def surface_sections(doc, data, primitive, regions, parts):
    """Intersect the exported fused mesh, including its irregular cut triangles."""
    import numpy as np
    from mesh_repair import triangles
    v, f = triangles(doc,data,primitive)
    v*=1000
    region=np.repeat(list(regions),list(regions.values()))
    if len(region)!=len(v):
        raise ValueError("融合网格分区不完整")
    face=np.isin(region,["Face","FaceSill_L","FaceSill_R"])
    # Keep each edge exactly once, oriented from bottom to top.
    a,b=f.ravel(),f[:,[1,2,0]].ravel()
    up=v[a,1]<v[b,1]
    a,b=a[up],b[up]
    for label in ("Face","Ear_L","Ear_R"):
        mask=face if label=="Face" else region==label
        both=mask[a]|mask[b]
        i,j=a[both],b[both]
        lo,hi=v[i],v[j]
        lower,upper=v[mask,1].min(),v[mask,1].max()
        rows={}
        for y in np.linspace(lower+.0001,upper-.0001,1+int(np.ceil((upper-lower)/.8))):
            ix=(lo[:,1]<=y)&(hi[:,1]>y)
            if not ix.any():
                raise ValueError("融合部件存在截面断层")
            delta=hi[ix]-lo[ix]
            t=(y-lo[ix,1])/delta[:,1]
            hits=lo[ix]+delta*t[:,None]
            belongs = np.where(t<.5,mask[i[ix]],mask[j[ix]])
            if belongs.any():
                rows[round(y,4)] = list(map(tuple,hits[belongs][:,[0,2]].tolist()))
        parts[label]=rows
        if label!="Face":
            # The ear must be joined over its height, not merely touch the
            # skull at a single point. Count planes crossed by shared faces.
            seam=f[mask[f].any(1)&face[f].any(1)]
            if not len(seam):
                raise ValueError("耳根与头部没有共享三角面")
            h=v[seam,1]
            parts[label+"_join"]=sum(bool(((h.min(1)<=y)&(h.max(1)>=y)).any()) for y in rows)/len(rows)


def sections(path):
    """Group the final vertices by horizontal ring. Units are millimetres."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    meta = json.loads(data[20 : 20 + n])
    parts = {}
    for mesh in meta["meshes"]:
        regions = mesh.get("extras",{}).get("regions",{})
        for p in mesh["primitives"]:
            a = meta["accessors"][p["attributes"]["POSITION"]]
            v = meta["bufferViews"][a["bufferView"]]
            start = 28 + n + v.get("byteOffset", 0) + a.get("byteOffset", 0)
            if mesh["name"] == "Shorts":
                from mesh_repair import garment_sections
                parts["Shorts"] = garment_sections(meta, memoryview(data)[28+n:], p)
                continue
            offset = 0
            for name,count in (regions or {mesh["name"]:a["count"]}).items():
                if "Face" in regions and name.startswith(("Face","Ear_")):
                    offset+=count
                    continue
                rows = parts.setdefault(name,defaultdict(list))
                for i in range(offset,offset+count):
                    x,y,z = struct.unpack_from("<fff",data,start+i*v.get("byteStride",12))
                    rows[round(y*1000,3)].append((x*1000,z*1000))
                offset += count
            if "Face" in regions:
                surface_sections(meta,memoryview(data)[28+n:],p,regions,parts)
            if offset != a["count"]:
                raise ValueError("融合网格分区不完整")
    return parts


DIRECTIONS = [(cos(k * pi / 16), sin(k * pi / 16)) for k in range(32)]


def envelope(points):
    return [max(x * u + z * v for x, z in points) for u, v in DIRECTIONS]


def penetration(skin, garment):
    """Maximum protrusion through a convex garment section in 32 directions."""
    ys = sorted(garment)
    limits = {y: envelope(garment[y]) for y in ys}
    worst = 0
    for y, row in skin.items():
        if y < ys[0] or y > ys[-1]:
            continue
        i = max(1, bisect_left(ys, y))
        a, b = ys[i - 1 : i + 1]
        t = (y - a) / (b - a)
        worst = max(
            worst, max(c - ((1 - t) * l + t * r) for l, r, c in zip(limits[a], limits[b], envelope(row)))
        )
    return round(worst, 2)


def _sample(points, x):
    i = bisect_left(points, (x,))
    if i == len(points) or i == 0:
        raise ValueError("脸部截面覆盖不足")
    a, z = points[i - 1]
    b, w = points[i]
    return z + (x - a) * (w - z) / (b - a)


def band_bend(face, offsets, start, end):
    """Detect wide horizontal creases on the symmetric face loft.

    Use fixed fractions of height, independent of triangle density. Take the
    median across parallel tracks to avoid flagging a single eyelid or lash.
    """
    top = max(face)
    height = top - min(face)
    width = max(x for row in face.values() for x, _ in row)
    # Around the chin even the rear arc may have positive depth. Split
    # each convex lateral section at its widest point before sampling.
    slices = []
    for y, row in face.items():
        if (start - 4) * height / 100 < top - y < (end + 4) * height / 100:
            mid = max(row)[1]
            slices.append((top - y, sorted((x, z) for x, z in row if z >= mid)))
    tracks = []
    for t in offsets:
        line = sorted((y, _sample(row, t * width)) for y, row in slices if row and row[-1][0] > t * width)
        if line and line[0][0] < start * height / 100 and line[-1][0] > end * height / 100:
            tracks.append([_sample(line, k * height / 100) for k in range(start, end + 1)])
    if len(tracks) < 3:
        raise ValueError("可测面部截面不足")

    def slope(z):
        return degrees(atan(z / (0.02 * height)))

    bends = [
        median(abs(slope(line[i + 2] - line[i]) - slope(line[i] - line[i - 2])) for line in tracks)
        for i in range(2, len(tracks[0]) - 2)
    ]
    return round(max(bends), 2)


def cheek_bend(face):
    return band_bend(face, (0.52, 0.57, 0.62, 0.67, 0.72), 49, 75)


def clay_metrics(face):
    return {
        "cheek_bend_deg": cheek_bend(face),
        "mouth_bend_deg": band_bend(face, (0.04, 0.07, 0.10, 0.13, 0.16), 79, 94),
    }


def eye_metrics(face, eye):
    """Intersect three vertical globe meridians with the anterior skin.

    Inspect both the centre and flanks. A visible eye needs one opening on
    each track, covered above and below. Measure relief after removing tilt.
    """
    mid = (max(eye) + min(eye)) / 2
    radius = (max(eye) - min(eye)) / 2
    xs = [x for row in eye.values() for x, _ in row]
    cx = (min(xs) + max(xs)) / 2
    width = (max(xs) - min(xs)) / 2
    apertures = []
    covers = []
    for offset in (-0.34, 0, 0.34):
        x = cx + offset * width
        skin = sorted(
            ((mid - y) / radius, _sample(sorted((u, z) for u, z in row if z > 0), x))
            for y, row in face.items()
            # Brow samples extend upward to -1.92. Below the eye we
            # interpolate only to +0.80. The jaw is not an orbital track.
            if -2.15 * radius < mid - y < 1.15 * radius
        )
        globe = []
        for y, row in eye.items():
            if abs(mid - y) >= 0.9 * radius:
                continue
            # Split the tilted ellipse along its lateral chord.
            (a, z0), (b, z1) = min(row), max(row)
            arc = sorted((u, z) for u, z in row if (z - z0) * (b - a) >= (u - a) * (z1 - z0) - 0.001)
            globe.append(((mid - y) / radius, _sample(arc, x)))
        globe.sort()
        delta = [_sample(globe, i / 100) - _sample(skin, i / 100) for i in range(-80, 81, 2)]
        visible = [i for i, v in enumerate(delta) if v > 0]
        if (
            not visible
            or len(visible) != visible[-1] - visible[0] + 1
            or min(visible) == 0
            or max(visible) == 80
        ):
            apertures.append(0)
            covers.append(0)
        else:
            apertures.append(len(visible) * 0.02 * radius)
            covers.append(min(-min(delta[: visible[0]]), -min(delta[visible[-1] + 1 :])))
        if not offset:
            brow = max(z for t, z in skin if -1.92 < t < -1.18)
            socket = min(z for t, z in skin if -1.13 < t < -0.68)
            curve = _sample(globe, 0) - (_sample(globe, -0.42) + _sample(globe, 0.42)) / 2
    return {
        "opening_mm": round(min(apertures), 2),
        "lid_cover_mm": round(min(covers), 2),
        "brow_socket_mm": round(brow - socket, 2),
        "globe_sag_mm": round(curve, 2),
    }


def surface_metrics(parts):
    face = parts["Face"]
    if "Eye_L" not in parts and "Eye_R" not in parts:
        return clay_metrics(face)
    # The deliberate eyelid margins are now measured by the globe test.
    # Retain the broad crease check on the temple, brow and under-eye skin.
    tracks = (0.52, 0.57, 0.62, 0.67, 0.72)
    bends = {
        "brow": band_bend(face, tracks, 41, 53),
        "under_eye": band_bend(face, tracks, 69, 79),
        "temple": band_bend(face, (0.77, 0.785, 0.80, 0.815, 0.83), 49, 69),
    }
    return {
        "mouth_bend_deg": band_bend(face, (0.04, 0.07, 0.10, 0.13, 0.16), 79, 94),
        "cheek_bands_deg": bends,
        "cheek_bend_deg": max(bends.values()),
        "eyes": {side: eye_metrics(face, parts["Eye_" + side]) for side in ("L", "R")},
    }


def ear_metrics(face, ear, sign, joined=None):
    """Measure root contact and concha relief on the exported side profile."""
    crown, chin = max(face), min(face)
    top, bottom = max(ear), min(ear)
    if not chin < bottom < top < crown:
        raise ValueError("耳位超出头部范围")
    attached = 0
    relief = []
    for y, ring in ear.items():
        # Intersect each ear section with the lateral skull wall, independent
        # of the contact graph (a single point is not an adequate ear root).
        wall = sorted((z, sign * x) for x, z in face[min(face, key=lambda h: abs(h - y))] if sign * x > 0)
        side = [(z, sign * x) for x, z in ring]
        offsets = [x - _sample(wall, z) for z, x in side if wall[0][0] < z < wall[-1][0]]
        if offsets and min(offsets) < 0 < max(offsets):
            attached += 1
        if 0.48 < (top - y) / (top - bottom) < 0.61:
            # Compare the outermost skin in three depth bands. The chord
            # removes the pinna's tilt, and the median suppresses single ridges.
            lo, hi = min(side)[0], max(side)[0]
            if hi <= lo:
                raise ValueError("耳廓截面异常")
            bands = [[x for z, x in side if abs((z - lo) / (hi - lo) - t) < 0.044] for t in (0.26, 0.5, 0.74)]
            if all(bands):
                back, centre, front = map(max, bands)
                relief.append((back + front) / 2 - centre)
    if len(relief) < 3:
        raise ValueError("耳窝截面不足")
    return {"root_fraction": round(attached / len(ear) if joined is None else joined, 3), "concha_mm": round(median(relief), 2)}


def arch_height(leg):
    """Sample the lower envelope relative to heel and forefoot, in mm."""
    sole = [(z, y) for y, row in leg.items() if y < 45 for _, z in row]
    back, front = min(z for z, _ in sole), max(z for z, _ in sole)

    def low(a, b):
        return min(y for z, y in sole if a <= (z - back) / (front - back) <= b)

    return round(low(0.36, 0.44) - (low(0, 0.25) + low(0.64, 0.95)) / 2, 2)


def clearances(path, gender):
    parts = sections(path)
    if not {"Eye_L", "Eye_R", "Ear_L", "Ear_R"} <= parts.keys():
        raise ValueError("导出模型缺少双眼或双耳")
    if ("Bandeau" in parts) != (gender == "female"):
        raise ValueError("服装部件与角色设定不符")
    garment = {}
    if "Bandeau" in parts:
        garment["chest"] = penetration(parts["Torso"], parts["Bandeau"])
    if "Shorts" in parts:
        for side,sign in (("L",1),("R",-1)):
            parts["Hem_"+side] = {
                y:[(x,z) for x,z in row if sign*x>=0] for y,row in parts["Shorts"].items()
            }
    for side in ("L", "R"):
        garment[side] = penetration(parts["Leg_" + side], parts["Hem_" + side])
    waist = {y: row + parts["Hem_R"][y] for y, row in parts["Hem_L"].items()}
    garment["waist"] = penetration(parts["Torso"], waist)
    # Mirrored standing limbs must remain on their own side of the sagittal plane.
    gaps = {}
    for group in ("Leg", "Arm", "Toe", "Finger"):
        left, right = [
            min(
                sign * x
                for name, rings in parts.items()
                if name.startswith(group + "_" + side)
                for row in rings.values()
                for x, _ in row
            )
            for side, sign in (("L", 1), ("R", -1))
        ]
        gaps[group] = round(left + right, 2)
    ears = {
        side: ear_metrics(parts["Face"], parts["Ear_" + side], sign, parts.get("Ear_"+side+"_join")) for side, sign in (("L", 1), ("R", -1))
    }
    digits = {}
    for region, prefix in [("hands", "Finger"), ("feet", "Toe")]:
        digits[region] = {}
        for side in ("L", "R"):
            names = [f"{prefix}_{side}{i}" for i in range(5)]
            if not all(parts.get(name) for name in names):
                raise ValueError("缺少手指或脚趾部件")
            digits[region][side] = {
                "count": len(names),
                "min_height_mm": round(min(min(parts[n]) for n in names), 2),
            }
    for side in ("L", "R"):
        digits["feet"][side]["arch_height_mm"] = arch_height(parts["Leg_" + side])
    # The old overlap measure only applies to independent panels.
    upper = sorted(waist, reverse=True)[: len(waist) // 2]
    overlap_mm = min(
        max(x for x, _ in parts["Hem_R"][y]) - min(x for x, _ in parts["Hem_L"][y]) for y in upper
    )
    return {
        "trunk": {"protrusion_mm":garment, **({"fused_shorts":True} if "Shorts" in parts else
                 {"upper_shorts_overlap_mm":round(overlap_mm,2)})},
        "protrusion_mm": garment,
        "midline_gap_mm": gaps,
        "ears": ears,
        **digits,
        **surface_metrics(parts),
    }
