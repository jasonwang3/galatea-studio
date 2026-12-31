"""Bounded edits on Sculta's indexed, metre-space GLB. No external scene or executable."""

import json
import struct

import manifold3d as md
import numpy as np
from PIL import Image, ImageDraw


def attribute(doc, data, index):
    a = doc["accessors"][index]
    v = doc["bufferViews"][a["bufferView"]]
    dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
    width = {"VEC3": 3, "SCALAR": 1}[a["type"]]
    if v.get("byteStride"):
        raise ValueError("修模需要连续顶点缓冲区")
    return np.frombuffer(
        data, dtype, a["count"] * width, v.get("byteOffset", 0) + a.get("byteOffset", 0)
    ).reshape(-1, 3)


def triangles(doc, data, primitive):
    return (
        attribute(doc, data, primitive["attributes"]["POSITION"]).astype(float),
        attribute(doc, data, primitive["indices"]).astype(np.int64),
    )


def normals(v, f):
    a, b, c = v[f.T]
    return np.cross(b - a, c - a)


def remesh(v, f, active):
    """Flip long diagonals in the patch, preserving orientation and the pinned rim."""
    edges = {}
    flips = 0
    for i in np.flatnonzero(active[f].all(axis=1)):
        a, b, c = f[i]
        for _ in range(3):
            edges[a, b] = (i, c)
            a, b, c = b, c, a
    candidates = [
        (a, b, c, d, i, j)
        for (a, b), (i, c) in edges.items()
        if a < b and (b, a) in edges
        for j, d in [edges[b, a]]
        if (c, d) not in edges and (d, c) not in edges
    ]
    if not candidates:
        return 0
    a, b, c, d, i, j = np.array(candidates).T
    old = normals(v, f)
    n = old[i] + old[j]
    left, right = np.cross(v[d] - v[c], v[b] - v[c]), np.cross(v[c] - v[d], v[a] - v[d])
    good = (
        (np.sum((v[a] - v[b]) ** 2, axis=1) > np.sum((v[c] - v[d]) ** 2, axis=1) * 1.12)
        & ((left * n).sum(1) > 0.08 * (n * n).sum(1))
        & ((right * n).sum(1) > 0.08 * (n * n).sum(1))
        & ((old[i] * old[j]).sum(1) > 0)
    )
    used = set()
    for k in np.flatnonzero(good):
        if i[k] in used or j[k] in used or (c[k], d[k]) in edges:
            continue
        f[i[k]], f[j[k]] = (c[k], d[k], b[k]), (d[k], c[k], a[k])
        used.update((i[k], j[k]))
        edges[c[k], d[k]] = edges[d[k], c[k]] = True
        flips += 1
    return flips


def fair(v, f, weight, steps):
    """Jacobi fairing with a feathered boundary. Only touched vertices may move."""
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    mask = weight[a] > 0
    a, b = a[mask], b[mask]
    count = np.maximum(1, np.bincount(a, minlength=len(v)))[:, None]
    for _ in range(steps):
        mean = (
            np.stack([np.bincount(a, x[b], minlength=len(v)) for x in v.T], axis=1)
            / count
        )
        v += 0.5 * weight[:, None] * (mean - v)


CRANIAL = ["Face", "Ear_L", "Ear_R", "FaceSill_L", "FaceSill_R"]


def seam_bands(v, f, cuts, fit):
    """Regularise the true boolean cuts. Radius in edge rings, not world Y."""
    fields = []
    for label, control, radius, steps in (
        ("neck", "neck_fair", 13, 48),
        ("ears", "root_fair", 10, 34),
        ("lids", "lid_fair", 5, 8),
    ):
        if not cuts[label].any():
            raise ValueError("头颈耳睑连接不完整")
        gain = fit.get(control, 1)
        ring = np.where(cuts[label], 0, 100)
        for _ in range(int(np.ceil(radius * gain))):
            np.minimum.at(ring, f.ravel(), np.repeat(ring[f].min(1) + 1, 3))
        w = np.clip(1 - ring / (radius * gain), 0, 1)
        w = w * w * (3 - 2 * w)
        if label == "neck":
            # Tiny triangles on the tip of the chin can be topologically
            # close to the neck. Pin the entire cap before edge flips too.
            # Measure from the actual anterior end of the cut.
            front = v[cuts[label], 2].max()
            fade = np.clip((front + 0.014 - v[:, 2]) / 0.018, 0, 1)
            w *= fade * fade * (3 - 2 * fade)
        fields.append((w, round(steps * gain)))
    return fields


def fuse(inputs, strength, shorts, digits=None, cranial=None):
    bodies = []
    for v, f in inputs:
        src = md.Mesh64(v, f.astype(np.uint64))
        if digits is not None:
            # Sculta splits the normal fan at sharp caps. Weld coincident
            # boundary copies before cutting the webs, then check the solid.
            src.merge()
        solid = md.Manifold(src).as_original()
        if solid.status() != md.Error.NoError or solid.is_empty():
            raise ValueError("输入网格不可融合")
        bodies.append(solid)
    solid = md.Manifold.batch_boolean(bodies, md.OpType.Add)
    if (
        solid.status() != md.Error.NoError
        or solid.genus() != 0
        or len(solid.decompose()) != 1
    ):
        raise ValueError("融合区域未形成单一闭合曲面")
    mesh = solid.to_mesh64()
    v, f = mesh.vert_properties.copy(), mesh.tri_verts.astype(np.int64)
    # Track provenance for hand cameras, thumb baking and the clothing tests.
    owner = np.zeros(len(v), dtype=int)
    border = np.zeros(len(v), dtype=bool)
    ids = [s.original_id() for s in bodies]
    cuts = {key: np.zeros(len(v), bool) for key in ("neck", "ears", "lids")}
    first = len(inputs) - len(CRANIAL) + 1
    for start, end, src in zip(
        mesh.run_index, mesh.run_index[1:], mesh.run_original_id
    ):
        ix = f[start // 3 : end // 3].ravel()
        current = ids.index(src) + 1
        shared = ix[(owner[ix] != 0) & (owner[ix] != current)]
        if cranial is not None:
            source = np.maximum(owner[shared], current)
            cuts["neck"][shared[source == first]] = True
            cuts["ears"][shared[(source > first) & (source <= first + 2)]] = True
            cuts["lids"][shared[source > first + 2]] = True
            shared = shared[source < first]
        border[shared] = True
        owner[ix] = current
    if not border.any():
        raise ValueError("没有可重建的交界环")
    # Grow a geodesic band around cut edges. Do not diffuse across the axilla.
    distance = np.where(border, 0, 100)
    radius = round((9 if shorts else 13) * strength)
    for _ in range(radius):
        np.minimum.at(distance, f.ravel(), np.repeat(distance[f].min(1) + 1, 3))
    weight = np.clip(1 - distance / radius, 0, 1)
    if digits is not None:
        # Shoulder and digit cuts must not use the same diffusion length.
        local = np.ones(len(v), bool) if len(inputs) == 6 else v[:, 1] < 1.05
        weight[local] = np.clip(1 - distance[local] / (6 * digits), 0, 1)
        if np.any(np.bincount(owner, minlength=len(inputs) + 1)[1:] == 0):
            raise ValueError("指趾融合丢失部件")
    if shorts:
        # Lock the waistband plane and the two free hems.
        weight *= np.clip((v[:, 1].max() - v[:, 1]) / 0.008, 0, 1)
        weight *= np.clip((v[:, 1] - v[:, 1].min()) / 0.014, 0, 1)
    initial = v.copy()
    changes = 0
    for steps in (4, 8, round((13 if shorts else 32) * strength)):
        changes += remesh(v, f, weight > 0)
        if digits is None:
            fair(v, f, weight, steps)
        else:
            short = min(steps, round(5 * digits))
            fair(v, f, weight, short)
            if steps > short and not local.all():
                fair(v, f, weight * ~local, steps - short)
    if cranial is not None:
        bands = seam_bands(v, f, cuts, cranial)
        # All cuts share indexed vertices. Keep the mobile eyelid band
        # narrow and preserve the pinna while relaxing the deeper nape.
        for w, steps in bands:
            for count in (steps // 4, steps // 3, steps - steps // 4 - steps // 3):
                changes += remesh(v, f, w > 0)
                fair(v, f, w, count)
        welded = md.Manifold(md.Mesh64(v, f.astype(np.uint64)))
        if (
            welded.status() != md.Error.NoError
            or welded.genus() != 0
            or len(welded.decompose()) != 1
        ):
            raise ValueError("融合后出现非闭合或非流形接缝")
    stats = {
        "cut_vertices": int(border.sum()),
        "flips": changes,
        "displacement_mm": round(
            float(np.linalg.norm(v - initial, axis=1).max()) * 1000, 3
        ),
    }
    if cranial is not None:
        stats["shared_cuts"] = {k: int(vs.sum()) for k, vs in cuts.items()}
        stats["cut_vertices"] += sum(stats["shared_cuts"].values())
    # Stable contiguous vertex groups, with one shared set of indices at each cut.
    order = np.argsort(owner, kind="stable")
    return v[order], np.argsort(order)[f], np.bincount(owner)[1:].tolist(), stats


def fit_nape(body, face, gain):
    """Flare the last neck rings into the actual underside of the skull.
    Condition the two operands before cutting; lock the measured facial silhouette.
    """
    v, f = body
    head, tris = face
    # A sharp cap can split identical positions into distinct normal fans.
    surface = md.Mesh64(head, tris.astype(np.uint64))
    surface.merge()
    skull = md.Manifold(surface)
    if skull.status() != md.Error.NoError or skull.is_empty():
        raise ValueError("头部网格未闭合，无法定位颌颈交界面")
    chin, crown = head[:, 1].min(), head[:, 1].max()
    height = crown - chin
    original = v.copy()
    active = np.zeros(len(v), bool)
    for i in np.flatnonzero(v[:, 1] > chin - 0.085 * height):
        x, y, z = v[i]
        hit = skull.ray_cast((x, chin - height * 0.1, z), (x, crown, z))
        if not hit:
            continue
        # Signed gap to the first ventral surface, not a fixed neck height.
        gap = (hit[0].position[1] - y) / height
        if -0.11 < gap < 0.14:
            radius = np.hypot(x, z)
            roll = np.clip((0.14 - gap) / 0.17, 0, 1)
            fade = np.clip((gap + 0.11) / 0.08, 0, 1)
            support = np.clip((0.24 - z / height) / 0.19, 0.12, 1)
            flare = 0.032 * gain * height * roll**2 * fade**2 * (3 - 2 * fade) * support
            v[i, [0, 2]] *= 1 + flare / max(0.001, radius)
            active[i] = True
    if not active.any():
        raise ValueError("无法确定颌颈交界面")
    flips = remesh(v, f, active)
    fair(v, f, active.astype(float) * 0.38, 3)
    return {
        "vertices": int(active.sum()),
        "flips": flips,
        "displacement_mm": round(
            float(np.linalg.norm(v - original, axis=1).max()) * 1000, 3
        ),
    }


def ease(a):
    a = np.clip(a, 0, 1)
    return a * a * (3 - 2 * a)


def posterior_profile(v, f, counts, names, fit):
    """Fair the radius of actual posterior meridians, independent of tessellation."""
    start = sum(counts[: names.index("Face")])
    skull = v[start : start + counts[names.index("Face")]]
    chin = skull[:, 1].min()
    h = np.ptp(skull[:, 1])
    x, y, z = v.T
    angle = np.degrees(np.arctan2(x, -z))
    t = (y - chin) / h
    radius = np.hypot(x, z)
    # Lock the front jaw, lateral cartilage and neck shaft.
    influence = (
        ease((t + 0.12) / 0.18) * ease((0.45 - t) / 0.16) * ease((77 - abs(angle)) / 23)
    )
    influence *= ease((0.302 * h - abs(x)) / (0.09 * h))
    mask = np.flatnonzero(influence > 0)
    if not len(mask):
        raise ValueError("无法定位后颈")
    solid = md.Manifold(md.Mesh64(v, f.astype(np.uint64)))
    bearings = np.arange(-80, 81, 4)
    levels = np.linspace(-0.25, 0.61, 173)
    rays = np.empty((len(bearings), len(levels)))
    for i, deg in enumerate(bearings):
        direction = np.array([np.sin(np.radians(deg)), 0, -np.cos(np.radians(deg))])
        for j, a in enumerate(levels):
            origin = np.array([0.0, chin + h * a, 0.0])
            # First exit from centre excludes the free pinna.
            hit = solid.ray_cast(origin, origin + 0.72 * h * direction)
            if not hit:
                raise ValueError("后颈射线未命中")
            rays[i, j] = direction @ hit[0].position
    # Smooth at a fixed fraction of skull height. The target includes
    # the low-frequency occiput; do not diffuse onto the anterior face.
    width = 0.072 * fit.get("nape_span", 1)
    k = np.exp(-0.5 * ((levels[:, None] - levels[None, :]) / width) ** 2)
    smooth = rays @ (k / k.sum(1, keepdims=True)).T
    delta = smooth - rays
    j = np.interp(t[mask], levels, np.arange(len(levels)))
    i = (angle[mask] + 80) / 4
    a, b = i.astype(int), j.astype(int)
    d = (1 - i + a) * ((1 - j + b) * delta[a, b] + (j - b) * delta[a, b + 1]) + (
        i - a
    ) * ((1 - j + b) * delta[a + 1, b] + (j - b) * delta[a + 1, b + 1])
    shift = (
        influence[mask] * fit.get("nape_fill", 1) * np.clip(d, -0.028 * h, 0.028 * h)
    )
    v[mask[:, None], [0, 2]] *= (1 + shift / radius[mask])[:, None]
    return round(float(abs(shift).max()) * 1000, 3)


def dorsal_profile(v, f, fit):
    """Spread the dorsal drop over the metatarsals; preserve the plantar pads."""
    x, y, z = v.T.copy()
    weight = (
        ease((z - 0.061) / 0.055)
        * ease((y - 0.003) / 0.013)
        * ease((0.072 - y) / 0.034)
    )
    # The high forefoot ends too far forward and the thin pads too low.
    # Shear the upper flank rearward, then compress the height gradient.
    dz = -0.010 * ease((y - 0.019) / 0.018) * fit.get("instep_slope", 1) * weight
    lift = 0.0036 * np.exp(-(((y - 0.017) / 0.009) ** 2)) * fit.get("toe_cushion", 1)
    drop = 0.0042 * np.exp(-(((y - 0.037) / 0.011) ** 2)) * fit.get("instep_slope", 1)
    v[:, 2] += dz
    v[:, 1] += weight * (lift - drop)
    # Relax only the dorsal web; lock the distal silhouettes, sole and
    # interdigital spaces. No new faces or bridges across the free toes.
    band = (
        ease((z - 0.079) / 0.029)
        * ease((0.146 - z) / 0.023)
        * ease((y - 0.011) / 0.012)
        * ease((0.051 - y) / 0.026)
    )
    fair(v, f, band * 0.62, round(11 * fit.get("dorsal_web", 1)))
    return round(float(np.max(abs(dz))) * 1000, 3)


def check_patch_spacing(points, active, proposed):
    """Check in the exported float32 space. Include nonadjacent pairs across a fold."""
    if not np.isfinite(proposed).all():
        raise ValueError("局部修复包含无效坐标")
    trial = points.astype(np.float32)
    trial[active] = proposed
    ids = np.flatnonzero(active)
    lo, hi = trial[ids].min(0)-.000012, trial[ids].max(0)+.000012
    nearby = np.flatnonzero(((trial >= lo) & (trial <= hi)).all(1))
    distances = np.linalg.norm(trial[ids,None] - trial[None,nearby], axis=2)
    distances[ids[:,None] == nearby] = np.inf
    closest = float(distances.min())
    if closest < .000012:
        raise ValueError(f"耳根修复会挤压顶点，最近间距 {closest*1e6:.2f} 微米，停止导出")
    return closest


def _spread_patch(points, active, proposal):
    """Project short edge and non-neighbour distances without moving the boundary."""
    old = points[active]
    fixed = points[~active]
    # Include nearby pinned vertices, even on the opposite side of a thin fold.
    lo = np.minimum(old.min(0), proposal.min(0)) - .0002
    hi = np.maximum(old.max(0), proposal.max(0)) + .0002
    fixed = fixed[((fixed >= lo) & (fixed <= hi)).all(1)]
    n = len(old)
    trial = proposal.copy()
    for _ in range(16):
        delta = trial[:, None] - np.concatenate((trial, fixed))[None, :]
        length = np.linalg.norm(delta, axis=2)
        np.fill_diagonal(length, np.inf)
        if length.min() < 1e-12:
            raise ValueError("耳根修复存在重合点，无法确认分离方向")
        if length.min() >= .0000249:
            break
        # Equal and opposite corrections for free pairs, full correction
        # on the movable end of a pair straddling the pinned boundary.
        scale = np.maximum(.000025 / length - 1, 0)
        scale[:, :n] *= .5
        trial += (delta*scale[:, :, None]).sum(1)
    return trial


def _ear_crossings(v, f, labels, side):
    """Use the exporter's transverse test on the current float32 seam, before UVs."""
    from bridge import NODE, ROOT
    import shutil
    import subprocess

    ear = v[labels == side]
    if not len(ear):
        raise ValueError("耳根修复缺少耳廓网格")
    # Include both sides of the join and any face extending into its AABB.
    coords = v[f]
    lo, hi = ear.min(0)-.002, ear.max(0)+.002
    subset = f[((coords.max(1)>=lo) & (coords.min(1)<=hi)).all(1)]
    ids, local = np.unique(subset.ravel(), return_inverse=True)
    node = NODE if NODE.is_file() else shutil.which("node")
    script = ROOT / "review_render.cjs" if NODE.is_file() else ROOT / "scripts/review_render.cjs"
    if not node or not script.is_file():
        raise ValueError("缺少耳根自交检查器")
    buf = v[ids].astype("<f4").tobytes() + local.astype("<u4").tobytes()
    result = subprocess.run([node,script,"--seam",str(len(ids))],input=buf,capture_output=True,timeout=15)
    if result.returncode:
        raise ValueError("耳根修复无法可靠核实自交范围")
    return [ids[pair] for pair in json.loads(result.stdout)]


def _short_pairs(v, vertices, distance=.000012):
    """Enumerate close pairs in a narrow sweep around the shared cut."""
    order = vertices[np.argsort(v[vertices, 1])]
    points = v[order].astype(np.float32).astype(float)
    end = np.searchsorted(points[:,1],points[:,1]+distance)
    lengths = end-np.arange(len(order))-1
    i = np.repeat(np.arange(len(order)), lengths)
    j = np.arange(len(i)) - np.repeat(np.cumsum(lengths)-lengths,lengths) + i + 1
    short = np.linalg.norm(points[i]-points[j],axis=1) < distance
    return np.column_stack([order[i[short]], order[j[short]]])


class _NoSafeCollapse(ValueError):
    """No oriented edge can be retired in this ear-side fan."""


def _simplify_ear(v, f, labels, side, pairs):
    """Retire compressed interior ear vertices only on a legal two-manifold edge."""
    if len(pairs)>32:
        raise ValueError("耳根修复发现大面积挤压，停止局部操作")
    kept = np.ones(len(v), dtype=bool)
    original = f
    for a, b in pairs[np.argsort(np.linalg.norm(v[pairs[:,0]]-v[pairs[:,1]],axis=1))]:
        if not (kept[a] and kept[b]):
            continue
        options = []
        for drop in (a,b):
            if labels[drop] != side:
                continue
            fan = f[(f==drop).any(1)]
            link = set(fan.ravel()) - {drop}
            for to in sorted(link):
                distance = np.linalg.norm(v[to]-v[drop])
                if labels[to] != side or distance>.00012:
                    continue
                incident = (fan==to).any(1)
                opposite = set(fan[incident].ravel()) - {drop,to}
                # Link condition excludes pinches, duplicate triangles and open cuts.
                around = f[(f==to).any(1)]
                if (incident.sum()!=2 or len(opposite)!=2 or
                        link.intersection(around.ravel())- {to} != opposite):
                    continue
                src = fan[~incident]
                new = np.where(src==drop,to,src)
                old_n, new_n = normals(v,src),normals(v,new)
                old_a, new_a = (np.linalg.norm(t,axis=1) for t in (old_n,new_n))
                if np.any(new_a<np.maximum(old_a*.08,1e-13)):
                    continue
                align = np.sum(new_n*old_n,axis=1)/(new_a*old_a)
                if align.min() <= 0:
                    continue
                options.append((distance*(2-align.min()),int(drop),int(to)))
        if not options:
            raise _NoSafeCollapse("耳根修复未找到保持方向及流形的短边")
        _, drop, to = min(options)
        f = f[~((f==drop).any(1)&(f==to).any(1))]
        f[f==drop] = to
        kept[drop] = False
    remap = kept.cumsum()-1
    out, faces = v[kept],remap[f]
    if (len(original)-len(faces)!=2*sum(~kept) or
            len(np.unique(np.sort(faces,axis=1),axis=0))!=len(faces)):
        raise ValueError("耳根修复改变了曲面拓扑")
    solid=md.Manifold(md.Mesh64(out,faces.astype(np.uint64)))
    if solid.status()!=md.Error.NoError or solid.genus()!=0 or len(solid.decompose())!=1:
        raise ValueError("耳根修复未形成单一闭合流形")
    return out, faces, labels[kept]


def _cut_rim(f, labels, side):
    seam = (labels[f] == side).any(1) & (labels[f] == "Face").any(1)
    rim = np.unique(f[seam])
    if not len(rim):
        raise ValueError("耳根修复未找到共用切口")
    for _ in range(2):
        rim = np.unique(f[np.isin(f, rim).any(1)])
    return rim


def _separate_zones(v, f, labels, pairs):
    """Treat distant short pairs as distinct patches, never enlarge a cut."""
    if len(pairs) > 32:
        raise ValueError("耳根修复发现大面积挤压，停止局部操作")
    seeds = np.unique(pairs)
    groups = []
    while len(seeds):
        group = seeds[:1]
        seeds = seeds[1:]
        while len(seeds):
            distances = np.linalg.norm(v[seeds,None]-v[None,group],axis=2)
            linked = distances.min(axis=1) < .002
            if not linked.any():
                break
            group = np.concatenate((group, seeds[linked]))
            seeds = seeds[~linked]
        active = np.zeros(len(v), dtype=bool)
        active[group] = True
        groups.append(_relax_cut(v, f, labels, active, separate_only=True))
    return dict(zones=groups, close_pairs=len(pairs),
                max_mm=max(g["max_mm"] for g in groups),
                min_spacing_um=min(g["min_spacing_um"] for g in groups))


def repair_ear_seams(v, f, counts, names):
    """Re-diagnose each ear on every build. Never replay stale vertex IDs."""
    labels = np.repeat(names, counts)
    audit = {}
    for side in ("Ear_L", "Ear_R"):
        rim = _cut_rim(f, labels, side)
        pairs = _short_pairs(v, rim)
        collisions = _ear_crossings(v, f, labels, side)
        record = audit[side] = dict(crossings=len(collisions), compressed=len(pairs))
        # Leave margin for a downstream importer welding nearby points in
        # three axes. Merely exceeding the 12 µm Euclidean minimum is not enough.
        near = _short_pairs(v, rim, .000018)
        if not collisions and not len(near):
            continue
        seed = np.unique(np.concatenate([pairs.ravel(), *collisions]))
        if not np.isin(seed, rim).all() or not set(labels[seed]) <= {"Face",side}:
            raise ValueError("耳根修复交点跨出共用接缝，停止自动调整")
        stats = None
        if len(pairs) and not collisions:
            old_size = len(v)
            try:
                v, f, labels = _simplify_ear(v, f, labels, side, pairs)
            except _NoSafeCollapse:
                # Opposite sides of the cut must retain their own material.
                # Fall through to a small separation with fixed connectivity.
                pass
            else:
                rim = _cut_rim(f, labels, side)
                stats = dict(method="edge-collapse", removed_vertices=old_size-len(v))
        if collisions:
            active = np.zeros(len(v), dtype=bool)
            active[seed] = True
            v = v.copy()
            stats = _relax_cut(v, f, labels, active)
            stats["method"] = "constrained-fairing"
        near = _short_pairs(v, rim, .000018)
        if len(near):
            v = v.copy()
            clearance = _separate_zones(v, f, labels, near)
            if stats is None:
                stats = dict(clearance, method="pinned-separation")
            else:
                stats["clearance"] = clearance
        if _ear_crossings(v, f, labels, side) or len(_short_pairs(v, rim, .000018)):
            raise ValueError("耳根修复后仍有自交或顶点过近，停止导出")
        record.update(stats, remaining_crossings=0, remaining_compressed=0)
    return v, f, [int(np.count_nonzero(labels==name)) for name in names], audit


def untangle_ear(v, f, counts, names, hits):
    """Relax a folded ear cut in place, pinning the complete boundary and UV ownership."""
    if not hits or len(hits)>8 or any(h["name"]!="Face" for h in hits):
        raise ValueError("未定位到小范围耳根切口")
    labels = np.repeat(names, counts)
    active = np.zeros(len(v), bool)
    for hit in hits:
        indices = []
        for point in hit["points"]:
            distance = np.linalg.norm(v-point, axis=1)
            k = int(distance.argmin())
            if distance[k] > 2e-7:
                raise ValueError("交点与重建顶点不一致")
            indices.append(k)
        if len(set(indices))!=6 or len(indices)!=6:
            raise ValueError("交点证据不完整")
        for tri in (indices[:3],indices[3:]):
            if not np.isin(f,tri).all(1).any():
                raise ValueError("交点与三角面不一致")
        active[indices] = True
    regions = set(labels[active])
    if regions not in ({"Face","Ear_L"},{"Face","Ear_R"}):
        raise ValueError("交点不在单侧耳根与颅侧的共用切口")
    return _relax_cut(v, f, labels, active)


def _cut_support(v, f, labels, seeds):
    """Use a complete one-ring if the second ring exceeds the physical budget."""
    active=seeds.copy()
    if not active.any():
        raise ValueError("耳根修复缺少切口证据")
    for radius in (1,2):
        larger=active.copy()
        larger[f[active[f].any(1)].ravel()]=True
        if radius==2 and (larger.sum()>220 or np.ptp(v[larger],axis=0).max()>.016):
            radius=1
            break
        active=larger
    regions = set(labels[active])
    if active.sum()>220 or regions not in ({"Face", "Ear_R"}, {"Face", "Ear_L"}):
        raise ValueError("待修区域越界")
    if np.max(np.ptp(v[active],axis=0))>.016:
        raise ValueError("耳根切口范围过大")
    return active,radius


def _relax_cut(v, f, labels, active, *, separate_only=False):
    # One screened solve. Keep every collision seed and pin the outer rim.
    active,radius=_cut_support(v,f,labels,active)
    regions=set(labels[active])
    patch = f[active[f].any(1)]
    old = v[active].copy()
    start, end = patch.ravel(),patch[:,[1,2,0]].ravel()
    use = active[start]
    start,end=start[use],end[use]
    rows = np.cumsum(active)-1
    matrix = np.diag(np.bincount(rows[start])).astype(float)
    internal = active[end]
    np.add.at(matrix,(rows[start[internal]],rows[end[internal]]),-1)
    rhs = np.zeros_like(old)
    np.add.at(rhs, rows[start[~internal]], v[end[~internal]])
    # Screened Laplacian: pin each centre to a fraction of the original
    # one-ring so high-valence vertices cannot attract a whole triangle fan.
    anchor = .18 * np.diag(matrix)
    proposal = np.linalg.solve(matrix + np.diag(anchor),rhs + anchor[:,None]*old)
    proposal = _spread_patch(v, active, old if separate_only else proposal)
    shift = float(np.max(np.linalg.norm(proposal-old,axis=1)))
    if not np.isfinite(shift) or shift > .002:
        raise ValueError("耳根修复超出位移限制")
    spacing = check_patch_spacing(v, active, proposal)
    trial = v.copy()
    trial[active] = proposal.astype(np.float32)
    if separate_only and (shift > .00004 or np.any(
            np.sum(normals(v,patch)*normals(trial,patch),axis=1) <= 0)):
        raise ValueError("耳根修复无法保持挤压区三角面朝向")
    original_area = np.linalg.norm(normals(v,patch),axis=1)
    area = np.linalg.norm(normals(trial,patch),axis=1)
    if (area < np.maximum(1e-13, original_area*.08)).any():
        raise ValueError("耳根修复造成局部三角面过度压缩")
    # The patch cannot change edge ownership, incidence or winding. Test
    # the oriented half edges including the interface to the locked rim.
    edges = np.column_stack((patch.ravel(),patch[:,[1,2,0]].ravel()))
    edges = edges[active[edges].any(1)]
    directed, counts = np.unique(edges, axis=0, return_counts=True)
    if not (counts==1).all() or not np.array_equal(directed,np.unique(edges[:,::-1],axis=0)):
        raise ValueError("耳根修复发现非流形边或绕向错误")
    v[active] = proposal
    return dict(region=sorted(map(str,regions)), rings=radius, vertices=int(active.sum()), max_mm=round(shift*1000,4),
                min_spacing_um=round(spacing*1e6,2))


def inspect_ear_cut(path, hits):
    """Check a prior GLB in memory only. No edits to evidence or accepted files."""
    data=path.read_bytes()
    size=struct.unpack_from("<I",data,12)[0]
    doc=json.loads(data[20:20+size])
    face=next(m for m in doc["meshes"] if m["name"]=="Face")
    regions=face["extras"]["regions"]
    v,f=triangles(doc,memoryview(data)[28+size:],face["primitives"][0])
    return untangle_ear(v,f,list(regions.values()),list(regions),hits)


def fuse_lips(pieces):
    """Join both vermilion lobes before head welding. Limit diffusion to lip cuts."""
    bodies=[]
    for v,f in pieces:
        src=md.Mesh64(v, f.astype(np.uint64))
        src.merge()
        solid=md.Manifold(src).as_original()
        if solid.status()!=md.Error.NoError or solid.is_empty():
            raise ValueError("唇面输入不是闭合实体")
        bodies.append(solid)
    result=md.Manifold.batch_boolean(bodies,md.OpType.Add)
    if result.status()!=md.Error.NoError or result.genus()!=0 or len(result.decompose())!=1:
        raise ValueError("唇面无法连续融合")
    mesh=result.to_mesh64()
    v,f=mesh.vert_properties.copy(),mesh.tri_verts.astype(np.int64)
    source={body.original_id():i for i,body in enumerate(bodies)}
    bits=np.zeros(len(v),np.int32)
    for start,end,tag in zip(mesh.run_index,mesh.run_index[1:],mesh.run_original_id):
        bits[f[start//3:end//3].ravel()] |= 1<<source[tag]
    counts=[int(np.count_nonzero(bits==i)) for i in [2,4]]
    seam=(bits & (bits-1))!=0
    if min(counts)<8 or not seam.any():
        raise ValueError("唇峰或下唇未保留")
    dist=np.where(seam,0,100)
    for _ in range(5):
        np.minimum.at(dist,f.ravel(),np.repeat(dist[f].min(1)+1,3))
    t=np.clip(1-dist/5,0,1)
    weights=t*t*(3-2*t)
    start=v.copy()
    flips=0
    for n in (3,4,5):
        flips+=remesh(v,f,weights>0)
        fair(v,f,weights,n)
    proof=dict(sources=["Face","FaceVermilion","FaceLip"],interior=counts,
               shared=int(seam.sum()),flips=flips,max_mm=round(float(np.linalg.norm(v-start,axis=1).max()*1000),4))
    return (v,f),proof


def rebuild(doc, data, add_buffer, fit, detail=False, lip_join=False, lip_planes=False):
    def store(arr, indices=False):
        arr = arr.astype("<u4" if indices else "<f4")
        a = {
            "bufferView": add_buffer(arr.tobytes(), 34963 if indices else 34962),
            "count": arr.size if indices else len(arr),
            "componentType": 5125 if indices else 5126,
            "type": "SCALAR" if indices else "VEC3",
        }
        if not indices:
            a.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        doc["accessors"].append(a)
        return len(doc["accessors"]) - 1

    meshes = {m["name"]: m for m in doc["meshes"]}
    results = {}
    upper = ["Torso", "Arm_L", "Arm_R"]
    groups = [
        ("Torso", upper, "shoulder", None),
        ("Shorts", ["Hem_L", "Hem_R"], "seam", None),
    ]
    if detail:
        upper.extend(f"Finger_{side}{i}" for side in "LR" for i in range(5))
        upper.extend(CRANIAL)
        groups[0] = ("Face", upper, "shoulder", fit.get("web_fair", 1))
        for side in "LR":
            leg = "Leg_" + side
            toes = [f"Toe_{side}{i}" for i in range(5)]
            groups.append((leg, [leg, *toes], "toe_fair", fit.get("toe_fair", 1)))
    for label, names, key, digits in groups:
        pieces = [
            triangles(doc, data, meshes.pop(name)["primitives"][0]) for name in names
        ]
        unified = detail and label == "Face"
        if unified:
            if lip_join:
                i=names.index("Face")
                lips=[triangles(doc,data,meshes.pop(key)["primitives"][0])
                      for key in ("FaceVermilion","FaceLip")]
                pieces[i],results["lips"]=fuse_lips([pieces[i],*lips])
            head = pieces[names.index("Face")]
            results["nape"] = fit_nape(pieces[0], head, fit.get("nape_roll", 1))
        v, f, counts, stats = fuse(
            pieces, fit.get(key, 1), label == "Shorts", digits, fit if unified else None
        )
        if unified:
            if lip_planes and lip_join:
                import static_registration as registration
                stats["lip_planes"]=registration.lip_planes(v,np.repeat(names,counts),
                    trace=lip_planes if isinstance(lip_planes,dict) else None)
            stats["posterior_shift_mm"] = posterior_profile(v, f, counts, names, fit)
            v, f, counts, stats["ear_seams"] = repair_ear_seams(v, f, counts, names)
            import neck_join
            v, f, counts, join = neck_join.repair(v, f, counts, names)
            if join:
                stats["chin_neck"] = join
        elif label.startswith("Leg_"):
            stats["forefoot_shift_mm"] = dorsal_profile(v, f, fit)
        stats["sources"] = names
        n = np.zeros_like(v)
        np.add.at(n, f.ravel(), np.repeat(normals(v, f), 3, axis=0))
        length = np.linalg.norm(n, axis=1)
        if not np.all(length > 0):
            raise ValueError("融合后法线退化")
        p = {
            "attributes": {"POSITION": store(v), "NORMAL": store(n / length[:, None])},
            "indices": store(f, True),
        }
        regions = dict(zip(names, counts, strict=True)) if label != "Shorts" else {}
        meshes[label] = {
            "name": label,
            "primitives": [p],
            "extras": {"regions": regions},
        }
        results[label] = stats
    doc["meshes"] = list(meshes.values())
    doc["nodes"] = [{"mesh": i, "name": name} for i, name in enumerate(meshes)]
    doc["scenes"][0]["nodes"] = list(range(len(meshes)))
    return results


def tangent_frame(doc, data, primitive, coords):
    """Area-weighted UV derivatives orthogonalised to shared skin normals."""
    v, f = triangles(doc, data, primitive)
    n = attribute(doc, data, primitive["attributes"]["NORMAL"]).astype(float)
    uv = np.frombuffer(coords, dtype="<f4").astype(float).reshape(-1, 2)
    a, b, c = f.T
    p, q = v[b] - v[a], v[c] - v[a]
    (du, dv), (eu, ev) = (uv[b] - uv[a]).T, (uv[c] - uv[a]).T
    det = du * ev - dv * eu
    area = np.linalg.norm(np.cross(p, q), axis=1)

    def accumulate(direction):
        length = np.linalg.norm(direction, axis=1)
        weight = np.where(
            abs(det) > 1e-12, area * np.sign(det) / np.maximum(1e-15, length), 0
        )
        result = np.zeros_like(v)
        np.add.at(result, f.ravel(), np.repeat(direction * weight[:, None], 3, axis=0))
        return result

    t = accumulate(p * ev[:, None] - q * dv[:, None])
    b = accumulate(q * du[:, None] - p * eu[:, None])
    t -= n * np.sum(n * t, axis=1, keepdims=True) / np.sum(n * n, axis=1, keepdims=True)
    flat = np.linalg.norm(t, axis=1) < 1e-12
    t[flat] = np.cross(n[flat], np.eye(3)[np.argmin(abs(n[flat]), axis=1)])
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    sign = np.where(np.sum(np.cross(n, t) * b, axis=1) < 0, -1, 1)
    return np.column_stack((t, sign)).astype("<f4").tobytes()


def projection(path, angle, mm, floor):
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, data = json.loads(raw[20 : 20 + size]), memoryview(raw)[28 + size :]
    picture = Image.new("RGB", (600, 1024), "white")
    draw = ImageDraw.Draw(picture)
    a = np.deg2rad(angle)
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            v, f = triangles(doc, data, p)
            x, y, z = v.T * (1000 / mm)
            pts = np.rint(
                np.column_stack([300 + x * np.cos(a) + z * np.sin(a), floor - y])
            ).astype(int)
            for tri in pts[f].reshape(-1, 6).tolist():
                draw.polygon(tri, fill="black")
    return picture


def garment_sections(doc, data, primitive):
    """Intersect real triangle edges with horizontal planes after fairing."""
    v, f = triangles(doc, data, primitive)
    a, b = v[f.ravel()] * 1000, v[f[:, [1, 2, 0]].ravel()] * 1000
    lo, hi = a[:, 1].min(), a[:, 1].max()
    rows = {}
    for y in np.linspace(lo + 1e-5, hi - 1e-5, 1 + int(hi - lo)):
        mask = (a[:, 1] <= y) & (b[:, 1] > y)
        start = a[mask]
        delta = b[mask] - start
        hits = start + delta * ((y - start[:, 1]) / delta[:, 1])[:, None]
        rows[round(y, 3)] = hits[:, [0, 2]].tolist()
    return rows
