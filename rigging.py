"""Rebuild loft loops, quadrangulate transition patches, then bind a Y-up metre-space rig."""

import json
import contextlib
from hashlib import sha256
import struct
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def unpack(raw):
    size = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + size]), memoryview(raw)[28 + size :]


def read(doc, buf, i):
    a = doc["accessors"][i]
    b = doc["bufferViews"][a["bufferView"]]
    if b.get("byteStride"):
        raise ValueError("绑定要求连续的顶点缓冲区")
    start = b.get("byteOffset", 0) + a.get("byteOffset", 0)
    width = {"VEC2": 2, "VEC3": 3, "VEC4": 4, "SCALAR": 1, "MAT4": 16}[a["type"]]
    return np.frombuffer(
        buf, {5126: "<f4", 5123: "<u2", 5125: "<u4"}[a["componentType"]], a["count"] * width, start
    ).reshape(-1, width)


def curves(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def band(values, center, radius):
    return curves(0.5 + 0.5 * (values - center) / radius)


def loft_loops(v, f):
    # On a regular Sculta loft each meridian strip uses two consecutive
    # triangles per cell. Recover loops before the planar cap tessellator.
    size = (
        np.median(np.unique(v[:, 1], return_counts=True)[1]).astype(int)
        if len(np.unique(v[:, 1])) < len(v) // 5
        else np.unique(v[:, 1], return_counts=True)[1].max()
    )
    if size < 4 or size % 2 or len(v) % size:
        return None
    count = 2 * (len(v) - size)
    t = f[:count].reshape(-1, 6)
    if not np.array_equal(t[:, [0, 2]], t[:, [3, 4]]):
        return None
    q = t[:, [0, 1, 2, 5]]
    loops = []
    a = q.ravel()
    b = np.roll(q, -1, axis=1).ravel()
    boundary = ~np.isin(a * len(v) + b, b * len(v) + a, kind="sort")
    link = dict(zip(b[boundary].tolist(), a[boundary].tolist()))
    if len(link) != size * 2 or set(link) != set(link.values()):
        return None
    while link:
        current = min(link)
        loop = []
        while current in link:
            loop.append(current)
            current = link.pop(current)
        if len(loop) != size or current != loop[0]:
            return None
        loops.append(loop)
    caps = []
    for i, loop in enumerate(loops):
        caps.extend([[len(v) + i, loop[k], loop[k + 1], loop[(k + 2) % size]] for k in range(0, size, 2)])

    def interp(x):
        return np.vstack((x, x[loops].mean(1)))

    return np.vstack((q, caps)), interp, len(q)


def quadrangulate(v, f):
    """Recover the natural horizontal rings. Use the same edge midpoints on
    both sides of every patch boundary, including poles and Boolean cuts."""
    # Match opposite half-edges. Reject cracks, repeated edges and reversed faces.
    a = f.ravel()
    b = f[:, [1, 2, 0]].ravel()
    c = f[:, [2, 0, 1]].ravel()
    h = a * len(v) + b
    seq = h.argsort()
    twin = np.empty_like(a)
    twin[seq] = (b * len(v) + a).argsort()
    if not (np.array_equal(a, b[twin]) and np.array_equal(b, a[twin])) or (np.diff(h[seq]) == 0).any():
        raise ValueError("四边面重建发现未配对边")
    side = np.flatnonzero(a < b)
    edge_id = np.empty_like(a)
    edge_id[side] = edge_id[twin[side]] = np.arange(len(side))
    other = c[twin]
    y = v[:, 1]
    # A strip cell has two horizontal edges at different heights. Distinguish
    # its diagonal from its meridian by the midpoint parallelogram error.
    ok = (y[a] != y[b]) & (((y[a] == y[c]) & (y[b] == y[other])) | ((y[b] == y[c]) & (y[a] == y[other])))
    ix = side[ok[side]]
    distance = np.linalg.norm(v[a[ix]] + v[b[ix]] - v[c[ix]] - v[other[ix]], axis=1)
    width = np.minimum(
        np.linalg.norm(v[a[ix]] - v[c[ix]], axis=1), np.linalg.norm(v[b[ix]] - v[c[ix]], axis=1)
    )
    error = np.full(len(a), np.inf)
    error[ix] = error[twin[ix]] = distance / np.maximum(width, 1e-12)
    best = error.reshape(-1, 3).min(1)
    ix = ix[(error[ix] < 0.65) & (error[ix] == best[ix // 3]) & (error[ix] == best[twin[ix] // 3])]
    # Each accepted diagonal must be the only candidate on both triangles.
    count = np.bincount(np.r_[ix // 3, twin[ix] // 3], minlength=len(f))
    ix = ix[(count[ix // 3] == 1) & (count[twin[ix] // 3] == 1)]
    residual = np.ones(len(f), bool)
    residual[ix // 3] = residual[twin[ix] // 3] = False
    # (a,b,c), (b,a,d) become (a,d,b,c), with diagonal a-b.
    quad = np.column_stack((a[ix], other[ix], b[ix], c[ix]))
    diag = np.zeros(len(side), bool)
    diag[edge_id[ix]] = True
    edges = np.column_stack((a[side[~diag]], b[side[~diag]]))
    mids = np.cumsum(~diag) - 1 + len(v)

    def next_edge(i, k):
        return i // 3 * 3 + (i + k) % 3

    q_edges = mids[
        edge_id[
            np.column_stack(
                (next_edge(twin[ix], 1), next_edge(twin[ix], 2), next_edge(ix, 1), next_edge(ix, 2))
            )
        ]
    ]
    tri_edges = mids[edge_id.reshape(-1, 3)[residual]]

    # Linear face split keeps authored detail and crease positions. The two
    # subtriangles of each runtime quad always use the corner-centre diagonal.
    def cells(ring, mid, base):
        center = np.broadcast_to(np.arange(len(ring))[:, None] + base, ring.shape)
        return np.stack((ring, mid, center, np.roll(mid, 1, axis=1)), axis=-1).reshape(-1, 4)

    start = len(v) + len(edges)
    faces = np.vstack((cells(quad, q_edges, start), cells(f[residual], tri_edges, start + len(quad))))

    def interpolate(x):
        return np.vstack((x, x[edges].mean(1), x[quad[:, [0, 2]]].mean(1), x[f[residual]].mean(1)))

    return faces, interpolate, len(quad)


def skeleton(parts):
    """Fit pivot centres to the character's own cross sections, independently on each side."""
    xyz = {}
    parent = {}

    def bone(name, pos, above=None):
        xyz[name] = np.array(pos, dtype=float)
        parent[name] = above

    def center(v, height):
        s = v[np.abs(v[:, 1] - height) < 0.009]
        if not len(s):
            raise ValueError("找不到关节截面")
        p = (s.min(0) + s.max(0)) / 2
        p[1] = height
        return p

    top = parts["Shorts"][:, 1].max()
    chin = parts["Face"][:, 1].min()
    bone("Pelvis", [0, top - 0.059, 0.012])
    bone("Spine", [0, top + 0.083, 0.041], "Pelvis")
    bone("Chest", [0, top + 0.17, 0.027], "Spine")
    bone("Neck", [0, chin - 0.037, 0], "Chest")
    bone("Head", [0, chin + 0.043, 0], "Neck")
    for side in "LR":
        arm = parts["Arm_" + side]
        leg = parts["Leg_" + side]
        low, high = arm[:, 1].min(), arm[:, 1].max()
        upper = leg[:, 1].max()
        for name, point, above in [
            ("Shoulder", center(arm, high - 0.048), "Chest"),
            ("Elbow", center(arm, low + (high - low) * 0.572), "Shoulder" + side),
            ("Wrist", center(arm, low + (high - low) * 0.185), "Elbow" + side),
            ("Hip", center(leg, upper - 0.042) + [0, 0.102, 0], "Pelvis"),
            ("Knee", center(leg, upper * 0.64), "Hip" + side),
            ("Ankle", center(leg, upper * 0.136), "Knee" + side),
        ]:
            bone(name + side, point, above)
    return xyz, parent


def weights(name, v, xyz, spread, split, origin=None):
    x, y, _z = v.T
    names = list(xyz)
    w = np.zeros((len(v), len(names)), dtype=np.float32)

    def put(key, amount):
        w[:, names.index(key)] = amount

    def along(key, previous, radius):
        direction = xyz[key] - xyz[previous]
        direction /= np.linalg.norm(direction)
        return band((v - xyz[key]) @ direction, 0, radius * spread)

    def pelvis(amount):
        free = 1 - band(y, xyz["Pelvis"][1] - 0.038, 0.079 * spread)
        # Blend across the saddle, never across the two planar hem caps.
        hem, saddle = split
        mix = curves((y - hem) / (saddle - hem))
        left = band(x, 0, 0.062) * mix + (x > 0) * (1 - mix)
        put("Pelvis", amount * (1 - free))
        return free * amount, left

    if name.startswith(("Face", "Ear_", "Eye_")):
        put("Head", 1)
    elif name.startswith("Finger_"):
        put("Wrist" + name[7], 1)
    elif name.startswith("Toe_"):
        put("Ankle" + name[4], 1)
    elif name.startswith("Leg_") or name == "Shorts":
        # Identical weights at the hem and supporting thigh. Keep the waistband
        # attached to the pelvis and blend across the saddle above the split.
        free, left = pelvis(1)
        for side, mix in (("L", left), ("R", 1 - left)):
            knee = 1 - band(y, xyz["Knee" + side][1], 0.105 * spread)
            ankle = 1 - band(y, xyz["Ankle" + side][1], 0.054 * spread)
            put("Hip" + side, free * mix * (1 - knee))
            put("Knee" + side, free * mix * (knee - ankle))
            put("Ankle" + side, free * mix * ankle)
    else:
        # Interpolate the shoulder mask through the continuous underarm.
        trunk = np.ones(len(v))
        if name == "Torso":
            for side, sign in (("L", 1), ("R", -1)):
                sh, el, wr = [k + side for k in ("Shoulder", "Elbow", "Wrist")]
                pivot = xyz[sh]
                low = np.maximum(pivot[1] - y, 0)
                offset = abs(pivot[0])
                edge = offset * 0.89 + np.minimum(low * 0.30, 0.039)
                local = band(sign * x, edge, 0.067 * spread)
                fade = band(low, 0.072, 0.061)
                arm = local * (1 - fade) + fade * origin[:, 0 if side == "L" else 1]
                elbow = along(el, sh, 0.094)
                wrist = along(wr, el, 0.046)
                put(sh, arm * (1 - elbow))
                put(el, arm * elbow * (1 - wrist))
                put(wr, arm * elbow * wrist)
                trunk -= arm
        spine = band(y, xyz["Spine"][1] - 0.02, 0.057)
        chest = band(y, xyz["Chest"][1], 0.057)
        neck = band(y, xyz["Neck"][1], 0.034)
        head = band(y, xyz["Head"][1] - 0.026, 0.032)
        for key, amount in zip(
            ("Pelvis", "Spine", "Chest", "Neck", "Head"),
            (1 - spine, spine - chest, chest - neck, neck - head, head),
        ):
            put(key, trunk * np.maximum(amount, 0))
        free, left = pelvis(trunk * (1 - spine))
        put("HipL", free * left)
        put("HipR", free * (1 - left))
    joints = np.argsort(-w, axis=1)[:, :4]
    vals = np.take_along_axis(w, joints, axis=1)
    vals /= vals.sum(axis=1, keepdims=True)
    if not np.isfinite(vals).all() or vals.min() < 0 or abs(vals.sum(axis=1) - 1).max() > 1e-5:
        raise ValueError("蒙皮权重异常")
    return joints, vals


def fit_waistband(shorts, torso):
    """Fit the pinned rim before binding. Keep the planar closure and lower seams intact."""
    top = shorts[:, 1].max()
    edge = shorts[abs(shorts[:, 1] - top) < 1e-5][:, [0, 2]]
    body = torso[(abs(torso[:, 1] - top) < .015) & (abs(torso[:, 0]) < .175)]
    heights = np.unique(body[:, 1])
    if not len(heights) or not heights[0] <= top < heights[-1]:
        return 0.
    low, high = heights[heights <= top].max(), heights[heights > top].min()
    theta = np.arange(96) * (np.pi / 48)
    axes = np.stack((np.cos(theta), np.sin(theta)))

    def envelope(y):
        return (body[body[:, 1] == y][:, [0, 2]] @ axes).max(axis=0)

    hull = (envelope(low) * (high - top) + envelope(high) * (top - low)) / (high - low)
    center = (edge.min(axis=0) + edge.max(axis=0)) / 2
    rim = (edge @ axes).max(axis=0)
    expansion = float(np.clip(((hull + .001 - rim) / np.maximum(.01, rim - center @ axes)).max(), 0, .04))
    if expansion:
        weight = curves((shorts[:, 1] - top + .055) / .055)
        shorts[:, [0, 2]] += (shorts[:, [0, 2]] - center) * (weight * expansion)[:, None]
    return expansion


def check_leg_source(faces, name):
    """Remove redundant triangles at welded seams, then verify full incidence.

    Only repairs with a unique result are allowed. Do not guess hole fills.
    """
    valid = np.all(faces != faces[:,[1,2,0]],axis=1)
    clean = faces[valid]
    _,keep = np.unique(np.sort(clean,axis=1),axis=0,return_index=True)
    clean = clean[np.sort(keep)]
    edges = np.vstack([clean[:,[a,b]] for a,b in ((0,1),(1,2),(2,0))])
    _,inv,degree = np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_inverse=True)
    if not len(clean) or np.any(degree!=2) or np.any(np.bincount(inv.ravel(),np.sign(edges[:,1]-edges[:,0]).astype(float))):
        raise ValueError(f"{name} 退回拓扑节点 · 边界未闭合、非流形或绕向冲突，无法安全自动补面")
    return clean


def normalized_skin(weights):
    """Repair rounding and tiny extrapolation errors before packing."""
    if not np.isfinite(weights).all() or (weights<-.0001).any():
        raise ValueError("退回绑定节点 · 无法恢复异常蒙皮权重")
    weights=np.maximum(weights,0)
    total=weights.sum(axis=1,keepdims=True)
    if np.any(total<1e-8):
        raise ValueError("退回绑定节点 · 缺少骨骼影响")
    return np.where(abs(total-1)>.000001,weights/total,weights)


def build(raw, spread=1.0):
    doc, data = unpack(raw)
    parts = {}
    for m in doc["meshes"]:
        v = read(doc, data, m["primitives"][0]["attributes"]["POSITION"]).astype(float)
        i = 0
        for key, n in (m.get("extras", {}).get("regions") or {m["name"]: len(v)}).items():
            parts[key] = v[i : i + n]
            i += n
    xyz, parent = skeleton(parts)
    shorts = parts["Shorts"]
    hem = shorts[:, 1].min()
    midline = shorts[(abs(shorts[:, 0]) < 0.00005) & (shorts[:, 1] > hem + 0.005)]
    if not len(midline):
        raise ValueError("短裤分叉定位失败")
    split = (hem, midline[:, 1].min())
    out = {
        k: doc[k] for k in ("asset", "materials", "images", "textures", "nodes", "scenes", "scene", "meshes")
    }
    if "samplers" in doc:
        out["samplers"] = doc["samplers"]
    if "extras" in doc:
        out["extras"] = doc["extras"]
    out["accessors"], out["bufferViews"] = [], []
    binary = bytearray()

    def buffer(blob):
        out["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(blob)})
        binary.extend(blob)
        binary.extend(bytes(-len(binary) % 4))
        return len(out["bufferViews"]) - 1

    def store(a, kind, code=5126, position=False):
        a = a.astype({5126: "<f4", 5125: "<u4", 5123: "<u2"}[code])
        item = {"bufferView": buffer(a.tobytes()), "componentType": code, "count": len(a), "type": kind}
        if position:
            item.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        out["accessors"].append(item)
        return len(out["accessors"]) - 1

    for img in doc["images"]:
        b = doc["bufferViews"][img["bufferView"]]
        start = b["byteOffset"]
        img["bufferView"] = buffer(data[start : start + b["byteLength"]])
    nodes = out["nodes"]
    for node in nodes:
        node["skin"] = 0
    joints = []
    mats = []
    for name, pos in xyz.items():
        i = len(nodes)
        above = parent[name]
        if above:
            nodes[joints[list(xyz).index(above)]].setdefault("children", []).append(i)
        else:
            out["scenes"][0]["nodes"].append(i)
        nodes.append({"name": name, "translation": (pos - xyz.get(above, 0)).tolist()})
        inv = np.eye(4)
        inv[3, :3] = -pos
        mats.append(inv)
        joints.append(i)
    out["skins"] = [
        {
            "name": "Galatea",
            "skeleton": joints[0],
            "joints": joints,
            "inverseBindMatrices": store(np.array(mats), "MAT4"),
        }
    ]
    waist = 0.
    quads = cells = vertices = 0
    for m in doc["meshes"]:
        name = m["name"]
        p = m["primitives"][0]
        m["extras"] = {"quadPairs": True}
        attrs = p["attributes"]
        v = read(doc, data, attrs["POSITION"])
        # Sculta duplicates vertices at hard caps. Weld before constructing the dual.
        v, take, remap = np.unique(v, axis=0, return_index=True, return_inverse=True)
        f = remap[read(doc, data, p["indices"]).ravel()].reshape(-1, 3)
        if name in ("Leg_L","Leg_R"):
            f=check_leg_source(f,name)
        regular = loft_loops(v, f) if name not in ("Torso", "Shorts") else None
        q, interpolate, n = regular or quadrangulate(v, f)
        quads += len(q)
        cells += n
        v = interpolate(v)
        if name == "Shorts":
            waist = fit_waistband(v, parts["Torso"])
        vertices += len(v)
        if len(v) != len(q) + 2 or not np.isfinite(v).all():
            raise ValueError("四边面拓扑校验失败 " + name)
        for key, index in list(attrs.items()):
            value = v if key == "POSITION" else interpolate(read(doc, data, index)[take])
            if key == "NORMAL":
                value /= np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-10)
            attrs[key] = store(value, "VEC" + str(value.shape[1]), position=key == "POSITION")
        origin = None
        if name == "Torso":
            count = len(parts["Torso"])
            mid = count + len(parts["Arm_L"])
            mask = np.column_stack(((take >= count) & (take < mid), take >= mid)).astype(float)
            a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
            deg = np.bincount(a)
            for _ in range(80):
                for col in mask.T:
                    col[:] = 0.5 * (col + np.bincount(a, col[b]) / deg)
            origin = interpolate(mask)
        j, w = weights(name, v, xyz, spread, split, origin)
        if name in ("Leg_L","Leg_R"):
            w=normalized_skin(w)
        attrs["JOINTS_0"] = store(j, "VEC4", 5123)
        attrs["WEIGHTS_0"] = store(w, "VEC4")
        p["indices"] = store(q[:, [0, 1, 2, 0, 2, 3]].ravel(), "SCALAR", 5125)
    return refine_knees(pack(out, binary), {
        "bones": len(joints),
        "quads": quads,
        "vertices": vertices,
        "loft_cells": cells,
        "waist_expansion": waist,
        "spread": spread,
    })


def pack(out, binary):
    out["buffers"] = [{"byteLength": len(binary)}]
    meta = json.dumps(out, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, len(binary) + len(meta) + 28, len(meta), b"JSON")
        + meta
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def flexion_loops(v, q, pivot, height, sign):
    """Redirect the posterior meridians along an oblique fold and bisect complete strips."""
    scale = height / .39
    y = v[q, 1]
    mask = abs(y.mean(1) - pivot[1]) < .024 * scale
    cells = q[mask].copy()
    # Rotate each face cyclically to place its two longitudinal edges first and third.
    rotate = y[mask, 0] == y[mask, 1]
    cells[rotate] = np.roll(cells[rotate], -1, axis=1)
    a, b, c, d = cells.T
    if not len(cells) or np.any(v[b, 1] != v[c, 1]) or np.any(v[a, 1] != v[d, 1]):
        raise ValueError("膝区缺少完整的纵向网格")
    edges, inv, counts = np.unique(np.sort(np.vstack((cells[:, :2], cells[:, 2:])), axis=1),
                                    axis=0, return_inverse=True, return_counts=True)
    if np.any(counts != 2):
        raise ValueError("膝区存在未闭合的环线")
    u, w = (inv.reshape(2, -1) + len(v))
    faces = np.vstack((q[~mask], np.column_stack((a, u, w, d)), np.column_stack((u, b, c, w))))
    lo, hi = edges.T.copy()
    swap = v[lo, 1] > v[hi, 1]
    lo[swap], hi[swap] = hi[swap], lo[swap]
    # Slide along the existing surface. Taper before the two boundary rows,
    # and transfer every vertex channel with the same barycentric weights.
    ids = np.intersect1d(lo, hi)
    x, h, z = ((v[ids] - pivot) / scale).T
    shift = curves(-z / .04) * curves((.021 - abs(h)) / .014) * np.tanh(-sign*x/.018)
    source = np.arange(len(v))
    source[lo] = hi
    down = np.arange(len(v))
    down[hi] = lo
    neighbour = np.where(shift > 0, source[ids], down[ids])
    alpha = .44 * abs(shift[:, None])

    def transfer(values):
        out = values.copy()
        out[ids] = values[ids] + alpha * (values[neighbour] - values[ids])
        return np.vstack((out, .5 * (out[lo] + out[hi])))

    return faces, transfer


def joint_sections(pos, triangles, indices, weights, pivot, hip, side, joint_names):
    """Audit the actual local bind mesh before solving any pose."""
    scale=(hip[1]-pivot[1])/.39
    if scale<=0 or not np.isfinite(pos).all():
        raise ValueError("膝区静止坐标或骨架高度异常")
    x,y,z=((pos-pivot)*1000/scale).T
    u=np.arctan2(x if side=="L" else -x,-z)
    zone=(abs(y)<72)&(abs(u)<1.4)
    if not zone.any():
        raise ValueError("膝后缺少材料坐标")
    tri=triangles[zone[triangles].any(axis=1)]
    edges=np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)
    a,b=edges.T
    lengths=np.linalg.norm(pos[a]-pos[b],axis=1)*1000/scale
    if np.min(lengths)<1e-5:
        raise ValueError("膝后补片存在塌边，退回建模")
    if ((indices[zone]>=len(joint_names)).any() or (weights[zone]<0).any()
            or not np.isfinite(weights[zone]).all() or np.max(abs(weights[zone].sum(axis=1)-1))>.0001):
        raise ValueError("膝后权重无效，退回绑定")
    w=sum(np.where(indices==joint_names.index(k+side),weights,0).sum(axis=1) for k in ("Hip","Knee"))
    if np.min(w[zone])<.999:
        raise ValueError("膝后受非本侧髋膝骨骼影响，退回绑定")
    lower=np.where(indices==joint_names.index("Knee"+side),weights,0).sum(axis=1)
    paths={}
    for sign,name in ((-1,"inner"),(1,"outer")):
        strip=zone & (u*sign>.36) & (u*sign<1.04)
        rows=[strip & (abs(y-h)<9) for h in range(-60,61,15)]
        if not all(r.any() for r in rows):
            raise ValueError("膝后纵向环线覆盖中断，退回建模")
        blend=np.array([lower[r].mean() for r in rows])
        if blend[0]<=blend[-1] or np.any(np.diff(blend)>.03):
            raise ValueError("膝后纵向权重次序异常，退回绑定")
        paths[name]=[round(float(v),5) for v in blend]
    return dict(vertices=int(zone.sum()),edgeMM=np.percentile(lengths,[5,50,95]).tolist(),
                paths=paths,peakWeightStep=float(np.max(abs(lower[a]-lower[b]))))


def knee_contract(raw):
    from node_knowledge import knee_sources
    doc,data=unpack(raw)
    skin=doc["skins"][0]
    names=[doc["nodes"][j]["name"] for j in skin["joints"]]
    xyz=dict(zip(names,np.linalg.inv(read(doc,data,skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1))[:,:3,3]))
    checks={}
    for mesh in doc["meshes"]:
        if mesh["name"] not in ("Leg_L","Leg_R"):
            continue
        side=mesh["name"][-1]
        prim=mesh["primitives"][0]
        def attr(k):
            return read(doc,data,prim["attributes"][k])
        checks[side]=joint_sections(attr("POSITION"),read(doc,data,prim["indices"]).reshape(-1,3),
            attr("JOINTS_0"),attr("WEIGHTS_0"),xyz["Knee"+side],xyz["Hip"+side],side,names)
    if set(checks)!={"L","R"}:
        raise ValueError("缺少双侧绑定证据")
    return dict(source=sha256(raw).hexdigest(),legs=checks,lessons=knee_sources())


def refine_knees(raw, info):
    """Upgrade both newly skinned and previously approved Galatea meshes in memory."""
    doc, data = unpack(raw)
    skin = doc["skins"][0]
    points = -read(doc, data, skin["inverseBindMatrices"])[:, 12:15]
    bones = {doc["nodes"][j]["name"]: p for j, p in zip(skin["joints"], points)}
    changed, added = {}, {}
    for mesh in doc["meshes"]:
        if mesh["name"] not in ("Leg_L", "Leg_R"):
            continue
        side = mesh["name"][-1]
        p = mesh["primitives"][0]
        attrs = p["attributes"]
        v = read(doc, data, attrs["POSITION"])
        faces = read(doc, data, p["indices"]).reshape(-1, 6)[:, [0, 1, 2, 5]]
        k = bones["Knee"+side]
        faces, transfer = flexion_loops(v, faces, k, bones["Hip"+side][1]-k[1], 1 if side=="L" else -1)
        # Retain coarse material ring membership for the volume solver.
        levels = np.unique(v[abs(v[:, 1] - k[1]) < .031*(bones["Hip"+side][1]-k[1])/.39, 1])
        mesh["extras"]["tissueRings"] = [[float(y), np.flatnonzero(v[:, 1] == y).tolist()] for y in levels]
        mesh["extras"]["coarseCount"] = len(v)
        added[side] = len(faces) - len(v) + 2
        arrays = {name: transfer(read(doc, data, index)) for name, index in attrs.items()
                  if name not in ("JOINTS_0", "WEIGHTS_0")}
        arrays["NORMAL"] /= np.maximum(np.linalg.norm(arrays["NORMAL"], axis=1, keepdims=True), 1e-10)
        # Joint slots change order across the pivot. Interpolate by bone index.
        dense = np.zeros((len(v), len(points)), dtype=np.float32)
        np.add.at(dense, (np.arange(len(v))[:, None], read(doc, data, attrs["JOINTS_0"])),
                  read(doc, data, attrs["WEIGHTS_0"]))
        dense = transfer(dense)
        joints = np.argsort(-dense, axis=1)[:, :4]
        weights = np.take_along_axis(dense, joints, axis=1)
        arrays.update(JOINTS_0=joints, WEIGHTS_0=weights/weights.sum(1, keepdims=True))
        changed.update({attrs[name]: value for name, value in arrays.items()})
        changed[p["indices"]] = faces[:, [0, 1, 2, 0, 2, 3]].ravel()
    if len(added) != 2:
        raise ValueError("缺少双腿屈曲区域")
    buffers = {}
    for index, value in changed.items():
        access = doc["accessors"][index]
        value = value.astype(read(doc, data, index).dtype)
        access["count"] = len(value)
        if "min" in access:
            access.update(min=value.min(0).tolist(), max=value.max(0).tolist())
        buffers[access["bufferView"]] = value.tobytes()
    binary = bytearray()
    for i, view in enumerate(doc["bufferViews"]):
        start = view["byteOffset"]
        blob = buffers.get(i, data[start:start+view["byteLength"]])
        view.update(byteOffset=len(binary), byteLength=len(blob))
        binary.extend(blob)
        binary.extend(bytes(-len(binary) % 4))
    info = dict(info, structure=1, knee_cells=added)
    for key in ("vertices", "quads", "loft_cells"):
        info[key] += sum(added.values())
    result=pack(doc,binary)
    info["jointAudit"]=knee_contract(result)
    return result, info


def quad_obj(raw):
    doc, data = unpack(raw)
    rows = ["# Galatea A-pose, Y-up, metres"]
    base = 1
    for m in doc["meshes"]:
        p = m["primitives"][0]
        v = read(doc, data, p["attributes"]["POSITION"])
        indices = read(doc, data, p["indices"]).reshape(-1, 6)
        if not m.get("extras", {}).get("quadPairs") or not np.array_equal(
            indices[:, [0, 2]], indices[:, [3, 4]]
        ):
            raise ValueError("缺少四边面配对数据")
        rows.append("o " + m["name"])
        rows.extend(f"v {x:.8f} {y:.8f} {z:.8f}" for x, y, z in v.tolist())
        rows.extend(f"f {a} {b} {c} {d}" for a, b, c, d in (indices[:, [0, 1, 2, 5]] + base).tolist())
        base += len(v)
    return ("\n".join(rows) + "\n").encode()


# Local rotations in degrees, applied identically by the client and the auditor.
PRESETS = {
    "自然站立": {},
    "双臂平举": {"ShoulderL": [0, 0, 55], "ShoulderR": [0, 0, -55]},
    "屈肘": {"ElbowL": [-90, 0, 0], "ElbowR": [-90, 0, 0]},
    "抬手": {"ShoulderL": [-42, 0, 62], "ElbowL": [-74, 0, 0], "WristL": [-18, 0, 0]},
    "抬膝": {"HipL": [-52, 0, 0], "KneeL": [79, 0, 0], "AnkleL": [-14, 0, 0]},
    "迈步": {
        "HipL": [-24, 0, 0],
        "HipR": [17, 0, 0],
        "KneeR": [38, 0, 0],
        "ShoulderL": [22, 0, 0],
        "ShoulderR": [-22, 0, 0],
    },
    "半蹲": {
        "HipL": [-42, 0, 0],
        "HipR": [-42, 0, 0],
        "KneeL": [65, 0, 0],
        "KneeR": [65, 0, 0],
        "AnkleL": [-23, 0, 0],
        "AnkleR": [-23, 0, 0],
        "Spine": [18, 0, 0],
        "ShoulderL": [-48, 0, 0],
        "ShoulderR": [-48, 0, 0],
    },
    "转身": {"Spine": [0, 20, 0], "Chest": [0, 15, 0], "Neck": [0, 10, 0], "Head": [0, 12, 0]},
}


def matrices(doc, data, pose):
    skin = doc["skins"][0]
    inv = read(doc, data, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    world = {}

    def visit(i, parent):
        node = doc["nodes"][i]
        mat = np.eye(4)
        mat[:3, 3] = node["translation"]
        for axis, angle in enumerate(pose.get(node["name"], (0, 0, 0))):
            r = np.eye(4)
            j, k = (axis + 1) % 3, (axis + 2) % 3
            rad = np.deg2rad(angle)
            r[j, j] = r[k, k] = np.cos(rad)
            r[j, k], r[k, j] = -np.sin(rad), np.sin(rad)
            mat = mat @ r
        world[i] = parent @ mat
        for child in node.get("children", []):
            visit(child, world[i])

    visit(skin["skeleton"], np.eye(4))
    return np.stack([world[i] for i in skin["joints"]]) @ inv


def deform(doc, data, p, mat):
    attrs = p["attributes"]
    pos, normal, j, w = [read(doc, data, attrs[k]) for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0")]
    transform = np.zeros((len(pos), 3, 4))
    for ids, amount in zip(j.T, w.T):
        if amount.any():
            transform += mat[ids, :3] * amount[:, None, None]
    return (
        np.einsum("ijk,ik->ij", transform[:, :, :3], pos) + transform[:, :, 3],
        np.einsum("ijk,ik->ij", transform[:, :, :3], normal),
    )


def audit(raw):
    doc, data = unpack(raw)
    stats = {}
    tests = []
    for m in doc["meshes"]:
        p = m["primitives"][0]
        v = read(doc, data, p["attributes"]["POSITION"])
        idx = read(doc, data, p["indices"]).reshape(-1, 6).astype(np.int64)
        q = idx[:, [0, 1, 2, 5]]
        a, b = q.ravel(), np.roll(q, -1, axis=1).ravel()
        edges = np.sort(a * len(v) + b)
        if (np.diff(edges) == 0).any() or not np.array_equal(edges, np.sort(b * len(v) + a)):
            raise ValueError("四边面存在开口或重复边")
        if m["name"] in ("Torso", "Leg_L", "Leg_R", "Shorts", "Bandeau"):
            length = np.linalg.norm(v[a] - v[b], axis=1)
            valid = (length > 0.001) & (a < b)
            tests.append((m["name"], p, v, a[valid], b[valid], length[valid]))
    for label, pose in PRESETS.items():
        mat = matrices(doc, data, pose)
        stats[label] = {}
        for name, p, v, a, b, length in tests:
            new, _ = deform(doc, data, p, mat)
            ratio = np.linalg.norm(new[a] - new[b], axis=1) / length
            if not np.isfinite(new).all() or (not pose and np.max(abs(new - v)) > 1e-5):
                raise ValueError("骨骼绑定矩阵错误")
            stats[label][name] = [round(float(x), 3) for x in np.quantile(ratio, [0, 0.005, 0.995, 1])]
    return stats


def _motion_worker(raw, request, export=False, *, sequence=None, track=None):
    """Run the desktop pose solver on the packed asset, with no renderer or network."""
    from bridge import NODE, ROOT

    node = str(NODE) if NODE.is_file() else shutil.which("node")
    script = ROOT / ("motion_check.cjs" if NODE.is_file() else "scripts/motion_check.mjs")
    if not node or not script.is_file():
        raise ValueError("缺少关节变形审核运行环境")
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "rig.glb"
        model.write_bytes(raw)
        output = Path(folder) / "pose.glb"
        if sequence and request.get("shape",{}).get("sculpt",{}).get("repairVersion")==31:
            request=dict(request,jointAudit=knee_contract(raw))
        args = [node, str(script), str(model)]
        if export:
            args.append(str(output))
            if track:
                args.append(str(track))
        elif sequence:
            args.extend([str(sequence), "sequence"])
            if request.get("boundary_track"):
                args.append(str(request["boundary_track"]))
                if request.get("target_track"):
                    args.append(str(request["target_track"]))
                request={k:v for k,v in request.items() if k not in ("boundary_track","target_track")}
        try:
            result = subprocess.run(
                args, input=json.dumps(request, allow_nan=False),
                encoding="utf-8", capture_output=True, timeout=180, check=True,
            )
        except subprocess.CalledProcessError as err:
            raise ValueError("关节变形审核失败 · " + err.stderr.strip()[:300]) from err
        except (OSError, subprocess.TimeoutExpired) as err:
            raise ValueError("关节变形审核无法完成") from err
        if export and "plateDir" not in request and not request.get("volumeForecast"):
            return output.read_bytes()
        return json.loads(result.stdout)


def motion_audit(raw):
    return _motion_worker(raw, PRESETS)


ACTIONS = ("抬膝", "半蹲")


def motion_repair(report, *, isolated=False):
    """Return localized gains, or None if there is no safe next correction."""
    shape = report["shape"].copy()
    if isolated and shape.get("sculpt",{}).get("anatomyFit"):
        controls = shape["sculpt"]
        shape["sculpt"] = dict(controls,fitGain=controls["fitGain"]*.68)
        return dict(shape=shape,gain=report["gain"])
    material = report["material"]
    if not material["pass"]:
        shape["knit"] = 1. if material["issue"] == "weak" else shape.get("knit", 1.) * .7
    for key, region in report["regions"].items():
        issues = {v["issue"] for v in region["values"]} - {None}
        if not issues:
            continue
        if len(issues) > 1 or issues & {"residual", "jump"}:
            return None
        if "weak" in issues or (key == "armhole" and "excess" in issues):
            shape[key] = min(1.35, shape.get(key, 0) + (0.3 if key in shape else 1.0))
        else:
            shape[key] = shape.get(key, 0) * .68

    upper = report.get("upper")
    if upper:
        edits = shape["sculpt"] = shape.get("sculpt", {}).copy()
        for side in ("L", "R"):
            for link in upper[side]["failed"]:
                for zone in link.split("/"):
                    if zone != "trunk":
                        edits[zone] = max(-1.5, edits.get(zone, 0.) - .65)
        if back_needs_fit(upper) and "backEase" not in edits:
            edits.update(backEase=.9, bias=1.)
        elif "backEase" in edits and any("Bandeau" in hit["first"]["pair"]
                                          for hit in report["ccd"]["failures"]):
            edits["backEase"] *= .55
            edits["bias"] *= .7
    # The coarse mesh pass groups the entire upper leg under "thigh".
    # The independent boundary check can localize the actual owner.
    owners = set()
    if limb := report.get("limb"):
        for side in ("L", "R"):
            for region in limb[side]["failed"]:
                owners.update(region.split("/"))
    for key in sorted(owners & {"hip", "calf", "achilles", "ankle", "arch", "toes"}):
        edits = shape["sculpt"] = shape.get("sculpt", {}).copy()
        edits[key] = max(-1.5, edits.get(key, 0.) - .75)
    if "patella" in owners:
        shape["knee"] *= .8
    if "knee" in owners or any(v["issue"] == "excess" for v in report["regions"].get("foldAngle", {}).get("values", [])):
        edits = shape["sculpt"] = shape.get("sculpt", {}).copy()
        edits["soften"] = min(1.5, edits.get("soften", 0.) + .55)
    # If the uncorrected shoulder already runs out of ease, release
    # transverse tension instead of tightening the rim as the panel grows.
    if "sculpt" in shape:
        strokes = shape["sculpt"].copy()
        shape["sculpt"] = strokes
        if shape.get("top", 0) > report["shape"].get("top", 0):
            strokes.update(tension=min(.43, strokes.get("tension", 0)),
                           wrap=min(.55, strokes.get("wrap", 0)))
    # Releasing the rear lip does not flatten the independent front folds.
    gain = report["gain"]
    # Apply each response once, even when a contact spans many frames.
    failures = report["ccd"]["failures"]
    if any("Bandeau" in h["first"]["pair"] for h in failures):
        shape["armhole"] = min(1.35, shape.get("armhole", 0.) + .35)
        shape["shell"] = shape.get("shell", .78) * .6
    if any("Shorts" in h["first"]["pair"] for h in failures):
        shape["inseam"] = 1.
    if "rear" in report["faults"]:
        shape["rear"] = 0
    if "inseam" in report["faults"]:
        shape["inseam"] = 1.
    # A strained front-panel edge can be far from the cuff folds.
    # Preserve the wrinkle target set by the independent depth measurement.
    if {"pleat", "rear"} & report["faults"].keys():
        shape["relax_shorts"] = True
    for key in ("hem", "thigh", "knee", "pit"):
        if key == "thigh" and "hip" in owners and "thigh" not in owners:
            continue
        if key in report["faults"] and key in shape:
            shape[key] *= .72
    if "shell" in report["faults"]:
        shape["shell"] = shape.get("shell", .78) * .6
    # Test the local seam correction at full stride first. If the body
    # still penetrates a secured panel, reduce the pose on the next pass.
    securing = shape.get("inseam", 0) > report["shape"].get("inseam", 0)
    if "torso" in report["faults"] or (report["crossings"] and not securing):
        gain *= .55
        shape["hem"] = shape.get("hem", 1) * .72
    elif not securing and any(h["body"] and "Shorts" in h["first"]["pair"] for h in failures):
        gain *= .8
    if shape == report["shape"] and gain == report["gain"]:
        return None
    return dict(shape=shape, gain=gain)


def back_needs_fit(upper):
    # Studio triggers, not safety limits. Use both sides at the hold.
    return any(row["bulgeMM"] > 6 or row["bias95"] > 11
               for row in upper.get("back", {}).values())


def previous_shapes(path, rig):
    """Start from approved numeric strokes only. Run the complete solver and
    all visual checks on the new mesh under its own cache key."""
    import motion_vision

    raw = path.read_bytes()
    result = {}
    for label, report in rig.get("actions", {}).items():
        if label not in ACTIONS or not report.get("visual", {}).get("approved"):
            continue
        _, calibration, _, source = action_inputs(raw, rig, label, path.parent)
        suffix = "-"+calibration["digest"][:20] if calibration["custom"] else ""
        directory = path.parent / ("visual7-"+source.stem+suffix)
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError, IndexError):
            shape = _verified_shape(directory,source,label,calibration)
            if shape and motion_vision.verified_selection(
                directory,report,label,sha256(source.read_bytes()).hexdigest(),calibration
            ):
                result[label] = shape
    return result


def prior_shape(folder, key, label, calibration):
    """Reuse tuning only for the same mesh, motion, cut and material profile."""
    suffix = "-"+calibration["digest"][:20] if calibration["custom"] else ""
    for revision, visual in (("action22-", "visual6-"), ("action21-", "visual5-")):
        directory = folder / (visual+revision+key+suffix)
        source = folder / (revision+key+".bin")
        if shape := _verified_shape(directory, source, label, calibration):
            return shape
    return None


def _verified_shape(directory, source, label, calibration):
    track, log = directory/"selected.bin", directory/"selected.json"
    if any(p.is_symlink() for p in (directory, source, track, log)):
        return None
    with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
        import motion_vision
        report = json.loads(log.read_text())
        if (report["label"] == label and report["gain"] == 1 and motion_vision.geometry_ok(report)
                and report["visual"]["calibration"]["digest"] == calibration["digest"]
                and report["source"] == sha256(source.read_bytes()).hexdigest()
                and report["digest"] == sha256(track.read_bytes()).hexdigest()):
            with track.open("rb") as stream:
                size = int.from_bytes(stream.read(4), "little")
                shape = json.loads(stream.read(size))["summary"]["shape"]
            if shape == report["shape"]:
                return shape
    return None


def knee_patch(raw):
    """Derive the editable region independently from the packed bind pose."""
    doc, data = unpack(raw)
    leg = next(m for m in doc["meshes"] if m["name"] == "Leg_L")
    p = read(doc, data, leg["primitives"][0]["attributes"]["POSITION"]).astype(float)
    skin = doc["skins"][0]
    joints = [doc["nodes"][i]["name"] for i in skin["joints"]]
    bind = read(doc, data, skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    pivots = dict(zip(joints,np.linalg.inv(bind.astype(float))[:,:3,3]))
    k = pivots["KneeL"]
    scale = (pivots["HipL"][1]-k[1])/.39
    low = min(70.,180*(k[1]-pivots["AnkleL"][1])/scale-3)
    x,y,z = (p-k).T
    y = y*1000/scale
    return (np.abs(np.arctan2(x,-z)) < 1.4) & (y > -low) & (y < 74)


def protected_track(path, patch, owner='knee'):
    """Fingerprint every protected quantized coordinate and the entire rig trajectory."""
    with path.open("rb") as f:
        meta = json.loads(f.read(int.from_bytes(f.read(4),"little")))
        frames = meta["frames"]
        h = sha256(json.dumps([meta["bones"],meta["parts"],meta.get("pattern"),
                               [[r[k] for k in ("angles","root","rotations")] for r in frames]],
                              sort_keys=True).encode())
        start = None
        digits = []
        garment = []
        width = 0
        for row in meta["parts"]:
            ids = np.fromfile(f, dtype="<u4", count=row["count"])
            h.update(ids)
            if row["name"] == "Leg_L":
                if start is not None or not np.array_equal(ids,np.arange(len(patch))):
                    raise ValueError("左腿顶点编号变化")
                start = width
            if row["name"]=="Shorts":
                garment.append(slice(width,width+3*len(ids)))
            if row["name"] in {f"Finger_{side}{i}" for side in "LR" for i in range(1,5)}:
                digits.append(slice(width,width+3*len(ids)))
            width += 3*len(ids)
        if start is None or width != meta["width"] or not patch.any():
            raise ValueError("缺少膝关节隔离数据")
        editable = (start+3*np.flatnonzero(patch)[:,None]+np.arange(3)).ravel()
        if owner not in ("knee","fingers","hip") or (owner=="fingers" and not digits) or (owner=="hip" and not garment):
            raise ValueError("无法确定局部返修区域")
        for _ in frames:
            values = np.fromfile(f,dtype="<i2",count=width)
            if len(values)!=width:
                raise ValueError("动作数据不完整")
            if owner=="knee":
                values[editable] = 0
            else:
                for part in (digits if owner=="fingers" else garment):
                    values[part] = 0
            h.update(values)
        if f.read(1):
            raise ValueError("动作数据长度异常")
    return h.hexdigest()


def require_isolation(raw, reference, candidate, owner="knee"):
    patch = knee_patch(raw)
    digest = protected_track(reference,patch,owner)
    if protected_track(candidate,patch,owner) != digest:
        raise ValueError("局部返修范围以外的顶点或骨骼轨迹改变，已阻止送审")
    return digest


def action_inputs(raw, rig, label, folder, pattern=None):
    """Bind each cache entry to the packed mesh, motion, cut and calibration."""
    if label not in ACTIONS:
        raise ValueError("未知动作")
    request = {"label": label, "params": rig["motion"]["params"], "poses": rig["poses"]}
    if pattern is not None:
        if not isinstance(pattern, dict) or len(json.dumps(pattern, allow_nan=False)) > 524288:
            raise ValueError("裁片格式无效或文件过大")
        request["pattern"] = pattern
    import material_fit
    calibration = material_fit.profile(folder)
    key = sha256(raw + json.dumps(request, sort_keys=True).encode() + calibration["digest"].encode()).hexdigest()
    # Old accepted rigs retain their original tracks. Only unapproved
    # lifts on structured meshes use the new corrective and audit evidence.
    accepted = rig.get("actions", {}).get(label, {})
    legacy = accepted.get("visual", {}).get("approved") and not accepted.get("kneePose")
    pose = label == "抬膝" and rig.get("structure") and not legacy
    old_pose = accepted.get("visual", {}).get("approved") and "fit" not in accepted.get("kneePose", {})
    revision = ("action24-" if old_pose else "action25-") if pose else "action23-"
    if pose:
        version=accepted.get("kneePose",{}).get("repairVersion")
        if not accepted.get("visual",{}).get("approved"):
            revision="action31-"
        elif version in (26,27,28,29,30,31):
            revision=f"action{version}-"
    path = folder / (revision + key + ".bin")
    return request, calibration, key, path


def action_track(raw, rig, label, folder, pattern=None, *, progress=None):
    """Publish only complete tracks. Cache by packed mesh, motion inputs and solver revision."""
    request, calibration, key, path = action_inputs(raw, rig, label, folder, pattern)
    journal = path.with_suffix(".json")
    if not (path.is_symlink() or journal.is_symlink()) and path.is_file() and journal.is_file():
        with contextlib.suppress(OSError, ValueError, TypeError, KeyError):
            report = json.loads(journal.read_text())
            if report["label"] == label and sha256(path.read_bytes()).hexdigest() == report["digest"]:
                return path, report
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        candidate = Path(tmp) / "frames.bin"
        from biomechanics import study

        request["study"] = study(_motion_worker(raw, dict(request, kinematics=True)))
        attempts = []
        lift = label == "抬膝"
        settings = dict(shape=dict(knee=1., thigh=1., hem=1., pit=1., notch=1., knit=1.,
                                   profile=1., gap=1., turn=1., waist=1., seat=1., top=1.,
                                   inseam=0. if lift else 1., rear=0. if lift else 1., pleat=.55 if lift else 1.), gain=1.)
        if rig.get("structure"):
            # Start a new topology from reusable motion settings. Never carry
            # vertex displacements or an approval across mesh revisions.
            settings["shape"].update(calibration=calibration, sculpt=dict(
                relief=.6 if lift else .5, crease=.7, wrap=.85 if lift else .8,
                slope=.65 if lift else .55, tendon=.65, fan=.45 if lift else .75,
                groove=.7, tension=.9 if lift else .8, bend=.6 if lift else .5,
                balance=.55 if lift else .4, compression=.8 if lift else .6,
                slip=.6 if lift else .5, weft=.8, flex=.65))
        if pattern is None and (start := rig.get("starting_shapes",{}).get(label)):
            settings["shape"] = start
        if saved := prior_shape(folder, key, label, calibration):
            settings["shape"] = saved
        reference = None
        diagnosed = path.name.startswith(("action26-","action27-","action28-","action29-","action30-","action31-"))
        if diagnosed:
            import motion_vision, repair_diagnosis
            suffix = "-"+calibration["digest"][:20] if calibration["custom"] else ""
            anchor = None
            for version in ("action30-","action29-","action28-","action27-","action26-","action25-","action23-"):
                previous = folder / ("visual7-"+version+key+suffix)
                source = folder/(version+key+".bin")
                seed = _verified_shape(previous,source,label,calibration)
                if not seed:
                    continue
                old = json.loads((previous/"selected.json").read_text())
                if motion_vision.verified_selection(previous,old,label,sha256(source.read_bytes()).hexdigest(),calibration):
                    reference = previous/"selected.bin"
                    anchor = old["visual"]["history"][old["visual"]["selected"]]
                    settings["shape"] = seed
                    break
            base = motion_vision.anatomy_shape(settings["shape"],calibration)
            settings["shape"] = repair_diagnosis.initial(base,anchor)
            if path.name.startswith(("action27-","action28-","action29-","action30-","action31-")):
                if anchor and version in ("action26-","action27-","action28-","action29-","action30-"):
                    settings["shape"]=seed
                settings["shape"].pop("inverse",None)
                settings["shape"]["sculpt"].pop("targetNormal",None)
                settings["shape"]["sculpt"]["repairVersion"]=int(path.name[6:8])
        elif path.name.startswith("action25-"):
            import motion_vision
            suffix = "-"+calibration["digest"][:20] if calibration["custom"] else ""
            previous = folder / ("visual7-action23-"+key+suffix)
            if seed := _verified_shape(previous, folder/("action23-"+key+".bin"), label, calibration):
                reference = previous/"selected.bin"
                settings["shape"] = seed
            settings["shape"] = motion_vision.anatomy_shape(settings["shape"],calibration)
        elif path.name.startswith("action24-"):
            import motion_vision
            settings["shape"] = motion_vision.pose_shape(settings["shape"], calibration)
        if diagnosed and reference is not None:
            request["boundary_track"]=str(reference)
        max_repairs = 5
        seen_failures=set()
        for iteration in range(max_repairs + 1):
            if path.name.startswith(("action24-","action25-","action26-","action27-","action28-","action29-","action30-","action31-")):
                number = motion_vision.claim_pose_round(path)
                if number is None:
                    raise ValueError("抬膝动作已达总轮数上限，保留旧轨道")
                settings["repairs"] = number-1
            report = _motion_worker(raw, dict(request, **settings), sequence=candidate)
            if reference is not None:
                require_isolation(raw, reference, candidate)
            attempts.append(dict(report))
            if (not report["crossings"] and not report["flags"] and not report["self"] and
                    report["ccd"]["intervals"] == report["last"] and not report["ccd"]["failures"] and
                    report["footMM"] < 1 and report["depthMM"] < 1 and
                    report["upper"]["pass"] and report["limb"]["pass"] and
                    # This one-time tailoring pass may already be in the
                    # verified starting parameters. Still check the new mesh.
                    (iteration or "backEase" in settings["shape"].get("sculpt", {})
                     or not back_needs_fit(report["upper"])) and report["material"]["pass"]
                    and all(r["pass"] for r in report["regions"].values())):
                break
            if diagnosed:
                # A proven parent is immutable. Never solve a new knee defect
                # by spending garment ease or damping the whole animation.
                failed_keys = tuple(sorted(k for k,v in report["regions"].items() if not v["pass"]))
                signature = (failed_keys,tuple(sorted(report["faults"])),
                             tuple(report["limb"]["L"]["failed"]),tuple(report["upper"]["L"]["failed"]),
                             bool(report["ccd"]["failures"]),bool(report["crossings"]),bool(report["self"]))
                if signature in seen_failures:
                    raise ValueError("相同几何缺陷再次出现，停止重复处理 · "+str(signature))
                seen_failures.add(signature)
                if reference is not None:
                    if (set(failed_keys) & {"pit","foldAngle","profile","notch","turn"} or
                        "knee" in report["limb"]["L"]["failed"]):
                        # Revert only the measured initialization on the same mesh.
                        settings = dict(shape=base,gain=1.) if base["sculpt"]!=report["shape"]["sculpt"] else None
                        if settings:
                            settings["shape"] = repair_diagnosis.initial(base)
                            if path.name.startswith(("action27-","action28-","action29-","action30-","action31-")):
                                settings["shape"]["sculpt"]["repairVersion"]=int(path.name[6:8])
                            if settings["shape"]==report["shape"]:
                                settings=None
                    else:
                        settings=None
                else:
                    settings = motion_repair(report)
            else:
                settings = motion_repair(report, isolated=reference is not None)
            if settings is None or iteration == max_repairs:
                names = {"foldAngle": "膝窝折转角", "armhole": "腋下衣缘折角", "turn": "膝窝侧面转折", "waist": "腰部松量", "seat": "臀部松量", "top": "上衣松量", "gap": "裤口离身距离", "profile": "膝窝侧面", "knee": "髌骨", "thigh": "大腿肌群", "hem": "裤脚", "pit": "膝窝", "notch": "膝窝中心折线", "pleat": "裤褶"}
                failed = [names[k] for k,v in report["regions"].items() if not v["pass"]]
                if not report["upper"]["pass"]:
                    failed.append("上肢局部或指根 " + "、".join(report["upper"]["L"]["failed"]+report["upper"]["R"]["failed"]))
                if not report["limb"]["pass"]:
                    failed.append("下肢相邻区域 " + "、".join(report["limb"]["L"]["failed"]+report["limb"]["R"]["failed"]))
                if not report["material"]["pass"]:
                    failed.append("布料织纹")
                if report["ccd"]["failures"]:
                    hit = report["ccd"]["failures"][0]
                    failed.append(f"第 {hit['from']} 至 {hit['to']} 帧存在连续碰撞风险")
                if report["self"]:
                    failed.append("膝部或衣物自交")
                if report["flags"]:
                    failed.append("局部伸缩超限")
                if report["crossings"]:
                    failed.append("衣物穿插")
                raise ValueError(label + "动作复检未通过 · " + ("、".join(failed) or "脚底偏移"))
            settings.update(baseline=attempts[0]["regions"], repairs=iteration+1,
                            released=any("rear" in r["faults"] for r in attempts))
            if progress:
                fixes = []
                if report["crossings"] or report["self"] or report["ccd"]["failures"]:
                    fixes.append("穿插与碰撞")
                if report["flags"] or not report["limb"]["pass"] or not report["upper"]["pass"]:
                    fixes.append("局部伸缩")
                if not fixes or any(not v["pass"] for v in report["regions"].values()):
                    fixes.append("形变与剪裁")
                progress(f"{label} · 动作自动返修 {iteration+1}/{max_repairs} · 复检" + "、".join(fixes))
        report["attempts"] = attempts
        report["digest"] = sha256(candidate.read_bytes()).hexdigest()
        log = Path(tmp) / "summary.json"
        log.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        candidate.replace(path)
        log.replace(journal)
    return path, report


def reviewed_action(raw, rig, label, folder, pattern=None, progress=None):
    import motion_vision
    original, baseline = action_track(raw, rig, label, folder, pattern, progress=progress)
    try:
        return motion_vision.run(_motion_worker, raw, rig, label, folder, pattern,
                                 original, baseline, progress)
    except motion_vision.ReviewUnavailable as exc:
        if progress:
            raise ValueError(str(exc)) from exc
        # An offline playback request can still show the prior mechanical track.
        return original, baseline


def export_frame(raw, rig, folder, label, index, pattern=None, visual=False):
    load = reviewed_action if visual else action_track
    path, report = load(raw, rig, label, folder, pattern)
    return export_track_frame(raw, path, label, index, report["last"])


def export_track_frame(raw, path, label, index, last):
    """Bake a frame of the exact track that is open in the viewer."""
    if label not in ACTIONS or type(index) is not int or not 0 <= index <= last:
        raise ValueError("无效动作帧")
    return _motion_worker(raw, {"label": label, "index": index}, export=True, track=path)


def export_pose(raw, rig, state):
    """Re-run a bounded pose request with the reviewed asset's own settings."""
    angles, controls = state["angles"], state["options"]
    doc, _ = unpack(raw)
    bones = {doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]}
    for name, values in angles.items():
        if (name not in bones or not isinstance(values, list) or len(values) != 3
                or any(type(v) not in (int, float) or not -180 <= v <= 180 for v in values)):
            raise ValueError("关节角度无效")
    if controls["locks"] not in ("", "L", "R", "LR"):
        raise ValueError("锁脚选项无效")
    motion_params = (rig.get("motion") or {}).get("params") or {"hip": 0.17, "knee": 0.18}
    options = {"locks": controls["locks"], "params": motion_params}
    for key in ("muscle", "collision", "tissue", "cloth"):
        if type(controls[key]) is not bool:
            raise ValueError("姿势选项无效")
        options[key] = controls[key]
    return _motion_worker(raw, {"angles": angles, "options": options}, export=True)


def bind_best(source):
    """Evaluate the actual packed skin. Penalize compression and stretch equally in log space."""
    trials = []
    best = None
    for spread in (1.0, 1.12, 1.22):
        raw, info = build(source, spread)
        results = audit(raw)
        stress = np.array([values for row in results.values() for values in row.values()])
        lo, hi = stress[:, 0].min(), stress[:, 3].max()
        score = float(
            np.abs(np.log(stress[:, 1:3].clip(1e-8))).max() + 0.25 * np.abs(np.log(stress.clip(1e-8))).max()
        )
        trials.append(
            {"spread": spread, "minimum": float(lo), "maximum": float(hi), "score": round(score, 4)}
        )
        if lo > 0.03 and hi < 3.0 and (best is None or score < best[0]):
            best = (score, raw, dict(info, tests=results))
    if best is None:
        raise ValueError("关节试姿出现严重压缩或拉伸")
    _, raw, info = best
    return raw, dict(info, trials=trials, poses=PRESETS, motion=motion_audit(raw))
