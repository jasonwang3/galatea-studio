"""Fit the outer globe to the *fused* eyelids, before UVs and ambient occlusion."""

import numpy as np

from mesh_repair import attribute, normals, triangles


def reference(gray, cx, top, height, upper):
    """Track the rise out of the lower lid shadow on both sides of the clay sheet."""
    if height < 260 or len(upper) != 13:
        return None
    x = np.linspace(.18, .30, 13)
    y = np.arange(round(top + .52*height), round(top + .775*height))
    cols = np.rint(cx + np.array([[-1], [1]]) * height*x).astype(int)
    if y[0] < 0 or y[-1] >= len(gray) or cols.min() < 2 or cols.max()+2 >= gray.shape[1]:
        return None
    light = np.mean([gray[y[:, None, None], cols + i] for i in range(-2, 3)], axis=0)
    step = round(.006*height)
    rise = light[2*step:] - light[:-2*step]
    rows = (y[step:-step] - top) / height
    arc = np.interp(x, np.linspace(.105, .285, len(upper)), upper)
    points = []
    for j, u in enumerate(x):
        lo, hi = arc[j] + .025, arc[j] + .205
        if points:
            # A highlight crossing the iris can be brighter than the lid.
            # Follow only a connected continuation of the lower boundary.
            dx = u - points[-1][0]
            lo = max(lo, points[-1][1] - 1.65*dx - .005)
            hi = min(hi, points[-1][1] + .52*dx + .005)
        else:
            lo = arc[j] + .085
        score = np.where(((rows >= lo) & (rows <= hi))[:, None], rise[:, :, j], -1)
        ids = score.argmax(axis=0)
        if score.max(0).min() < 9 or np.ptp(rows[ids]) > .020:
            continue
        points.append([round(float(u), 4), round(float(rows[ids].mean()), 5)])
    if (len(points) < 8 or points[0][0] > .20 or points[-1][0] < .28
            or np.max(np.diff(np.array(points)[:, 0])) > .031):
        return None
    return points


def _depth(v, f, xs, ys):
    """Frontmost Z along meridians. Intersect triangles using half-open edges."""
    tri = v[f]
    low, high = tri.min(1), tri.max(1)
    keep = ((low[:, 0] <= xs.max()) & (high[:, 0] > xs.min())
            & (low[:, 1] <= ys[-1]) & (high[:, 1] >= ys[0]))
    tri, low, high = tri[keep], low[keep], high[keep]
    col, ids = np.where((xs[:, None] >= low[:, 0]) & (xs[:, None] < high[:, 0]))
    a = tri[ids]
    p = a.reshape(-1, 3)
    q = a[:, [1, 2, 0]].reshape(-1, 3)
    x = np.repeat(xs[col], 3)
    edge = (x >= p[:, 0]) != (x >= q[:, 0])
    span = q[edge] - p[edge]
    cuts = p[edge] + span * ((x[edge] - p[edge, 0]) / span[:, 0])[:, None]
    i, j = cuts.reshape(-1, 2, 3).transpose(1, 0, 2)
    first = np.searchsorted(ys, np.minimum(i[:, 1], j[:, 1]))
    end = np.searchsorted(ys, np.maximum(i[:, 1], j[:, 1]), side="right")
    count = np.where(i[:, 1] != j[:, 1], end - first, 0)
    index = np.repeat(np.arange(len(i)), count)
    row = np.arange(len(index)) + np.repeat(end - count.cumsum(), count)
    t = (ys[row] - i[index, 1]) / (j[index, 1] - i[index, 1])
    z = i[index, 2] + t * (j[index, 2] - i[index, 2])
    result = np.full((len(xs), len(ys)), -np.inf)
    np.maximum.at(result, (col[index], row), z)
    return result


class _Orbit:
    """Measure skin contact in the same frame as the front clay reference."""

    def __init__(self, eye, rim, face, sign, top, height, lower, count=241):
        v, self.f = eye
        self.v = v
        cx, cy, _ = (v.min(0) + v.max(0)) / 2
        rx, ry, _ = np.ptp(v, axis=0) / 2
        self.rx = rx
        self.u = np.linspace(.28, .999, count)
        self.xs = cx + sign * rx*self.u
        self.ys = cy + ry*np.linspace(-1.01, 1.01, 4*count+1)
        self.skin = np.maximum(_depth(*face, self.xs, self.ys), _depth(*rim, self.xs, self.ys))
        self.x = sign*self.xs/height
        self.down = (top-self.ys)/height
        self.height = height
        x, y = np.array(lower).T
        self.target = np.interp(self.x, x, y)
        self.last = x[-1]
        # The analytic field is a shear constant through globe thickness:
        # moving only Z as a function of X and Y keeps its Jacobian at one.
        u = sign*(v[:, 0]-cx)/rx
        outer = np.maximum(0, (u - .38)/.62)
        # Hold the entire triangles intersecting the protected meridians,
        # including the vertices on their outer side.
        self.pinned = np.unique(self.f[(u[self.f] <= .34).any(1)])
        outer[self.pinned] = 0
        down = (cy - v[:, 1])/ry
        self.base = rx*outer**2
        self.diagonal = self.base*.5*(down + np.hypot(down, .10))
        # Compact support for the transition out of the fixed cornea.
        t = np.clip((u-.36)/.155, 0, 1)
        self.collar = rx*t*t*(3-2*t)*np.exp(-((u-.48)/.13)**2)*np.clip((down+.05)/.46,0,1)
        self.collar[self.pinned] = 0
        self.z = self.depth(v)
        self.before = self.measure(self.z)

    def depth(self, v):
        return _depth(v, self.f, self.xs, self.ys)

    def measure(self, z):
        visible = z > self.skin
        active = visible.any(1)
        exposed = visible[np.arange(len(z)), np.isfinite(z).argmax(1)]
        first = visible.argmax(1)
        low = self.down[first]
        error = low - self.target
        band = (self.u >= .40) & (self.x <= self.last)
        contact = band & active
        # Do not get credit for erasing part of the intended aperture.
        # Report true absolute error on visible tracks separately from the
        # optimisation cost, which penalises missing outer samples.
        residual = np.where(active, np.abs(error), .04)
        runs = np.sum(visible[:, 1:] & ~visible[:, :-1], axis=1)
        return dict(open_edges=int(exposed.sum()), splits=int(np.maximum(0, runs-1).sum()),
                    islands=int((active[1:] & ~active[:-1]).sum()),
                    extent=round(float(self.x[active].max(initial=0)), 5),
                    deficit=int(np.sum(contact & (error > .015))),
                    contact_mae_mm=round(float(np.mean(abs(error[contact]))*self.height*1000), 4)
                    if contact.any() else None,
                    loss_mm=round(float(np.mean(residual[band])*self.height*1000), 4)
                    if band.any() else None)

    def displacement(self, a, b, c=0):
        out = self.v.copy()
        out[:, 2] -= a*self.base + b*self.diagonal + c*self.collar
        return out.astype(np.float32).astype(float)

    def clearance(self):
        # Require skin over the exposed globe perimeter and beyond the
        # reference. Preserve slack for the protected central meridians.
        outside = ((self.down > self.target[:, None]+.014)
                   | (self.x[:, None] > self.last+.002))
        exposed = self.z > self.skin
        exterior = outside & (self.u[:, None] >= .54)
        exterior[np.arange(len(self.z)), np.isfinite(self.z).argmax(1)] = True
        select = exterior & exposed
        depth = self.z[select]
        delta = depth - self.skin[select] + .00008
        # The projected XY coordinates never change. Interpolate the two
        # basis fields on the actual triangles, then re-cast the result.
        a = depth - self.depth(self.displacement(1, 0))[select]
        b = depth - self.depth(self.displacement(0, 1))[select]
        return np.array([a, b, delta])

    def candidate(self, a, b, c=0):
        pos = self.displacement(a, b, c)
        shift = self.v[:, 2] - pos[:, 2]
        if shift.max() > .44*self.rx:
            return None
        original = normals(self.v, self.f)
        n = normals(pos, self.f)
        if (np.any((original*n).sum(1) <= 0)
                or np.any(np.linalg.norm(n, axis=1) < .5*np.linalg.norm(original, axis=1))):
            return None
        depth = self.depth(pos)
        info = self.measure(depth)
        if (info["open_edges"] or info["islands"] or info["splits"]
                or info["contact_mae_mm"] is None
                or info["loss_mm"] >= self.before["loss_mm"]
                or info["contact_mae_mm"] >= self.before["contact_mae_mm"]
                or info["deficit"] >= self.before["deficit"]
                or info["extent"] < self.last-.022 or info["extent"] > self.last+.002
                or not np.array_equal(depth[self.u <= .34], self.z[self.u <= .34])):
            return None
        info["max_shift_mm"] = round(float(1000*shift.max()), 4)
        return info, pos


def _solve(pair):
    a, b, gap = np.hstack([eye.clearance() for eye in pair])
    if not len(gap) or not np.isfinite(gap).all():
        return None
    best = None
    # At each ratio solve all sampled inequalities on both eyes at once.
    # This is a bounded local geometry solve, independent of review rounds.
    for slope in (0, .5, 1, 1.5, 2, 2.5, 3, 4, 5, 7):
        support = a + slope*b
        if np.any(support <= 0):
            continue
        gain = float(np.max(gap/support))
        for margin in (1.01, 1.10, 1.20):
            coeffs = gain*margin, gain*margin*slope
            trial = [eye.candidate(*coeffs) for eye in pair]
            if all(trial):
                score = sum(row["loss_mm"]+.025*row["max_shift_mm"] for row, _ in trial)
                if best is None or score < best[0]:
                    best = score, coeffs, trial
    if best is None or not all(info["deficit"] for info, _ in best[2]):
        return best
    # Fit the residual near the protected boundary only if both eyes still
    # extend below their target. The upper bound is 2% of globe radius.
    _, gains, _ = best
    for fraction in (.005, .010, .015, .020):
        coeffs = (*gains, fraction)
        trial = [eye.candidate(*coeffs) for eye in pair]
        if not all(trial):
            continue
        if all(out["deficit"] < prev["deficit"] and out["contact_mae_mm"] < prev["contact_mae_mm"]
               and out["loss_mm"] < prev["loss_mm"]
               for (out, _), (prev, _) in zip(trial, best[2])):
            best = (sum(row["loss_mm"]+.025*row["max_shift_mm"] for row, _ in trial),
                    coeffs, trial)
    return best


def fit(doc, data, lower):
    """Commit both eyes or neither. Never compensate by changing skin or UVs."""
    if not lower:
        return {"status": "no_bilateral_reference"}
    meshes = {m["name"]: m for m in doc["meshes"]}
    regions = meshes["Face"]["extras"]["regions"]
    labels = np.repeat(list(regions), list(regions.values()))

    def read(name):
        return triangles(doc, data, meshes[name]["primitives"][0])

    face = read("Face")
    y = face[0][labels == "Face", 1]
    pair = [_Orbit(read("Eye_"+s), read("FaceRim_"+s), face, sign, y.max(), np.ptp(y), lower)
            for s, sign in (("L", 1), ("R", -1))]
    proof = dict(meridians=len(pair[0].u), reference=lower,
                 before={s: eye.before for s, eye in zip("LR", pair)})
    # A wide stylised eye alone is not evidence. Require both an uncovered
    # globe edge and descent below the subject's measured clay contour.
    flags = [q.before["open_edges"] >= 3 and q.before["deficit"] >= 3 for q in pair]
    if not any(flags):
        return dict(proof, status="unchanged")
    if not all(flags):
        raise ValueError("外眼角眼球穿出只在单侧得到证实，双眼联合修复已停止")
    result = _solve(pair)
    if not result:
        raise ValueError("外眼角眼球穿出，未找到能同时保护中央眼区和双眼收口的曲面")
    _, coeffs, trial = result
    writes = []
    after = {}
    for side, orbit, (info, pos) in zip("LR", pair, trial):
        attrs = meshes["Eye_"+side]["primitives"][0]["attributes"]
        moved = pos[:, 2] != orbit.v[:, 2]
        patch = np.unique(orbit.f[moved[orbit.f].any(1)])
        patch = np.setdiff1d(patch, orbit.pinned)
        n = np.zeros_like(pos)
        np.add.at(n, orbit.f.ravel(), np.repeat(normals(pos, orbit.f), 3, axis=0))
        length = np.linalg.norm(n[patch], axis=1)
        if not np.all(length > 0):
            raise ValueError("外眼角收口后法线退化")
        writes.append((attrs["POSITION"], pos, attribute(doc, data, attrs["NORMAL"]),
                       patch, n[patch]/length[:, None]))
        after[side] = dict(info, moved=int(moved.sum()), pinned=len(orbit.pinned))
    for idx, pos, normal, patch, updated in writes:
        attribute(doc, data, idx)[:] = pos
        normal[patch] = updated
        doc["accessors"][idx].update(min=pos.min(0).tolist(), max=pos.max(0).tolist())
    return dict(proof, status="fitted", gains=list(coeffs), after=after)
