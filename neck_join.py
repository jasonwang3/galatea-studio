"""Local correction of compressed triangles on the underside of a fused jaw.

All positions are in metres. Only run after the head and torso actually share
edges. No stored vertex index or character identifier is used across exports.
"""

import manifold3d as md
import numpy as np

from mesh_repair import ease, normals


# Diagnostic trigger, not the face or artwork approval threshold.
SHARP = 25.
MAX_COLLAPSES = 16


def _weights(v, f, labels, height):
    face, torso = labels == "Face", labels == "Torso"
    t = (v[face, 1].max() - v[:, 1]) / height
    x, z = abs(v[:, 0])/height, v[:, 2]/height
    # Use the actual join, even where the ownership band crosses the midline.
    seam = f[face[f].any(1) & torso[f].any(1)]
    distance = np.full(len(v), 100, dtype=int)
    distance[seam] = 0
    band = ((face | torso) & (t > .85) & (t < 1.06) & (x < .21)
            & (z > .06) & (z < .214))
    local = f[band[f].any(1)]
    for _ in range(6):
        np.minimum.at(distance, local.ravel(), np.repeat(distance[local].min(1)+1, 3))
    # Do not pull on the chin tip, lateral cheek, mouth or neck shaft.
    return (band * ease((6-distance)/3) * ease((t-.85)/.045)
            * ease((1.06-t)/.03) * ease((z-.06)/.055)
            * ease((.214-z)/.021) * ease((.21-x)/.045))


def _unit(vec):
    return vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-15)


def _bends(p, f, active):
    """Pair actual shared edges. The outer ring of the local patch is open."""
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    key = np.minimum(a, b)*len(p) + np.maximum(a, b)
    order = np.argsort(key)
    at = np.flatnonzero(np.diff(key[order]) == 0)
    i, j = order[at], order[at+1]
    selected = active[a[i]] | active[b[i]]
    i, j = i[selected], j[selected]
    n = _unit(normals(p, f))
    cos = (n[i//3]*n[j//3]).sum(1)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))), np.column_stack((a[i], b[i]))


def _relax(p, f, weight, steps):
    """Fit edges to neighbouring tangent planes, separating tangential drift."""
    a, b = f.ravel(), f[:, [1, 2, 0]].ravel()
    count = np.maximum(1, np.bincount(a, minlength=len(p)))[:, None]

    def mean(fields):
        return np.stack([np.bincount(a, c, minlength=len(p)) for c in fields.T], axis=1)/count

    # Area weighting prevents a tiny curled triangle from dictating the target.
    n = _unit(mean(np.repeat(normals(p, f), 3, axis=0)))
    for _ in range(4):
        n = _unit(mean(n[b]))
    plane = _unit(n[a]+n[b])
    q = p.copy()
    for _ in range(steps):
        laplace = mean(q[b])-q
        tangent = laplace - n*(laplace*n).sum(1, keepdims=True)
        normal = mean(plane * ((q[b]-q[a])*plane).sum(1, keepdims=True))
        q += weight[:, None]*(.25*tangent + .66*normal)
    return q


def _collapse_gain(p, f, drop, dest):
    """Check the vertex links, winding and shape of all replacement triangles."""
    fan = f[(f == drop).any(1)]
    other = f[(f == dest).any(1)]
    shared = (fan == dest).any(1)
    opposite = set(fan[shared].ravel()) - {drop, dest}
    common = set(fan.ravel()).intersection(other.ravel()) - {drop, dest}
    if shared.sum() != 2 or len(opposite) != 2 or common != opposite:
        return None
    old = fan[~shared]
    new = np.where(old == drop, dest, old)
    # A tetrahedron can share the two link vertices *and* their edge.
    # Its collapse would leave two opposite copies of the same triangle.
    existing = {tuple(sorted(tri)) for tri in other}
    if any(tuple(sorted(tri)) in existing for tri in new):
        return None
    before, after = normals(p, old), normals(p, new)
    area = np.linalg.norm(after, axis=1)
    lengths = np.linalg.norm(p[new] - p[new[:, [1, 2, 0]]], axis=2)
    if (not len(old) or np.any(area < np.maximum(1e-13, .15*np.linalg.norm(before, axis=1)))
            or np.any((_unit(before)*_unit(after)).sum(1) <= .02)
            or np.any(2*np.sqrt(3)*area < .12*(lengths**2).sum(1))):
        return None
    band = np.zeros(len(p), bool)
    band[fan] = True
    patch = f[band[f].any(1)]
    trial = _retire(patch, drop, dest)
    a, _ = _bends(p, patch, band)
    b, _ = _bends(p, trial, band)
    if not b.size or b.max() > a.max():
        return None
    # Penalise short, severe turns even on very low area fans.
    return float(np.sum(a**4) - np.sum(b**4))


def _retire(f, drop, dest):
    retained = f[~((f == drop).any(1) & (f == dest).any(1))]
    retained[retained == drop] = dest
    return retained


def _simplify(p, f, labels, weight, limit):
    """Only collapse remaining sharp fans, strictly within one source region."""
    removed = []
    for _ in range(MAX_COLLAPSES):
        angles, edges = _bends(p, f, weight > 0)
        sites = np.argsort(-angles)
        seeds = edges[sites[angles[sites] > SHARP][:5]]
        if not len(seeds):
            break
        fan = f[np.isin(f, seeds).any(1)]
        pairs = {(a, b) for tri in fan for a in tri for b in tri if a != b}
        best = None
        for drop, dest in sorted(pairs):
            distance = np.linalg.norm(p[dest]-p[drop])
            if (min(weight[drop], weight[dest]) <= .5 or labels[drop] != labels[dest]
                    or distance > limit):
                continue
            gain = _collapse_gain(p, f, drop, dest)
            if gain is None:
                continue
            score = gain/(1 + 1000*distance)
            if score > SHARP**4/5 and (best is None or score > best[0]):
                best = score, drop, dest
        if best is None:
            break
        _, drop, dest = best
        f = _retire(f, drop, dest)
        removed.append((drop, dest))
    return f, removed


def _candidate(p, f, labels, weight, height, chin, before, steps):
    active = weight > 0
    q = _relax(p, f, weight, steps)
    skull = labels == "Face"
    # A low cut may reach the actual chin datum. Pin its height and prevent
    # another ring from becoming a new, lower landmark.
    q[skull, 1] = np.maximum(chin, q[skull, 1])
    q[skull & (p[:, 1] == chin), 1] = chin
    # Compare the coordinates that the GLB stores, including float rounding.
    q[active] = q[active].astype(np.float32)
    peak = float(np.linalg.norm(q-p, axis=1).max())
    if not np.isfinite(peak) or peak > min(.0006, .0025*height):
        return None
    touched = f[active[f].any(1)]
    old, new = normals(p, touched), normals(q, touched)
    if (np.any((old*new).sum(1) <= 0)
            or np.any(np.linalg.norm(new, axis=1) < .2*np.linalg.norm(old, axis=1))):
        return None
    faces, removed = _simplify(q, f, labels, weight, min(.00058, .0026*height))
    after, _ = _bends(q, faces, active)
    if (not after.size or after.max() >= before.max() or np.mean(after**2) >= np.mean(before**2)
            or np.count_nonzero(after > SHARP) >= np.count_nonzero(before > SHARP)):
        return None
    return q, removed, after, peak


def repair(v, f, counts, names):
    """Choose a bounded local repair, or retain the unmodified fused mesh."""
    labels = np.repeat(names, counts)
    face = labels == "Face"
    if not face.any() or not np.any(labels == "Torso"):
        return v, f, counts, None
    # Registration and plane fitting must see the same float32 positions.
    # Otherwise rebuilding from an exported GLB subtly changes the weights.
    stored = v.astype(np.float32).astype(float)
    height = float(np.ptp(stored[face, 1]))
    if height <= 0:
        return v, f, counts, None
    weight = _weights(stored, f, labels, height)
    active = weight > 0
    if not np.any(active):
        return v, f, counts, None
    # Include a fixed one-ring collar when estimating the normals.
    rim = np.zeros(len(v), bool)
    rim[f[active[f].any(1)]] = True
    ids, inv = np.unique(f[rim[f].any(1)], return_inverse=True)
    patch, p = inv.reshape(-1, 3), stored[ids]
    before, _ = _bends(p, patch, active[ids])
    if not np.any(before > SHARP):
        return v, f, counts, None
    proof = dict(before_deg=float(before.max()), sharp_before=int(sum(before > SHARP)),
                 active=int(active.sum()), applied=False)
    chin = stored[face, 1].min()
    # The smaller step budget limits displacement if the first solve fails
    # a geometric constraint. Commit only a verified closed mesh.
    for steps in (12, 8):
        result = _candidate(p, patch, labels[ids], weight[ids], height, chin, before, steps)
        if result is None:
            continue
        q, removed, after, peak = result
        trial = v.copy()
        trial[ids[active[ids]]] = q[active[ids]]
        faces = f
        kept = np.ones(len(v), bool)
        for drop, dest in removed:
            faces = _retire(faces, ids[drop], ids[dest])
            kept[ids[drop]] = False
        if removed:
            trial, faces = trial[kept], (kept.cumsum()-1)[faces]
        if (len(f)-len(faces) != 2*len(removed)
                or np.float32(trial[face[kept], 1].min()) != chin):
            continue
        solid = md.Manifold(md.Mesh64(trial.astype(np.float32).astype(float), faces.astype(np.uint64)))
        if solid.status() != md.Error.NoError or solid.genus() != 0 or len(solid.decompose()) != 1:
            continue
        proof.update(applied=True, after_deg=float(after.max()), sharp_after=int(sum(after > SHARP)),
                     max_shift_mm=peak*1000, removed=len(removed), steps=steps)
        return trial, faces, [int(np.sum(labels[kept] == name)) for name in names], proof
    proof.update(deferred="颏颈局部拟合未能同时保护三角形、闭合性和曲面转折")
    return v, f, counts, proof
