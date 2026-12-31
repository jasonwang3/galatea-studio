"""Static surface solve on the current loft, before UV baking or export."""

import numpy as np
import face_shape
from mesh_audit import band_bend


def fade(q):
    q = np.clip(q, 0, 1)
    return q * q * (3 - 2 * q)


def fair_columns(t, columns, scale):
    levels = np.linspace(t[0], t[-1], 73)
    sample = np.array([np.interp(levels, t, v) for v in columns.T]).T
    second = np.diff(np.eye(len(levels)), n=2, axis=0)
    mass = np.ones(len(levels))
    mass[:5] = mass[-5:] = 1e4
    lam = (scale / (levels[1] - levels[0])) ** 4
    smooth = np.linalg.solve(
        np.diag(mass) + lam * second.T @ second, mass[:, None] * sample
    )
    return np.array([np.interp(t, levels, v) for v in (smooth - sample).T]).T


def protect_tangents(x, z):
    u = abs(x)
    oblique = u * np.cos(np.deg2rad(40)) + z * np.sin(np.deg2rad(40))
    return fade((u.max(1, keepdims=True) - u - 0.002) / 0.011) * fade(
        (oblique.max(1, keepdims=True) - oblique - 0.002) / 0.009
    )


def lateral(t, p):
    # Parameterize by polar angle instead of x near the vertical tangent.
    # Ear cut, silhouette and the orbital cap are fixed boundaries.
    ids = np.flatnonzero((t > 0.596) & (t < 0.853))
    if len(ids) < 12:
        return p
    x, z = p[ids].transpose(2, 0, 1)
    angle = np.arctan2(abs(x), z)
    radius = np.hypot(x, z)
    grid = np.linspace(0.52, 1.5, 85)
    result = p.copy()
    for sign in (-1, 1):
        traces = []
        for a, r, u in zip(angle, radius, x):
            idx = np.flatnonzero(sign * u > 0)
            idx = idx[np.argsort(a[idx])]
            traces.append(np.interp(grid, a[idx], r[idx]))
        delta = fair_columns(t[ids], np.array(traces), 0.023)
        corr = np.array([np.interp(a, grid, d) for a, d in zip(angle, delta)])
        levels = t[ids, None]
        mix = (
            fade((sign * x - 0.183) / 0.066)
            * fade((z - 0.06) / 0.093)
            * fade((levels - 0.646) / 0.037)
            * fade((0.838 - levels) / 0.057)
            * fade((angle - 0.55) / 0.22)
            * fade((1.49 - angle) / 0.2)
        )
        shift = 0.006 * np.tanh(corr / 0.006) * mix * protect_tangents(x, z)
        result[ids] += p[ids] * (shift / np.maximum(radius, 0.03))[:, :, None]
    return result


def outline(t, p):
    return face_shape.sample(zip(t, p, strict=True))


def errors(shape, ref):
    diff = abs(shape - ref)
    return np.array([[a.mean(), a.max()] for a in [diff[0], diff[1, 5:], diff[2, 5:]]])


def bends(t, p, mouth):
    rows = {-a: list(map(tuple, b)) for a, b in zip(t, p)}
    if mouth:
        return band_bend(rows, (0.04, 0.07, 0.10, 0.13, 0.16), 79, 94)
    return band_bend(rows, (0.52, 0.57, 0.62, 0.67, 0.72), 69, 79)


def lateral_cost(t, p):
    # Use a fixed set of independent normal profiles in oblique space.
    sel = (t > 0.637) & (t < 0.816)
    rows = []
    a = np.linspace(0.72, 1.25, 18)
    for x, z in p[sel].transpose(0, 2, 1):
        k = x > 0
        phi = np.arctan2(x[k], z[k])
        ix = np.argsort(phi)
        rows.append(np.interp(a, phi[ix], np.hypot(x[k], z[k])[ix]))
    slopes = np.gradient(np.array(rows), t[sel], axis=0)
    turn = np.diff(np.arctan(slopes), axis=0)
    return float(np.mean(turn**2) ** 0.5)


def mouth_candidates(t, p, ref):
    # Constrain profile offsets at nose base, vermilion and labiomental fold.
    # Fit a smooth residual across adjoining samples, preserving the cheek datum.
    levels = face_shape.LEVELS[5:10]
    residual = (ref - outline(t, p))[2, 5:10]
    kernel = lambda a, b: np.exp(-0.5 * ((a[:, None] - b[None, :]) / 0.017) ** 2)
    dz = kernel(t, levels) @ np.linalg.solve(
        kernel(levels, levels) + np.eye(5) * 0.14, residual
    )
    x, z = p.transpose(2, 0, 1)
    gate = fade((t - 0.775) / 0.024) * fade((0.926 - t) / 0.021)
    front = (
        fade((z - 0.25) / 0.075)
        * fade((0.116 - abs(x)) / 0.042)
        * protect_tangents(x, z)
    )
    ids = np.flatnonzero((t > 0.746) & (t < 0.945))
    u = np.linspace(0, 0.115, 47)
    tracks = []
    for row in p[ids]:
        a = row[(row[:, 0] >= 0) & (row[:, 1] > 0.20)]
        if len(a) < 2:
            return
        tracks.append(np.interp(u, *a[a[:, 0].argsort()].T))
    fair = fair_columns(t[ids], np.array(tracks), 0.013)
    blend = np.zeros_like(z)
    for i, v in zip(ids, fair):
        blend[i] = np.interp(abs(x[i]), u, v)
    # An independent outer transition relaxes the broad crease while a
    # narrower midline term follows the measured lip profile.
    for width in (0.037, 0.053):
        target = dz[:, None] * np.exp(-((x / width) ** 2))
        for gain in (0.78, 0.49, 0.26):
            corr = gain * target + blend * 0.84 * fade(abs(x) / 0.036)
            candidate = p.copy()
            candidate[:, :, 1] += 0.007 * np.tanh(corr / 0.007) * front * gate[:, None]
            yield candidate


def oblique_jaw(t, p, ref, limits):
    """Restore a deficient oblique support without widening the front or moving the tip."""
    if not limits or not limits.get("40"):
        return p, None
    shape=outline(t,p)
    base=errors(shape,ref)
    ceiling=np.array([limits["40"][k] for k in ("mean_abs","max_abs")])
    residual=ref[1,5:]-shape[1,5:]
    if np.all(base[1]<=ceiling) or np.count_nonzero(residual>0)<5:
        return p, None
    # Change the lateral coordinate at the 40-degree tangent, not its
    # depth. The reference cheek, outermost x, centre and mouth stay fixed.
    c,s=np.cos(np.deg2rad(40)),np.sin(np.deg2rad(40))
    x,z=p.transpose(2,0,1)
    u=abs(x)
    ridge=u*c+z*s
    slack=u.max(1,keepdims=True)-u
    mask=fade((.037-(ridge.max(1,keepdims=True)-ridge))/.034)
    mask*=fade((slack-.006)/.017)
    mask*=fade((u-.012-.086*fade((.961-t[:,None])/.022))/.031)
    span=fade((t-.817)/.045)*fade((.998-t)/.017)
    # Average adjacent supported rows to avoid a step at a contour station.
    kernel=np.exp(-.5*((t[:,None]-face_shape.LEVELS[5:])/.023)**2)
    need=np.clip((kernel@residual)/np.maximum(1e-12,kernel.sum(1)),0,.0042)/c
    dx=np.sign(x)*mask*(span*need)[:,None]
    previous=bends(t,p,True)
    for fraction in (1.,.66,.33):
        candidate=p.copy()
        candidate[:,:,0]+=fraction*dx
        trial=outline(t,candidate)
        score=errors(trial,ref)
        if (not np.allclose(trial[[0,2]],shape[[0,2]],rtol=0,atol=1e-10)
                or np.any(abs(trial[1,5:]-ref[1,5:])>abs(residual)+1e-9)
                or not np.all(score[1]<base[1]) or np.any(score[1]>ceiling)
                or bends(t,candidate,True)>previous):
            continue
        return candidate,dict(before=base[1].tolist(),after=score[1].tolist(),
                              limits=ceiling.tolist(),peak=float(abs(dx).max()*fraction))
    return p,None


def solve(sections, ref, fit, *, lip_join=False, limits=None):
    y = np.array([a for a, _ in sections], dtype=float)
    h = np.ptp(y)
    if h <= 0 or not np.all(np.diff(y) > 0):
        raise ValueError("静态联合拟合缺少连续截面")
    t = (y - y[0]) / h
    scale = np.array([fit.get("head_width", 1), fit.get("head_depth", 1)]) / h
    original = np.array([r for _, r in sections]) * scale
    base = errors(outline(t, original), ref)
    result = original
    cheek = bends(t, original, False)
    lip = bends(t, original, True)
    cost = lateral_cost(t, original)
    best = cost
    outer = lateral(t, original)
    for gain in (1.0, 0.62, 0.32):
        candidate = original + gain * (outer - original)
        # Do not let improved local curvature buy worse silhouette errors.
        if np.any(errors(outline(t, candidate), ref) > base + 1e-8):
            continue
        score = lateral_cost(t, candidate)
        if score < best and bends(t, candidate, False) <= cheek:
            best, result = score, candidate
    # A small correction on the frontal cheek silhouette counters the
    # residual of the ear splice. Keep the oblique tangency stationary.
    front = result.copy()
    x, z = front.transpose(2, 0, 1)
    ux = abs(x)
    side = ux.max(axis=1, keepdims=True)
    ridge = ux * np.cos(np.deg2rad(40)) + z * np.sin(np.deg2rad(40))
    gap = ridge.max(1, keepdims=True) - ridge
    width_error = ref[0, 3] - outline(t, result)[0, 3]
    effect = (
        np.exp(-0.5 * ((t[:, None] - face_shape.LEVELS[3]) / 0.025) ** 2)
        * fade((t[:, None] - 0.668) / 0.045)
        * fade((0.799 - t[:, None]) / 0.038)
        * fade((ux - side + 0.042) / 0.036)
        * fade((gap - 0.004) / 0.022)
    )
    x += np.sign(x) * np.clip(0.075 * width_error, -0.00058, 0.00058) * effect
    if (
        np.all(errors(outline(t, front), ref) <= errors(outline(t, result), ref) + 1e-8)
        and lateral_cost(t, front) <= cost
        and bends(t, front, False) <= cheek
    ):
        result = front
        best = lateral_cost(t, front)
    initial = result
    guard = errors(outline(t, initial), ref)
    minimum = float("inf")
    for candidate in mouth_candidates(t, initial, ref):
        e = errors(outline(t, candidate), ref)
        if np.any(e > guard + 1e-8):
            continue
        angle = bends(t, candidate, True)
        if angle > min(lip, 9.8):
            continue
        score = e[2, 0] + 0.5 * e[2, 1] + 0.00015 * angle
        if score < minimum:
            minimum, result = score, candidate
    if lip_join:
        # Leave clearance for the later vermilion union. Relax the oral
        # shoulder on fixed lateral tracks while pinning the profile midline.
        x,z=result.transpose(2,0,1)
        sel=(t>.735)&(t<.945)
        tracks=np.linspace(0,.10,41)
        values=[]
        for row in result[sel]:
            front=row[(row[:,0]>=0)&(row[:,1]>.18)]
            values.append(np.interp(tracks,*front[front[:,0].argsort()].T))
        corr=fair_columns(t[sel],np.array(values),.019)
        displacement=np.zeros_like(z)
        for i,offset in zip(np.flatnonzero(sel),corr):
            displacement[i]=np.interp(abs(x[i]),tracks,offset)
        mask=fade((t-.776)/.023)*fade((.874-t)/.03)
        displacement*=fade(abs(x)/.022)*fade((.096-abs(x))/.031)*fade((z-.23)/.06)*mask[:,None]
        candidate=result.copy()
        candidate[:,:,1] += np.minimum(np.clip(displacement,-.0026,.0026),z.max(axis=1,keepdims=True)-z)
        if (bends(t,candidate,True)<bends(t,result,True)
                and np.all(errors(outline(t,candidate),ref)<=errors(outline(t,result),ref)+1e-8)):
            result=candidate
    result,oblique=oblique_jaw(t,result,ref,limits)
    for (_, ring), v, a, b in zip(
        sections, result / scale, original, result, strict=True
    ):
        for i in np.flatnonzero(np.any(a != b, axis=1)):
            ring[i] = tuple(map(float, v[i]))
    return dict(
        lateral=[cost, best],oblique=oblique,
        under_eye=[cheek, bends(t, result, False)],
        mouth=[lip, bends(t, result, True)],
        before=base.tolist(),
        after=errors(outline(t, result), ref).tolist(),
        max_shift=float(np.max(abs(result - original))),
    )


def protected_limits(baseline, attempts):
    """Tighten the original silhouette ceilings after each accepted shape."""
    cap = {v: dict(values) for v, values in baseline.items()}
    for a in attempts:
        if not a.get("face_shape", {}).get("approved"):
            continue
        for view, item in a["projection"]["face_shape"].items():
            for metric in ("mean_abs", "max_abs"):
                cap[view][metric] = min(cap[view][metric], item[metric])
    return cap


def revert_group(attempts, proposed, group):
    """Retain independent edits only. Do not invent a replacement control."""
    if not attempts:
        return None
    old = attempts[-1]["fit"]
    changed = {
        k for k in proposed.keys() | old.keys() if proposed.get(k, 1) != old.get(k, 1)
    }
    if not (changed & group and changed - group):
        return None
    kept = dict(proposed)
    for k in changed & group:
        if k in old:
            kept[k] = old[k]
        else:
            kept.pop(k, None)
    return kept


def _section_light(t,p,part,i,side):
    """Finite-area diffuse response of the nearest surface along each ray."""
    import facial_planes as fp
    u,v=fp._samples(part,i,side)
    # Orthographic ray / piecewise linear section intersections.
    rays=np.concatenate((u[0]-.011,u[0],u[0]+.011))
    c,s=np.cos(np.deg2rad(40*i if i<2 else 90)),np.sin(np.deg2rad(40*i if i<2 else 90))
    sel=(t>.61)&(t<.94);y=t[sel]
    x,z=p[sel].transpose(2,0,1)
    q=x*c+z*s;d=z*c-x*s
    a=q[:,:,None]; b=np.roll(a,-1,axis=1)
    hit=((a<=rays)&(rays<b))|((b<=rays)&(rays<a))
    m=np.divide(rays-a,b-a,out=np.zeros_like(hit,float),where=hit)
    depths=np.where(hit,d[:,:,None]+m*(np.roll(d,-1,axis=1)-d)[:,:,None],-np.inf).max(axis=1)
    def depth(offset,dh):
        return np.array([np.interp(yq+dh,y,col) for yq,col in zip(v[:2].T,depths[:,offset:offset+3].T)]).T
    args=[depth(6,0),depth(0,0),depth(3,.012),depth(3,-.012)]
    if not np.isfinite(args).all():return
    gx=(args[0]-args[1])/.022
    gy=(args[2]-args[3])/.024
    light=78*(.71+.69*gy+.15*gx)/np.sqrt(1+gx*gx+gy*gy)
    return light[0]-light[1]


def _projected(t,p):
    import facial_planes as fp
    samples={}
    for i in range(3):
        for side in ((1,-1) if not i else (1,)):
            field={}
            for part in fp._SECTIONS:
                r=_section_light(t,p,part,i,side)
                if r is not None:field[part]=np.round(r,3).tolist()
            samples[fp._key(i,side)]=field
    return samples


def _volume_modes(t,p):
    """Twelve symmetric, compactly supported changes to surface depth."""
    x,z=p.transpose(2,0,1)
    a=np.arctan2(abs(x),z)
    y=t[:,None]
    # Leave an extra ring below the last exported temple sample (.69).
    mask=(fade((abs(x)-.124)/.056)*fade((z-.06)/.074)
            *fade((y-.697)/.042)*fade((.925-y)/.056)
            *fade((a-.24)/.24)*fade((1.41-a)/.29))
    # Reserve the exact front, oblique and sagittal supports on both sides.
    mask*=protect_tangents(x,z)
    mask*=fade((z.max(1,keepdims=True)-z-.003)/.021)
    direction=p/np.maximum(np.linalg.norm(p,axis=2,keepdims=True),.05)
    for phi in (.48,.74,1.06):
        for height in (.70,.756,.806,.85):
            r=((a-phi)/.197)**2+((y-height-.026*(phi-a))/.049)**2
            weight=.003*mask*np.exp(-.5*r)
            yield direction*weight[:,:,None]



def _lower_lid_join(t,p):
    """Smooth the transition below the lower lid in fixed physical meridians.

    Keep the lateral cheek tracks outside the solve. The normal sections
    converge toward the jaw, so filtering by vertex index would drag the
    correction sideways across the surface.
    """
    ids=np.flatnonzero((t>=.658)&(t<=.834))
    if len(ids)<6 or p[:,:,0].max()<=0:
        return np.zeros_like(p)
    x,z=p[ids].transpose(2,0,1)
    w=p[:,:,0].max()
    u=np.abs(x)/w
    gate=fade((t[ids,None]-.697)/.011)*fade((.809-t[ids,None])/.037)
    blend=gate*fade((u-.36)/.15)*fade((.813-u)/.118)*fade((z-.104)/.103)
    blend*=fade((.666-np.arctan2(abs(x),z))/.118)*protect_tangents(x,z)*fade((z.max(1,keepdims=True)-z-.003)/.02)
    coords=np.linspace(.34,.82,93)
    delta=np.zeros_like(p)
    for side in (1,-1):
        cells=[]
        for xx,zz in zip(x*side,z):
            keep=(xx>0)&(zz>=zz[np.argmax(xx)])
            if keep.sum()<6:
                return np.zeros_like(p)
            order=xx[keep].argsort()
            cells.append(np.interp(coords,xx[keep][order]/w,zz[keep][order]))
        corr=fair_columns(t[ids],np.asarray(cells),.013)
        d=np.stack([np.interp(xx,coords,row) for xx,row in zip(u,corr)])
        delta[ids,:,1]+=.003*np.tanh(d/.003)*blend*(x*side>0)
    return delta


def _volume_fit(t,p,target):
    """Linearise a single surface across all cameras, then remeasure it."""
    if len(t)<40 or np.min(np.diff(t))<=0 or np.count_nonzero((t>.61)&(t<.94))<12:
        return p,dict(deferred="面部截面不足")
    ref=_projected(t,p)
    sites=[]
    for k,parts in ref.items():
        for part in parts:
            if part not in target.get(k,{}):continue
            row=target[k][part]
            if np.shape(row)!=(3,) or np.ptp(row)>20 or not np.isfinite(row).all():continue
            sites.append((k,part))
    if len({k[:2] for k,h in sites})<2 or len(sites)<3:
        return p,dict(deferred="缺少跨视角颧颌采样")
    def pack(fields):return np.array([fields[k][h] for k,h in sites]).reshape(-1)
    start=pack(ref)
    goal=pack(target)
    if np.max(abs(goal))<2:
        return p,dict(deferred="原稿缺少可确认的转面")
    # Remove a common light gain before attributing differences to shape.
    ratio=np.clip(np.dot(start,goal)/max(1,goal@goal),.72,1.5)
    diff=start-goal*ratio
    # Re-linearise on the joined surface. Adding a separately calculated
    # correction afterwards would invalidate the cheek normal observations.
    join=bool(bends(t,p,False)>18.)
    base=p+.7*_lower_lid_join(t,p) if join else p
    basis=list(_volume_modes(t,base))
    try:
        here=pack(_projected(t,base)) if join else start
        Q=np.column_stack([pack(_projected(t,base+d))-here for d in basis])
    except KeyError:
        return p,dict(deferred="投影边缘的遮挡关系不稳定")
    gain=np.clip(np.dot(here,goal)/max(1,goal@goal),.72,1.5)
    influence=np.clip(here-goal*gain,-9.,9.)
    M=Q.T@Q+np.eye(len(basis))*3
    weights=np.linalg.solve(M,-Q.T@influence)
    # Project away a rise in either protected cost in the regularised
    # least-squares metric. The nonlinear tests below remain authoritative.
    for measure in (lambda q:bends(t,q,False),lambda q:lateral_cost(t,q)):
        gradient=np.array([measure(base+.35*b)-measure(base-.35*b) for b in basis])/.70
        if np.linalg.norm(gradient)>1e-6:
            cue=np.linalg.solve(M,gradient)
            rhs=gradient@weights+1.25*np.linalg.norm(gradient)
            if rhs>0:weights-=rhs*cue/(gradient@cue)
    shift=np.einsum("ijkl,i->jkl",basis,weights)
    length=np.linalg.norm(shift,axis=2)
    shift*=min(1,.003/max(1e-6,length.max()))
    def guards(mesh):
        return np.array([bends(t,mesh,False),bends(t,mesh,True),lateral_cost(t,mesh)])

    def residual(data):
        return np.sqrt(np.mean(data.reshape(-1,3)**2,axis=1))

    old=guards(p)
    original=outline(t,p)
    previous=residual(diff)
    def rms(x):
        return round(float(np.sqrt(np.mean(x*x))),5)

    record=dict(before=rms(previous),light_gain=round(float(ratio),6),
                guards_before=old.tolist(),trials=[],lower_lid_join=join)
    # A bounded line search on this loft. It never consumes a remote
    # review or changes the ceilings for other body parts.
    for step in (1.,.5,.25):
        candidate=base+shift*step
        trial=dict(step=step)
        record["trials"].append(trial)
        displacement=float(np.linalg.norm(candidate-p,axis=2).max())
        if displacement>.003+1e-10:
            trial["blocked"]="合并位移超界"
            continue
        try:
            errors=residual(pack(_projected(t,candidate))-ratio*goal)
        except KeyError:
            trial["blocked"]="投影缺失"
            continue
        if np.any(errors>previous+1e-8) or rms(previous)-rms(errors)<.05:
            trial["blocked"]="局部偏差未收敛"
            continue
        changed=guards(candidate)
        if (not np.isfinite(changed).all() or np.any(changed>old+1.e-8)
                or not np.allclose(outline(t,candidate),original,rtol=0.,atol=1e-10)):
            trial["blocked"]="口周、眼下、颊侧或轮廓保护"
            continue
        if not _preserves_rings(p,candidate):
            trial["blocked"]="面部截面折叠"
            continue
        proof=[dict(view=v,part=part,before=round(float(a),4),after=round(float(b),4))
               for (v,part),a,b in zip(sites,previous,errors,strict=True)]
        record.update(sites=proof,after=rms(errors),guards_after=changed.tolist(),
                      max_shift=round(displacement,7),
                      changed=int(np.any(p!=candidate,axis=2).sum()))
        return candidate,record
    return p,dict(record,deferred="没有同时满足所有分区和轮廓的步长")


def _preserves_rings(before,after):
    """Tangents on both sides of each loft quad must retain orientation."""
    segment=lambda x: np.roll(x,-1,axis=1)-x
    a,b=segment(before),segment(after)
    return bool(np.all(np.sum(a*b,axis=2)>=.75*np.sum(a*a,axis=2)))


def _chin_delta(t, width, ref, columns):
    """Estimate a lateral residual only on continuous, corroborated spans."""
    level, observed = np.asarray(columns["samples"], float).T
    predicted = np.interp(level, t, width)
    row = np.interp(level, face_shape.LEVELS, ref[0]) - predicted
    column = observed - predicted
    floor = max(.006, 3/columns["height"])
    agrees = (np.sign(row) == np.sign(column)) & (level >= .885) & (level <= .98)
    demand = np.sign(row) * np.minimum(abs(row), abs(column))
    valid = np.flatnonzero(agrees & (abs(demand) >= floor))
    if len(valid) < 8:
        return None
    # Adjacent columns must trace a descending curve. Never bridge a
    # missing band, a sign reversal or a jump onto the neck.
    cuts = ((np.diff(observed[valid]) > .006) | (np.diff(level[valid]) > .002)
            | (np.diff(level[valid]) < -.007) | (np.diff(np.sign(demand[valid])) != 0))
    delta = np.zeros_like(t)
    for run in np.split(valid, np.flatnonzero(cuts)+1):
        if len(run) < 8 or np.ptp(level[run]) < .018:
            continue
        lo, hi = min(level[run]), max(level[run])
        kernel = np.exp(-.5*((t[:, None]-level[run])/.012)**2)
        correction = (kernel @ demand[run])/np.maximum(kernel.sum(1), 1e-12)
        window = fade((t-max(.885, lo-.008))/.029) * fade((min(.999, hi+.019)-t)/.023)
        delta += window * np.clip(correction / 2, -.12*width/2, .08*width/2)
    return delta if np.any(delta) else None


def _ring_turns(p):
    edge = np.roll(p, -1, axis=1) - p
    direction = edge[:, :, 0] + 1j*edge[:, :, 1]
    turn = direction * np.conj(np.roll(direction, 1, axis=1))
    return np.abs(np.rad2deg(np.angle(turn)))


def choose_chin_seam(trials):
    """Keep the original profile unless adjacent rings exhibit the same sharp seam."""
    original, candidate = np.asarray(trials, float).transpose(1, 0, 2, 3)
    count = original.shape[1]
    arc = np.minimum(np.arange(count), count-np.arange(count))/count
    seam = abs(arc-.25) <= 1.5/count
    patch = abs(arc-.25) <= .05+1/count
    before, after = _ring_turns(original), _ring_turns(candidate)
    sharp = before[:, seam] > 25
    if not np.any(sharp[1:] & sharp[:-1]):
        return None
    old, new = before[:, patch], after[:, patch]
    proof = dict(before=float(old.max()), trial=float(new.max()), applied=False)
    if (new.max() >= old.max() or np.any(new > np.maximum(25, old))
            or np.sum(new**2) >= np.sum(old**2)):
        return proof
    for ring, corrected in trials:
        ring[:] = corrected
    proof["applied"] = True
    return proof


def fit_chin(sections, ref, fit, columns):
    """Fit the shaded jaw below the lips without moving the profile or oblique rim."""
    y = np.array([v for v, _ in sections], float)
    h = np.ptp(y)
    if len(y) < 40 or h <= 0 or not np.all(np.diff(y) > 0):
        return dict(deferred="下颌截面不连续")
    t = (y-y[0])/h
    scale = np.array([fit.get("head_width", 1.), fit.get("head_depth", 1.)])/h
    p = np.array([ring for _, ring in sections], float)*scale
    x, z = p.transpose(2, 0, 1)
    width = np.ptp(x, axis=1)
    delta = _chin_delta(t, width, ref, columns)
    if delta is None:
        return dict(deferred="横向宽度与纵向颏缘未共同确认连续偏差")
    u = abs(x)
    ridge = u*np.cos(np.deg2rad(40)) + z*np.sin(np.deg2rad(40))
    gap = ridge.max(1, keepdims=True) - ridge
    # Bound the deformation at the oblique tangent and on small end rings.
    side = fade((u/np.maximum(1e-12, u.max(1, keepdims=True))-.41)/.57)
    # Support gap vanishes quadratically at the tangent. Use a smooth
    # saturation, avoiding a second corner where a hard clamp would end.
    span = -np.expm1(-gap/.012)
    dx = np.sign(x)*side*span*delta[:, None]
    base = outline(t, p)
    prior = abs(base-ref)
    region = delta != 0
    before = _ring_turns(p[region])
    level, observed = np.asarray(columns["samples"], float).T
    residual = abs(np.interp(level, t, width)-observed)
    lip = bends(t, p, True)
    for gain in (1., .65, .35):
        trial = p.copy()
        trial[:, :, 0] += dx*gain
        candidate = np.ptp(trial[:, :, 0], axis=1)
        current = abs(np.interp(level, t, candidate)-observed)
        if (current.mean() >= residual.mean() or np.any(current > residual+1e-10)
                or np.any(np.diff(candidate)[t[:-1] > .88] > 0)
                or not _preserves_rings(p, trial)):
            continue
        after = _ring_turns(trial[region])
        if np.any(after > before + 2.) or np.any(after > 25.):
            continue
        projected = outline(t, trial)
        error = abs(projected-ref)
        if (not np.allclose(projected[1:], base[1:], atol=1e-10, rtol=0)
                or np.any(error[0] > prior[0]+1e-10) or error[0].mean() >= prior[0].mean()
                or bends(t, trial, True) > lip):
            continue
        for (_, ring), old, new in zip(sections, p, trial, strict=True):
            for i in np.flatnonzero(old[:, 0] != new[:, 0]):
                ring[i] = (float(new[i, 0]/scale[0]), ring[i][1])
        return dict(columns=len(level), gain=gain, peak=float(abs(dx).max()*gain),
                    ring_turn=[float(before.max()), float(after.max())],
                    column_error=[float(residual.mean()), float(current.mean())],
                    width_error=[float(a[9:].mean()) for a in (prior[0],error[0])])
    return dict(deferred="下颌位移未通过截面、唇线或三视角保护")


def match_planes(sections,target,fit):
    """Fit only the static head, leaving UVs, topology and the three supports fixed."""
    y=np.asarray([v for v,_ in sections],float)
    if len(y)<40 or np.ptp(y)<=0 or not np.all(np.diff(y)>0):
        return dict(deferred="面部截面无法连续配准")
    t=(y-y[0])/np.ptp(y)
    scale=np.array([fit.get("head_width",1.),fit.get("head_depth",1.)])/np.ptp(y)
    if np.any(scale<=0):
        raise ValueError("头部形体比例无效")
    p=np.asarray([ring for _,ring in sections],float)*scale
    try:
        new,proof=_volume_fit(t,p,target["sections"])
    except (ValueError,np.linalg.LinAlgError) as exc:
        return dict(source=target["source"],deferred="转面测量失败 · "+str(exc))
    if new is not p:
        for (_,ring),a,b in zip(sections,p,new,strict=True):
            for k in np.flatnonzero(np.any(a!=b,axis=1)):
                ring[k]=tuple(map(float,b[k]/scale))
    return dict(source=target["source"],**proof)
