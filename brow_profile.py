"""Sagittal forehead-to-nasion registration for static lofts.

Only the common residual of this character's clay and colour silhouettes
can request extra depth. The mesh, never the renderer, supplies the result.
"""
import numpy as np

from recognition import SheetIssue

LEVELS = np.arange(38, 53, 2)/100
SAMPLES = np.arange(34, 71)/100


def _trace(levels, edge):
    # Same .012 head-height support on reference pixels and exported rings.
    values = np.mean([np.interp(SAMPLES+d, levels, edge) for d in (-.006,0,.006)], axis=0)
    window = (SAMPLES >= .51) & (SAMPLES <= .66)
    base = values[window].min()
    depths = np.interp(LEVELS, SAMPLES, values)-base
    rows = SAMPLES[window & (values <= base+.0016)]
    if (np.ptp(rows) > .098 or values[-1]-base < .007 or depths.max() < .003
            or depths.max() > .052 or np.diff(values[:30]).max() > .012):
        raise SheetIssue("前额至鼻根轮廓缺少可靠的前后转折")
    return dict(root=round(float(np.mean(rows)),5), curve=depths.round(6).tolist())


def trace_view(view, chin):
    height = view.height*chin
    if height < 210:
        raise SheetIssue("侧面参考分辨率不足")
    rows = np.arange(round(.32*height),round(.727*height))
    points = [view.runs(y/view.height)[-1] for y in rows]
    a,b = np.asarray(points).T
    if np.min(b-a) < .3*height or abs(np.diff(b)).max() > .012*height:
        raise SheetIssue("眉弓轮廓受遮挡或有断层")
    return _trace(rows/height,b/height)


def reference(bone, clay_chin, color, color_chin, *, audit=None):
    try:
        a,b = trace_view(bone,clay_chin),trace_view(color,color_chin)
    except SheetIssue as exc:
        if audit is not None:
            audit["deferred"] = str(exc)
        return
    if (abs(a["root"]-b["root"]) > .044 or
            np.max(np.abs(np.subtract(a["curve"],b["curve"]))) > .013):
        if audit is not None:
            audit["deferred"] = "白模和彩稿的眉弓投影不一致"
        return
    return dict(version=1,levels=LEVELS.tolist(),clay=a,color=b)


def _mesh(t, depth, target):
    # A model may have two shallow depressions. Keep the reference section
    # fixed, even when displacement moves the local minimum in the model.
    root = (target["clay"]["root"] + target["color"]["root"])/2
    def sample(at):
        return np.mean([np.interp(at+d,t,depth) for d in (-.006,0,.006)],axis=0)
    values = sample(LEVELS)-sample(root)
    return dict(root=round(root,6),curve=values.round(6).tolist())


def errors(ref, curve):
    return {key: round(float(np.abs(np.subtract(ref[key]["curve"],curve)).mean()),6)
            for key in ("clay","color")}


def _improves(ref, old, new):
    for key in ("clay","color"):
        a,b = [np.abs(np.subtract(ref[key]["curve"],m["curve"])) for m in (old,new)]
        if a.mean()-b.mean() < .0007 or (b > a+.00045).any():
            return False
    return True


def _curtain(t, depth, target, limit):
    """Solve a smooth vertical displacement with a shared, finite step limit."""
    from static_joint import fade
    old = _mesh(t,depth,target)
    y = old["root"]
    left,center,right = np.interp([y-.036,y,y+.036],t,depth)
    if min(left,right)<center-.0008 or max(left,right)<center+.0013:
        raise SheetIssue("网格鼻根与图稿高度不对应")
    gaps = np.array([target[k]["curve"] for k in ("clay","color")])-old["curve"]
    common = np.min(gaps, axis=0)
    if (common>.003).sum() < 4:
        raise SheetIssue("白模与彩稿未共同确认眉弓偏浅")
    # Keep the nasal bridge, corneal cap and the crown fixed. Three smooth
    # basis functions share one step, limited by the most constrained sample.
    end = min(limit,.546,old["root"]-.032)
    if end < .45:
        raise SheetIssue("眉弓至上睑支撑之间缺少平滑过渡空间")
    def modes(x):
        shape = fade((x-.277)/.13)*fade((end-x)/.089)
        r = ((x-.44)/.09)
        return np.stack((shape,shape*r,shape*r*r),axis=1)
    matrix = modes(LEVELS)
    coeff = np.linalg.solve(matrix.T@matrix+np.diag([.48,1.,2.]),
                            matrix.T@np.clip(common,0,.012))
    delta = np.maximum(0,modes(t)@coeff)
    if delta.max() < .002:
        raise SheetIssue("眉弓缺少可辨认的安全步长")
    slope = np.diff(delta)/np.diff(t)
    opacity = min(1., .009/delta.max(), .172/max(abs(slope).max(),1e-6))
    active = np.interp(LEVELS,t,delta)
    for d,residual in zip(active,common,strict=True):
        if d>1e-6:
            opacity = min(opacity,(max(0,residual)+.00035)/d)
    delta *= opacity
    if delta.max()<.0015:
        raise SheetIssue("局部目标相互冲突，保留原始眉弓")
    return old,delta


def fit(sections, target, params, *, upper_limit=None):
    """Apply only to the anterior depth. Verify tangents before committing."""
    from static_joint import fade, protect_tangents, _preserves_rings
    y = np.asarray([v for v,_ in sections],float)
    if len(y)<40 or not np.all(np.diff(y)>0):
        return dict(deferred="眉弓缺少连续网格截面")
    size = np.ptp(y)
    t = (y-y[0])/size
    scale = np.array([params.get("head_width",1.), params.get("head_depth",1.)])/size
    if not np.isfinite(scale).all() or (scale<=0).any():
        raise ValueError("眉弓网格缩放无效")
    p = np.asarray([row for _,row in sections],float)*scale
    x,z = p.transpose(2,0,1)
    stop = len(t)-1 if upper_limit is None else max(0,np.searchsorted(y,upper_limit)-1)
    try:
        old,vertical = _curtain(t,z.max(1),target,float(t[stop]))
        # Leave the oblique tangencies and eye corners untouched. The central
        # ridge is broad and the support ends before the lateral orbital wall.
        weight = fade((.181-abs(x))/.146)*fade((z-.10)/.17)*protect_tangents(x,z)
        dz = vertical[:,None]*weight
        nxt = p.copy()
        nxt[:,:,1] += dz
        a = abs(x)*.7660444431
        if (dz[stop:].any() or not _preserves_rings(p,nxt)
                or np.max(abs(np.diff(dz,axis=0)/np.diff(t)[:,None])) > .25
                or not np.array_equal((a+.6427876097*z).max(1),(a+.6427876097*nxt[:,:,1]).max(1))):
            raise SheetIssue("眉弓拟合牵连网格切线或斜侧轮廓")
        new = _mesh(t,nxt[:,:,1].max(1),target)
        if not _improves(target,old,new):
            raise SheetIssue("眉弓拟合未同时改善两份参考")
    except SheetIssue as exc:
        return dict(deferred=str(exc))
    for i,j in zip(*np.nonzero(dz),strict=True):
        ring = sections[i][1]
        ring[j] = (ring[j][0],float(nxt[i,j,1]/scale[1]))
    return dict(peak=round(float(dz.max()),6),vertices=int(np.count_nonzero(dz)),
                protected_from=round(float(t[stop]),7),
                before=old,after=new)


def inspect(path, target, proof):
    """Re-measure the actual exported face, including loft and weld effects."""
    from mesh_audit import sections
    rings = sections(path)["Face"]
    points = sorted((-y,max(v[1] for v in coords)) for y,coords in rings.items())
    y,z = np.asarray(points).T
    size = np.ptp(y)
    if len(y)<40 or size<=0:
        raise SheetIssue("眉弓导出截面不完整")
    result = _mesh((y-y[0])/size,z/size,target)
    if "after" in proof and (not _improves(target,proof["before"],result)
            or np.max(abs(np.subtract(proof["after"]["curve"],result["curve"])))>.00065):
        raise SheetIssue("导出眉弓偏离已核验的网格截面")
    return dict(target=target,mesh=result,errors=errors(target,result["curve"]))


def protect(projection, panel_height):
    """Bind both reference errors to the existing per-view regression guard."""
    if row := projection.get("brow_profile"):
        joint = projection.setdefault("joint_errors",dict(pixel=1/(.395*panel_height),errors={}))
        for key, label in (("clay","眉弓白模"),("color","眉弓彩稿")):
            joint["errors"][label] = row["errors"][key]
