"""Close the static leg loft against the *unfilled* source silhouettes.

Measure in crown-to-sole coordinates. Never infer a medial contour from the
width of a connected pair of legs or copy the side camera onto the oblique.
"""
import numpy as np


ROWS = np.arange(526,921,2)
LOW, HIGH = 530, 917
C, S = np.cos(np.deg2rad(40)), np.sin(np.deg2rad(40))


def _scan(rgb, view, scale, front):
    """Read native scanlines including enclosed negative space between shins."""
    h = view.height/scale
    y = np.rint((view.top+.5)/scale-.5+(ROWS-19)*h/945).astype(int)
    x = np.arange(-round(h*.162),round(h*.162)+1)
    cols = round(view.cx/scale)+x
    empty = np.full((len(y),2),np.nan)
    if min(y.min(),cols.min())<0 or y.max()>=len(rgb) or cols.max()>=rgb.shape[1]:
        return empty
    strip = rgb[y[:,None],cols].astype(float)
    # Sample local studio colour separately in every row. A neighbouring
    # silhouette or a split backdrop makes that row unsafe to transfer.
    left,right = [np.median(strip[:,sign*x>.139*h],axis=1) for sign in (-1,1)]
    delta = strip-(left+right)[:,None,:]/2
    mask = (np.abs(delta).sum(2)>22) | (delta[:,:,0]-delta[:,:,2]>5)
    k = 945/h
    for i,m in enumerate(mask):
        if np.linalg.norm(left[i]-right[i])>9:
            continue
        starts,ends = np.flatnonzero(np.diff(np.r_[0,m,0])).reshape(-1,2).T
        valid = (ends-starts)*k>8
        starts,ends = starts[valid],ends[valid]
        if not len(starts) or starts[0]<3 or ends[-1]>=len(x)-2:
            continue
        width = (ends[-1]-starts[0])*k
        if not front:
            if 22<width<230:
                empty[i,1] = width
                if len(starts)==1:
                    empty[i,0] = 0
                elif len(starts)==2 and np.min(ends-starts)*k>13:
                    empty[i,0] = (starts[1]-ends[0])*k
            continue
        if len(starts) not in (1,2) or not 46<width<224:
            continue
        empty[i,1] = width/2
        if len(starts)==2:
            a,b = (ends-starts)*k
            gap = (starts[1]-ends[0])*k
            if min(a,b)>13 and abs(a-b)<.23*(a+b) and gap>=1.5:
                empty[i,0] = gap/2
    return empty


def target(guide):
    if not getattr(guide,"static_registration",False) or not hasattr(guide,"views"):
        return
    rgb = np.asarray(guide.body)
    front,angled,side = guide.views
    medial,lateral = _scan(rgb,front,guide.bs,True).T
    depth = _scan(rgb,side,guide.bs,False)[:,1]
    gap,diagonal = _scan(rgb,angled,guide.bs,False).T
    raw = np.column_stack((medial,lateral,depth,diagonal,gap))
    if np.any(np.isfinite(raw).mean(0)<[.60,.94,.94,.94,.9]):
        return
    # A long gap in either track is not a diagnosed shape defect.
    if any(np.any(np.diff(np.r_[-1,np.flatnonzero(np.isfinite(track)),len(raw)])>14) for track in raw.T):
        return
    return raw


def measure(points):
    """One mirrored leg. The diagonal spans both front and rear supports."""
    x,z = points.transpose(2,0,1)
    return np.column_stack((x.min(1),x.max(1),np.ptp(z,axis=1),
                            (C*x+S*z).max(1)+(C*x-S*z).max(1),
                            np.maximum(0,(C*x+S*z).min(1)+(C*x-S*z).min(1))))


def _smooth(values, weight):
    n = len(values)
    second = np.diff(np.eye(n),n=2,axis=0)
    return np.linalg.solve(np.diag(weight+.001)+28*second.T@second,weight*values)


def _registered(target,y):
    out = np.zeros((len(y),target.shape[1]))
    weights = np.zeros_like(out)
    for i,row in enumerate(y):
        nearby = target[abs(ROWS-row)<=6]
        for j,v in enumerate(nearby.T):
            good = v[np.isfinite(v)]
            if len(good)>=4 and np.ptp(good)<10:
                out[i,j]=np.median(good)
                weights[i,j]=1
    return out,weights


def _ease(x):
    x = np.clip(x,0,1)
    return x*x*(3-2*x)


def _trial(p, change, aim, weight, fade):
    lo,hi = p.min(1),p.max(1)
    size = hi-lo
    t = (p-lo[:,None])/size[:,None]
    u,v = t.transpose(2,0,1)
    # Affine within a section to preserve the local relief. Leave the
    # posterior/anterior axis and the medial safety gap intact.
    inside,outside,depth = (change*fade[:,None]).T
    q = p.copy()
    q[:,:,0] += inside[:,None]*(1-u)+outside[:,None]*u
    q[:,:,1] += depth[:,None]*(v-.5)
    # Bounded adjustment of the diagonal support, zero at all four extrema.
    # Never move a cardinal silhouette to make one oblique camera look better.
    uv = 2*t-1
    bulge = (4*uv[:,:,0]**2*uv[:,:,1]**2)[:,:,None]*uv*size[:,None]/2
    # For a mirrored pair the outer diagonal and the inter-leg opening
    # touch opposite halves of each section. Do not expand both together.
    for channel,mask in ((3,uv[:,:,0]>=0),(4,uv[:,:,0]<0)):
        basis = bulge*mask[:,:,None]
        width = measure(q)[:,channel]
        # At an overlap the gap is clamped to zero. Probe towards the inside,
        # measuring the active derivative only where separation is observable.
        step = .01 if channel==3 else -.01
        rate = (measure(q+step*basis)[:,channel]-width)/step
        desired = np.divide(aim[:,channel]-width,rate,out=np.zeros_like(rate),where=abs(rate)>1)
        gain = _smooth(np.clip(desired,-.033,.035),weight[:,channel])*fade
        q += basis*gain[:,None,None]
    return q


def solve(y, points, target):
    if (not np.isfinite(points).all() or not np.isfinite(y).all()
            or np.any(np.diff(y)<=0) or len(y)<48):
        return
    ref,weight = _registered(target,y)
    if (weight.mean(0)<[.60,.90,.90,.90,.90]).any():
        return
    old = measure(points)
    size = np.ptp(points,axis=1)
    if (size<10).any() or np.min(old[:,0])<1:
        return
    diff = np.column_stack([_smooth(ref[:,j]-old[:,j],weight[:,j]) for j in range(3)])
    delta = np.clip(diff*[.82,.49,.62],[-2.2,-2.4,-4.4],[6,2.4,4.4])
    delta[:,0] = np.maximum(delta[:,0],np.minimum(0,3-old[:,0]))
    width = delta[:,1]-delta[:,0]
    delta[:,:2] *= np.minimum(1,.14*size[:,0]/np.maximum(.001,abs(width)))[:,None]
    delta[:,2] = np.clip(delta[:,2],-.10*size[:,1],.10*size[:,1])
    fade = _ease((y-LOW)/42)*_ease((HIGH-y)/48)
    def errors(p):
        return (abs(measure(p)-ref)*weight).sum(0)/weight.sum(0)
    before = errors(points)
    for step in (1.,.75,.5,.25):
        proposal = _trial(points,delta*step,ref,weight,fade)
        after = errors(proposal)
        if (not np.isfinite(after).all() or (after>before).any()
                or sum(before-after)<.5):
            continue
        return proposal,dict(before=before.round(4).tolist(),after=after.round(4).tolist(),
                             samples=weight.sum(0).astype(int).tolist(),step=step)


def _legs(doc,blob):
    from mesh_repair import attribute
    for mesh in doc["meshes"]:
        name = mesh["name"]
        if name not in ("Leg_L","Leg_R"):
            continue
        primitive, = mesh["primitives"]
        attr = primitive["attributes"]
        yield (name,attribute(doc,blob,attr["POSITION"]),
               attribute(doc,blob,attr["NORMAL"]),attribute(doc,blob,primitive["indices"]),
               doc["accessors"][attr["POSITION"]])


def _rings(vertices, name):
    from sculta_model import FLOOR,MM
    x,h,z = vertices.astype(float).T*(1000/MM)
    if name=="Leg_R":
        x = -x
    height = FLOOR-h
    y = np.unique(height[(height>LOW)&(height<HIGH)])
    if len(y)<48 or np.min(np.diff(y))<1:
        return
    ids = [np.flatnonzero(height==row) for row in y]
    if len(set(map(len,ids)))!=1 or len(ids[0])<24:
        return
    idx = np.array(ids)
    return y,idx,np.stack((x[idx],z[idx]),axis=2)


def _apply(name,v,normals,f,pos,target):
    from mesh_repair import normals as cross
    from sculta_model import MM
    rings = _rings(v,name)
    if rings is None:
        return
    y,idx,p = rings
    result = solve(y,p,target)
    if result is None:
        return
    new,proof = result
    old = v.astype(float)
    v[idx,0] = new[:,:,0]*(MM/1000 if name=="Leg_L" else -MM/1000)
    v[idx,2] = new[:,:,1]*(MM/1000)
    # UVs, topology and both welded ends stay untouched. Test all triangles
    # sharing edited vertices, including those crossing the taper boundaries.
    moved = np.any(v!=old,axis=1)
    active = moved[f].any(1)
    if not active.any():
        return
    edges = f[active]
    a,b = cross(old,edges),cross(v.astype(float),edges)
    area = np.linalg.norm(b,axis=1)/np.maximum(np.linalg.norm(a,axis=1),1e-15)
    if (not np.isfinite(area).all() or np.any((a*b).sum(1)<=0)
            or np.any(area<.65) or np.any(area>1.5)):
        return
    # Use the same area-weighted normal construction as mesh_repair.fuse.
    field = np.zeros_like(old)
    np.add.at(field,edges.ravel(),np.repeat(b,3,axis=0))
    length = np.linalg.norm(field[moved],axis=1)
    if np.any(length<1e-12):
        return
    normals[moved] = field[moved]/length[:,None]
    pos.update(min=v.min(0).tolist(),max=v.max(0).tolist())
    return y,measure(new),dict(proof,vertices=int(moved.sum()),min_area=round(float(area.min()),5))


def _decode(raw):
    import json
    n = int.from_bytes(raw[12:16],"little")
    return json.loads(raw[20:20+n]),memoryview(raw)[28+n:]


def register(raw, target):
    """Fit the fused, foot-registered pair atomically, before static checks."""
    from sculta_model import pack_portrait
    doc,blob = _decode(bytearray(raw))
    proof = {}
    for name,v,n,f,pos in _legs(doc,blob):
        result = _apply(name,v,n,f,pos,target)
        if result is None or name in proof:
            return raw,{}
        proof[name] = result
    if len(proof)!=2 or proof["Leg_L"][2]["step"]!=proof["Leg_R"][2]["step"]:
        return raw,{}
    return pack_portrait(doc,blob),proof


def verify(path, guide):
    """Remeasure the delivered fused GLB, including any later research pass."""
    doc,blob = _decode(path.read_bytes())
    result = {}
    for name,vertices,_,_,_ in _legs(doc,blob):
        rings = _rings(vertices,name)
        if rings is None or name not in guide.leg_proof or name in result:
            raise ValueError("导出后缺少腿部连续截面")
        y,goal,proof = guide.leg_proof[name]
        level,_,points = rings
        if not np.array_equal(level,y):
            raise ValueError("导出后腿部截面高度发生变化")
        measured = measure(points)
        error = abs(measured-goal).max()
        if not np.isfinite(error) or error>.001:
            raise ValueError("导出后腿部截面与三视角配准结果不一致")
        result[name] = dict(proof,sections=len(level),export_error=round(float(error),7))
    if set(result)!={"Leg_L","Leg_R"}:
        raise ValueError("导出后无法复测双腿")
    return result


def regressions(attempts, geometry):
    """Hold the best supported error on each side and axis across static rounds."""
    axes = ("正面内缘","正面外缘","侧面厚度","斜侧跨度","斜侧间隙")
    lost = set()
    for row in attempts:
        for side,prior in row.get("geometry",{}).get("leg_sections",{}).items():
            now = geometry.get("leg_sections",{}).get(side)
            if not now or now["samples"]!=prior["samples"]:
                lost.add(side+" 截面证据")
                continue
            for name,value,bound in zip(axes,now["after"],prior["after"],strict=True):
                if not np.isfinite(value) or value>bound:
                    lost.add(side+" "+name)
    return sorted(lost)
