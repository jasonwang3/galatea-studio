"""Continuous measurements on the right-facing full-body profile, in source pixels."""
import numpy as np
from PIL import ImageFilter

from recognition import SheetIssue

GRID_STEP=3
_ARC_TOLERANCE=.5
_MIN_INTERVAL=1/64


def _level(rgb,bg):
    # Same two foreground tests as the silhouette, before binarization.
    d=rgb.astype(float)-bg
    return np.maximum(np.abs(d).sum(axis=-1)/22.,(d[...,0]-d[...,2])/4.)-1.


def _crossings(level,origin):
    """Interpolate foreground-to-background transitions by row near a measured edge."""
    x=np.arange(level.shape[1]-1)
    valid=(level[:,:-1]>=0)&(level[:,1:]<=0)&(level[:,:-1]>level[:,1:])
    at=np.argmin(np.where(valid,abs(x-origin[:,None]),np.inf),axis=1)
    i=np.arange(len(at))
    a,b=level[i,at],level[i,at+1]
    ok=valid.any(axis=1)&(abs(at-origin)<=2)
    return np.where(ok,at+a/np.maximum(1e-8,a-b),np.nan)


def _bend(edge,start,end,step):
    """One coherent drop. Equal scores in a single cluster describe the same bend."""
    rows=np.arange(start,end)
    drops=edge[rows-step]-edge[rows+step]
    peak=float(drops.max())
    if peak<.055*start:
        raise SheetIssue("正侧颏颈回缩证据不足")
    candidates=rows[drops>=.85*peak]
    if np.ptp(candidates)>2*step+1:
        raise SheetIssue("正侧颏颈存在多个分离的候选转折")
    l,r=max(1,int(candidates[0])-step),int(candidates[-1])+step
    slopes=np.maximum(0,edge[l:r]-edge[l+1:r+1])
    # Integrate local slope energy in the entire component, never use the first maximum.
    weights=slopes**2
    if weights.sum()<=0:
        raise SheetIssue("无法确定颏颈回缩中心")
    center=float(np.average(np.arange(l,r)+.5,weights=weights))
    if center<64 or peak<.055*center:
        raise SheetIssue("正侧颏颈转折幅度不足")
    return center,rows[drops==peak].tolist(),[int(candidates[0]),int(candidates[-1])]


def _turn_evidence(edge,ties,step):
    """Resolve a raster plateau from measured crossings, independent of any target."""
    rows=np.asarray(ties)
    drops=edge[rows-step]-edge[rows+step]
    # Missing crossings and truly flat crests provide an interval only. Never
    # interpolate a gap across the sharp drop to manufacture a winner.
    values=[round(float(v),4) if np.isfinite(v) else None for v in drops]
    proof=dict(rows=ties,drops=values,winner=None)
    if None not in values:
        peak=max(values)
        if values.count(peak)==1 and peak>0:
            proof["winner"]=ties[values.index(peak)]
    return proof


def track(im,mask,mark):
    top=mark["top"]
    height=mark["bottom"]-top
    step=max(1,round(.004*height))
    lo,hi=round(.102*height),round(.173*height)
    right,left=mark["x1"],mark["x0"]
    width=hi+2*step+3
    face=np.asarray(mask)[top:top+width,left:right]
    if face.shape[0]!=width or not face[lo-step:].any(axis=1).all():
        raise SheetIssue("正侧颏颈轮廓缺行")
    coarse=right-1-np.argmax(face[:,::-1],axis=1)
    center,ties,cluster=_bend(coarse,lo,hi,step)
    raw=np.asarray(im.filter(ImageFilter.GaussianBlur(.8)))
    bg=raw[[2,2,-3,-3],[2,-3,2,-3]].mean(axis=0)
    level=_level(raw[top:top+width,left:right],bg)
    edge=_crossings(level,coarse-left)+left
    # Confirm the crest vertically along the central chin-to-neck span.
    band=np.arange(max(lo,round(center)-step),min(hi,round(center)+step+1))
    a=int(coarse[band[0]-step]); b=int(coarse[band[-1]+step])
    if a-b<.055*center:
        raise SheetIssue("正侧颏颈投影过短")
    cols=np.unique(np.rint(np.linspace(b+.56*(a-b),b+.73*(a-b),13)).astype(int))
    vertical=_crossings(level[:,cols-left].T,np.full(len(cols),center-.5))
    valid=vertical[np.isfinite(vertical)]
    if len(valid)<max(3,.65*len(cols)) or np.ptp(valid)>step:
        raise SheetIssue("颏颈横向与纵向边缘不一致")
    throat=float(np.median(valid))
    if abs(center-throat)>max(1.4,step*.6):
        raise SheetIssue("颏颈轮廓的连续定位不一致")
    # Steep sections may cross rows instead of columns. Interpolate short gaps
    # only when bounded by measured samples, never bridge disconnected contours.
    use=np.arange(round(.62*throat),round(1.06*throat)+1)
    support=use[np.isfinite(edge[use])]
    if (len(support)<.86*len(use) or np.max(np.diff(support))>3
            or support[0]>use[0]+1 or support[-1]<use[-1]-1):
        raise SheetIssue("正侧鼻唇颏轮廓不连续")
    arc=np.interp(use,support,edge[support])
    # Anchor the chin station to the continuous throat, independent of raster ties.
    nose_range=(use>=.64*throat)&(use<.815*throat)
    apex=arc[nose_range].max()
    near=nose_range&(arc>=apex-.65)
    if np.ptp(use[near])>.105*throat:
        raise SheetIssue("正侧鼻尖存在多个分离的候选位置")
    nose_y=float(np.average(use[near],weights=arc[near]-apex+.75))
    chin_y=.90*throat
    chin_x=float(np.interp(chin_y,use,arc))
    def xy(y):
        return [round(y,4),round(float(np.interp(y,use,arc))-mark["cx"],4)]
    stations=[xy(nose_y),xy(.843*throat),xy(chin_y),xy(.943*throat),xy(.969*throat),xy(1.037*throat)]
    # Record the support of the separate integer lock. It uses the first
    # maximal drop and the foremost silhouette pixel in its original band.
    first=ties[0]
    start,stop=round(.924*first),round(.966*first)
    band=coarse[start:stop]
    raster_rows=(np.flatnonzero(band==band.max())+start).tolist()
    return dict(throat=round(throat,4),projection=round(float(apex)-chin_x,4),
                raster_rows=raster_rows,turn=_turn_evidence(edge,ties,step),
                nose_y=round(nose_y,4),stations=stations,peaks=ties,cluster=cluster,
                vertical_samples=len(valid))


def errors(ref,measured):
    if "arc" not in ref:
        return []
    if "arc" not in measured:
        raise SheetIssue("缺少颏颈连续复测记录")
    return [dict(key=k,label=label,expected=ref["arc"][k],actual=measured["arc"][k],limit=.5)
            for k,label in (("throat","颏颈转折高度"),("projection","连续鼻颏水平差"))
            if abs(ref["arc"][k]-measured["arc"][k])>_ARC_TOLERANCE]


def _smooth(x):
    x=np.clip(x,0.,1.)
    return x*x*(3-2*x)


def _field(y,stations,values):
    i=np.searchsorted(stations,y,side="right").clip(1,len(values)-1)
    f=_smooth((y-stations[i-1])/(stations[i]-stations[i-1]))
    return values[i-1]*(1-f)+values[i]*f


_STATION_LIMIT=.062


def station_limits(ref,src,limits):
    """Intersect the motion budget with the original station bounds per control."""
    origin=np.asarray(src["arc"]["stations"],float)
    target=np.asarray(ref["arc"]["stations"],float)
    if origin.shape!=(6,2) or target.shape!=(6,2) or not np.isfinite([origin,target]).all():
        raise SheetIssue("正侧配准缺少完整的鼻唇颏标志位")
    offsets=origin[:,1]-target[:,1]
    bound=_STATION_LIMIT*ref["arc"]["throat"]
    if np.max(abs(offsets))>bound:
        raise SheetIssue("鼻唇颏标志位偏移超出局部配准范围")
    low,high=-np.asarray(limits,float),np.array(limits,float)
    # Apex is independent. The two shelf samples must share a feasible step.
    for index,ids in ((0,[2]),(2,[3,4])):
        low[index]=max(low[index],-bound-min(offsets[ids]))
        high[index]=min(high[index],bound-max(offsets[ids]))
    return np.ceil(low*1e5)/1e5,np.floor(high*1e5)/1e5


def _section_weights(ref,rows):
    """Influence of the apex and shelf at the actual row centres of the mesh."""
    arc=ref["arc"]
    h=arc["throat"]
    span=np.r_[.51*h,np.asarray(arc["stations"])[:,0],1.30*h]
    if np.any(np.diff(span)<=0):
        raise SheetIssue("正侧鼻唇颏采样顺序异常")
    grid=np.arange(0,int(1.44*ref["head"]),GRID_STEP)
    centres=np.asarray(rows)+.5
    if centres.min()<grid[0] or centres.max()>grid[-1]:
        raise SheetIssue("正侧鼻颏采样超出配准网格")
    controls=([0,0,0,1,0,0,0,0],[0,0,0,0,1,1,0,0])
    return np.column_stack([np.interp(centres,grid,_field(grid,span,np.array(c))) for c in controls])


def _coupled(ref,point,m,low,high):
    """Hold the active integer row fixed and move the continuous section inward."""
    a=m["arc"]
    rows=a.get("raster_rows",[])
    if not rows or np.ptp(rows)>1:
        return
    shift=m["tops"][2]-ref["tops"][2]
    weights=_section_weights(ref,[v+shift for v in (a["stations"][2][0],*rows)])
    # A rotation in control space preserves the raster section to first order.
    raster=weights[1:].mean(axis=0)
    tangent=np.array([raster[1],-raster[0]])
    response=float(weights[0]@tangent)
    if abs(response)<.025:
        return
    error=a["projection"]-ref["arc"]["projection"]
    if abs(error)<=_ARC_TOLERANCE:
        return
    move=np.zeros(3)
    move[[0,2]]=tangent*((np.copysign(_ARC_TOLERANCE/2,error)-error)/response)
    # Keep headroom for a second measured correction near a saturation point.
    fraction=min([1.]+[.75*((hi if d>0 else lo)-p)/d
                         for p,d,lo,hi in zip(point,move,low,high) if d])
    move*=fraction
    if fraction<=0 or abs(weights[0]@move[[0,2]])<.01:
        return
    for scale in (1.,.5):
        trial=np.asarray(point)+scale*move
        yield trial,dict(raster_rows=rows,continuous_row=a["stations"][2][0],
                         weights=weights.round(6).tolist(),fraction=round(float(fraction*scale),6))


def _section_tilt(local,centre,h):
    """A smooth horizontal rotation about the registered raster section."""
    radius=min(4.,.030*h)
    d=local-centre
    return d*np.exp(-.5*(d/radius)**2)*_smooth((.092*h-abs(d))/(.043*h))


def _independent_section(ref,point,m,low,high):
    """Detect a confined apex/shelf direction before introducing another control."""
    arc=m["arc"]
    rows=arc.get("raster_rows",[])
    if (len(rows)!=1 or len(arc.get("stations",[]))<3 or m["setback"]!=ref["setback"]
            or m["profile_height"]!=ref["profile_height"]):
        return
    shift=m["tops"][2]-ref["tops"][2]
    section=arc["stations"][2][0]+shift
    raster=rows[0]+shift
    if not .5<=abs(section-raster)<=2*GRID_STEP:
        return
    error=arc["projection"]-ref["arc"]["projection"]
    if abs(error)<=_ARC_TOLERANCE or abs(arc["throat"]-ref["arc"]["throat"])>_ARC_TOLERANCE:
        return
    weights=_section_weights(ref,[section,raster])
    # Compute the actual reachable interval while keeping the active row
    # stationary. A near-singular pair can exhaust both station budgets.
    direction=np.array([weights[1,1],0.,-weights[1,0]])
    response=weights[0]@direction[[0,2]]
    direction*=-np.sign(error*response)
    extent=min(((hi-x if d>0 else lo-x)/d for x,d,lo,hi in zip(point,direction,low,high) if d),default=0.)
    capacity=abs(response)*extent
    if capacity>=abs(error)-_ARC_TOLERANCE:
        return
    centre=raster+.5
    grid=np.arange(0,int(1.44*ref["head"]),GRID_STEP)
    values=_section_tilt(grid,centre,ref["head"])
    projected=np.interp([section+.5,centre],grid,values)
    response=projected[0]-projected[1]
    if abs(response)<.1:
        return
    slope=float(np.clip(-error/response,-.85,.85))
    yield np.asarray(point),dict(raster_rows=rows,continuous_row=section,centre=centre,
        weights=weights.round(6).tolist(),capacity=round(float(capacity),6),
        required=round(float(abs(error)-_ARC_TOLERANCE),6),slope=round(slope,6))


def _raster_plateau(ref,samples):
    """Separate two sections when the discrete target has never been reached.

    Three observations must agree on a single raster row and on the remaining
    one-pixel error. A further apex translation has already driven the
    continuous measurement past its lock. Pivot at that continuous section.
    """
    if any(m["setback"]==ref["setback"] for m in samples.values()):
        return
    lines={}
    for p,m in samples.items():
        arc=m["arc"]
        rows=arc.get("raster_rows",[])
        pixel=ref["setback"]-m["setback"]
        if (abs(pixel)!=1 or len(rows)!=1 or m["profile_height"]!=ref["profile_height"]
                or len(arc.get("stations",[]))<3 or
                abs(arc["throat"]-ref["arc"]["throat"])>_ARC_TOLERANCE):
            continue
        shift=m["tops"][2]-ref["tops"][2]
        station=arc["stations"][2][0]+shift
        residual=pixel*(arc["projection"]-ref["arc"]["projection"])
        lines.setdefault((p[1:],pixel,rows[0]+shift),[]).append((p,station,residual))
    for (_,pixel,raster),line in lines.items():
        if len(line)<3:
            continue
        line.sort(key=lambda item:item[0][0]*pixel)
        for i in range(2,len(line)):
            group=line[i-2:i+1]
            p,station,gap=group[-1]
            errors=[g for _,_,g in group]
            if not (abs(errors[0])<=_ARC_TOLERANCE and errors[0]<=errors[1]<=_ARC_TOLERANCE
                    and _ARC_TOLERANCE<gap<=2*_ARC_TOLERANCE
                    and abs(p[0]-group[0][0][0])>=.25
                    and np.ptp([y for _,y,_ in group])<=.25
                    and .5<=abs(raster-station)<=2*GRID_STEP):
                continue
            centre=round(station+.5,5)
            if not .81*ref["arc"]["throat"]<centre<1.03*ref["arc"]["throat"]:
                continue
            grid=np.arange(0,int(1.44*ref["head"]),GRID_STEP)
            values=_section_tilt(grid,centre,ref["head"])
            a,b=np.interp([centre,raster+.5],grid,values)
            if abs(b-a)<.1:
                continue
            # The half-pixel is a sampling proposal, never a change in tolerance.
            slope=round(float(.5*pixel/(b-a)),6)
            if abs(slope)>.85 or abs(a*slope)>.12:
                continue
            yield "整数平台截面分离",np.asarray(p),dict(
                axis="apex",integer="setback",curve="projection",pivot=list(p),
                endpoints=[list(point) for point,_,_ in group],discrete=[-pixel]*3,
                continuous=[round(g*pixel,5) for g in errors],
                raster_rows=[raster],continuous_row=station,centre=centre,slope=slope,
                response=[round(float(a),6),round(float(b),6)])
            return


def _vertical_section(ref,p,samples,low,high):
    """Couple the 90%-of-throat section to the measured chin tangent.

    A positive bend moves the throat up. On a retreating chin this samples
    farther forward, shortening the projected gap without translating the
    chin tip. Require both residuals to support the direction.
    """
    m=samples[p]
    arc=m["arc"]
    gap=arc["projection"]-ref["arc"]["projection"]
    height=arc["throat"]-ref["arc"]["throat"]
    tol=_ARC_TOLERANCE
    if (not tol<abs(gap)<2*tol or abs(height)>tol or height*gap<=0
            or m["profile_height"]!=ref["profile_height"] or m["setback"]!=ref["setback"]
            or arc.get("turn",{}).get("rows")!=[ref["profile_height"]]
            or len(arc.get("stations",[]))!=6 or len(arc.get("raster_rows",[]))!=1):
        return
    (ya,xa),(yb,xb),(yc,xc)=arc["stations"][1:4]
    if not (ya<yb<yc and xa>xb>xc and abs(yb-.9*arc["throat"])<.01):
        return
    tangent=.9*(xa-xc)/(yc-ya)
    if not .2<tangent<2.:
        return
    # Stay within half a row and the remaining vertical lock. Observe the
    # response before taking at most one bounded secant correction.
    direction=np.sign(gap)
    room=min(tol,tol+direction*height,high[1]-p[1] if direction>0 else p[1]-low[1])
    goal=direction*.8*tol
    first=round(float(p[1]+direction*min(room,abs(gap-goal)/tangent)),5)
    point=(p[0],first,p[2])
    if abs(first-p[1])<_MIN_INTERVAL or not low[1]<=first<=high[1]:
        return
    proof=dict(tangent=round(tangent,6),height=round(height,5),gap=round(gap,5),
               raster_rows=arc["raster_rows"],continuous_row=yb)
    if point not in samples:
        yield np.asarray(point),proof
        return
    trial=samples[point]
    b=trial["arc"]
    change=arc["projection"]-b["projection"]
    if (trial["setback"]!=m["setback"] or trial["profile_height"]!=m["profile_height"]
            or b.get("raster_rows")!=arc["raster_rows"] or b.get("turn") is None
            or b["turn"].get("rows")!=arc["turn"]["rows"]
            or abs(b["throat"]-ref["arc"]["throat"])>=abs(height)
            or change*direction<.01 or (gap-change)*direction<=tol):
        return
    step=first-p[1]
    travel=min(room,2*abs(step),abs((gap-goal)*step/change))
    updated=round(float(p[1]+direction*travel),5)
    if low[1]<=updated<=high[1] and abs(updated-first)>=_MIN_INTERVAL:
        yield np.asarray((p[0],updated,p[2])),dict(proof,probe=list(point),response=round(change/step,6))


def boundary_plans(ref,samples,low,high):
    """Subdivide measured neighbouring intervals only. Never infer a passing grade."""
    pairs=[]
    pivots={}
    tol=_ARC_TOLERANCE
    for axis in range(3):
        lines={}
        for key,m in samples.items():
            lines.setdefault(key[:axis]+key[axis+1:],[]).append((key,m))
        for line in lines.values():
            line.sort(key=lambda r:r[0][axis])
            for (p,a),(q,b) in zip(line,line[1:]):
                width=q[axis]-p[axis]
                for integer,curve in (("setback","projection"),("profile_height","throat")):
                    other,aux=("profile_height","throat") if integer=="setback" else ("setback","projection")
                    if any(m[other]!=ref[other] or abs(m["arc"][aux]-ref["arc"][aux])>tol for m in (a,b)):
                        continue
                    da,db=a[integer]-ref[integer],b[integer]-ref[integer]
                    ca,cb=(m["arc"][curve]-ref["arc"][curve] for m in (a,b))
                    complementary=((not da and abs(ca)>tol and db and abs(cb)<=tol) or
                                   (not db and abs(cb)>tol and da and abs(ca)<=tol))
                    crossing=(da*db<0 and min(abs(ca),abs(cb))<=tol or
                              da==db==0 and ca*cb<0 and min(abs(ca),abs(cb))>tol)
                    if not (complementary or crossing):
                        continue
                    proof=dict(axis=("apex","bend","shelf")[axis],integer=integer,curve=curve,
                               endpoints=[list(p),list(q)],discrete=[da,db],
                               continuous=[round(ca,5),round(cb,5)])
                    if width>_MIN_INTERVAL:
                        pairs.append((not complementary,width,(np.array(p)+q)*.5,proof))
                    if complementary and integer=="setback" and axis==0:
                        pivots[p if not da else q]=proof
    for _,_,trial,proof in sorted(pairs,key=lambda item:item[:2]):
        yield "整数边界细分",trial,proof
    # An interior sample can fail both locks. Keep the proven raster endpoint
    # even when this separates the two feasible sets along the original axis.
    for p,m in samples.items():
        if (m["setback"]==ref["setback"] and m["profile_height"]==ref["profile_height"]
                and abs(m["arc"]["throat"]-ref["arc"]["throat"])<=tol
                and abs(m["arc"]["projection"]-ref["arc"]["projection"])>tol):
            for q,b in sorted(samples.items(),key=lambda item:abs(item[0][0]-p[0])):
                if (q[1:]==p[1:] and b["setback"]!=ref["setback"] and b["profile_height"]==ref["profile_height"]
                        and not errors(ref,b)):
                    pivots.setdefault(p,dict(axis="apex",integer="setback",curve="projection",
                                             endpoints=[list(p),list(q)]))
                    break
    for p in sorted(pivots,key=lambda p:abs(samples[p]["arc"]["projection"]-ref["arc"]["projection"])):
        for trial,details in _independent_section(ref,p,samples[p],low,high):
            for bend,evidence in _vertical_section(ref,p,samples,low,high):
                yield "颏颈切线纵向补偿",bend,dict(pivots[p],pivot=list(p),**evidence)
            yield "颏部独立截面配准",trial,dict(pivots[p],pivot=list(p),**details)
        for trial,details in _coupled(ref,p,samples[p],low,high):
            yield "鼻颏双截面补偿",trial,dict(pivots[p],pivot=list(p),**details)
    yield from _raster_plateau(ref,samples)


def register(ref,src,y,dx,sx,sy,correction):
    """Match crown-relative nose, lower lip, anterior chin, under-chin and throat."""
    a,b=ref["arc"],src["arc"]
    h=a["throat"]
    dst,origin=np.asarray(a["stations"],float),np.asarray(b["stations"],float)
    t=ref["tops"][2]
    v=src["tops"][2]
    # Evaluate the original colour layer once. Do not compose successive raster transforms.
    local=y-t
    s=np.array([.44*h,a["nose_y"],h,1.36*h])
    if np.min(np.diff(s))<=0:
        raise SheetIssue("颏颈纵向标志顺序异常")
    mapped=np.interp(local,[0,h,ref["bottoms"][2]-t],
                     [0,b["throat"],src["bottoms"][2]-v])
    nose=b["nose_y"]-np.interp(a["nose_y"],[0,h],[0,b["throat"]])
    vertical=_field(local,s,np.array([0.,nose,0.,0.]))
    vertical+=mapped-(sy[:,0]-v)
    vertical+=correction.get("bend",0.)*_smooth((local/h-.91)/.072)*_smooth((1.19-local/h)/.14)
    # Anchor lateral positions relative to the same crown axis and estimate
    # the donor station at the vertical location actually sampled.
    span=np.r_[.51*h,dst[:,0],1.30*h]
    offsets=origin[:,1]-dst[:,1]
    offsets+=np.array([0.,0.,correction.get("apex",0.),correction.get("shelf",0.),
                       correction.get("shelf",0.),0.])
    # Constrain local slope even when a sharp lip casts a false edge.
    bound=_STATION_LIMIT*h
    if abs(offsets).max()>bound:
        raise SheetIssue("鼻唇颏标志位偏移超出局部配准范围")
    offsets=np.r_[0.,offsets,0.]
    for idx in range(1,len(offsets)-1):
        limit=.56*(span[idx]-span[idx-1])
        offsets[idx]=np.clip(offsets[idx],offsets[idx-1]-limit,offsets[idx-1]+limit)
    lateral=_field(local,span,offsets)
    q=dx/h
    wy=_smooth((q+.24)/.35)*_smooth((.765-q)/.21)
    wx=_smooth((q+.08)/.24)*_smooth((.77-q)/.20)
    wy[:,0]=wy[:,-1]=wx[:,0]=wx[:,-1]=0
    taper=_smooth((local/h-.34)/.22)*_smooth((1.35-local/h)/.24)
    fit=sx+wx*lateral[:,None]
    if ctrl:=correction.get("section"):
        slope,centre=ctrl["slope"],ctrl["centre"]
        if not (abs(slope)<=.85 and .81*h<centre<1.03*h):
            raise SheetIssue("颏部独立截面超出局部范围")
        amount=slope*_section_tilt(local,centre,ref["head"])
        radius=min(2.,.019*ref["head"])
        amount=np.clip(amount,np.maximum(-radius,-bound-lateral),np.minimum(radius,bound-lateral))
        support=_smooth((q-.10)/.21)*_smooth((.68-q)/.17)
        support[:,0]=support[:,-1]=0
        fit+=amount[:,None]*support
    return fit,sy+wy*(vertical*taper)[:,None]


def proposals(ref,m):
    """Offsets relative to the last improving fit. Positive x pulls the chin back."""
    pixel=ref["setback"]-m["setback"]
    scale=m["profile_height"]-ref["profile_height"]
    gap=ref["arc"]["projection"]-m["arc"]["projection"]
    vertical=m["arc"]["throat"]-ref["arc"]["throat"]
    # Near a pixel boundary first probe half a sample. Use subpixel evidence
    # to decouple motion of the throat from the slope leading into the bend.
    x=round(float(np.clip(.5*pixel,-1.5,1.5)),4) if pixel else gap
    if abs(gap)>.5 and pixel*gap>=0:
        x=float(np.clip(gap,-1.65,1.65))
    y=float(np.clip(vertical,-1.3,1.3)) if abs(vertical)>.24 else 0.
    tilt=float(np.clip(.35*scale,-.85,.85))
    if scale:
        # Preserve the original integer measurement even when the subpixel
        # winner differs. Move the actual silhouette, then measure both locks.
        # Sampling the next row also changes the integer chin band, so do not
        # apply the old band's setback error before remeasuring.
        turn=m["arc"].get("turn",{})
        tied=len(turn.get("rows",[]))>1
        direction=np.sign(scale)
        fraction=.25 if tied else .5
        winner=turn.get("winner")
        if tied and (winner is None or (winner-m["profile_height"])*scale<0):
            fraction*=.5
        # Reserve half the remaining tolerance for interpolation error. If
        # vertical constraints oppose each other, defer to the slope controls.
        room=_ARC_TOLERANCE+direction*vertical
        if room>0 and abs(vertical)<=_ARC_TOLERANCE:
            dy=float(direction*min(fraction,room*.5))
            joint=float(np.clip(gap,-1.65,1.65)) if abs(gap)>_ARC_TOLERANCE else 0.
            if joint:
                yield "颏颈峰位与连续投影配准",(joint,dy,0.)
            yield "颏颈并列峰纵向分离" if tied else "头高纵向校正",(0.,dy,0.)
            yield "颏颈纵向半步",(joint,.5*dy,0.)
        yield "颏颈转折联合配准",(x,y,tilt)
        yield "隔离颏下斜率",(0.,0.,tilt)
        yield "颏颈局部补偿",(0.,y,tilt*.5)
        yield "细分转折区间",(0.,y,tilt*1.5)
    if y:
        yield "纵向边缘对齐",(0.,y,0.)
        yield "连续轮廓联合补偿",(x,y,0.)
        yield "纵向半步",(0.,.5*y,0.)
    if pixel or abs(gap)>.5:
        yield "颏尖局部配准",(x,0.,0.)
        yield "颏尖半步",(x*.5,0.,0.)
        yield "颏尖跨像素补偿",(1.5*x,0.,0.)
        yield "同步调整颏底",(x,0.,x*.45)
        if abs(gap)>.5 and pixel*gap<0:
            yield "投影与截面分离",(gap,0.,-.5*gap)


def residual(ref,m):
    raster=abs(m["profile_height"]-ref["profile_height"])+abs(m["setback"]-ref["setback"])
    arc=sum(abs(m["arc"][k]-ref["arc"][k]) for k in ("throat","projection"))
    return 2*raster+arc
