"""Register full-body ink and colour to accepted clay without moving protected geometry."""
from hashlib import sha256
from io import BytesIO
import re

import numpy as np
from PIL import Image

import chin_fit
import profile_contour
import limb_registration as limbs
from proportion import silhouette, landmarks, MIN_MEASURE_WIDTH
from recognition import SheetIssue

VIEWS=("正面","斜侧","正侧")


def measure(im):
    mask,_=silhouette(im,im.width)
    marks=landmarks(mask,1)
    if not marks or len(marks)!=3:
        raise SheetIssue("上色对齐无法分离三个视角")
    m=chin_fit.measure_registered(im,"body",mask,marks)
    pix=np.asarray(mask)>0
    widths=[]
    for v in marks:
        y=v["top"]+np.rint(np.linspace(.23,.42,13)*m["head"]).astype(int)
        width=pix[y,v["x0"]:v["x1"]].sum(axis=1)
        widths.append(float(np.median(width)))
        if not .36*m["head"]<widths[-1]<1.24*m["head"]:
            raise SheetIssue("颅宽采样异常，无法确定底稿轮廓")
    return dict(m,arc=profile_contour.track(im,mask,marks[2]),crown=widths,bottoms=[v["bottom"] for v in marks],
                borders=[v["x0"] for v in marks]+[im.width])


def _fade(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def torso(clay,colour,ref,fit=False):
    """Estimate panel translation from shoulders through soles, independent of the head."""
    base,scale=silhouette(clay,640)
    painted,_=silhouette(colour,640)
    base,painted=np.asarray(base)>0,np.asarray(painted)>0
    results=[]
    for i,view in enumerate(VIEWS):
        top=round((ref["tops"][i]+1.23*ref["head"])*scale)
        a,b=[round(x*scale) for x in ref["borders"][i:i+2]]
        src=painted[top:,a:b]
        dest=base[top:,a:b]
        radius=round(.18*ref["head"]*scale) if fit else 0
        padded=np.pad(src,((0,0),(radius,radius)))
        def score(offset):
            moved=padded[:,radius+offset:radius+offset+b-a]
            return float(np.sum(dest&moved)/max(1,np.sum(dest|moved)))
        best=max(range(-radius,radius+1),key=lambda n:(score(n),-abs(n)))
        results.append(dict(view=view,offset=round(best/scale,3),overlap=round(score(best),4)))
    return results


# Jacobian bounds are shared by preflight and the final, independent check.
_MIN_SCALE=.42
_CROSS=(1.2,.14)


def _gradients(x,y,sx,sy):
    return dict(xx=float(np.min(np.diff(sx,axis=1)/np.diff(x))),
                yy=float(np.min(np.diff(sy,axis=0)/np.diff(y)[:,None])),
                yx=float(np.max(np.abs(np.diff(sy,axis=1)/np.diff(x)))),
                xy=float(np.max(np.abs(np.diff(sx,axis=0)/np.diff(y)[:,None]))))


def _conflicts(values):
    if not np.isfinite(list(values.values())).all():
        raise SheetIssue("配准网格含非有限坐标")
    return [k for k,bound in (("xx",_MIN_SCALE),("yy",_MIN_SCALE),
                              ("yx",_CROSS[1]),("xy",_CROSS[0]))
            if (values[k]<bound if k[0]==k[1] else values[k]>bound)]


def _ramp(move,capacity):
    """Greatest feasible nonnegative envelope under a one-sided slope limit."""
    distance=np.zeros_like(move)
    distance[:,1:]=np.cumsum(capacity,axis=1)
    return np.maximum(0,np.minimum.accumulate(move-distance,axis=1)+distance)


def _project_axis(base,field,x,y,component):
    """Spread the taper into its existing support; cap only unreachable peaks.

    Each bad edge has a displacement budget after the camera transform. Both
    ends may contribute, so share that budget when opposite signs meet.
    Never extend the requested support, flip a correction or move a zero.
    """
    move=field-base
    for _ in range(4):
        prior=move.copy()
        for axis,spacing in ((1,np.diff(x)),(0,np.diff(y))):
            ref=np.moveaxis(base,axis,1)
            d=np.moveaxis(move,axis,1)
            for side in (-1,1):
                if axis==1-component and side==1:
                    continue
                # -1 constrains the fall, +1 the rise between adjacent nodes.
                limit=-_MIN_SCALE if axis==1-component else _CROSS[component]
                avail=limit*spacing-side*np.diff(ref,axis=1)
                if (avail < -1e-9).any():
                    raise SheetIssue("基准机位已超出形变限制，无法局部重规划")
                if np.all(side*np.diff(d,axis=1)<=avail):
                    continue
                slack=np.maximum(0,avail-1e-7)
                a,b=side*d[:,:-1],side*d[:,1:]
                mixed=(a<0)&(b>0)
                ratio=np.divide(b,b-a,out=np.zeros_like(b),where=mixed)
                pos=_ramp(np.maximum(side*d,0),slack*np.where(mixed,ratio,1.))
                neg=_ramp(np.maximum(-side*d[:,::-1],0),
                          (slack*np.where(mixed,1-ratio,1.))[:,::-1])[:,::-1]
                reduced=np.minimum(abs(d),pos+neg)
                d[:]=np.where(reduced<abs(d)-1e-10,np.sign(d)*reduced,d)
        if np.array_equal(move,prior):
            break
    return np.where(move==field-base,field,base+move)


def _preflight(i,x,y,sx,sy,base_x,base_y,log):
    initial=_gradients(x,y,sx,sy)
    conflicts=_conflicts(initial)
    if not conflicts:
        return sx,sy
    record=dict(view=VIEWS[i],conflicts=conflicts,before=initial,axes=[],accepted=False)
    if log is not None:
        log.append(record)
    result=[sx,sy]
    for k,(key,base,field) in enumerate(zip("xy",(base_x,base_y),result)):
        if not any(name.startswith(key) for name in conflicts):
            continue
        fixed=_project_axis(base,field,x,y,k)
        changed=abs(fixed-field)>1e-8
        if not changed.any():
            raise SheetIssue(VIEWS[i]+"局部形变梯度过大，缺少可执行位移")
        row,col=np.nonzero(changed)
        scale=np.abs((fixed-base)[changed]/(field-base)[changed])
        # Effective transition width is the span needed to reach the peak at
        # the steepest observed rate. Measure the same section before and after.
        axis=1 if key+"x" in conflicts else 0
        j=int(np.argmax(abs((field-base)[changed])))
        def width(move):
            line=move[row[j],:] if axis else move[:,col[j]]
            slope=max(abs(np.diff(line)/np.diff(x if axis else y)))
            return round(float(max(abs(line))/slope),4) if slope else None
        record["axes"].append(dict(axis=key,points=len(row),min_step=float(scale.min()),
            box=[int(x[col.min()]),int(y[row.min()]),int(x[col.max()]),int(y[row.max()])],
            width_before=width(field-base),width_after=width(fixed-base),
            peak_before=float(abs(field-base).max()),peak_after=float(abs(fixed-base).max())))
        result[k]=fixed
    record["after"]=_gradients(x,y,*result)
    if _conflicts(record["after"]):
        raise SheetIssue(VIEWS[i]+"局部形变梯度过大，联合求解无可行解")
    record["accepted"]=True
    return tuple(result)


class _RepeatedMap(SheetIssue):
    """Different requested controls compiled to the same sampling grid."""


def _sample(im,ref,src,correction):
    # One inverse map per camera. Each solver step samples the original colour
    # layer, never a previously warped raster. Keep every grid cell monotone.
    mesh=[]
    fingerprint=sha256()
    h=ref["head"]
    for i in range(3):
        left,right=ref["borders"][i:i+2]
        l,r=src["borders"][i:i+2]
        cx=ref["cuts"][i]
        u=src["cuts"][i]
        t=ref["tops"][i]
        v=src["tops"][i]+correction["top"][i]
        y=np.unique(np.r_[0,t,np.arange(t,t+int(1.44*h),profile_contour.GRID_STEP),ref["bottoms"][i],im.height])
        x=np.unique(np.r_[left,np.arange(int(cx-.80*h),int(cx+.80*h),3),right])
        if x[0]!=left or x[-1]!=right or y[-1]!=im.height:
            raise SheetIssue("头部超出独立视角范围")
        if i==0:
            dest=[t,ref["mouth"],ref["y"]]
            orig=[v,src["mouth"]+correction["mouth"],src["y"]+correction["chin"]]
        else:
            dest=[t,t+ref["profile_height"]]
            orig=[v,src["tops"][i]+src["profile_height"]]
        sy=np.interp(y,dest+[ref["bottoms"][i]],orig+[src["bottoms"][i]])
        sy=np.where(y<t,v+y-t,sy)
        sy=np.where(y>ref["bottoms"][i],src["bottoms"][i]+y-ref["bottoms"][i],sy)
        # Horizontal placement follows the crown axis. Ease out to each
        # panel cut beyond the face, leaving the hands within their own view.
        z=(y[:,None]-t)/h
        dx=x[None,:]-cx
        q=np.abs(dx)/h
        scale=src["crown"][i]/ref["crown"][i]-1
        if "crown" in correction:
            scale+=correction["crown"][i]
        sx=u+dx+scale*dx*_fade((.76-z)/.30)*_fade((.79-q)/.27)
        sy=np.broadcast_to(sy[:,None],(len(y),len(x)))
        # Keep the camera translation separate from local corrections.
        base_x=np.broadcast_to(u+dx,sx.shape).copy()
        base_y=sy
        if i==0:
            # Widen the short lower arc without stretching the lip crease.
            radius=ref["width"]*.5
            gain=(src["width"]-ref["width"])*.5+correction["arc"]
            arc=_fade((z-.876)/.077)*_fade((1.09-z)/.08)
            sx+=gain*np.clip(dx/radius,-1,1)*arc*_fade((.33-q)/.19)
        elif i==2 and "arc" in ref and "arc" in src:
            sx,sy=profile_contour.register(ref,src,y,dx,sx,sy,correction)
        elif i==2:
            # Positive setback shifts the projected chin posteriorly.
            sx+=(ref["setback"]-src["setback"])*_fade((z-.823)/.092)*_fade((1.105-z)/.11)*_fade((dx/h-.02)/.18)
            # Additional solver controls decay on every edge of the chin patch.
            # Retain the original registration elsewhere, including the soles.
            patch=_fade((.80-dx/h)/.17)*_fade((dx/h+.18)/.18)
            patch[:,0]=patch[:,-2:]=0  # Stop before the wide cell at the panel border.
            sx+=correction["depth"]*patch*_fade((z-.823)/.092)*_fade((1.105-z)/.11)*_fade((dx/h-.02)/.18)
            sy=sy+correction["profile"]*patch*_fade((z-.80)/.14)*_fade((1.23-z)/.18)
        else:
            sx+=.55*(src["width"]-ref["width"])*.5*_fade((z-.86)/.09)*_fade((1.09-z)/.10)*_fade((dx/h+.03)/.21)
        if "body" in correction:
            offset=correction["body"][i]["offset"]
            shift=_fade((z-1.05)/.36)*(offset-(u-cx))
            sx+=shift
            base_x+=shift
        sx[:,0],sx[:,-1]=l,r
        base_x[:,0],base_x[:,-1]=l,r
        log=correction.get("preflight")
        start=len(log) if log is not None else 0
        sx,sy=_preflight(i,x,y,sx,sy,base_x,base_y,log)
        if log is not None and len(log)>start:
            log[-1]["phase"]="正侧局部" if "apex" in correction else "三视角基准"
        if _conflicts(_gradients(x,y,sx,sy)):
            raise SheetIssue(VIEWS[i]+"局部形变梯度过大")
        fingerprint.update(sx.tobytes())
        fingerprint.update(sy.tobytes())
        for j in range(len(y)-1):
            for k in range(len(x)-1):
                mesh.append(((int(x[k]),int(y[j]),int(x[k+1]),int(y[j+1])),
                    (sx[j,k],sy[j,k],sx[j+1,k],sy[j+1,k],sx[j+1,k+1],sy[j+1,k+1],sx[j,k+1],sy[j,k+1])))
    if (seen:=correction.get("sampled")) is not None:
        stamp=fingerprint.digest()
        if stamp in seen:
            raise _RepeatedMap("可行位移与已测网格重复，停止重复采样")
        seen.add(stamp)
    return im.transform(im.size,Image.Transform.MESH,mesh,Image.Resampling.BICUBIC,fillcolor=im.getpixel((1,1)))


_PROFILE_KEYS={"setback","profile_height","throat","projection"}


def _local_steps(ref,m,point,low,high):
    """Replan only controls whose station budget conflicts with a measured move."""
    for method,step in profile_contour.proposals(ref,m):
        requested=point+step
        feasible=np.clip(requested,low,high)
        if np.array_equal(feasible,requested):
            yield method,feasible
            continue
        yield method+" · 可行步长",feasible
        # If a coupled proposal saturates one control, try the independent
        # components without dragging the clipped endpoint along with them.
        conflict=feasible!=requested
        independent=np.where(conflict,point,feasible)
        if np.any(independent!=point):
            yield method+" · 隔离冲突轴",independent


def _damped_step(ref,old,new,point,trial):
    """Interpolate a bracketed zero crossing, or back off a new lock violation."""
    fractions=[]
    for feature in ("projection","throat"):
        a=old["arc"][feature]-ref["arc"][feature]
        b=new["arc"][feature]-ref["arc"][feature]
        if abs(a)>.5 and a*b<0:
            fractions.append(a/(a-b))
    if fractions:
        return point+(trial-point)*np.clip(min(fractions),.15,.85)
    if any(old[k]==ref[k]!=new[k] for k in ("setback","profile_height")):
        return point+.5*(trial-point)


def _joint_fit(im,ref,src,delta,out,m,trace):
    """Evaluate bounded, evidence-specific deformations on the original colour layer."""
    reference=np.asarray(out)
    head=ref["head"]
    t,cx=ref["tops"][2],ref["cuts"][2]
    yy,xx=np.ogrid[:im.height,:im.width]
    region=((yy>=t+.80*ref["arc"]["throat"]-3)&(yy<t+1.32*ref["arc"]["throat"]+3)&
            (xx>=max(ref["borders"][2],cx-.25*head-3))&(xx<cx+.79*head+3))
    limits=np.minimum([3.,1.8,2.],head*np.array([.027,.013,.019]))
    low,high=profile_contour.station_limits(ref,src,limits)
    point=np.zeros(3)
    seen={(0.,0.,0.)}
    samples={(0.,0.,0.):m}
    subdivisions=0
    budget=12
    while len(seen)<=budget:
        best=None
        plans=list(_local_steps(ref,m,point,low,high))
        while len(seen)<=budget:
            # Rebuild intervals after each real observation, including rejected
            # endpoints. A rejected image is never the source of another warp.
            boundary=None
            for name,proposal,evidence in profile_contour.boundary_plans(ref,samples,low,high):
                if name=="整数边界细分" and subdivisions>=4:
                    continue
                control=(evidence["centre"],evidence["slope"]) if "slope" in evidence else ()
                if tuple(np.round(proposal,5))+control in seen:
                    continue
                method,trial,boundary=name,proposal,evidence
                subdivisions+=int(name=="整数边界细分")
                break
            if boundary is None:
                if not plans:
                    break
                method,trial=plans.pop(0)
            key=tuple(map(float,np.round(trial,5)))
            section=boundary if boundary and "slope" in boundary else None
            signature=key+((section["centre"],section["slope"]) if section else ())
            if np.any(key<low) or np.any(key>high):
                raise SheetIssue("局部配准步长超过标志位预算")
            if signature in seen or len(seen)>budget:
                continue
            seen.add(signature)
            x,y,shelf=key
            try:
                candidate=_sample(im,ref,src,dict(delta,apex=x,bend=y,shelf=shelf,section=section))
            except _RepeatedMap:
                continue
            if np.any(np.any(np.asarray(candidate)!=reference,axis=2)&~region):
                raise SheetIssue("正侧局部求解改变了保护区外像素")
            measured=measure(candidate)
            issues=discrepancies(ref,measured)
            if not section and all(e["key"] in _PROFILE_KEYS for e in issues):
                samples[key]=measured
            score=profile_contour.residual(ref,measured)
            # No regression of an already locked projection or of another camera.
            improved=(not section and all(e["key"] in _PROFILE_KEYS for e in issues) and
                      not any(m[k]==ref[k]!=measured[k] for k in ("profile_height","setback")) and
                      score<profile_contour.residual(ref,m)-.05)
            trace.append(dict(method=method,depth=x,profile=y,shelf=shelf,measured=measured,
                              violations=issues,outside=0,accepted=not issues or improved))
            if boundary:
                trace[-1]["interval"]=boundary
            if not issues:
                return candidate,measured
            if improved:
                best=(np.asarray(key),measured)
                break
            if not boundary and not method.endswith("自适应回退"):
                damped=_damped_step(ref,m,measured,point,np.asarray(key))
                if damped is not None:
                    plans.insert(0,(method+" · 自适应回退",damped))
        if not best:
            break
        point,m=best
    violations=discrepancies(ref,m)
    detail="、".join(f'{e["label"]} {e["expected"]}→{e["actual"]}（允许差 {e["limit"]:.4g}）'
                    for e in violations)
    raise SheetIssue("正侧局部联合配准未找到符合全部约束的位移 · "+detail)


def _profile_fit(im,ref,src,delta,out,m,trace):
    """Trust only full image measurements, resampling the same source at each trial."""
    def residual(measured):
        return np.array([ref["setback"]-measured["setback"],
                         measured["profile_height"]-ref["profile_height"]],float)

    def merit(error):
        return float(error@error)

    # The two landmarks share the detected throat row. A lower error on one
    # coordinate alone is not a reason to move the accepted point.
    anchor=np.asarray(out)
    h=ref["head"]
    t,cx=ref["tops"][2],ref["cuts"][2]
    yy,xx=np.ogrid[:im.height,:im.width]
    region=((yy>=t+.80*h-3)&(yy<t+1.23*h+3)&(xx>=max(ref["borders"][2],cx-.18*h-3))
            &(xx<cx+.80*h+3))
    point=np.zeros(2)
    error=residual(m)
    seen={(0.,0.)}
    # Bound the lateral slope of the vertical displacement at both tapers.
    limit=np.minimum(4.,h*np.array([.035,.014]))
    budget=12
    while len(seen)<=budget:
        move=np.clip(.85*error,-limit,limit)
        plans=[("双轴联合",move)]
        # Only shrink when the full step fails or moves a locked landmark.
        # A plateau at integer resolution needs a larger step instead.
        best=None
        for label,step in plans:
            proposal=np.round(np.clip(point+step,-limit,limit),6)
            key=tuple(map(float,proposal))
            if key in seen or len(seen)>budget:
                continue
            seen.add(key)
            candidate=_sample(im,ref,src,dict(delta,depth=key[0],profile=key[1]))
            if np.any((np.asarray(candidate)!=anchor).any(axis=2)&~region):
                raise SheetIssue("正侧局部求解改变了保护区外像素")
            measured=measure(candidate)
            issues=discrepancies(ref,measured)
            diff=residual(measured)
            allowed=all(e["key"] in _PROFILE_KEYS for e in issues)
            improved=allowed and merit(diff)<merit(error) and not np.any((error==0)&(diff!=0))
            trace.append(dict(method=label,depth=key[0],profile=key[1],outside=0,
                              measured=measured,violations=issues,accepted=improved))
            if not issues:
                return candidate,measured
            if improved:
                best=(proposal,diff,measured)
                break
            if label=="双轴联合":
                flat=np.array_equal(diff,error)
                if flat:
                    plans.append(("离散平台扩步",1.5*move))
                else:
                    plans.append(("局部半步回退",.5*move))
                # Changed both landmarks? Split conflicting controls. When a
                # single active axis perturbs the other, compensate that drift.
                if np.count_nonzero(move)==2:
                    for axis in np.argsort(-np.abs(error)):
                        part=np.zeros(2)
                        part[axis]=move[axis]
                        plans.extend([("冲突分轴",part),("分轴半步",part*.5)])
                elif not flat and np.any((error==0)&(diff!=0)):
                    induced=np.where(error==0,diff,0.)
                    plans.extend([("交叉补偿",move+.425*induced),
                                  ("交叉补偿半步",.5*move+.425*induced)])
            if label=="局部半步回退" and not np.array_equal(diff,error):
                plans.append(("局部区间细分",move*(.25 if diff@error<=0 else .75)))
        if best is None:
            break
        point,error,m=best
    try:
        chin_fit.check_lock(ref,m,0)
    except SheetIssue as exc:
        raise SheetIssue("正侧双轴局部求解未找到满足全部约束的步长 · "+str(exc)) from exc
    raise SheetIssue("正侧局部求解缺少完整的复测证据")


def _basis_step(ref,src,m,errors,delta,observations):
    """Retain completed views. Solve measured, outstanding controls independently."""
    keys={q["key"] for q in errors}
    active={q["label"] for q in errors}
    moves={}
    def plan(name,index,error,gain,limit):
        key=name if index is None else name+str(index)
        old=delta[name] if index is None else delta[name][index]
        step=error*gain
        method="实测偏差"
        if key in observations:
            position,residual=observations[key]
            # An identical response cannot justify another blind increment.
            if abs(error-residual)<1e-6:
                return
            if (position-old)*(error-residual)>0:
                slope=(position-old)/(error-residual)
                step=error*float(np.clip(slope,.25*gain,2*gain))
                method="实测斜率"
            elif abs(error)>=abs(residual):
                return
        value=round(float(np.clip(old+step,-limit,limit)),6)
        if value==old:
            return
        observations[key]=(old,error)
        if index is None:
            delta[name]=value
        else:
            delta[name][index]=value
        moves[key]=dict(method=method,previous=old,value=value,residual=error)
    h=ref["head"]
    # Height is a difference. A one-row crown error can pass the 2px
    # camera check but fail the much tighter height lock. Restore each
    # endpoint independently rather than pushing an aligned chin away.
    top_error=m["tops"][0]-ref["tops"][0]
    chin_error=m["y"]-ref["y"]
    crown_drives_height=("head" in keys and top_error!=0 and
                         abs(chin_error)<abs(m["head"]-h) and
                         abs(chin_error-top_error-(m["head"]-h))<.002)
    for i,view in enumerate(VIEWS):
        if i==0 and crown_drives_height:
            plan("top",0,top_error,1.,.035*h)
            if "top0" in moves:
                moves["top0"].update(method="正面头高端点分解",chin_error=round(chin_error,5))
        elif view+"颅顶" in active:
            plan("top",i,m["tops"][i]-ref["tops"][i],.5,.035*h)
        if view+"颅宽" in active:
            ratio=src["crown"][i]/ref["crown"][i]
            plan("crown",i,m["crown"][i]-ref["crown"][i],
                 ratio/ref["crown"][i],max(0.,.24-abs(ratio-1)))
    if "mouth" in keys:
        plan("mouth",None,m["mouth"]-ref["mouth"],1.,.04*h)
    need_chin="head" in keys or ("lower" in keys and "mouth" not in keys)
    if crown_drives_height:
        projected_lower=(m["y"]-m["mouth"])/(m["y"]-ref["tops"][0])
        need_chin=abs(chin_error)>.004*h or ("lower" in keys and "mouth" not in keys
                                              and abs(projected_lower-ref["lower"])>.004)
    if need_chin:
        plan("chin",None,chin_error,.60,.04*h)
    if "width" in keys:
        plan("arc",None,m["width"]-ref["width"],.36,.04*h)
    return moves


def align(im,ref,src,trace,body=None,*,preflight=None):
    if (abs(src["head"]/ref["head"]-1)>.13 or
            any(abs(a/b-1)>.24 for a,b in zip(src["crown"],ref["crown"])) or
            max(abs(a-b) for a,b in zip(src["cuts"],ref["cuts"]))>.035*im.width or
            max(abs(a-b) for a,b in zip(src["tops"],ref["tops"]))>.025*im.height):
        raise SheetIssue("白模与上色稿的头部尺度或机位差过大，无法安全配准")
    delta=dict(top=[0]*3,crown=[0.]*3,mouth=0.,chin=0.,arc=0.,depth=0.,profile=0.,sampled=set())
    if preflight is not None:
        delta["preflight"]=preflight
    if body:
        delta['body']=body
    observations={}
    seen=set()
    for turn in range(6):
        out=_sample(im,ref,src,delta)
        m=measure(out)
        errors=discrepancies(ref,m)
        trace.append(dict(method="三视角基准",measured=m,violations=errors,accepted=not errors))
        if not errors:
            return out,m
        if all(e["key"] in _PROFILE_KEYS for e in errors):
            if "arc" in ref:
                return _joint_fit(im,ref,src,delta,out,m,trace)
            return _profile_fit(im,ref,src,delta,out,m,trace)
        signature=tuple((q["label"],q["actual"]) for q in errors if q["key"] not in _PROFILE_KEYS)
        if signature in seen or turn==5:
            break
        seen.add(signature)
        moves=_basis_step(ref,src,m,errors,delta,observations)
        if not moves:
            break
        trace[-1]["adjustments"]=moves
    chin_fit.check_lock(ref,m,0)
    raise SheetIssue("没有可验证的独立配准步长 · "+"、".join(q["label"] for q in errors))


def complexion(rgb):
    r,g,b=np.moveaxis(rgb.astype(np.float32),2,0)
    # Exclude neutral cloth, deep ink, eyes and the studio background.
    return _fade((r-b-12)/25)*_fade((r-g-5)/16)*_fade((g-b+7)/14)*_fade((g-67)/48)


def tint(base,donor,ref,direction):
    """Transfer colour statistics, never donor coordinates or silhouette."""
    rgb=np.array(base)
    strength=complexion(rgb)
    medians=[]
    for pic in (rgb,np.asarray(donor)):
        sample=pic[round(.18*len(pic)):round(.89*len(pic))]
        warm=sample[complexion(sample)>.85]
        if len(warm)<.015*pic.shape[0]*pic.shape[1]:
            raise SheetIssue("肤色样本不足，无法与服装和背景分离")
        medians.append(np.median(warm,axis=0))
    delta=medians[1]-medians[0]
    if abs(delta).max()<2 or direction and direction*np.mean(delta)<1:
        raise SheetIssue("画师返回的肤色没有落实指定调整方向")
    if abs(delta).max()>48:
        raise SheetIssue("肤色样本差异过大，无法可靠转移")
    # Colour the whole skin surface, including cheeks and neck. Fade out
    # away from its sampled palette to retain iris, lip, line and shade colours.
    red,green,blue=np.moveaxis(rgb.astype(np.float32),2,0)
    distance=np.maximum(abs(green-medians[0][1]),abs(blue-medians[0][2]))
    strength*=_fade((80-distance)/52)*_fade((red-medians[0][0]+68)/44)
    # Apply less chroma than the donor when shadows are strongly saturated.
    delta*=min(1.,24/max(1,np.max(abs(delta))))
    out=np.rint(rgb+strength[:,:,None]*delta).clip(0,255).astype(np.uint8)
    changed=(out!=rgb).any(axis=2)
    if not changed.any() or np.any(changed&(strength==0)):
        raise SheetIssue("肤色转移没有有效覆盖或越界")
    return Image.fromarray(out),dict(delta=delta.tolist(),pixels=int(changed.sum()),outside=0)


def plan(job,history):
    if (job.get("target")!="body" or job.get("mode")!="full" or job.get("i") not in (1,2)
            or "drawing_limit" not in job or job.get("refine_base")):
        return
    import sheet_guard as guard
    stage=job["i"]
    name=job.get("accepted",{}).get(str(stage-1))
    row=next((a for a in job.get("events",[]) if a["i"]==stage-1 and a["file"]==name),None)
    if stage==2 and (not row or not row.get("local_edit",{}).get("skin_lock")):
        return
    if not row or row.get("fatal"):
        raise SheetIssue("缺少已通过的全身白模")
    lock=dict(file=name,sha256=row["hash"])
    with Image.open(guard.source(job,lock)) as base:
        if base.width<MIN_MEASURE_WIDTH and not row.get("local_edit",{}).get("contour"):
            return  # Existing low-resolution workflows cannot resolve subpixel jaw sections.
    result=dict(**lock,skin_lock=lock,skin_mode="initial",zones=["肤色","五官","面部轮廓"],reasons=[])
    if stage==2:
        result.update(muscle=True,zones=["肌肉体态"],clay_lock=row["local_edit"]["skin_lock"])
        guard.source(job,result["clay_lock"])
    if not history:
        return result
    last=history[-1]
    if last.get("fatal") or last.get("unresolved") or last.get("region_routes"):
        raise SheetIssue("存在未解决的结构争议，停止上色")
    ruling=last.get("arbitration",{})
    fix=ruling.get("fix") if ruling.get("decision")=="resolve" else last.get("fix","")
    causes=[guard.actionable(fix or ""),*(last.get("blind") or {}).get("surface_issues",[])]
    text="，".join(x for x in causes if x)
    material=bool(re.search("肤色|小麦|肤调|皮肤色|肤质|肤色调",text))
    shape=bool(re.search("颅|颏|下颌|下巴|脸型|头高|头部轮廓|头身比",text))
    detail=bool(re.search("眼|瞳|虹膜|眉|唇|鼻|耳|描线|光影|画风|阴影|明暗|上色|睫|色块|勾线|五官|渲染",text))
    goals=limbs.requests(text)
    muscle=stage==2 and bool(re.search("腹|胸|髋|锁骨|肌肉|肌理|肋|骨点|沟|筋|明暗|张力|臀|体块",text))
    if not (material or shape or detail or goals or muscle):
        raise SheetIssue("上色缺陷缺少可定位的材质或形体依据")
    mode="detail" if detail or muscle else "tint" if material else "limbs" if goals else "restore"
    if goals:
        result["limb_goals"]=goals
    result.update(file=last["file"],sha256=last["hash"],skin_mode=mode,
                  tone_direction=-1 if re.search("调深|深一|更深|加深|稍深|略深|压暗",text) else
                                 1 if re.search("调浅|提亮|更浅|稍浅|略浅",text) else 0,
                  reasons=[x for x in causes if x],restore_shape=shape,
                  zones=(["肤色"] if material else [])+(["面部轮廓"] if shape else [])+(["五官与明暗"] if detail else [])
                        +(["肌肉体态"] if muscle else [])+list(dict.fromkeys(q["part"] for q in goals)))
    return result


def check(job,edit):
    import sheet_guard as guard
    with Image.open(guard.source(job,edit["skin_lock"])) as im:
        ref=measure(im.convert("RGB"))
    edit["skin_reference"]=ref
    mode=edit["skin_mode"]
    if mode!="initial":
        with Image.open(guard.source(job,edit)) as prev:
            old=measure(prev.convert("RGB"))
        edit["skin_previous"]=old
        if mode=="restore" and not discrepancies(ref,old):
            raise SheetIssue("上色稿已满足白模几何锁，缺少可执行的新增形体依据")
    checks=[dict(part="面部轮廓",op="继承已通过白模",views=list(VIEWS),unit="px",
                 value={k:ref[k] for k in ("tops","crown","profile_height","mouth","setback","width")})]
    if edit.get("limb_goals"):
        with Image.open(guard.source(job,edit["skin_lock"])) as sheet, Image.open(guard.source(job,edit)) as prev:
            sample,receipt=limbs.register(sheet.convert("RGB"),prev.convert("RGB"),ref,edit["limb_goals"])
            for part in receipt["regions"]:
                checks.append(dict(part=part["label"],op="按轮廓配准",views=[part["label"][:2]],
                                   value=part["before"],unit="px"))
            if mode=="limbs":
                if discrepancies(ref,old):
                    raise SheetIssue("局部四肢编辑不能覆盖未解决的头部漂移")
                chin_fit.check_lock(old,measure(sample),0)
                edit["limb_plan"]=dict(mask=receipt["mask"],result=sha256(sample.tobytes()).hexdigest())
    if mode not in ("restore","limbs"):
        checks.append(dict(part="肤色" if mode=="tint" else "材质与五官",op="独立调色" if mode=="tint" else "对齐上色",
                           views=list(VIEWS),value=1,unit="层"))
    if edit.get("muscle"):
        checks[0]["op"]="继承通过的上色稿"
        if mode in ("initial","detail"):
            checks[-1]["part"]="肌肉体态"
            checks[-1]["op"]="按上色稿对齐"
    edit["checklist"]=checks


def discrepancies(ref,m):
    errors=chin_fit.lock_errors(ref,m,0)+profile_contour.errors(ref,m)
    for k,label,tol in (("tops","颅顶",2),("crown","颅宽",max(3,.035*ref["head"]))):
        for v,a,b in zip(VIEWS,ref[k],m[k]):
            if abs(a-b)>tol:
                errors.append(dict(key=k,label=v+label,expected=a,actual=b,limit=tol))
    return errors


def protect(job,edit,original,donor,raw):
    import sheet_guard as guard
    path=guard.source(job,edit["skin_lock"])
    mode=edit["skin_mode"]
    ref=edit["skin_reference"]
    diagnostic=dict(stage="输入核验",anchor=edit["skin_lock"],mode=mode,steps=[])
    try:
        with Image.open(path) as sheet:
            clay=sheet.convert("RGB")
            if clay.size!=donor.size or clay.size!=original.size:
                raise SheetIssue("白模、上色稿与原画幅不一致")
        if raw==path.read_bytes() or (mode not in ("restore","limbs") and np.array_equal(original,donor)):
            raise SheetIssue("没有收到有效的新上色内容")
        if mode in ("tint","restore","limbs"):
            initial=original
            src=edit["skin_previous"]
        else:
            initial=donor
            diagnostic["stage"]="上色稿定位"
            src=measure(donor)
        diagnostic["before"]=src
        diagnostic["violations"]=discrepancies(ref,src)
        diagnostic["stage"]="白模几何继承"
        if diagnostic["violations"] or mode in ("initial","detail"):
            axes=diagnostic["registration"]=torso(clay,initial,ref,True)
            if edit.get("muscle"):
                diagnostic["stage"]="体态稿继承上色几何"
                out=muscle_layer(clay,initial,ref,src,axes)
                m=measure(out)
            else:
                out,m=align(initial,ref,src,diagnostic["steps"],axes,
                            preflight=diagnostic.setdefault("preflight",[]))
        else:
            out,m=initial,src
        if mode in ("initial","detail") or edit.get("limb_goals"):
            diagnostic["stage"]="四肢分区配准"
            out,local=limbs.register(clay,out,ref,edit.get("limb_goals"))
            diagnostic["limbs"]=local
            if constraint:=edit.get("limb_plan"):
                if local["mask"]!=constraint["mask"] or sha256(out.tobytes()).hexdigest()!=constraint["result"]:
                    raise SheetIssue("四肢返修与生成前定位不一致")
            if local.get("changed"):
                m=measure(out)
        if mode=="tint":
            diagnostic["stage"]="肤色转移"
            out,diagnostic["material"]=tint(out,donor,ref,edit["tone_direction"])
            m=measure(out)
        diagnostic["after"]=m
        diagnostic["stage"]="成稿复测"
        chin_fit.check_lock(ref,m,0)
        if discrepancies(ref,m):
            raise SheetIssue("成稿偏离白模 · "+"、".join(e["label"] for e in discrepancies(ref,m)))
        if mode!="initial" and not discrepancies(ref,edit["skin_previous"]):
            chin_fit.check_lock(edit["skin_previous"],m,0)
        diagnostic["body"]=torso(clay,out,ref)
        for camera in diagnostic["body"]:
            if camera["overlap"]<.80:
                raise SheetIssue(f'{camera["view"]}肩部至脚底轮廓与白模偏差过大 · 重合度 {camera["overlap"]:.1%}')
        if edit.get("clay_lock"):
            with Image.open(guard.source(job,edit["clay_lock"])) as white:
                white=white.convert("RGB")
                baseline=measure(white)
                chin_fit.check_lock(baseline,m,0)
                if profile_contour.errors(baseline,m):
                    raise SheetIssue("体态稿相对原白模的颏颈连续轮廓漂移")
                diagnostic["white_body"]=torso(white,out,baseline)
                if any(c["overlap"]<.80 for c in diagnostic["white_body"]):
                    raise SheetIssue("体态稿相对原白模的身体轮廓漂移")
        changed=int(np.any(np.asarray(out)!=np.asarray(original),axis=2).sum())
        if not changed:
            raise SheetIssue("缺陷没有可见变化")
        diagnostic["stage"]="复测通过"
        buf=BytesIO()
        out.save(buf,format="PNG")
        data=buf.getvalue()
        return data,dict(**edit,output=sha256(data).hexdigest(),donor=sha256(raw).hexdigest(),
                         changed=changed,skin_evidence=diagnostic)
    except SheetIssue as exc:
        reason=diagnostic["stage"]+" · "+str(exc)
        diagnostic["reason"]=reason
        error=SheetIssue(reason)
        error.diagnostic=diagnostic
        raise error from exc

def muscle_layer(accepted,donor,ref,src,axes):
    """Keep the accepted face. Blend at the base of the neck, never across the eyes."""
    if max(abs(a-b) for a,b in zip(src["cuts"],ref["cuts"]))>.035*donor.width or abs(src["head"]/ref["head"]-1)>.13:
        raise SheetIssue("体态稿机位与已通过上色稿不一致")
    params=dict(top=[0]*3,mouth=0.,chin=0.,arc=0.,depth=0.,profile=0.,body=axes)
    pixels=np.array(_sample(donor,ref,src,params))
    original=np.asarray(accepted)
    for i,(x,r) in enumerate(zip(ref["borders"],ref["borders"][1:])):
        y=ref["tops"][i]+round(1.07*ref["head"])
        t=y+round(.13*ref["head"])
        weight=_fade(np.linspace(0,1,t-y))[:,None,None]
        pixels[:y,x:r]=original[:y,x:r]
        pixels[y:t,x:r]=np.rint((1-weight)*original[y:t,x:r]+weight*pixels[y:t,x:r])
    # A new backdrop can move the measured clay edge even with an identical
    # face. Keep the approved studio background outside both silhouettes.
    from PIL import ImageChops, ImageFilter
    layer=Image.fromarray(pixels)
    a,_=silhouette(accepted,accepted.width)
    b,_=silhouette(layer,layer.width)
    union=ImageChops.lighter(a,b).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(1))
    return Image.composite(layer,accepted,union)

