"""Shared 3-D canthus model for authorised head-clay repairs.

Object coordinates point medially, down and forward. The right eye is mirrored
only after orthographic projection. Units are fractions of crown-to-chin height.
"""
import math
import re

import numpy as np

from recognition import SheetIssue
from sheet_landmarks import LidConflict
from lid_intent import central_request, JOIN

YAW={"正面":0, "斜侧":40, "正侧":90}


def ease(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def _inner_margin(gray,row,outer,upper,intercept):
    """Seek a paired trough on the globe side rather than the first skin crease."""
    x,y=row["track"]["origin"]
    sign,h=row["side"],row["h"]
    dy=np.arange(round(.018*h),round(.046*h)+1)
    dx=np.arange(-round(.016*h),round(.064*h)+1)
    ix=x+sign*dx
    if ix.min()<0 or ix.max()>=gray.shape[1] or y+dy[-1]>=len(gray):
        return None
    strip=gray[y+dy[:,None],ix]
    half=max(2,round(.007*h))
    mid=strip[:,half:-half]
    fall=strip[:,:-2*half]-mid
    rise=strip[:,2*half:]-mid
    # Require light on both sides of the same valley. A gradient alone is
    # ambiguous when the outer fold casts another shadow over the eyeball.
    trough=np.minimum(fall,rise)
    location=dx[half:-half]
    prior=outer[0]*dy+outer[1]
    score=trough-.28*np.abs(location-prior[:,None])
    idx=score.argmax(axis=1)
    X=location[idx]
    valid=(trough[np.arange(len(idx)),idx]>9)&(abs(X-prior)<.036*h)
    a,b=np.where(np.triu(valid[:,None]&valid,max(3,len(dy)//3)))
    if not len(a):
        return None
    m=float(np.median((X[b]-X[a])/(dy[b]-dy[a])))
    off=float(np.median((X-m*dy)[valid]))
    valid&=abs(X-m*dy-off)<=max(1.5,.0035*h)
    if (valid.sum()<.55*len(dy) or np.ptp(dy[valid])<.6*np.ptp(dy)
            or m<0 or m>1.2 or upper*m>.75):
        return None
    v=(intercept+upper*off)/(1-upper*m)
    u=m*v+off
    gap=u-(outer[0]*v+outer[1])
    if not .005*h<gap<.038*h or abs(v)>.029*h:
        return None
    return dict(crossing=[round(x+sign*u),round(y+v)],samples=int(valid.sum()),
                separation=round(float(gap),3),slope=round(m,4))


def _lower(gray,row):
    """Fit the near lower margin separately from the longer tracking baseline."""
    h,sign=row["h"],row["side"]
    x,y=row["track"]["origin"]
    offsets=np.arange(round(.013*h),round(.042*h)+1)
    dx=np.arange(-round(.021*h),round(.057*h)+1)
    step=max(1,round(.004*h))
    ix=x+sign*dx
    iy=y+offsets[:,None]
    if ix.min()<step or ix.max()+step>=gray.shape[1] or iy.min()<0 or iy.max()>=len(gray):
        raise SheetIssue("外眦近端切片超出画幅")
    field=gray[iy,ix-step*sign]-gray[iy,ix+step*sign]
    # Follow one connected branch backwards. A separate iris-side trough can
    # be stronger than the lower margin in the first few scanlines.
    root=row["track"]["root"]
    prior=root["offset"]+root["slope"]*offsets[:,None]
    score=np.minimum(field,45)-1.6*abs(dx-prior)
    transitions=np.abs(dx[:,None]-dx[None,:]-.58)
    cost=np.where(transitions<=max(1.55,.003*h),5.*transitions,np.inf)
    j=np.empty(len(offsets),int)
    path=[]
    best=score[0]
    for line in score[1:]:
        options=best-cost
        path.append(options.argmax(1))
        best=line+options.max(1)
    j[-1]=int(best.argmax())
    for k in range(len(path)-1,-1,-1):
        j[k]=path[k][j[k+1]]
    good=(field[np.arange(len(j)),j]>10)&(j>0)&(j<len(dx)-1)
    X=dx[j]
    a,b=np.where(np.triu(good[:,None]&good,max(2,len(j)//3)))
    if not len(a):
        raise LidConflict(row,"近端定位","下睑近端缺少连续边缘")
    m=np.median((X[b]-X[a])/(offsets[b]-offsets[a]))
    c=np.median((X-m*offsets)[good])
    good&=abs(X-m*offsets-c)<=max(2,.005*h)
    if good.sum()<max(4,.5*len(j)):
        raise LidConflict(row,"近端定位","下睑近端连续样本不足")
    if not -.1<m<1.55 or abs(c)>.037*h:
        raise SheetIssue(row["view"]+"下睑近端无法约束球面交点")
    # The upper edge may intersect the lower arc well below the end of the
    # overhang. Fit a robust line using only the intact upper margin.
    u=np.arange(round(.021*h),round(.051*h))
    v=np.arange(-round(.02*h),round(.035*h))
    xx=x+sign*u
    yy=y+v[:,None]
    if yy.min()<step:
        raise SheetIssue("上睑切片越界")
    gradients=gray[yy-step,xx]-gray[yy+step,xx]
    values=v[gradients.argmax(0)]
    ok=gradients.max(0)>=10
    if ok.sum()<.6*len(u):
        raise LidConflict(row,"近端定位","上睑近端证据不足")
    a,b=np.where(np.triu(ok[:,None]&ok,max(2,len(u)//3)))
    if not len(a):
        raise LidConflict(row,"近端定位","上睑近端切线无法辨认")
    tangent=float(np.median((values[b]-values[a])/(u[b]-u[a])))
    if abs(tangent)>.7 or tangent*m>.75:
        raise SheetIssue("睑缘夹角无法定位")
    y0=(np.median((values-tangent*u)[ok])+tangent*c)/(1-tangent*m)
    if abs(y0)>.035*h:
        raise SheetIssue(row["view"]+"上下睑投影分离")
    inner=_inner_margin(gray,row,(m,c),tangent,y0*(1-tangent*m)-tangent*c)
    return float(m),float(c),int(good.sum()),float(y0),tangent,inner


def upper_support(gray,row):
    """Locate the intact upper contact shadow independently of the lower fit."""
    cx,cy=row["orbit"]["contact"]
    h=row["h"]
    u=np.arange(round(.030*h),round(.065*h))
    v=np.arange(-round(.038*h),round(.025*h)+1)
    x=cx+row["side"]*u
    step=max(1,round(.004*h))
    y=cy+v[:,None]
    if (len(u)<6 or x.min()<0 or x.max()>=gray.shape[1]
            or y.min()<step or y.max()+step>=len(gray)):
        return
    drop=gray[y-step,x].astype(float)-gray[y+step,x]
    left=drop.argmax(0)
    right=len(v)-1-drop[::-1].argmax(0)
    # Do not let the first row of a quantized plateau bias the whole rim.
    # Equally strong but disjoint edges provide no unambiguous position.
    plateau=(drop==drop.max(0)).sum(0)==right-left+1
    ok=(drop.max(0)>10)&(left>0)&(right<len(v)-1)&plateau&(right-left<=2*step)
    if ok.mean()<.8:
        return
    a,b=np.where(np.triu(ok[:,None]&ok[None,:],k=max(2,len(u)//3)))
    if not len(a):
        return
    z=.5*(v[left]+v[right])
    m=float(np.median((z[b]-z[a])/(u[b]-u[a])))
    intercept=float(np.median((z-m*u)[ok]))
    inliers=ok&(abs(z-intercept-m*u)<=max(1.5,.003*h))
    if inliers.mean()>=.65 and inliers[:3].any() and inliers[-3:].any():
        # A narrow band can have equal maxima on the outer rim and its
        # shadow. Recover a column only if exactly one peak continues the
        # independently fitted arc. Never average two disjoint ridges.
        aligned=abs(v[:,None]-intercept-m*u)<=max(1.5,.003*h)
        peaks=aligned&(drop==drop.max(0))&(drop>10)
        resolved=(peaks.sum(0)==1)&(left>0)&(right<len(v)-1)&~plateau
        inliers|=resolved
    if inliers.mean()<.8 or abs(m)>.55 or abs(intercept)>.032*h:
        return
    # Sample the actual daylight-to-contact drop, not the darkest single pixel.
    strength=float(np.median(drop.max(0)[inliers]))
    return dict(offset=round(intercept/h,6),slope=round(m,5),samples=int(inliers.sum()),
                contrast=round(strength,3))


def landing_error(gray,row):
    """Subpixel RMS at the transition to the intact upper lid in this camera."""
    model=row["orbit"]
    ray=model["landing_ref"]
    cx,cy=model["contact"]
    h=row["h"]
    u=np.arange(round(.016*h),round(.034*h)+1)
    x=cx+row["side"]*u
    ref=ray["offset"]*h+ray["slope"]*u
    step=max(1,round(.004*h))
    r=max(3,round(.014*h))
    y=cy+np.rint(ref).astype(int)+np.arange(-r,r+1)[:,None]
    if x.min()<0 or x.max()>=gray.shape[1] or y.min()<step or y.max()+step>=len(gray):
        return
    drop=gray[y-step,x].astype(float)-gray[y+step,x]
    j=drop.argmax(0)
    if (j==0).any() or (j==2*r).any() or (drop.max(0)<max(10.,.35*ray["contrast"])).any():
        return
    idx=np.arange(len(x))
    a,b,c=drop[j-1,idx],drop[j,idx],drop[j+1,idx]
    denom=2*b-a-c
    # Never average two separate troughs, even if they have equal strength.
    strongest=drop==b
    if (len(drop)-strongest[::-1].argmax(0)-j>2).any() or (denom<=0).any():
        return
    position=y[j,idx]-cy+.5*(c-a)/denom
    return round(float(np.sqrt(np.mean((position-ref)**2))),4)


def check_landing(gray,row):
    """Apply the same test to previews, isolated contributions and final pixels."""
    error=landing_error(gray,row)
    if move:=row["orbit"].get("landing"):
        if error is None or error>move["before"]-.15 or error>move.get("retained",float("inf")):
            raise LidConflict(row,"收口衔接","上睑实测暗边与原弧线未收敛")
    return error


def _retain_landing(gray,row,stamp):
    model=row["orbit"]
    if (not model.get("landing_ref") or stamp.get("reference")!=model["landing_ref"]
            or landing_error(gray,row)!=stamp["measured"] or stamp["measured"]>stamp["before"]-.15):
        raise LidConflict(row,"继承定位","上一稿实测上睑衔接无法重现")
    move=dict(before=stamp["before"],retained=stamp["measured"])
    if "inset_px" in stamp:
        if type(stamp["inset_px"]) is not int or stamp["inset_px"]!=1:
            raise LidConflict(row,"继承定位","上睑过渡起点超出已验证的范围")
        move["inset_px"]=1
    model["landing"]=move


def _register_landing(model,view,u,v,alternate,*,inset=0.):
    """Land the upper part of the *same* projected loop on the observed ray."""
    _,curve=project(model,view,alternate)
    upper=curve[:len(curve)//2+1][::-1]
    if np.any(np.diff(upper[:,0])<=0):
        raise SheetIssue("上睑投影在转折处发生遮挡")
    ref=model["landing_ref"]
    target=ref["offset"]+u*ref["slope"]
    rim=np.interp(u,upper[:,0],upper[:,1])
    shift=np.clip(target-rim-.001,-.007,.007)
    # Leave both the rounded contact and the lower margin alone. The
    # translation tapers at the native upper ray before the patch ends.
    shift*=ease((u-.003-inset)/.013)*ease((.041-u)/.015)
    return v-shift*ease((.024-v)/.020)


def rim_evidence(gray,row):
    """Count the unsupported crest and the valley between two bright rims.

    Use the first draft's fixed upper ray even when the current dark tip has
    collapsed onto its meeting point. Do not measure the normal lower margin.
    """
    model=row["orbit"]
    trace=model["upper_trace"]
    cx,cy=model["contact"]
    h=row["h"]
    u=np.arange(-round(.041*h),round(.024*h)+1)
    x=cx+row["side"]*u
    y=cy+np.rint(trace["offset"]*h+trace["slope"]*u).astype(int)
    gap=max(2,round(.009*h))
    if x.min()<0 or x.max()>=gray.shape[1] or y.min()<2*gap or cy+gap>=len(gray):
        raise LidConflict(row,"收口保护","上睑亮边复测越界")
    crest=gray[y+np.arange(-gap,1)[:,None],x].max(0).astype(float)
    prominence=crest-np.maximum(gray[y-2*gap,x],gray[y+gap,x])
    wing=int(np.sum((u<0)&(prominence>5)))
    # A second highlight near the unregistered shell leaves a valley
    # below the first one. Measure it only above the lower margin.
    band=np.arange(-round(.035*h),gap+1)[:,None]
    samples=gray[cy+band,x].astype(float)
    low=np.where((cy+band>=y)&(band<=-gap),samples,np.inf).min(0)
    second=samples[band[:,0]>-gap].max(0)
    split=float(np.maximum(0,np.minimum(crest,second)-low-4).mean())
    return wing,round(split,4)


def bind(gray,points,ops,locks):
    eyes=[q for q in points if "track" in q]
    if not eyes:
        return
    # Estimate the same tangent slope from all available views. The three
    # projections share one radius, orientation and contact loop.
    samples=[_lower(gray,q) for q in eyes]
    angle=math.radians(44)
    slopes=[m/math.cos(math.radians(YAW[q["view"]])-angle) for q,(m,c,n,_,_,_) in zip(eyes,samples)]
    lower=round(float(np.clip(np.median(slopes),.26,.85)),5)
    upper=round(float(np.clip(np.median([sample[4] for sample in samples]),-.16,.19)),5)
    shared=dict(radius=.173,azimuth=44,lower=lower,upper=upper)
    # A residual notch at the measured contact is not another long wing.
    # Keep one shared model for all linked views and never move the canthus.
    if all(q.get("corner")==JOIN and math.dist(q["tip"],q["meeting"])<=.012*q["h"] for q in eyes):
        shared["junction"]="cubic"
    for q,(m,c,count,y0,_,inner) in zip(eyes,samples):
        op=next(o for o in ops if o["part"]=="眼睑" and q["view"] in o["views"])
        x,y=q["track"]["origin"]
        h=q["h"]
        # The broad lower-lid fit extrapolates across a curved corner. Use the
        # short arc for contact and keep the broad arc as a separate drift gate.
        contact=[round(x+q["side"]*(c+m*y0+.003*h)),y+round(y0+.0035*h)]
        if inner:
            # A visible globe boundary supplies the contact. Keep the observed
            # skin junction as a separate protected measurement.
            # The contact lies between the two edges, not at the darkest
            # pixel. Reserve space for the rounded lid and its inner shadow.
            contact=[round(.38*a+.62*b) for a,b in zip(contact,inner["crossing"])]
            contact[1]+=round(.002*h)
        if math.dist(contact,q["meeting"])>.047*h:
            raise SheetIssue(q["view"]+"外眦与局部下睑支撑不一致")
        q["orbit"]=dict(shared,contact=contact,samples=count,inner=inner)
        if trace:=upper_support(gray,q):
            if inner and trace["offset"]<=-.010:
                q["orbit"]["upper_trace"]=trace
            if trace["contrast"]>=18:
                q["orbit"]["contact_contrast"]=trace["contrast"]
        arch=central_request(op["detail"],locks,q["view"])
        if q.get("arch_authorized",arch)!=arch:
            raise SheetIssue("上睑中央动作与预检授权不一致")
        if arch:
            # Trace the upper margin in the locked draft; never move the
            # aperture by another increment on each later redraw.
            width=.139 if q["view"]=="正侧" else .191
            span=np.arange(round(.18*width*h),round(.79*width*h))
            rows=np.arange(-round(.028*h),round(.058*h)+1)
            X=contact[0]+q["side"]*span
            Y=contact[1]+rows[:,None]
            step=max(1,round(.004*h))
            if X.min()<0 or X.max()>=gray.shape[1] or Y.min()<step or Y.max()+step>=len(gray):
                raise SheetIssue("眼裂中段超出机位")
            strength=gray[Y-step,X]-gray[Y+step,X]
            ridge=np.argmax(strength,axis=0)
            if np.mean(strength.max(0)>10)<.8 or np.max(abs(np.diff(ridge)))>.022*h:
                raise LidConflict(q,"弧顶定位","上睑中段缺少连续轮廓")
            q["arch"]=np.column_stack((X,rows[ridge]+contact[1])).tolist()


def camera(degrees):
    t=math.radians(degrees)
    return np.array([[math.cos(t),0,math.sin(t)],[0,1,0],[-math.sin(t),0,math.cos(t)]])


def contact_curve(model,alternate=False):
    """A single C1 lid-to-lid arc lifted onto the globe; no separate end caps."""
    radius=model["radius"]
    normal=camera(-model["azimuth"])[:,2]
    tangent=camera(-model["azimuth"])[:,0]
    # Starting on the upper margin, turn through the common lateral commissure.
    u,v=model["upper"],model["lower"]
    span=.058
    turn=.016 if alternate else .010
    a=np.array([1.,u])
    b=np.array([v,1.])
    t=np.linspace(0,1,33)[:,None]
    if reach:=model.get("closure"):
        if not .020<=reach<.058:
            raise SheetIssue("睑缘收口超出已观测弧长")
        # A quintic with collinear end handles on each measured ray has
        # zero curvature at both joins. Lift one common rim onto the globe.
        turn=reach
        def basis(s):
            # Shorter inner handles for the residual fillet. The end rays,
            # tangents and the active camera projections stay identical.
            return (1-s)**5+3*s*(1-s)**4+(1.5 if alternate else 1.25)*s*s*(1-s)**3
        arc=turn*(basis(t)*a+basis(1-t)*b)
    elif model.get("junction")=="cubic":
        # Both handles meet at the original intersection. The cubic has zero
        # planar curvature at the two straight joins. Match the midpoint of
        # the original quadratic, including its rational weight at t=0.5.
        turn*=4/(1+.70710678) if alternate else 2
        arc=turn*((1-t)**3*a+t**3*b)
    elif alternate:
        # Rational fillet gives a larger radius while preserving both tangents.
        w=.70710678
        arc=turn*((1-t)**2*a+t*t*b)/((1-t)**2+2*w*t*(1-t)+t*t)
    else:
        arc=turn*((1-t)**2*a+t*t*b)
    path=np.vstack((np.linspace(span,turn,18)[:-1,None]*a,arc,
                    np.linspace(turn,span,18)[1:,None]*b))
    radial=np.sqrt(radius**2-(path*path).sum(1))
    return radial[:,None]*normal+path[:,:1]*tangent+path[:,1:]*[0,1,0]


def project(model,view,alternate=False):
    rotation=camera(YAW[view])
    centre=-(rotation@camera(-model["azimuth"])[:,2])*model["radius"]
    curve=contact_curve(model,alternate)@rotation.T
    if np.min(curve[:,2])<=0:
        raise SheetIssue("睑缘背向机位")
    return centre,curve+centre


def _distance(x,y,curve):
    """Oriented distance to projected contact, positive inside the opening."""
    best=np.full_like(x,np.inf)
    side=np.zeros_like(x)
    for (a,b,_),(dx,dy,_) in zip(curve,np.diff(curve,axis=0)):
        s=np.clip(((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy),0,1)
        d=(x-a-dx*s)**2+(y-b-dy*s)**2
        keep=d<best
        side[keep]=np.sign(((x-a)*dy-(y-b)*dx)[keep])
        np.minimum(best,d,out=best)
    return np.sqrt(best)*side


def render(model,view,u,v,alternate):
    """Intersect orthographic rays with the globe and its raised eyelid shell."""
    centre,curve=project(model,view,alternate)
    radius=model["radius"]
    rr=(u-centre[0])**2+(v-centre[1])**2
    eye=np.sqrt(np.maximum(0,radius**2-rr))
    d=_distance(u,v,curve)
    # Correct apparent thickness for foreshortening using the sphere normal.
    sy,sx=np.gradient(d)
    cos=(sx*(u-centre[0])+sy*(v-centre[1]))/np.maximum(1e-8,np.hypot(sx,sy)*radius)
    width=d/np.sqrt(np.maximum(.38,1-cos*cos))
    q=np.maximum(-width,0)
    fillet=.007 if alternate else .0055
    lift=(.0034+.0032*np.exp(-((q-.005)/.005)**2))*ease(q/fillet)
    if model.get("incremental"):
        # Keep the measured globe and lower tangent. Taper the shell and
        # its contact shadow together over the final commissural arc.
        lift*=1-.55*ease(1-np.hypot(u,v)/model["closure"])
    shell=np.sqrt(np.maximum(0,(radius+lift)**2-rr))
    visible=(d<=0)&(shell>=eye)
    depth=centre[2]+np.where(visible,shell,eye)
    gy,gx=np.gradient(depth,float(v[1,0]-v[0,0]),float(u[0,1]-u[0,0]))
    illumination=(1+.68*gy-.06*gx)/np.sqrt(1+gy*gy+gx*gx)
    # Fit diffuse reflection and soft contact occlusion separately, so the
    # maximum gradient follows the actual contact instead of the raised rim.
    shading=16*(illumination-.82)+14*np.exp(-((width+.007)/.0055)**2)
    # Near a short, fused turn the two margins share a single occlusion
    # trough. Taper its depth and width continuously into the intact rim.
    blend=ease((.021-np.hypot(u,v))/.014) if model.get("junction")=="cubic" else 0.
    if model.get("closure"):
        # Resolve one shared contact shadow. The two high rims lose
        # thickness as they turn, before the normal thins at the corner.
        end=ease((model["closure"]-np.hypot(u,v))/.025)
        taper,soften=(.84,48) if model.get("incremental") else (.38,28)
        shading*=1-taper*end
        shading-=(69-soften*end)*np.exp(-((width-.0035)/(.0054-.0015*end))**2)
    else:
        shading-=(69-15*blend)*np.exp(-((width-.0035)/(.0054-.0009*blend))**2)
    return shading,d,rr<radius**2


def _registration(row,v,alternate,field=None):
    """Register the projected lower shadow to the intact first-draft trough."""
    model=row["orbit"]
    inner=model["inner"]
    cx,cy=model["contact"]
    x,y=inner["crossing"]
    h,s=row["h"],inner["slope"]
    target=(row["side"]*(x-cx)+s*(cy-y))/h+s*v
    _,curve=project(model,row["view"],alternate)
    # Lower half only. A horizontal translation per scanline leaves the
    # horizontal Jacobian exactly one and pins the common contact.
    tail=curve[len(curve)//2:]
    rim=np.interp(v,tail[:,1],tail[:,0])
    shadow=.0035*np.hypot(1.,s)
    shift=np.clip(target-rim-shadow,-.023,.023)*ease((v-.003)/.016)
    if field is not None:
        # The upper registration changes which lower-rim point each ray
        # hits. Continue the tangent to the virtual intersection, leaving
        # the rounded fillet intact. Fade back before the protected lower arc.
        a,b=tail[-18],tail[-1]
        tangent=(b[0]-a[0])/(b[1]-a[1])
        line=a[0]+tangent*(field-a[1])
        join=np.clip(target-line-shadow,-.023,.023)
        # At the profile's short, foreshortened corner the far end of the
        # lower extrapolation is uncertain. Retain the measured contact as
        # the dominant constraint and cap the lateral correction at .006 h.
        shift+=np.clip(.25*(join-shift),-.006,.006)*ease((.025-v)/.024)
    return shift,target


def profile_margin(gray,row):
    """Fit a foreshortened, one-sided globe edge below a split lateral crease."""
    if row["view"]!="正侧" or row["orbit"].get("inner"):
        return
    x,y=row["meeting"]
    sign,h=row["side"],row["h"]
    if h<320:
        return
    dy=np.arange(round(.022*h),round(.047*h)+1)
    dx=np.arange(round(.009*h),round(.076*h))
    step=max(1,round(.003*h))
    if (x-dx[-1]-step<0 or x+dx[-1]+step>=gray.shape[1] or y+dy[-1]>=len(gray)):
        return
    ix=x+sign*dx
    # Locate the last persistent skin-to-globe drop. A smooth eyeball
    # frequently has no second bright flank within the local sample.
    lines=gray[y+dy[:,None],ix-step*sign]-gray[y+dy[:,None],ix+step*sign]
    valid=lines>=16
    last=len(dx)-1-valid[:,::-1].argmax(axis=1)
    good=valid.any(axis=1)
    if good.mean()<.8:
        return
    edge=dx[last]-step+1
    a,b=np.where(np.triu(good[:,None]&good,max(3,len(dy)//3)))
    if not len(a):
        return
    slope=float(np.median((edge[b]-edge[a])/(dy[b]-dy[a])))
    intercept=float(np.median((edge-slope*dy)[good]))
    good&=abs(edge-intercept-slope*dy)<.0035*h
    if (not .28<slope<1.2 or abs(intercept)>.012*h or good.mean()<.75
            or np.ptp(dy[good])<.70*np.ptp(dy)):
        return
    shape=dict(slope=round(slope,5),intercept=round(intercept,4),samples=int(good.sum()))
    score,rows=detached_fold(gray,row,shape)
    if score>=6 and rows>=max(3,round(.006*h)):
        return dict(shape,before=score,rows=rows)


def detached_fold(gray,row,shape):
    """Independent dark valley in skin, separated from the globe by light skin."""
    x,y=row["meeting"]
    sign,h=row["side"],row["h"]
    dy=np.arange(round(.014*h),round(.033*h)+1)
    first=max(2,round(.005*h))
    dx=np.arange(first+1,round(.027*h))
    edge=np.rint(shape["intercept"]+shape["slope"]*dy).astype(int)
    col=x+sign*(edge[:,None]-dx)
    yy=y+dy[:,None]
    trough=np.minimum(gray[yy,col-first],gray[yy,col+first])-gray[yy,col]
    depth=np.maximum(0,trough.max(axis=1))
    return round(float(depth.mean()),3),int((depth>8).sum())


def hook(gray,row):
    """Lateral detached dark trough, measured against the two adjacent flanks."""
    model=row["orbit"]
    inner=model["inner"]
    cx,cy=model["contact"]
    x,y=inner["crossing"]
    h,side=row["h"],row["side"]
    ys=cy+np.arange(round(.014*h),round(.034*h)+1)
    xs=np.rint(x+side*inner["slope"]*(ys-y)).astype(int)
    delta=np.arange(round(.008*h),round(.028*h)+1)
    mid=xs[:,None]-side*delta
    wing=max(2,round(.006*h))
    if (mid.min()<wing or mid.max()+wing>=gray.shape[1] or ys[0]<0 or ys[-1]>=len(gray)):
        raise LidConflict(row,"近端定位","外眦暗线复测越界")
    valley=np.minimum(gray[ys[:,None],mid-wing],gray[ys[:,None],mid+wing])-gray[ys[:,None],mid]
    return float(np.maximum(0,valley.max(axis=1)).mean())


def rim_light(rgb,row):
    x,y=row["orbit"]["contact"]
    r=round(.020*row["h"])
    if r<3 or min(x,y)<r or x+r>=rgb.shape[1] or y+r>=rgb.shape[0]:
        raise LidConflict(row,"外眦明暗","外眦亮边采样不足")
    v,u=np.mgrid[-r:r+1,-r:r+1]
    region=rgb[y+v,x+u][u*u+v*v<=r*r]
    return round(float(np.percentile(region@[.299,.587,.114],95)),3)


def adapt_rim(skin,target,weight,u,v):
    """Bound the new rim by the local exposed clay, leaving shadows untouched."""
    rho=np.hypot(u,v)
    core=rho<=.020
    if core.sum()<24:
        return target
    def luma(color):
        return color[...,0]*.299+color[...,1]*.587+color[...,2]*.114
    light=luma(skin)
    predicted=luma(target)
    original=float(np.percentile(light[core],95))
    trial=light+weight*(predicted-light)
    excess=float(np.percentile(trial[core],95))-original
    if excess<=6.:
        return target
    # Soft shoulder. Leave contact occlusion and ordinary clay luminance
    # unchanged, preserving the hue and the direction of the fitted normals.
    knee=original-3
    highlights=np.maximum(predicted-knee,0)
    compressed=highlights-5*np.tanh(highlights/5)
    fade=ease((.038-rho)/.018)*ease((predicted-light)/4)
    return target-(fade*compressed)[...,None]


def lower_support(row):
    """Join the observed commissure to the measured lower rim, C1 at the join."""
    track=row.get("track") or {}
    line=track.get("lower",{})
    h=row["h"]
    if (h<320 or line.get("samples",0)<12 or track.get("origin")!=row["meeting"]
            or math.dist(row["meeting"],row["tip"])<.018*h):
        return
    length=.046*h
    slope,offset=line["slope"],line["offset"]
    # x(0)=0, x(L)=mL+b and x'(L)=m. Reject a reversed branch.
    start=slope+2*offset/length
    if .12<=start<=slope<=1.55 and .003*h<=-offset<=.030*h:
        return dict(length=length,start=start,curve=-offset/length**2)


def _lower_field(row,shape,x,y):
    mx,my=row["meeting"]
    dy=y-my
    line=dy*(shape["start"]+dy*shape["curve"])
    return dy,line-row["side"]*(x-mx)


def unsupported_shadow(gray,row,shape):
    """Compare the temporal flank outside the lower rim with adjacent skin."""
    mx,my=row["meeting"]
    h=row["h"]
    radius=round(.055*h)
    if mx-radius<0 or mx+radius>=gray.shape[1] or my<0 or my+radius>=gray.shape[0]:
        raise LidConflict(row,"下睑切线","外眦支撑区越界")
    y,x=np.mgrid[my:my+radius,mx-radius:mx+radius+1]
    dy,dist=_lower_field(row,shape,x,y)
    values=gray[y,x].astype(float)
    flank=(dist>.024*h)&(dist<.036*h)
    support=(dist>.004*h)&(dist<.015*h)&(dy>.012*h)&(dy<.031*h)
    rows=np.flatnonzero(support.any(axis=1))
    contrast=[]
    for i in rows:
        skin=np.median(values[i,flank[i]])
        contrast.append(max(0.,skin-np.percentile(values[i,support[i]],20)))
    return round(float(np.mean(contrast)),3)


def apply(base,out,row,support,amount,alternate=False,*,coupled=False):
    """Match the projected patch to unobstructed clay on the same face."""
    (l,t,r,b),mask=support
    model=row["orbit"]
    cx,cy=model["contact"]
    h=row["h"]
    y,x=np.mgrid[t:b,l:r]
    u=(x-cx)*row["side"]/h
    v=(y-cy)/h
    field=v
    trace=model.get("upper_trace") if model.get("closure") else None
    if trace:
        # Invert a monotone vertical displacement, fading completely before
        # the protected lower arc. The two rims still share one projected loop.
        offset=trace["offset"]+np.clip((trace["slope"]-model["upper"])*u,-.004,.004)
        field=v-offset*ease((.025-v)/(.025-offset))
    projected=u
    if inner:=model.get("inner"):
        shift,trough=_registration(row,v,alternate,field if coupled else None)
        projected=u-shift
    if model.get("landing"):
        field=_register_landing(model,row["view"],projected,v,alternate,
                                inset=model["landing"].get("inset_px",0)/h)
    if coupled:
        if not trace or not inner or row["view"]!="正侧":
            raise SheetIssue("侧面收口缺少同机位上下睑支撑")
        # Roll the upper shoulder into the measured lower tangent. Limit
        # descent to one sixth of the mismatch and less than a lid thickness.
        turn=ease((.032-projected)/.023)*ease((.022-field)/.018)
        field+=max(-.005,trace["offset"]/6)*turn
    tone,d,hit=render(model,row["view"],projected,field,alternate)
    skin=base[t:b,l:r].astype(float)
    # Reconstruct skin behind the former unsupported spur, without smearing
    # the dark seam, from a robust fit to intact upper and temporal flanks.
    domain=((u<-.013)|(v<-.020))&(d<-.019)&(np.hypot(u,v)<.055)
    if domain.sum()<20:
        return False
    X=np.stack([np.ones_like(u),u/.04,v/.04],axis=2)
    A=X[domain]
    samples=skin[domain]
    w=np.ones(len(samples))
    for _ in range(3):
        coef=np.linalg.solve(A.T@(w[:,None]*A)+.1*np.eye(3),A.T@(w[:,None]*samples))
        w=1/np.maximum(1,np.linalg.norm(A@coef-samples,axis=1)/9)
    background=np.clip(X@coef,samples.min(0),samples.max(0))
    # Keep the same upper lid thickness approaching the border. At the
    # commissure both margins join and cast one continuous soft shadow.
    seam=ease((d+.019)/.012)*hit
    if model.get("closure") and (contrast:=model.get("contact_contrast")):
        # The exposed globe belongs to the opening. A skin-coloured island
        # between the two shadow troughs looks like a second, detached lid.
        # Continue the measured diffuse occlusion inwards from the shared rim.
        gain=1.12
        if model.get("incremental"):
            gain-=.32*ease(1-np.hypot(u,v)/model["closure"])
        depth=np.minimum(95.,gain*contrast)*np.exp(-np.maximum(0,d-.004)/.017)
        tone-=ease((d+.002)/.009)*np.maximum(0,tone+depth)
    target=background+(seam*tone)[...,None]
    fade=ease((.026-abs(v))/.015)
    if inner:
        fade=np.where(v>0,ease((.035-v)/.016),fade)
    alpha=ease((.031-u)/.021)*fade*ease((u+.05)/.019)
    if trace:
        # Remove both flanks of the displaced highlight up to the intact
        # shoulder, retaining the pupil and the original edit envelope.
        cap=ease((.037-u)/.021)*ease((u+.05)/.019)
        cap*=ease((field+.027)/.013)*ease((.016-v)/.013)
        alpha=np.maximum(alpha,cap)
    if inner:
        overlap=ease((trough+.008-u)/.009)*ease((u-trough+.036)/.013)
        alpha=np.maximum(alpha,overlap*ease((v-.003)/.01)*fade)
    # Remove the original feather and its highlight even when the supported
    # corner is several rows lower. Keep the original measured guard mask.
    path=np.asarray(row["rim_path"])
    dx=(path[:,0]-cx)*row["side"]/h
    dy=(path[:,1]-cy)/h
    line=np.interp(u,dx,dy)
    spur=ease((.025-abs(v-line+.005))/.012)*ease((dx[-1]+.012-u)/.013)
    spur*=ease((u-dx[0]+.022)/.015)*ease((-d+.002)/.008)
    alpha=np.maximum(alpha,spur)*ease((.013-d)/.01)*mask*min(1.,amount*1.25)
    if model.get("closure"):
        # Replace both flanks of the obsolete junction together. The old
        # lateral spur can extend inside the previous opening.
        joint=ease((model["closure"]-np.hypot(u,v))/.018)
        alpha=np.maximum(alpha,joint*ease((.018-d)/.009)*mask*min(1.,amount*1.25))
    patch=out[t:b,l:r]
    if model.get("rim_light_version")==1:
        target=adapt_rim(skin,target,alpha,u,v)
    result=patch+(target-patch)*alpha[...,None]
    if shape:=model.get("lower_support"):
        # Fade the unsupported part of the new shell into the local skin
        # surface. Do not modify the globe side or move the shared endpoint.
        dy,dist=_lower_field(row,shape,x,y)
        blend=ease((dy-.002*h)/(.010*h))*ease((shape["length"]-dy)/(.015*h))
        blend*=ease(dist/(.005*h))*ease((.029*h-dist)/(.012*h))
        # The former wing is above this band. Preserve the recorded temple
        # illumination below it instead of extrapolating a new highlight.
        limit=rim_light(base,row)
        restored=background-np.maximum(0.,background@[.299,.587,.114]-limit)[...,None]
        result+=np.maximum(0.,restored-result)*(blend*mask*min(1.,amount*1.25))[...,None]
    if branch:=model.get("profile_margin"):
        mx,my=row["meeting"]
        offset=y-my
        width=branch["intercept"]+branch["slope"]*offset-(x-mx)*row["side"]
        # Only fill the unsupported temporal pocket. Taper completely on
        # the registered lower margin and on intact skin above the join.
        pocket=ease((width+.003*h)/(.009*h))*ease((.034*h-width)/(.011*h))
        pocket*=ease((offset-.005*h)/(.011*h))*ease((.041*h-offset)/(.010*h))
        result+=np.maximum(0,background-result)*(mask*pocket)[...,None]
    patch[:]=np.rint(result).clip(0,255).astype('uint8')
    return True


def arch(base,out,row,amount):
    """Depress an authorised upper-lid arch with stationary canthi and lower rim."""
    xs,ys=np.array(row["arch"]).T
    k=round(.034*row["h"])
    if ys.min()<=k+2 or ys.max()+k>=len(base):
        raise SheetIssue("上睑弧顶越界")
    band=np.arange(-k,k+1)[:,None]
    y=ys+band
    # Bound the requested sag using the measured original bow. A sinusoid
    # of fixed amplitude can turn a shallow upper rim into a wavy one.
    s=np.linspace(0,1,len(xs))
    taper=16*s*s*(1-s)*(1-s)
    curvature=max(0.,float(np.polyfit(s,ys,2)[0]))
    sag=min(.005*row["h"],.085*curvature)
    weight=taper*ease((k-abs(band))/(.76*k))
    delta=sag*amount*weight
    src=y-delta
    i=np.floor(src).astype(int)
    t=(src-i)[...,None]
    shifted=base[i,xs]*(1-t)+base[i+1,xs]*t
    strength=ease(weight*3)[...,None]
    out[y,xs]=np.rint(out[y,xs]*(1-strength)+shifted*strength).astype("uint8")


def arch_reference(source,ref,edit,pair):
    """Predict the arch alone on the actual frontal camera, preserving the inferior rim."""
    import clay_study
    from PIL import Image
    rows=[q for q in edit["landmarks"] if q.get("arch") and q["view"]=="正面"]
    if len(rows)!=2 or {q["side"] for q in rows}!={-1,1}:
        raise SheetIssue("正面弧顶缺少左右两眼定位")
    samples=[]
    old=clay_study.aperture(source,ref,samples=samples)
    floor=edit["lid_plan"]["arch_floor"]
    if (not old or old!=pair.get("measured") or floor!=pair.get("opening")
            or old<=floor+1/ref["head"]):
        raise LidConflict(rows[0],"弧顶定位","正面眼裂没有足够的实测收束余量")
    base=np.asarray(source)
    isolated=base.copy()
    for q in rows:
        arch(base,isolated,q,edit["lid_plan"]["amount"])
    predicted=clay_study.aperture(Image.fromarray(isolated),ref)
    if not predicted or not floor<=predicted<old:
        raise LidConflict(rows[0],"弧顶定位","独立上睑调整越过本人开度下限或缺少有效位移")
    return dict(samples=samples,head=ref["head"],expected=predicted)


def verify_arch(base,out,edit):
    """A corner or cheek must not change the registered central lid pair."""
    reference=edit["arch_reference"]
    isolated=base.copy()
    for row in edit["landmarks"]:
        if row.get("arch") and row["view"]=="正面":
            arch(base,isolated,row,edit["lid_plan"]["amount"])
    k=max(1,round(.005*reference["head"]))
    for x,upper,lower in reference["samples"]:
        section=np.s_[upper-2*k:lower+2*k+1,x-k:x+k+1]
        if not np.array_equal(isolated[section],out[section]):
            raise SheetIssue("正面外眦或相邻部位牵连眼裂中央实测区域")
    return len(reference["samples"])


def dry_run(base,edit,frames,pin):
    """All cameras share one reach. Replan only a measured junction failure."""
    eyes=[p for p in edit.get("landmarks",[]) if p.get("orbit")]
    if not eyes or not edit.get("lid_plan"):
        return _preview(base,edit,frames,pin)
    solver=edit.get("inherited_solver",{})
    inherited=solver.get("views",[])
    prior=set()
    for row in eyes:
        if row["view"] in inherited:
            model=row["orbit"]
            model["preserve_gain"]=True
            if solver.get("initial_fit"):
                model["incremental"]=True
                if row["view"]=="正侧":
                    import clay_relief
                    if branch:=profile_margin(clay_relief._gray(base),row):
                        model["profile_margin"]=branch
            if "light" in solver:
                matches=[p for p in solver["light"] if p["view"]==row["view"] and p["side"]==row["side"]]
                if len(matches)!=1 or matches[0]["contact"]!=model["contact"]:
                    raise LidConflict(row,"继承定位","前后两轮的收口机位或锚点不一致")
                light=matches[0]
                if landing:=light.get("landing"):
                    import clay_relief
                    _retain_landing(clay_relief._gray(base),row,landing)
                if light["contrast"] is None:
                    model.pop("contact_contrast",None)
                elif light["contrast"]!=model.get("contact_contrast"):
                    raise LidConflict(row,"继承定位","首稿睑缘明暗无法重现")
                if light["reach"] is not None:
                    prior.add(light["reach"])
    # Normalized by crown-to-chin height. The central radius is projected
    # from the 45 degree bisector of the measured support.
    centre=.058/math.sqrt(2)
    last=None
    reaches=[round(centre*factor,5) for factor in (1.,.8,1.2)]
    if len(prior)>1 or not prior.issubset(reaches):
        raise SheetIssue("继承的跨视角收口弧长不一致或超出预检范围")
    if solver.get("initial_fit"):
        if len(prior)!=1 or not all(q["orbit"].get("incremental") for q in eyes):
            raise SheetIssue("首轮收口继承缺少统一弧长或实际作用证据")
        reaches=list(prior)
    for reach in sorted(reaches,key=lambda r:r not in prior):
        for row in eyes:
            row["orbit"]["closure"]=reach
        try:
            measure=[]
            for row in eyes:
                if row["orbit"].get("incremental"):
                    row["orbit"]["rim_light_version"]=1
                else:
                    row["orbit"].pop("rim_light_version",None)
            result=_preview(base,edit,frames,pin,measure=measure)
            if not measure:
                return result
            for row in measure:
                row["orbit"]["rim_light_version"]=1
            return _preview(base,edit,frames,pin)
        except LidConflict as exc:
            last=exc
    raise last


def refine_landings(base,edit,frames,pin,preview,*,protect_shadow=False):
    """Replan a measured shoulder discontinuity without disturbing other eyes."""
    from copy import deepcopy
    eyes=[p for p in edit["landmarks"] if p.get("orbit")]
    for row,item in zip(eyes,preview,strict=True):
        model=row["orbit"]
        old=item.get("quality",{})
        error=old.get("landing")
        if (error is None or error<.75 or model.get("upper_trace") or model.get("landing") or not model.get("closure")
                or (model.get("incremental") and row["tip"]==row["meeting"])):
            continue
        trial=deepcopy(row)
        trial["orbit"]["landing"]=dict(before=error)
        try:
            fresh,=_preview(base,dict(edit,landmarks=[trial]),frames,pin)
        except SheetIssue:
            continue
        quality=fresh["quality"]
        def conflicts(q):
            return {k for k in ("span","shadow","unsupported","detached","crest","valley")
                    if k in old and (k not in q or q[k][1]>old[k][1])}
        if (protect_shadow and quality.get("landing") is not None
                and quality["landing"]<=error-.15 and conflicts(quality)=={"shadow"}
                and row["h"]>=320):
            # The upper ray fits but its blend encroaches on the outer seam.
            # Protect one additional column at contact, keeping both the
            # ramp width and its far boundary. Recompute from pristine pixels.
            trial["orbit"]["landing"]["inset_px"]=1
            try:
                fresh,=_preview(base,dict(edit,landmarks=[trial]),frames,pin)
            except SheetIssue:
                continue
            quality=fresh["quality"]
        if quality.get("landing") is None or quality["landing"]>error-.15 or conflicts(quality):
            continue
        model["landing"]=dict(trial["orbit"]["landing"],after=quality["landing"])
        item.update(fresh)
    return preview


def _preview(base,edit,frames,pin,*,measure=None):
    """Test the planned geometry on the exact source without requesting a donor."""
    import clay_relief
    import sheet_landmarks as marks
    eyes=[r for r in edit.get("landmarks",[]) if r.get("orbit")]
    if not eyes:
        return []
    predicted=base.copy()
    result=[]
    for row in eyes:
        view=row["view"]
        op=next(o for o in edit["operations"] if o["part"]=="眼睑" and view in o["views"])
        i=marks.VIEWS.index(view)
        mode=edit["reconstruction"]
        if mode=="residual" and not any(r["part"]=="眼睑" and view in r["views"] for r in edit.get("switch_basis",[])):
            mode="fit"
        # No change from a hypothetical artist may count as evidence.
        sites=[s for s in edit["site_checks"] if s["part"]=="眼睑" and s["view"]==view
               and s["xy"]==row.get(s["point"])]
        if len(sites)!=2:
            raise SheetIssue(view+"球面预演缺少定位轨迹")
        method=clay_relief._lid(base,predicted,row,op,frames[i],pin,mode)
        box,_=marks.envelope(row,(base.shape[1],base.shape[0]))
        l,t,r,b=box
        weight=pin[t:b,l:r,None]
        patch=predicted[t:b,l:r]
        patch[:]=np.rint(patch*(1-weight)+base[t:b,l:r]*weight).astype('uint8')
        try:
            checked=marks.evidence(dict(site_checks=sites),base,predicted)
        except SheetIssue as exc:
            raise marks.LidConflict(row,"贴球预演",str(exc)) from exc
        def count(pt,radius):
            x,y=pt
            region=np.s_[y-radius:y+radius+1,x-radius:x+radius+1]
            diff=abs(predicted[region].astype(int)-base[region])
            return int((diff.max(2)>=2).sum())
        n=count(row["orbit"]["contact"],3)
        if n<3:
            raise marks.LidConflict(row,"交点预演","同一曲面不会产生可核验变化")
        item=dict(view=view,method=method,contact=n,sites=[s["changed"] for s in checked])
        if row["orbit"].get("closure"):
            item["reach"]=row["orbit"]["closure"]
            if row["orbit"].get("incremental"):
                item["step"]=row["orbit"]["step"]
            item["quality"]=clay_relief.junction_quality(row,clay_relief._gray(base),
                                                          clay_relief._gray(predicted),frames[i])
            if row["orbit"].get("landing",{}).get("inset_px"):
                item["landing_inset_px"]=row["orbit"]["landing"]["inset_px"]
            if row["orbit"].get("canthus_fit") or row["orbit"].get("retained_canthus"):
                import canthus_fit
                item["canthus"]=canthus_fit.verify(clay_relief._gray(predicted),row,item["quality"])
            if row["orbit"].get("rim_light_version")==1:
                item["rim_light"]=[rim_light(base,row),rim_light(predicted,row)]
                if item["rim_light"][1]>item["rim_light"][0]+6:
                    raise LidConflict(row,"外眦明暗","新亮边超出实测皮肤亮度范围")
            elif (measure is not None and mode=="fit" and not row["orbit"].get("preserve_gain")
                  and rim_light(predicted,row)>rim_light(base,row)+6):
                measure.append(row)
        if path:=row.get("arch"):
            item["arch"]=count(path[len(path)//2],4)
            if item["arch"]<3:
                raise marks.LidConflict(row,"弧顶预演","上睑中段缺少可核验变化")
        result.append(item)
    return result
