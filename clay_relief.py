"""Image-space fitting and fixed-support measurements on registered head clay."""
import math
import re

import numpy as np
from PIL import Image, ImageFilter

import sheet_landmarks as marks
import orbit_patch
from recognition import SheetIssue


def _ease(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)


def _gray(rgb):
    return np.asarray(Image.fromarray(rgb).convert("L").filter(ImageFilter.GaussianBlur(.9)),float)


def detail_board(source,frames):
    """Unmarked, equal-scale crops, without the brief or a defect overlay."""
    size=round(.43*max(h for _,_,h in frames))
    canvas=Image.new("RGB",(2*size,3*size),(226,228,227))
    for k,(i,u,v) in enumerate(((0,-.168,.574),(0,.168,.574),(1,.108,.574),
                                (2,.286,.574),(1,-.24,.632),(2,-.081,.632))):
        cx,top,h=frames[i]
        x,y=round(cx+u*h-size/2),round(top+v*h-size/2)
        x,y=max(0,min(source.width-size,x)),max(0,min(source.height-size,y))
        canvas.paste(source.crop((x,y,x+size,y+size)),((k%2)*size,(k//2)*size))
    return canvas.resize((4*size,6*size),Image.Resampling.BILINEAR)


def _operation(edit,part,view):
    return next((o for o in edit.get("operations",[]) if o["part"]==part and view in o["views"]),None)


def _bell(x,y,a,b,w,h):
    return np.exp(-((x-a)/w)**2-((y-b)/h)**2)


def _ridge(x,y,a,b,width,bend=0.,tip=.82):
    """A tapered cartilage arc with a continuously turning centerline."""
    u,v=b[0]-a[0],b[1]-a[1]
    t=np.clip(((x-a[0])*u+(y-a[1])*v)/(u*u+v*v),0,1)
    curve=4*bend*t*(1-t)/math.hypot(u,v)
    radius=width*(1-(1-tip)*_ease(t))
    return np.exp(-((x-a[0]-u*t+v*curve)**2+(y-a[1]-v*t-u*curve)**2)/radius**2)


def _ear(row,x,y,detail):
    # Local frame follows the tilt from the inner rim to the concha.
    h=row["h"]
    sign=row["side"]
    fx,fy=row["fork"]
    cx,cy=row["concha"]
    tx,ty=row["tragus"]
    rx,ry=row["rim"]
    slope=np.clip((cx-rx)/max(1,cy-ry),-.38,.38)
    u=sign*(x-fx-(y-fy)*slope)/h
    v=(y-fy)/h
    cues=[]
    if re.search("分叉|两脚|上下脚|三角窝|对耳轮",detail) and not re.search("保留分叉|不改分叉",detail):
        # A broader superior limb and a shorter oblique inferior limb.
        gap=np.clip((cy-ry)/h,.048,.12)
        root=(-.008,.012)
        stem=_ridge(u,v,(-.009,.061),root,.016,-.006,.94)
        superior=_ridge(u,v,root,(.003,-.39*gap),.015,-.004,.71)
        inferior=_ridge(u,v,root,(.044,-.004),.012,.003,.68)
        well=_bell(u,v,.017,-.14*gap,.013,.157*gap)
        for label,limb in (("对耳轮上脚",superior),("对耳轮下脚",inferior)):
            cues.append((label,limb*(1-stem)*(1-well),well))
        # A smooth union avoids a separate crease for every branch at the root.
        ridge=1-(1-stem)*(1-superior)*(1-inferior)
        height=ridge-.65*well
    else:
        height=np.zeros_like(x,float)
    if re.search("耳屏|切迹",detail) and not re.search("不改耳屏|保留耳屏",detail):
        u,v=sign*(x-tx)/h,(y-ty)/h
        lobe=_bell(u,v,.009,-.013,.015,.021)
        notch=_bell(u,v,-.005,.009,.012,.010)
        if "对耳屏" in detail and not re.search("保留对耳屏|不改对耳屏",detail):
            lobe+=.68*_bell(u,v,-.019,.019,.016,.011)
        cues.append(("耳屏",lobe,notch))
        height+=lobe-.48*notch
    # Directional diffuse relief and shallow recess shading in the original light.
    dy,dx=np.gradient(height)
    tone=14*height+h*(.149*dy+.055*sign*dx)
    return np.clip(tone,-19,19),cues


def _contrast(patch,weight,bright,dark):
    def mean(field):
        w=field*weight
        if w.sum()<2:
            raise SheetIssue("曲面评价区被保护带遮挡")
        return np.sum(patch*w)/w.sum()
    return float(mean(bright)-mean(dark))


def _planes(part,i,x,y,ref):
    h=ref["head"]
    u=(x-ref["cuts"][i])/h
    v=(y-ref["tops"][i])/h
    if i==0:
        u=np.abs(u)
    if part=="颧颊":
        centre=(.213,.076)[i]
        p=_bell(u,v,centre,.688,.069,.047)
        q=_bell(u,v,centre-.012,.764,.081,.055)
    else:
        centre=(.197,-.053)[i]
        z=v-(.85+(.57 if i else -.84)*(u-centre))
        p=_bell(u,z,centre,-.028,.077,.036)
        q=_bell(u,z,centre,.018,.078,.032)
    return 6*p-8*q,[(part+"转折",p,q)]


def _wing(row,gray):
    # Excess shadow on the unsupported side relative to both flanks.
    x,y=row["tip"]
    u,v=np.subtract(row["meeting"],row["tip"])
    length=math.hypot(u,v)
    if length<1:
        return 0.
    scale=row["h"]
    s=np.linspace(.05,.72,12)
    def scan(t):
        i=np.rint(x+s*u-v*t*scale/length).astype(int)
        j=np.rint(y+s*v+u*t*scale/length).astype(int)
        return gray[j,i]
    spine=np.minimum.reduce([scan(t) for t in (-.003,0,.003,.006)])
    return float(np.maximum(0,(scan(-.018)+scan(.018))*.5-spine).mean())


def _seam(row,gray):
    """Contrast of short residual spurs near the original outer junction."""
    x,y=row["meeting"]
    tx,ty=row["tip"]
    d=math.hypot(tx-x,ty-y)
    if d<2:
        return 0.
    u,v=(tx-x)/d,(ty-y)/d
    h=row["h"]
    s=np.linspace(min(.004*h,d/2),min(.055*h,d),18)
    def line(t):
        return gray[np.rint(y+v*s+u*t*h).astype(int),np.rint(x+u*s-v*t*h).astype(int)]
    rim=(line(-.016)+line(.016))*.5
    valley=np.minimum.reduce([line(t) for t in (-.006,-.003,0,.003,.006)])
    return float(np.maximum(0,rim-valley).mean())


def _record(view,name,unit,a,b):
    return dict(view=view,feature=name,unit=unit,before=round(float(a),2),after=round(float(b),2))


def _contract(base,out,row,amount):
    """Compress a cantilever along the lid, preserving the opening and apex."""
    (l,t,r,b),w=marks.envelope(row,(base.shape[1],base.shape[0]))
    x0,y0=row["meeting"]
    vx,vy=np.subtract(row["tip"],row["meeting"])
    length=math.hypot(vx,vy)
    h=row["h"]
    if not .009*h<length<.11*h:
        return
    vx,vy=vx/length,vy/length
    y,x=np.mgrid[t:b,l:r]
    s=(x-x0)*vx+(y-y0)*vy
    n=(y-y0)*vx-(x-x0)*vy
    # Monotonic inverse map from a short rounded termination to the old tip.
    # Keep the original skin fixed beyond the blend, never sample the far lid.
    end=length+.025*h
    short=max(.006*h,length*(1-.96*amount))
    d=np.interp(s,[0,short,end],[0,length,end])
    extent=np.minimum(s,(x-x0)*vx)
    fade=_ease(extent/(.004*h))*_ease((.029*h-abs(n))/(.014*h))*w
    shift=np.maximum(0,d-s)
    u=x+vx*shift
    v=y+vy*shift
    a,c=np.floor(u).astype(int),np.floor(v).astype(int)
    if a.min()<0 or c.min()<0 or a.max()+1>=base.shape[1] or c.max()+1>=base.shape[0]:
        raise SheetIssue("外眦收束超出画幅")
    f,g=(u-a)[...,None],(v-c)[...,None]
    color=(1-g)*((1-f)*base[c,a]+f*base[c,a+1])+g*((1-f)*base[c+1,a]+f*base[c+1,a+1])
    patch=out[t:b,l:r]
    patch[:]=np.rint(patch+(color-patch)*fade[...,None]).clip(0,255).astype("uint8")


def _sample_patch(rgb,x,y):
    x=np.clip(x,0,rgb.shape[1]-1.001)
    y=np.clip(y,0,rgb.shape[0]-1.001)
    i,j=np.floor(x).astype(int),np.floor(y).astype(int)
    a,b=(x-i)[...,None],(y-j)[...,None]
    return (1-b)*((1-a)*rgb[j,i]+a*rgb[j,i+1])+b*((1-a)*rgb[j+1,i]+a*rgb[j+1,i+1])


def _join(rgb,out,row,amount,round_cap,refit=False):
    """Transport the outer lid boundary to the measured junction, keeping the aperture."""
    (l,t,r,b),support=marks.envelope(row,(rgb.shape[1],rgb.shape[0]))
    h=row["h"]
    x0,y0=row["meeting"]
    vx,vy=np.subtract(row["tip"],row["meeting"])
    d=math.hypot(vx,vy)
    if not .002*h<d<.115*h:
        return False
    vx,vy=vx/d,vy/d
    y,x=np.mgrid[t:b,l:r]
    s=(x-x0)*vx+(y-y0)*vy
    n=(y-y0)*vx-(x-x0)*vy
    # Use a rounded end with a wider transition under the upper rim.
    cap=max(1.4,.004*h)
    transverse=_ease((.025*h-abs(n))/(.014*h))
    if refit:
        # A cubic with matched flank slopes extends the intact surrounding
        # surface through a residual short spur, without adding a second seam.
        radius=.019*h
        def flank(k):
            return _sample_patch(rgb,x-vy*(k*radius-n),y+vx*(k*radius-n))
        left,right=flank(-1),flank(1)
        start=np.clip(4*(left-flank(-1.5)),-16,16)
        end=np.clip(4*(flank(1.5)-right),-16,16)
        f=np.clip(.5+.5*n/radius,0,1)[...,None]
        replacement=left*(1-_ease(f))+right*_ease(f)+f*(1-f)*((1-f)*start-f*end)
        coverage=_ease((s+.3*cap)/(1.3*cap))*_ease((d+.018*h-s)/(.013*h))
        coverage*=_ease((radius-abs(n))/(.008*h))
    elif round_cap:
        # Continue surrounding skin across the unsupported wedge by sampling
        # the two flanks. Do not sample across the eye opening.
        radius=.017*h
        plus=_sample_patch(rgb,x-vy*(radius-n),y+vx*(radius-n))
        minus=_sample_patch(rgb,x+vy*(radius+n),y-vx*(radius+n))
        ratio=_ease(.5+.5*n/radius)[...,None]
        replacement=minus*(1-ratio)+plus*ratio
        coverage=_ease((s+np.minimum(abs(n),cap)*.32)/cap)*_ease((d+.017*h-s)/(.014*h))
        coverage*=_ease((radius-abs(n))/(.009*h))
    else:
        length=max(0,d-.002*h)
        # Strictly increasing along the axis, with no reversal at the feather.
        u=_ease((s+.2*cap)/(cap*1.5))
        shift=length*u*(1-np.clip((s-1.3*cap)/(d+.021*h),0,1))
        replacement=_sample_patch(rgb,x+vx*shift,y+vy*shift)
        coverage=transverse*_ease((s+.2*cap)/cap)
    coverage*=support*_ease(((x-x0)*vx+.002*h)/(.005*h))
    w=(coverage*min(1.,1.25*amount))[...,None]
    patch=out[t:b,l:r]
    patch[:]=np.rint(patch*(1-w)+replacement*w).clip(0,255).astype('uint8')
    return True


def _crura(u,v,gap,reach,obliquity=0.):
    """One cartilage stem, two diverging branches and a bounded fossa."""
    # In a foreshortened ear the apparent upper helix can cross the
    # unprojected superior crus. Keep the stem behind the conchal lip.
    a=obliquity
    root=(.004-.017*a,.014+.002*a)
    stem=_ridge(u,v,(-.010-.013*a,.062),root,.015,-.004,.85)
    upper=_ridge(u,v,root,(.015-.021*a,(-.435+.175*a)*gap),.010,-.003,.65)
    lower=_ridge(u,v,root,(reach*(1-.15*a),(-.052+.10*a)*gap),.009,.002,.73)
    ridge=1-(1-stem)*(1-upper)*(1-lower)
    well=_bell(u,v,reach*(.54-.29*a),(-.196+.088*a)*gap,.013,.16*gap)*(1-ridge)
    return stem,upper,lower,well


def _flanks(bright,axis,offset):
    """Compare the crest with both local flanks, cancelling a linear light ramp."""
    flank=np.zeros_like(bright)
    a,b=np.moveaxis(bright,axis,0),np.moveaxis(flank,axis,0)
    b[offset:]+=.5*a[:-offset]
    b[:-offset]+=.5*a[offset:]
    return flank


def _cartilage(row,x,y,detail,patch,alternate):
    """Fit a connected cartilage surface in the observed rim-to-concha frame."""
    old,cues=_ear(row,x,y,detail)
    if not cues:
        return old,cues
    h=row["h"]
    sign=row["side"]
    fx,fy=row["fork"]
    rx,ry=row["rim"]
    cx,cy=row["concha"]
    tx,ty=row["tragus"]
    gap=np.clip((cy-ry)/h,.048,.12)
    slope=np.clip((cx-rx)/max(1,cy-ry),-.38,.38)
    u=sign*(x-fx-(y-fy)*slope)/h
    v=(y-fy)/h
    height=np.zeros_like(u)
    measured=[]
    warp=np.zeros_like(u)
    if any(name.startswith("对耳轮") for name,_,_ in cues):
        reach=np.clip((tx-fx)*sign/h*.70,.044,.061)
        if "concha_offset" in row:
            # The lit crest sits just above the centre of the relief.
            # Stop one vertical sample inside the original conchal wall.
            v=v-row["concha_offset"]-.002
            u=u-row["lean"]*np.maximum(0,.014-v)
        stem,upper,lower,well=_crura(u,v,gap,reach,row.get("obliquity",0.))
        ridge=1-(1-stem)*(1-upper)*(1-lower)
        height+=ridge-.92*well
        warp+=upper-lower
        measured.extend([("对耳轮上脚",upper**2*(1-stem)*(1-lower),well),
                         ("对耳轮下脚",lower**2*(1-stem)*(1-upper),well)])
    if any(name=="耳屏" for name,_,_ in cues):
        u=sign*(x-tx)/h
        v=(y-ty)/h
        lobe=_ridge(u,v,(.014,-.029),(.004,-.004),.014,.004,.92)
        notch=_bell(u,v,-.006,.009,.009,.008)
        if "对耳屏" in detail and not re.search("保留对耳屏|不改对耳屏",detail):
            lobe+=.90*_ridge(u,v,(-.033,.013),(-.015,.020),.012,-.003)
        height+=lobe-.72*notch
        warp+=notch-lobe
        measured.append(("耳屏",lobe,notch))
    # Normal-derived shading and real resampling of both inner cartilage edges.
    dy,dx=np.gradient(height*.010*h)
    shading=(.39*sign*dx+.67*dy+.79)/np.sqrt(1+dx*dx+dy*dy)-.79
    iy,ix=np.indices(height.shape,dtype=float)
    warped=_sample_patch(patch,ix+.003*h*sign*warp,iy+.003*h*warp)
    field=np.clip(np.abs(height)+np.abs(warp)+np.hypot(dx,dy),0,1)
    tone=(warped-patch).mean(2)+19*height+23*shading
    if alternate:
        # Refit the residual against the low-frequency surface instead of
        # stacking another relief pass on a previously cut groove.
        low=np.asarray(Image.fromarray(patch).convert("L").filter(ImageFilter.GaussianBlur(.016*h)),float)
        tone+=field*np.clip(low-patch.mean(2),-15,15)
    return np.clip(tone,-22,22),measured


def _ear_material(prior, donor, weight, h):
    """Transfer broad illumination only, never a displaced second conchal edge."""
    if np.array_equal(prior,donor):
        return
    delta=donor.astype(float)-prior
    # Low-pass the signed change, not the original ear. A second narrow
    # shadow or a shifted antihelix would otherwise survive the relief fit.
    residual=128+np.clip(delta,-18,18)
    low=Image.fromarray(residual.astype("uint8")).filter(ImageFilter.GaussianBlur(max(2.,.012*h)))
    field=np.clip(np.asarray(low,float)-128,-6,6)
    active=weight>0
    donor[active]=np.rint(prior[active]+field[active]*weight[active,None]).clip(0,255).astype("uint8")


def _fair_helix(row,box,base,patch,w,amount):
    """Average along the measured arc, without diffusing through the lip."""
    l,t,_,_=box
    path=np.asarray(row["helix_arc"],float)
    x,y=path[:,0]-l,path[:,1]-t
    mid=x.mean()
    curve=np.polyfit(x-mid,y,2)
    yy,xx=np.indices(w.shape,dtype=float)
    v=yy-np.polyval(curve,xx-mid)
    # Suppress sharp edges from the returned drawing first. Its broad
    # highlights can inform the local roll, not its silhouette.
    _ear_material(base,patch,w,row["h"])
    source=patch.astype(float)
    along=np.zeros_like(source)
    offsets=np.linspace(-.017,.017,13)
    for dx,weight in zip(offsets,np.hanning(len(offsets))):
        u=xx+dx*row["h"]
        along+=weight*_sample_patch(source,u,v+np.polyval(curve,u-mid))
    along/=np.hanning(len(offsets)).sum()
    gate=w*_ease((.025-np.abs(v)/row["h"])/.013)
    patch[:]=np.rint(source+gate[...,None]*amount*np.clip(along-source,-20,20)).clip(0,255).astype("uint8")


def _ear_target(name):
    return 9 if name.endswith("横向隆起") else 21 if name.startswith("对耳轮") else 15


def _ear_rgb(base,patch,w,field,step):
    rgb=patch+(w*field)[...,None]
    if step!=1:
        # Include the smoothing and donor change in the step. Scaling just
        # the new relief could leave a previously distinct shoulder erased.
        rgb=np.where((w>0)[...,None],base+step*(rgb-base),rgb)
    return np.rint(rgb).clip(0,255)


def _balance_contact(base,patch,prior,correction,cues,w,pin,limit,*,fork=None):
    """Project the complete first-pass field, including smoothing and rim lighting.

    Nearby crests share a recess. Measure the response of each basis function
    against every feature and evaluate the clipped, pinned RGB result.
    """
    weight=w*(1-pin)
    def measure(layer):
        return np.array([_contrast(layer,weight,p,q) for _,p,q in cues])
    before=measure(prior)
    target=np.array([_ear_target(n) for n,_,_ in cues])
    desired=before+np.clip(.8*(target-before),-2.,6.)
    if fork:
        import ear_relief
        row,box=fork
        original=ear_relief.inspect(prior,row,box)
        # The old six-level step could leave a crus below both flanks.
        # Solve for the actual deficit while retaining the per-pixel
        # displacement, light, pin and tragus budgets of this operation.
        for i,(name,_,_) in enumerate(cues):
            if name.startswith("对耳轮"):
                desired[i]=max(before[i]-2.,target[i])
        correction=np.clip(correction,-22*limit,22*limit)
    basis=np.stack([p-q for _,p,q in cues])
    jac=np.column_stack([measure(weight*f) for f in basis])
    projection=np.linalg.solve(jac.T@jac+.002*np.eye(len(basis)),jac.T)
    def render(field,step=1.):
        rgb=_ear_rgb(base,patch,w,field,step)
        return _gray(np.rint(rgb*(1-pin[...,None])+base*pin[...,None]).astype("uint8"))
    best,loss=correction,None
    for _ in range(14 if fork else 5):
        actual=render(correction)
        observed=measure(actual)
        residual=desired-observed
        worse=np.maximum(0,abs(observed-target)-abs(before-target))
        score=(bool(np.any(worse)),float(worse@worse),float(residual@residual))
        if fork:
            track=ear_relief.inspect(actual,row,box)
            score=(score[0], track["count"]<max(4,original["count"]), *score[1:])
        if loss is None or score<loss:
            best,loss=correction,score
        if np.max(abs(residual))<.03:
            break
        shift=np.einsum("i,ijk->jk",projection@residual,basis)
        update=np.clip(correction+shift,-22*limit,22*limit)
        if fork and np.max(abs(update-correction))<.001:
            break
        correction=update
    if fork and row.get("shoulder_fit"):
        for name,crest,_ in cues:
            if name!="对耳轮上脚":
                continue
            fit=ear_relief.separate_shoulder(row,box,crest,weight,prior,best,limit,render,
                                             _ear_target(name+"横向隆起"))
            if fit:
                candidate,diagnosis=fit
                observed=measure(render(candidate))
                if np.all(abs(observed-target)<=abs(before-target)):
                    row["shoulder_check"]=diagnosis
                    return candidate
        if original["count"]>=4:
            proposed=render(best)
            count=ear_relief.inspect(proposed,row,box)["count"]
            error=abs(before-target)
            # Prior relief is already continuous. If the full displacement
            # loses a section or worsens a fitted feature, solve on the
            # original-to-proposed segment. Byte rounding is nonmonotone.
            if count<original["count"] or np.any(abs(measure(proposed)-target)>error):
                for num in range(7,1,-1):
                    step=num/8
                    actual=render(best,step)
                    delta=abs(measure(actual)-target)
                    if np.any(delta>error) or not np.any(delta<error):
                        continue
                    try:
                        proof=ear_relief.record(row,box,prior,actual)
                    except SheetIssue:
                        continue
                    if ear_relief.verified([proof],row["view"]):
                        row["relief_step"]=step
                        row["full_sections"]=count
                        break
    return best


def _cartilage_fit(gray,weight,w,tone,cues,limit,initial):
    """Fit each visible limb and notch under the same bounded relief field."""
    fields=[p+.5*q for name,p,q in cues if not name.endswith("横向隆起")]
    if len(fields)<2:
        return initial*tone
    # Shared stem and well receive a convex combination of limb amplitudes.
    basis=np.stack(fields)+1e-6
    basis*=tone/basis.sum(axis=0)
    # Shape the shoulders independently of the shared well. A deeper fossa
    # alone cannot make a flat second branch stand out against both flanks.
    shoulders=[]
    for name,p,q in cues:
        if not name.endswith("横向隆起"):
            continue
        volume=p-q
        dy,dx=np.gradient(volume)
        shoulders.append(np.clip(12*volume+18*dy+7*dx,-12,12))
    if shoulders:
        basis=np.concatenate([basis,np.stack(shoulders)])
    def measure(layer):
        return np.array([_contrast(layer,weight,p,q) for _,p,q in cues])
    goal=np.array([_ear_target(n) for n,_,_ in cues])
    response=np.column_stack([measure(w*f) for f in basis])
    residual=goal-measure(gray)
    # Bounded coordinate descent on the observed linear lighting response.
    # No intensity may exceed the original operation's relief budget.
    gains=np.zeros(len(basis))
    gains[:len(fields)]=initial
    for _ in range(8):
        prior=gains.copy()
        for i,col in enumerate(response.T):
            denom=col@col
            if denom>1e-6:
                gains[i]=np.clip(gains[i]+col@(residual-response@gains)/denom,0,limit)
        if np.max(abs(gains-prior))<1e-4:
            break
    base=initial*tone
    result=np.clip((basis*gains[:,None,None]).sum(axis=0),-22*limit,22*limit)
    def errors(candidate):
        return abs(goal-measure(np.rint(np.clip(gray+w*candidate,0,255))))
    old=errors(base)
    best=base
    best_loss=old@old
    for scale in (1.,.5,.25):
        candidate=base+(result-base)*scale
        proposed=errors(candidate)
        # Keep every surface cue already within one grey level of its goal.
        if np.any((old<=1)&(proposed>1)):
            continue
        if proposed@proposed<best_loss:
            best,best_loss=candidate,proposed@proposed
    for name,p,q in cues:
        if name!="耳屏":
            continue
        initial_contrast=_contrast(gray,weight,p,q)
        if initial_contrast<15:
            continue
        # The two lobes still change shape. Remove only the projection that
        # would amplify their already strong contrast against the notch.
        normal=p-q
        extra=_contrast(w*best,weight,p,q)
        scale=_contrast(w*normal,weight,p,q)
        if extra>0 and scale>1e-6:
            best=np.clip(best-(extra/scale)*normal,-22*limit,22*limit)
    return best


def _notch_return(correction, weight, w, cues, limit):
    """Restore the turn at the incisura independently of mean lobe contrast."""
    for name, crest, recess in cues:
        if name!="耳屏":
            continue
        # Strong existing shadow can make the scalar depth solve assign zero
        # to the entire tragus. Rotate the two flanks toward the local light
        # without deepening the already dark centre.
        normal=crest-.72*recess
        dy,dx=np.gradient(normal)
        slope=.39*dx+.67*dy
        peak=float(np.max(abs(slope)))
        if peak<1e-6:
            continue
        relief=slope*(9*limit/peak)
        response=_contrast(w*normal,weight,crest,recess)
        if response<=1e-6:
            continue
        relief-=_contrast(w*relief,weight,crest,recess)/response*normal
        # Keep the reconstruction within the same total amplitude budget.
        correction=np.clip(correction+relief,-22*limit,22*limit)
    return correction


def _conchal_lip(row,box,gray,correction,limit):
    """Join the measured conchal wall to the inferior crus in the local ear frame."""
    h,side=row["h"],row["side"]
    fx,fy=row["fork"]
    cx,cy=row["concha"]
    tx,ty=row["tragus"]
    # An unresolved lip has no usable axis. Do not invent one from the crop.
    if not (.008*h<(cx-fx)*side<.095*h and fy<cy<ty and ty-cy>.018*h):
        return correction
    l,t,r,b=box
    y,x=np.mgrid[t:b,l:r]
    u,v=side*(x-cx)/h,(y-cy)/h
    tilt=np.clip(side*(tx-cx)/(ty-cy),-.55,.55)
    u-=v*tilt
    # Roll the lower surface of the branch into the bowl, with zero height
    # and a continuous normal at the outer ends. Keep the notch independent.
    sag=np.clip((cy-fy)/h*.32,.007,.015)
    crest=_ridge(u,v,((fx-cx)*side/h+.005,(fy-cy)/h+.012),
                 (.012,-sag),.012,.003,.86)
    bowl=_bell(u,v,-.002,.004,.022,.014)
    fade=_ease(((ty-y)/h-.012)/.023)
    depth=(crest-.72*bowl)*fade
    dy,dx=np.gradient(depth*.008*h)
    light=(.39*side*dx+.67*dy+.79)/np.sqrt(1+dx*dx+dy*dy)-.79
    # Move the existing shadow with the cartilage. Suppress deeper shading
    # where the recess already has a pronounced cast shadow.
    iy,ix=np.indices(gray.shape,dtype=float)
    advected=_sample_patch(gray[...,None],ix-.003*h*dx,iy-.003*h*dy)[...,0]
    delta=advected-gray+9*depth+11*light
    back=_ease((gray-110)/70)
    delta=np.maximum(delta,0)+np.minimum(delta,0)*back
    return np.clip(correction+limit*delta*fade,-22*limit,22*limit)


def _plane_requested(detail,*,directional=False):
    if directional:
        # "Make the currently rounded cheek turn" names the starting state.
        # A separate request to soften or round any surface still vetoes it.
        detail=re.sub(r"(?<=使)圆润(?=(?:连续|平滑)?的?颊面(?:形成|转为|呈现|过渡到))","",detail)
        detail=re.sub(r"(?:削弱|减轻|减少|消除)(?:过于|过度|过强的)?圆润(?:感|度)","",detail)
    # Smoothing the join between two planes does not remove the planes.
    scope=re.sub(r"(?:柔化|圆润)(?:两面|两者|二者|颧面与颊面)?(?:的)?(?:交界|接缝|衔接|边界|接合)","",detail)
    return (not re.search("柔化|弱化|减弱|降低颧峰|减少转折|圆润",scope)
            and not (re.search("内收|收窄",detail) and not re.search("明确|转折|强化|加强|朝向差",detail)))


def _corner_field(row,x,y,radius):
    """Signed aperture distance. Round the intersection of the two measured tangents."""
    track=row["track"]
    ax,ay=track["anchor"]
    u=(x-ax)*row["side"]
    v=y-ay
    slope=track["lower"]["slope"]
    upper=track["upper"]
    a=(u-slope*v)/math.hypot(1,slope)
    b=(v-upper*u)/math.hypot(1,upper)
    # A smooth minimum gives the rim a continuous normal at the corner.
    distance=.5*(a+b-np.hypot(a-b,radius))
    return u,v,distance


def _surface(base,out,row,amount,wide):
    """Reconstruct a small clay height field, then shade its normals under the local light."""
    (l,t,r,b),support=marks.envelope(row,(base.shape[1],base.shape[0]))
    h=row["h"]
    y,x=np.mgrid[t:b,l:r]
    scale=max(1.,h*.004)
    u,v,d=_corner_field(row,x,y,scale*(2.4 if wide else 1.4))
    # Estimate the local skin using a robust quadratic on both undisturbed flanks.
    skin=base[t:b,l:r].astype(float)
    rho=np.hypot(u,v)/h
    ring=(d<-.014*h)&(rho>.023)&(rho<.052)&(abs(v)>.009*h)
    if ring.sum()<24:
        return False
    U,V=u/(.04*h),v/(.04*h)
    X=np.stack([np.ones_like(U),U,V,U*V,U*U,V*V],axis=2)
    A=X[ring]
    values=skin[ring]
    weight=np.ones(len(values))
    for _ in range(3):
        coeff=np.linalg.solve(A.T@(weight[:,None]*A)+.01*np.eye(6),A.T@(weight[:,None]*values))
        weight=1/np.maximum(1,np.linalg.norm(A@coeff-values,axis=1)/10)
    field=np.clip(X@coeff,values.min(0)-5,values.max(0)+5)
    # Rounded roll, sulcus, and spherical eyeball support on the aperture side.
    q=d/scale
    bulb=np.sqrt(np.maximum(0,(.17*h)**2-(u-.107*h)**2-(v-.064*h)**2))
    roll=np.exp(-((q+1.35)/1.32)**2)
    opening=_ease((q+.6)/2.4)
    height=scale*(.86*roll-.74*opening)+.08*opening*(bulb-.12*h)
    if wide:
        # Screened Poisson relaxation: preserve the rolled rim, fair the residual
        # across the crease with fixed heights at the boundary of the patch.
        target=height.copy()
        screen=.16+1.8*roll
        for _ in range(18):
            neighbors=height[1:-1,2:]+height[1:-1,:-2]+height[2:,1:-1]+height[:-2,1:-1]
            height[1:-1,1:-1]=(neighbors+(screen*target)[1:-1,1:-1])/(4+screen[1:-1,1:-1])
    gy,gx=np.gradient(height)
    light=(1+.26*gx+.73*gy)/np.sqrt(1+gx*gx+gy*gy)
    shade=np.clip(48*(light-1)-(.22*row["contrast"])*np.exp(-((q-.42)/1.22)**2),-52,22)
    # A receding tip must not be painted back towards the original anchor.
    # Keep measured skin on the exterior of the rounded wedge.
    axial=(row["tip"][0]-row["track"]["anchor"][0])*row["side"]
    shade*=_ease((u-max(0,axial)+.008*h)/(.014*h))
    target=field+shade[...,None]
    exterior=_ease((-d-.004*h)/(.006*h))*_ease((-u+.003*h)/(.007*h))
    clean=_ease((6-np.abs(skin-field).mean(axis=2))/5)*exterior
    target=target*(1-clean[...,None])+skin*clean[...,None]
    # Only replace the unsupported end. The pupil-side aperture stays intact.
    taper=_ease((.026*h-u)/(.023*h))*_ease((.033*h-abs(v))/(.018*h))
    taper*=_ease((.005*h-d)/(.005*h))
    taper*=support*_ease((.071*h+u)/(.020*h))
    alpha=(min(1.,amount*1.25)*taper)[...,None]
    patch=out[t:b,l:r]
    patch[:]=np.rint(patch*(1-alpha)+target*alpha).clip(0,255).astype('uint8')
    return bool(taper.max()>.5)


def _spur(gray,row):
    """Excess valley and crease energy outside the aperture on a fixed support."""
    x,y=row["track"]["anchor"]
    h=row["h"]
    r=round(.031*h)
    yy,xx=np.mgrid[y-r:y+r+1,x-r:x+r+1]
    u,v,d=_corner_field(row,xx,yy,.006*h)
    mask=(d<-.007*h)&(u<0)&(abs(v)<.014*h)
    patch=gray[yy,xx]
    dy,dx=np.gradient(patch)
    excess=np.maximum(0,.5*(gray[yy-r//2,xx]+gray[yy+r//2,xx])-patch)
    return float(np.mean((excess+np.hypot(dx,dy))[mask]))


def junction_quality(row,before,after,frame):
    """Measure the actual pinned result at the original tip and the redetected junction."""
    view=row["view"]
    final=marks._eye(after,frame,marks.VIEWS.index(view),row["side"])
    span=math.dist(final["tip"],final["meeting"])
    prior=math.dist(row["tip"],row["meeting"])
    old=_wing(row,before)+_seam(row,before)
    new=_wing(row,after)+_seam(row,after)
    retained=row["orbit"].get("preserve_gain",False)
    if (span>prior+(0 if retained else .5) or new>old+(0 if retained else 1.)
            or final["contrast"]<.60*row["contrast"]):
        raise marks.LidConflict(row,"收口保护","交会距离、原位暗缝或睑缘清晰度退化")
    quality=dict(span=[round(prior,3),round(span,3)],shadow=[round(old,3),round(new,3)],
                 inherited=retained)
    if row["orbit"].get("landing_ref"):
        quality["landing"]=orbit_patch.check_landing(after,row)
    if shape:=row["orbit"].get("lower_support"):
        a,b=(orbit_patch.unsupported_shadow(image,row,shape) for image in (before,after))
        if b>max(a,6.):
            raise marks.LidConflict(row,"收口保护","下睑切线外产生新的悬空暗带")
        quality["unsupported"]=[a,b]
    if row["orbit"].get("upper_trace"):
        a,b=[orbit_patch.rim_evidence(image,row) for image in (before,after)]
        if b[0]>a[0] or b[1]>a[1]:
            raise marks.LidConflict(row,"收口保护","上睑外侧亮边或双缘间暗谷退化")
        quality.update(crest=[a[0],b[0]],valley=[a[1],b[1]])
    if branch:=row["orbit"].get("profile_margin"):
        start,_=orbit_patch.detached_fold(before,row,branch)
        end,_=orbit_patch.detached_fold(after,row,branch)
        if start!=branch["before"] or end>=start:
            raise marks.LidConflict(row,"侧面短钩","睑缘外独立暗沟没有减弱")
        quality["detached"]=[start,end]
    return quality


def _lid(base,out,row,op,frame,pin,mode=None):
    i=marks.VIEWS.index(row["view"])
    h=row["h"]
    sign=row["side"]
    x,y=row["meeting"]
    l,r=sorted((round(x-.075*sign*h),round(x+.244*sign*h)))
    t,b=round(y-.105*h),round(y+.156*h)
    if l<0 or t<0 or r>out.shape[1] or b>out.shape[0]:
        raise SheetIssue(row["view"]+"眼裂保护范围超过原图")
    yy,xx=np.ogrid[t:b,l:r]
    u,v=(xx-x)*sign/h,(yy-y)/h
    mask=_ease((u+.072)/.036)*_ease((.24-u)/.054)*_ease((.125-abs(v-.023))/.065)
    src=base[t:b,l:r]
    patch=out[t:b,l:r]
    # Preserve an already short taper if the registered donor grows a new wing.
    # Compare under the same silhouette pin that the final image will use.
    best=None
    choices=[(0.,"linear"),(.85,"linear"),(0.,"taper"),(.85,"taper"),(.85,"contract")]
    if mode:
        choices=[(.92,"join"),(.85,"cap")]+choices if mode=="fit" else [(1.,"hermite"),(.5,"hermite")]
    tracked="track" in row
    if tracked:
        # A persistent defect gets the normal-based solver exclusively.
        choices=[(.5,"round"),(1.,"round")] if mode=="residual" else [(.9,"surface")]+choices
    if "orbit" in row:
        if row.get("arch"):
            orbit_patch.arch(base,out,row,op["amount"])
            # Hold the registered arch in all donor mixes.
            mask*=_ease((.042-u)/.014)
        choices=[(1.,"globe-fillet"),(.48,"globe-fillet")] if mode=="residual" else [(1.,"globe"),(.42,"globe")]
    closure=row.get("orbit",{}).get("closure")
    if closure:
        original=_gray(base)
    trials=[(keep,method,False) for keep,method in choices]
    if closure and row["view"]=="正侧" and row["orbit"].get("upper_trace") and row["orbit"].get("inner"):
        trials.extend((keep,method,True) for keep,method in choices)
    polish=row.get("orbit",{}).get("incremental")
    if polish:
        trials=[(1.,"globe-fillet",False)]
    for keep,method,coupled in trials:
        test=out.copy()
        region=test[t:b,l:r]
        region[:]=np.rint(patch+(src.astype(float)-patch)*(keep*mask[...,None])).astype('uint8')
        if polish and row["meeting"]==row["tip"]:
            # Closed topology has no remaining gap to retract. Diffuse the
            # short fold on the skin at the measured joint only.
            region[:]=src
            support,field=marks.envelope(row,(base.shape[1],base.shape[0]))
            x0,y0,x1,y1=support
            weight=np.zeros((b-t,r-l))
            xl,yt,xr,yb=max(l,x0),max(t,y0),min(r,x1),min(b,y1)
            weight[yt-t:yb-t,xl-l:xr-l]=field[yt-y0:yb-y0,xl-x0:xr-x0]
            weight*=_ease((.020-np.hypot(u,v))/.014)
            smooth=np.array(Image.fromarray(src).filter(ImageFilter.GaussianBlur(h*.004)),float)
            region[:]=np.rint(src+(smooth-src)*weight[...,None]).astype("uint8")
        elif method in ("globe","globe-fillet"):
            if not orbit_patch.apply(base,test,row,marks.envelope(row,(base.shape[1],base.shape[0])),
                                     op["amount"],method=="globe-fillet",coupled=coupled):
                continue
        elif method in ("surface","round"):
            if not _surface(base,test,row,op["amount"],method=="round"):
                continue
        elif method in ("cap","join","hermite"):
            if not _join(base,test,row,op["amount"],method=="cap",method=="hermite"):
                continue
        elif method=="contract":
            _contract(base,test,row,op["amount"])
        else:
            marks.retract_overhang(test,dict(landmarks=[row],operations=[op]),method=method)
        # Preserve the first usable contact. Vary only the remaining
        # displacement, never the donor mix, review gates, or camera.
        fitted=region.copy()
        steps=(1.,.75,.5,.25) if polish else (1.,)
        if polish and "step" in row["orbit"]:
            if row["orbit"]["step"] not in steps:
                raise SheetIssue("收口预检步长不在允许范围内")
            steps=(row["orbit"]["step"],)
        for step in steps:
            candidate=(fitted if step==1. else
                       np.rint(src+(fitted.astype(float)-src)*step).astype('uint8'))
            alpha=pin[t:b,l:r,None]
            region[:]=np.rint(candidate*(1-alpha)+src*alpha).astype('uint8')
            if polish:
                px,py=row["orbit"]["contact"]
                box=np.s_[py-3:py+4,px-3:px+4]
                if (abs(test[box].astype(int)-base[box]).max(2)>=2).sum()<3:
                    continue
            gray=_gray(test)
            try:
                found=marks._eye(gray,frame,i,sign)
                if closure:
                    quality=junction_quality(row,original,gray,frame)
                    if row["orbit"].get("retained_canthus"):
                        import canthus_fit
                        canthus_fit.verify(gray,row)
            except SheetIssue:
                continue
            drift=math.dist(found["meeting"],row["meeting"])
            if drift>.034*h or found["contrast"]<.60*row["contrast"]:
                continue
            span=math.dist(found["tip"],found["meeting"])
            loss=(max(0,span-.007*h)+.32*_wing(row,gray)+.42*_seam(row,gray)+.45*drift+
                  .09*max(0,row["contrast"]-found["contrast"]))
            if closure and "crest" in quality:
                loss+=quality["crest"][1]+.42*quality["valley"][1]
            movement=0.
            if tracked:
                track=row["track"]
                try:
                    arc=marks.lower_arc(gray,track["origin"],sign,h)
                except SheetIssue:
                    continue
                root=track["root"]
                movement=max(abs(arc["offset"]-root["offset"]+v*h*(arc["slope"]-root["slope"])) for v in (.025,.068))
                if movement>.012*h:
                    continue
                loss+=1.6*_spur(gray,row)+.38*math.dist(found["tip"],track["anchor"])+movement
                if row.get("orbit",{}).get("inner"):
                    loss+=1.4*orbit_patch.hook(gray,row)
            guard=None
            if closure and "crest" in quality:
                guard=[span,drift,quality["shadow"][1],quality["crest"][1],quality["valley"][1],movement]
                if coupled and best and any(a>b for a,b in zip(guard,best[3])):
                    continue
            if best is None or loss<best[0]:
                best=(loss,candidate,method,guard,coupled,step)
    if best is None:
        if closure:
            raise marks.LidConflict(row,"收口保护","无法同时满足睑缘接合与下睑保护")
        raise SheetIssue(row["view"]+"睑缘交会点漂移或失去可辨识的上睑")
    patch[:]=best[1]
    if row.get("orbit",{}).get("canthus_fit"):
        import canthus_fit
        canthus_fit.apply(base,out,row,op["amount"])
    if polish:
        row["orbit"]["step"]=best[5]
    return best[2]+("-turn" if best[4] else "")


def fit(base,out,ref,edit,windows,pin):
    """Work only inside the approved islands. Return evidence after applying pin."""
    metrics=[]
    before=_gray(base)
    eye_rows=[]
    supports=[]
    for row in edit.get("landmarks",[]):
        part,view=row["part"],row["view"]
        op=_operation(edit,part,view)
        if not op:
            raise SheetIssue("标志位缺少对应的视角操作")
        i=marks.VIEWS.index(view)
        mode=edit.get("reconstruction")
        if mode=="residual" and not any(q["part"]==part and view in q["views"] for q in edit.get("switch_basis",[])):
            mode="fit"
        if part=="眼睑":
            if row.get("medial"):
                import medial_lid
                if (edit.get("lid_action")!="medial" or row["corner"]!="内眦收口"
                        or bool(row.get("arch"))!=(view in edit["lid_plan"]["arch_views"])
                        or op["amount"]!=edit["lid_plan"]["amount"] or not edit.get("contour_only")):
                    raise SheetIssue("内眦动作或中央弧顶与预检不符")
                medial_lid.apply(base,out,row,op["amount"])
                continue
            frame=(ref["cuts"][i],ref["tops"][i],row["h"])
            retract=marks.retraction_requested(op)
            if plan:=edit.get("lid_plan"):
                if (row.get("corner")!=plan["corner"] or view not in plan["views"]
                        or bool(row.get("arch"))!=(view in plan["arch_views"]) or op["amount"]!=plan["amount"]):
                    raise SheetIssue("眼睑执行位置或幅度与预检授权不符")
            if "lid_action" in edit and retract!=(edit["lid_action"]=="retract"):
                raise SheetIssue("眼睑操作与生成前绑定结果不一致")
            if retract:
                method=_lid(base,out,row,op,frame,pin,mode)
                if edit.get("reconstruction"):
                    metrics.append(dict(view=view,feature="睑缘求解",unit="方法",before="原稿",after=method))
            label=view+("左" if row["side"]==1 else "右") if i==0 else view
            eye_rows.append((label,row,frame,i))
            continue
        box,w=marks.envelope(row,(out.shape[1],out.shape[0]))
        l,t,r,b=box
        if row.get("helix_arc"):
            _fair_helix(row,box,base[t:b,l:r],out[t:b,l:r],w,op["amount"])
            continue
        y,x=np.mgrid[t:b,l:r]
        if edit.get("reconstruction"):
            if row.get("ear_track"):
                _ear_material(base[t:b,l:r],out[t:b,l:r],w,row["h"])
            if edit.get("cartilage_sections") in (1,2):
                import ear_relief
                if ear_relief.requested(row,op["detail"]):
                    row=ear_relief.register(before[t:b,l:r],row,box,adaptive=edit["cartilage_sections"]==2)
                    row["shoulder_fit"]=edit["cartilage_sections"]==2
            tone,cues=_cartilage(row,x,y,op["detail"],out[t:b,l:r],mode=="residual")
            for name,crest,_ in list(cues):
                if name.startswith("对耳轮"):
                    flank=_flanks(crest,int("上脚" in name),max(2,round(.014*row["h"])))
                    cues.append((name+"横向隆起",crest,flank))
        else:
            tone,cues=_ear(row,x,y,op["detail"])
        supports.append((box,w,tone,cues,view,op,row))
    for i,part,box,w in windows:
        if part not in ("颧颊","下颌角") or not edit.get("angular_planes"):
            continue
        if i==2 and not edit.get("section_fit"):
            continue
        view=marks.VIEWS[i]
        op=_operation(edit,part,view)
        if not op or not _plane_requested(op["detail"],directional=bool(edit.get("section_fit"))):
            continue
        l,t,r,b=box
        y,x=np.mgrid[t:b,l:r]
        if i==0 and (arch_ref:=edit.get("arch_reference")):
            # Stop the cheek field below the measured lower lid. A soft
            # shoulder removes any discontinuity at the edge of the lock.
            h=arch_ref["head"]
            for side in (-1,1):
                points=sorted((sx,sy) for sx,_,sy in arch_ref["samples"]
                              if side*(sx-ref["center"])>0)
                cols,edge=np.array(points).T
                lower=np.interp(x,cols,edge)
                outside=np.maximum(cols[0]-x,x-cols[-1])
                support=_ease((.055*h-outside)/(.037*h))
                w=w*(1-support*(1-_ease((y-lower-.018*h)/(.033*h))))
        if plan:=edit.get("section_fit"):
            import facial_planes
            if plan["sha256"]!=edit["sha256"]:
                raise SheetIssue("颧颌转面与返修底稿不符")
            if result:=facial_planes.repair(out[t:b,l:r],ref,box,w*(1-pin[t:b,l:r]),op,i,plan):
                metrics.append(result)
            continue
        tone,cues=_planes(part,i,x,y,ref)
        if edit.get("facial_planes"):
            # Keep horizontal width and the chin projection fixed. Shape the
            # high cheek plane and ramus using the normals of a rounded wedge.
            u=(x-ref["cuts"][i])/ref["head"]
            v=(y-ref["tops"][i])/ref["head"]
            side=np.abs(u) if i==0 else -u
            if part=="颧颊":
                width=.077 if i==0 else .096
                lateral=(side-(.222 if i==0 else -.047))/width
                elevation=(v-.70+.023*lateral)/.067
                crest=np.sqrt(elevation**2+.13)
                normal=-elevation/crest
                falloff=np.exp(-.74*lateral*lateral-.8*elevation*elevation)
                tone+=falloff*(10*normal+4*np.tanh(lateral*1.8))
            else:
                lateral=(side-(.202 if i==0 else .045))/.064
                edge=(v-.834+.041*lateral)/.045
                tone+=8*np.exp(-.68*lateral**2-.73*edge**2)*(-edge/np.sqrt(edge**2+.12))
            tone=np.clip(tone,-16,16)
        # Exclude the far cheek where the nose occludes the plane.
        if i==1 and (l+r)/2>ref["cuts"][i]+.24*ref["head"]:
            continue
        supports.append((box,w,tone,cues,view,op,None))
    checks=[]
    forks=[]
    for box,w,tone,cues,view,op,ear in supports:
        if not cues:
            continue
        l,t,r,b=box
        weight=w*(1-pin[t:b,l:r])
        patch=out[t:b,l:r]
        gray=patch.astype(float).mean(axis=2)
        # A shifted donor can fill the fossa. Retain its existing relief
        # locally before adding the requested branch, never paint over the rim.
        if op["part"]=="耳廓":
            prior=before[t:b,l:r]
            retain=np.zeros_like(w)
            # Register relief against the original concha. Large shifted
            # shadow edges in a second drawing otherwise create a double rim.
            retain=np.maximum(retain,_ease((abs(prior-gray)-9)/22))
            for feature,bright,dark in cues:
                previous=_contrast(prior,weight,bright,dark)
                current=_contrast(gray,weight,bright,dark)
                loss=previous-current
                if edit.get("cartilage_fit")==2 and feature=="耳屏" and previous>=15:
                    # Do not amplify a contact that is already as pronounced
                    # as the target. Restore the registered donor locally.
                    loss=abs(current-15)-abs(previous-15)
                retain=np.maximum(retain,_ease(loss/6)*_ease((bright+dark)*4))
            mix=(retain*w*.85)[...,None]
            patch[:]=np.rint(patch*(1-mix)+base[t:b,l:r]*mix).astype("uint8")
            # Attenuate narrow fan-shaped donor creases inside the fork only.
            branches=[bright+dark for name,bright,dark in cues if name.startswith("对耳轮")]
            if branches:
                field=_ease(np.maximum.reduce(branches)*2.5)*w*op["amount"]
                # The fitted ear lives in the current camera's landmark
                # frame. The jaw registration may use a different head height.
                scale=ear["h"] if "concha_offset" in ear else ref["head"]
                low=np.asarray(Image.fromarray(patch).filter(ImageFilter.GaussianBlur(max(1.,scale*.005))),float)
                patch[:]=np.rint(patch+field[...,None]*np.clip(low-patch,-8,8)).clip(0,255).astype("uint8")
            gray=patch.astype(float).mean(axis=2)
        need=[]
        for name,bright,dark in cues:
            delta=_contrast(gray,weight,bright,dark)
            target=_ear_target(name)
            if edit.get("facial_planes") and op["part"] in ("颧颊","下颌角"):
                target=19
            need.append(np.clip((target-delta)/12,0,1))
            checks.append((view,name,box,weight,bright,dark))
        gain=op["amount"]*max(need)
        if op["part"]=="耳廓" and edit.get("reconstruction"):
            # Fit both branches together. A strong lower ridge alone cannot
            # justify flattening the upper one or filling the conchal notch.
            prior=before[t:b,l:r]
            baseline=[_contrast(prior,weight,p,q) for _,p,q in cues]
            best=None
            for factor in sorted({float(gain),.25*op["amount"],.6*op["amount"],op["amount"]}):
                trial=np.clip(gray+w*factor*tone,0,255)
                values=[_contrast(trial,weight,p,q) for _,p,q in cues]
                penalty=0
                for (name,_,_),a,v in zip(cues,baseline,values):
                    if name.endswith("横向隆起"):
                        penalty+=3*(max(0,min(14.,max(a,9.))-v)**2+max(0,v-max(a,17.))**2)
                    else:
                        penalty+=max(0,min(28.,max(a,18.))-v)**2+1.5*max(0,v-max(a,31.))**2
                score=penalty+.03*factor**2
                if best is None or score<best[0]:
                    best=(score,factor)
            gain=best[1]
        correction=gain*tone
        if op["part"]=="耳廓" and edit.get("cartilage_fit")==2:
            correction=_cartilage_fit(gray,weight,w,tone,cues,op["amount"],gain)
            if edit.get("contour_only") or ear.get("ear_track"):
                correction=_notch_return(correction,weight,w,cues,op["amount"])
                if (any(name=="对耳轮下脚" for name,_,_ in cues)
                        and re.search("耳甲",op["detail"]) and not re.search("保留耳甲|不改耳甲|锁定耳甲",op["detail"])):
                    correction=_conchal_lip(ear,box,gray,correction,op["amount"])
            fork=(ear,box) if "concha_offset" in ear else None
            if fork:
                forks.append(fork)
            if edit.get("initial_contact") or fork:
                correction=_balance_contact(base[t:b,l:r],patch,prior,correction,cues,
                                            w,pin[t:b,l:r],op["amount"],fork=fork)
        if op["part"] in ("颧颊","下颌角"):
            # Suppress alternating quantization on nearly flat clay only.
            smooth=np.asarray(Image.fromarray(patch).convert("L").filter(ImageFilter.GaussianBlur(1)),float)
            dy,dx=np.gradient(smooth)
            correction+=np.clip(smooth-gray,-2,2)*_ease(1-np.hypot(dx,dy)/3)
        if ear and ear.get("relief_step"):
            patch[:]=_ear_rgb(base[t:b,l:r],patch,w,correction,ear["relief_step"])
        else:
            patch[:]=np.rint(patch+(w*correction)[...,None]).clip(0,255).astype("uint8")
    for k in range(3):
        out[:,:,k]=np.rint(out[:,:,k]*(1-pin)+base[:,:,k]*pin).astype(np.uint8)
    after=_gray(out)
    for row,box in forks:
        l,t,r,b=box
        planned=edit.get("ear_preview") if edit["cartilage_sections"]==2 else None
        try:
            result=ear_relief.record(row,box,before[t:b,l:r],after[t:b,l:r])
            if planned and not ear_relief.preserves_preview(planned,[result],row["view"]):
                raise SheetIssue(row["view"]+"分叉形态未保住预检结果")
        except SheetIssue:
            if not planned:
                raise
            expected,recovered=ear_relief.recover_preview(base,out,ref,edit,windows,pin,row,box)
            after=_gray(out)
            result=ear_relief.record(row,box,before[t:b,l:r],after[t:b,l:r])
            if result!=expected:
                raise SheetIssue(row["view"]+"恢复后分叉与原位预检不符")
            metrics.extend([result,*recovered])
            metrics.append(dict(view=row["view"],feature="耳内曲面恢复",unit="方法",
                                before="合成稿",after="原位预检"))
            continue
        metrics.append(result)
        if check:=row.get("shoulder_check"):
            metrics.append(check)
        if "relief_step" in row:
            metrics.append(dict(view=row["view"],feature="分叉连续性保护",unit="截面",
                                before=result["before"],after=result["after"],
                                proposed=row["full_sections"],step=row["relief_step"]))
    for label,row,frame,i in eye_rows:
        final=marks._eye(after,frame,i,row["side"])
        if row.get("orbit",{}).get("closure"):
            quality=junction_quality(row,before,after,frame)
            if row["orbit"].get("canthus_fit") or row["orbit"].get("retained_canthus"):
                import canthus_fit
                proof=canthus_fit.verify(after,row,quality)
                for n,name in enumerate(("上睑","下睑")):
                    if proof["prior"][n] is not None:
                        metrics.append(_record(label,name+"转角衔接误差","px",proof["prior"][n],proof["measured"][n]))
                    if "trough" in proof["reference"]:
                        metrics.append(_record(label,name+"原位最大明暗偏差","灰阶",
                                               proof["prior"][n+2],proof["measured"][n+2]))
            if "unsupported" in quality:
                metrics.append(_record(label,"下睑切线外暗带","灰阶",*quality["unsupported"]))
            if "detached" in quality:
                metrics.append(_record(label,"侧面睑外独立暗沟","灰阶",*quality["detached"]))
            if "crest" in quality:
                metrics.append(_record(label,"上睑外侧亮边覆盖","px",*quality["crest"]))
                metrics.append(_record(label,"双缘间暗谷","灰阶",*quality["valley"]))
        metrics.append(_record(label,"上睑尖端至交会点","px",
                               math.dist(row["tip"],row["meeting"]),math.dist(final["tip"],final["meeting"])))
        if "track" in row:
            track=row["track"]
            arc=marks.lower_arc(after,track["origin"],row["side"],row["h"])
            root=track["root"]
            movement=max(abs(arc["offset"]-root["offset"]+v*row["h"]*(arc["slope"]-root["slope"])) for v in (.025,.068))
            if movement>.012*row["h"]:
                raise SheetIssue(label+"下睑弧线超出原稿限制")
            metrics.append(_record(label,"下睑相对首稿偏移","px",track["drift"],movement))
            metrics.append(_record(label,"固定外眦区域暗缝与折痕","灰阶",_spur(before,row),_spur(after,row)))
            if row.get("orbit",{}).get("inner"):
                metrics.append(_record(label,"下睑外侧独立短钩","灰阶",
                                       orbit_patch.hook(before,row),orbit_patch.hook(after,row)))
        metrics.append(_record(label,"睑缘反差","灰阶",row["contrast"],final["contrast"]))
        metrics.append(_record(label,"悬挑暗缝反差","灰阶",_wing(row,before),_wing(row,after)))
        metrics.append(_record(label,"交会点外侧暗缝反差","灰阶",_seam(row,before),_seam(row,after)))
    for view,name,(l,t,r,b),weight,bright,dark in checks:
        vals=[_contrast(pic[t:b,l:r],weight,bright,dark) for pic in (before,after)]
        metrics.append(_record(view,name,"灰阶",*vals))
    return metrics
