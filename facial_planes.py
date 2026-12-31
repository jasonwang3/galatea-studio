"""Registered clay landmarks and shared cheek / ramus section measurements.

Distances are fractions of the crown-to-chin span of the measured camera.
These are image-space observations, never age estimates or approval criteria.
"""
import numpy as np
from PIL import ImageFilter

from proportion import silhouette
from recognition import SheetIssue

VIEWS=("正面","斜侧","正侧")


def _dip(series,first,last,span,minimum):
    """A valley supported on *both* sides, with a sub-row quadratic centre."""
    lo,hi=round(first),round(last)
    if lo<span or hi+span>=len(series) or hi-lo<2:
        raise SheetIssue("鼻底搜索范围超出两侧支撑")
    k=lo+int(np.argmin(series[lo:hi+1]))
    if k in (lo,hi) or min(series[k-span],series[k+span])-series[k]<minimum:
        raise SheetIssue("鼻底与鼻尖或唇峰未分开")
    left,centre,right=series[k-1:k+2]
    curve=left+right-2*centre
    if curve<=0:
        raise SheetIssue("鼻底阴影缺少独立谷底")
    return k+float(np.clip((left-right)*.5/curve,-.5,.5))


def lower_face(im,frame,mask=None):
    """Separate the existing stomion lock from the full subnasale-to-menton span.

    Localise the columella shadow on the front. Require bilateral alar support
    plus the return of the nose into the upper lip in the profile silhouette.
    Use each estimate separately. A profile sample cannot move a frontal mark.
    """
    h=frame["head"]
    n=frame["profile_height"]
    x=round(frame["center"])
    top,_,side=frame["tops"]
    mouth=(frame["mouth"]-top)/h
    if min(h,n)<105 or not .79<mouth<.90:
        raise SheetIssue("鼻唇间距缺少可靠的唇缝参照")
    gray=np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(max(.5,.0028*h))),float)
    if (x-.05*h<0 or x+.05*h>=im.width or min(top,side)<0 or top+h>im.height
            or side+n>im.height or frame["side"]<0 or frame["side"]>=im.width):
        raise SheetIssue("鼻底定位越界")
    start=max(.69,mouth-.113)*h
    end=(mouth-.028)*h
    span=max(2,round(.022*h))
    def line(a,b):
        return gray[top:top+round(h),round(x+a*h):round(x+b*h)].mean(axis=1)
    low=_dip(line(-.012,.012),start,end,span,7.)
    alae=[_dip(line(a,b),start-.012*h,end,span,3.) for a,b in ((-.036,-.014),(.014,.036))]
    if abs(alae[0]-alae[1])>max(2,.015*h) or not -.009*h<=low-np.mean(alae)<=.032*h:
        raise SheetIssue("正面鼻翼与鼻小柱高度不一致")
    # Locate the first persistent recovery after the tip, not the next
    # (labial) minimum. Give rasterised small faces a one-pixel dead band.
    mask=np.asarray(silhouette(im,im.width)[0] if mask is None else mask)
    band=mask[side:side+n,frame["side"]:]
    if not np.all(band[round(.65*n):round(.89*n)].any(axis=1)):
        raise SheetIssue("正侧鼻唇轮廓缺行")
    edge=im.width-1-np.argmax(band[:,::-1],axis=1)
    radius=max(1,round(.005*n))
    kernel=np.arange(1,radius+2,dtype=float)
    kernel=np.r_[kernel,kernel[-2::-1]]
    curve=np.convolve(edge,kernel/kernel.sum(),"same")
    rows=np.arange(round((low/h-.035)*n),round(min(mouth-.009,low/h+.047)*n))
    k=max(1,round(.009*n))
    if len(rows)<3 or rows[0]<k or rows[-1]+k>=len(curve):
        raise SheetIssue("正侧鼻底与唇峰无法分开")
    drop=curve[rows-k]-curve[rows+k]
    peak=int(rows[np.argmax(drop)])
    if peak<=round(.65*n):
        raise SheetIssue("正侧鼻尖缺少独立前段")
    tip=round(.65*n)+int(np.argmax(curve[round(.65*n):peak]))
    after=rows[rows>peak]
    # A real concave return must ease after the steeper underside. A
    # monotone ramp ending at the lip is not a confirmatory landmark.
    slope=(curve[after-k]-curve[after+k])/(2*k)
    valley=after[(slope<=.22)&(slope>=-.55)]
    if (drop.max()<max(.85,.009*n) or not len(valley)
            or curve[tip]-curve[valley[0]]<.017*n):
        raise SheetIssue("正侧鼻尖下方没有可复测的转折")
    root=int(valley[0])
    if abs(root/n-low/h)>.036+1/n or not .012<(root-tip)/n<.115:
        raise SheetIssue("正面鼻底与正侧转折不对应")
    return dict(front=round(1-low/h,5),profile=round(1-root/n,5),
                lip=frame["lower"],philtrum=round(mouth-low/h,5),
                alae=[round(a/h,5) for a in alae],tip=round(tip/n,5),
                base_row=round(top+low,3),return_row=side+root)


def _smooth(t):
    x=np.clip(t,0.,1.)
    return x*x*(3-2*x)


def _axes(view,side):
    c,s=((1.,0.),(.7660444431,.6427876097),(0.,1.))[view]
    return -side*c,s


# (lateral, sagittal, height), orientation and spreads of the two rounded
# wedges. The same pair of sections is projected into all four visible patches.
_SECTIONS={
    "颧颊":(.211,.211,.703,.58,.81,.082,.047,.008),
    "下颌角":(.196,.143,.835,.84,.54,.065,.043,.006),
}


def _patch(part,i,side):
    lateral,depth,height,nx,nz,width,span,strength=_SECTIONS[part]
    c,s=_axes(i,side)
    return (c*lateral+s*depth,height,c*nx+s*nz,abs(c)*nz+s*nx,width,span,strength)


def _samples(part,i,side):
    cx,cy,_,_,w,h,_=_patch(part,i,side)
    slope=.19 if part=="颧颊" else .46
    du=np.array([-.43,0,.43])*w
    x=cx+side*du[None,:]
    y=cy+du[None,:]*slope+np.array([-.59,.49,1.13])[:,None]*h
    return x,y


def _probe(gray,x,y):
    # Bilinear means on the registered low-pass response, no integer sampling
    # jump between a 140-pixel head and a 600-pixel head.
    l,t=np.floor(x).astype(int),np.floor(y).astype(int)
    if l.min()<0 or t.min()<0 or l.max()+1>=gray.shape[1] or t.max()+1>=gray.shape[0]:
        raise SheetIssue("颧颌测点越界")
    dx,dy=x-l,y-t
    value=(1-dy)*((1-dx)*gray[t,l]+dx*gray[t,l+1])+dy*((1-dx)*gray[t+1,l]+dx*gray[t+1,l+1])
    return value


def signatures(im,frame):
    """Local light differences cancel exposure offset. Keep each side separate."""
    h=frame["head"]
    gray=np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(max(.65,.009*h))),float)
    result={}
    for i,(cx,top) in enumerate(zip(frame["cuts"],frame["tops"],strict=True)):
        for side in ((1,-1) if i==0 else (1,)):
            field={}
            for part in _SECTIONS:
                x,y=_samples(part,i,side)
                z=_probe(gray,cx+x*h,top+y*h)
                # Reject a clipped rim, deep seam or background wall.
                if z.min()<95 or z.max()>252 or np.max(abs(np.diff(z,axis=0)))>48:
                    continue
                field[part]=np.round(z[0]-z[1],3).tolist()
            result[_key(i,side)]=field
    return result


def _key(i,side):
    return VIEWS[i]+(("左" if side==1 else "右") if i==0 else "")


def response(x,y,view,side,part):
    """Offset and diffuse light from the projected section's surface normals."""
    cx,cy,across,normal,w,h,scale=_patch(part,view,side)
    u=(x-cx)*side/w
    slope=.19 if part=="颧颊" else .46
    v=(y-cy-u*w*slope)/h
    crest=np.exp(-.66*u*u)
    # Rounded, nonzero radius at the crest. The two tails meet the existing
    # face tangentially. No line or contact shadow is added along the ridge.
    leg=np.sqrt(v*v+.22)
    bell=np.exp(-.38*v*v-.57*(leg-np.sqrt(.22)))
    surface=scale*crest*bell
    dv=surface*(-.76*v-.57*v/leg)/h
    dx=side*(-1.32*u*surface/w-slope*dv)
    gy,gx=dv*normal,dx*normal
    light=((.71+.69*gy+.15*gx)/np.sqrt(1+gx*gx+gy*gy)-.71)*78.
    return across*surface,light


def solve(reference,current,part):
    """One constrained least-squares volume from independent matching views.

    No age prior, fixed desired luminance or last round's coefficient enters
    the target. Two cameras must support a deficit. No camera with a contrary
    signed residual may be used as positive evidence.
    """
    rows=[]
    for i in range(3):
        for sign in ((1,-1) if i==0 else (1,)):
            key=_key(i,sign)
            a=reference.get(key,{}).get(part)
            b=current.get(key,{}).get(part)
            if not a or not b:
                continue
            residual=np.subtract(a,b)
            if residual.shape!=(3,) or not np.isfinite(residual).all():
                raise SheetIssue("颧颌方向样本无效")
            u,v=_samples(part,i,sign)
            _,light=response(u,v,i,sign,part)
            jacobian=light[0]-light[1]
            rows.append((i,key,residual,jacobian))
    active=[r for r in rows if np.median(r[2])>1.5 and np.max(abs(r[2]))<19]
    fronts={r[1] for r in active if r[0]==0}
    if len(fronts)==1:
        active=[r for r in active if r[0]!=0]
    if len({r[0] for r in active})<2:
        return
    # Bound each camera's gain by its own projected residual before coupling.
    # No brightening of one view can pay for degradation of another.
    gains=[np.dot(d,j)/(np.dot(j,j)+1) for i,key,d,j in active]
    strength=min(.96,1.25*min(gains),float(np.median(gains)))
    if strength<.095:
        return
    return dict(amount=round(float(strength),5),sites=[key for _,key,_,_ in active])


def authorized(spec):
    traits=spec.get("traits") or {}
    return ((spec.get("age") or 0)>=25 and traits.get("bone")=="angular"
            and traits.get("face_shape")=="defined")


def observations(im,frame,mask=None):
    result=dict(version=1)
    try:
        result["lower"]=lower_face(im,frame,mask)
    except SheetIssue as exc:
        result["missing_lower"]=str(exc)
    try:
        result["sections"]=signatures(im,frame)
    except SheetIssue as exc:
        result["missing_sections"]=str(exc)
    return result


def _support(im,frame,i,side,gray,lower):
    import sheet_landmarks
    h=frame["head"]
    cx,top=frame["cuts"][i],frame["tops"][i]
    camera=(cx,top,h)
    eye=sheet_landmarks._eye(gray,camera,i,side)
    ear=sheet_landmarks._ear(gray,camera,i,side)
    ex,ey=eye["meeting"]
    ax,ay=ear["tragus"]
    if (ex-ax)*side<.031*h or not .43<(ey-top)/h<.66:
        raise SheetIssue(VIEWS[i]+"未定位到独立的眶外缘与耳屏")
    start,stop=((-.319,-.096),(-.174,.139),(.021,.312))[i]
    l,r=sorted((round(cx+side*start*h),round(cx+side*stop*h)))
    t,b=round(top+.622*h),round(top+.919*h)
    if min(l,t)<2 or r>=im.width-2 or b>=im.height-2:
        raise SheetIssue("颧颌配准超出画幅")
    y,x=np.mgrid[t:b,l:r]
    gate=_smooth(np.minimum(y-t,b-1-y)/(.046*h))*_smooth(np.minimum(x-l,r-1-x)/(.055*h))
    gate*=_smooth((y-top-lower*h)/(.035*h))
    gate*=_smooth(((x-ax)*side-.050*h)/(.043*h))
    # The low-frequency solve may never resample a boundary, an ear crease,
    # the lower lid or a mouth corner. Taper before the protected pixels.
    from PIL import Image
    gy,gx=np.gradient(gray[t:b,l:r])
    edges=Image.fromarray(np.uint8(np.hypot(gx,gy)>2.6)*255)
    wide=2*max(2,round(.012*h))+1
    edges=edges.filter(ImageFilter.MaxFilter(wide)).filter(ImageFilter.GaussianBlur(.012*h))
    gate*=_smooth(1-np.asarray(edges)/140)
    return (l,t,r,b),gate,(x-cx)/h,(y-top)/h,dict(eye=[ex,ey],ear=[ax,ay])


def project(patch,x,y,gate,h,i,side,parts,*,light_scales=None):
    """Exchange only the projected thickness and local normals of the wedges."""
    dx=np.zeros_like(x,dtype=float)
    light=np.zeros_like(dx)
    for part,amount in parts.items():
        off,shade=response(x,y,i,side,part)
        dx+=amount*off*h
        light+=amount*shade*(light_scales or {}).get(part,1.)
    dx*=gate
    gradient=max(float(abs(np.diff(dx,axis=a)).max()) for a in (0,1))
    if gradient>.29 or np.max(abs(dx))>.009*h:
        raise SheetIssue(VIEWS[i]+"颧颌投影拉伸超限")
    cols=np.arange(patch.shape[1])[None,:]-dx
    if np.min(cols)<0 or np.max(cols)>patch.shape[1]-1:
        raise SheetIssue("颧颌投影缺少局部像素")
    rows=np.arange(patch.shape[0])[:,None]
    a=np.floor(cols).astype(int)
    blend=(cols-a)[...,None]
    shifted=patch[rows,a]*(1-blend)+patch[rows,np.minimum(a+1,patch.shape[1]-1)]*blend
    result=np.rint(shifted+np.clip(light,-11.,11.)[...,None]*gate[...,None]).clip(0,255).astype('uint8')
    if not np.array_equal(result[gate==0],patch[gate==0]):
        raise SheetIssue("颧颌配准改变锁定区")
    return result,dict(displacement=round(float(abs(dx).max()),4),gradient=round(gradient,4))


def _response_limit(target,before,after,part,sites):
    """Keep shared geometric offsets, constrain the overshooting view's light.

    A signed residual e and measured change d imply |e - gain*d| <= |e|
    up to sampling precision. Reserve the full rounding allowance for the
    final measurement. A weak or wrong-direction response cannot be solved
    by the same rule. Treat the two frontal halves as one camera.
    """
    scales = {}
    controls = []
    for key in sites:
        if part not in after.get(key,{}):
            return
        e = np.subtract(target[key][part],before[key][part])
        d = np.subtract(after[key][part],before[key][part])
        if not np.isfinite([e,d]).all() or not np.any(abs(d)>.1):
            return
        new = abs(e-d)
        if not np.any(new>abs(e)+1.) and abs(e).mean()-new.mean()>=.3:
            continue
        mask = (new>abs(e)+1.) & (abs(d)>.1)
        if not mask.any():
            return
        for j in np.flatnonzero(mask):
            value = float((abs(e[j])+np.sign(d[j])*e[j])/abs(d[j]))
            if not .10<=value<1:
                return
            view=key[:2]
            scales[view]=min(scales.get(view,1.),round(value,6))
            controls.append(dict(site=key,station=int(j),initial=round(float(e[j]),4),
                                 response=round(float(d[j]),4),limit=round(value,6)))
    if scales:
        return dict(scales=scales,bounds=controls)


def fit(im,frame,reference,*,feedback=False):
    """Fit from the source once. Re-plan only controls with measured overshoot."""
    import clay_study
    from PIL import Image
    target=reference.get("sections",{})
    before=signatures(im,frame)
    solves={p:fit for p in _SECTIONS if (fit:=solve(target,before,p))}
    if not solves:
        raise SheetIssue("没有两个视角同时支持的颧颌转面偏差")
    pts=[]
    if frame["head"]<320 or not clay_study.aperture(im,frame,samples=pts) or not pts:
        raise SheetIssue("缺少双侧睑缘参照")
    h=frame["head"]
    lower=max(.644,(max(pt[2] for pt in pts)-frame["tops"][0])/h+.017)
    gray=np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)
    revision = {}
    result = _candidate(im,frame,solves,gray,lower,target,before,isolate=feedback)
    if feedback and result[-1]:
        updated = {part:dict(amount=mode["amount"],sites=mode["sites"]) for part,mode in solves.items()}
        for part in sorted(result[-1] & set(updated)):
            mode=updated[part]
            limit=_response_limit(target,before,result[3],part,mode["sites"])
            if limit:
                revision[part]=dict(**limit,geometry=mode["amount"])
                mode["light_scales"]=limit["scales"]
        if revision:
            # Compute again on untouched source pixels. Never stack displacements,
            # accept a prediction as proof or trade away a valid cheek for a jaw.
            try:
                retry=_candidate(im,frame,updated,gray,lower,target,before,isolate=True)
            except SheetIssue as exc:
                revision["held"]=str(exc)
            else:
                if not retry[-1]:
                    result,solves=retry,updated
                else:
                    revision["held"]=retry[-2]
    out,views,candidate,after,rejected,_=result
    if rejected:
        # A camera is indivisible (including both halves of a frontal view).
        # If an overlapping mode loses its independent support, withdraw all
        # cameras containing that mode, without refitting a rejected proposal.
        while True:
            old=len(rejected)
            for mode in solves.values():
                kept={k[:2] for k in mode["sites"]}-rejected.keys()
                if len(kept)==1:
                    rejected[kept.pop()]="交叉验证剩余视角不足"
            if old==len(rejected):
                break
        for row in views:
            if row["view"] in rejected:
                l,t,r,b=row["box"]
                out[t:b,l:r]=np.asarray(im)[t:b,l:r]
        views=[row for row in views if row["view"] not in rejected]
        if not views:
            raise SheetIssue("、".join(k+v for k,v in rejected.items()))
        candidate=Image.fromarray(out)
        after=signatures(candidate,frame)
        for mode in solves.values():
            mode["sites"]=[k for k in mode["sites"] if k[:2] not in rejected]
            mode["errors"]={k:v for k,v in mode["errors"].items() if k in mode["sites"]}
        solves={k:mode for k,mode in solves.items() if mode["sites"]}
    evidence=dict(views=views,modes=solves,before=before,after=after,withdrawn=rejected)
    if revision:
        evidence["feedback"]=revision
    return candidate,evidence


def plane_boundary(y,part):
    # Both section profiles are in fractions of the same visible head height.
    # Use a smooth transition across the cheek edge and upper ramus.
    return _smooth(((.766-y) if part=="颧颊" else (y-.791))/.040)


def _candidate(im,frame,solves,gray,lower,target,before,*,isolate=False):
    from PIL import Image
    h=frame["head"]
    out=np.asarray(im).copy()
    views=[]
    for i in range(3):
        for side in ((1,-1) if not i else (1,)):
            key=_key(i,side)
            parts={p:s["amount"] for p,s in solves.items() if key in s["sites"]}
            if not parts:
                continue
            box,gate,x,y,marks=_support(im,frame,i,side,gray,lower)
            if isolate and len(parts)==1:
                # Soft tissue is shared, but the neighbouring plane is not
                # necessarily authorised. End the displacement and normal
                # change before that territory, including antialiasing support.
                gate=gate*plane_boundary(y,next(iter(parts)))
            l,t,r,b=box
            original=out[t:b,l:r]
            scales={p:solves[p].get("light_scales",{}).get(VIEWS[i],1.) for p in parts}
            patch,change=project(original,x,y,gate,h,i,side,parts,light_scales=scales)
            count=int((patch!=original).any(axis=2).sum())
            if count<.001*h*h:
                raise SheetIssue(key+"颧颌局部支撑不足")
            original[:]=patch
            views.append(dict(view=VIEWS[i],side=side,box=list(box),pixels=count,**change,**marks))
    candidate=Image.fromarray(out)
    after=signatures(candidate,frame)
    rejected={}
    failed=set()
    if isolate:
        for key,values in before.items():
            for part,v in values.items():
                if key not in solves.get(part,{}).get("sites",[]) and v!=after.get(key,{}).get(part):
                    failed.add("邻区")
                    rejected[key[:2]]="转面牵动未授权的"+part
    for part,mode in solves.items():
        errors=mode["errors"]={}
        for key in mode["sites"]:
            if part not in after.get(key,{}):
                failed.add(part)
                rejected[key[:2]]=part+"缺少配准后复测"
                continue
            a,b=(np.abs(np.subtract(target[key][part],sheet[key][part])) for sheet in (before,after))
            if a.mean()-b.mean()<.3 or (b>a+1.).any():
                failed.add(part)
                rejected[key[:2]]=part+"转面没有向本人白模收敛"
            else:
                errors[key]=[round(float(e.mean()),4) for e in (a,b)]
    return out,views,candidate,after,rejected,failed


def artist_note(anatomy,spec):
    result=""
    if lower:=anatomy.get("lower"):
        result+=(f'本人正面鼻小柱下缘到颏底约占头高{lower["front"]:.1%}，'
                 f'其中唇缝到颏底约占{lower["lip"]:.1%}。正侧鼻底转入上唇处到颏底约占侧面头高{lower["profile"]:.1%}。'
                 '按各自视角核对，分开鼻底与唇缝，保留本人比例。')
    if authorized(spec):
        result+=('从斜侧与正侧确定颧弓向耳前的后退深度，再转到正面核对。'
                 '颊面在颧骨下方转向颌体，耳前下颌支保留厚度和方向变化。'
                 '不扩大整体颌宽，不用暗沟、亮斑或压低眼位制造成熟感。')
    return result


def review_note(body,head):
    note="唇缝到颏底只是下脸的一段，不能代替鼻底到颏底。"
    if body.get("lower") and head.get("lower"):
        def describe(row):
            return f'正面鼻底至颏底{row["front"]:.1%}、唇缝至颏底{row["lip"]:.1%}、正侧鼻底至颏底{row["profile"]:.1%}'
        note+=f'实测各占相应头高的比例，全身白模{describe(body["lower"])}，头稿{describe(head["lower"])}。'
    else:
        note+="鼻底定位不能交叉确认，保留缺测，禁止依照唇缝位置推测。"
    return note+"独立核对正面、斜侧和正侧的颧峰与下颌支体积。明暗差加大不能作为骨相改善的依据。"


def local_plan(job,edit,source,frame):
    """Bind a revision to the two authenticated sheets and the original lock."""
    import cranial_fit
    if job.get("plane_registration")!=1 or edit.get("surface_lock"):
        return
    ref=job["body_clay"]
    if cranial_fit.snapshot(job,cranial_fit.source(job),ref["sha256"])!=ref:
        raise SheetIssue("颧颌返修与全身白模不匹配")
    if not ref.get("anatomy"):
        # A legacy or unmeasurable body has no new targets to apply.
        return
    anchor=edit["geometry_lock"]["sha256"]
    row=next((e for e in job["events"] if e["hash"]==anchor),None)
    proof=(row or {}).get("shape_comparison") or {}
    if proof.get("unavailable") and not proof.get("anatomy"):
        return
    if (proof.get("clay")!=ref["sha256"] or proof.get("identity")!=job["body_identity"]
            or proof.get("candidate")!=anchor or len(proof.get("anatomy",[]))!=2
            or proof["anatomy"][0]!=ref["anatomy"]):
        raise SheetIssue("颧颌返修缺少同一头稿的几何依据")
    reference,first=proof["anatomy"]
    if reference.get("lower") and first.get("lower"):
        # The first verified front and profile remain independent anchors.
        # Never turn each revision's tolerance into cumulative movement.
        edit["subnasal_lock"]=dict(anchor=anchor,lower=first["lower"])
        check_lower(edit,lower_face(source,frame))
    if (not authorized(job["spec"]) or not reference.get("sections")
            or not any(o["part"] in _SECTIONS for o in edit["operations"])):
        return
    current=signatures(source,frame)
    responses={}
    for part in _SECTIONS:
        solution=solve(reference["sections"],current,part)
        if solution:
            responses[part]=solution
    edit["section_fit"]=dict(sha256=edit["sha256"],source=ref["sha256"],
                             modes=responses,reference=reference["sections"],before=current)


def check_lower(edit,current):
    lock=edit["subnasal_lock"]
    if lock["anchor"]!=edit["geometry_lock"]["sha256"]:
        raise SheetIssue("鼻底锁与原稿不一致")
    old=lock["lower"]
    for key in ("base_row","return_row"):
        if abs(old[key]-current[key])>1.:
            raise SheetIssue("鼻底位置偏离首稿超过一个像素")
    return dict(before=old,after=current)


def repair(patch,frame,box,weights,op,i,plan):
    """Model the registered turn without repeatedly adding a light/dark pair.

    The tangential warp redistributes slope while preserving the local range.
    Only a remaining, independently measured deficit can add normal relief.
    """
    part=op["part"]
    l,t,r,b=box
    h=frame["head"]
    cx=frame["cuts"][i]
    side=1 if i or (l+r)<2*cx else -1
    key=_key(i,side)
    if (i==1 and (l+r)*.5>cx+.24*h) or not plan["before"].get(key,{}).get(part):
        return
    y,x=np.mgrid[t:b,l:r]
    u,v=(x-cx)/h,(y-frame["tops"][i])/h
    mid,centre,_,_,w,span,_=_patch(part,i,side)
    slope=.19 if part=="颧颊" else .46
    angle=(v-centre-(u-mid)*side*slope)/span
    width=(u-mid)/w
    from PIL import Image
    # Only confirmed interior pixels take part. A high-contrast lip, ear or
    # eyelid edge always stays in its original position.
    g=np.asarray(Image.fromarray(patch).convert("L").filter(ImageFilter.GaussianBlur(1.)),float)
    gy,gx=np.gradient(g)
    edge=Image.fromarray(np.uint8(np.hypot(gy,gx)>2.6)*255)
    edge=edge.filter(ImageFilter.MaxFilter(2*max(2,round(.012*h))+1)).filter(ImageFilter.GaussianBlur(.012*h))
    gate=weights*_smooth(1-np.asarray(edge)/140)
    gate*=_smooth((v-.644)/.039)*_smooth((.921-v)/.044)
    gate*=_smooth(np.minimum(y-t,b-1-y)/(.036*h))*_smooth(np.minimum(x-l,r-1-x)/(.035*h))
    if i==0:
        gate*=_smooth((abs(u)-.11)/.046)
    elif i==1:
        gate*=_smooth((.145-u)/.052)*_smooth((u+.155)/.055)
    else:
        gate*=_smooth((.325-u)/.058)*_smooth((u-.047)/.064)
    mode=plan["modes"].get(part,{})
    gain=mode["amount"] if key in mode.get("sites",[]) else 0.
    amount=op["amount"]
    original=patch.copy()
    if gain:
        dst,_=project(original,u,v,gate,h,i,side,{part:gain*amount})
    else:
        dst=original
    # Move the samples towards their adjacent planes on either side of a
    # rounded bend. A zero derivative on the axis cannot invent a dark crease.
    shift=gate*amount*.24*span*h*angle*np.exp(-.9*width**2-.95*angle**2)
    # A lock feather can narrow an otherwise smooth field. Solve its
    # maximal permissible step directly, before sampling either neighbour.
    peak=max(float(abs(np.diff(shift,axis=ax)).max()) for ax in (0,1))
    step=min(1.,.379/max(peak,1e-9))
    shift*=step
    if max(abs(np.diff(shift,axis=ax)).max() for ax in (0,1))>.38:
        raise SheetIssue(key+"颧颌转面采样过陡")
    sy=y-t+shift
    if sy.min()<0 or sy.max()>b-t-1:
        raise SheetIssue(key+"颧颌转面采样越界")
    start=np.floor(sy).astype(int)
    blend=(sy-start)[...,None]
    patch[:]=np.rint(dst[start,x-l]*(1-blend)+dst[np.minimum(start+1,b-t-1),x-l]*blend).astype('uint8')
    if not np.array_equal(original[gate==0],patch[gate==0]):
        raise SheetIssue("局部转面越过保护边界")
    return dict(view=key,feature=part+"曲面位移",unit="px",before=0.,
                after=round(float(np.max(abs(shift))),4),normal_gain=round(gain*amount,4),step=round(step,5),
                changed=int((patch!=original).any(axis=2).sum()))
