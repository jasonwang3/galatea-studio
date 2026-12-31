"""Evidence-driven editing support on registered, orthographic head clay images."""
import re
import numpy as np
from PIL import ImageFilter

from recognition import SheetIssue
from lid_intent import requested as retraction_requested

VIEWS = ("正面","斜侧","正侧")
EYE_RANGE = ((-.34,-.065),(-.127,.23),(.118,.403))
EAR_CENTER = (-.354,-.25,-.095)


def search_boxes(part,views,frames,size):
    """If no landmark is reliable, preserve the complete detector domain."""
    boxes=[]
    for view in views:
        i=VIEWS.index(view)
        cx,top,h=frames[i]
        if part=="眼睑":
            lo,hi=EYE_RANGE[i]
            start,end=.426,.72
        else:
            lo,hi=EAR_CENTER[i]-.094,EAR_CENTER[i]+.115
            start,end=.435,.755
        for sign in ((1,-1) if not i else (1,)):
            x,r=sorted((cx+sign*h*lo,cx+sign*h*hi))
            pad=max(2,round(.012*h))
            box=[max(0,round(x)-pad),max(0,round(top+h*start)-pad),
                 min(size[0],round(r)+pad+1),min(size[1],round(top+h*end)+pad+1)]
            if box[0]>=box[2] or box[1]>=box[3]:
                raise SheetIssue("无法冻结缺少定位的区域")
            boxes.append(box)
    return boxes


class WeakLandmark(SheetIssue):
    """An intact search window lacks local contrast or continuous support."""
    def __init__(self,message,**metrics):
        self.metrics=metrics
        super().__init__(message)


class LocalConflict(SheetIssue):
    """A diagnosed local failure, never a broken lock or unverified input."""
    def __init__(self,row,name,reason):
        self.part=row["part"]
        self.view=row["view"]
        self.side=row.get("side")
        self.point=name
        self.metrics=getattr(reason,"metrics",{})
        super().__init__(self.view+self.part+" · "+name+" · "+str(reason))


class LidConflict(LocalConflict):
    def __init__(self,row,name,reason):
        super().__init__(dict(row,part="眼睑"),name,reason)


def _eye(gray, frame, i, sign, *, trace=False, upper_arc=False):
    """Follow the bright-to-dark upper rim from the aperture towards its outer end."""
    cx, top, h=frame
    # x increases towards the nose in the local frame. The oblique far eye
    # may be occluded by the bridge and is not a second near-eye landmark.
    outer,inner=EYE_RANGE[i]
    xs=np.arange(round(cx+sign*h*outer),round(cx+sign*h*inner),sign)
    ys=np.arange(round(top+.426*h),round(top+.72*h))
    step=max(1,round(.004*h))
    if len(xs)<24 or min(xs)<0 or max(xs)>=gray.shape[1] or ys[0]<step or ys[-1]+step>=gray.shape[0]:
        raise SheetIssue("眼睑定位范围不完整")
    slope=gray[ys[:,None]-step,xs]-gray[ys[:,None]+step,xs]
    # Prefer the coherent lid to the broader, much softer brow ridge.
    field=slope-80*np.abs((ys[:,None]-top)/h-.55)
    field[(ys-top)/h>.612,:]=-np.inf
    n=len(xs)
    lo,hi=round(n*.28),round(n*.75)
    seed,col=np.unravel_index(field[:,lo:hi].argmax(),field[:,lo:hi].shape)
    col=int(col+lo)
    ridge=np.zeros(n,int)
    ridge[col]=seed
    radius=max(2,round(.007*h))
    for direction in (-1,1):
        j=col+direction
        while 0<=j<n:
            prev=ridge[j-direction]
            a,b=max(0,prev-radius),min(len(ys),prev+radius+1)
            ridge[j]=a+np.argmax(slope[a:b,j]-1.8*abs(np.arange(a,b)-prev))
            j+=direction
    upper=slope[ridge,np.arange(n)]
    contrast=float(np.percentile(upper[lo:hi],75))
    if contrast<12:
        raise WeakLandmark("无法分离上睑与眉弓",contrast=round(contrast,2))
    strong=upper>=max(6.,.145*contrast)
    tip=col
    while tip>0 and strong[max(0,tip-3):tip].any():
        tip-=1
    where=np.flatnonzero(strong[tip:col+1])
    if not len(where):
        raise WeakLandmark("缺少外眼角尖端")
    tip+=int(where[0])
    # The lower lid has a second dark-to-light transition. Find its first
    # persistent separation from the upper edge and extrapolate to the meeting.
    dist=np.arange(len(ys))[:,None]-ridge
    lower=np.where((dist>=.015*h)&(dist<=.117*h),-slope,-np.inf)
    floor=lower.argmax(axis=0)
    strength=lower.max(axis=0)
    separation=floor-ridge
    ok=(strength>=max(7.,.18*contrast)) & strong
    span=max(4,round(.012*h))
    junction=None
    for j in range(tip,min(round(.78*n),n-span)):
        run=slice(j,j+span)
        if ok[run].sum()<.8*span or np.median(separation[run])>.063*h:
            continue
        if np.median(abs(np.diff(floor[run])))>max(3,.007*h):
            continue
        if not np.any(ok[j+span:] & (separation[j+span:]>.028*h)):
            continue
        junction=j
        break
    if junction is None or (junction-tip)>.13*h:
        raise WeakLandmark("上下睑交会点证据不足")
    # A single thick upper edge also has a dark-to-light flank. Confirm
    # two distinct troughs enclosing a brighter opening before extrapolating
    # the lower rim back to the outer junction. Keep the initial detector
    # for stylised parallel rims with no reliable convergence slope.
    run=[]
    for j in range(junction,min(n,junction+round(.066*h))):
        if not ok[j] or separation[j]<.023*h:
            continue
        a,b=ys[ridge[j]],ys[floor[j]]
        col=gray[:,xs[j]]
        upper_y=a+int(np.argmin(col[a:a+2*step+1]))
        lower_y=b-2*step+int(np.argmin(col[b-2*step:b+1]))
        if (lower_y-upper_y<.012*h or
                max(col[upper_y:lower_y+1])-max(col[upper_y],col[lower_y])<max(3.,.065*contrast)):
            continue
        if run and j-run[-1][0]>max(2,.006*h):
            run=[]
        run.append((j,lower_y-upper_y))
        if len(run)>=max(5,round(.013*h)):
            east,gap=np.asarray(run,float).T
            slope_fit,offset=np.polyfit(east-east[0],gap,1)
            if .45<slope_fit<3.5 and np.mean(abs(gap-(offset+slope_fit*(east-east[0]))))<.005*h:
                apex=round(east[0]-offset/slope_fit)
                if junction<apex<=east[0] and apex-junction<.039*h and apex-tip<.11*h:
                    junction=apex
            break
    def point(j):
        return [int(xs[j]),int(ys[ridge[j]])]
    result=dict(tip=point(tip),meeting=point(junction),contrast=round(contrast,2))
    if upper_arc:
        # Do not let an adjacent brow operation change the detected upper
        # lid, including the intervening weak samples up to the nasal end.
        end = int(np.flatnonzero(strong)[-1])
        result["upper_arc"] = [point(k) for k in range(tip,end+1)]
    if trace:
        path=[point(k) for k in range(tip,junction+1)]
        depth=max(2,round(.010*h))
        result["rim_path"]=path
        result["shadow_path"]=[[x,y+int(np.argmin(gray[y:y+depth+1,x]))] for x,y in path]
    return result


def _ear(gray, frame, i, sign):
    """Locate the inner helix and conchal recess independently. No assumed visible fork."""
    cx,top,h=frame
    u=EAR_CENTER[i]
    x0=cx+sign*u*h
    xs=np.arange(round(x0-.094*h*sign),round(x0+.115*h*sign),sign)
    ys=np.arange(round(top+.435*h),round(top+.755*h))
    step=max(2,round(.012*h))
    if min(xs)<0 or max(xs)>=gray.shape[1] or ys[0]<step or ys[-1]+step>=gray.shape[0]:
        raise SheetIssue("耳部定位范围不完整")
    x=(xs-x0)*sign/h
    y=(ys[:,None]-top)/h
    roi=gray[ys[:,None],xs]
    shadow=gray[ys[:,None]-step,xs]-gray[ys[:,None]+step,xs]
    # The upper rim shadow and the notch by the tragus have distinct support.
    def peak(scores, mask, label):
        r,c=np.unravel_index(np.argmax(np.where(mask,scores,-np.inf)),scores.shape)
        if not mask[r,c] or scores[r,c]<12:
            raise WeakLandmark(label+"对比不足")
        return np.array([xs[c],ys[r]],int)
    rim=peak(shadow-180*abs(y-.536)-150*abs(x-.008),
             (y>.467)&(y<.595)&(x>-.07)&(x<.071),"耳轮内缘")
    pocket=peak(np.percentile(roi,85)-roi-170*abs(x-.049)-260*abs(y-.642),
                (ys[:,None]-rim[1]>.092*h)&(y>.609)&(y<.715)&(x>.005)&(x<.108),"耳屏与耳甲")
    if not .057*h < pocket[1]-rim[1] < .20*h:
        raise SheetIssue("耳屏与耳轮内缘间距异常")
    # Locate the upper edge of the concha below the rim. The fossa is
    # the intervening surface, even if the two crura are not yet distinct.
    concha=peak(shadow-130*abs(x-.006)-170*abs(y-.596),
                (ys[:,None]-rim[1]>.03*h)&(ys[:,None]<pocket[1]-.013*h)&(abs(x)<.065),"耳甲上缘")
    fork=np.rint(.45*rim+.55*concha-[sign*.023*h,0]).astype(int)
    return dict(rim=rim.tolist(),fork=fork.tolist(),concha=concha.tolist(),tragus=pocket.tolist())


def _ear_match(first,now,point,h):
    """Match the same surface patch in the two registered head drafts."""
    x,y=point
    radius=max(5,round(.026*h))
    limit=max(2,round(.008*h))
    margin=radius+limit
    if (first.shape!=now.shape or min(x,y)<margin or x+margin>=first.shape[1]
            or y+margin>=first.shape[0]):
        raise WeakLandmark("耳部跟踪窗口不完整")
    template=first[y-radius:y+radius+1,x-radius:x+radius+1].astype(float)
    template-=template.mean()
    if template.std()<3.:
        raise WeakLandmark("首稿耳部缺少局部明暗结构")
    norm=np.linalg.norm(template)
    matches=[]
    for j in range(-limit,limit+1):
        for i in range(-limit,limit+1):
            sample=now[y+j-radius:y+j+radius+1,x+i-radius:x+i+radius+1]
            delta=sample-sample.mean()
            corr=float((delta*template).sum())/max(norm*np.linalg.norm(delta),1e-6)
            # A tiny photometric change should not pull the reference off
            # the original point on a broad highlight.
            matches.append((corr-.002*(i*i+j*j),corr,i,j))
    _,score,dx,dy=max(matches)
    if score<.72 or max(abs(dx),abs(dy))==limit:
        raise WeakLandmark("耳部首稿对应关系不稳定",correlation=round(score,4))
    return [x+dx,y+dy],round(score,5)


def _distinct_concha(gray,anchor,h,sign):
    """Check a second wall when the first peak still lies on the descending helix."""
    x,y=anchor["rim"]
    cx,cy=anchor["concha"]
    if cy-y>=.044*h:
        return
    dy=max(2,round(.010*h))
    dx=np.arange(-round(.055*h),round(.030*h)+1)
    xs=x+sign*dx
    ys=np.arange(y+round(.044*h),anchor["tragus"][1]-round(.014*h))[:,None]
    if not len(ys) or min(xs)<0 or max(xs)>=gray.shape[1]:
        raise WeakLandmark("耳甲上缘缺少独立于耳轮的采样区")
    drop=gray[ys-dy,xs]-gray[ys+dy,xs]
    weights=drop-.30*abs(dx)-.5*abs(ys-y-.067*h)
    i,j=np.unravel_index(weights.argmax(),drop.shape)
    # The trough must be separated from the first edge and persist over
    # adjacent columns. The nominal search height is never a fallback.
    block=drop[max(0,i-dy):i+dy+1,max(0,j-dy):j+dy+1]
    if (i in (0,len(ys)-1) or drop[i,j]<12 or
            np.count_nonzero(block.max(axis=0)>=12)<dy):
        raise WeakLandmark("耳甲与耳轮的两条明暗边界无法分离")
    anchor["concha"]=[int(xs[j]),int(ys[i,0])]
    anchor["fork"]=np.rint(.45*np.array(anchor["rim"])+.55*np.array(anchor["concha"])
                           -[sign*.023*h,0]).astype(int).tolist()


def _helix_arc(gray,row):
    """Trace the inner lip of the upper helix between its intact flanks."""
    x,y=row["rim"]
    h=row["h"]
    step=max(2,round(.006*h))
    dx=np.arange(-round(.040*h),round(.021*h)+1)
    xs=x+row["side"]*dx
    ys=np.arange(y-round(.019*h),y+round(.037*h)+1)[:,None]
    if min(xs)<0 or max(xs)>=gray.shape[1] or ys.min()<step or ys.max()+step>=len(gray):
        raise WeakLandmark("耳轮内缘超出画幅")
    drop=gray[ys-step,xs]-gray[ys+step,xs]
    idx=drop.argmax(axis=0)
    keep=(drop.max(axis=0)>=12)&(idx>0)&(idx<len(ys)-1)
    if keep.mean()<.8:
        raise WeakLandmark("耳轮上缘缺少连续弧线")
    yy=ys[idx,0]
    for _ in range(2):
        curve=np.polyfit(dx[keep],yy[keep]-y,2)
        keep &= abs(yy-y-np.polyval(curve,dx))<=max(2,.006*h)
        if keep.mean()<.75 or not keep[:step].any() or not keep[-step:].any():
            raise WeakLandmark("耳轮前上段弧线不稳定")
    trace=np.rint(np.polyval(curve,dx)+y).astype(int)
    return np.column_stack([xs,trace]).tolist()


def track_ears(image,first,root_frames,points,operations):
    """Keep a newly modelled crus from becoming the next conchal anchor."""
    ears=[p for p in points if p["part"]=="耳廓"]
    if not ears:
        return
    def luminance(im):
        return np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)
    root=luminance(first)
    now=root if image is first else luminance(image)
    for row in ears:
        view=row["view"]
        detail=" ".join(o["detail"] for o in operations
                        if o["part"]=="耳廓" and view in o["views"])
        if (re.search(r"(?<!对)耳轮(?:顶部|上缘|前上段|上段)",detail)
                and not re.search("保留耳轮|不改耳轮|锁定耳轮|耳甲|耳屏|对耳轮|分叉|三角窝|耳根|耳垂",detail)):
            try:
                arc=_helix_arc(now,row)
            except WeakLandmark as exc:
                raise LocalConflict(row,"耳轮追踪",exc) from exc
            row.update(helix_arc=arc,helix_back=arc[len(arc)//6],helix_top=arc[len(arc)//2],
                       helix_front=arc[-1-len(arc)//6])
            continue
        if not row.get("inner_only"):
            continue
        i=VIEWS.index(view)
        h=root_frames[i][2]
        try:
            original=_ear(root,root_frames[i],i,row["side"])
            _distinct_concha(root,original,h,row["side"])
            anchors={}
            scores={}
            for name in ("rim","concha","tragus"):
                anchors[name],scores[name]=_ear_match(root,now,original[name],h)
            rim,concha,tragus=(np.asarray(anchors[n]) for n in ("rim","concha","tragus"))
            fork=np.rint(.45*rim+.55*concha-[row["side"]*.023*h,0]).astype(int)
            room=int(fork[1]-rim[1])-max(3,round(.014*row["h"]))
            if (room<2 or abs(h-row["h"])>.018*h or concha[1]>=tragus[1]-.013*h
                    or not .057*h<tragus[1]-rim[1]<.20*h):
                raise WeakLandmark("耳轮内缘、分叉和耳屏位置冲突",clearance=room)
        except WeakLandmark as exc:
            raise LocalConflict(row,"耳甲跨轮定位",exc) from exc
        row["ear_track"]=dict(reference=original,observed={k:row[k] for k in original},
                              correlation=scores,ramp=min(room,max(2,round(.014*h))))
        row.update(anchors,fork=fork.tolist())


def locate(image, frames, operations):
    import medial_lid,lid_intent
    gray=np.asarray(image.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)
    result=[]
    for op in operations:
        part=op["part"]
        if part not in ("眼睑","耳廓"):
            continue
        for view in op["views"]:
            i=VIEWS.index(view)
            if frames[i][2]<120:
                raise SheetIssue("头稿定位分辨率不足")
            for sign in ((1,-1) if not i else (1,)):
                if part=="眼睑" and op.get("lid",{}).get("corner")==lid_intent.MEDIAL:
                    try:
                        points=medial_lid.locate(gray,frames[i],i,sign,view in op["lid"]["arch_views"])
                    except SheetIssue as exc:
                        raise LocalConflict(dict(part=part,view=view,side=sign),"内眦定位",exc) from exc
                    result.append(dict(part=part,view=view,side=sign,h=round(float(frames[i][2]),3),**points))
                    continue
                trace=part=="眼睑" and retraction_requested(op)
                try:
                    points=(_eye(gray,frames[i],i,sign,trace=trace) if part=="眼睑"
                            else _ear(gray,frames[i],i,sign))
                except WeakLandmark as exc:
                    raise LocalConflict(dict(part=part,view=view,side=sign),"初始定位",exc) from exc
                if trace:
                    points["outer_only"]=True
                if part=="耳廓":
                    detail=op.get("detail","")
                    if (re.search("耳甲|耳屏|对耳轮|三角窝|两脚|分叉|切迹",detail)
                            and not re.search("外耳轮|耳根|耳垂|耳廓外|耳轮外|耳廓轮廓",detail)):
                        points["inner_only"]=True
                result.append(dict(part=part,view=view,side=sign,h=round(float(frames[i][2]),3),**points))
    return result


def _arc_fit(dy,peak,valid,h):
    """Robust seed and inliers. Missing rows never count as observations."""
    p,q=np.where(np.triu(valid[:,None]&valid,max(3,len(dy)//4)))
    if not len(p):
        raise WeakLandmark("缺少连续的下睑边界",valid=int(valid.sum()),total=len(dy))
    m=np.median((peak[q]-peak[p])/(dy[q]-dy[p]))
    intercept=np.median((peak-m*dy)[valid])
    return m,intercept,valid&(abs(peak-m*dy-intercept)<=max(2.,.006*h))


def _normal_support(gray,yy,xs,step,strength,j,dx,dy,peak,m,intercept,seed,h):
    """Project the two measured derivatives onto the seed's unit normal.

    Stay on the same horizontal peak. Neither a brighter neighbouring edge
    nor extrapolation through an unsupported gap can supply missing rows.
    """
    if (seed.sum()<max(5,.25*len(dy)) or not .08<m<1.65 or abs(intercept)>.043*h
            or yy.min()<step or yy.max()+step>=len(gray)):
        return seed
    vertical=gray[yy+step,xs]-gray[yy-step,xs]
    normal=(strength+m*vertical)/np.hypot(1.,m)
    i=np.arange(len(j))
    # The positional prior in the horizontal scan can move a rounded
    # maximum by one column. Confirm the *same* subpixel peak in the
    # normal response, keeping the original x coordinate for the fit.
    center=j.clip(1,len(xs)-2)
    k=center+np.argmax(normal[i[:,None],center[:,None]+np.arange(-1,2)],axis=1)-1
    interior=(center==j)&(k>0)&(k<len(xs)-1)
    k=k.clip(1,len(xs)-2)
    response=normal[i,k]
    left,right=normal[i,k-1],normal[i,k+1]
    refined=k+np.clip(.5*(right-left)/np.maximum(.01,2*response-left-right),-.5,.5)
    same_peak=abs(refined+dx[0]-peak)<=.75
    aligned=response>=.90*np.hypot(strength[i,k],vertical[i,k])
    candidates=(interior&same_peak&(response>=10)&aligned&(strength[i,k]>0)&(vertical[i,k]>0)
                &(response>=np.maximum(left,right))&(response>np.minimum(left,right))
                &(abs(peak-m*dy-intercept)<=max(1.5,.004*h)))
    # Require a connected run with at least two strong anchors. An isolated
    # crossing cannot extend the measured span.
    valid=seed.copy()
    indices=np.flatnonzero(candidates|seed)
    gaps=(np.diff(indices)>1)|(abs(np.diff(peak[indices])-m)>max(1.25,.0025*h))
    for run in np.split(indices,np.flatnonzero(gaps)+1):
        if seed[run].sum()>=2 and candidates[run].sum()>=3:
            valid[run]=True
    return valid


def lower_arc(gray,origin,sign,h):
    """Independent horizontal cuts below the canthus, in original sheet pixels."""
    x,y=origin
    dy=np.arange(round(.022*h),round(.076*h)+1)
    dx=np.arange(-round(.022*h),round(.103*h)+1)
    step=max(1,round(.004*h))
    xs=x+sign*dx
    if (len(dy)<6 or xs.min()<step or xs.max()+step>=gray.shape[1]
            or y+dy[0]<0 or y+dy[-1]>=len(gray)):
        raise SheetIssue("下睑外侧切片不足")
    yy=y+dy[:,None]
    strength=gray[yy,xs-sign*step]-gray[yy,xs+sign*step]
    # Reject vertical background edges and unrelated creases.
    score=strength-.45*abs(dx-.66*dy[:,None])
    j=score.argmax(axis=1)
    i=np.arange(len(dy))
    valid=(strength[i,j]>=10)&(j>0)&(j<len(dx)-1)
    a,b,c=(strength[i,np.clip(j+k,0,len(dx)-1)] for k in (-1,0,1))
    peak=dx[j]+np.clip(.5*(c-a)/np.maximum(.01,2*b-a-c),-.5,.5)
    m,intercept,seed=_arc_fit(dy,peak,valid,h)
    inliers=seed
    def supported(rows):
        return rows.sum()>=.55*len(dy) and np.ptp(dy[rows])>=.6*np.ptp(dy)
    proof={}
    if not supported(seed):
        extended=_normal_support(gray,yy,xs,step,strength,j,dx,dy,peak,m,intercept,seed,h)
        if np.any(extended & ~seed):
            _,_,inliers=_arc_fit(dy,peak,extended,h)
        proof=dict(method="normal",total=len(dy),horizontal=int(seed.sum()),
                   normal_rows=dy[inliers&~seed].tolist(),span=int(np.ptp(dy[inliers])) if inliers.any() else 0)
        if not supported(inliers) or np.any(seed & ~inliers):
            raise WeakLandmark("下睑边界无法连续追踪",**proof)
    m,d=np.polyfit(dy[inliers],peak[inliers],1)
    if not .08<m<1.65 or abs(d)>.043*h:
        raise SheetIssue("下睑交点不在外眦邻域")
    return dict(slope=round(float(m),5),offset=round(float(d),4),samples=int(inliers.sum()),**proof)


def track(image,first,root_frames,points,*,operations=None,locks=()):
    """Keep raw tip and junction for coverage. Re-anchor to the same lower rim each round."""
    eyes=[p for p in points if p.get("rim_path")]
    if not eyes:
        return
    def gray(im):
        return np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)
    root=gray(first)
    now=root if first is image else gray(image)
    for row in eyes:
        i=VIEWS.index(row["view"])
        sign=row["side"]
        h=root_frames[i][2]
        try:
            origin=_eye(root,root_frames[i],i,sign)["meeting"]
            ref=lower_arc(root,origin,sign,h)
            arc=ref if first is image else lower_arc(now,origin,sign,h)
        except WeakLandmark as exc:
            raise LidConflict(row,"跨轮定位",exc) from exc
        drift=max(abs(arc["offset"]-ref["offset"]+v*h*(arc["slope"]-ref["slope"])) for v in (.025,.068))
        if drift>.012*h or abs(h-row["h"])>.018*h:
            raise SheetIssue(row["view"]+"下睑相对锁定底稿偏移过大")
        # Intersect the fitted lower curve with the measured upper ridge. Use the
        # first draft's rim height when a detached highlight moves the raw vote.
        x,y=origin
        offsets=np.arange(-round(.013*h),round(.013*h)+1)
        X=x+sign*np.rint(arc["offset"]+arc["slope"]*offsets).astype(int)
        step=max(1,round(.004*h))
        contrast=now[y+offsets-step,X]-now[y+offsets+step,X]
        k=int(np.argmax(contrast-2.5*abs(offsets)))
        v=int(offsets[k]) if contrast[k]>=10 else 0
        # Limit regression leverage from edits to the nearest flank.
        m=.7*ref["slope"]+.3*arc["slope"]
        offset=.7*ref["offset"]+.3*arc["offset"]
        anchor=[int(x+sign*round(offset+m*v)),y+v]
        columns=np.arange(round(.017*h),round(.055*h)+1)
        rows=np.arange(-round(.018*h),round(.021*h)+1)[:,None]
        xx=anchor[0]+sign*columns
        yy=anchor[1]+rows
        if min(xx)<0 or max(xx)>=now.shape[1]:
            raise SheetIssue("上睑切线缺少支持")
        slopes=now[yy-step,xx]-now[yy+step,xx]
        peak=slopes.argmax(axis=0)
        good=slopes.max(axis=0)>10
        if good.sum()<len(columns)*.5:
            raise LidConflict(row,"上睑切线","上睑切线证据不足")
        tangent=float(np.median(rows[peak[good],0]/columns[good]))
        if abs(tangent)>.96 or tangent*m>.82:
            raise SheetIssue("上下睑切线无法分离")
        if np.linalg.norm(np.subtract(anchor,row["meeting"]))>.05*h:
            raise SheetIssue(row["view"]+"上下睑定位分歧过大")
        row["track"]=dict(origin=origin,root=ref,lower=arc,upper=round(tangent,5),anchor=anchor,drift=round(float(drift),4))


    if operations is not None:
        import orbit_patch
        orbit_patch.bind(root,eyes,operations,locks)


def _segments(row):
    if arc:=row.get("helix_arc"):
        yield from zip(arc,arc[1:])
        return
    if row.get("orbit"):
        yield row["meeting"],row["orbit"]["contact"]
    if row.get("arch"):
        path=row["arch"]
        yield from zip(path,path[1:])
    if row.get("track"):
        yield row["meeting"],row["track"]["anchor"]
    if row["part"]=="眼睑":
        if row.get("rim_path"):
            for curve in (row["rim_path"],row["shadow_path"]):
                yield curve[0],curve[0]
                yield from zip(curve,curve[1:])
        else:
            yield row["tip"],row["meeting"]
    else:
        for a,b in (("rim","fork"),("fork","concha"),("concha","tragus")):
            yield row[a],row[b]


def envelope(row,size):
    """A feathered tube around the actual landmarks, in full sheet pixels."""
    radius=row["h"]*(.043 if row["part"]=="眼睑" else .032 if row.get("helix_arc") else .06)
    chain=list(_segments(row))
    pts=np.asarray(chain).reshape(-1,2)
    a,b=np.floor(pts.min(axis=0)-radius).astype(int).tolist()
    c,d=np.ceil(pts.max(axis=0)+radius+1).astype(int).tolist()
    if a<0 or b<0 or c>size[0] or d>size[1]:
        raise SheetIssue(row["view"]+row["part"]+"目标过于接近画幅边缘")
    y,x=np.ogrid[b:d,a:c]
    field=np.zeros((d-b,c-a),float)
    for (u,v),(r,t) in chain:
        dx,dy=r-u,t-v
        s=np.clip(((x-u)*dx+(y-v)*dy)/max(1,dx*dx+dy*dy),0,1)
        q=np.hypot(x-u-dx*s,y-v-dy*s)/radius
        w=np.clip((1-q)/.39,0,1)
        np.maximum(field,w*w*(3-2*w),out=field)
    if track:=row.get("ear_track"):
        # The editable area starts on the inner wall. Keep the crown and its
        # highlight byte-identical even when the donor has a different helix.
        s=np.clip((y-row["rim"][1])/track["ramp"],0.,1.)
        field*=s*s*(3-2*s)
    return (a,b,c,d),field


def support(fields, rows, size, *, execution=True):
    """Expand the matching island only. Never bridge the gap between the eyes."""
    merged=list(fields)
    matched=set()
    for row in rows:
        part=row["part"]
        index=VIEWS.index(row["view"])
        left,top=(row.get("tip") or row["rim"])
        options=[(abs((box[0]+box[2])*.5-left),k)
                 for k,(i,n,box,w) in enumerate(merged) if i==index and n==part]
        if not options:
            raise SheetIssue(row["view"]+part+"缺少获准编辑区域")
        dist,k=min(options)
        if k in matched or dist>.21*row["h"]:
            raise SheetIssue("局部标志位无法匹配授权区域")
        matched.add(k)
        i,n,(a,b,c,d),old=merged[k]
        (l,t,r,m),extra=envelope(row,size)
        x,y=min(a,l),min(b,t)
        right,bottom=max(r,c),max(d,m)
        field=np.zeros((bottom-y,right-x),float)
        if not (execution and (row.get("outer_only") or row.get("inner_only") or row.get("medial")
                               or row.get("helix_arc"))):
            field[b-y:d-y,a-x:c-x]=old
        patch=field[t-y:m-y,l-x:r-x]
        np.maximum(patch,extra,out=patch)
        merged[k]=i,n,(x,y,right,bottom),field
    if execution and any((row.get("outer_only") or row.get("medial")) and row["view"]=="斜侧" for row in rows):
        # Only the near eye was located. Do not include a separate far-eye mask.
        merged=[f for k,f in enumerate(merged) if k in matched or f[:2]!=(1,"眼睑")]
    return merged


def sites(row):
    names=("tip","meeting") if row["part"]=="眼睑" else ("fork","concha","tragus")
    if row.get("helix_arc"):
        names=("helix_back","helix_top","helix_front")
    for name in names:
        x,y=row[name]
        r=max(3,round(.014*row["h"]))
        yield name,[x-r,y-r,x+r+1,y+r+1]


def _runs(mask,left,top):
    rows=[]
    for k,line in enumerate(mask):
        endpoints=np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2)
        rows.extend([top+k,left+int(a),left+int(b)] for a,b in endpoints)
    return rows


def _unpack(runs,box):
    x,y,r,b=box
    result=np.zeros((b-y,r-x),bool)
    for j,l,u in runs:
        if not y<=j<b or not x<=l<u<=r or result[j-y,l-x:u-x].any():
            raise SheetIssue("睑缘证据坐标或覆盖范围异常")
        result[j-y,l-x:u-x]=True
    return result


def _effective(row,box,fields,pinned):
    l,t,r,m=box
    if l<0 or t<0 or r>pinned.shape[1] or m>pinned.shape[0]:
        raise SheetIssue(row["view"]+"标志位超出图像")
    local=np.zeros((m-t,r-l))
    for i,part,(a,b,c,d),weight in fields:
        if VIEWS[i]!=row["view"] or part!=row["part"]:
            continue
        x,y,x1,y1=max(a,l),max(b,t),min(c,r),min(d,m)
        if x1<=x or y1<=y:
            continue
        dst=local[y-t:y1-t,x-l:x1-l]
        np.maximum(dst,weight[y-b:y1-b,x-a:x1-a],out=dst)
    return local*(1-pinned[t:m,l:r])


def _lid_sites(row,fields,pinned):
    """Grow connected equal-area samples along the measured lid under fixed pins."""
    from heapq import heappush,heappop
    size=pinned.shape[::-1]
    box,w=envelope(row,size)
    l,t,r,b=box
    effective=np.minimum(w,_effective(row,box,fields,pinned))
    valid=effective>.5
    path=row["rim_path"]
    shadow=row["shadow_path"]
    if (not path or len(path)!=len(shadow) or path[0]!=row["tip"] or path[-1]!=row["meeting"]
            or any(abs(a[0]-v[0])!=1 for a,v in zip(path,path[1:]))):
        raise SheetIssue("眼睑连续轨迹与定位点不一致")
    # The entire junction, rim and the dark wedge connecting them are compulsory.
    arc=np.zeros_like(valid)
    for k,((x,y),(u,v)) in enumerate(zip(path,shadow)):
        if u!=x or not (l<x<r-1 and t<y<=v<b-1):
            raise SheetIssue("上睑暗缝与轨迹没有逐列对应")
        prev=path[max(0,k-1)][1]
        arc[min(prev,y)-t-1:max(prev,v)-t+2,x-l-1:x-l+2]=True
    if "track" in row:
        ax,ay=row["track"]["anchor"]
        x,y=row["meeting"]
        n=max(abs(ax-x),abs(ay-y))+1
        for column,line in zip(np.rint(np.linspace(x,ax,n)).astype(int),np.rint(np.linspace(y,ay,n)).astype(int)):
            arc[line-t-1:line-t+2,column-l-1:column-l+2]=True
    if model:=row.get("orbit"):
        x,y=model["contact"]
        arc[y-t-2:y-t+3,x-l-2:x-l+3]=True
        if row.get("arch"):
            x,y=row["arch"][len(row["arch"])//2]
            if not valid[y-t-4:y-t+5,x-l-4:x-l+5].all():
                raise LidConflict(row,"上睑中央","弧顶受保护，无法独立复测")
    if not valid[arc].all():
        raise LidConflict(row,"睑缘与暗缝","连续缺陷带与保护区冲突")
    yy,xx=np.mgrid[t:b,l:r]
    results=[]
    for name,(a,c,d,f) in sites(row):
        x,y=row[name]
        rad=(d-a)//2
        # Keep the exact central rectangle used by the old post-edit check.
        q=(d-a)//4
        center=[a+q,c+q,d-q,f-q]
        core=(xx>=a+q)&(xx<d-q)&(yy>=c+q)&(yy<f-q)
        if core.sum()!=(d-a-2*q)**2 or not valid[core].all():
            raise LidConflict(row,name,"原中心采样区与轮廓保护冲突")
        near=path[:rad+1] if name=="tip" else path[-rad-1:]
        dx,dy=np.subtract(near[-1],near[0])
        norm=np.hypot(dx,dy)
        if not norm:
            dx,dy,norm=row["side"],0,1
        s=((xx-x)*dx+(yy-y)*dy)/norm
        v=((yy-y)*dx-(xx-x)*dy)/norm
        # The lateral radius cannot expand without bound to fill a quota.
        domain=valid & (np.hypot(s,v)<=2*rad+.5)
        cost=(s/1.56)**2+v*v+rad**2*(1-effective)**2
        target=(d-a)*(f-c)
        fixed=core|(arc & (abs(s)<=rad) & domain)
        mask=np.zeros_like(valid)
        queue=[]
        visited=set()
        def offer(j,i):
            if (0<=j<domain.shape[0] and 0<=i<domain.shape[1]
                    and domain[j,i] and (j,i) not in visited):
                visited.add((j,i))
                heappush(queue,(float(cost[j,i]) if not fixed[j,i] else -1,j,i))
        offer(y-t,x-l)
        remaining=int(fixed.sum())
        count=0
        while queue and (count<target or remaining):
            _,j,i=heappop(queue)
            mask[j,i]=True
            count+=1
            remaining-=int(fixed[j,i])
            for dj,di in ((0,1),(1,0),(0,-1),(-1,0)):
                offer(j+dj,i+di)
        if count<target or remaining:
            raise LidConflict(row,name,"无法构造满足原样本数与连通性的安全区域")
        # Long wings can extend beyond the end-point neighborhoods.
        # Include the nearest half of the full arc in each, never discard it.
        nearer=(xx-x)**2+(yy-y)**2
        ox,oy=row["meeting" if name=="tip" else "tip"]
        mask|=arc&(nearer<=(xx-ox)**2+(yy-oy)**2)
        iy,ix=np.nonzero(mask)
        area=[int(ix.min()+l),int(iy.min()+t),int(ix.max()+l+1),int(iy.max()+t+1)]
        results.append(dict(part=row["part"],view=row["view"],point=name,xy=[x,y],box=area,
                            center_box=center,runs=_runs(mask,l,t),rim_runs=_runs(arc&mask,l,t),
                            square_supported=int(valid[c-t:f-t,a-l:d-l].sum()),required=target,
                            pixels=int(mask.sum()),minimum=round(float(effective[mask].min()),6)))
    return results


def coverage(rows,fields,pinned):
    """Test every sample AFTER accounting for skin and silhouette protection."""
    checks=[]
    for row in rows:
        if row.get("rim_path"):
            checks.extend(_lid_sites(row,fields,pinned))
            continue
        for name,(l,t,r,m) in sites(row):
            effective=_effective(row,(l,t,r,m),fields,pinned)
            if effective.size==0 or not np.all(effective>.5):
                label={"tip":"上睑尖端","meeting":"睑缘交会","fork":"耳廓分叉",
                       "concha":"耳甲上缘","tragus":"耳屏切迹","helix_back":"耳轮后段",
                       "helix_top":"耳轮上缘","helix_front":"耳轮前上段"}[name]
                reason=row["view"]+row["part"]+"缺陷点未完整落入可编辑核心区 · "+label
                if effective.size:
                    dy,dx=np.unravel_index(effective.argmin(),effective.shape)
                    reason+=f" · {int((effective>.5).sum())}/{effective.size} · 最低权重 {effective[dy,dx]:.4f} ({l+dx}, {t+dy})"
                raise SheetIssue(reason)
            checks.append(dict(part=row["part"],view=row["view"],point=name,xy=row[name],
                               box=[l,t,r,m],pixels=int(effective.size),minimum=round(float(effective.min()),4)))
    return checks


def evidence(edit,base,out):
    result=[]
    for target in edit.get("site_checks",[]):
        a,b,c,d=target["box"]
        diff=np.abs(out[b:d,a:c].astype(int)-base[b:d,a:c]).max(axis=2)
        if "runs" in target:
            sample=_unpack(target["runs"],target["box"])
            arc=_unpack(target["rim_runs"],target["box"])
            x,y,r,t=target["center_box"]
            if (not a<=x<r<=c or not b<=y<t<=d or not sample[y-b:t-b,x-a:r-a].all()
                    or np.any(arc&~sample) or target["pixels"]<target["required"]):
                raise SheetIssue("眼睑保护与采样证据不一致")
            center=diff[y-b:t-b,x-a:r-a]
            if int((diff[arc]>=2).sum())<3:
                raise SheetIssue(target["view"]+"睑缘轨迹缺少可核验变化")
            diff=diff[sample]
        else:
            center=diff[diff.shape[0]//4:-max(1,diff.shape[0]//4),diff.shape[1]//4:-max(1,diff.shape[1]//4)]
        count=int((diff>=2).sum())
        if diff.size!=target["pixels"] or count<max(3,.025*diff.size) or int((center>=2).sum())<3:
            raise SheetIssue(target["view"]+target["part"]+"缺陷位置未落实有效修改 · "+target["point"])
        result.append(dict(**target,changed=count,mean=round(float(diff.mean()),3)))
    return result


def retract_overhang(output,edit,*,method="linear"):
    """Restrict the residual correction to the measured wing beyond the contact.

    Interpolate across its normal from surrounding skin. The blend tapers
    to zero before the junction; the actual aperture is never extended.
    """
    def ease(z):
        z=np.clip(z,0,1)
        return z*z*(3-2*z)
    op=next((r for r in edit.get("operations",[]) if r["part"]=="眼睑"),None)
    if not op or not retraction_requested(op):
        return
    for row in edit.get("landmarks",[]):
        if row["part"]!="眼睑":
            continue
        x0,y0=row["tip"]
        vx,vy=np.subtract(row["meeting"],row["tip"])
        h=row["h"]
        length=np.hypot(vx,vy)
        if length<.007*h or length>.11*h:
            continue
        vx,vy=vx/length,vy/length
        (a,b,c,d),mask=envelope(row,(output.shape[1],output.shape[0]))
        y,x=np.mgrid[b:d,a:c]
        s=(x-x0)*vx+(y-y0)*vy
        t=(y-y0)*vx-(x-x0)*vy
        radius=min(.022*h,.009*h+.54*length)
        # Reject a flat flank: no positive evidence of a remaining sharp edge.
        def sample(q):
            u=x0+s*vx-q*vy
            v=y0+s*vy+q*vx
            ix=np.floor(u).astype(int).clip(0,output.shape[1]-2)
            iy=np.floor(v).astype(int).clip(0,output.shape[0]-2)
            f=(u-ix).clip(0,1)[...,None]
            g=(v-iy).clip(0,1)[...,None]
            return ((1-g)*((1-f)*output[iy,ix]+f*output[iy,ix+1])+
                    g*((1-f)*output[iy+1,ix]+f*output[iy+1,ix+1]))
        left=sample(-radius)
        right=sample(radius)
        mix=((t/radius+1)*.5).clip(0,1)[...,None]
        smooth=(1-mix)*left+mix*right
        patch=output[b:d,a:c]
        residual=smooth-patch
        spine=(s>=0)&(s<.8*length)&(abs(t)<.009*h)
        if not spine.any() or np.percentile(abs(residual[spine]),85)<6:
            continue
        if method=="taper":
            # Match the slopes of the two flanks, with bounded Hermite
            # interpolation. Close the residual wedge only outside the apex.
            q=mix
            secant=right-left
            def tangent(delta):
                return np.where(delta*secant>0,np.sign(secant)*np.minimum(2*abs(secant),abs(delta)*6),0.)
            start=tangent(left-sample(-radius*1.33))
            end=tangent(sample(radius*1.33)-right)
            skin=left+ease(q)*secant+q*(1-q)*((1-q)*start-q*end)
            residual=skin-patch
            fade=max(.004*h,min(.008*h,.25*length))
            taper=radius*(.62+.38*ease((length-s)/(.025*h)))
            weight=(op["amount"]*mask*ease((s+.024*h)/(.022*h))*
                    ease((length-s)/fade)*ease((taper-abs(t))/(.009*h)))
        else:
            weight=(op["amount"]*mask*ease((s+.016*h)/(.017*h))*
                    ease((length-s)/(.45*length))*ease((radius-abs(t))/(.012*h)))
        patch[:]=np.rint(patch+weight[...,None]*np.clip(residual,-56,56)).clip(0,255).astype(np.uint8)
