"""Local, crown-relative material charts and paired sole registration for static models."""
import numpy as np


def profile_chart(guide):
    """Require both the outer ink stroke and an isolated iris, clear of the nasal edge."""
    if not getattr(guide, "core_target", None) or not getattr(guide, "side_core", None):
        return
    f = guide.faces[2]
    w, h = guide.head.size
    cx, top, height = f.cx/guide.hs, f.top/guide.hs, f.height*guide.chin/guide.hs
    if height < 240:
        return
    from static_kernel import feature_marks
    try:
        marks = feature_marks(guide.head, cx, top, height)
    except ValueError:
        return
    _, _, outer, inner, core = marks
    if not (.14 < outer < .25 and .34 < inner < .415 and .014 < core < .06):
        return
    # Exclude the neighbouring nose contour, even at the closest point.
    edge = min(f.runs(t*guide.chin)[-1][-1] for t in np.linspace(.51,.69,30))
    stop = min(inner+.014,(edge/guide.hs-cx)/height-.009)
    if stop <= inner+.002 or cx+stop*height >= w or top+.70*height >= h:
        return
    return [cx/w, top/h, height/w, height/h, outer-.026, stop]


def bake_chart(decal, guide):
    from PIL import Image, ImageDraw, ImageFilter
    cx, top, sx, sy, start, end = guide.profile_chart
    w,h=guide.head.size
    mask=Image.new("L",(w,h))
    ImageDraw.Draw(mask).rectangle(((cx+start*sx)*w, (top+.510*sy)*h,
                                    (cx+end*sx)*w, (top+.692*sy)*h),fill=255)
    result=Image.composite(guide.head,decal,mask.filter(ImageFilter.GaussianBlur(.002*sy*h)))
    if getattr(guide,"side_lip",None):
        # Only albedo belongs in the oral chart. Do not duplicate the outer ink.
        rect=(round((cx+.276*sx)*w),round((top+.805*sy)*h),
              round((cx+.50*sx)*w),round((top+.906*sy)*h))
        patch=np.asarray(guide.head.crop(rect).convert("RGB")).astype(float)
        r,g,b=patch.transpose(2,0,1)
        alpha=np.clip((r-g-26)/17,0,1)*np.clip((r-b-22)/17,0,1)
        # Continue the last valid lip sample to the mesh silhouette.
        # A raw atlas cut would leave a skin-coloured notch before the profile.
        for i,line in enumerate(alpha):
            filled=np.flatnonzero(line>.68)
            if len(filled)<3:
                continue
            end=filled[-1]
            stop=min(len(line),end+round(.029*sy*h))
            patch[i,end:stop]=np.median(patch[i,end-2:end+1],axis=0)
            line[end:stop]=1
        result.paste(Image.fromarray(np.uint8(alpha[:,:,None]*patch+
                     (1-alpha[:,:,None])*np.asarray(guide.skin))),rect)
    return result


def sole_targets(views):
    """Trace each foot independently and reject ambiguous merged silhouettes."""
    front, _, profile = views
    pair = [front.runs(q) for q in np.linspace(.967,.998,24)]
    pair = [row for row in pair if len(row)==2 and row[0][1]<front.cx<row[1][0]]
    side = [profile.runs(q) for q in np.linspace(.95,.998,32)]
    if len(pair)<16 or any(not row for row in side):
        return
    widths=[max(b-a for a,b in col)/front.height for col in zip(*pair)]
    length=(max(row[-1][1] for row in side)-min(row[0][0] for row in side))/profile.height
    if (abs(widths[0]-widths[1])<.006 and .04<min(widths)<=max(widths)<.08
            and .105<length<.18):
        return [sum(widths)/2,length]


def fit_sole(v, normals, target, stature):
    """One C1 deformation across all toe welds, with inverse-transpose normals."""
    low = v[:,1] < .047*stature
    if not low.any():
        raise ValueError("未识别到足底")
    old = np.ptp(v[low],axis=0)[[0,2]]/stature
    gain=np.clip(np.asarray(target)/old,.79,1.12)
    ankle=(v[:,1] >= .05*stature)&(v[:,1] < .072*stature)
    if not ankle.any():
        raise ValueError("未识别到踝部")
    pivot=np.mean(v[ankle],axis=0)
    t=np.clip((.073-v[:,1]/stature)/.047,0,1)
    weight=t*t*(3-2*t)
    for axis,s in zip((0,2),gain):
        scale=1+(s-1)*weight
        delta=v[:,axis]-pivot[axis]
        slope=-6*t*(1-t)*(s-1)/(.047*stature)
        normals[:,axis]/=scale
        normals[:,1]-=delta*slope*normals[:,axis]
        v[:,axis]+=delta*(scale-1)
    active=t>0
    normals[active]/=np.maximum(np.linalg.norm(normals[active],axis=1,keepdims=True),1e-8)
    new=np.ptp(v[low],axis=0)[[0,2]]/stature
    if (np.abs(new-target)>np.abs(old-target)+1e-5).any():
        raise ValueError("足部比例拟合退化")
    return dict(target=target,before=old.tolist(),after=new.tolist())


def ear_edge(u, t, outer):
    """Locate a narrow contour inside the actual free rim, excluding the anterior cut."""
    angle = np.arctan2(t-.5, u-.5)
    radius = np.hypot(t-.5, u-.5)
    grid = np.arange(-96,96)*np.pi/96
    samples = np.zeros(len(grid))
    np.maximum.at(samples, np.round(angle[outer]*96/np.pi).astype(int)%192, radius[outer])
    samples=np.roll(samples,96)
    live=samples>0
    if live.sum()<96:
        return np.zeros_like(u)
    envelope=np.interp(grid,grid[live],samples[live],period=2*np.pi)
    for _ in range(4):
        envelope=(2*envelope+np.roll(envelope,1)+np.roll(envelope,-1))/4
    gap=np.interp(angle,grid,envelope,period=2*np.pi)-radius
    exposed=np.clip((.81-u)/.17,0,1)
    return np.exp(-((gap-.046)/.022)**2)*exposed*outer


def lip_planes(v,labels,width=.028,strength=.75,trace=None):
    """Local moving least squares on the joined lip surface, before normal baking."""
    face=labels=='Face'
    H=np.ptp(v[face,1]);t=(v[face,1].max()-v[:,1])/H
    x=abs(v[:,0])/H
    ids=face & (x<.104)&(t>.76)&(t<.96)&(v[:,2]>.30*H)
    x,y,z=x[ids],t[ids],v[ids,2]/H
    def ramp(a):
        q=np.clip(a,0,1)
        return q*q*(3-2*q)
    gate=ramp((y-.79)/.025)*ramp((.916-y)/.025)*ramp((.094-x)/.03)
    # blend the soft oral plane around the labial pads
    marks=np.linspace(.80,.91,20)
    samples=np.linspace(.00,.095,17)
    if len(x)<80 or np.ptp(x)<.07 or np.ptp(y)<.12:
        raise ValueError("唇面拟合缺少连续采样")
    field=[]
    for u in samples:
        cols=[]
        for q in marks:
            p=(x-u)/.013
            r=(y-q)/.017
            b=np.array([np.ones(len(x)),p,r,p*p])
            weights=np.exp(-p*p-r*r)
            cols.append(np.linalg.solve((b*weights)@b.T+np.eye(4)*1.e-9,(b*weights)@z)[0])
        field.append(np.interp(y,marks,cols))
    i=np.searchsorted(samples,x).clip(1,len(samples)-1)
    q=(x-samples[i-1])/(samples[i]-samples[i-1])
    ss=np.arange(len(x))
    field=np.asarray(field)
    smooth=field[i-1,ss]*(1-q)+field[i,ss]*q-z
    a=y+.008*(x/.08)**2
    bell=lambda u,s:np.exp(-((a-u)/s)**2)
    relief=(.0021*bell(.839,.009)-.0037*bell(.853,.007)+.0046*bell(.865,.008)-.0027*bell(.881,.010)-.0018*bell(.821,.011))
    local=np.exp(-(x/width)**2)
    correction=local*relief+strength*(1-local)*smooth
    if trace:
        # Preserve the central profile. Distribute a shallow double peak and
        # the lower lip volume along the measured smile, fading before the cheek.
        a=y+trace["lift"]*(x/trace["half"])**2
        bow=np.exp(-((x-trace["peak"])/.014)**2)
        wings=ramp((trace["half"]-x)/.033)*ramp(x/.018)
        # A broad pedestal carries volume, shallow peaks supply detail.
        correction+=.43*wings*(.0024*bell(.85,.029)+.0014*bow*bell(.837,.012)
                           +.00068*bell(.863,.012)-.0016*bell(.852,.011))
    v[ids,2]+=H*gate*correction
    return dict(vertices=int(np.sum(gate>0)),width=width,blend=strength,
                max_mm=float(1000*np.max(np.abs(v[ids,2]/H-z))*H))


def jaw_curve(rgb, cx, top, height, profile):
    """Fit the lit-to-shadow boundary. Exclude ink, vermilion and isolated marks."""
    if height < 240:
        return
    knots = np.linspace(.075, .335, 24) if profile else np.linspace(-.05, .175, 24)
    pts = []
    for u in knots:
        x = round(cx+height*u)
        start = round(top+height*(.81 if profile else .84))
        end = round(top+height*1.014)
        if not (0 <= start < end <= len(rgb) and 0 <= x < rgb.shape[1]):
            continue
        red, green, blue = rgb[start:end, x, :3].astype(float).T
        shade = (green < 211) & (red > 162) & (blue > green) & (red-green > 16)
        light = (green > 214) & (red > 235)
        edges = np.flatnonzero(shade[:-2] & shade[1:-1] & shade[2:])
        if edges.size and light[:edges[0]].sum() > .018*height:
            pts.append((u, (start+edges[0]-top)/height))
    if len(pts) < 15:
        return
    x, y = np.array(pts).T
    if np.ptp(x) < .17:
        return
    # Keep a quadratic only where the measured edge is smooth and monotone.
    curve = np.polyfit(x, y, 2)
    if (max(abs(np.polyval(curve,x)-y)) < .012
            and min(np.polyval(np.polyder(curve), x)) > .05
            and .945 < np.polyval(curve, knots[-1]) < 1.025):
        return curve.round(6).tolist()


def mouth_trace(rgb, cx, top, height, span):
    """Recover the smile and peaks relative to the closure, independent of crop offset."""
    if not span or height < 240:
        return
    y0,y1 = (round(top+height*q) for q in (.822,.893))
    x0,x1 = (round(cx+height*q) for q in (-.12,.12))
    if min(y0,x0)<0 or y1>len(rgb) or x1>rgb.shape[1]:
        return
    red,green,blue = rgb[y0:y1,x0:x1,:3].astype(float).transpose(2,0,1)
    ink = green < 138
    cols = np.flatnonzero(ink.any(0))
    if len(cols)<.75*span*height or np.ptp(cols)>1.12*span*height:
        return
    mid = np.mean(cols[[0,-1]])
    x = (cols-mid)/height
    seam = np.asarray([np.median(np.flatnonzero(ink[:,i])) for i in cols])
    center = np.median(seam[abs(x)<.012])
    edge = abs(x)>.39*span
    if not edge.any() or not np.isfinite(center):
        return
    lift = (center-np.median(seam[edge]))/height
    pad = ((red-green>46)&(red-blue>36)).argmax(axis=0)[cols]
    crests = []
    for side in (-1,1):
        idx=np.flatnonzero((side*x>.009)&(side*x<.30*span)&(pad>0)&(pad<seam))
        if len(idx)<4:
            return
        crests.append(float(np.median(abs(x[idx[pad[idx]<=pad[idx].min()+1]]))))
    if .002<lift<.022 and abs(crests[0]-crests[1])<.018:
        return dict(lift=round(float(lift),6), peak=round(float(np.mean(crests)),6),
                    half=round(span/2,6))


def arch_gain(rgb,cx,top,height):
    # A dark, isolated profile rim must clear the occipital and neck ink.
    r,c=np.nonzero(rgb[:,:,1]<115)
    x,y=(c-cx)/height,(r-top)/height
    band=(x>-.16)&(x<.06)&(y>.52)&(y<.835)
    if band.sum()<.45*height:
        return 1.
    start,end=np.percentile(y[band],[.5,99.5])
    if .52<start<.58 and .76<end<.829:
        return round(float(np.clip(1+(end-start-.22)*2,1,1.1)),5)
    return 1.


def features(guide):
    """Require independent frontal and both turning-view landmarks."""
    if not getattr(guide,'smile_span',None) or not getattr(guide,'side_core',None):
        return
    rgb=np.asarray(guide.head)
    def frame(f):
        return (rgb,f.cx/guide.hs,f.top/guide.hs,f.height*guide.chin/guide.hs)
    front,oblique,side=map(frame,guide.faces)
    lip=mouth_trace(*front,guide.smile_span)
    jaw=[jaw_curve(*oblique,False),jaw_curve(*side,True)]
    if lip and all(jaw):
        return dict(mouth=lip,jaw=jaw,arch=arch_gain(*side))


def joint_errors(panel, landmarks, projection):
    """Distances in head-height units on the delivered, fixed-scale colour render."""
    from PIL import Image
    with Image.open(panel) as im:
        rgb=np.array(im.convert("RGB"),dtype=float)
        top,H=im.height*.033,im.height*.395
        width=im.width/3
    values={}
    for key,val in projection["target"].items():
        if key in projection["measured"]:
            values[key]=round(abs(val-projection["measured"][key]),6)
    side=projection.get("profile_core",{})
    if side.get("measured"):
        values["profile_iris"]=abs(side["target"]-side["measured"])
    # A dark outline, a neck cutout or the background is not a cel shadow.
    for i, (lo,hi) in enumerate(((-.05,.11),(.09,.32))):
        errors=[]
        for u in np.linspace(lo,hi,19):
            t=np.polyval(landmarks["jaw"][i],u)
            start=round(top+H*(t-.075))
            x=round((1.5+i)*width+H*u)
            patch=rgb[start:start+round(.11*H),x]
            red,green,blue=patch.T
            mask=np.flatnonzero((green<209)&(red>160)&(blue>green))
            if mask.size:
                errors.append(abs((start+mask[0]-top)/H-t))
        if len(errors)>=15:
            values[("jaw40","jaw90")[i]]=round(float(np.mean(errors)),6)
    return dict(errors=values,pixel=1/H)


def regressions(attempts, current):
    """Do not trade a previously resolved view for an improvement elsewhere."""
    keys={}
    for row in attempts:
        proof=row.get("projection",{}).get("joint_errors")
        if proof:
            for name,value in proof["errors"].items():
                keys[name]=min(keys.get(name,float("inf")),value)
    if not current:
        return sorted(keys)
    return sorted(name for name,limit in keys.items()
                  if current["errors"].get(name,float("inf"))>limit+current["pixel"])


def lip_ink(rgb,cx,top,height):
    """Measure coloured lip exposure separately from the dark outline of the chin."""
    y0,y1=[round(top+height*t) for t in (.824,.889)]
    x0,x1=[round(cx+height*u) for u in (.315,.476)]
    if min(x0,y0)<0 or x1>rgb.shape[1] or y1>rgb.shape[0]:
        return
    red,green,blue=rgb[y0:y1,x0:x1,:3].astype(float).transpose(2,0,1)
    y,x=np.nonzero((red-green>47)&(red-blue>41))
    if len(x)<.0002*height**2 or np.ptp(x)<.023*height or np.ptp(x)>.099*height:
        return
    return dict(width=float(np.ptp(x)/height),front=float((x0+x.max()-cx)/height),
                center=float((y0+np.median(y)-top)/height))


def side_lip_plan(guide,folder,row):
    """Only an adjudicated pigment mismatch can activate the side chart."""
    from PIL import Image
    from static_disputes import disputed
    log=row.get("evidence_log",{})
    vote=log.get("rulings",{}).get("mouth/唇形",{})
    if (log.get("error") or disputed(row,"mouth") or vote.get("status")!="可复现"
            or "唇色" not in vote.get("cause","") or "闭唇线" not in vote.get("cause","")
            or not row.get("geometry",{}).get("landmarks") or row.get("reflection")):
        return
    f=guide.faces[2]
    target=lip_ink(np.asarray(guide.head),f.cx/guide.hs,f.top/guide.hs,f.height*guide.chin/guide.hs)
    with Image.open(folder/"head.png") as im:
        observed=lip_ink(np.asarray(im),im.width*5/6,im.height*.033,im.height*.395)
    if not target or not observed or target["width"]-observed["width"]<.009:
        return
    offset=target["front"]-observed["front"]-.005
    shift=target["center"]-observed["center"]
    if abs(offset)<.044 and abs(shift)<.019:
        return dict(target=target,observed=observed,uv=[offset,shift])


def verify_lip(folder,prior,plan,isolate):
    from PIL import Image
    with Image.open(folder/"head.png") as im:
        image=np.asarray(im.convert("RGB"))
    if image.shape!=(912,1200,3):
        return
    if isolate:
        with Image.open(prior/"head.png") as im:
            old=np.asarray(im.convert("RGB"))
        diff=np.any(image!=old,axis=2)
        diff[321:355,1105:1174]=False
        if diff.any():
            return
    actual=lip_ink(image,1000,456*.066,456*.79)
    target,old=plan["target"],plan["observed"]
    if (actual and abs(actual["width"]-target["width"])<abs(old["width"]-target["width"])
            and abs(actual["center"]-old["center"])<.009):
        return dict(actual=actual,isolated=isolate)
