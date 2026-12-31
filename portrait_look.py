"""Style-specific albedo and orthographic side-eye registration on frozen artwork.

The material and the mesh use separate inputs. Never activate another head
construction or reuse its repair parameters just to obtain a cel shader.
"""
import re
import numpy as np


def describe(style):
    """Use the creation snapshot, even if the user's preset was edited or deleted."""
    if isinstance(style,str):
        # Old callers only knew built-in IDs. No lookup in the mutable user library.
        import spec
        style=dict(spec.LIB["styles"].get(style,{}),id=style)
    key=style["id"]
    family=style.get("family") or {"cn_toon3d":"toon","jp_anime":"toon"}.get(key)
    return key,family,str(style.get("render",""))


def _crown(guide):
    """Sample isolated ink cuts outside the hairless forehead and both temples."""
    f=guide.faces[0]
    cx,y,h=f.cx/guide.hs,f.top/guide.hs,f.height*guide.chin/guide.hs
    rgb=np.asarray(guide.head)
    cuts=[]
    for x in np.linspace(-.14,.14,27):
        col=round(cx+x*h)
        if not 0<=col<rgb.shape[1]:
            continue
        strip=rgb[max(0,round(y-.012*h)):round(y+.105*h),col]
        dark=np.flatnonzero((strip[:,1]<125)&(strip[:,2]<134))
        if len(dark) and np.ptp(dark)+1<=.014*h:
            cuts.append((len(dark),strip[dark].astype(float).mean(axis=0)))
    ratios=[]
    for side in (-1,1):
        cols=np.rint(cx+side*np.linspace(.21,.36,50)*h).astype(int)
        rows=np.rint(y+np.linspace(.21,.385,22)*h).astype(int)
        if cols.min()<0 or cols.max()>=rgb.shape[1] or rows.min()<0 or rows.max()>=len(rgb):
            continue
        patch=rgb[np.ix_(rows,cols)].astype(float)
        valid=patch[(patch[:,:,0]-patch[:,:,2]>38)&(patch[:,:,1]>100)]
        if len(valid)>100:
            ratios.append(np.percentile(valid,15,axis=0)/np.maximum(guide.skin,1))
    shade=None
    if len(ratios)==2:
        darker=min(ratios,key=lambda v:v[1])
        if darker[1]<.95:
            shade=np.clip(1-darker,.04,.30).round(4).tolist()
    if len(cuts)<17:
        return None,0,shade
    color=np.median([c for _,c in cuts],axis=0).round().astype(int).tolist()
    width=float(np.clip(np.median([w for w,_ in cuts])/h,.0022,.0054))
    return color,round(width,6),shade


def amber(image,cx,top,h,side):
    """Detect only a saturated golden lower iris with independent edge support."""
    if h<145:
        return None
    # Include the corneal apex in the rendered camera frame. Keep the same
    # profile search extent used by the independent cool-colour detector.
    x1,x2=(.20,.475) if side==0 else sorted((side*.075,side*.27))
    left,right=round(cx+x1*h),round(cx+x2*h)
    start,stop=round(top+.552*h),round(top+.714*h)
    rgb=np.asarray(image)
    if left<0 or start<0 or right>rgb.shape[1] or stop>len(rgb):
        return None
    r,g,b=rgb[start:stop,left:right,:3].astype(np.int16).transpose(2,0,1)
    mask=(g-b>51)&(b<50)&(r>134)&(r-g>24)
    support=mask.sum(axis=0)>=max(2,.006*h)
    bins=np.flatnonzero(support)
    if not bins.size:
        return None
    runs=np.split(bins,np.flatnonzero(np.diff(bins)>max(2,.012*h))+1)
    main=max(runs,key=lambda run:mask[:,run].sum())
    if mask[:,main].sum()<.83*mask.sum():
        return None
    ys,xs=np.nonzero(mask[:,main])
    if len(ys)<h*h*(.00045 if not side else .0011):
        return None
    xs=main[xs]
    x0,x3=np.percentile(xs,[1,99])
    y0,y3=np.percentile(ys,[1,99])
    width=(x3-x0+1)/h
    height=(y3-y0+1)/h
    if not (.025<height<.128 and (.049<width<.167 if side else .013<width<.08)
            and 0<main[0] and main[-1]+1<mask.shape[1]):
        return None
    return [round(float(t),6) for t in ((left+.5*(x0+x3)-cx)/h,(start+.5*(y0+y3)-top)/h,width,height)]


def _eyes(guide):
    front,_,side=guide.faces
    def find(view,sign):
        return amber(guide.head,view.cx/guide.hs,view.top/guide.hs,view.height*guide.chin/guide.hs,sign)
    a,b,c=find(front,-1),find(front,1),find(side,0)
    if not a or not b or not c or abs(a[0]+b[0])>.028 or abs(a[1]-b[1])>.018:
        return
    if abs(a[2]-b[2])>.024 or abs(c[1]-.5*(a[1]+b[1]))>.025 or not .2<c[2]/(.5*(a[2]+b[2]))<.8:
        return
    if not .245<c[0]<.375:
        return
    return dict(front=[a,b],profile=c)


def register(guide,style):
    key,family,render=describe(style)
    guide.surface_look=None
    if family!="toon" or key=="jp_anime":
        return
    ink,width,shade=_crown(guide)
    if re.search(r"(?:无|去掉|不要|不加|取消)(?:外轮廓|轮廓)?(?:描边|描线)|\b(?:no|without) outlines?\b",render,re.I):
        ink,width=None,0
    guide.surface_look=dict(id=key,family=family,version=1,ink=ink,width=width,
                          shadow=shade or [.065,.182,.225],eyes=_eyes(guide))
    guide.summary["surface"]=guide.surface_look


def profile(guide,doc,data):
    """Anchor the chart to the physical corneal apex in the final welded mesh."""
    from mesh_repair import attribute
    chart=guide.surface_look["eyes"]
    if not chart:
        return
    meshes={m["name"]:m for m in doc["meshes"]}
    def coords(name):
        i=meshes[name]["primitives"][0]["attributes"]["POSITION"]
        return attribute(doc,data,i)
    levels=coords("Face")[:,1]
    regions=meshes["Face"].get("extras",{}).get("regions",{})
    if regions:
        start=sum(list(regions.values())[:list(regions).index("Face")])
        levels=levels[start:start+regions["Face"]]
    crown,h=levels.max(),np.ptp(levels)
    apex=[]
    for name in ("Eye_L","Eye_R"):
        p=coords(name)
        x,y,z=p[p[:,2].argmax()]
        apex.append([abs(x)/h,(crown-y)/h,z/h])
    if np.ptp(apex,axis=0).max()>.025:
        return
    lateral,level,depth=map(float,np.mean(apex,axis=0))
    cx,cy,width,height=chart["profile"]
    dx=depth-(cx+.72*width)
    dy=level-(cy-.42*height)
    if abs(dx)>.115 or abs(dy)>.08 or not .08<lateral<.26:
        return
    side=guide.faces[2]
    sx,sy,sh=side.cx/guide.hs,side.top/guide.hs,side.height*guide.chin/guide.hs
    # Stop inside the nasal silhouette, even on a foreshortened source view.
    stop=min((side.runs(t*guide.chin)[-1][1]/guide.hs-sx)/sh for t in np.linspace(.51,.69,18))-.032
    end=min(stop,cx+1.52*width)
    if end<cx+.82*width or sx+(end+.026)*sh>=guide.head.width:
        return
    w,b=guide.head.size
    front=guide.faces[0]
    fh=front.height*guide.chin/guide.hs
    anchor=[front.cx/guide.hs/w,front.top/guide.hs/b,fh/w,fh/b]
    return dict(chartOnly=True,centerOffset=dx,eye=[lateral,level,width,height],
                correspondence=dict(rect=anchor,front=chart["front"],profile=chart["profile"]),
                profileChart=[(sx-dx*sh)/w,(sy-dy*sh)/b,sh/w,sh/b,
                              max(.108,cx-.202)+dx,end+dx],chartLift=dy)
