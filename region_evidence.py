"""View-specific review of unchanged parts and their edited boundaries."""
from hashlib import sha256
from io import BytesIO
import re

import numpy as np
from PIL import Image

from recognition import SheetIssue
import sheet_guard as guard
import drawing_plan
import sheet_landmarks


def age_change(files,previous,event,reading,*,standing=False):
    """Authenticate a claimed maturity change on the same registered camera."""
    if reading["change"]=="stable":
        return dict(status="stable")
    if reading["change"]=="uncertain":
        raise SheetIssue("年龄感差异无法定位")
    edit=event.get("local_edit",{})
    if (edit.get("sha256")!=previous["hash"] or edit.get("output")!=event["hash"]
            or edit.get("outside")!=0):
        raise SheetIssue("年龄感复核缺少配准记录")
    view=reading.get("view")
    box=reading.get("box")
    if (view not in guard.VIEWS or not isinstance(box,list) or len(box)!=4
            or any(type(n) is not int or not 0<=n<=1000 for n in box)):
        raise SheetIssue("年龄感复核缺少明确视角或坐标")
    with Image.open(files[0]) as a, Image.open(files[1]) as b:
        if a.size!=b.size:
            raise SheetIssue("年龄感对照画幅不符")
        i=guard.VIEWS.index(view)
        if standing:
            # These crops retain the original pixels and a common crown row.
            first,second=[e["face_screen"]["panel"] for e in (previous,event)]
            if (first["sources"]!=second["sources"] or a.width!=3*a.height
                    or any(sha256(p.read_bytes()).hexdigest()!=q["sha256"]
                           for p,q in zip(files,(first,second),strict=True))):
                raise SheetIssue("全身白模面部复核缺少相同取景或裁片已改变")
            h=a.height/1.12
            f=[((j+.5)*a.height,.04*h,h) for j in range(3)]
        else:
            f=guard.frames(a,"head")
        cx,top,h=f[i]
        x,y,r,t=[round(n*d/1000) for n,d in zip(box,a.size*2)]
        lo=0 if not i else (cx+f[i-1][0])/2
        hi=a.width if i==2 else (cx+f[i+1][0])/2
        if not (lo<=x<r<=hi and y<t and top<=.5*(y+t)<=top+1.01*h and (r-x)*(t-y)<=h*h*.55):
            raise SheetIssue("年龄感证据与指定机位或面部范围不符")
        old=np.asarray(a.convert("RGB").crop((x,y,r,t)),dtype=int)
        new=np.asarray(b.convert("RGB").crop((x,y,r,t)))
        changed=int(np.count_nonzero(np.max(abs(old-new),axis=2)>=2))
        if changed<3:
            raise SheetIssue(view+"估龄依据位置无可核验变化")
    return dict(status=reading["change"],box=[x,y,r,t],view=view,changed=changed)


def disputes(rows):
    """A change in one camera cannot resolve another camera's claim."""
    grouped={}
    for r in rows:
        grouped.setdefault((r["region"],r["view"]),[]).append(r)
    new=[]
    lost=[]
    for key,group in grouped.items():
        if any(r.get("owned_changed",r["changed"]) for r in group):
            continue
        status=group[0].get("view_report") or group[0]["report"]
        if status=="本轮首次报告":
            new.append(key)
        elif status in ("本轮未再报告","持续报告"):
            lost.append(key)
    return new,lost


def _union(fields,view,part,box):
    x,y,r,b=box
    mask=np.zeros((b-y,r-x),bool)
    for i,name,(l,t,u,v),w in fields:
        if guard.VIEWS[i]!=view or name!=part:
            continue
        a,c=max(x,l),min(u,r)
        d,e=max(y,t),min(v,b)
        if c>a and e>d:
            mask[d-y:e-y,a-x:c-x]|=w[d-t:e-t,a-l:c-l]>0
    return mask


def inherit(job,previous,edit,fields,effects,left,right):
    """Carry a verified attribution one registered step. Never carry a grade."""
    import shape_contribution
    routes=previous.get("region_routes",[])
    if not routes:
        return {}
    if any(not isinstance(r,dict) or not {"region","owner","view","id","box","claim",
            "status","landmark","evidence"}.issubset(r) for r in routes):
        raise SheetIssue("跨轮归属记录不完整")
    if not any(r["region"]!=r["owner"] for r in routes):
        return {}
    if effects is None or fields is None or edit.get("sha256")!=previous["hash"]:
        raise SheetIssue("跨轮归属缺少同底稿的逐项贡献")
    size=left.shape[1],left.shape[0]
    prior=previous.get("local_edit",{})
    if prior.get("output")!=previous["hash"]:
        raise SheetIssue("上轮复核底稿与编辑记录不符")
    old=shape_contribution.load(job,prior,size)
    return _transfers(job,previous,edit,fields,old,effects,left,right)


def _transfers(job,previous,edit,fields,old,effects,left,right):
    claims=(previous.get("blind") or {}).get("surface_issues",[])
    verified={}
    for route in previous["region_routes"]:
        key,view,owner,source,claim=(route[k] for k in ("id","view","owner","region","claim"))
        if source==owner:
            continue
        case=previous.get("region_cases",{}).get(key,{})
        second=key in previous.get("region_second",{})
        row=previous.get("region_second" if second else "region_answers",{}).get(key,{})
        audit=previous.get("region_second_audit" if second else "region_audit",{}).get(key,{})
        site={k:route[k] for k in ("id","owner","view","box")}
        location=case.get("location")
        identity=(claim,view,source,location) if location else (claim,view,source)
        if (not case.get("registered") or claim not in claims or not old or
                location!=route.get("location") or
                any(case.get(k)!=route[k] for k in ("view","region","claim")) or
                any(row.get(k)!=route[k] for k in ("view","owner","status","landmark","evidence")) or
                route["status"] not in ("new","both") or audit.get("supported")!=[owner] or
                owner not in case.get("neighbors",{}) or not case.get("plate") or
                edit.get("review_sites",[]).count(site)!=1 or identity in verified):
            raise SheetIssue(key+"跨轮归属与独立复核记录不符")
        guard.source(job,case["plate"])
        a,t,c,d=case["box"]
        box=route["box"]
        x,y,r,b=box
        local=[x-a,y-t,r-a,b-t]
        if (not (0<=a<=x<r<=c<=left.shape[1] and 0<=t<=y<b<=d<=left.shape[0]) or
                local!=audit.get("box") or
                local!=[round(n*s/1000) for n,s in zip(row.get("box",[]),(c-a,d-t,c-a,d-t))]):
            raise SheetIssue(key+"跨轮复核框偏移")
        # The entire box can contain pixels outside the original review halo.
        # The original count must still be possible in the recorded ablation.
        before=audit.get("counts",{}).get(owner,0)
        changed=np.max(abs(left[y:b,x:r].astype(np.int16)-right[y:b,x:r]),axis=2)>=2
        counts={p:int((mask[y:b,x:r]&changed&_union(fields,view,p,box)).sum())
                for p,mask in effects.items()}
        if (before<3 or owner not in old or old[owner][y:b,x:r].sum()<before or
                [p for p,n in counts.items() if n>=3]!=[owner]):
            raise SheetIssue(key+"原复核框缺少唯一的跨轮操作贡献")
        verified[identity]=dict(site,region=source,prior_pixels=before,
                                pixels=counts[owner],plate=case["plate"]["sha256"])
    return verified


def _halo(mask,n):
    # Sliding sum gives a square neighbourhood, never cross the view cut.
    sums=np.pad(mask.astype(np.int32),n).cumsum(0).cumsum(1)
    sums=np.pad(sums,((1,0),(1,0)))
    k=2*n+1
    return (sums[k:,k:]-sums[k:,:-k]-sums[:-k,k:]+sums[:-k,:-k])>0


def _box(mask):
    y,x=np.nonzero(mask)
    if not len(x):
        return None
    return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]


def _plate(path,old,new):
    # Exact, unmarked source pixels side by side in a common coordinate system.
    a=Image.fromarray(old)
    result=Image.new("RGB",(2*a.width+8,a.height),(127,127,127))
    result.paste(a)
    result.paste(Image.fromarray(new),(a.width+8,0))
    scale=max(1,min(3,1100//result.width))
    if scale>1:
        result=result.resize((result.width*scale,result.height*scale),Image.Resampling.BILINEAR)
    buf=BytesIO()
    result.save(buf,format="PNG")
    data=buf.getvalue()
    digest=sha256(data).hexdigest()
    dest=path.with_name(path.stem+"-review-"+digest[:16]+".png")
    if dest.is_symlink() or dest.exists() and dest.read_bytes()!=data:
        raise SheetIssue("跨轮局部图与记录不一致")
    if not dest.exists():
        dest.write_bytes(data)
    return dict(file=dest.name,sha256=digest)


def anterior_edge(left,right,core):
    """Locate the sublabial silhouette below the lips in right-facing clay views."""
    y,x=np.indices(core.shape)
    low=np.where(core)[0].max()
    edges=[]
    for patch in (left,right):
        grey=patch.astype(float).mean(axis=2)
        background=grey[:,-4:].mean(axis=1)
        fg=grey<background[:,None]-18
        edge=np.where(fg,x,-1).max(axis=1)
        valid=(edge>core.shape[1]*.4)&(edge<core.shape[1]-6)&(np.ptp(grey[:,-4:],axis=1)<8)
        edges.append((edge,valid))
    (a,va),(b,vb)=edges
    ok=va&vb&(abs(a-b)<=4)
    return (y>low)&ok[:,None]&(abs(x-b[:,None])<=4)


def _locations(name,view,claim,boxes,box,margin):
    """Use one source crop per explicitly paired ear and attachment."""
    if (name!="耳廓" or view!="正面" or len(boxes)!=2 or
            not re.search("双耳|两耳|双侧|两侧|左右耳",claim)):
        yield None,box
        return
    x,y,r,t=box
    separate=bool(re.search("上端|上根|上缘|上方",claim) and "耳垂" in claim)
    for side,(l,a,u,b) in zip(("画面左耳","画面右耳"),sorted(boxes)):
        lo,hi=max(x,l-margin),min(r,u+margin)
        if separate:
            mid=(a+b)//2
            yield side+"上端",[lo,y,hi,mid]
            yield side+"耳垂",[lo,mid,hi,t]
        else:
            yield side,[lo,y,hi,t]


def _context_boxes(size,frames,name,view,target,pct,claims):
    """Show both sides of a disputed junction. Never extend its ownership mask."""
    if target!="head" or name not in ("颧颊","耳廓"):
        return []
    other="耳廓" if name=="颧颊" else "颧颊"
    if not any(view in row["views"] and {name,other}<=set(row["owners"])
               for text in claims for row in guard.attribution(text,target)):
        return []
    i=guard.VIEWS.index(view)
    return [box for k,_,box,_ in guard.review_masks(size,frames,other,target,pct) if k==i]


def prepare(job,previous,event,disputed):
    """Build one request per claim and camera. Keep pixel masks out of the prompt."""
    paths=[guard.source(job,dict(file=r["file"],sha256=r["hash"])) for r in (previous,event)]
    with Image.open(paths[0]) as a, Image.open(paths[1]) as b:
        a,b=a.convert("RGB"),b.convert("RGB")
    target=job["target"]
    old=guard.frames(a,target)
    edit=event.get("local_edit",{})
    anchored=(edit.get("sha256")==previous["hash"] and edit.get("output")==event["hash"]
              and a.size==b.size and (not edit.get("whole") or edit.get("geometry_lock")))
    new=old if anchored else guard.frames(b,target)
    pct=((previous.get("measure") or {}).get("head_pct") or 13.8)/100
    # Rebuild the executed windows, including protection, landmark extensions and view limits.
    import shape_contribution
    effects=shape_contribution.load(job,edit,a.size) if anchored else None
    active=[]
    if anchored and edit.get("zones"):
        active=drawing_plan.windows(edit,guard.masks(a.size,old,edit["zones"],target,edit.get("head_fraction",.138)))
        active=sheet_landmarks.support(active,edit.get("landmarks",[]),a.size)
        active=drawing_plan.exclude_frozen(edit,active,a.size,old)
        logged=[(z["view"],z["zone"],list(z["box"])) for z in edit.get("windows",[])]
        if logged!=[(guard.VIEWS[i],z,list(box)) for i,z,box,_ in active]:
            raise SheetIssue("无法复原上一轮真实编辑范围")
    cases={}
    supports={}
    claims=(event.get("blind") or {}).get("surface_issues",[])
    for name,view in disputed:
        i=guard.VIEWS.index(view)
        cx,top,h=old[i]
        margin=max(3,round(.064*h*(pct if target=="body" else 1)))
        fields=list(guard.review_masks(a.size,old,name,target,pct))
        if anchored:
            fields=sheet_landmarks.support(fields,[m for m in edit.get("landmarks",[]) if m["part"]==name],a.size,execution=False)
        boxes=[box for k,z,box,w in fields if k==i]
        if not boxes:
            raise SheetIssue("争议视角缺少核验范围")
        neighbors=_context_boxes(a.size,old,name,view,target,pct,claims)
        # A saved reviewer box is normalized to its own plate. A legacy
        # reading must never be projected onto a wider camera crop.
        archived=[q for q in event.get("region_cases",{}).values()
                  if q["region"]==name and q["view"]==view and q["claim"] in claims]
        legacy=bool(neighbors and archived and all("context_version" not in q for q in archived))
        context=boxes if legacy else boxes+neighbors
        x=max(0 if i==0 else round((cx+old[i-1][0])/2),min(q[0] for q in context)-margin)
        y=max(0,min(q[1] for q in context)-margin)
        r=min(a.width if i==2 else round((cx+old[i+1][0])/2),max(q[2] for q in context)+margin)
        t=min(a.height,max(q[3] for q in context)+margin)
        box=[x,y,r,t]
        u,v,span=new[i]
        k=span/h
        left=np.asarray(a.crop(box))
        right=np.asarray(b.crop(box) if anchored else b.transform((r-x,t-y),Image.Transform.AFFINE,
            (k,0,u+(x-cx)*k,0,k,v+(y-top)*k),Image.Resampling.BICUBIC))
        core=_union(fields,view,name,box)
        delta=np.abs(left.astype(int)-right).max(axis=2)
        if anchored and edit.get("operations") and active:
            # An adjacent operation can overlap the sampling rectangle.
            # It cannot prove the named defect changed. Keep a pixel-exact
            # unchanged core and require unique support for any other owner.
            adjacent=np.zeros_like(core)
            for zone in {z for j,z,_,_ in active if j==i and z!=name}:
                adjacent|=_union(active,view,zone,box)
            core &= ~(adjacent & ~_union(active,view,name,box) & (delta>0))
        if not core.any() or np.any(delta[core]):
            raise SheetIssue(view+name+"原争议区与复测范围不一致")
        margin_mask=_halo(core,margin)&~core
        near=margin_mask&(delta>=2)
        masks={}
        for zone in sorted({z for j,z,_,_ in active if j==i and z!=name}):
            m=near&_union(active,view,zone,box)
            if effects is not None:
                m &= shape_contribution.supported(effects,zone,box)
            if m.sum()>=3:
                masks[zone]=m
        # The jaw and chin editing envelopes overlap. On a measured anterior
        # silhouette the repair target is the chin, not the posterior jaw angle.
        # Retain the shared provenance. Never infer which operation caused it.
        shared=0
        if effects is None and name=="唇部" and i in (1,2) and "颏底" in masks and "下颌角" in masks:
            edge=anterior_edge(left,right,core)&masks["颏底"]
            shared=int((masks["下颌角"]&edge).sum())
            masks["下颌角"] &= ~edge
            if masks["下颌角"].sum()<3:
                del masks["下颌角"]
        for claim in claims:
            if view not in guard.claim_views(claim,name,target,upper=job.get("finding_scope")==2):
                continue
            for location,crop in _locations(name,view,claim,boxes,box,margin):
                l,top,u,bottom=crop
                window=np.s_[top-y:bottom-y,l-x:u-x]
                fixed=core[window]
                if not fixed.any():
                    raise SheetIssue(view+name+"局部争议缺少原位保护证据")
                local={z:m[window] for z,m in masks.items() if m[window].sum()>=3}
                plate=_plate(paths[1],left[window],right[window])
                key=f"R{len(cases)+1}"
                cases[key]=dict(region=name,view=view,claim=claim,box=crop,plate=plate,
                    shared_anterior_pixels=shared,core_pixels=int(fixed.sum()),edge_pixels=int(near[window].sum()),
                    registered=bool(anchored),neighbors={z:dict(changed=int(m.sum()),box=_box(m)) for z,m in local.items()})
                if location:
                    cases[key]["location"]=location
                if neighbors and not legacy:
                    cases[key]["context_version"]=2
                if neighbors and archived:
                    saved=[q for q in archived if q["claim"]==claim and q.get("location")==location]
                    # Old paired ears may now be split by side and height.
                    # Such a new location has no transferable answer.
                    split=legacy and location and all(not q.get("location") for q in archived)
                    if not split and (len(saved)!=1 or saved[0]["box"]!=crop or saved[0]["plate"]!=plate):
                        raise SheetIssue(view+name+"原复核图与定位坐标不匹配")
                supports[key]=(fixed,local)
    if {(q["region"],q["view"]) for q in cases.values()}!=set(disputed):
        raise SheetIssue("原缺陷与视角没有逐项对应")
    return cases,supports


def _validate(cases,answers,supports,*,find_conflicts=False):
    conflicts_found={}
    if not isinstance(answers,dict) or set(answers)!=set(cases):
        raise SheetIssue("跨轮复核缺少原始争议项")
    routes=[]
    for key,q in cases.items():
        row=answers[key]
        if not isinstance(row,dict) or row.get("view")!=q["view"]:
            raise SheetIssue(key+"复核未按原视角 "+q["view"])
        for field in ("evidence","landmark"):
            if not isinstance(row.get(field),str) or row[field].strip() in ("","无","不明"):
                raise SheetIssue(key+"缺少解剖定位或可见证据")
        if any(v!=q["view"] and v in row["landmark"] for v in guard.VIEWS):
            raise SheetIssue(key+"定位与指定视角冲突")
        status=row.get("status")
        if status not in ("both","new"):
            raise SheetIssue(q["view"]+q["region"]+"两稿证据不一致，保留否决")
        core,neighbors=supports[key]
        h,w=core.shape
        box=row.get("box")
        if not isinstance(box,list) or len(box)!=4 or any(type(n)!=int or not 0<=n<=1000 for n in box):
            raise SheetIssue(key+"缺少局部缺陷坐标")
        x,y,r,b=[round(n*d/1000) for n,d in zip(box,(w,h,w,h))]
        if r<=x or b<=y or (b-y)*(r-x)>.33*h*w:
            raise SheetIssue(key+"定位框为空或过大")
        owner=row.get("owner")
        if owner==q["region"]:
            if status!="both" or not core[(y+b-1)//2,(x+r-1)//2]:
                raise SheetIssue(key+"未变区域不能归因于本轮修改")
        elif isinstance(owner,str) and owner in neighbors:
            # Several overlapping operations do not identify a unique owner.
            match=[z for z,m in neighbors.items() if np.count_nonzero(m[y:b,x:r])>=3]
            if (find_conflicts and len(match)==1 and match!=[owner]
                    and not neighbors[owner][y:b,x:r].any()):
                conflicts_found[key]=dict(q,focus=box)
                continue
            if match!=[owner]:
                raise SheetIssue(key+"相邻区域的定位与变化不符或存在多个来源")
        else:
            raise SheetIssue(key+"无实际编辑证据支持该部位")
        routes.append(dict(id=key,region=q["region"],claim=q["claim"],view=q["view"],owner=owner,
                           status=status,landmark=row["landmark"],evidence=row["evidence"],
                           box=[q["box"][0]+x,q["box"][1]+y,q["box"][0]+r,q["box"][1]+b]))
        if q.get("location"):
            routes[-1]["location"]=q["location"]
    return conflicts_found if find_conflicts else routes


def validate(cases,answers,supports):
    return _validate(cases,answers,supports)


def audit_boxes(cases,answers,supports):
    """Intersect the visual boxes with verified ablations. No box votes by majority."""
    evidence={}
    if not isinstance(answers,dict) or set(answers)!=set(cases):
        return evidence
    for key,q in cases.items():
        row=answers[key]
        if not isinstance(row,dict) or row.get("view")!=q["view"]:
            continue
        box=row.get("box")
        if not isinstance(box,list) or len(box)!=4 or any(type(n)!=int or not 0<=n<=1000 for n in box):
            continue
        core,neighbors=supports[key]
        h,w=core.shape
        x,y,r,b=[round(n*d/1000) for n,d in zip(box,(w,h,w,h))]
        if r<=x or b<=y or (b-y)*(r-x)>.33*h*w:
            continue
        counts={z:int(m[y:b,x:r].sum()) for z,m in neighbors.items()}
        evidence[key]=dict(box=[x,y,r,b],counts=counts,core=int(core[y:b,x:r].sum()),
                           supported=[z for z,n in counts.items() if n>=3])
    return evidence


def conflicts(cases,answers,supports):
    """Request a second reading only for a uniquely contradicted attribution."""
    return _validate(cases,answers,supports,find_conflicts=True)


def adjudicate(cases,answers,supports,retry=None,second=None):
    """Retain each registered finding even if a sibling claim is disputed."""
    if not isinstance(answers,dict) or set(answers)!=set(cases):
        raise SheetIssue("跨轮复核缺少原始争议项")
    if retry and (not isinstance(second,dict) or set(second)!=set(retry) or not retry.keys()<=cases.keys()):
        raise SheetIssue("复核范围不符")
    routes,blocked=[],{}
    for key,case in cases.items():
        one,first={key:case},{key:answers[key]}
        try:
            if retry and key in retry:
                routes.extend(reconcile(one,first,supports,{key:retry[key]},{key:second[key]}))
            else:
                routes.extend(validate(one,first,supports))
        except SheetIssue as exc:
            blocked[key]=dict(view=case["view"],region=case["region"],reason=str(exc))
    return routes,blocked


def reconcile(cases,answers,supports,retry,second):
    if not retry or not isinstance(second,dict) or set(second)!=set(retry):
        raise SheetIssue("复核范围不符")
    merged={**answers,**second}
    routes=validate(cases,merged,supports)
    audit=audit_boxes(cases,answers,supports)
    for key in retry:
        item=second[key]
        first=audit[key]
        if item["status"]!=answers[key]["status"] or first["supported"]!=[item["owner"]]:
            raise SheetIssue(key+"独立复核与原始证据仍冲突")
        later=audit_boxes({key:cases[key]},{key:item},supports)[key]
        x,y,r,b=first["box"]
        a,t,c,d=later["box"]
        left,top,right,bottom=max(x,a),max(y,t),min(r,c),min(b,d)
        mask=supports[key][1][item["owner"]]
        if (right<=left or bottom<=top or (right-left)*(bottom-top)<.5*(c-a)*(d-t)
                or mask[top:bottom,left:right].sum()<3):
            raise SheetIssue(key+"原争议框内缺少同一位置的贡献")
    return routes
