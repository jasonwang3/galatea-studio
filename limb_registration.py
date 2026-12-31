"""Visible limb contours in a registered A-pose. Coordinates are image-left/right."""
from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np
from PIL import Image

from proportion import silhouette
from recognition import SheetIssue

VIEWS=("正面","斜侧","正侧")
BANDS={"arm":("上臂","前臂","手部"),"leg":("大腿","小腿","足部")}
PATTERNS={"上臂":"上臂|大臂|肩部|肘","前臂":"前臂|小臂|手腕|腕部|肘",
          "手部":"手部|手掌|手指|手腕|指尖|指缝|拇指|掌指|双手|左手|右手|掌缘|手型",
          "大腿":"大腿|膝|髋","小腿":"小腿|膝|踝|胫骨|腓肠","足部":"足|脚|趾|踝|鞋底"}
POSITION="偏|移|位置|外扩|内收|宽|窄|长|短|对齐|校准|叠合|轮廓|角度|剪影|错位|比例|张开|贴合|复位|还原|对照"


def requests(text):
    """Do not infer a screen side from an anatomical side."""
    out=[]
    for clause in re.split(r"[。；;\n]|[，,](?=(?:正面|斜侧|正侧|画面[左右]))",text):
        if not re.search(POSITION,clause):
            continue
        views=[v for v in VIEWS if v in clause]
        if "四分之三" in clause or "斜面" in clause:
            views.append("斜侧")
        if "侧面" in clause and not views:
            views.append("正侧")
        side=re.findall(r"(?:画面|图中|图像|屏幕)(?:的|偏)?([左右])",clause)
        if not side and re.search(r"[左右](?:手|臂|腿|脚|足)(?![左右])",clause) and "左右" not in clause:
            raise SheetIssue("未区分解剖侧与画面侧，停止单侧返修")
        for part,pattern in PATTERNS.items():
            if re.search(pattern,clause):
                out.append(dict(part=part,views=list(dict.fromkeys(views)) or list(VIEWS),
                                explicit=bool(views),side=side[0] if len(set(side))==1 else ""))
    return out


def _smooth(values,n):
    if n<1:
        return values
    kernel=np.hanning(2*n+3)[1:-1]
    return np.convolve(np.pad(values,n,mode="edge"),kernel/kernel.sum(),mode="valid")


@dataclass
class Track:
    view: int
    side: str
    kind: str
    height: int
    data: np.ndarray
    joints: tuple

    @property
    def label(self):
        return VIEWS[self.view]+self.side+("臂" if self.kind=="arm" else "腿")

    def sites(self):
        names=("肘","腕","指端") if self.kind=="arm" else ("膝","踝","足底")
        return {name:[int(round(np.mean(self.data[y-self.data[0,0],1:3]))),int(y)]
                for name,y in zip(names,self.joints)}

    def ranges(self):
        a,b,end=self.joints
        return list(zip(BANDS[self.kind],(self.data[0,0],a,b),(a,b,end+1)))


def _components(row,x):
    changes=np.flatnonzero(np.diff(np.r_[False,row,False]))
    return [(l+x,r+x-1) for l,r in changes.reshape(-1,2) if r-l>=2]


def _track(i,side,kind,rows,top,h):
    if not rows:
        return
    # Use only a continuous observed segment. Short internal gaps may be anti-aliasing.
    raw=np.asarray(rows,int)
    groups=np.split(raw,np.where(np.diff(raw[:,0])>max(2,.005*h))[0]+1)
    raw=max(groups,key=len)
    start,end=raw[0,0],raw[-1,0]
    if (end-start)<(.116 if kind=="arm" else .21)*h or end<top+(.48 if kind=="arm" else .955)*h:
        return
    y=np.arange(start,end+1)
    data=np.column_stack([y]+[np.interp(y,raw[:,0],v) for v in raw.T[1:]]).round().astype(int)
    width=_smooth(data[:,2]-data[:,1],max(2,round(.009*h)))
    spans=((.28,.36,.32),(.393,.467,.434)) if kind=="arm" else ((.615,.733,.68),(.872,.957,.913))
    joints=[]
    for lo,hi,prior in spans:
        ids=np.where((y>=top+lo*h)&(y<=top+hi*h))[0]
        if not len(ids):
            return
        cost=width[ids]+.012*h*((y[ids]-top-prior*h)/(.05*h))**2
        joints.append(int(y[ids[np.argmin(cost)]]))
    return Track(i,side,kind,h,data,(*joints,int(end)))


def locate(im,ref):
    mask=np.asarray(silhouette(im,im.width)[0])>0
    tracks={}
    for i in range(3):
        x,r=ref["borders"][i:i+2]
        top=ref["tops"][i]
        h=ref["bottoms"][i]-top
        cx=ref["cuts"][i]
        rows={}
        for y in range(top+int(.21*h),min(im.height,top+int(1.035*h))):
            pieces=_components(mask[y,x:r],x)
            if not pieces: continue
            f=(y-top)/h
            if f<.59 and len(pieces)>1:
                # A hand can split into multiple islands. Separate it from the
                # torso by the open background channel nearest the upper arm.
                center=min(range(len(pieces)),key=lambda k:abs(np.mean(pieces[k])-cx))
                for sign,side in ((-1,"左"),(1,"右")):
                    if i==2 and sign>0: continue
                    indexes=range(center-1,-1,-1) if sign<0 else range(center,len(pieces)-1)
                    gaps=[(pieces[k+1][0]-pieces[k][1],k) for k in indexes]
                    if not gaps: continue
                    gap,k=max(gaps)
                    if gap<.005*h: continue
                    if sign<0:
                        l,u,lo,hi=pieces[0][0],pieces[k][1],x,pieces[k+1][0]-1
                    else:
                        l,u,lo,hi=pieces[k+1][0],pieces[-1][1],pieces[k][1]+1,r-1
                    if (not .002*h<u-l<.135*h or (l+u-2*cx)*sign<(.065 if i==2 else .205)*h
                            or f>.45 and i<2 and (l+u-2*cx)*sign<.258*h):
                        continue
                    rows.setdefault((side,"arm"),[]).append((y,l,u,lo,hi))
            if f<.545: continue
            if i==2:
                if len(pieces)==1:
                    rows.setdefault(("可见","leg"),[]).append((y,*pieces[0],x,r-1))
                continue
            # A split is required. Never mirror a hidden leg into the other one.
            if len(pieces)<2: continue
            gap,k=max((pieces[k+1][0]-pieces[k][1],k) for k in range(len(pieces)-1))
            if gap<.003*h or min(pieces[k][1]-pieces[0][0],pieces[-1][1]-pieces[k+1][0])<.008*h: continue
            rows.setdefault(("左","leg"),[]).append((y,pieces[0][0],pieces[k][1],x,pieces[k+1][0]-1))
            rows.setdefault(("右","leg"),[]).append((y,pieces[k+1][0],pieces[-1][1],pieces[k][1]+1,r-1))
        for (side,kind),samples in rows.items():
            track=_track(i,side,kind,samples,top,h)
            if track is not None: tracks[track.label]=track
    return tracks


def errors(ref,src):
    """Robust errors in source pixels for independent regions, including end reach."""
    a,b=ref.data,src.data
    result={}
    for part,start,end in ref.ranges():
        y=np.arange(max(start,b[0,0]),min(end,b[-1,0]+1))
        if len(y)<5: continue
        dx=b[y-b[0,0],1:3]-a[y-a[0,0],1:3]
        result[part]=round(float(np.percentile(abs(dx),80)),2)
    key=BANDS[ref.kind][-1]
    if key in result:
        result[key]=max(result[key],abs(int(a[-1,0]-b[-1,0])))
    return result


def _fade(v):
    v=np.clip(v,0,1)
    return v*v*(3-2*v)


def _field(target,source,parts):
    """Construct an inverse map. Smooth the two borders, not the finger pixels."""
    a,b=target.data,source.data
    h=target.height
    start=max(a[0,0],b[0,0])
    stop=max(a[-1,0],b[-1,0])
    first,second,end=target.joints
    lo=min(l for name,l,r in target.ranges() if name in parts)
    hi=max(r for name,l,r in target.ranges() if name in parts)
    feather=round(.050*h)
    y=np.arange(max(start,lo-feather),min(stop+round(.032*h),hi+feather)+1)
    if len(y)<.04*h or max(abs(u-v) for u,v in zip(target.joints,source.joints))>.055*h:
        raise SheetIssue(target.label+"关节对应不可靠")
    # Match the reach of fingers/toes, restrain displacement at uncertain bends.
    dv=np.array(source.joints)-target.joints
    dv[:2]=np.clip(dv[:2],-.012*h,.012*h)*.6
    reach=np.interp(y,target.joints,dv)
    fade=_fade((y-start)/(.043*h))*_fade((stop+round(.032*h)-y)/(.03*h))
    if lo>start: fade*=_fade((y-lo+feather)/feather)
    if hi<=end: fade*=_fade((hi+feather-y)/feather)
    sy=y+reach*fade
    if np.any(np.diff(sy)<.34):
        raise SheetIssue(target.label+"纵向轮廓无法连续对齐")
    # Sample both visible edges at matched joint coordinates. Do not pull
    # each individual digit onto the neighbouring digit when silhouettes split.
    def edges(t,ys):
        pts=t.data
        last=max(pts[0,0],pts[-1,0]-round(.013*h))
        return np.array([np.interp(np.minimum(ys,last),pts[:,0],v) for v in pts[:,1:3].T])
    dest=edges(target,y)
    orig=edges(source,sy)
    radius=max(3,round(.016*h))
    shift=np.array([_smooth(v,radius) for v in orig-dest])
    mid=_smooth(dest.mean(axis=0),radius)
    width=np.maximum(_smooth(dest[1]-dest[0],radius),.023*h)
    scale=np.clip((shift[1]-shift[0])/width,-.22,.31)
    # Taper horizontal strain so changes do not cross the background gap.
    center=shift.mean(axis=0)
    if np.max(abs(center))>.055*h:
        raise SheetIssue(target.label+"位移超过可验证范围")
    margin=max(6,round(.015*h))
    box=(int(min(a[:,1].min(),b[:,1].min()))-margin,int(y[0]),
         int(max(a[:,2].max(),b[:,2].max()))+margin+1,int(y[-1])+1)
    # The source channel terminates at foreground belonging to other parts.
    # Preserve these neighbours even when the target has a wider silhouette.
    def limits(v):
        return np.interp(y,b[:,0],v)
    guard_l=np.maximum(limits(b[:,3])+1,np.interp(sy,b[:,0],b[:,3])+1)
    guard_r=np.minimum(limits(b[:,4])-1,np.interp(sy,b[:,0],b[:,4])-1)
    box=(max(box[0],int(guard_l.min())),box[1],min(box[2],int(guard_r.max()+1)),box[3])
    if box[2]<=box[0]:
        raise SheetIssue(target.label+"没有安全的编辑通道")
    x=np.arange(box[0],box[2])[None,:]
    offset=center[:,None]+scale[:,None]*np.clip(x-mid[:,None],-width[:,None]*.62,width[:,None]*.62)
    left=np.minimum(*[np.min(z,axis=0) for z in (orig,dest)])
    right=np.maximum(*[np.max(z,axis=0) for z in (orig,dest)])
    support=_fade((x-left[:,None]+margin)/(.7*margin))*_fade((right[:,None]+margin-x)/(.7*margin))
    # Constrain each row to a monotone mapping, pin both channel ends.
    weight=fade[:,None]*support
    safe=(x>guard_l[:,None])&(x<guard_r[:,None])
    sx=x+weight*offset
    l=np.maximum(guard_l[:,None],box[0])
    r=np.minimum(guard_r[:,None],box[2]-1)
    sx=np.maximum(sx,l+.14*(x-l))
    sx=np.minimum(sx,r-.14*(r-x))
    sx=np.where(safe,sx,x)
    # Minimum slope from each direction. Expand the transition only into
    # the empty channel, never into the torso or the adjacent camera.
    pos=np.maximum(sx-x,0)
    neg=np.maximum(x-sx,0)
    pos=np.maximum.accumulate(pos+.86*x,axis=1)-.86*x
    neg=(np.maximum.accumulate((neg-.86*x)[:,::-1],axis=1)[:,::-1]+.86*x)
    sx=x+pos-neg
    vy=y[:,None]+weight*reach[:,None]
    moved=safe&((abs(sx-x)>.025)|(abs(vy-y[:,None])>.025))
    return box,sx,vy,moved


def _resample(base,box,sx,sy,active):
    """Cubic interpolation on a single source layer, leaving the rest byte-identical."""
    x,y,r,t=box
    out=base[y:t,x:r].copy()
    u,v=sx[active],sy[active]
    def weights(z):
        q=z-np.floor(z)
        return [-.5*q*(1-q)**2,1-2.5*q*q+1.5*q**3,.5*q+2*q*q-1.5*q**3,-.5*q*q*(1-q)]
    values=np.zeros((len(u),3))
    for j,wy in enumerate(weights(v)):
        iy=np.clip(np.floor(v).astype(int)+j-1,0,len(base)-1)
        for i,wx in enumerate(weights(u)):
            ix=np.clip(np.floor(u).astype(int)+i-1,0,base.shape[1]-1)
            values+=base[iy,ix]*(wx*wy)[:,None]
    out[active]=np.rint(values).clip(0,255).astype(np.uint8)
    return out


def select(ref,src,requests=None):
    selected={}
    for label,t in ref.items():
        if label not in src: continue
        delta=errors(t,src[label])
        if requests:
            parts=[name for name,d in delta.items() if d>=max(3,.003*t.height) and
                   any(q["part"]==name and VIEWS[t.view] in q["views"] and
                       (not q["side"] or q["side"]==t.side) for q in requests)]
        else:
            parts=[name for name,d in delta.items() if d>max(4,.0055*t.height)]
        if parts: selected[label]=parts
    return selected


def register(anchor,image,reference,goals=None):
    target=locate(anchor,reference)
    observed=locate(image,reference)
    selected=select(target,observed,goals)
    for goal in goals or []:
        evidence={VIEWS[t.view] for label,t in target.items()
                  if label in observed and (not goal["side"] or goal["side"]==t.side)
                  and goal["part"] in errors(t,observed[label])}
        if not evidence or (goal.get("explicit") and not set(goal["views"])<=evidence):
            raise SheetIssue(goal["part"]+"在指定侧或视角无法可靠定位")
    info=dict(joints={k:dict(target=t.sites(),source=observed[k].sites()) for k,t in target.items() if k in observed},
              missing=sorted(set(target)^set(observed)),regions=[],outside=0)
    if not selected:
        if goals: raise SheetIssue("指定肢体缺少可测偏移或被遮挡，停止重复调整")
        return image,info
    base=np.asarray(image)
    candidate=base.copy()
    allowed=np.zeros(base.shape[:2],bool)
    patches={}
    for label,parts in selected.items():
        try:
            box,sx,sy,active=_field(target[label],observed[label],parts)
        except SheetIssue as exc:
            if goals: raise
            info["missing"].append(str(exc))
            continue
        l,t,r,b=box
        if (allowed[t:b,l:r]&active).any():
            if goals: raise SheetIssue("修复区重叠，无法独立归属")
            continue
        allowed[t:b,l:r]|=active
        candidate[t:b,l:r][active]=_resample(base,box,sx,sy,active)[active]
        patches[label]=(box,active)
    final=locate(Image.fromarray(candidate),reference)
    for label,(box,active) in patches.items():
        before=errors(target[label],observed[label])
        after=errors(target[label],final[label]) if label in final else {}
        parts=selected[label]
        improved=all(k in after and after[k]<before[k] for k in parts)
        protected=all(after.get(k,1e6)<=v+1 for k,v in before.items() if k not in parts)
        ok=improved and protected
        l,t,r,b=box
        if not ok:
            candidate[t:b,l:r][active]=base[t:b,l:r][active]
            allowed[t:b,l:r][active]=False
        info["regions"].append(dict(label=label,parts=parts,box=box,before=before,after=after,applied=ok))
    if goals and (set(patches)!=set(selected) or any(not q["applied"] for q in info["regions"])):
        raise SheetIssue("局部拟合未改善指定轮廓或相邻部位退化，已回滚")
    # Verify the actual combination after discarding individual failed edits.
    if any(not q["applied"] for q in info["regions"]):
        final=locate(Image.fromarray(candidate),reference)
    for label in target.keys() & observed.keys():
        before=errors(target[label],observed[label])
        after=errors(target[label],final[label]) if label in final else {}
        if any(after.get(key,1e6)>val+1 for key,val in before.items()):
            if goals:
                raise SheetIssue("返修导致其他轮廓退化 · "+label)
            info.update(rollback=label,changed=0)
            for item in info["regions"]:item["applied"]=False
            return image,info
    info["result"]={k:t.sites() for k,t in final.items()}
    changed=np.any(base!=candidate,axis=2)
    if np.any(changed&~allowed): raise SheetIssue("分部位保护区外存在像素变化")
    info.update(changed=int(changed.sum()),mask=sha256(np.packbits(allowed).tobytes()).hexdigest())
    if goals and not changed.any(): raise SheetIssue("局部定位后没有有效修复")
    return Image.fromarray(candidate),info
