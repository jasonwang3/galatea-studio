"""Optical head coordinates and same-scale evidence from the two current clays.

Masks locate the cameras. They never provide the visible poles or fill in
an occluded feature. The original pixel locks remain in the job separately.
"""
from io import BytesIO

import numpy as np
from PIL import Image

import jaw_profile
from recognition import SheetIssue


def _seam(im, x, crown, height):
    """Verify the joined lips independently on both sides of the centre.

    Look for a narrow valley with recovery on both flanks. The broad shadow
    below the lip can be the darkest row and must not win by darkness alone.
    """
    r=max(2,round(height*.015))
    rows=np.arange(round(crown+.79*height),round(crown+.903*height))
    x=round(x)
    offsets=np.arange(max(1,round(.009*height)),round(.036*height)+1)
    if (len(offsets)<2 or rows[0]<r or rows[-1]+r>=im.height
            or x-offsets[-1]<0 or x+offsets[-1]>=im.width):
        raise SheetIssue("唇缝两侧缺少采样空间")
    strip=np.asarray(im.crop((x-offsets[-1],0,x+offsets[-1]+1,im.height)).convert('L'),float)
    sides=[]
    for sign in (-1,1):
        light=strip[:,offsets[-1]+sign*offsets].mean(axis=1)
        strength=np.minimum(light[rows-r],light[rows+r])-light[rows]
        p=int(np.argmax(strength))
        if (p in (0,len(rows)-1) or strength[p]<6
                or strength[abs(rows-rows[p])>r].max()>=.8*strength[p]):
            raise SheetIssue("唇缝与下唇阴影无法区分")
        # The most symmetric two-flank support can straddle a pixel pair.
        # Refine inside that same valley, without widening the search or
        # accepting a second rival peak as the lower edge of the seam.
        y=int(rows[p])
        y+=int(light[y-1:y+2].argmin())-1
        a,b,c=light[y-1:y+2]
        if (min(a,c)<b or a+c<=2*b or min(light[y-r],light[y+r])-b<6
                or not rows[0]<y<rows[-1]):
            raise SheetIssue("唇缝两侧没有清晰谷底")
        sides.append(float(y+.5*(a-c)/(a+c-2*b)))
    if abs(sides[0]-sides[1])>max(1,.004*height):
        raise SheetIssue("唇缝左右高度不一致")
    return sides


def observe(im, frame, anatomy, axis):
    """One visible span for all frontal heights, independently of the mask."""
    data={}
    try:
        top,h=jaw_profile._poles(np.asarray(im),frame)
        crown,height=map(float,(top.mean(),h.mean()))
        data.update(crown=round(crown,5),height=round(height,5))
        sides=_seam(im,frame["center"],crown,height)
        mouth=frame["mouth"]
        if max(abs(mouth-y) for y in sides)>max(.95,.003*height):
            raise SheetIssue("双侧唇缝与原锁定行不符")
        lip=float(np.mean((top+h-mouth)/h))
        if not .095<lip<.21:
            raise SheetIssue("唇缝超出可见面部的定位范围")
        if axis:
            if (abs(axis["height"]-height)>.001
                    or abs(axis["level"]+axis["span"]+lip-1)>.00001):
                raise SheetIssue("眼位与唇缝使用了不同的颅顶或颏底")
            data.update(level=axis["level"],span=axis["span"])
        data.update(lip=round(lip,6),mouth=mouth,sides=[round(v,4) for v in sides])
        if lower:=anatomy.get("lower"):
            base=lower["base_row"]
            nose=float(np.mean((top+h-base)/h))
            if not .02<nose-lip<.12:
                raise SheetIssue("鼻小柱下缘与唇缝无法分离")
            data.update(front=round(nose,6),base_row=base,profile=lower["profile"])
    except SheetIssue as exc:
        data["unavailable"]=str(exc)
    return data


def _row(im, frame, optical, mask, reference=None):
    """Crop in source pixels or reduce the whole row by one isotropic scale.

    Preserve inter-camera vertical errors. Never stretch individual panels
    or scale them independently to hide differences in height.
    """
    if "height" not in optical or len(frame["cuts"])!=3:
        raise SheetIssue("三视角缺少统一的可见头高")
    height=optical["height"]
    size=(reference or optical)["height"]
    factor=size/height
    if not 100<=size<=420 or (reference and not .12<=factor<=.65):
        raise SheetIssue("头部比例不支持原尺度对照")
    cw=ch=round(1.12*size)
    margin=round(.04*size)
    # Put the visible crown on a pixel boundary. Rounding each edge of
    # the box first shifts the sampling phase at both poles independently.
    start_y=optical["crown"]+.5-margin/factor
    t=int(np.floor(start_y)) if reference else round(optical["crown"]-margin)
    w=int(np.ceil(cw/factor))
    h=int(np.ceil(start_y+ch/factor))-t if reference else ch
    if (t<0 or t+h>im.height or min(frame["tops"])<=t
            or max(frame["tops"])+height>=t+h-1):
        raise SheetIssue("头部对照会裁到颅顶或颏底")
    # Inter-camera gutters can be much narrower than the space between
    # the standing views. Retain all head pixels, pad only empty margins.
    occupied=np.where(np.asarray(mask)[t:t+h].any(axis=0))[0]
    runs=[v for v in np.split(occupied,np.flatnonzero(np.diff(occupied)>1)+1)
          if len(v)>.02*height]
    if len(runs)!=3:
        raise SheetIssue("头部相机之间没有三段独立轮廓")
    borders=[0,*[int((a[-1]+b[0])//2) for a,b in zip(runs,runs[1:])],im.width]
    row=Image.new("RGB",(cw*3,ch))
    boxes=[]
    sources=[]
    for i,center in enumerate(frame["cuts"]):
        l=round(center-w/2)
        start,end=max(l,borders[i]),min(l+w,borders[i+1])
        if (not start+1<runs[i][0]<center<runs[i][-1]<end-2
                or len(runs[i])<.4*height):
            raise SheetIssue("头部窗口截断轮廓或机位不符")
        box=[l,t,l+w,t+h]
        source=[start,t,end,t+h]
        part=im.crop(source)
        if source!=box:
            if not reference:
                raise SheetIssue("全身白模缺少头部两侧留白")
            padded=Image.new("RGB",(w,h),part.getpixel((0,0)))
            padded.paste(part,(start-l,0))
            part=padded
        if reference:
            region=(0.,start_y-t,cw/factor,start_y-t+ch/factor)
            part=part.resize((cw,ch),Image.Resampling.LANCZOS,box=region)
        row.paste(part,(cw*i,0))
        boxes.append(box)
        sources.append(source)
    return row,dict(boxes=boxes,sources=sources,size=[cw,ch],scale=factor,
                    origin=start_y if reference else t)


def panel(im,frame,optical,mask,*,reference=None,first=None):
    row,meta=_row(im,frame,optical,mask,reference)
    if reference:
        if first.size!=row.size:
            raise ValueError("全身白模头部参照尺寸发生变化")
        x=round((frame["center"]-meta["boxes"][0][0]+.5)*meta["scale"]-.5)
        origin=meta["origin"]
        def reduced(y):
            return (y-origin+.5)*meta["scale"]-.5
        local=dict(center=x,tops=[round(reduced(frame["tops"][0]))],
                   head=frame["head"]*meta["scale"],y=reduced(frame["y"]))
        top,h=jaw_profile._poles(np.asarray(row),local)
        if np.max(abs(h-reference["height"]))>1:
            raise SheetIssue("缩小复测后头高偏差超过一像素")
        meta["height"]=round(float(h.mean()),5)
        meta["errors"]=(h-reference["height"]).round(5).tolist()
        if "lip" in optical:
            sides=_seam(row,x,float(top.mean()),float(h.mean()))
            actual=float(np.mean((top+h-np.mean(sides))/h))
            if abs(actual-optical["lip"])*h.mean()>1:
                raise SheetIssue("缩小复测后唇缝位置偏差超过一像素")
            meta["lip"]=round(actual,6)
        board=Image.new("RGB",(row.width,2*row.height))
        board.paste(first,(0,0))
        board.paste(row,(0,row.height))
        row=board
    out=BytesIO()
    row.save(out,format="PNG")
    return out.getvalue(),meta


def describe(value):
    """Keep measured coordinates separate from the original raster locks."""
    if "lip" not in value:
        return "唇缝或颏底缺少独立定位，请以原图复核"
    items=[]
    if "level" in value:
        items.extend([f'顶至眼裂中线{value["level"]:.1%}',f'眼裂中线至唇缝{value["span"]:.1%}'])
    items.append(f'唇缝至颏底{value["lip"]:.1%}')
    if "front" in value:
        items.append(f'鼻小柱下缘至颏底{value["front"]:.1%}')
    else:
        items.append("正面鼻底缺测")
    return "、".join(items)
