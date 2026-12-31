"""First-draft registration of independent head clay to its own approved body.

There is no historical donor or opinion here. All section measurements are
in units of crown-to-chin height in the camera where they were observed.
"""
from hashlib import sha256
from io import BytesIO
from math import cos, sin, radians
from pathlib import Path
import re

import numpy as np
from PIL import Image

import chin_fit
import brow_relief
import clay_study
import facial_frame
import cranial_vault
import facial_planes
import jaw_profile
from proportion import silhouette, landmarks, _pchip
from recognition import SheetIssue

LEVELS=(.81,.835,.855,.875,.89)
VIEWS=("正面","斜侧","正侧")


def sections(mask,frame):
    """Median of both mandibular branches. Reject lobules and merged neck edges."""
    h,cx,top=frame["head"],frame["center"],frame["tops"][0]
    if h<105:
        return
    rows=np.arange(round(.794*h),round(.902*h)+1)
    r=round(.38*h)
    mid=round(cx)
    if mid-r<0 or mid+r>=mask.shape[1] or top+rows[-1]>=mask.shape[0]:
        return
    region=mask[top+rows,mid-r:mid+r+1]>0
    # The outside of a single, solid central component. Ignore isolated pixels.
    left=np.argmax(~region[:,r::-1],axis=1)-.5
    right=np.argmax(~region[:,r:],axis=1)-.5
    valid=(np.minimum(left,right)>.145*h)&(abs(left-right)<.04*h)
    widths=(left+right)/h
    result=[]
    for v in LEVELS:
        index=abs(rows/h-v)<=.011
        samples=widths[index&valid]
        if len(samples)<max(2,.65*index.sum()) or np.ptp(samples)>.055:
            return
        result.append(round(float(np.median(samples)),5))
    if max(np.diff(result))>.012 or min(np.diff(result))<-.074 or result[0]-result[-1]<.015:
        return
    return result


def measure(im,kind,*,evidence=None,brow=False,outline=None,body_height=None,recover=True,camera=None):
    mask,_=silhouette(im,im.width)
    marks=landmarks(mask,1)
    if not marks or len(marks)!=3:
        raise SheetIssue("头部结构配准缺少三个独立视角")
    frame=chin_fit.measure_registered(im,kind,mask,marks,recover=recover)
    if camera is not None:
        camera["mask"]=mask
    h=frame["head"]
    if h<105 or frame["profile_height"]<100:
        raise SheetIssue("头高不足以量测下颌分段")
    if outline is not None:
        outline.update(jaw_profile.observe(im,mask,frame,LEVELS,scale=body_height))
    if evidence is not None:
        evidence.update(facial_planes.observations(im,frame,mask))
        if brow:
            try:
                evidence["brow"]=brow_relief.observe(im,frame,_paired_level(im,frame),mask)
            except SheetIssue as exc:
                evidence["missing_brow"]=str(exc)
    return frame,dict(jaw=sections(np.asarray(mask),frame),base=round(frame["width"]/h,5),
                      lower=frame["lower"],projection=round(frame["setback"]/frame["profile_height"],5),
                      opening=clay_study.aperture(im,frame))


def _smooth(t):
    x=np.clip(t,0,1)
    return x*x*(3-2*x)


def plan(ref,first,h):
    """Use a robust width residual. One raster pixel on the body is a dead band."""
    eps=1/h
    jaw=0.
    if ref["jaw"] and first["jaw"]:
        delta=np.subtract(ref["jaw"],first["jaw"])
        middle=float(np.median(delta))
        if (abs(middle)>1.6*eps and np.ptp(delta)<.043 and abs(middle)<.105
                and np.count_nonzero(delta*middle>0)>=4):
            jaw=float(np.clip(middle*.44,-.023,.023))
    width=ref["base"]-first["base"]
    depth=ref["projection"]-first["projection"]
    # Missing axes never fall back to population averages.
    return dict(ramus=round(jaw,6),
                base=round(float(np.clip(.40*width,-.012,.012)),6) if eps<abs(width)<.055 else 0.,
                depth=round(float(np.clip(-.78*depth,-.016,.016)),6) if 1.3*eps<abs(depth)<.05 else 0.)


def station_plan(cmd,ref,first,h):
    """Fit per-side displacements with a curvature cost on the measured rows."""
    if not cmd["ramus"]:
        return
    delta=np.subtract(ref["jaw"],first["jaw"])
    if min(delta*cmd["ramus"])<=0 or max(abs(delta))>.05:
        return
    # Nonuniform chord spacing. Suppress second differences at the scale of
    # one body pixel, without forcing the upper and lower branches to agree.
    slope=np.diff(np.eye(len(LEVELS)),axis=0)*(.02/np.diff(LEVELS))[:,None]
    bend=np.diff(slope,axis=0)
    fit=np.linalg.solve(np.eye(len(LEVELS))+.42*bend.T@bend,abs(delta)/2)
    fit=np.clip(fit,0,np.minimum(.023,abs(delta)/2))
    fit*=np.clip(abs(delta)*h,0,1)*np.sign(delta)
    return dict(cmd,stations=fit.round(6).tolist())


def _station_field(rows,h,move):
    # Do not imprint a body-pixel staircase on a high resolution jaw. A
    # positive kernel spanning adjacent stations keeps the fit within bounds.
    levels=[.68,.748,*LEVELS,.963,.97,1.11]
    profile=[0.,0.,*move["stations"],0.,0.,0.]
    raw=np.array([_pchip(levels,profile,z) for z in rows])
    r=round(.054*h)
    weights=np.exp(-.5*(np.arange(-r,r+1)/(.018*h))**2)
    return np.convolve(raw,weights/weights.sum(),mode="same")[:,None]


def _mandible(im,frame,move):
    """Project the same transverse ramus, chin base and sagittal tip in all views."""
    base=np.asarray(im)
    out=base.copy()
    h=frame["head"]
    records=[]
    for i,angle in enumerate((0,40,90)):
        cx=frame["cuts"][i] if i else frame["center"]
        top=frame["tops"][i]
        u0,u1=((-0.365,.365),(-.287,.416),(-.055,min(.607,(im.width-cx-3)/h)))[i]
        l,r=round(cx+u0*h),round(cx+u1*h)
        t,b=round(top+.685*h),round(top+(1.14 if i else 1.106)*h)
        if min(l,t)<1 or r>=im.width-1 or b>=im.height-1:
            raise SheetIssue("下颌投影范围越过视角边界")
        y,x=np.mgrid[t:b,l:r]
        u,v=(x-cx)/h,(y-top)/h
        dx=np.zeros_like(u)
        if i<2:
            # Jaw and chin are two stations of one continuous width field.
            # Give the lower ramus a longer straight run, then turn into the body.
            profile=[0.,0.,.565,.973,1.,.69,.25,0.,0.]
            levels=[.68,.723,.79,.844,.863,.913,.948,.97,1.11]
            if "stations" in move:
                ramus=_station_field(v[:,0],h,move)
            else:
                gain=np.array([_pchip(levels,profile,z) for z in v[:,0]])[:,None]
                ramus=move["ramus"]*gain
            bottom=move["base"]*_smooth((v-.899)/.061)*_smooth((1.06-v)/.060)
            if i==0:
                taper=_smooth((.358-abs(u))/.079)
                dx=ramus*np.sign(u)*_smooth((abs(u)-.112)/.098)*taper
                dx+=bottom*np.tanh(u/.049)*_smooth((.24-abs(u))/.107)
            else:
                # Near hemimandible runs back toward the ear. The far one is
                # occluded by the nose and mouth above the mandibular body.
                path=-.146+.58*(v-.829)+.53*np.maximum(v-.856,0)
                near=_smooth((.144-abs(u-path))/.118)*_smooth((u+.280)/.077)
                dx=-ramus*near
                dx+=bottom*np.tanh((u-.210)/.046)*_smooth((.199-abs(u-.210))/.082)
            dx*=cos(radians(angle))
        if i and move["depth"]:
            # Profile setback measures a depth, not a transverse change. Blend
            # behind the lower lip and move the oblique projection by sin(yaw).
            back,front=(.008,.411) if i==1 else (-.045,min(.595,u1-.005))
            # A common integer shift on both sides of the jaw/throat step
            # leaves the full edge-difference peak (and tied rows) unchanged.
            shape=_smooth((v-.861)/.056)*_smooth((1.135-v)/.102)
            dx+=round(move["depth"]*h)/h*sin(radians(angle))*shape*_smooth((u-back)/.14)*_smooth((front-u)/.088)
        dx*=h
        if not np.any(dx):
            continue
        gradient=max(float(np.max(abs(np.diff(dx,axis=k)))) for k in (0,1))
        if gradient>.595 or max(np.max(abs(dx[[0,-1]])),np.max(abs(dx[:,[0,-1]])))>.01:
            raise SheetIssue(VIEWS[i]+"下颌配准局部梯度或边界超限")
        src=x-dx
        a=np.floor(src).astype(int)
        f=(src-a)[...,None]
        sampled=np.rint(base[y,a]*(1-f)+base[y,a+1]*f).astype(np.uint8)
        active=abs(dx)>1e-6
        out[y[active],x[active]]=sampled[active]
        changed=np.any(sampled!=base[y,x],axis=2)
        count=int(changed.sum())
        if not count or np.any(changed&~active):
            raise SheetIssue(VIEWS[i]+"下颌配准没有独立贡献")
        records.append(dict(view=VIEWS[i],changed=count,box=[l,t,r,b],
                            peak=round(float(abs(dx).max()),3),gradient=round(gradient,5)))
    if int(np.any(base!=out,axis=2).sum())!=sum(q["changed"] for q in records):
        raise SheetIssue("下颌配准视角重叠或存在范围外编辑")
    return Image.fromarray(out),records


def _opening(im,frame,reference,observed):
    """Transport the central aperture in all four visible eyes, with fixed endpoints."""
    import sheet_landmarks
    import sheet_guard
    from PIL import ImageFilter
    h=frame["head"]
    old=np.asarray(im)
    out=old.copy()
    gray=np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(.9)),float)
    frames=sheet_guard.frames(im,"head")
    fraction=min(.19,.86*(observed-reference)/observed)
    proofs=[]
    fields=[]
    scale=1.
    for i,camera in enumerate(frames):
        for sign in ((1,-1) if i==0 else (1,)):
            point=sheet_landmarks._eye(gray,camera,i,sign)
            x0,y0=point["meeting"]
            # Follow both rising and falling edges through the centre. Neither
            # the iris nor a stylised outer wing is used as an aperture sample.
            limit=round(h*(.157 if i==2 else .221))
            cols=x0+np.arange(limit)*sign
            rows=np.arange(round(y0-.061*h),round(y0+.142*h))
            k=max(2,round(.005*h))
            if cols.min()<0 or cols.max()>=im.width or rows.min()<k or rows.max()+k>=im.height:
                raise SheetIssue("眼裂配准越过画面")
            grid=rows[:,None]
            dark=gray[grid-k,cols]-gray[grid+k,cols]
            top=np.where(grid<=y0+.066*h,dark,-np.inf)
            upper=rows[top.argmax(0)]
            bottom=np.where((grid>upper+.027*h)&(grid<upper+.117*h),-dark,-np.inf)
            lower=rows[bottom.argmax(0)]
            supported=(top.max(0)>11)&(bottom.max(0)>7)
            run=np.flatnonzero(supported)
            runs=[a for a in np.split(run,np.flatnonzero(np.diff(run)>k)+1) if len(a)>.048*h]
            if not runs:
                raise SheetIssue(VIEWS[i]+"中央眼裂缺少双缘支撑")
            run=max(runs,key=len)
            if run[0]>.070*h or run[-1]<.094*h:
                raise SheetIssue(VIEWS[i]+"中央眼裂范围不完整")
            t=np.arange(len(cols))/float(run[-1])
            valid=supported&(t>.09)&(t<.98)
            for _ in range(3):
                if valid.sum()<max(10,.50*run[-1]):
                    raise SheetIssue(VIEWS[i]+"上下睑切向不连续")
                a,b=np.polyval(np.polyfit(t[valid],upper[valid],3),t),np.polyval(np.polyfit(t[valid],lower[valid],3),t)
                valid &= (abs(upper-a)<.011*h)&(abs(lower-b)<.011*h)
            usable=(t>.13)&(t<.92)
            if valid[usable].mean()<.65 or np.median(b[usable]-a[usable])<.032*h:
                raise SheetIssue(VIEWS[i]+"上下睑缺少同一段稳定弧面")
            # Shrink about the aperture's own centre, feathering above the
            # superior fold and below the lower lid. Preserve the two corners.
            width=np.maximum(.012*h,(b-a)*.5)
            mid=.50*(a+b)
            arc=_smooth((t-.095)/.34)*_smooth((.98-t)/.365)
            dy=grid-mid
            feather=_smooth((.048*h+width-abs(dy))/(.04*h))
            dy=np.clip(dy,-width,width)*feather*arc*(fraction/(1-fraction))
            dy*=_smooth((grid-rows[0])/(.026*h))*_smooth((rows[-1]-grid)/(.026*h))
            slope=max(float(abs(np.diff(dy,axis=n)).max()) for n in (0,1))
            peak=float(abs(dy).max())
            scale=min(scale,.48/max(slope,1e-6),.012*h/max(peak,1e-6))
            fields.append((grid,cols,dy,mid))
            proofs.append(dict(view=VIEWS[i],side=sign,contact=[x0,y0],samples=int(valid.sum())))
    if scale<.35:
        raise SheetIssue("眼裂收束没有同时有效的安全步长")
    for (grid,cols,field,mid),proof in zip(fields,proofs):
        dy=field*scale
        source=grid+dy
        yy=np.floor(source).astype(int)
        blend=(source-yy)[...,None]
        patch=np.rint(old[yy,cols]*(1-blend)+old[yy+1,cols]*blend).astype(np.uint8)
        changed=(patch!=old[grid,cols]).any(2)
        if int(changed.sum())<3 or not np.any(changed&(grid<mid)) or not np.any(changed&(grid>mid)):
            raise SheetIssue("上下睑未同时参与开度配准")
        out[grid,cols]=patch
        slope=max(float(abs(np.diff(dy,axis=n)).max()) for n in (0,1))
        proof.update(peak=round(float(abs(dy).max()),3),gradient=round(slope,4),pixels=int(changed.sum()))
    if np.count_nonzero((old!=out).any(2))!=sum(p["pixels"] for p in proofs):
        raise SheetIssue("眼裂配准越过独立作用域")
    revised=Image.fromarray(out)
    after=clay_study.aperture(revised,frame)
    if after is None or not reference<=after<observed-.5/h:
        raise SheetIssue("眼裂开度未向本人参照收敛")
    return revised,dict(before=observed,after=after,target=reference,eyes=proofs,scale=round(scale,6))


def _snapshot(folder,name,data):
    path=Path(folder)/name
    if not path.exists():
        tmp=path.with_suffix(".part")
        if tmp.is_symlink():
            raise ValueError("头部构造缓存路径无效")
        tmp.write_bytes(data)
        tmp.replace(path)
    if path.is_symlink() or path.read_bytes()!=data:
        raise ValueError("头部构造原稿与已保存的文件不一致")
    return dict(file=name,sha256=sha256(data).hexdigest())


def snapshot(job,path,digest):
    """Authenticate the actual selected body stage, including new characters."""
    data=path.read_bytes()
    if path.is_symlink() or sha256(data).hexdigest()!=digest:
        raise ValueError("全身白模来源发生变化")
    info=_snapshot(job["dir"],"body-clay.png",data)
    info.update(body=job["body_id"],identity=job["body_identity"],version=1)
    try:
        with Image.open(BytesIO(data)) as original:
            rgb=original.convert("RGB")
            evidence={} if job.get("plane_registration")==1 else None
            outline={} if job.get("jaw_registration")==1 else None
            camera={} if job.get("face_frame_version")==1 else None
            frame,ratios=measure(rgb,"body",evidence=evidence,brow=brow_relief.enabled(job),
                                 outline=outline,recover=outline is not None,camera=camera)
            if outline is not None:
                info["jaw_outline"]=outline
            if evidence:
                info["anatomy"]=evidence
    except SheetIssue as exc:
        info.update(unavailable=str(exc))
    else:
        info.update(height=frame["head"],sample=ratios)
        if job.get("head_registration")==3:
            info["eye_level"]=_paired_level(rgb,frame)
            if job.get("orbit_registration")==1:
                info["orbit_axis"]=_orbit_axis(rgb,frame)
        if camera is not None:
            if cranial_vault.enabled(job):
                info["vault"] = cranial_vault.observe(rgb, frame, camera["mask"])
            axis=info.get("orbit_axis",{}).get("native")
            optical=info["face_frame"]=facial_frame.observe(rgb,frame,evidence or {},axis)
            try:
                board,meta=facial_frame.panel(rgb,frame,optical,camera["mask"])
            except SheetIssue as exc:
                info["missing_views"]=str(exc)
            else:
                info["head_views"]=dict(**_snapshot(job["dir"],"body-heads-v1.png",board),**meta)
        info["chin"]={k:frame[k] for k in ("head","width","lower","setback","profile_height")}
    return info


def initial(s):
    return (bool(s.get("body_clay")) and s.get("target")=="head" and s.get("mode")=="full"
            and "drawing_limit" in s and s.get("i")==0 and not s.get("events") and not s.get("fix")
            and not s.get("design_reference") and not s.get("local_edit") and not s.get("refine_base"))


def source(s):
    import sheet_guard
    rec=s["body_clay"]
    if (rec.get("version")!=1 or rec.get("body")!=s["body_id"] or rec.get("identity")!=s["body_identity"]
            or rec.get("file")!="body-clay.png"):
        raise ValueError("全身白模和当前角色不匹配")
    return sheet_guard.source(s,rec)


def review_source(job):
    """Extra geometry reference for the director and arbiter, never the blind critic."""
    if (job.get("head_registration") in (2,3) and job.get("target")=="head"
            and job.get("mode")=="full" and job.get("i")==0 and "drawing_limit" in job):
        if not job.get("body_clay") or not job.get("body_identity"):
            raise ValueError("头部结构复核缺少全身白模或身份参照")
        return source(job)


def head_views(job):
    """Bind a reference to this clay before any drawing request is sent."""
    if job.get("face_frame_version")!=1 or not initial(job):
        return
    record=job["body_clay"]
    if snapshot(job,source(job),record["sha256"])!=record:
        raise ValueError("头部绘制参照与全身白模实测不符")
    if panel:=record.get("head_views"):
        return Path(job["dir"])/panel["file"]


def comparison_path(job,proof):
    """Keep the numbered pair attached only to its source and exact candidate."""
    import sheet_guard
    if not proof or not (panel:=proof.get("face_board")):
        return
    if (job.get("face_frame_version")!=1 or proof["clay"]!=job["body_clay"]["sha256"]
            or proof["identity"]!=job["body_identity"]
            or panel["file"]!=f'heads-v1-{proof["candidate"]}.png'):
        raise ValueError("头部对照与当前图稿不一致")
    return sheet_guard.source(job,panel)


def review_evidence(job,candidate):
    """Measure this exact revision. No history, calibration output or opinions."""
    clay=review_source(job)
    if not clay:
        return
    record=job["body_clay"]
    if snapshot(job,clay,record["sha256"])!=record:
        raise ValueError("审图参照测量与全身白模不符")
    data=candidate.read_bytes()
    proof=dict(candidate=sha256(data).hexdigest(),clay=record["sha256"],
               identity=job["body_identity"],version=job["head_registration"])
    if record.get("sample"):
        try:
            with Image.open(BytesIO(data)) as image:
                rgb=image.convert("RGB")
                evidence={} if job.get("plane_registration")==1 else None
                outline={} if "jaw_outline" in record else None
                camera={} if "face_frame" in record else None
                frame,values=measure(rgb,"head",evidence=evidence,brow=brow_relief.enabled(job),
                                     outline=outline,body_height=record["height"],recover=outline is not None,
                                     camera=camera)
                if outline is not None:
                    proof["jaw_outline"]=[record["jaw_outline"],outline]
                if evidence:
                    proof["anatomy"]=[record["anatomy"],evidence]
                if proof["version"]==3:
                    proof["eye_levels"]=[record.get("eye_level"),_paired_level(rgb,frame)]
                    if "orbit_axis" in record:
                        proof["orbit_axes"]=[record["orbit_axis"],_orbit_axis(rgb,frame,record["height"])]
                if camera is not None:
                    axis=proof.get("orbit_axes",[{}])[-1].get("native")
                    optical=facial_frame.observe(rgb,frame,evidence or {},axis)
                    proof["face_frames"]=[record["face_frame"],optical]
                    if job.get("i") == 0 and "vault" in record:
                        proof["vault"] = [record["vault"], cranial_vault.observe(
                            rgb, frame, camera["mask"], scale=record["height"])]
                    if panel:=record.get("head_views"):
                        import sheet_guard
                        with Image.open(sheet_guard.source(job,panel)) as first:
                            try:
                                board,meta=facial_frame.panel(rgb,frame,optical,camera["mask"],
                                                              reference=record["face_frame"],first=first)
                            except SheetIssue as exc:
                                proof["missing_views"]=str(exc)
                            else:
                                name=f'heads-v1-{proof["candidate"]}.png'
                                proof["face_board"]=dict(**_snapshot(job["dir"],name,board),**meta)
        except SheetIssue as exc:
            proof.update(unavailable=str(exc))
        else:
            proof.update(heights=[record["height"],frame["head"]],levels=list(LEVELS),
                         body=record["sample"],head=values)
    else:
        proof.update(unavailable=record["unavailable"])
    return proof


def comparison(proof,index):
    note=(f"图{index}为本轮同人的全身白模，按相同视角比较真实形体，彩稿的眼线、睫毛与睑缘分开判断。"
          "分别核对内外眦位置、眼裂中段开度、睑缘弧度及眼尾走向。分清下颌截宽、侧面转折和颏底。"
          "年龄感须指出可见的眶眉、颧颌或面中下庭依据。数值接近不能证明合格，保留所有可见缺陷与否决。")
    if "heights" not in proof:
        return note+"本组无法可靠量测，仅据原图复核。"
    frames=proof.get("face_frames")
    if frames:
        note+=("正面以可见颅顶至颏底为全高。全身白模"+facial_frame.describe(frames[0])
               +"。头稿"+facial_frame.describe(frames[1])+"。")
        if all("profile" in row for row in frames):
            note+=(f'正侧鼻底转入上唇处至颏底分别占侧面头高{frames[0]["profile"]:.1%}、'
                   f'{frames[1]["profile"]:.1%}，与正面鼻小柱下缘分开判断。')
        if board:=proof.get("face_board"):
            note+=(f"图{index+1}上排为图{index}原像素头部，下排是图1三视角按同一个比例缩小的复测图。"
                   "只用来交叉判断比例与转面，眼睑、耳廓及细小缺陷仍看图1原图。")
            if "lip" in frames[0] and "lip" in board:
                a,b=frames
                native=(b["lip"]-a["lip"])*a["height"]
                small=(board["lip"]-a["lip"])*a["height"]
                note+=(f"按全身白模尺度计，唇缝到颏底高度差，头稿原图折算{native:+.2f}像素，"
                       f"缩小后独立复测{small:+.2f}像素。小于一个采样像素或方向不一致时，"
                       "需用其他可见标志交叉确认，区分五官位置、轮廓走向与曲面厚度。")
        else:
            note+="缺少可靠的等比例局部对照，请逐视角看原图。"
        if proof.get("vault") and all("native" in v for v in proof["vault"]):
            body_vault, head_vault = proof["vault"]
            note += ("全身白模"+cranial_vault.describe(body_vault)
                     +"头稿"+cranial_vault.describe(head_vault)
                     +"结合机位核对额顶与后脑，不能据截宽推算年龄。")
        note+="身材和单项比例不能代替脸部年龄感判断。"
    elif axes:=proof.get("orbit_axes"):
        if all("native" in a for a in axes) and "matched" in axes[1]:
            b,h=axes
            note+=(f'按可见颅顶到颏底计算，正面眼裂中线距顶占比（全身、头稿、头稿缩至全身尺度）'
                   f'{[b["native"]["level"],h["native"]["level"],h["matched"]["level"]]}，'
                   f'眼裂中线至唇缝占比（全身、头稿）{[a["native"]["span"] for a in axes]}。'
                   '区分眼位、眼唇间距与眉弓起伏，比例本身不能判定年龄。')
        else:
            note+='眼位缺少完整的双眼跨尺度测量，请据各视角原图复核。'
    elif proof.get("eye_levels") and all(proof["eye_levels"]):
        note+=f'正面眼裂中线距颅顶占头高比例依次为{proof["eye_levels"]}（全身白模、本次头稿）。'
    if proof.get("jaw_outline"):
        note+=jaw_profile.review_note(*proof["jaw_outline"])
    if proof.get("anatomy"):
        if frames:
            note+="核对颧弓至耳前和下颌支转向，明暗差加大不能证明体积改善。"
        else:
            note+=facial_planes.review_note(*proof["anatomy"])
        if all("brow" in a for a in proof["anatomy"]):
            depths=[a["brow"]["profile"]["depth"] for a in proof["anatomy"]]
            note+=(f"正侧眉弓至鼻根的水平投影差占侧面头高约为{depths[0]:.2%}和{depths[1]:.2%}。"
                   "再看正面与斜侧的眶缘是否连续，检查有无暗线、台阶或眼睑被牵动。此量仅描述轮廓，不推算年龄。")
    def values(part):
        row=proof[part]
        jaw="" if frames else f'五处宽{row["jaw"] or "缺测"}，'
        return jaw+f'眼裂开度{row["opening"] or "缺测"}，颏底宽{row["base"]}，正侧鼻颏投影差{row["projection"]}'
    if frames:
        return (note+f'正面下颌取样位置为{proof["levels"]}。另列原像素几何锁，头高分别为{proof["heights"]}像素。'
                f'全身白模{values("body")}。头稿{values("head")}。不以掩膜边界反推可见脸高。')
    return (note+f'两图头高分别为{proof["heights"]}像素，留意原图采样精度。各自按头高归一化，'
            f'正面自颅顶向下{proof["levels"]}处测下颌。全身白模{values("body")}。本次头稿{values("head")}。')


def _validate(frame,updated,ref,a,b,cmd):
    if (frame["mouth"]!=updated["mouth"] or abs(frame["lower"]-updated["lower"])>.001
            or abs(frame["head"]-updated["head"])>.002*frame["head"]
            or frame["profile_height"]!=updated["profile_height"]):
        raise SheetIssue("颏部配准影响头高或唇缝位置")
    if cmd["ramus"]:
        if not b["jaw"]:
            raise SheetIssue("配准后无法复核下颌截宽")
        before=np.abs(np.subtract(a["jaw"],ref["jaw"]))
        after=np.abs(np.subtract(b["jaw"],ref["jaw"]))
        if np.mean(before-after)<.35*abs(cmd["ramus"]) or np.any(after>before+.002):
            raise SheetIssue("下颌截宽未整体收敛")
    for key,axis in (("base","base"),("projection","depth")):
        old=abs(a[key]-ref[key])
        new=abs(b[key]-ref[key])
        if new>old+.002 or (cmd[axis] and (new>=old or (a[key]-b[key])*(a[key]-ref[key])<=0)):
            raise SheetIssue("颏底宽度或侧面投影偏离全身基准")


def wants_flat_base(spec,brief):
    """An adult or angular face alone does not authorize a flat mental base."""
    features=spec.get("traits",{})
    if (features.get("face_shape")!="defined" or features.get("bone")!="angular"
            or (spec.get("age") or 0)<25):
        return False
    found=False
    for clause in re.split(r"[，,；;。！!\n]",brief):
        if not re.search("颏底|下巴|颏部",clause):
            continue
        if re.search("不(?:要|得|做|压|能|宜|许|必|应|可|短平|平直)|避免|禁止|切忌|勿|拒绝|无需|圆润|尖细|尖窄|保持原|锁定",clause):
            return False
        if re.search(r"(?:颏底|下巴|颏部).{0,8}(?:短平|略平|微平|平直)|(?:短平|略平|平直)的?(?:颏底|下巴|颏部)",clause):
            found=True
    return found


def _base_curves(im,frame,*,recheck=False):
    """Independent lower envelopes. The near jaw disappears into the neck at 40°."""
    h=frame["head"]
    if h<280:
        raise SheetIssue("头部画幅不足以独立测量颏底弧度")
    samples=[]
    chin_fit._front(np.asarray(im.convert("L"),float),frame["cuts"][0],frame["tops"][0],
                    frame["profile_height"],oblique=frame["trace"]["oblique"],samples=samples)
    xs,ys=np.array(samples).T
    mid=frame["center"]
    radius=.5*frame["width"]
    # Ignore the first and last fifth of each flank. Preserve both the pole
    # and the exact endpoints used by the width measurement.
    stations=np.linspace(.34,.67,13)
    def drops(x,y,c,r,tip):
        return [round(float(np.mean(tip-np.interp(c+sign*r*stations,x,y))),4)
                for sign in (-1,1)]
    front=drops(xs,ys,mid,radius,frame["y"])
    if min(front)<(.001 if recheck else .004)*h or max(front)>.017*h or abs(front[0]-front[1])>.006*h:
        raise SheetIssue("正面颏底已平或两侧弧度证据不一致")
    mask=np.asarray(silhouette(im,im.width)[0])
    cx,top=frame["cuts"][1],frame["tops"][1]
    tip=top+frame["trace"]["oblique"]
    l,r=round(cx+.069*h),round(cx+.405*h)
    t,b=round(tip-.10*h),round(tip+.047*h)
    if l<0 or r>=im.width or b>=im.height or t<0:
        raise SheetIssue("斜侧颏底采样越界")
    band=mask[t:b,l:r]
    y=b-1-np.argmax(band[::-1],axis=0)
    x=np.arange(l,r)
    valid=(abs(y-tip)<.042*h)&(y<b-2)&(band[0]>0)
    chunks=np.flatnonzero(valid)
    edges=(np.diff(chunks)>1)|(abs(np.diff(y[chunks]))>max(3,.008*h))
    runs=[a for a in np.split(chunks,np.flatnonzero(edges)+1) if len(a)>.088*h]
    if len(runs)!=1:
        raise SheetIssue("斜侧颏底和颈前轮廓不能唯一分离")
    run=runs[0]
    # When neck and jaw meet smoothly there is no large raster jump. The
    # throat descends in the opposite direction before the first valley.
    approach=y[run[:len(run)//3]]
    throat=int(approach.argmin())
    if approach[0]-approach[throat]>.004*h:
        run=run[throat:]
    bottom=y[run].max()
    cap=run[y[run]>=bottom-.0018*h]
    if np.max(np.diff(cap),initial=0)>max(.005*h,2) or abs(bottom-tip)>.008*h:
        raise SheetIssue("斜侧颏底最低点不稳定")
    axis=float(np.median(x[cap]))
    projected=radius*cos(radians(40))
    visible=min(projected,axis-x[run[0]]-2,x[run[-1]]-axis-2)
    if visible<.56*projected or not .14*h<axis-cx<.31*h:
        raise SheetIssue("斜侧颏底可见弧长不足")
    turn=drops(x,y,axis,visible,bottom)
    if min(turn)<-.001*h or max(turn)>.023*h:
        raise SheetIssue("斜侧颏底曲率超出可靠范围")
    return [(mid,frame["y"],radius,front),(axis,float(bottom),float(visible),turn)]


def _short_base(im,frame):
    """Change curvature inside a fixed chord, using the same taper in two cameras."""
    curves=_base_curves(im,frame)
    base=np.asarray(im)
    out=base.copy()
    h=frame["head"]
    gain=float(np.clip((np.mean(curves[0][3])/h-.003)*79,.14,.46))
    records=[]
    for i,(cx,tip,r,drops) in enumerate(curves):
        l,right=int(cx-r)-2,int(cx+r)+3
        top,end=round(tip-.071*h),round(tip+.055*h)
        if l<1 or right>=im.width-1 or top<0 or end>=im.height:
            raise SheetIssue("颏底轮廓塑形超出画幅")
        y,x=np.mgrid[top:end,l:right]
        support=r*(.92 if i==0 else 1.)
        z=(x-cx)/support
        # A quintic field with zero value and derivative at both ends.
        # The central pole stays on its original row. No displacement in
        # depth, and therefore no edit in the profile camera.
        # Keep the columns used in the frontal pole estimate stationary.
        start=(abs(frame["cuts"][0]-cx)+round(.012*frame["profile_height"])+2)/support if i==0 else 0.
        if start>.25:
            raise SheetIssue("颏底中轴和锁定截面不对称")
        u=np.maximum(abs(z)-start,0)/(1-start)
        field=gain*support*(1-start)*np.sign(z)*u*np.maximum(0.,1-u*u)**2
        dy=(y-tip)/h
        dx=field*_smooth((dy+.068)/.041)*_smooth((.052-dy)/.042)
        slope=max(float(abs(np.diff(dx,axis=ax)).max()) for ax in (0,1))
        if slope>.55 or float(abs(dx).max())>.016*h:
            raise SheetIssue("颏底转折局部拉伸超限")
        src=x-dx
        k=np.floor(src).astype(int)
        f=(src-k)[...,None]
        out[y,x]=np.rint(base[y,k]*(1-f)+base[y,k+1]*f).astype("uint8")
        count=int((out[y,x]!=base[y,x]).any(axis=2).sum())
        if count<.02*h or not np.array_equal(out[y,x][dx==0],base[y,x][dx==0]):
            raise SheetIssue("颏底塑形缺少独立作用")
        records.append(dict(view=VIEWS[i],center=cx,tip=tip,radius=r,before=drops,
                            pixels=count,gradient=round(slope,5),box=[l,top,right,end]))
    candidate=Image.fromarray(out)
    new,read=measure(candidate,"head")
    if (any(new[k]!=frame[k] for k in ("mouth","profile_height","setback","cuts","tops"))
            or abs(new["head"]-h)>.45 or abs(frame["width"]-new["width"])>.40
            or not np.array_equal(base[:,frame["side"]:],out[:,frame["side"]:])):
        raise SheetIssue("颏底转折牵连锁定截宽、头高或侧面投影")
    for i,(cx,tip,r,drops) in enumerate(_base_curves(candidate,new,recheck=True)):
        row=records[i]
        if (abs(cx-row["center"])>.009*h or abs(tip-row["tip"])>1.
                or abs(r-row["radius"])>.009*h or max(np.subtract(drops,row["before"]))>.5
                or np.mean(drops)>=np.mean(row["before"])-(.12 if i else .48)):
            raise SheetIssue(VIEWS[i]+"颏底弧度没有独立收敛")
        row["after"]=drops
    return candidate,new,read,dict(gain=round(gain,5),views=records)


def _maturity_supported(spec,plan):
    # Prior estimates can request a different construction, never an approval.
    traits=spec.get("traits",{})
    target=spec.get("age") or 0
    evidence=plan.get("maturity") or {}
    ages=evidence.get("ages") or []
    return (traits.get("bone")=="angular" and traits.get("face_shape")=="defined"
            and plan.get("version")==1 and plan.get("source") and plan.get("body")
            and len(set(plan.get("hashes",[])))==2 and target>=26 and evidence.get("target")==target
            and len(ages)==2 and all(type(a) is int and target-a>=5 for a in ages)
            and "颧颌" in evidence.get("regions",[]) and len(set(evidence["regions"]))>=2
            and (plan.get("actions",{}).get("成年骨相",{}).get("variant")==2
                 or (plan.get("actions",{}).get("成年骨相",{}).get("variant")==3
                     and all(k in evidence["regions"] for k in ("眶眉","面中下庭"))
                     and _low_orbits(evidence.get("levels")))))


def _orbit_level(im,frame):
    pts=[]
    gap=clay_study.aperture(im,frame,samples=pts)
    if not gap or len(pts)<18:
        raise SheetIssue("双眼缺少独立的纵向眼裂测量")
    samples=np.array(pts)
    a,b=np.median(samples[:,1:],axis=0)
    level=(.5*(a+b)-frame["tops"][0])/frame["head"]
    return float(level),gap,samples


def _paired_level(im,frame):
    """Both eyes must support the vertical anchor, including at body resolution."""
    try:
        level,_,pts=_orbit_level(im,frame)
    except SheetIssue:
        return
    return _bilateral_level(frame,level,pts)


def _bilateral_level(frame,level,pts):
    levels=[]
    for side in (-1,1):
        eye=pts[(pts[:,0]-frame["center"])*side>0]
        if len(eye)<8:
            return
        levels.append((np.median(eye[:,1:],axis=0).mean()-frame["tops"][0])/frame["head"])
    if abs(levels[0]-levels[1])<=.015 and .50<=level<=.62:
        return round(level,6)


def _visible_axis(im,frame):
    """Use colour transitions at both poles, independent of mask dilation."""
    level,_,pts=_orbit_level(im,frame)
    if not _bilateral_level(frame,level,pts):
        raise SheetIssue("左右眼位不同步或超出定位范围")
    crown,height=jaw_profile._poles(np.asarray(im),frame)
    y=np.median(pts[:,1:],axis=0).mean()
    sides=[]
    for sign in (-1,1):
        eye=pts[(pts[:,0]-frame["center"])*sign>0]
        local=np.median(eye[:,1:],axis=0).mean()
        sides.append(round(float(np.mean((local-crown)/height)),6))
    result=dict(height=round(float(height.mean()),4),sides=sides,
                level=round(float(np.mean((y-crown)/height)),6))
    if "mouth" in frame:
        result["span"]=round(float(np.mean((frame["mouth"]-y)/height)),6)
    return result


def _orbit_axis(im,frame,scale=None):
    axis={}
    try:
        axis["native"]=_visible_axis(im,frame)
        if scale is not None:
            axis["matched"]=_visible_axis(*jaw_profile.matched_view(im,frame,scale))
    except SheetIssue as exc:
        axis["unavailable"]=str(exc)
    return axis


def _axis_errors(body,axis):
    ref=body["orbit_axis"]
    if "native" not in ref or "matched" not in axis:
        raise SheetIssue(ref.get("unavailable") or axis.get("unavailable") or "跨尺度眼位证据不完整")
    b=ref["native"]
    n,m=axis["native"],axis["matched"]
    # Signed upward travel. A lift increases eye-to-mouth distance.
    return np.array([n["level"]-b["level"],b["span"]-n["span"],m["level"]-b["level"],
                     *np.subtract(n["sides"],b["sides"]),*np.subtract(m["sides"],b["sides"])])


def _axis_goal(body,axis,frame,level):
    errors=_axis_errors(body,axis)
    tol=max(.008,1.5/body["height"])
    # A disagreement with the legacy raster lock can trigger a check near
    # the resolution boundary. It cannot prescribe the amount or direction.
    if max(abs(errors[:3]))<=tol:
        raster=level-body["eye_level"] if level and body.get("eye_level") else 0.
        if (not tol<abs(raster)<=.044 or raster*errors[0]<=0
                or min(abs(errors[:2]))<.008):
            return
    if (not level or np.any(errors*errors[0]<=0) or
            abs(errors[0]-errors[2])>tol or np.max(abs(errors[:3]))>.044):
        raise SheetIssue("两侧眼位、同尺度复测或眼唇间距不支持同向移动")
    # One rigid integer translation. Minimize the worst of the three
    # independent measurements, without letting either eye drift farther.
    h=frame["head"]
    travel=np.arange(-int(.031*h),int(.048*h)+1)
    remaining=np.abs(errors-travel[:,None]/axis["native"]["height"])
    eligible=(abs(travel)>=.008*h)&np.all(remaining<abs(errors),axis=1)
    if not eligible.any():
        raise SheetIssue("无可同时改善两侧眼位与眼唇间距的整像素位移")
    worst=remaining[eligible,:3].max(axis=1)
    amount=travel[eligible][np.argmin(worst)]
    return float(level-amount/h)


def _lid_contacts(im,frame):
    import medial_lid
    import sheet_landmarks
    gray=medial_lid.gray(im)
    points=[]
    for i,(cx,top) in enumerate(zip(frame["cuts"],frame["tops"])):
        for sign in ((1,-1) if not i else (1,)):
            eye=sheet_landmarks._eye(gray,(cx,top,frame["head"]),i,sign)
            points.extend(tuple(eye[k]) for k in ("tip","meeting"))
    return points


def _temple_plateau(projection,contacts,cx,h,amount):
    """Translate the measured commissure rigidly. Keep the ear-side boundary fixed."""
    if projection not in (1,2) or len(contacts)!=2:
        raise SheetIssue("近眼缺少一对独立的睑缘标志")
    boundary,span=(-.167,.081) if projection==1 else (.038,.085)
    edge=(min(x for x,y in contacts)-cx-max(2,round(.006*h))-1)/h
    width=min(span,edge-boundary)
    # Smoothstep's steepest derivative is 1.5. Reject a narrow transition
    # instead of encroaching on the preauricular area or shearing the rim.
    if width<=0 or 1.5*abs(amount)>.58*h*width:
        raise SheetIssue("眼角至耳前的可用宽度不足以平顺过渡")
    return boundary,width


def _orbit_lift(im,frame,goal=.549,*,paired=False,contact_registration=False):
    """One bounded fit on independent clay. Protect contacts and remeasure all views."""
    level,gap,pts=_orbit_level(im,frame)
    h=frame["head"]
    if paired and (not _paired_level(im,frame) or not .50<=goal<=.62 or abs(level-goal)>.044):
        raise SheetIssue("眉眼参照缺少稳定双侧证据或偏差过大")
    amount=round(float(np.clip((level-goal)*h,-.031*h if paired else 0,.048*h)))
    if abs(amount)<.008*h or h<320 or level>.62:
        raise SheetIssue("眶眉高度已合适或超出可测范围")
    contacts=_lid_contacts(im,frame)
    base=np.asarray(im)
    out=base.copy()
    w=im.width
    boxes=[]
    for i,(cx,top) in enumerate(zip(frame["cuts"],frame["tops"])):
        l=0 if i==0 else round((cx+frame["cuts"][i-1])/2)
        r=w if i==2 else round((cx+frame["cuts"][i+1])/2)
        t=round(top+.146*h);b=round(top+.747*h)
        if t<0 or b>=im.height-1:raise SheetIssue("眶眉定位越界")
        y,x=np.mgrid[t:b,l:r]
        v=(y-top)/h
        # Inverse map. Rigid translation across both orbits, with C1
        # transitions over the neurocranium and along the nasal bridge.
        dy=amount*_smooth((v-.15)/(.275-amount/h))*_smooth((.744-v)/(.085+max(0,amount)/h))
        # Isolate the temples from the external auditory landmarks.
        u=(x-cx)/h
        transition={}
        if i==0:
            gate=_smooth((.334-abs(u))/.020)
        elif paired and contact_registration:
            left,width=_temple_plateau(i,contacts[2*i+2:2*i+4],cx,h,amount)
            gate=_smooth((u-left)/width)
            transition=dict(temple_stop=round(cx+left*h,3),
                            rigid_start=round(cx+(left+width)*h,3))
        elif i==1:
            gate=_smooth((u+.167)/.081)
        else:
            gate=_smooth((u-.038)/.085)
        dy*=gate
        if np.max(abs(np.diff(dy,axis=0)))>.58:raise SheetIssue("眶眉投影伸缩过大")
        src=y+dy
        k=np.floor(src).astype(int)
        f=(src-k)[...,None]
        out[y,x]=np.rint(base[k,x]*(1-f)+base[k+1,x]*f).astype("uint8")
        boxes.append(dict(box=[l,t,r,b],pixels=int(np.any(base[y,x]!=out[y,x],axis=2).sum()),
                          **transition))
    candidate=Image.fromarray(out)
    for x,y in contacts:
        pad=max(2,round(h*.006))
        if (x<pad or x+pad>=w or y-amount<pad or y+pad>=im.height or
                not np.array_equal(out[y-amount-pad:y-amount+pad+1,x-pad:x+pad+1],
                                   base[y-pad:y+pad+1,x-pad:x+pad+1])):
            raise SheetIssue("眼角接触区进入颞侧过渡带")
    new,ratios=measure(candidate,"head")
    after,ap,track=_orbit_level(candidate,new)
    if (new!=frame or (after-level)*amount>=0 or ap!=gap or
            (paired and (abs(after-goal)>=abs(level-goal) or not _paired_level(candidate,new))) or
            not np.array_equal(track,pts-[0,amount,amount])):
        raise SheetIssue("眶眉配准改变眼裂或鼻颏标志")
    if _lid_contacts(candidate,new)!=[(x,y-amount) for x,y in contacts]:
        raise SheetIssue("三视角睑缘端点未同步移动")
    return candidate,ratios,dict(views=boxes,before=level,after=after,goal=goal,
                                lift=amount,opening=gap,contacts=contacts)

def orbit_history(peer,events):
    """Check actual recurring low orbits after the prior plane fit, not just estimates."""
    if not _maturity_supported(peer["spec"],peer.get("head_calibration",{})):
        return
    assembly=peer.get("head_assembly",{})
    if not assembly.get("planes") or assembly.get("outside")!=0:
        return
    import sheet_guard
    levels=[]
    try:
        verify(peer,events[0]["file"],events[0]["hash"])
        for event in events:
            path=sheet_guard.source(peer,dict(file=event["file"],sha256=event["hash"]))
            with Image.open(path) as original:
                im=original.convert("RGB")
            frame,_=measure(im,"head")
            level,_,_=_orbit_level(im,frame)
            levels.append(round(level,5))
    except (ValueError,SheetIssue,OSError,KeyError,TypeError):
        return
    if _low_orbits(levels):
        return levels


def _low_orbits(levels):
    return (isinstance(levels,list) and len(levels)==2
            and all(type(x) in (int,float) and .565<=x<=.62 for x in levels)
            and abs(levels[0]-levels[1])<.008)


def retained_orbit(peer,events):
    """Confirm an earlier geometric improvement before reusing the solver once."""
    import sheet_guard
    plan=peer.get("head_calibration",{})
    previous=plan.get("maturity",{})
    if (previous.get("retained") or not _maturity_supported(peer["spec"],plan)
            or plan["actions"]["成年骨相"]["variant"]!=3):
        return
    first,second=events
    try:
        receipt=verify(peer,first["file"],first["hash"])
        if receipt.get("outside")!=0 or not receipt.get("orbit") or not receipt.get("planes"):
            return
        raw=sheet_guard.source(peer,receipt["raw"])
        measured=[]
        for path in (raw,*(sheet_guard.source(peer,dict(file=e["file"],sha256=e["hash"])) for e in events)):
            with Image.open(path) as original:
                im=original.convert("RGB")
            frame,ratios=measure(im,"head")
            level,_,_=_orbit_level(im,frame)
            measured.append(level)
        before,*after=measured
        orbit=receipt["orbit"]
        if (not .565<=before<=.62 or abs(before-orbit["before"])>.002
                or abs(after[0]-orbit["after"])>.002 or abs(after[1]-after[0])>.003
                or any(abs(v-.549)>.004 or before-v<.008 for v in after)):
            return
        return dict(raw=receipt["raw"]["sha256"],levels=[round(v,5) for v in measured])
    except (ValueError,SheetIssue,OSError,KeyError,TypeError):
        return


def _planes(im,frame):
    """Project one shallow cheek/ramus relief into the visible clay cameras.

    The transverse displacement changes the projected support. The view-normal
    displacement is shaded with the change in Lambertian diffuse light. Jaw
    outline and the measured lid, ear and lip protections are held separately.
    """
    import sheet_landmarks
    from PIL import ImageFilter
    h=frame["head"]
    base=np.asarray(im)
    out=base.copy()
    gray=np.asarray(im.convert('L').filter(ImageFilter.GaussianBlur(.9)),float)
    samples=[]
    opening=clay_study.aperture(im,frame,samples=samples)
    if h<280 or not opening:
        raise SheetIssue("颧峰塑形缺少稳定的双眼下睑参照")
    bottom=max(point[2] for point in samples)
    gray_edge=np.maximum(abs(np.gradient(gray,axis=0)),abs(np.gradient(gray,axis=1)))
    marks=[]
    for i,yaw in enumerate((0,40,90)):
        cx,top=frame["cuts"][i],frame["tops"][i]
        c,s=cos(radians(yaw)),sin(radians(yaw))
        for sign in ((1,-1) if i==0 else (1,)):
            camera=(cx,top,h)
            eye=sheet_landmarks._eye(gray,camera,i,sign)
            ear=sheet_landmarks._ear(gray,camera,i,sign)
            ex,ey=eye["meeting"]
            ax,ay=ear["tragus"]
            if (ex-ax)*sign<.031*h or not .43<(ey-top)/h<.66:
                raise SheetIssue(VIEWS[i]+"外眦和耳屏无法共同定位颧弓")
            lower=top+max(.65*h,bottom-frame["tops"][0]+.018*h)
            center=top+.70*h+.10*(ey-(.537*h+top))

            def project(lateral,depth):
                return cx+sign*h*(-c*lateral+s*depth)

            l,r=sorted((round(project(.32,.026)),round(project(.076,.316))))
            t,b=round(top+.612*h),round(top+.913*h)
            if l<4 or r>=im.width-4 or b>=im.height or t<1:
                raise SheetIssue("成年颧颌定位范围超出机位")
            y,x=np.mgrid[t:b,l:r]
            # Sweep from the malar prominence towards the root of the arch.
            phase=((x-project(.212,.237))*sign/h)/(.082*c+.115*s)
            normal=(y-center)/h-.025*phase
            crest=np.exp(-.62*phase**2)
            malar=crest*(.009*np.exp(-.5*(normal/.044)**2)-.0065*np.exp(-.5*((normal-.084)/.058)**2))
            near=(x-project(.217,.130))*sign/h
            jaw=(y-top)/h-.838-.39*near
            angle=.0068*np.exp(-.5*((near/.061)**2+(jaw/.047)**2))
            weight=_smooth(np.minimum(x-l,r-1-x)/(.067*h))
            weight*=_smooth(np.minimum(y-t,b-1-y)/(.051*h))
            weight*=_smooth(((x-ax)*sign-.041*h)/(.043*h))
            weight*=_smooth((y-lower)/(.046*h))
            if i==0:
                weight*=_smooth((abs(x-cx)-.103*h)/(.055*h))
            else:
                weight*=_smooth(((.133 if i==1 else .274)*h-(x-cx))/(.06*h))
            # Keep the mandibular contour, ear seam and nasal boundary intact.
            edges=Image.fromarray(np.uint8(gray_edge[t:b,l:r]>3)*255)
            width=2*max(2,round(.009*h))+1
            edges=edges.filter(ImageFilter.MaxFilter(width)).filter(ImageFilter.GaussianBlur(.012*h))
            weight*=_smooth(1-np.asarray(edges)/160)
            upper=(abs(phase)<.77)&(normal>-.035)&(normal<-.005)&(weight>.42)
            cheek=(abs(phase)<.77)&(normal>.025)&(normal<.067)&(weight>.42)
            if min(upper.sum(),cheek.sum())<.00045*h*h:
                raise SheetIssue(VIEWS[i]+"颧峰两侧缺少可量测的区域")

            def contrast(value):
                return float(value[upper].mean()-value[cheek].mean())

            old=contrast(gray[y,x])
            # A soft bound on relative relief, never a grading criterion.
            gain=float(np.clip((15.-old)/10.,0.,1.))
            if gain<.13:
                continue
            radial=.54*malar+.79*angle
            depth=.84*malar+.43*angle
            dx=gain*sign*h*(s*depth-c*radial)*weight
            if max(abs(np.diff(dx,axis=a)).max() for a in (0,1))>.29 or abs(dx).max()>.009*h:
                raise SheetIssue("颧颌投影梯度过大")
            gy,gx=np.gradient(radial*s+depth*c,1/h)
            shade=(.69*gy+.15*gx+.71)/np.sqrt(1+gx*gx+gy*gy)-.71
            value=np.clip(gain*74*shade,-12.,12.)*weight
            source=x-dx
            left=np.floor(source).astype(int)
            fac=(source-left)[...,None]
            warped=base[y,left]*(1-fac)+base[y,left+1]*fac
            patch=np.rint(warped+value[...,None]).clip(0,255).astype("uint8")
            if not np.array_equal(patch[weight==0],base[y,x][weight==0]):
                raise SheetIssue("颧颌塑形越过保护边界")
            after=contrast(patch.mean(axis=2))
            if after<old+.4 or after>old+14.:
                raise SheetIssue(VIEWS[i]+"颧峰转面没有稳定的明暗支撑")
            out[y,x]=patch
            marks.append(dict(view=VIEWS[i],side=sign,corner=[ex,ey],tragus=[ax,ay],
                              box=[l,t,r,b],before=round(old,3),after=round(after,3),
                              peak=round(float(abs(dx).max()),3),gain=round(gain,4),
                              pixels=int((base[y,x]!=patch).any(axis=2).sum())))
    if not marks:
        raise SheetIssue("当前颧弓已有明确转面")
    if int((base!=out).any(axis=2).sum())!=sum(m["pixels"] for m in marks):
        raise SheetIssue("颧颌重建区域重叠")
    return Image.fromarray(out),marks


def _combined_area(original,prior,current,views):
    """Account for edits that share skin, including pixels restored to the input."""
    start,old,new=map(np.asarray,(original,prior,current))
    previous=(old!=start).any(axis=2)
    step=(old!=new).any(axis=2)
    inside=np.zeros_like(step)
    for row in views:
        l,t,r,b=row["box"]
        if not (0<=l<r<=step.shape[1] and 0<=t<b<=step.shape[0]):
            raise SheetIssue("塑形记录越出画幅")
        if step[t:b,l:r].sum()!=row["pixels"] or np.any(inside[t:b,l:r]&step[t:b,l:r]):
            raise SheetIssue("局部塑形记录与实际像素不符")
        inside[t:b,l:r]=True
    if np.any(step&~inside):
        raise SheetIssue("局部塑形越过已声明的边界")
    shared=step&previous
    restored=int((new[shared]==start[shared]).all(axis=1).sum())
    return dict(overlap=int(shared.sum()),restored=restored,
                union=int(previous.sum()+(step&~previous).sum())-restored)


def _baseline(im, frame, move, body, original):
    """Reproduce the old displacement from the very same unmodified source."""
    candidate,records=_mandible(im,frame,move)
    outline={}
    updated,values=measure(candidate,"head",outline=outline,body_height=body["height"])
    _validate(frame,updated,body["sample"],original,values,move)
    return candidate,records,updated,values,outline


def register(data,body,spec,*,brief="",calibration=None,version=1,contact_registration=False,plane_feedback=False):
    """Use deterministic transfers from the original source. Axes can decline independently."""
    receipt=dict(source=body["sha256"],raw=sha256(data).hexdigest(),version=version,deferred={})
    if not body.get("sample"):
        receipt["deferred"]["frame"]=body["unavailable"]
        return data,receipt
    with Image.open(BytesIO(data)) as original:
        if ("A" in original.getbands() or "transparency" in original.info) and original.convert("RGBA").getchannel("A").getextrema()!=(255,255):
            raise SheetIssue("透明图层无法配准")
        im=original.convert("RGB")
    ref=body["sample"]
    reference=body.get("jaw_outline")
    outline={} if reference is not None else None
    frame,a=measure(im,"head",outline=outline,body_height=body["height"],recover=outline is not None)
    receipt.update(before=a,reference=ref)
    output=im
    cmd=plan(ref,a,body["height"])
    adjusted=a
    if reference is not None and cmd["ramus"]:
        receipt["jaw_outline"]=dict(before=outline)
        prior=station_plan(cmd,ref,a,body["height"]) or cmd
        try:
            local=jaw_profile.solve(cmd,reference,outline,body["height"],LEVELS)
        except SheetIssue as exc:
            receipt["deferred"]["stations"]=str(exc)
            local=None
        # A rejected optical fit cannot fall back to the same mask expansion.
        # Keep independent base and sagittal corrections available.
        cmd=dict(cmd,ramus=0.)
    else:
        local=station_plan(cmd,ref,a,body["height"]) if version in (2,3) else None
    for move in ([local] if local else [])+([cmd] if any(cmd.values()) else []):
        try:
            candidate,records=_mandible(im,frame,move)
            check={} if reference is not None and move["ramus"] else None
            updated,b=measure(candidate,"head",outline=check,body_height=body["height"])
            _validate(frame,updated,ref,a,b,move)
            if check is not None:
                delta=jaw_profile.validate(reference,outline,check,body["height"])
                audit=receipt["jaw_outline"]
                try:
                    baseline=_baseline(im,frame,prior,body,a)
                    choice=jaw_profile.compare(reference,outline,baseline[-1],check,body["height"])
                except SheetIssue as exc:
                    audit["baseline_unavailable"]=str(exc)
                else:
                    audit["comparison"]=choice
                    if choice["retained"]:
                        candidate,records,updated,b,check=baseline
                        move=prior
                audit.update(after=check,proposal_errors=delta)
        except SheetIssue as exc:
            receipt["deferred"]["stations" if move is local else "jaw"]=str(exc)
        else:
            receipt.update(solve=move,views=records)
            output,adjusted,frame=candidate,b,updated
            break
    if wants_flat_base(spec,brief):
        try:
            candidate,updated,b,shape=_short_base(output,frame)
            # Reuse the pre-edit camera so subpixel variation in the pole
            # estimate cannot masquerade as changed ramus widths.
            mask=np.asarray(silhouette(candidate,candidate.width)[0])
            if sections(mask,frame)!=adjusted["jaw"] or b["opening"]!=adjusted["opening"]:
                raise SheetIssue("颏底调整影响下颌或眼裂复测")
            if reference is not None and (audit:=receipt.get("jaw_outline")) and audit.get("after"):
                observed=jaw_profile.observe(candidate,mask,updated,LEVELS,scale=body["height"])
                change=jaw_profile.residual(reference,observed)-jaw_profile.residual(reference,audit["after"])
                if np.max(abs(change))*frame["head"]>.5:
                    raise SheetIssue("颏底塑形牵动了下颌的双尺度截宽")
                audit["after"]=observed
        except SheetIssue as exc:
            receipt["deferred"]["chin"]=str(exc)
        else:
            shape.update(_combined_area(im,output,candidate,shape["views"]))
            receipt["chin_form"]=shape
            output,frame,adjusted=candidate,updated,b
    current,target=adjusted["opening"],ref["opening"]
    if (spec.get("traits",{}).get("eye_shape") in ("phoenix","narrow","almond")
            and current and target and .004<current-target<.024 and current<1.5*target):
        try:
            candidate,read=_opening(output,frame,target,current)
            newframe,b=measure(candidate,"head")
            if newframe!=frame or any(adjusted[k]!=b[k] for k in b if k!="opening"):
                raise SheetIssue("眼裂调整牵连下脸或轮廓")
        except SheetIssue as exc:
            receipt["deferred"]["opening"]=str(exc)
        else:
            output,adjusted=candidate,b
            receipt.update(aperture=read)
    receipt["after"]=adjusted
    # Legacy jobs replay their original joint action. New paired jobs fit
    # section relief from a measured deficit independently of age votes,
    # successful orbit corrections and the exhausted-action counter.
    anatomy=body.get("anatomy") if version==3 else None
    if not anatomy and _maturity_supported(spec,calibration or {}):
        try:
            candidate,planes=_planes(output,frame)
            reported,ratios=measure(candidate,"head")
            if reported!=frame or ratios!=adjusted:
                raise SheetIssue("颧颌重建牵连既有外轮廓、唇缝或眼裂")
        except SheetIssue as exc:
            receipt["deferred"]["planes"]=str(exc)
        else:
            receipt["planes"]=dict(views=planes,source=calibration["source"],
                                   **_combined_area(im,output,candidate,planes))
            output=candidate
        if version!=3 and calibration["actions"]["成年骨相"]["variant"]==3:
            try:
                candidate,ratios,orbit=_orbit_lift(output,frame)
                if ratios!=adjusted:
                    raise SheetIssue("眶眉位置调整影响已校准的眼裂、颏底或下颌")
                orbit.update(_combined_area(im,output,candidate,orbit["views"]))
            except SheetIssue as exc:
                receipt["deferred"]["orbit"]=str(exc)
            else:
                receipt["orbit"]=orbit
                output=candidate
    if version==3 and (body.get("eye_level") or "orbit_axis" in body):
        level=_paired_level(output,frame)
        goal=body.get("eye_level")
        try:
            if "orbit_axis" in body:
                axis=_orbit_axis(output,frame,body["height"])
                receipt["orbit_axis"]=dict(before=axis)
                goal=_axis_goal(body,axis,frame,level)
                receipt["orbit_axis"]["goal"]=goal
            elif not level or abs(level-goal)<=max(.008,1.5/body["height"]):
                goal=None
            if goal is not None:
                candidate,ratios,orbit=_orbit_lift(output,frame,goal,paired=True,
                                                   contact_registration=contact_registration)
                if ratios!=adjusted:
                    raise SheetIssue("眶眉配准牵连颏底、下颌或眼裂")
                if "orbit_axis" in body:
                    after=_orbit_axis(candidate,frame,body["height"])
                    if np.any(abs(_axis_errors(body,after))>=abs(_axis_errors(body,axis))):
                        raise SheetIssue("移动后复测未同时改善左右眼位与眼唇间距")
                    receipt["orbit_axis"]["after"]=after
                orbit.update(_combined_area(im,output,candidate,orbit["views"]),anchor=body["sha256"])
                receipt["orbit"]=orbit
                output=candidate
        except SheetIssue as exc:
            receipt["deferred"]["orbit"]=str(exc)
    if anatomy and facial_planes.authorized(spec):
        try:
            candidate,form=facial_planes.fit(output,frame,anatomy,feedback=plane_feedback)
            evidence={}
            updated,b=measure(candidate,"head",evidence=evidence)
            if updated!=frame or b!=adjusted:
                raise SheetIssue("颧颌转面改变既有轮廓、唇缝或眼裂")
            if anatomy.get("lower"):
                try:
                    old=facial_planes.lower_face(output,frame)
                except SheetIssue:
                    # An unobservable lower face cannot be used as a target.
                    form["lower_unavailable"]=True
                else:
                    if old!=evidence.get("lower"):
                        raise SheetIssue("颧颌转面改变了鼻唇标志")
                    form["lower"]=old
            form.update(_combined_area(im,output,candidate,form["views"]),
                        source=body["sha256"],method="paired-sections-v2" if plane_feedback else "paired-sections-v1")
        except SheetIssue as exc:
            receipt["deferred"]["planes"]=str(exc)
        else:
            receipt["planes"]=form
            output=candidate
    if output is im:
        return data,receipt
    # A contact measurement may quantise differently after a subpixel change
    # in head height. It must still obey the existing one-pixel drift bound.
    if a["opening"] and target:
        clay_study.check_opening(dict(measured=a["opening"],opening=target),adjusted["opening"],frame["head"])
    count=int((np.asarray(output)!=np.asarray(im)).any(axis=2).sum())
    # Width and base curvature intentionally share the same chord. Count
    # their final union, retaining separate per-operation receipts.
    expected=sum(q["changed"] for q in receipt.get("views",[]))
    if receipt.get("chin_form"):
        expected=receipt["chin_form"]["union"]
    expected+=sum(q["pixels"] for q in receipt.get("aperture",{}).get("eyes",[]))
    if planes:=receipt.get("planes"):
        expected+=sum(q["pixels"] for q in planes["views"])-planes["overlap"]-planes["restored"]
    if orbit:=receipt.get("orbit"):
        expected+=sum(q["pixels"] for q in orbit["views"])-orbit["overlap"]-orbit["restored"]
    if count!=expected:
        raise SheetIssue("眼部和下颌改动越过独立边界")
    receipt.update(changed=count,outside=0)
    dst=BytesIO()
    output.save(dst,format="PNG")
    return dst.getvalue(),receipt


def _fit_brow(raw,registered,body,receipt):
    """Finish after independent eyelid/ear construction, without redoing either."""
    reference=body["anatomy"]["brow"]
    with Image.open(BytesIO(registered)) as src:
        im=src.convert("RGB")
    evidence={}
    frame,ratios=measure(im,"head",evidence=evidence,brow=True)
    if ratios!=receipt.get("after",receipt["before"]) or "brow" not in evidence:
        raise SheetIssue(evidence.get("missing_brow","眉弓配准前标志与已记录首稿不符"))
    level=_paired_level(im,frame)
    if "orbit_axis" in body:
        error=max(abs(_axis_errors(body,_orbit_axis(im,frame,body["height"]))[:3]))
    else:
        error=abs(level-body["eye_level"]) if level and body.get("eye_level") else float("inf")
    if error>max(.008,1.5/body["height"]):
        raise SheetIssue("眼位尚未对齐全身白模，保留已有局部构造")
    candidate,proof=brow_relief.fit(im,frame,level,reference,body["chin"]["profile_height"],
                                    before=evidence["brow"])
    updated={}
    new,new_ratios=measure(candidate,"head",evidence=updated)
    if (new!=frame or ratios!=new_ratios or updated.get("lower")!=evidence.get("lower")
            or updated.get("sections")!=evidence.get("sections")
            or not np.array_equal(_orbit_level(im,frame)[2],_orbit_level(candidate,new)[2])):
        raise SheetIssue("眉弓配准牵连眼位、下颌、鼻唇或颧颊")
    with Image.open(BytesIO(raw)) as original:
        proof.update(_combined_area(original.convert("RGB"),im,candidate,proof["views"]))
    proof.update(source=body["sha256"],input=sha256(registered).hexdigest(),outside=0)
    previous=proof["union"]-sum(q["pixels"] for q in proof["views"])+proof["overlap"]+proof["restored"]
    if previous!=receipt.get("changed",0):
        raise SheetIssue("眉弓配准前的局部改动无法复算")
    dst=BytesIO()
    candidate.save(dst,format="PNG")
    receipt.update(brow=proof,changed=proof["union"],outside=0,after=ratios)
    return dst.getvalue()


def _fit_vault(raw, registered, body, receipt, pre_detail):
    """Last isolated pass. Do not reuse an edited silhouette as the target."""
    reference = body["vault"]
    if "native" not in reference:
        raise SheetIssue(reference.get("unavailable", "全身白模缺少完整的颅顶截面"))
    with Image.open(BytesIO(registered)) as src:
        im = src.convert("RGB")
    camera, anatomy = {}, {}
    frame, ratios = measure(im, "head", camera=camera, evidence=anatomy, brow=True)
    if ratios != receipt.get("after", receipt["before"]):
        raise SheetIssue("颅顶调整前既有眼裂或下颌证据发生变化")
    height = body["height"]
    before = cranial_vault.observe(im, frame, camera["mask"], scale=height)
    plan = cranial_vault.solve(reference, before, height)
    result, views = cranial_vault._warp(im, frame, camera["mask"], plan)
    updated, evidence = {}, {}
    new, values = measure(result, "head", camera=updated, evidence=evidence, brow=True)
    # 'side' is the gutter column between cameras, not a landmark.
    if (dict(new, side=frame["side"]) != frame or values != ratios or evidence != anatomy
            or _lid_contacts(result, new) != _lid_contacts(im, frame)):
        raise SheetIssue("颅顶过渡牵动眉弓、眼角、颧颊或下脸标志")
    after = cranial_vault.observe(result, new, updated["mask"], scale=height)
    errors = cranial_vault.validate(reference, before, after, height)
    with Image.open(BytesIO(raw)) as src:
        area = _combined_area(src.convert("RGB"), im, result, views)
    # The vertical orbit adjustment already resamples the forehead. Its
    # transition is shared skin, unlike constructed canthi, ears and brows.
    with Image.open(BytesIO(pre_detail)) as src:
        local = np.any(np.asarray(src.convert("RGB")) != np.asarray(im), axis=2)
    if np.any(local & np.any(np.asarray(im) != np.asarray(result), axis=2)):
        raise SheetIssue("颅顶调整与眉眼或耳部局部造型重叠")
    if (area["overlap"] and not receipt.get("orbit")) or (
            area["union"] != receipt.get("changed", 0) + sum(v["pixels"] for v in views)
            - area["overlap"] - area["restored"]):
        raise SheetIssue("颅顶与眶眉过渡区的实际改动无法复算")
    proof = dict(before=before, after=after, errors=errors, plan=plan, views=views,
                 input=sha256(registered).hexdigest(), source=body["sha256"], outside=0, **area)
    dst = BytesIO()
    result.save(dst, format="PNG")
    receipt.update(vault=proof, changed=area["union"], outside=0)
    return dst.getvalue()


def archive(job,filename,data):
    if not initial(job) or Path(filename).name!=filename:
        raise ValueError("头部配准仅用于独立头部白模首稿")
    return _snapshot(job["dir"],Path(filename).stem+"-artist.png",data)


def build(job,filename,data,*,reject=""):
    """Archive the artist output; never recursively fit a repair or approved head."""
    if not initial(job):
        raise ValueError("头部配准仅用于独立头部白模首稿")
    src=source(job)
    body=job["body_clay"]
    # Re-derive authority from bytes. Do not use edited ratios on recovery.
    if snapshot(job,src,body["sha256"])!=body:
        raise ValueError("全身白模比例与原文件不符")
    raw=archive(job,filename,data)
    version=job.get("head_registration",1)
    try:
        if reject:
            raise SheetIssue(reject)
        out,receipt=register(data,body,job["spec"],brief=job.get("brief",""),
                             calibration=job.get("head_calibration"),version=version,
                             contact_registration=job.get("contact_registration")==1,
                             plane_feedback=job.get("plane_feedback")==1)
    except SheetIssue as exc:
        out=data
        receipt=dict(version=version,source=body["sha256"],deferred=dict(frame=str(exc)))
    pre_detail = out
    plan=job.get("head_calibration") or {}
    if job.get("construction_registration")==1 and plan.get("confirmed_by") and not reject:
        import draft_contact
        try:
            out=draft_contact.construct(data,out,receipt,plan,
                                        canthus=job.get("canthus_registration")==1,
                                        corner_join=job.get("corner_join")==1,
                                        sections=job.get("cartilage_registration",0))
        except SheetIssue as exc:
            receipt.pop("construction",None)
            receipt["deferred"]["construction"]=str(exc)
    if brow_relief.enabled(job) and "before" in receipt and not reject:
        anatomy=body.get("anatomy",{})
        if anatomy.get("brow"):
            try:
                out=_fit_brow(data,out,body,receipt)
            except SheetIssue as exc:
                receipt["deferred"]["brow"]=str(exc)
        else:
            receipt["deferred"]["brow"]=anatomy.get("missing_brow","全身白模无法可靠定位眉弓")
    if "vault" in body and "before" in receipt and not reject:
        try:
            out = _fit_vault(data, out, body, receipt, pre_detail)
        except SheetIssue as exc:
            receipt["deferred"]["vault"] = str(exc)
    receipt.update(raw=raw,output=sha256(out).hexdigest(),file=filename)
    return out,receipt


def verify(job,filename,digest):
    """Bind the first reviewed image to the clay and the exact artist response."""
    import sheet_guard
    record=job.get("head_assembly") or {}
    raw=record.get("raw") or {}
    source(job)
    if (record.get("file")!=filename or record.get("output")!=digest
            or record.get("source")!=job["body_clay"]["sha256"]
            or raw!=job.get("head_raw") or raw.get("file")!=Path(filename).stem+"-artist.png"
            or (digest!=raw.get("sha256"))!=bool(record.get("changed"))):
        raise ValueError("头部配准记录与待审稿不一致")
    sheet_guard.source(job,raw)
    return record
