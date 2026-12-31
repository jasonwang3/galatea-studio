"""Per-operation image differences on a common, registered donor and camera frame."""
import json
from hashlib import sha256
from pathlib import Path
import zlib

import numpy as np

import drawing_plan
from recognition import SheetIssue


def _stamp(edit,output,shape,records):
    data=[edit["sha256"],output,edit["plan_hash"],edit["operations"],list(shape),records]
    return sha256(json.dumps(data,sort_keys=True).encode()).digest()


def _material(base,delta,windows,edit):
    alpha=np.zeros(base.shape[:2],np.float32)
    for i,part,(x,y,r,b),weight in windows:
        strength=drawing_plan.strength(edit,"曲面",part,drawing_plan.VIEWS[i])
        field=alpha[y:b,x:r]
        np.maximum(field,weight*strength,out=field)
    return np.rint(base+alpha[...,None]*delta.astype(float)).clip(0,255).astype(np.uint8)


def _omit(edit,k,windows):
    ops=edit["operations"][:k]+edit["operations"][k+1:]
    controls=drawing_plan.normalize(dict(ops=ops,locks=[])) if ops else {}
    points=[r for r in edit.get("landmarks",[]) if any(
        r["part"]==o["part"] and r["view"] in o["views"] for o in ops)]
    reduced=dict(edit,operations=ops,controls=controls,landmarks=points)
    return reduced,drawing_plan.windows(reduced,windows) if ops else []


def record(job,edit,base,out,delta,windows,output,ref,anchor):
    """Hold registration, pin and all other operations fixed. Never publish ablations."""
    import chin_fit
    import clay_relief
    pin=chin_fit.protection(base,ref,edit)
    changed=np.any(abs(out.astype(np.int16)-base)>=2,axis=2)
    full=_material(base,delta,windows,edit)
    def render(plan,fields,pixels):
        if not fields:
            return base
        if plan.get("surface_lock"):
            clay_relief.fit(base,pixels,ref,plan,fields,pin)
        else:
            chin_fit._render(base,pixels,fields,plan,"head",ref,anchor,pin)
        return pixels
    if not np.array_equal(render(edit,windows,full),out):
        raise SheetIssue("无法按原参数复算实际返修结果")
    records=[]
    bits=[]
    for k,op in enumerate(edit["operations"]):
        reduced,fields=_omit(edit,k,windows)
        test=render(reduced,fields,_material(base,delta,fields,reduced))
        diff=np.max(abs(test.astype(np.int16)-out),axis=2)
        mask=changed & (diff>=2)
        counts={}
        for i,part,(x,y,r,b),weight in windows:
            view=drawing_plan.VIEWS[i]
            if part==op["part"] and view in op["views"]:
                counts[view]=counts.get(view,0)+int(np.count_nonzero(mask[y:b,x:r] & (weight>0)))
        record=dict(part=op["part"],op=op["op"],pixels=int(mask.sum()),views=counts)
        if edit.get("contour_only"):
            for view in op["views"]:
                if counts.get(view,0)<3:
                    raise SheetIssue(view+op["part"]+op["op"]+"缺少独立的重建贡献")
        if op["part"]=="眼睑":
            for q in edit.get("landmarks",[]):
                if q.get("medial"):
                    x,y=q["tip"]
                    n=int(mask[y-4:y+5,x-4:x+5].sum())
                    sample=dict(view=q["view"],anchor=q["meeting"],return_point=[x,y],pixels=n)
                    if path:=q.get("arch"):
                        x,y=path[len(path)//2]
                        sample["arch_pixels"]=int(mask[y-4:y+5,x-4:x+5].sum())
                    if min(n,sample.get("arch_pixels",n))<3:
                        raise SheetIssue(q["view"]+"内眦与中央弧顶缺少独立贡献")
                    record.setdefault("medial",[]).append(sample)
                    continue
                if not q.get("orbit") or q["view"] not in op["views"]:
                    continue
                x,y=q["orbit"]["contact"]
                n=int(mask[y-3:y+4,x-3:x+4].sum())
                if n<3:
                    raise SheetIssue(q["view"]+"外眦贴球交点缺少眼睑操作贡献")
                sample=dict(view=q["view"],contact=[x,y],pixels=n)
                if path:=q.get("arch"):
                    x,y=path[len(path)//2]
                    sample["arch_pixels"]=int(mask[y-4:y+5,x-4:x+5].sum())
                    if sample["arch_pixels"]<3:
                        raise SheetIssue(q["view"]+"上睑弧顶缺少眼睑操作贡献")
                record.setdefault("contacts",[]).append(sample)
        records.append(record)
        bits.append(np.packbits(mask).tobytes())
    for site in edit.get("review_sites",[]):
        x,y,r,b=site["box"]
        hit=np.zeros((b-y,r-x),bool)
        for k,op in enumerate(edit["operations"]):
            if op["part"]==site["owner"] and site["view"] in op["views"]:
                block=np.frombuffer(bits[k],np.uint8)
                hit|=np.unpackbits(block,count=changed.size).reshape(changed.shape)[y:b,x:r].view(bool)
        if hit.sum()<3:
            raise SheetIssue(site["id"]+"复核框缺少指定操作的实际贡献")
    data=_stamp(edit,output,changed.shape,records)+zlib.compress(b"".join(bits))
    digest=sha256(data).hexdigest()
    path=Path(job["dir"])/("effects-"+digest+".bin")
    if not path.exists():
        with path.open("xb") as f:
            f.write(data)
    if path.is_symlink() or sha256(path.read_bytes()).hexdigest()!=digest:
        raise SheetIssue("逐项贡献记录与图稿不一致")
    return dict(file=path.name,sha256=digest,records=records)


def load(job,edit,size):
    import sheet_guard
    if edit.get("attribution_version")!=1:
        return None
    proof=edit.get("effects")
    if not proof:
        raise SheetIssue("缺少操作贡献记录")
    data=sheet_guard.source(job,proof).read_bytes()
    w,h=size
    ops=edit["operations"]
    stride=(w*h+7)//8
    if data[:32]!=_stamp(edit,edit["output"],(h,w),proof["records"]):
        raise SheetIssue("贡献记录不属于本次操作或图稿")
    reader=zlib.decompressobj()
    raw=reader.decompress(data[32:],len(ops)*stride+1)
    if not reader.eof or reader.unused_data or len(raw)!=len(ops)*stride:
        raise SheetIssue("贡献记录长度异常")
    result={}
    for k,op in enumerate(ops):
        block=np.frombuffer(raw,np.uint8,stride,k*stride)
        mask=np.unpackbits(block,count=w*h).reshape(h,w).view(bool)
        result.setdefault(op["part"],np.zeros_like(mask))[:] |= mask
    return result


def supported(masks,zone,box):
    x,y,r,b=box
    return masks[zone][y:b,x:r] if zone in masks else np.zeros((b-y,r-x),bool)
