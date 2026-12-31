"""Protect a native clay aperture when the projected globe loses the upper rim.

A double shoulder can make the strongest gradient jump between ridges. Only
use the native aperture if one well-resolved trough persists along the lid
and the independent lower support and both transverse edges agree.
"""
import math

import numpy as np

from orbit_patch import ease
from recognition import SheetIssue


# Transition width relative to head height. The radius of the rounded
# intersection is selected separately, in the same bounded globe solve.
WIDTHS = (.006, .008, .010)
RADII = (.009, .014, .019)


def _samples(gray, ref):
    """Fixed probes inside the opening, including the handoff to unedited clay."""
    x,y = ref["origin"]
    h,sign = ref["h"],ref["side"]
    z,m = ref["trough"]
    b,c = ref["lower"]
    d = np.arange(round(.010*h),round(.036*h)+1)
    v = np.rint(z+m*d).astype(int)
    u = np.rint(d*(b+c*d)+.004*h).astype(int)
    i,j = x+sign*np.array([d,u]),y+np.array([v,d])
    if min(i.min(),j.min())<0 or i.max()>=gray.shape[1] or j.max()>=gray.shape[0]:
        raise SheetIssue("眼裂明暗截面超出画幅")
    return gray[j,i]


def deviation(gray, ref):
    """Worst absolute tone drift on each rim. A missing shadow is measurable."""
    delta = _samples(gray,ref)-np.asarray(ref["native"],float)
    return np.abs(delta).max(axis=1).tolist()


def reference(gray, row):
    model = row["orbit"]
    shape = model.get("lower_support")
    h,sign = row["h"],row["side"]
    if (not model.get("closure") or model.get("landing_ref") or model.get("inner")
            or model.get("upper_trace") or h<320 or not shape or shape["length"]<.045*h):
        raise SheetIssue("无法独立复核原生眼裂两侧的支撑")
    x,y = row["meeting"]
    d = np.arange(round(.012*h),round(.065*h)+1)
    v = np.arange(-round(.012*h),round(.027*h)+1)
    i,j = x+sign*d,y+v[:,None]
    if min(i.min(),j.min())<0 or i.max()>=gray.shape[1] or j.max()>=gray.shape[0]:
        raise SheetIssue("上睑暗谷超出画幅")
    values = gray[j,i].astype(float)
    k = values.argmin(0)
    idx = np.arange(len(d))
    mid = values[k,idx]
    step = round(.004*h)
    if (np.any(k==0) or np.any(k==len(v)-1)
            or np.any(np.minimum(values[:step].mean(0),values[-step:].mean(0))-mid<12)):
        raise SheetIssue("上睑暗谷不连续或对比不足")
    left,right = values[k-1,idx],values[k+1,idx]
    curvature = left+right-2*mid
    remote = np.abs(np.arange(len(v))[:,None]-k)>step
    if np.any(curvature<=0) or np.any(remote & (values<=mid+2)):
        raise SheetIssue("上睑存在竞争暗谷或平底")
    position = v[k]+.5*(left-right)/curvature
    m,z = map(float,np.polyfit(d,position,1))
    # The trough lies inside the opening. Move back one transverse sampling
    # interval, then independently verify this estimate on the original edges.
    upper = [z-.004*h,m]
    if abs(upper[0])>.01*h or abs(m)>.45 or np.max(abs(position-z-m*d))>.0015*h:
        raise SheetIssue("上睑暗谷无法连续回溯至交会点")
    ref = dict(view=row["view"],side=sign,h=h,origin=[x,y],upper=upper,trough=[z,m],
               lower=[shape["start"],shape["curve"]])
    ref["native"] = _samples(gray,ref).tolist()
    return ref


def surface(base, ref, radius, width, box, mask, amount):
    """Keep the globe on the temporal flank and the measured aperture inside.

    Intersect the two signed distances with a C1 fillet. Restore only a
    fraction of the globe's own displacement, never paint a second shadow.
    """
    if radius not in RADII or width not in WIDTHS:
        raise SheetIssue("原生眼裂转角半径或过渡宽度越界")
    x,y = ref["origin"]
    h = ref["h"]
    z,m = ref["upper"]
    b,c = ref["lower"]
    l,t,r,bottom = box
    yy,xx = np.mgrid[t:bottom,l:r]
    u,v = (xx-x)*ref["side"],yy-y
    top = (v-z-m*u)/math.hypot(1,m)
    low = (u-v*(b+c*v))/np.hypot(1,b+2*c*v)
    turn = radius*h
    blend = np.clip(.5+.5*(low-top)/turn,0,1)
    dist = low*(1-blend)+top*blend-turn*blend*(1-blend)
    alpha = ease(.5+dist/(width*h))*ease(mask/.13)*min(1.,amount*1.25)
    return base[t:bottom,l:r].astype(float),alpha[...,None]
