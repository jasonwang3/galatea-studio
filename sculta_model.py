"""Parametric Sculta lofts in neutral rig units, deformed by the registered views."""

import json
import shutil
import struct
from bisect import bisect_left
from functools import partial
from itertools import pairwise
from math import ceil, cos, exp, pi, sin, sqrt
from pathlib import Path

from proportion import _pchip

# 945 px crown to sole. The art does not specify an absolute height.
MM = 1700 / 945
HEAD_SCALE = 128 / 590
FLOOR = 964
SKIN = (1, 0.862, 0.805)
CLOTH = (0.805, 0.788, 0.807)


def gauss(v):
    return exp(-v * v)


def smoothstep(t):
    t = max(0, min(1, t))
    return t * t * (3 - 2 * t)


def rings(rows, step):
    """Shape-preserving cubic interpolation through measured section planes."""
    heights, *channels = list(zip(*rows))
    for a, b in pairwise(heights):
        interval = step(a) if callable(step) else step
        n = max(1, ceil((b - a) / interval))
        for k in range(n):
            y = a + (b - a) * k / n
            yield y, *(_pchip(heights, values, y) for values in channels)
    yield rows[-1]


def ellipse(y, t, x, width, back, front):
    return x + width * sin(t), (back + front + (front - back) * cos(t)) * 0.5


def thumbs_inward(guide, fit):
    """Identify the short digit on both front silhouettes of a studio A-pose."""
    turn = fit.get("palm_turn", 1)
    if turn < 0.8 or turn > 1.2:
        return turn < 0.8
    if not getattr(guide, "views", None):
        return False
    front = guide.views[0]
    scale = 945 / front.height
    # The thumb ends about 25–50 rig units above the longest fingertip.
    # When the inner digit ends, the inner edge moves away from the hip
    # and the hand narrows. A sloping arm moves both edges together.
    for sign in (-1, 1):
        bounds = {}
        for y in range(390, 560):
            edges = [
                sign * (x - front.cx) * scale
                for a, b in front.runs((y - 19) / 945)
                if sign * ((a + b) * 0.5 - front.cx) * scale > 125
                for x in (a, b)
            ]
            if edges:
                bounds[y] = min(edges), max(edges)
        tip = max(bounds, default=0)
        for y in range(tip - 50, tip - 24):
            if y not in bounds or y + 4 not in bounds:
                continue
            inner, outer = bounds[y]
            a, b = bounds[y + 4]
            if a - inner >= 5 and (outer - inner) - (b - a) >= 4:
                break
        else:
            return False
    return True


def loft(
    name,
    rows,
    surface=ellipse,
    *,
    step=5,
    segments=36,
    cloth=False,
    guide=None,
    fit=None,
    temples=None,
    inward=False,
):
    # Reference axes: x right, y down, depth toward the viewer. Sculta is Z-up.
    if name.startswith("Arm_") and guide and guide.straps:
        # A strap torso already uses 133 samples per ring. Keep the complete
        # figure inside Sculta's 200k triangle import budget.
        segments, step = 36, 3
    if name == "Torso" and guide and guide.straps:
        # Reserve the extra torso rings for the shoulder straps.
        segments = 133

        def step(y):
            return 1.3 if y < 231 else 3.5

    if name == "Face" and guide and guide.toon:
        # Reserve the densest rings for the lids and vermilion.
        import numpy as np

        # Integrate a smooth density so that moving down the temple never
        # jumps from a coarse sampling interval to a ring of very small faces.
        heights, *features = zip(*rows)
        grid = np.linspace(heights[0], heights[-1], 1024)
        density = (
            0.72
            + 1.87 * np.exp(-(((grid - 99) / 21) ** 6))
            + 0.86 * np.exp(-(((grid - 136) / 15) ** 4))
            + 0.88 * np.exp(-(((grid - 19) / 7) ** 2))
        )
        cumulative = np.cumsum(density)
        planes = np.interp(
            np.linspace(cumulative[0], cumulative[-1], 208), cumulative, grid
        )
        rows = [
            (float(y), *(_pchip(heights, channel, y) for channel in features))
            for y in planes
        ]
        segments = 150

        step = 2.2

    detail = getattr(guide, "static_detail", False)
    if detail:
        from static_relief import sculpt as relief
        # Reallocate samples to the digits within the Sculta import budget.
        if name == "Torso" and not guide.straps:
            def step(y):
                return 1.55 if y < 145 else 1.95 if y < 202 else 3.5
        if name.startswith("Arm_") and not guide.straps:
            # Reserve room for variable height, sleeves and the fused junctions.
            segments, step = 40, 2.75
        if name.startswith("Finger_"):
            segments, step = 20, 1.85
            # Roll the last few rings into a fingertip instead of joining
            # a conical taper directly to the tiny planar end cap.
            digit = int(name[-1])
            reach = (0,4.2,0,-.7,-3.0)[digit] * fit.get("finger_reach",1)
            start,end = rows[0][0],rows[-1][0]
            rows = [(a+reach*((a-start)/(end-start))**2,*r) for a,*r in rows]
            y0, x0, radius, near, far = rows[-2]
            y1, x1, _, a, b = rows[-1]
            rows = rows[:-1]
            for fraction, size in ((.50,.82),(.82,.55),(1,.21)):
                centre = ((near+far)*(1-fraction)+(a+b)*fraction)/2
                r = radius*size
                rows.append((y0+(y1-y0)*fraction, x0+(x1-x0)*fraction, r, centre-r, centre+r))
        if name.startswith("Hem_"):
            # Continue the rear taper and bevel the free edge. Pin the
            # inseam and retain the clearance allowance over the thigh.
            roll = fit.get("hem_roll", 1)
            rows = rows[:-2]+[
                (472,90,-36.8,63,1,.9),
                (481,89,-35.3,63,1,.85),
                (485.7,88.5,-34.9,62.9,1,.55),
                (487.2,88.3-.21*roll,-34.8+.23*roll,62.8,1,.37),
                (488,88.2-.84*roll,-34.7+.86*roll,62.8-.65*roll,1,.27)]
        if name.startswith("Leg_"):
            step=lambda y: 1.6 if 938<=y<963 else 4
        if name.startswith("Toe_"):
            segments, step = 20, 1.0
            # Round the upper and lower borders of the digit fan.
            rows = [(level,cx,radius*scale,lo,hi)
                    for (level,cx,radius,lo,hi),scale in zip(
                        rows,(1,.82,1,.82,.42),strict=True)]
    facing = -1 if inward else 1
    sections = []
    for y, *params in rings(rows, step):
        warped, sx, sz, shift = (
            guide.deformation(name, y, params, fit) if guide else (y, 1, 1, 0)
        )
        points = []
        for i in range(segments):
            t = 2 * pi * i / segments
            if name.startswith("Ear_") and getattr(guide,"landmarks",None):
                # Redistribute samples toward the visible concha without adding faces.
                t -= .42*sin(t)
            if name == "Face":
                # More samples along the nose and lips than on the scalp.
                t -= 0.42 * sin(t) * gauss((y - 111) / 41)
                t -= 0.045 * sin(4 * t) * gauss((y - 96) / 13)
            x, depth = surface(y, t, *params)
            if detail and (name == "Torso" or name.startswith(("Finger_", "Toe_", "Arm_", "Leg_"))):
                x, depth = relief(name, y, t, x, depth, params, rows, facing, fit)
            if guide:
                # Keep digit bases anchored to their palm / forefoot. Apply
                # the sculptor's changes progressively along the free span.
                if name.startswith("Finger_"):
                    u = (y - rows[0][0]) / (rows[-1][0] - rows[0][0])
                    sign = 1 if "_L" in name else -1
                    if name.endswith("0"):
                        x += sign * facing * 22 * u * (fit.get("thumb_reach", 1) - 1)
                        # Bury the proximal end without translating the free tip.
                        reach = fit.get("thenar", 1)
                        root = (1 - u) ** 2
                        x -= sign * facing * 4.5 * reach * root
                        depth -= facing * 2.6 * reach * root
                        base = 1 - u
                        x += (
                            sign
                            * (abs(x) - params[0])
                            * (fit.get("thumb", 1) - 1)
                            * base
                        )
                    axis = 207 + (0.45 * (y - 430) if inward else 0)
                    x += (fit.get("splay", 1) - 1) * (x - sign * axis) * u
                    depth += facing * 9 * (fit.get("curl", 1) - 1) * u * u
                if name.startswith("Toe_"):
                    depth += (fit.get("toes", 1) - 1) * max(0, depth - 68)
                if name.startswith("Leg_"):
                    x += (
                        (1 if "_L" in name else -1)
                        * 6.5
                        * fit.get("arch", 1)
                        * gauss((depth - 14) / 22)
                        * gauss((y - 957) / 11)
                        * max(0, -sin(t)) ** 2
                    )
                    depth += (
                        (fit.get("instep", 1) - 1)
                        * 15
                        * gauss((y - 932) / 14)
                        * max(0, cos(t))
                    )
                if name.startswith("Arm_"):
                    # A broad thenar pad supports the base of the thumb.
                    depth += (
                        facing
                        * fit.get("thenar", 1)
                        * 3.5
                        * gauss((abs(x) - (193 if inward else 216)) / 11)
                        * gauss((y - 423) / 14)
                        * max(0, facing * cos(t)) ** 2
                    )
                    # Blend the deltoid into the measured shoulder before shading.
                    x -= (
                        (1 if "_L" in name else -1)
                        * 3.0
                        * fit.get("shoulder", 1)
                        * gauss((y - 200) / 23)
                    )
                if name == "Torso":
                    depth += (
                        fit.get("clavicle", 1)
                        * max(0, cos(t))
                        * gauss((abs(x) - 29) / 22)
                        * (
                            1.55 * gauss((y - 192 + abs(x) * 0.13) / 6)
                            - 0.75 * gauss((y - 183 + abs(x) * 0.13) / 5)
                        )
                    )
                    # Keep the clothing seams fixed at the ribcage and hips.
                    depth += (
                        (fit.get("abdomen", 1) - 0.89)
                        * gauss((y - 337) / 24)
                        * max(0, cos(t))
                        * (9 * gauss((abs(x) - 13) / 12) - 2 * gauss(x / 5))
                    )
                if name == "Bandeau":
                    # Reserve ease at the underarm where fusion rounds the axilla.
                    ease = (
                        1.0 + 0.022 * gauss((y - 223) / 16) + fit.get("top_ease", 1) - 1
                    )
                    x *= ease
                    depth *= ease
                if detail and name.startswith("Hem_") and y>451:
                    # Replace the parallel lower seam with a gradual fork.
                    gap = (fit.get("fork_curve",1)-1)*5
                    x += (1 if "_L" in name else -1)*gap*2.05*gauss(x/13)*smoothstep((y-451)/37)
                if name.startswith("Hem_") and depth < 0:
                    # Distribute a small profile correction along the back
                    # panel. Keep the waist, side seam and thigh fixed.
                    depth *= 1 + (fit.get("hem_back", 1) - 1) * smoothstep(
                        (y - 426) / 58
                    )
                if name == "Face":
                    depth = guide.facial_depth(y, depth, x, cos(t), fit)
                if name in ("Torso", "Bandeau") and depth > 0:
                    depth *= 1 + (
                        (0.67 if guide.gender == "male" else 1) * fit.get("chest", 1)
                        - 1
                    ) * gauss((y - 246) / 37)
                x = x * sx + (shift if "_L" in name else -shift)
                depth *= sz
                if name.startswith(("Torso", "Hem_", "Leg_", "Toe_")):
                    depth += guide.spine(y)
            points.append((x, depth))
        if detail and name.startswith(("Leg_", "Hem_")):
            # Common envelope on both sides of the cloth edge, with
            # constant offset across the full coverage test interval.
            warped -= 28*(fit.get("hem_raise",1)-1)*smoothstep((y-415)/42)*smoothstep((560-y)/57)
        if detail and name.startswith("Toe_"):
            # Flatten the toe fan from the dorsal side and pin each plantar
            # contact. A round transverse loft alone produces bead-like tips.
            end=rows[-1][0]
            warped+=fit.get("toe_dome",1)*(end-y)*(.17 if name.endswith(("0","4")) else .11)
        sections.append((warped, points))
    if guide and name == "Face":
        guide.register_profile(sections, fit)
    # Smooth the loft along meridians. Keep the end caps fixed.
    if guide and name in (
        "Face",
        "Arm_L",
        "Arm_R",
        "Torso",
        "Bandeau",
        "Leg_L",
        "Leg_R",
    ):
        for _ in range(round(10 * fit.get("softness", 1)) if name == "Face" else 2):
            smoothed = [sections[0]]
            for i, (y, row) in enumerate(sections[1:-1], 1):
                ya, before = sections[i - 1]
                yb, after = sections[i + 1]
                t = (y - ya) / (yb - ya)
                smoothed.append(
                    (
                        y,
                        [
                            tuple(
                                0.5 * (b + (1 - t) * a + t * c)
                                for a, b, c in zip(p, q, r)
                            )
                            for p, q, r in zip(before, row, after)
                        ],
                    )
                )
            sections = smoothed + [sections[-1]]
    if guide and name == "Face":
        # Shape the paired upper lobes, oral fissure and lower pad AFTER broad
        # fairing. Taper to zero before the commissures and rear hemisphere.
        for y, row in sections:
            v = 72 + (y - 19) * 590 / guide.hh
            if 525 < v < 625:
                for i, (x, z) in enumerate(row):
                    u = abs(x) / guide.hx
                    if u < 14 and z > 0:
                        t = (
                            v
                            - 575
                            - 48 * (fit.get("lip_level", 1) - 1)
                            + 7
                            * fit.get("lip_arc", 1)
                            * (u / (10 * fit.get("lip_width", 1))) ** 2
                        )
                        shape = fit.get("lip_pad", 1) * (
                            0.43 * gauss((t + 9) / 9) * gauss((u * u - 4) / 11)
                            + 0.57 * gauss((t - 10) / 11) * gauss(u / 3.45)
                        ) - 0.30 * fit.get("lip_cleft", 1) * gauss(t / 6) * gauss(
                            u / 3.35
                        )
                        if guide.toon:
                            # A longer, shallow smile groove with raised corners.
                            wing = gauss((u / 3.68) ** 3)
                            shape += (
                                0.085
                                * wing
                                * (gauss((t + 6) / 6) + gauss((t - 7) / 6.5))
                            )
                            shape -= (
                                0.31 * fit.get("lip_cleft", 1) * wing * gauss(t / 3.3)
                            )
                            # Define a shallow commissure along the measured smile arc.
                            line = v - 572.6 + 4.4 * (u / 6.6) ** 2
                            shape -= 0.102 * gauss((u / 6.7) ** 4) * gauss(line / 2.7)
                        if detail and (width := getattr(guide, "smile_span", None)):
                            # Share support with the cheek over a wide base. Keep the
                            # labial cleft and roll the lower pad into the mental fold.
                            a = x / (guide.hh * width * .5)
                            shape += (.30 * gauss(a/.57) * fit.get("lip_pad",1)
                                      * (.68*gauss(t/19) + .17*gauss((t-7)/17)
                                         - .38*gauss((t-24)/17) - .73*gauss((t+22)/20)))
                        row[i] = (
                            x,
                            z
                            + shape
                            * guide.hz
                            * fit.get("lips", 1)
                            / fit.get("softness", 1) ** 2,
                        )
        wrap_lids(sections, guide, fit)
        fair_cheeks(sections, guide, fit)
    if name in ("Face", "Eye_L", "Eye_R") and guide and guide.toon:
        for y, ring in sections:
            for i, (x, depth) in enumerate(ring):
                # Pull the orbital plane back toward the measured oblique silhouette.
                frac = (y - 19) / guide.hh
                lateral = abs(x) / guide.hh
                amount = smoothstep((lateral - 0.122) / 0.204) * smoothstep(
                    depth / (guide.hh * 0.27)
                )
                depth -= guide.hh * 0.039 * amount * gauss((frac - 0.628) / 0.205)
                depth += guide.hh * 0.026 * amount * gauss((frac - 0.843) / 0.083)
                # Expand the temporal interval along the depth axis, taper at the scalp.
                wedge = smoothstep((lateral - 0.232) / 0.074) * smoothstep(
                    depth / (guide.hh * 0.234)
                )
                depth -= (
                    guide.hh
                    * 0.0676
                    * fit.get("profile_span", 1)
                    * wedge
                    * gauss((frac - 0.63) / 0.187)
                )
                # Arc of the orbital roof in profile, wrapping around the ocular cap.
                depth -= (
                    guide.hh
                    * 0.008
                    * gauss((frac - 0.552) / 0.031)
                    * gauss((lateral - 0.173) / 0.106)
                    * smoothstep(depth / (guide.hh * 0.28))
                )
                if name == "Face":
                    depth += (
                        guide.hh
                        * 0.012
                        * gauss((frac - 0.978) / 0.028)
                        * gauss(lateral / 0.13)
                        * smoothstep(depth / (guide.hh * 0.25))
                    )
                ring[i] = (x, depth)
    if name.startswith("Eye_") and getattr(guide, "static_registration", False) and guide.toon:
        restore_cornea(sections)
    if name == "Face" and guide and (guide.toon or detail):
        if guide.toon:
            fair_temples(sections, guide, fit)
        if getattr(guide, "face_outline", None) is not None:
            import face_shape
            face_shape.refine(sections, guide.face_outline, fit)
            if detail and guide.toon:
                from static_relief import orbital_blend
                orbital_blend(sections,fit)
                face_shape.fit_static_outline(sections,guide.face_outline,fit)
            if detail:
                face_shape.refine_profiles(sections, guide.face_outline, fit)
                if (not guide.toon and getattr(guide, "static_registration", False)
                        and getattr(guide, "chin_columns", None)):
                    from static_joint import fit_chin
                    guide.chin_proof = fit_chin(
                        sections, guide.face_outline, fit, guide.chin_columns)
        if guide.toon and getattr(guide, "static_registration", False):
            fair_brow(sections)
            if detail:
                fair_lateral_orbit(sections)
                if getattr(guide,"face_outline",None) is not None:
                    face_shape.protect_orbit(sections,fit)
                    if program := getattr(guide, "research_methods", {}).get("orbit"):
                        from static_research import orbit
                        guide.research_metrics["orbit"] = orbit(sections, program)
                    from static_relief import reconstruct_cheek
                    reconstruct_cheek(sections)
                    from static_joint import solve
                    guide.joint_proof = solve(sections,guide.face_outline,fit,
                        lip_join=bool(getattr(guide,"profile_chart",None)),
                        limits=getattr(guide,"outline_limits",None))
        if (detail and getattr(guide,"static_registration",False)
                and getattr(guide,"face_outline",None) is not None
                and getattr(guide,"section_target",None)):
            from static_joint import match_planes
            guide.section_proof=match_planes(sections,guide.section_target,fit)
        if (detail and getattr(guide,"static_registration",False)
                and getattr(guide,"face_outline",None) is not None
                and getattr(guide,"brow_target",None)):
            import brow_profile
            eye=Orbit(guide,fit)
            # Protect both contributors to each interpolated lid support,
            # including the full thickness of the superior rim.
            first=min(row for _,_,row in rim_rows(eye,fit,True))
            top=19+(first-19)*guide.hh/128-2.29
            guide.brow_proof=brow_profile.fit(sections,guide.brow_target,fit,upper_limit=top)
    if temples is not None:
        if name == "Face":
            temples.extend(
                (y, sorted((z, x) for x, z in row if x > 0)) for y, row in sections
            )
        elif name.startswith("Ear_"):
            taper_root(sections, temples, fit.get("ear_roll",1) if detail else None)
    sections = [
        (y, [f"({x * MM:.4f},{-d * MM:.4f})" for x, d in row]) for y, row in sections
    ]
    sections = [
        f"({(FLOOR - y) * MM:.4f},[{','.join(points)}])" for y, points in sections
    ]
    color = CLOTH if cloth else SKIN
    material = "Mist" if cloth else "Peach"
    return (
        f"{name} = loft([{','.join(reversed(sections))}]) | smooth(115) "
        f'| mat("{material}",color={color},roughness=0.74) | pivot("origin")'
    )


def restore_cornea(sections):
    """Restore convexity lost when the entire face is warped to the side view."""
    import numpy as np

    levels = np.array([y for y, _ in sections])
    t = (levels-levels.mean())/(.5*np.ptp(levels))
    vertices = np.array([row for _, row in sections])
    x, z = vertices.transpose(2,0,1)
    centre = (x.min()+x.max())/2
    radius = .5*np.ptp(x)
    # Estimate the anterior cap from both shoulders of the vertical meridian.
    front = []
    for ring in vertices:
        points = ring[np.argsort(ring[:,0])]
        arc = points[points[:,1] >= np.median(points[:,1])]
        front.append(np.interp(centre, arc[:,0], arc[:,1]))
    lower, apex, upper = np.interp([-.35,0,.35], t, front)
    sag = apex - (lower+upper)*.5
    if sag*MM >= .8:
        return
    gain = min(1.35, (.85/MM-sag)/(1-np.exp(-5*.35**2)))
    # Smooth elliptical cap on the anterior shell only. Leave the limbus
    # and posterior pole attached and retain the measured gaze and tilt.
    cap = np.exp(-5*t[:,None]**2 - 2.8*((x-centre)/radius)**2)
    anterior = np.clip((z-np.median(z,axis=1,keepdims=True))/3,0,1)
    z += gain*cap*anterior**2*(3-2*anterior)
    for (_, ring), row in zip(sections, vertices, strict=True):
        ring[:] = map(tuple, row)


def fair_lateral_orbit(sections):
    """Remove broad temporal buckling introduced by lateral contour fitting."""
    import numpy as np
    from mesh_audit import band_bend

    def bend():
        return band_bend({-y: row for y, row in sections}, (.77,.785,.80,.815,.83), 49, 69)

    before = bend()
    if before < 14:
        return
    y = np.array([level for level, _ in sections])
    h = np.ptp(y)
    t = (y-y[0])/h
    points = np.array([row for _, row in sections])
    x, z = points.transpose(2,0,1)
    original = points.copy()
    def fade(u):
        w = np.clip(u,0,1)
        return w*w*(3-2*w)
    lateral = abs(x)/x.max()
    blend = (fade((lateral-.655)/.12)*fade((.995-lateral)/.12)
             *fade((t-.38)/.12)[:,None]*fade((.765-t)/.085)[:,None]
             *fade((z/h+.045)/.15))
    kernel = np.exp(-.5*((t[:,None]-t[None,:])/.025)**2)*np.gradient(t)
    target = np.einsum('ij,jkl->ikl',kernel/kernel.sum(1,keepdims=True),points)
    points += blend[:,:,None]*.012*h*np.tanh((target-points)/(.012*h))
    for (_, ring), row in zip(sections, points, strict=True):
        ring[:] = map(tuple, row)
    if bend() >= before:
        for (_, ring), row in zip(sections, original, strict=True):
            ring[:] = map(tuple, row)


def fair_brow(sections):
    """Reduce a measured supralateral fold without moving either eyeball or lid."""
    import numpy as np
    from mesh_audit import band_bend

    def bend():
        return band_bend({-y: row for y, row in sections}, (.52, .57, .62, .67, .72), 41, 53)

    initial = bend()
    if initial <= 18:
        return
    levels = np.array([y for y, _ in sections])
    height = np.ptp(levels)
    t = (levels-levels.min()) / height
    points = np.asarray([row for _, row in sections])
    x, z = points.transpose(2, 0, 1)
    lateral = np.abs(x) / np.max(x)

    def fade(u):
        v = np.clip(u, 0, 1)
        return v*v*(3-2*v)

    # Taper into the forehead and above the upper lid. Smooth by physical
    # distance rather than ring index on the variable-density eye grid.
    mask = (fade((lateral-.25)/.23) * fade((.96-lateral)/.20)
            * fade(z/(.19*height)) * fade((t-.32)/.10)[:,None]
            * fade((.565-t)/.06)[:,None])
    original = z.copy()
    best = initial
    accepted = original
    for sigma in (.018, .032, .045):
        kernel = np.exp(-.5*((t[:,None]-t[None,:])/sigma)**2)*np.gradient(t)
        target = (kernel / kernel.sum(axis=1, keepdims=True)) @ original
        z[:] = original + mask * (.018*height) * np.tanh((target-original)/(.018*height))
        for (_, ring), row in zip(sections, points, strict=True):
            ring[:] = map(tuple, row)
        measured = bend()
        if measured < best:
            best, accepted = measured, z.copy()
        if best < 16:
            break
    z[:] = accepted
    for (_, ring), row in zip(sections, points, strict=True):
        ring[:] = map(tuple, row)


def fair_temples(sections, guide, fit):
    """Refair the temporal meridians after orbital depth fitting."""
    import numpy as np

    def fade(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3 - 2 * t)

    points = np.asarray([ring for _, ring in sections])
    x, z = points.transpose(2, 0, 1) / guide.hh
    y = (np.array([y for y, _ in sections])[:, None] - 19) / guide.hh
    margin = np.hypot((np.abs(x) - 0.184) / 0.130, (y - 0.63) / 0.093)
    blend = (
        fade((margin - 0.88) / 0.29)
        * fade((np.abs(x) - 0.223) / 0.07)
        * fade((z - 0.055) / 0.116)
        * fade((0.23 - np.abs(y - 0.612)) / 0.12)
    )
    weight = (blend * min(0.96, 0.74 * fit.get("malar_smooth", 1)))[:, :, None]
    fraction = ((y - np.roll(y, 1, 0)) / (np.roll(y, -1, 0) - np.roll(y, 1, 0)))[
        :, :, None
    ]
    for _ in range(12):
        along = (
            np.roll(points, 1, 0) * (1 - fraction) + np.roll(points, -1, 0) * fraction
        )
        around = (np.roll(points, 1, 1) + np.roll(points, -1, 1)) * 0.5
        points += weight * (along * 0.85 + around * 0.15 - points)
    for (_, ring), row in zip(sections, points, strict=True):
        ring[:] = map(tuple, row)


def fair_cheeks(sections, guide, fit):
    """Fair lateral facial meridians in width and depth, protecting the eyelid."""
    import numpy as np

    def fade(t):
        w = np.clip(t, 0.0, 1.0)
        return w * w * (3 - 2 * w)

    # Rows use skull coordinates. Average along each meridian, tapering to
    # zero around the orbital opening, central features, jaw and ear roots.
    y = np.array([y for y, _ in sections])
    v = 72 + (y - 19) * 590 / guide.hh
    points = np.array([ring for _, ring in sections])
    x, z = points.transpose(2, 0, 1)
    u = np.abs(x) / guide.hx
    eye = Orbit(guide, fit)
    eye_y = 72 + (eye.y - 19) / HEAD_SCALE
    margin = np.hypot(
        (u - eye.x) / 11.2, (v[:, None] - eye_y) * HEAD_SCALE / (eye.h + 1)
    )
    weight = (
        fade((margin - 1.02) / 0.6)
        * fade((u - 13) / 17)
        * fade((z / guide.hz + 3) / 24)
    )
    weight *= fade((v[:, None] - 335) / 97) * fade((607 - v[:, None]) / 80)
    gain = 0.71 * fit.get("malar_smooth", 1)
    # Smooth the broad ridge first. Soft saturation avoids creating another
    # sharp band at the limit of the displacement.
    for radius in (42, 34, 21):
        kernel = np.exp(-0.5 * ((v[:, None] - v[None, :]) / radius) ** 2)
        kernel /= kernel.sum(axis=1, keepdims=True)
        target = np.einsum("ij,jkl->ikl", kernel, points)
        points += weight[:, :, None] * 1.65 * np.tanh((target - points) / 1.65) * gain
    for (_, ring), row in zip(sections, points, strict=True):
        ring[:] = map(tuple, row)


# Neutral skull sections in local coordinates.
SKULL = [
    (72, 8, 1434, 1454),
    (76, 43, 1401, 1487),
    (91, 88, 1351, 1536),
    (121, 132, 1295, 1591),
    (166, 172, 1248, 1640),
    (211, 195, 1219, 1670),
    (256, 207, 1201, 1688),
    (301, 212, 1192, 1696),
    (326, 211, 1191, 1697),
    (361, 206, 1194, 1695),
    (391, 201, 1201, 1692),
    (421, 196, 1212, 1689),
    (451, 190, 1227, 1687),
    (481, 181, 1248, 1685),
    (505, 171, 1268, 1683),
    (526, 163, 1288, 1681),
    (541, 153, 1316, 1679),
    (556, 145, 1351, 1676),
    (571, 135, 1396, 1674),
    (586, 123, 1444, 1671),
    (600, 110, 1483, 1668),
    (616, 96, 1510, 1667),
    (631, 80, 1534, 1667),
    (646, 57, 1558, 1663),
    (656, 36, 1590, 1654),
    (661, 7, 1620, 1637),
]


def face(y, t, width, rear, front):
    """A smooth cranial vault transitioning into a flatter facial plane."""
    c = cos(t)
    half = (front - rear) * 0.5
    # Rear skull curvature changes rapidly below the ears. Reduce how
    # strongly that curvature affects the cheeks, keeping the temples C1.
    plane = gauss((y - 423) / 150)
    radius = half + (65 - half) * plane * c**2 if c > 0 else half
    return width * sin(t), front - radius * (1 - c)


def skull_rows():
    # Smooth the varying slopes of the measured meridians before adding
    # local anatomical features. Preserve the poles at the crown and chin.
    heights, *channels = zip(*SKULL)
    samples = [tuple(_pchip(heights, ch, v) for ch in channels) for v in range(72, 662)]
    for v in range(72, 662, 3):
        radius = min(v - 72, 661 - v, 49)
        weights = [gauss(i / 22) for i in range(-radius, radius + 1)]
        neighbourhood = samples[v - 72 - radius : v - 72 + radius + 1]
        params = [
            sum(x * w for x, w in zip(column, weights)) / sum(weights)
            for column in zip(*neighbourhood)
        ]
        yield (19 + (v - 72) * HEAD_SCALE, *params)
    yield (19 + (661 - 72) * HEAD_SCALE, *SKULL[-1][1:])


def taper_root(sections, temples, roll=None):
    """Roll the anterior ear and lobe into the measured side of the head."""

    def width(row, depth):
        i = bisect_left(row, (depth,))
        if not 0 < i < len(row):
            raise ValueError("耳根超出颅骨截面")
        (a, x), (b, u) = row[i - 1 : i + 1]
        return x + (u - x) * (depth - a) / (b - a)

    top, bottom = sections[0][0], sections[-1][0]
    for y, ring in sections:
        j = bisect_left(temples, (y,))
        (a, before), (b, after) = temples[j - 1 : j + 1]
        t = (y - a) / (b - a)
        lobe = gauss(((y - top) / (bottom - top) - 0.94) / 0.19)
        for i, (x, d) in enumerate(ring):
            wall = (1 - t) * width(before, d) + t * width(after, d)
            delta = abs(x) - wall
            # Monotone compression across the join preserves the two closed
            # surfaces, keeping the posterior free rim and concha intact.
            contact = max(lobe, min(1, max(0, (d + 3) / 5)))
            if roll is None:
                inset = 0.90 * contact * delta * gauss(delta / 3.6)
            else:
                # Match the skull tangent on both sides of the root.
                # Keep the free cartilage and concha outside the fillet.
                weight = max(contact, .76 * gauss((d+5)/9))
                # A tangential overlap leaves paper-thin boolean slivers.
                # Sink a finite root through the side wall, tapering across
                # the outer cartilage without compressing the cut ring.
                inset = weight*(1.28*roll+.24*delta)*gauss(delta/5.4)
            ring[i] = (x - inset if x > 0 else x + inset, d)


class Orbit:
    """Shared analytic globe for the eyeball and the two wrapping lid margins."""

    # Squared radius in normalized orbit coordinates, including the skin transition.
    support_radius_sq = 2.6

    def __init__(self, guide, fit):
        self.x = guide.orbit_x(fit)
        self.h = guide.eye_open
        self.y = 19 + 345 * HEAD_SCALE + self.h - 3.6
        self.tilt = guide.eye_tilt
        self.rx, self.ry = 13.35, 13.7
        # Widen the actual opening with the projected iris. The globe and
        # both lid margins use the same lateral slope, in every view.
        self.half_width = 10.65 * (1 + 0.06 * guide.eye_spread)
        self.slope = 0.205 + guide.eye_spread * min(
            0.16, max(0, 1.4 * (guide.profile_iris - 0.20))
        )
        self.depth = 9.68 / fit.get("eye_plane", 1)
        self.fan = (fit.get("corner_depth", 1) - 1) * 0.068
        self.ridge = (fit.get("lid_ridge", 1) - 1) * 6
        self.join = guide.toon and getattr(guide, "static_detail", False)
        if guide.toon and guide.bone.get("upper"):
            # Project a winged upper rim and tuck the outer sclera back. The
            # shared globe/lid tangent gives the profile a visible wedge.
            self.fan += 0.021
            self.depth *= 0.85
            self.ry = max(self.ry, 15.6)
            self.ridge += min(2.0, 50 * guide.bone["arch"])
        self.arch = 0.69
        if guide.portrait and "spacing" in guide.portrait:
            self.source_x = guide.orbit_x({})
            self.y = (
                19 + 128 * guide.portrait["eye_y"] + 10 * (fit.get("eye_level", 1) - 1)
            )
            self.tilt += 8 * (fit.get("eye_tail", 1) - 1)
            self.arch = 0.48 + 10 * guide.bone.get("arch", 0.036)
            # Reserve overlap above and below the lid, even for large irises.
            self.ry = max(self.ry, self.h * fit.get("aperture", 1) * 1.41)
            self.half_width = min(
                13.6, max(9.0, guide.hh / guide.hx * guide.portrait["iris_w"] * 0.823)
            )
            self.slope = 0.205 + min(0.17, max(0, guide.profile_iris - 0.17))
        if guide.toon:
            self.slope *= 0.415
            self.arch *= 0.695
        self.half_width *= fit.get("eye_width", 1)
        self.rx = max(self.rx, self.half_width * 1.19)
        self.apex = (
            (48.6 if guide.toon else 48.95)
            + (fit.get("globe", 1) - 1) * 8
            - (self.x - 21) * 0.38
        )

    def surface(self, dx, q):
        bow = self.fan * max(0, dx - 4) ** 2
        return self.apex - self.slope * dx + self.depth * (q - 1) - bow

    def lid_surface(self, dx, radial):
        # Extend the tangent beyond the aperture instead of turning the lid
        # vertically at the equator of the globe.
        q = sqrt(1 - radial) if radial < 0.56 else sqrt(0.44) - 0.70 * (radial - 0.56)
        return self.surface(dx, q)

    @staticmethod
    def commissure(u, edge, lip, plate, lids):
        """Join the two plates over the globe, before fading into the temple.

        Both borders reach the same depth and derivative at u=1.  Eyelash
        projection belongs to the separate lash surface, never this contact.
        """
        t = smoothstep((u - 0.68) / 0.32)
        if not t:
            return lip
        return_depth = plate * (0.74 * lids + 0.45 * gauss((edge - 1.2) / 1.5)
                                + 0.69 * max(0, edge - 1.25)) - (1 - plate) * 0.78
        return lip + t * (return_depth - lip)

    def support_skin(self, skin, globe, dx, dy, radial):
        """Blend the outer corner into the temple without a circular ridge."""

        def lift(depth):
            delta = depth + 0.45 - skin
            return 0.5 * (delta + sqrt(delta * delta + 0.27))

        # At the inner corner follow the globe to keep the narrow lid covered.
        inner = lift(globe) * min(1, max(0, (1.30 - radial) * 3.5))
        outer_weight = smoothstep((dx + 2) / 10)
        if not outer_weight:
            return skin + inner

        # The skull recedes laterally. Cutting off the full lift in a thin
        # annulus there creates a step above and below the outer canthus.
        # Carry the equatorial support along the meridian, then taper it
        # independently in height and width all the way to zero.
        lateral = (dx / self.rx) ** 2
        outer = lift(self.lid_surface(dx, lateral)) * gauss(dy / self.ry)
        outer *= smoothstep((1.30 - lateral) * 2.5) * smoothstep(
            self.support_radius_sq - radial
        )
        return skin + inner + (outer - inner) * outer_weight


def eyeballs(loft, guide, fit):
    eye = Orbit(guide, fit)
    for name, sign in (("Eye_L", 1), ("Eye_R", -1)):

        def globe(y, t, r, sign=sign):
            dx = eye.rx * r * sin(t)
            depth = eye.surface(dx, r * cos(t))
            if guide.toon:
                # Keep spherical support under the corner until the aperture closes.
                start = 0.98 if eye.join else 0.875
                depth -= 4.8 * smoothstep((dx / eye.half_width - start) / 0.28)
            if guide.toon and cos(t) < 0:
                # Extend the posterior sphere behind the steep temporal tangent.
                depth -= 1.58 * eye.depth * (r * cos(t)) ** 2
            if guide.toon and cos(t) > 0:
                # Ease the front corneal cap into the steeper temporal return.
                depth += (
                    0.32
                    * gauss((dx - 6.8) / 4.2)
                    * gauss((y - eye.y) / 8.5)
                    * smoothstep(cos(t) / 0.55)
                )
                # Carry a softly bevelled corneal cap on the actual globe.
                iy = (y - eye.y) / (eye.h + 0.2)
                ix = dx / (
                    guide.hh / guide.hx * guide.portrait.get("iris_w", 0.14) * 0.51
                )
                ir = ix * ix + iy * iy
                depth += (
                    0.32 * smoothstep((1.05 - ir) / 0.35)
                    - 0.27 * gauss((ir - 1.06) / 0.12)
                ) * smoothstep((cos(t) - 0.25) / 0.42)
            return sign * (eye.x + dx), depth

        rows = [
            (eye.y + eye.ry * sin(i * pi / 74), cos(i * pi / 74))
            for i in range(-36, 37, 2)
        ]
        yield loft(name, rows, globe, step=2, segments=72 if guide.toon else 56)


def wrap_lids(sections, guide, fit):
    eye = Orbit(guide, fit)
    transitions = []
    for j, (y, ring) in enumerate(sections):
        row = 19 + (y - 19) * 128 / guide.hh
        dy = row - eye.y
        if (dy / eye.ry) ** 2 >= eye.support_radius_sq:
            continue
        sx, sz = guide.face_scales(row, fit)
        for i, (x, d) in enumerate(ring):
            dx = abs(x) / sx - eye.x
            radial = (dx / eye.rx) ** 2 + (dy / eye.ry) ** 2
            if d <= 0 or radial >= eye.support_radius_sq:
                continue
            globe = eye.lid_surface(dx, radial)
            u = dx / eye.half_width
            v = (dy - (eye.tilt * 0.81 - 0.08) * u) / (eye.h * fit.get("aperture", 1))
            if guide.toon and u > 0:
                v /= 1 + (0.071 if v < 0 else 0.078) * sin(pi * min(1, u)) ** 2
            if guide.toon and v > 0:
                v *= 1 + 0.026 * smoothstep(v)
            edge = (sqrt(u * u + v * v * (1 + eye.arch * u * u)) - 1) * eye.h
            if guide.toon and u < 0:
                # Round the medial end independently of the outer wing.
                edge = (
                    (abs(u / 0.905) ** 2.45 + abs(v) ** 2.45) ** (1 / 2.45) - 1
                ) * eye.h
            corner = smoothstep((1.42 - abs(u)) / 0.52)
            skin = d / sz
            if edge > 0:
                skin = eye.support_skin(skin, globe, dx, dy, radial)
            if guide.toon:
                upper = smoothstep((0.12 - v) / 0.4)
                # Carve the free edge against the common globe with a shallow
                # crease above it and a raised tarsal plate.
                e = edge
                relief = (0.55 + 0.71 * upper) * fit.get("lids", 1)
                plate = smoothstep((e + 0.79) / 1.85)
                pad = (1.12 + eye.ridge * 0.31) * upper + 0.21 * (1 - upper)
                lip = plate * (relief + pad * gauss((e - 1.25) / (1.04 + 0.66 * upper)))
                lip -= (1 - plate) * (0.61 + 0.49 * upper)
                lip += plate * (0.52 + 0.44 * (1 - upper)) * max(0, e - 1.25)
                lip -= 0.28 * upper * gauss((e - 3.1) / 0.76)
                # Lift a continuous arch with a gentle medial return and
                # shape a crease above it, without crossing onto the globe.
                lip += (
                    upper
                    * plate
                    * smoothstep((u + 1.26) / 0.76)
                    * (
                        1.14 * gauss((e - 1.68) / 1.52)
                        - 0.16 * gauss((e - 3.83) / 0.92)
                    )
                )
                lip += plate * (1 - upper) * 0.16 * gauss((e - 1.21) / 1.32)
                z = globe + lip
                if not eye.join:
                    # Retain the original construction for legacy models and baseline.
                    wing = smoothstep((1.28 - u) / 0.41)
                    tip = plate * 1.35 * gauss((u - 1.09) / 0.27) * gauss((dy - 0.8) / 2.5)
                    z = z + tip - plate * (1 - wing) * gauss((e - 1.3) / 1.2) * 0.18
                if getattr(guide, "profile_chart", None):
                    # Carry the lower tarsal margin into the lateral canthus.
                    z -= .44*upper*plate*gauss((e-1.38)/1.65)
                    z += .34*(1-upper)*plate*gauss((e-1.6)/1.9)*gauss((u-.52)/.43)
                if eye.join:
                    z = globe + eye.commissure(u, e, z - globe, plate, fit.get("lids", 1))
                # Transition outward to the supporting cheek and brow.
                weight = smoothstep(1 - (e - 0.35) / (8.6 - 3.8 * smoothstep(v)))
            else:
                # Keep the commissures narrow and distribute added thickness
                # along the lower tarsal margin, away from the upper sulcus.
                lower = max(0, min(1, v))
                margin = 1.01 - 0.42 * max(-1, min(1, v)) + 0.33 * lower
                margin *= 1 + (1.12 * fit.get("lids", 1) - 1) * (0.16 + 0.84 * lower)
                margin *= 1 - 0.28 * min(1, u * u)
                z = globe + margin * (1 - 2 * gauss(max(0, edge + 1.0) / 1.23))
                z += margin * 0.48 * gauss((edge - 1.24) / 1.36)
                if edge > 0:
                    ridge = eye.ridge * smoothstep(edge / 0.86)
                    z += (
                        ridge
                        * gauss((edge - 1.7) / 1.55)
                        * (0.74 - 0.17 * v)
                        * gauss(u / 1.5)
                    )
                    z += (
                        0.55
                        * ridge
                        * gauss((dy + 1.2) / 1.7)
                        * gauss((u - 0.97) / 0.29)
                    )
                z -= (
                    0.58
                    * min(1, max(0, -v))
                    * gauss((edge - 3.35) / 1.0)
                    * gauss(u / 0.93)
                )
                weight = smoothstep(
                    1 - (edge - 0.55) / (8.6 + 0.8 * max(-1, min(1, v)))
                )
                # Corners meet over the globe without extruding a lateral ring.
                # The lower lid turns towards the malar pad, rather than
                # continuing down the back of the globe and carving a second rim.
                if edge > 0 and v > 0:
                    below = min(1, v * 1.5)
                    lift = fit.get("tear_fill", 1)
                    z += (
                        below
                        * min(0.96 * edge * edge / (edge + 1.4), 3.6)
                        * lift
                        * gauss(u / 1.15)
                    )
                    weight *= 1 - below * 0.24 * min(1, edge / 3)
            weight *= corner
            if guide.toon and edge > 1:
                skin += (
                    1.2
                    * fit.get("tear_fill", 1)
                    * gauss((dy - 11.4) / 10.5)
                    * gauss((dx - 3) / 11)
                    * smoothstep((edge - 1) / 5)
                    * smoothstep(eye.support_radius_sq - radial)
                )
            ring[i] = (x, sz * (skin + (z - skin) * weight))
            if edge > 0.55:
                transitions.append(
                    (
                        j,
                        i,
                        min(1, (edge - 0.55) / 2.85)
                        * gauss((dy - 7) / 9)
                        * gauss(dx / 12),
                    )
                )
    # Fair the skin between the rim and cheek only. Do not smooth across
    # the aperture itself or drag the eyelid margin across the globe.
    for _ in range(round((39 if guide.toon else 19) * fit.get("softness", 1))):
        changes = []
        for j, i, strength in transitions:
            ring = sections[j][1]
            x, d = ring[i]
            adjacent = (ring[i - 1][1] + ring[(i + 1) % len(ring)][1]) * 0.5
            vertical = (sections[j - 1][1][i][1] + sections[j + 1][1][i][1]) * 0.5
            changes.append(
                (
                    ring,
                    i,
                    (x, d + strength * (0.15 * (adjacent - d) + 0.62 * (vertical - d))),
                )
            )
        for ring, i, point in changes:
            ring[i] = point


def head_parts(loft=loft, flare=1, fit=None, guide=None):
    fit = fit or {}

    # Register the face to the full-body sheet at the crown, chin and ears.
    def project(y, t, *params):
        x, d = face((y - 19) / HEAD_SCALE + 72, t, *params)
        return x * HEAD_SCALE, (d - 1444) * HEAD_SCALE - 1

    yield loft("Face", list(skull_rows()), project, step=1.25, segments=152)
    for side, sign in (("L", 1), ("R", -1)):

        def ear(y, t, w, sign=sign):
            # Oblique pinna. Positive s runs from the posterior rim towards
            # the tragus. Follow the narrowing jaw rather than a vertical pole.
            a, b = cos(t), sin(t)
            s = w * b
            h = y - 102
            d = -3.1 + 0.17 * h + s
            root = (
                41.3
                - 0.30 * h
                - 0.007 * h * h
                + 0.92 * gauss((h - 7) / 7)
                - 1.32 * gauss((h + 13) / 4)
            )
            thickness = w * (0.40 + 0.39 * gauss((y - 114) / 4.7))
            x = root - 0.46 * s + thickness * a - 0.09 * max(0, s - 3.4) ** 2
            if a > 0:
                # Rounded outer helix curls around the superior arch.
                r = sqrt(b * b + (a * h / 16) ** 2)
                fade = (1 - gauss(a / 0.32)) * (1 - gauss(w / 3.8))
                rim = (
                    3.96
                    * fit.get("helix", 1)
                    * gauss((r - 0.82) / 0.12)
                    * gauss((h + 6) / 15)
                )
                # Bifurcated antihelix, conchal depression and anterior tragus.
                # The upper and lower crura diverge around the triangular
                # fossa. Keep their saddle separate from the outer helix.
                ridge = (
                    2.35
                    * gauss((s + 3.48 - 0.018 * (h - 1) ** 2) / 1.92)
                    * gauss((h - 1) / 6.7)
                )
                fork = (
                    3.03
                    * gauss((s + 3.0 + 0.20 * (h + 4)) / 1.14)
                    * gauss((h + 7) / 4.4)
                )
                fossa = 1.92 * gauss((s - 0.36) / 1.66) * gauss((h + 8.45) / 1.65)
                crus = (
                    1.86
                    * gauss((h + 4.22 + 0.61 * s + 0.058 * s * s) / 1.54)
                    * gauss((s + 0.55) / 3.84)
                )
                bowl = 3.65 * gauss((s - 0.78) / 3.15) * gauss((h - 2.55) / 3.6)
                tragus = 2.85 * gauss((s - 4.6) / 1.7) * gauss((h - 2.4) / 2.85)
                notch = 1.85 * gauss((s - 2.6) / 1.65) * gauss((h - 6.7) / 1.78)
                scapha = 1.65 * gauss((r - 0.624) / 0.086) * gauss((h + 5) / 12)
                antitragus = 2.55 * gauss((s + 0.65) / 1.83) * gauss((h - 7.35) / 1.7)
                # Lift the bowl floor away from the skull. Otherwise the
                # underlying head fills the cavity, especially on narrow ears.
                base = 2.46 * gauss((s - 1.65) / 5.9) * gauss((h - 1.2) / 9.2)
                if getattr(guide,"profile_chart",None):
                    # Local pinna relief stays inside the cartilage boundary.
                    inner = smoothstep((.88-r)/.28)
                    ridge *= 1+.18*inner
                    crus *= 1+.22*inner
                    bowl *= 1+.10*inner
                    if getattr(guide,"landmarks",None):
                        # Pin the helix and lobe, restore the fork on the bowl side.
                        fork *= 1+.42*inner
                        crus *= 1+.21*inner
                        fossa *= 1+.20*inner
                x += fade * (
                    base
                    + rim
                    + fit.get("antihelix", 1)
                    * (ridge + fit.get("fork", 1) * (fork + crus - fossa) - scapha)
                    + tragus
                    + antitragus
                    - fit.get("concha", 1) * bowl
                    - notch
                )
            # Keep inner folds within a smooth outer silhouette.
            limit_x = root + 0.88 * w
            x = 0.5 * (x + limit_x - sqrt((x - limit_x) ** 2 + 0.012 * w * w))
            # Tuck the superior pole gradually, leaving the lobe in place.
            pole = gauss((h + 10) / 8.7)
            tilt = 1 + pole * (0.91 * fit.get("ear_tilt", 1) - 1)
            return sign * (root + flare * tilt * (x - root)), d

        yield loft(
            "Ear_" + side,
            [
                (86, 0.7),
                (87, 4.3),
                (90, 7.8),
                (94, 9.6),
                (99, 10.2),
                (103, 9.5),
                (108, 8.1),
                (112, 6.6),
                (115, 5.3),
                (117, 3.2),
                (118, 0.7),
            ],
            ear,
            step=0.5,
            segments=76,
        )


def torso(y, t, w, back, front):
    x, d = ellipse(y, t, 0, w, back, front)
    if cos(t) > 0:
        d += gauss((y - 246) / 29) * (13 * gauss((abs(x) - 34) / 25) - 3 * gauss(x / 9))
        d -= 2.2 * gauss(x / 3) * gauss((y - 348) / 5)
        d -= 2 * gauss((y - 192 - abs(x) * 0.09) / 4) * gauss((abs(x) - 29) / 24)
    else:
        d += 2.2 * gauss(x / 7) * gauss((y - 263) / 85)
    return x, d


def body_parts(loft=loft, seam=1, inward=False):
    # Neck, shoulder line, ribs and
    # abdomen share one continuous volume. Clothing overlaps at the hems.
    yield loft(
        "Torso",
        [
            (107, 13, -14, 21),
            (122, 23, -22, 25),
            (145, 20, -20, 20),
            (161, 20, -21, 19),
            (170, 24, -24, 20),
            (175, 32, -26, 21),
            (179, 47, -28, 23),
            (182, 60, -30, 25),
            (187, 68, -32, 28),
            (196, 72, -34, 36),
            (208, 69, -35, 52),
            (220, 65, -34, 65),
            (235, 62, -32, 69),
            (257, 60, -25, 68),
            (274, 53, -12, 69),
            (290, 48, -2, 71),
            (315, 41, 8, 74),
            (323, 41, 10, 74),
            (341, 49, 4, 72),
            (358, 62, -11, 71),
            (375, 70, -25, 67),
            (393, 75, -36, 63),
            (408, 72, -35, 58),
        ],
        torso,
        step=3,
        segments=68,
    )
    yield loft(
        "Bandeau",
        [
            (223, 65, -35, 69),
            (225, 66, -36, 71),
            (234, 69, -35, 77),
            (248, 70, -31, 81),
            (258, 67, -27, 80),
            (271, 61, -19, 74),
            (282, 55, -10, 72),
            (291, 51, -4, 75),
            (294, 50, -3, 75),
        ],
        torso,
        step=2,
        segments=68,
        cloth=True,
    )
    for side, sign in (("L", 1), ("R", -1)):

        def mirrored(y, t, *args, sign=sign):
            x, d = ellipse(y, t, *args)
            return x * sign, d

        def trouser(y, t, w, back, front, blend, start, sign=sign):
            # Half-waist to individual leg: blend two elliptical cross sections
            # while keeping the vertical centre seam inside the opposite panel.
            # Stagger the internal wall away from the visible centre line.
            start *= seam if start < 0 else 1
            x = start + (w - start) * (0.5 + 0.5 * sin(t))
            waist = sqrt(max(0, 1 - (x / w) ** 2)) * min(
                1, sqrt(max(0, (x - start) / 0.55))
            )
            # Keep the outer shell round across the centre until the crotch.
            u = min(1, max(0, (y - 424) / 35))
            fade = u * u * (3 - 2 * u)
            mix = blend * (fade + (1 - fade) * (1 - gauss(x / 32)))
            q = (1 - mix) * waist + mix * abs(cos(t))
            d = (back + front) / 2 + (front - back) / 2 * q * (1 if cos(t) > 0 else -1)
            return x * sign, d

        yield loft(
            "Hem_" + side,
            [
                (373, 72, -27, 71, 0, -5),
                (377, 74, -31, 71, 0, -5),
                (390, 81, -41, 68, 0.03, -5),
                (408, 88, -47, 64, 0.07, -5),
                (423, 90, -48, 63, 0.18, -5),
                (438, 91, -45, 62, 0.41, -4),
                (449, 91, -42, 63, 0.73, -2),
                (459, 91, -39, 63, 0.95, 0.4),
                (481, 89, -35, 63, 1, 1),
                (488, 88, -35, 63, 1, 0.2),
            ],
            trouser,
            step=2,
            segments=64,
            cloth=True,
        )
        yield loft(
            "Leg_" + side,
            [
                (466, 45, 38, -24, 52),
                (487, 44, 42, -32, 60),
                (510, 42, 40, -31, 59),
                (540, 39, 34, -27, 54),
                (568, 34, 30, -21, 50),
                (600, 29, 27, -16, 43),
                (619, 26, 25, -15, 41),
                (636, 25, 24, -17, 42),
                (649, 26, 23, -19, 40),
                (663, 28, 23.5, -24, 35),
                (680, 31, 24, -31, 28),
                (710, 32, 28.5, -40, 25),
                (734, 31.5, 29, -42, 23),
                (761, 30, 27, -40, 20),
                (800, 29, 21, -33, 15),
                (842, 28, 15, -27, 11),
                (878, 25, 13, -24, 11),
                (895, 23, 15, -24, 13),
                (902, 22, 15, -24, 16),
                (913, 22, 14, -26, 24),
                (925, 23, 14, -29, 36),
                (938, 24, 15, -32, 60),
                (946, 25, 19, -32, 76),
                (952, 26, 21, -31, 79),
                (958, 26, 21, -28, 73),
                (962, 26, 18, -23, 68),
                (963, 26, 14, -14, 63),
                # Rings under the sole stop a single planar cap bridging the arch.
                *[
                    (963 + 0.9 * k / 5, 26, 14 - 2 * k, -14 + 6 * k, 63 - 6 * k)
                    for k in range(1, 6)
                ],
            ],
            mirrored,
            step=4,
            segments=40,
        )
        for i, (x, r, length) in enumerate(
            [(10, 6.4, 90), (21, 5.2, 89), (31, 4.6, 86), (40, 4.1, 82), (47, 3.7, 77)]
        ):
            yield loft(
                f"Toe_{side}{i}",
                [
                    (949 + i, x, 0.6, 63, 67),
                    (952 + i * 0.4, x, r * 0.88, 56, length - 5),
                    (956, x, r, 57, length),
                    (961, x, r * 0.9, 63, length - 1),
                    (963.6 - i * 0.35, x, r * 0.5, 67, length - 5),
                ],
                mirrored,
                step=1.5,
                segments=16,
            )
        yield loft(
            "Arm_" + side,
            [
                (182, 56, 4, -9, 3),
                (186, 57, 15, -20, 14),
                (193, 59, 21, -25, 21),
                (204, 62, 23, -29, 23),
                (216, 66, 22, -31, 22),
                (238, 75, 21, -35, 19),
                (260, 89, 20, -42, 11),
                (282, 102, 19, -50, -14),
                (294, 110, 19, -55, -20),
                (314, 128, 22, -67, -30),
                (340, 144, 21, -78, -42),
                (369, 166, 16, -89, -59),
                (394, 185, 14, -101, -72),
                (406, 193, 14, -104, -76),
                (417, 201, 17, -104, -78),
                (431, 207, 20, -103, -78),
                (441, 209, 18, -101, -80),
                (445, 209, 11, -98, -84),
                (448, 209, 2, -93, -89),
            ],
            mirrored,
            step=2.1,
            segments=52,
            inward=inward,
        )
        # Keep the wrist section fixed. Turn the entire digit fan, including
        # depth and thenar relief, so the thumb remains next to the index.
        if inward:
            digits = [
                (189, 414, 189, 456, 5.4),
                (193, 433, 212, 468, 4.35),
                (203.5, 433, 225, 479, 4.45),
                (213, 432, 237, 476, 4.2),
                (221, 429, 248, 468, 3.85),
            ]
        else:
            digits = [
                (205, 412, 235, 438, 6.25),
                (221, 430, 242, 468, 4.45),
                (212, 434, 226, 479, 4.55),
                (202, 433, 213, 476, 4.35),
                (194, 428, 196, 468, 3.85),
            ]
        for i, (x0, y0, x1, y1, r) in enumerate(digits):
            finger = []
            for t, size in [
                (0, 0.64),
                (0.2, 1.1),
                (0.55, 0.94),
                (0.8, 0.79),
                (0.92, 0.65),
                (1, 0.22),
            ]:
                d = -92 + 6 * t + (4 * t if i == 0 else 0) + 3 * sin(pi * t)
                if inward:
                    # Turn around the palm centre at depth -91. Keep the
                    # opposable thumb clear of the index finger at the web.
                    d = -182 - d - (6.5 * sin(pi * t) if i == 0 else 0)
                if i == 0:
                    size *= 1.42 - 0.46 * t
                finger.append(
                    (
                        y0 + (y1 - y0) * t,
                        x0 + (x1 - x0) * t,
                        r * size,
                        d - r * size,
                        d + r * size,
                    )
                )
            yield loft(
                f"Finger_{side}{i}",
                finger,
                mirrored,
                step=2.5,
                segments=16,
                inward=inward,
            )


def scale_for(name, fit):
    if name.startswith(("Ear_", "Eye_", "Face")):
        return fit.get("head_width", 1), fit.get("head_depth", 1)
    if name.startswith(("Arm_", "Finger_")):
        return fit.get("span", 1), 1
    if name.startswith(("Leg_", "Toe_")):
        return fit.get("legs", 1), 1
    return 1, 1


def rim_rows(eye, fit, upper):
    """The exact support stations used by the two lid lofts."""
    for i in range(63):
        t = i / 62
        u = -0.90 + (1.9 if eye.join else 1.915) * t
        w = (
            sqrt(max(0, 1 - u * u) / (1 + eye.arch * u * u))
            if u >= 0
            else max(0, 1 - abs(u / 0.915) ** 2.45) ** (1 / 2.45)
        )
        if u > 0.76:
            w = max(w, (0.42 if upper else 0.30) * (1.05 - u) / 0.29)
        if u > 0:
            w *= 1 + (0.062 if upper else 0.102) * sin(pi * min(1, u)) ** 2
        dy = (eye.tilt * 0.81 - 0.08) * u + (
            -1 if upper else 1
        ) * w * eye.h * fit.get("aperture", 1)
        if upper:
            dy += 0.36 * gauss((u - 0.68) / 0.23) - 0.14 * gauss((u + 0.10) / 0.27)
        row = eye.y + dy + (-1.25 if upper else 0.57)
        if eye.join:
            # The secondary relief lofts must meet at the primary
            # aperture, including in depth after the support lookup.
            end = eye.y + (eye.tilt * .81 - .08)
            row += (end - row) * smoothstep((u - .87) / .13)
        yield t, u, row


def reliefs(guide, fit, temples):
    """Closed transverse lofts fitted to the actual skin. All dimensions in rig units."""
    import numpy as np

    eye = Orbit(guide, fit)
    rows = []
    ys = []
    for y, arc in temples:
        mid = max(arc, key=lambda p: p[1])[0]
        row = sorted((x, d) for d, x in arc if d >= mid)
        if len(row) > 2:
            ys.append(y)
            rows.append(np.asarray(row).T)

    def support(x, y):
        i = min(len(ys) - 1, max(1, bisect_left(ys, y)))
        a, b = ys[i - 1 : i + 1]
        d, e = (np.interp(abs(x), *row) for row in rows[i - 1 : i + 1])
        return d + (e - d) * (y - a) / (b - a)

    def transverse(name, points):
        lines = []
        for x, y, d, h, w in sorted(points):
            section = []
            for k in range(14):
                q = k * pi / 7
                section.append(
                    f"({(y - FLOOR + h * cos(q)) * MM:.4f},{-(d + w * sin(q)) * MM:.4f})"
                )
            lines.append(f"({x * MM:.4f},[{','.join(section)}])")
        return f'{name} = loft([{",".join(lines)}]) | pivot("origin") | rot(0,90,0) | smooth(115) | mat("Peach",color={SKIN},roughness=0.74)'

    calibrated=bool(getattr(guide, "profile_chart", None))
    for upper in (True, False):
        arc = []
        for t,u,row in rim_rows(eye,fit,upper):
            y = 19 + (row - 19) * guide.hh / 128
            x = (eye.x + eye.half_width * u) * guide.face_scales(row, fit)[0]
            taper = 0.12 + 0.88 * sin(pi * t) ** 0.55
            h = taper * (2.29 if upper else 1.74)
            z = support(x, y)
            radius = taper * (4.22 if upper else 2.61)
            d = z - taper * (1.84 if upper else 2.12)
            if calibrated:
                if upper:
                    # Reduce the forward overhang, not the height of the opening.
                    radius -= taper*.79
                    h *= .86
                else:
                    h *= 1 + .19*smoothstep((u-.2)/.65)
            if not upper and getattr(guide, "static_detail", False):
                # Embed the lower rim into its actual cheek support while
                # retaining the aperture and a narrow raised lid margin.
                d += taper*(.15*fit.get("sill_support",1)-.16*fit.get("sill_blend",1))
                h *= 1.13
            if eye.join:
                blend = smoothstep((u-.78)/.22)
                d += blend * (z - .42 - d)
                h += blend * (.23 - h)
                radius += blend * (.35 - radius)
            arc.append((x, y, d, h, radius))
        # Remove the sampling ripple at the contact with the orbital rim.
        for _ in range(6):
            arc = (
                [arc[0]]
                + [
                    (x, (a[1] + 2 * y + b[1]) / 4, (a[2] + 2 * d + b[2]) / 4, h, r)
                    for a, (x, y, d, h, r), b in zip(arc, arc[1:], arc[2:])
                ]
                + [arc[-1]]
            )
        for sign, label in ((1, "L"), (-1, "R")):
            name = ("FaceRim_" if upper else "FaceSill_") + label
            yield transverse(name, [(sign * x, y, d, h, r) for x, y, d, h, r in arc])
    span = getattr(guide, "smile_span", None) if getattr(guide,"static_detail",False) else None
    for upper in (True, False):
        arc = []
        for i in range(39):
            u = i / 19 - 1
            taper = 0.07 + 0.93 * (1 - u * u) ** 0.65
            x = u * guide.hh * guide.portrait.get("lip_w", span or 0.115) / 2
            y = 19 + guide.hh * (guide.portrait.get("lip_y", 0.85) - 0.010 * u * u)
            y += ((-1.06 if upper else 1.30) if calibrated else (-0.82 if upper else 1.02)) * taper
            z = support(x, y)
            arc.append(
                (
                    x,
                    y,
                    z - (1.82 if calibrated else 1.44 if span else 1.22) * taper,
                    (0.75 if upper else 0.99) * (2.47 if calibrated else 1.34 if span else 1) * taper,
                    (2.21 if calibrated else 1.79) * fit.get("lip_relief", 1) * taper,
                )
            )
        yield transverse("FaceVermilion" if upper else "FaceLip", arc)
    wing = None
    if guide.toon and not guide.portrait and getattr(guide, "wing_evidence", False):
        from face_fit import lash_support
        wing = lash_support(guide)
    # Registered portraits already project the entire lash onto the eyelid.
    # Add a separate lash only with independent multi-view support for its tip.
    if wing or (guide.toon and not eye.join and "lash_w" in guide.portrait and "spacing" in guide.portrait):
        target = guide.core_target if wing else guide.portrait
        front = guide.faces[0]
        cx, top, height = (
            front.cx / guide.hs,
            front.top / guide.hs,
            front.height * guide.chin / guide.hs,
        )
        # Locate the outer lash on each side of the portrait. Only use pixels
        # in the heavy upper stroke. Ignore fine brow, crease and ear contours.
        pixels = np.asarray(guide.head)
        supports = {}
        for sign, label in ((1, "L"), (-1, "R")):
            pupil = target["spacing"] / 2
            band = target["iris_w"]
            guide_y = target["eye_y"]
            col = round(cx + sign * (pupil + 0.50 * band) * height)
            y1, y2 = (
                round(top + (guide_y - 0.10) * height),
                round(top + guide_y * height),
            )
            ys_dark = np.flatnonzero(pixels[y1:y2, col, 1] < 87)
            if len(ys_dark) < 0.012 * height:
                continue
            line = max(
                np.split(ys_dark, np.where(np.diff(ys_dark) > 1)[0] + 1), key=len
            )
            if len(line) < 0.01 * height:
                continue
            mid = y1 + (line[0] + line[-1]) / 2
            delta = (mid - top) / height - guide_y
            # Use one tapered support for the forked stroke. Two separate
            # free tips can cross and form a loop when viewed from the side.
            name = f"FaceLash_{label}"
            uv = (col / guide.head.width, float(mid / guide.head.height))
            arc = []
            tip = (wing[0] if wing else 1.19) * (1 + 0.45 * (fit.get("lash_span", 1) - 1))
            reach = ((wing[1] if wing else 0.299) + 0.085 * (fit.get("lash_depth", 1) - 1)) * guide.hh
            shorten = wing and getattr(guide,"trim_fork",False)
            if shorten:
                tip -= min(.136, .38*(tip-1.22))
            for k in range(24):
                t = k / 23
                x = (pupil + band * (0.591 + (tip - 0.591) * t)) * guide.hh
                v = delta - 0.003 + 0.029 * sin(t * pi * 0.55) - 0.003 * t**6
                if wing:
                    # Match the measured tip while the root remains on skin.
                    v = delta + (.003 if calibrated else .016)*sin(pi*t) + t*(wing[2] - guide_y - delta)
                    if shorten:
                        v -= .010*t**3
                y = 19 + (guide_y + v) * guide.hh
                if k == 0:
                    depth = support(x, y) + 0.6
                z = depth + (reach - depth) * t + sin(t * pi) * 0.32
                h = guide.hh * (0.0041 * (1 - t * t) + 0.0007)
                arc.append((sign * x, y, z, h, 0.84 * (1 - t * t) + 0.12))
            supports[name] = (uv, arc)
        if wing and len(supports) != 2:
            return
        if wing:
            guide.lash_support = dict(span=tip, depth=reach/guide.hh, height=wing[2]-(.010 if shorten else 0))
        for name, (uv, arc) in supports.items():
            guide.lashes[name] = uv
            yield transverse(name, arc)


def scene(fit, guide=None):
    temples = []
    if guide and getattr(guide, "toon", False):
        guide.lashes = {}
        guide.lash_support = None
    draw = partial(loft, guide=guide, fit=fit, temples=temples)
    lines = []
    for part in (
        *(eyeballs(draw, guide, fit) if guide else ()),
        *head_parts(
            draw, (1 + guide.ear_flare) * fit.get("ear_flare", 1) if guide else 1, fit, guide
        ),
        *(reliefs(guide, fit, temples) if guide and (guide.toon or getattr(guide, "static_detail", False)) else ()),
        *body_parts(draw, fit.get("seam", 1), thumbs_inward(guide, fit)),
    ):
        if guide and guide.gender == "male" and part.startswith("Bandeau "):
            continue
        sx, sy = scale_for(part.split(" ", 1)[0], fit)
        lines.append(part + f" | scale({sx:.6f},{sy:.6f},1)")
    return "\n".join(lines) + "\n"


def sample_body(guide, name, x, y, d, cloth):
    strap = 0
    if guide.straps and name == "Torso" and y < 293:
        # Undo the chest registration so the straps meet the top of the bandeau.
        row = 293 - (293 - y) / (1 - (guide.hh - 128) / 146)
        if 160 < row < 227:
            lateral = abs(x) / guide.trunk(row)
            flare = min(1, max(0, (row - 178) / 38)) ** 2
            # Torso now includes both arms. Bound the neckline by the armhole
            # so its outward-rising curve cannot colour the fused upper arms.
            neckline = max(
                lateral - 34 + flare * 20, row - 214 + 19 * (lateral / 55) ** 2
            )
            armhole = 48 + flare * (10 + min(0, d / 5)) - lateral
            strap = max(0, min(1, 0.5 + min(neckline, armhole, 225 - row) / 3.5))
    front = guide.views[0]
    scale = front.height / 945
    point = (
        round((front.cx + x * scale) / guide.bs),
        round((front.top + (y - 19) * scale) / guide.bs),
    )
    base = guide.cloth if cloth else guide.skin
    if strap:
        base = tuple(a * (1 - strap) + b * strap for a, b in zip(base, guide.cloth))
    rgb = (
        guide.body.getpixel(point)
        if 0 <= point[0] < guide.body.width and 0 <= point[1] < guide.body.height
        else base
    )
    weight = (0.16 if cloth else 0.25) * max(0, min(1, (d + 8) / 23))
    if name == "Torso":
        weight *= max(0, min(1, (y - (181 if getattr(guide, "static_detail", False) else 158)) / 30))
    if (
        abs((base[0] - base[1]) - (rgb[0] - rgb[1])) > 14
        or max(abs(a - b) for a, b in zip(base, rgb)) > 42
    ):
        weight = 0
    return tuple(
        (((a * (1 - weight) + b * weight) / 255 + 0.055) / 1.055) ** 2.4
        for a, b in zip(base, rgb)
    )


def lift_arch(doc, data, attrs, pos, start, stride, fit, guide):
    """Raise the midfoot between the two load-bearing pads. Transform normals
    by the inverse transpose of this vertical shear. Keep the ankle fixed."""
    normals = doc["accessors"][attrs["NORMAL"]]
    view = doc["bufferViews"][normals["bufferView"]]
    nstart = view.get("byteOffset", 0) + normals.get("byteOffset", 0)
    low = float("inf")
    vertices = [
        struct.unpack_from("<fff", data, start + i * stride)
        for i in range(pos["count"])
    ]
    mid = (
        min(x for x, y, z in vertices if y < 0.045)
        + max(x for x, y, z in vertices if y < 0.045)
    ) / 2
    sign = 1 if mid > 0 else -1
    centre = (guide.spine(957) + 13 * guide.leg_depth(957)) * MM / 1000
    width = 0.034 * guide.leg_depth(957)
    for i, (x, y, z) in enumerate(vertices):
        if y > 0.065:
            continue
        lateral = sign * (x - mid) / 0.04
        u = (z - centre) / width
        w = gauss((y / 0.030) ** 2) * gauss(u)
        lift = fit.get("arch", 1) * 0.0108 * w * (1 - 0.38 * lateral)
        low = min(low, y + lift)
        struct.pack_into("<f", data, start + i * stride + 4, y + lift)
        a = nstart + i * view.get("byteStride", 12)
        nx, ny, nz = struct.unpack_from("<fff", data, a)
        ny /= 1 - 4 * lift * y**3 / 0.030**4
        nx += ny * sign * 0.38 / 0.04 * fit.get("arch", 1) * 0.0108 * w
        nz += ny * 2 * u * lift / width
        length = sqrt(nx * nx + ny * ny + nz * nz)
        struct.pack_into("<fff", data, a, nx / length, ny / length, nz / length)
    pos["min"][1] = low


def finish_glb(raw, fit, guide, report):
    """Keep Sculta's meshes and normals. Add GLTF texture coordinates and vertex colors."""
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    data = bytearray(raw[28 + size :])

    def add_buffer(blob, target=None):
        view = {"buffer": 0, "byteOffset": len(data), "byteLength": len(blob)}
        if target:
            view["target"] = target
        doc["bufferViews"].append(view)
        data.extend(blob)
        data.extend(bytes(-len(data) % 4))
        return len(doc["bufferViews"]) - 1

    from mesh_repair import rebuild, tangent_frame

    report["topology"] = rebuild(doc, data, add_buffer, fit, getattr(guide, "static_detail", False), bool(getattr(guide, "profile_chart", None)), getattr(guide,"lip_planes",False))
    if guide.toon and getattr(guide, "static_detail", False) and getattr(guide, "static_registration", False):
        import lid_registration
        report["lid_registration"] = lid_registration.fit(doc, data, guide.bone.get("temporal_lower"))
    texture = guide.material(fit)
    img = add_buffer(texture)
    if look:=getattr(guide,"surface_look",None):
        import portrait_look
        extra=doc.setdefault("extras",{})
        extra.update(galateaStyle=look["id"],portraitLook=look,neckSkin=list(map(float,guide.skin)))
        if look["ink"]:
            extra["portraitInk"]=look["ink"]
        if chart:=portrait_look.profile(guide,doc,data):
            extra["portraitUV"]=chart
    if guide.toon:
        doc.setdefault("extras", {})["galateaStyle"] = "jp_anime"
        if getattr(guide, "static_detail", False):
            # Shared skin lighting at the boundary of the portrait atlas.
            doc["extras"]["neckSkin"] = list(map(float,guide.skin))
            if span := getattr(guide,"smile_span",None):
                doc["extras"].update(smileSpan=span, oralProjection=2)
            if getattr(guide,"static_registration",False):
                import static_kernel
                if ink := static_kernel.outline(guide):
                    doc["extras"]["portraitInk"]=ink
        marks = guide.portrait
        if getattr(guide, "static_detail", False) and not marks:
            marks = getattr(guide, "core_target", None) or {}
        if all(marks.get(key) for key in ("spacing", "eye_y", "iris_w", "iris_h")):
            face = guide.faces[0]
            width, height = guide.head.size
            doc["extras"]["portraitUV"] = {
                "irisScale": fit.get("iris_profile", 1),
                "lowerArc": fit.get("sclera_arc", 1),
                "center": [face.cx / guide.hs / width, face.top / guide.hs / height],
                "eye": [
                    marks["spacing"] / 2,
                    marks["eye_y"],
                    marks["iris_w"],
                    marks["iris_h"],
                ],
                "unit": [guide.head_height / width, guide.head_height / height],
            }
            if getattr(guide, "core_target", None) and getattr(guide,"static_detail",False):
                side = getattr(guide,"side_core",None)
                if side:
                    # Register the projected pigment to the actual corneal apex.
                    # Mesh positions are in metres with Y up, Z anterior.
                    by_name = {m["name"]:m for m in doc["meshes"]}
                    def positions(name):
                        attrs = by_name[name]["primitives"][0]["attributes"]
                        return doc["accessors"][attrs["POSITION"]]
                    eye = positions("Eye_L")
                    # The face mesh includes the neck and torso after welding.
                    from mesh_repair import attribute
                    unified = by_name["Face"]
                    regions = unified["extras"]["regions"]
                    start = sum(list(regions.values())[:list(regions).index("Face")])
                    idx = unified["primitives"][0]["attributes"]["POSITION"]
                    levels = attribute(doc,data,idx)[start:start+regions["Face"],1]
                    size = float(levels.max()-levels.min())
                    del levels
                    doc["extras"]["portraitUV"].update(
                        coreDepth=float(eye["max"][2])/size, coreSpan=side)
                    if chart := getattr(guide,"profile_chart",None):
                        doc["extras"]["portraitUV"].update(profileChart=chart)
                        if getattr(guide,"landmarks",None):
                            doc["extras"]["portraitUV"]["jaw"]=guide.landmarks["jaw"]
                            if getattr(guide,"side_lip",None):
                                doc["extras"]["portraitUV"]["lipChart"]=guide.side_lip["uv"]
                    if curve := getattr(guide,"profile_curve",None):
                        doc["extras"]["portraitUV"].update(fringe=curve,revision=2)
                        if getattr(guide,"optical_axis",None) is not None:
                            doc["extras"]["portraitUV"].update(revision=3,axisShift=guide.optical_axis)
                            if getattr(guide,"arc_fit",False):
                                doc["extras"]["portraitUV"]["arcFit"]=True
            mapping = doc["extras"]["portraitUV"]
            if (getattr(guide, "static_detail", False) and
                    "profileChart" not in mapping and "fringe" not in mapping):
                from face_fit import temple_limits
                if limits := temple_limits(texture, mapping):
                    # A clean strip alone does not prove a folded projection.
                    # The neutral reviewer trials each side before enabling it.
                    report["temple_limits"] = limits

    doc["images"] = [{"name": "Portrait", "bufferView": img, "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = []
    for name in ("Porcelain", "Peach", "Mist", "Cornea"):
        pbr = {"metallicFactor": 0, "roughnessFactor": 0.76}
        if name in ("Porcelain", "Cornea"):
            if name == "Cornea":
                pbr["roughnessFactor"] = 0.32
            pbr["baseColorTexture"] = {"index": 0}
        doc["materials"].append({"name": name, "pbrMetallicRoughness": pbr})
    for mesh in doc["meshes"]:
        name = mesh["name"]
        sx, sz = scale_for(name, fit)
        uv = name.startswith(("Face", "Ear_", "Eye_"))
        cloth = name.startswith(("Bandeau", "Shorts", "Hem_"))
        for primitive in mesh["primitives"]:
            primitive["material"] = (
                3 if name.startswith("Eye_") else 0 if uv else 2 if cloth else 1
            )
            attrs = primitive["attributes"]
            pos = doc["accessors"][attrs["POSITION"]]
            view = doc["bufferViews"][pos["bufferView"]]
            start = view.get("byteOffset", 0) + pos.get("byteOffset", 0)
            if name.startswith("Leg_"):
                lift_arch(
                    doc, data, attrs, pos, start, view.get("byteStride", 12), fit, guide
                )
                if getattr(guide, "foot_target", None):
                    from static_registration import fit_sole
                    from mesh_repair import attribute
                    coords=attribute(doc,data,attrs["POSITION"])
                    guide.foot_proof[name]=fit_sole(coords, attribute(doc,data,attrs["NORMAL"]),
                                                    guide.foot_target, 1.7)
                    pos.update(min=coords.min(axis=0).tolist(),max=coords.max(axis=0).tolist())
                    del coords
            buf = bytearray()
            zones=mesh.get("extras",{}).get("regions",{})
            skin="Face" in zones
            if skin:
                colors=bytearray()
                labels=[k for k,count in zones.items() for _ in range(count)]
                base=[((v/255+.055)/1.055)**2.4 for v in guide.skin]
                from mesh_repair import attribute
                from static_relief import pinna_pigment
                pigments=pinna_pigment(guide,attribute(doc,data,attrs["POSITION"]).copy(),labels,attribute(doc,data,attrs["NORMAL"]).copy(),attribute(doc,data,primitive["indices"]).copy(),fit)
                chart=guide.faces[0]
                height=guide.head.height*guide.hs
            for i in range(pos["count"]):
                xyz = struct.unpack_from(
                    "<fff", data, start + i * view.get("byteStride", 12)
                )
                x, h, d = [v * 1000 / MM for v in xyz]
                y = FLOOR - h
                if skin:
                    zone=labels[i]
                    tint=pigments[i]
                    if zone.startswith("Ear_"):
                        # Both pinnae stay in the clear lateral margin. Use a
                        # side projection so the rim never crosses painted ink.
                        side=1 if x>0 else -1
                        u=(chart.cx+side*guide.radius*(1.12+.07*d/guide.hh))/(guide.head.width*guide.hs)
                        v=(chart.top+(y-19)/guide.hh*guide.chin*chart.height)/height
                    elif zone.startswith("Face"):
                        u,v=guide.uv("Face",x/sx,y,d/sz,fit)
                    else:
                        # Reuse the unpainted strip under the chin, without a
                        # duplicate UV seam or a second lighting normal.
                        u=(chart.cx+guide.radius*max(-1,min(1,x/200)))/(guide.head.width*guide.hs)
                        v=(chart.top+(.983+.016*max(0,min(1,y/FLOOR)))*guide.chin*chart.height)/height
                        rgb=sample_body(guide,"Torso",x,y,d,False)
                        tint=tuple(min(1,c/k) for c,k in zip(rgb,base,strict=True))
                    buf.extend(struct.pack("<ff",u,v))
                    colors.extend(struct.pack("<fff",*tint))
                elif uv:
                    buf.extend(
                        struct.pack("<ff", *guide.uv(name, x / sx, y, d / sz, fit))
                    )
                else:
                    buf.extend(
                        struct.pack("<fff", *sample_body(guide, name, x, y, d, cloth))
                    )
            attrs["TEXCOORD_0" if uv else "COLOR_0"] = len(doc["accessors"])
            doc["accessors"].append(
                {
                    "bufferView": add_buffer(buf, 34962),
                    "componentType": 5126,
                    "count": pos["count"],
                    "type": "VEC2" if uv else "VEC3",
                }
            )
            if skin:
                attrs["_VISIBILITY"]=len(doc["accessors"])
                doc["accessors"].append(dict(bufferView=add_buffer(struct.pack("<f",1.)*pos["count"],34962),componentType=5126,count=pos["count"],type="SCALAR"))
                tangent=tangent_frame(doc,data,primitive,buf)
                attrs["TANGENT"]=len(doc["accessors"])
                doc["accessors"].append(dict(bufferView=add_buffer(tangent,34962),componentType=5126,count=pos["count"],type="VEC4"))
            if uv:
                # Reserve linear vertex multipliers for the occlusion bake.
                attrs["COLOR_0"] = len(doc["accessors"])
                doc["accessors"].append(
                    {
                        "bufferView": add_buffer(
                            colors if skin else struct.pack("<fff", 1, 1, 1) * pos["count"], 34962
                        ),
                        "componentType": 5126,
                        "count": pos["count"],
                        "type": "VEC3",
                    }
                )
    doc["buffers"][0]["byteLength"] = len(data)
    return pack_portrait(doc, data)


def pack_portrait(doc, data):
    """Serialize a portrait without touching any binary buffer offsets."""
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    return (
        struct.pack(
            "<4sIII4s", b"glTF", 2, 28 + len(meta) + len(data), len(meta), b"JSON"
        )
        + meta
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def sculta():
    binary = Path(__file__).resolve().parent / "bin/sculta"
    if binary.is_file():
        return binary
    path = shutil.which("sculta")
    if not path:
        raise ValueError("没有找到 Sculta，请检查应用是否完整")
    return Path(path)
