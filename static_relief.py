"""Neutral loft details in the reference axes, before character registration."""

from math import cos, exp, sin


def bell(x):
    return exp(-x * x)


def sculpt(name, y, t, x, z, params, rows, facing, fit):
    side = 1 if "_L" in name else -1
    u, v = sin(t), cos(t)
    front, back = max(0, v), max(0, -v)

    def band(level, height):
        return bell((y - level) / height)

    if name == "Torso":
        # Narrow the neck shaft, blending out below the attachment. Fill
        # the posterior wedge toward the skull without moving the jaw.
        join = 5 * (fit.get("neck_join", 1) - 1)
        x *= 1 - 0.085 * join * band(149, 19)
        z -= join * back**2 * 4.4 * band(121, 12)
        z -= join * front**2 * 1.65 * band(146, 17)
        a = abs(x)
        # Sternomastoid tapers from behind the jaw to the sternal heads.
        ridge = 6 + 0.33 * (183 - y)
        z += front * (
            fit.get("neck_relief", 1) * 1.38 * band(166, 18) * bell((a - ridge) / 4.8)
            - 0.88 * band(187, 5) * bell(a / 5.8)
        )
        # The clavicle changes curvature at its lateral third.
        line = 192 - 0.13 * a + 1.4 * sin(a / 10)
        z += (
            front
            * bell((a - 32) / 25)
            * (2.1 * band(line, 4.3) - 1.06 * band(line - 6, 5))
        )
        z -= back * band(191, 20) * bell(a / 5) * 0.63
        return x, z

    if name.startswith("Arm_"):
        # Rounded deltoid, anterior and posterior muscle masses, olecranon.
        radius = (
            1.56 * band(211, 19) * max(u, 0) ** 2
            - 0.63 * band(238, 11) * max(u, 0) ** 2
            + 1.78 * band(254, 22) * front**3 * bell((u + 0.18) / 0.74)
            + 1.39 * band(243, 26) * back**2
            - 1.36 * band(288 + 4 * u, 6) * front**3
            + 1.92 * band(295, 8) * back**4
        )
        # Follow the forearm rotation, separating the proximal extensor
        # volume from the tendon plane, then fade into the wrist bones.
        radius += (
            1.54 * band(325, 26) * bell((u + 0.57 - 0.008 * (y - 323)) / 0.48) * front
            + 1.18 * band(318, 21) * back**2
            - 0.62 * band(363, 24) * bell((u - 0.22) / 0.36) * back
            + 1.05 * band(398 + 3 * u, 6) * u**4
        )
        radius *= fit.get("arm_relief", 1)
        x += side * u * radius
        z += v * radius
        # Flatten the dorsal palm and preserve the thenar eminence.
        z -= v * 1.85 * band(429, 16) * abs(v)
        z -= (
            facing
            * max(0, -v * facing)
            * band(433, 9)
            * sum(0.90 * bell((u - s) / 0.16) for s in (-0.53, -0.04, 0.42, 0.83))
        )
    elif name.startswith("Finger_"):
        i = int(name[-1])
        q = (y - rows[0][0]) / (rows[-1][0] - rows[0][0])
        # Broad proximal and smaller distal knuckles, distal pulp, blunt tip.
        joint = (
            (
                0.105 * bell((q - 0.49) / 0.085)
                + 0.082 * bell((q - 0.756) / 0.057)
                - 0.042 * bell((q - 0.63) / 0.078)
            )
            if i
            else 0.083 * bell((q - 0.61) / 0.09)
        )
        joint *= fit.get("knuckles", 1)
        pad = fit.get("fingertips", 1) * bell((q - 0.905) / 0.073)
        r = params[1]
        # Maintain the web space between the index and middle knuckles.
        x -= side * facing * (0, -0.62, 0.19, 0, 0)[i] * bell((q - 0.48) / 0.23)
        x += side * u * r * (joint + 0.095 * pad)
        z += v * r * (joint + pad * (0.09 + 0.11 * facing * v))
        # Fingers curl progressively toward the palm, never shifting the web.
        z += (
            fit.get("rest_curl", 1)
            * facing
            * (1.5, 3.6, 4.5, 5.6, 6.5)[i]
            * max(0, (q - 0.32) / 0.68) ** 2
        )
        x -= side * facing * (0, 0.4, -0.35, -1.4, -2.9)[i] * q * q
    elif name.startswith("Leg_"):
        # Medial quadriceps ends lower. The kneecap has a broad superior
        # border and a narrow attachment to the patellar tendon.
        radius = (
            1.38 * band(554, 40) * front**2
            + 1.93 * band(608, 21) * bell((u + 0.54) / 0.34) * front
            + 1.33 * band(575, 32) * bell((u - 0.68) / 0.42) * front
            + 2.03
            * band(636, 14)
            * bell(u / (0.36 + 0.08 * bell((y - 626) / 14)))
            * front
            - 0.73 * band(655, 6) * front**4
            + 1.12 * band(668, 9) * front**5
        )
        # Paired gastrocnemius lobes, tibial ridge and Achilles tendon.
        radius += (
            2.16 * band(736, 35) * back * bell((u + 0.43) / 0.44)
            + 1.48 * band(713, 30) * back * bell((u - 0.48) / 0.49)
            + 1.35 * band(751, 83) * front * bell((u + 0.16) / 0.24)
            + 1.32 * band(856, 46) * back * bell(u / 0.36)
            + fit.get("ankle_relief", 1) * 1.89 * band(896 + 4 * u, 8) * u**6
        )
        radius *= fit.get("leg_relief", 1)
        x += side * u * radius
        z += v * radius
        # Follow the metatarsal heads onto the sloping dorsal side.
        bridge = (fit.get("toe_bridge", 1) - 1) * 5
        z += bridge * front**3 * band(949, 5.5) * (3.8 + 1.4 * max(u, 0))
        # Lateral metatarsal support below the fourth and fifth toes.
        x += side * 3.15 * band(954, 7.5) * max(0, u) ** 4 * bell((v - 0.44) / 0.41)
        # Replace the forward half-ellipse by a metatarsal fan. The medial
        # head extends further than the lateral head. Keep the sole pinned.
        fan = fit.get("metatarsal", 1) * bell(((y - 953.7) / 8.2) ** 2)
        x += side * fan * front * u * (11.8 + 1.7 * u)
        z += fan * front * (20 * u * u - 4.5 - 4.3 * u)
        # Round the heel and pull back the front support under the toe fan.
        z -= 1.1 * back**3 * band(944, 10) + 2.55 * front**3 * band(955, 7)
    elif name.startswith("Toe_"):
        i = int(name[-1])
        free = min(1, max(0, (z - 65) / 11))
        bridge = (fit.get("toe_bridge", 1) - 1) * 5
        z -= bridge * max(0, -v) ** 2 * (3.8 if i < 4 else 1.7)
        z += bridge * front**2 * band(954, 2.5) * (1.25 - 0.19 * i)
        # Flatten the dome on the hallux and spread the proximal pad
        # lengthwise into its metatarsal, leaving the lateral gaps intact.
        z -= (2.35 - 0.38 * i) * band(956, 3.25) * front**2
        z -= (3.6 if i == 0 else 1.8) * back**2 * band(956, 5)
        # Flatten each terminal pad toward the sole, retain a free distal tip.
        z -= free * front * fit.get("toe_dome", 1) * (2.2 - 0.21 * i) * band(953, 4)
        # Slight fan, graded tip lengths and a broad plantar pad.
        x += side * (
            (-0.63, 0, 0.12, 0.18, 1.02)[i]
            + u
            * params[1]
            * (-0.079 + free * (0.018 * band(959, 3) - 0.05 * band(954, 2)))
        )
        if i == 4:
            # Sink the proximal end into the lateral metatarsal pad.
            x -= side * 4.05 * max(0, -v) ** 3
            z -= 10.2 * max(0, -v) ** 2
        z += (
            fit.get("toe_pad", 1)
            * free
            * ((2.9 - 0.34 * i) * band(957, 4.3) - 0.83 * band(953 + i * 0.28, 1.9))
        )
    return x, z


def orbital_blend(sections, fit):
    """Fill the trough below the lid with a smooth meridional envelope."""
    import numpy as np

    y = np.asarray([h for h, _ in sections])
    h = y[-1] - y[0]
    t = (y - y[0]) / h
    x, z = np.asarray([r for _, r in sections]).transpose(2, 0, 1)

    def ramp(a):
        b = np.clip(a, 0, 1)
        return b * b * (3 - 2 * b)

    u = abs(x) / h
    edge = np.hypot((u - 0.18) / 0.136, (t[:, None] - 0.626) / 0.093)
    w = (
        ramp((edge - 0.96) / 0.29)
        * ramp((t[:, None] - 0.624) / 0.07)
        * ramp((0.85 - t[:, None]) / 0.075)
        * ramp((u - 0.055) / 0.07)
        * ramp((0.4 - u) / 0.09)
        * ramp((z / h - 0.08) / 0.13)
    )
    # Positive residuals are hollows. Preserve the nasal sidewall and
    # roll off corrections near the silhouette and the eyelid aperture.
    for r in (0.042, 0.027, 0.021):
        k = np.exp(-0.5 * ((t[:, None] - t[None, :]) / r) ** 2)
        dz = (k @ z) / k.sum(1, keepdims=True) - z
        z += (
            w
            * fit.get("infra_fill", 1)
            * 0.011
            * h
            * np.tanh(dz / (h * 0.011))
            * np.where(dz > 0, 0.93, 0.35)
        )
    for (_, ring), a, b in zip(sections, x, z, strict=True):
        ring[:] = zip(a, b)


def pinna_pigment(guide, positions, labels, normals, faces, fit):
    """Register profile ink to the outer cartilage. Bake bilinear samples in
    linear vertex colour to avoid UV discontinuities along the shared root."""
    import numpy as np

    color = np.ones_like(positions)
    surface=getattr(guide,"surface_look",None)
    if not guide.toon and not (surface and surface["ink"]):
        return color
    view = guide.faces[-1]
    x, y = view.cx / guide.hs, view.top / guide.hs
    h = view.height * guide.chin / guide.hs
    src = np.asarray(guide.head)[:, :, :3]
    rr, cc = np.nonzero(src[:, :, 1] < 145)
    u, t = (cc - x) / h, (rr - y) / h
    roi = (np.abs(u + 0.045) < 0.118) & (np.abs(t - 0.697) < 0.153)
    if surface:
        # Use the independently measured helix height. A fixed low cut clips
        # the upper fork on high-set ears and includes the neck outline.
        upper=(guide.ear_top-19)/128
        lower=upper+guide.ear_height/128
        roi=(np.abs(u+.065)<.14)&(t>upper-.026)&(t<lower+.014)
    # A soft neck shadow can touch the lobe and inflate the bounding box.
    # In that case isolate the dark ink core. Never widen the anatomy bounds.
    for mask in (roi, roi & (src[rr,cc,1] < 120)):
        if mask.sum() < 0.45*h:
            continue
        lo, hi = np.percentile(cc[mask], [0.5, 99.5])
        top, base = np.percentile(rr[mask], [0.5, 99.5])
        if .12*h < hi-lo < .22*h and .17*h < base-top < .29*h:
            break
    else:
        return color
    # Prefilter the pigment at the pinna vertex spacing. Point sampling
    # the thin ink stroke creates a dotted line when viewed in profile.
    from PIL import ImageFilter

    sigma = max(.68, h*(.0021 if getattr(guide,"profile_chart",None) else .0028))
    registered = getattr(guide, "landmarks", None)
    if registered:
        sigma = max(.78, h*.00174)
    src = np.asarray(guide.head.filter(ImageFilter.GaussianBlur(sigma)))[:, :, :3]
    if getattr(guide,"static_registration",False) and getattr(guide,"static_detail",False):
        # Restore contrast of the anti-aliased internal line at atlas scale.
        # Leave both the outer feather and the shared root untouched.
        low = np.asarray(guide.head.filter(ImageFilter.GaussianBlur(2.6*sigma)))[:, :, :3]
        src = np.clip(src + .78*np.minimum(src.astype(float)-low,0),0,255)
    for side, sign in (("L", 1), ("R", -1)):
        index = np.flatnonzero(np.asarray(labels) == "Ear_" + side)
        _, level, depth = positions[index].T
        rear, span = depth.min(), np.ptp(depth)
        crown, height = level.max(), np.ptp(level)
        # Project onto both sides of the cut; never threshold pigment on
        # boolean provenance. Fade to skin outside the registered ellipse.
        x, y, z = positions.T
        index = np.flatnonzero(
            (sign * x > 0)
            & (z >= rear)
            & (z <= rear + span)
            & (y <= crown)
            & (y >= crown - height)
        )
        u = (z[index] - rear) / span
        t = (crown - y[index]) / height
        # Crop the external outline. The silhouette comes from the mesh.
        cx = lo + (hi - lo) * (0.051 + 0.898 * u)
        cy = top + (base - top) * (0.049 + 0.902 * t)
        a, b = cx.astype(int), cy.astype(int)
        dx, dy = (cx - a)[:, None], (cy - b)[:, None]
        rgb = (1 - dy) * ((1 - dx) * src[b, a] + dx * src[b, a + 1]) + dy * (
            (1 - dx) * src[b + 1, a] + dx * src[b + 1, a + 1]
        )
        if registered:
            # Sharpen only the interior stroke, keeping the lobe and free rim clear.
            weight=np.clip((.43-np.hypot(u-.5,t-.47))/.09,0,1)
            value=np.clip((180-rgb[:,1])/64,0,1)
            rgb-= (15*weight*value*(1-value)*4)[:,None]
        tint = np.clip((np.maximum(0,rgb) / np.maximum(1, guide.skin)) ** 2.2, 0.1, 1)
        # A feathered window protects the free edge and posterior surface.
        feather = np.clip(
            (1 - ((u - 0.5) / 0.51) ** 2 - ((t - 0.5) / 0.51) ** 2) * 4, 0, 1
        )
        lateral = np.clip((sign * normals[index, 0] + 0.55) * 1.65, 0, 1)
        # The rear of the pinna hides a second layer of skin in profile.
        # Extend the pigment only across the anterior attachment, never
        # project the ear a second time on the skull behind the free rim.
        root = np.asarray(labels) == "Ear_" + side
        rings = np.where(root, 0, 8)
        for _ in range(4):
            np.minimum.at(rings, faces.ravel(), np.repeat(rings[faces].min(1) + 1, 3))
        bleed = np.clip((u - 0.32) / 0.24, 0, 1) * np.clip(1 - rings[index] / 4, 0, 1)
        mask = np.maximum(root[index], bleed)
        if surface:
            # Do not multiply a dark cel shadow by the same shadow in the ear atlas.
            tint=np.maximum(tint,.24)
            mask=mask*(.68+.18*np.clip((lateral-.2)/.6,0,1))
        color[index] -= np.minimum(
            1, fit.get("ear_pigment", 1) * 0.98 * feather * lateral * mask
        )[:, None] * (1 - tint)
        if registered:
            # Short contact shadow just below the lobe. Keep the ear and
            # central neck out of the transition.
            local=np.flatnonzero((sign*x>1.1*height)&(y<crown-.87*height)
                    &(y>crown-1.16*height)&(z>rear+.4*span)&(z<rear+1.18*span))
            u0=(z[local]-rear)/span
            t0=(crown-y[local])/height
            fold=np.exp(-((t0-.987-.31*(u0-.72))/.076)**2-((u0-.76)/.24)**2)
            color[local]*=1-fold[:,None]*np.array([.22,.38,.26])
        if getattr(guide,"trace_ear",False) and getattr(guide,"profile_chart",None):
            from static_registration import ear_edge
            from static_kernel import outline
            ink=outline(guide)
            if ink:
                trace=ear_edge(u,t,root[index])*np.clip((sign*normals[index,0]+.30)*2,0,1)
                if np.any(trace>.5):
                    guide.edge_samples[side]=int(np.sum(trace>.5))
                pigment=(np.asarray(ink)/np.maximum(1,guide.skin))**2.2
                color[index] -= (.98*trace[:,None])*np.maximum(0,color[index]-pigment)
    return color


def reconstruct_cheek(sections):
    """Fair depth on vertical cuts in face space, independent of loft azimuth."""
    import numpy as np

    y = np.array([a for a, _ in sections], dtype=float)
    height = np.ptp(y)
    if height <= 0 or np.any(np.diff(y) <= 0):
        return
    t = (y - y[0]) / height
    ids = np.flatnonzero((t >= .662) & (t <= .81))
    if len(ids) < 12:
        return
    x, z = np.array([sections[i][1] for i in ids], dtype=float).T / height
    # Second derivative penalty on evenly spaced vertical samples. Pin slopes
    # outside the patch and solve for a signed correction, not a new envelope.
    levels = np.linspace(t[ids[0]], t[ids[-1]], 73)
    columns = np.linspace(.054, .29, 120)
    d2 = np.diff(np.eye(len(levels)), n=2, axis=0)
    weight = np.ones(len(levels))
    weight[:7] = weight[-7:] = 5000
    solver = np.linalg.solve(np.diag(weight) + 4500 * d2.T @ d2, np.diag(weight))

    def ramp(b):
        b = np.clip(b, 0, 1)
        return b*b*(3-2*b)

    for sign in (-1, 1):
        cuts = []
        for u, depth in zip(sign*x.T, z.T):
            mask = (depth > .09) & (u > 0)
            if not mask.any():
                return
            order = u[mask].argsort()
            cuts.append(np.interp(columns, u[mask][order], depth[mask][order]))
        surface = np.array([np.interp(levels, t[ids], a) for a in np.array(cuts).T]).T
        dz = solver @ surface - surface
        correction = np.array([np.interp(t[ids], levels, a) for a in dz.T]).T
        u = sign*x
        mask = (ramp((u-.066)/.052)*ramp((.245-u)/.056)
                * ramp((z-.19)/.09)*ramp((t[ids]-.675)/.017)*ramp((.799-t[ids])/.036))
        for j, i in enumerate(ids):
            diff = np.interp(u[:,j], columns, correction[j])
            for k in np.flatnonzero(mask[:,j]):
                ring = sections[i][1]
                px, pz = ring[k]
                ring[k] = px, pz + float(height * mask[k,j] * .006 * np.tanh(diff[k]/.006))
