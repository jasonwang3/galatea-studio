"""Landmarks for Galatea's studio A-pose and head turnarounds.

All image measurements use the foreground mask, in its own pixel coordinate
system. The neutral loft rig is 945 units tall with its crown at row 19.
"""

from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from math import exp, pi, sin
from statistics import median

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from proportion import _pchip, landmarks, silhouette


def gaussian(v):
    return exp(-v * v)


def limit(x, lo, hi):
    return max(lo, min(hi, x))


def curve(points):
    xs, ys = zip(*points)
    # Cache per section, rather than evaluate cubic slopes for every triangle.
    values = [_pchip(xs, ys, limit(i, xs[0], xs[-1])) for i in range(967)]

    def sample(y):
        y = limit(y, 0, 965)
        i = int(y)
        return values[i] + (y - i) * (values[i + 1] - values[i])

    return sample


@dataclass
class View:
    lines: list
    cx: float
    top: int

    @property
    def height(self):
        return len(self.lines) - 1

    def runs(self, t):
        return self.lines[round(limit(t, 0, 1) * self.height)]

    def width(self, t, center=False):
        runs = self.runs(t)
        if center:
            a, b = min(runs, key=lambda p: abs(sum(p) / 2 - self.cx))
            return b - a + 1
        return runs[-1][1] - runs[0][0] + 1

    def span(self, t, center=False):
        return (
            median(self.width(t + d / self.height, center) for d in (-1, 0, 1))
            * 945
            / self.height
        )


def thigh_opening(front, hem_row):
    """Estimate the full opening at the top of the bare thighs, in loft units."""
    gaps = []
    for dy in range(6, 19, 2):
        runs = front.runs((hem_row + dy - 19) / 945)
        # Ignore the hands, even when fingers reach below the shorts.
        legs = [
            (a, b)
            for a, b in runs
            if abs((a + b) / 2 - front.cx) < 0.09 * front.height
            and b - a > 0.04 * front.height
        ]
        if len(legs) == 2:
            x, z = legs[0][1], legs[1][0]
            if abs((x + z) / 2 - front.cx) < 0.02 * front.height:
                gaps.append((z - x - 1) * 945 / front.height)
    return median(gaps) if len(gaps) >= 4 else 0


class SheetIssue(ValueError):
    """Only measured artwork problems may be sent back to the artist."""


def body_width(views):
    front, _, side = views
    width = median(front.span(t) for t in (0.046, 0.053, 0.06))
    if not 50 < width < 160 or not 1.8 < front.span(0.39) / front.span(0.70) < 7:
        raise SheetIssue("请使用双臂展开、头脚完整的全身三视图")
    return width


def split_views(image):
    if image.width < 600 or image.height < 300:
        raise SheetIssue("三视图分辨率不足，需使用完整定稿")
    mask, scale = silhouette(image, 960)
    marks = landmarks(mask, 1)
    if not marks:
        raise SheetIssue("无法识别三个视角，请检查图稿布局")
    out = []
    px = mask.load()
    for mark in marks:
        left, right = mark["x0"], mark["x1"]
        rows = []
        for y in range(mark["top"], mark["bottom"] + 1):
            groups = []
            for k, g in groupby(range(left, right), lambda x, y=y: bool(px[x, y])):
                if k:
                    xs = list(g)
                    if len(xs) >= 2:
                        groups.append((xs[0], xs[-1]))
            rows.append(groups or (rows[-1] if rows else [(mark["cx"], mark["cx"])]))
        center = median(
            (line[-1][1] + line[0][0]) / 2
            for line in rows[len(rows) // 8 : len(rows) // 3]
        )
        out.append(View(rows, center, mark["top"]))
    if max(v.height for v in out) > 1.1 * min(v.height for v in out):
        raise SheetIssue("三个视角高度不一致")
    return out, scale


def shoulder_straps(body, front, scale, cloth):
    """Look for fabric on both shoulders, excluding the neutral studio backdrop."""
    for sign in (-1, 1):
        hits = rows = 0
        for y in range(180, 206, 4):
            py = round((front.top + (y - 19) * front.height / 945) / scale)
            # Test the same rounded source pixel in the lower resolution mask.
            runs = front.lines[round(py * scale) - front.top]
            row_hits = 0
            for x in range(32, 57, 2):
                px = round((front.cx + sign * x * front.height / 945) / scale)
                if not any(left <= round(px * scale) <= right for left, right in runs):
                    continue
                r, _, b = body.getpixel((px, py))
                if abs(r - b) < 20 and r < 235 and abs(r - cloth[0]) < 37:
                    row_hits += 1
            hits += row_hits
            rows += row_hits >= 2
        # A horizontal contour or shadow can match the fabric on a single row.
        if hits <= 15 or rows < 3:
            return False
    return True


def chin_fraction(side):
    # The right-facing profile steps back sharply into the neck below the chin.
    def edge(t):
        return side.runs(t)[-1][1]

    f = (
        max(range(69, 89), key=lambda n: edge(n / 100 - 0.015) - edge(n / 100 + 0.015))
        / 100
    )
    if edge(f - 0.02) - edge(f + 0.02) < side.height * 0.04:
        raise SheetIssue("头部侧面没有识别到下巴与颈部转折")
    return f


def facial_rows(img, view, scale, chin):
    top = view.top / scale
    height = view.height * chin / scale
    cx = view.cx / scale
    radius = view.width(0.35) / (2 * scale)

    def peak(lo, hi, inner, outer, lip=False):
        scores = {}
        for y in range(round(top + height * lo), round(top + height * hi)):
            score = 0
            for x in range(round(radius * inner), round(radius * outer), 2):
                for sign in (-1, 1):
                    r, g, _ = img.getpixel((int(cx + sign * x), y))
                    score += max(0, r - g - 25) ** 2 if lip else max(0, 155 - g) ** 2
            scores[y] = score
        p = max(scores, key=scores.get)
        if not scores[p]:
            return None
        band = [y for y in scores if abs(y - p) < height * 0.065]
        return (
            sum(y * scores[y] for y in band) / sum(scores[y] for y in band) - top
        ) / height

    eyes = peak(0.48, 0.68, 0.2, 0.79)
    lips = peak(0.78, 0.912, 0, 0.21, True)
    if not eyes:
        raise SheetIssue("正面头图未识别到双眼，请检查定稿")
    # Register the socket centres independently of eye colour, using the
    # darker iris and lash pixels on both sides of the midline.
    moment = mass = 0
    for y in range(
        round(top + (eyes - 0.045) * height), round(top + (eyes + 0.045) * height), 2
    ):
        for x in range(round(0.22 * radius), round(0.74 * radius), 2):
            for sign in (-1, 1):
                green = img.getpixel((round(cx + sign * x), y))[1]
                weight = max(0, 160 - green)
                moment += weight * x
                mass += weight
    return eyes, lips or 0.85, limit(moment / max(1, mass) / radius, 0.37, 0.57)


def profile_iris_ratio(head, profile, scale, chin, face_y, lower):
    """Estimate iris width / height only where cool pigment separates from skin."""

    def row(offset):
        return chin * face_y(417 + offset * 590 / 128)

    height = (row(lower) - row(-2)) * profile.height / scale
    width = profile.width(0.35)
    spans = []
    for offset in range(round(lower * 0.35), round(lower * 0.7) + 1):
        t = row(offset)
        y = round((profile.top + t * profile.height) / scale)
        edge = profile.runs(t)[-1][1]
        # Exclude the outline and ear. A highlight may split one row.
        left = max(0, round((edge - 0.24 * width) / scale))
        right = min(head.width, round((edge - 0.01 * width) / scale))
        pixels = (head.getpixel((x, y)) for x in range(left, right))
        groups = groupby(max(g, b) - r > 20 for r, g, b in pixels)
        spans.append(
            max((len(list(run)) for pigment, run in groups if pigment), default=0)
        )
    ratio = median(spans) / max(1, height)
    return ratio if 0.12 <= ratio <= 0.48 else 0


class Guide:
    portrait = None
    toon = False
    oblique = 1.0

    def orbit_x(self, fit):
        if self.portrait and "spacing" in self.portrait:
            return (
                self.portrait["spacing"]
                * self.hh
                / (2 * self.hx)
                * fit.get("eye_spacing", 1)
            )
        return (self.eye_x * 43.8 / fit.get("face_uv", 1) - 0.8) * fit.get(
            "eye_spacing", 1
        )

    def __init__(self, body, head, gender):
        self.gender = gender
        self.body = Image.open(body).convert("RGB")
        self.head = Image.open(head).convert("RGB")
        self.views, self.bs = split_views(self.body)
        self.faces, self.hs = split_views(self.head)
        front, _, side = self.views
        face, _, profile = self.faces
        chin = chin_fraction(profile)
        eye, lip, self.eye_x = facial_rows(self.head, face, self.hs, chin)
        self.chin = chin
        self.head_height = face.height * chin / self.hs
        self.face_y = curve([(72, 0), (417, eye), (575, lip), (661, 1)])
        self.radius = face.width(0.32) / 2

        # Fit the upper lash arc to the signed direction of the eye corners.
        # Sample both eyes, averaging out isolated specular highlights.
        def lash(x):
            col = round(self.radius * x / 43.8)

            def darkness(dy):
                y = round(
                    (face.top + self.face_y(417 + dy * 590 / 128) * chin * face.height)
                    / self.hs
                )
                return sum(
                    self.head.getpixel((round((face.cx + sign * col) / self.hs), y))[1]
                    for sign in (-1, 1)
                )

            return min(range(-5, 7), key=darkness)

        centre = self.eye_x * 43.8
        self.eye_tilt = limit(
            (
                median(lash(centre + i) for i in range(6, 10))
                - median(lash(centre - i) for i in range(6, 10))
            )
            * 0.43,
            -2.5,
            2.5,
        )

        # Lower iris limit provides an estimate of opening height.
        def iris_end(x):
            def pigment(dy):
                y = round(
                    (face.top + self.face_y(417 + dy * 590 / 128) * chin * face.height)
                    / self.hs
                )
                # A luminous teal / blue iris can be brighter than skin.
                # Count its chroma as well as the darker lash and pupil.
                for sign in (-1, 1):
                    r, g, b = self.head.getpixel(
                        (round((face.cx + sign * x * self.radius / 43.8) / self.hs), y)
                    )
                    if g < 178 or max(g, b) - r > 20:
                        return True
                return False

            return max((i for i in range(2, 20) if pigment(i)), default=5)

        # Large irises can reach past row 15. Locate the bottom arc and its
        # horizontal centre, discounting isolated lash and highlight pixels.
        ends = {i: iris_end(centre + i) for i in range(-10, 11)}
        lower = median(ends[i] for i in range(-5, 4))
        self.eye_open = limit((lower + 4.6) / 2, 4.6, 8.5)
        self.iris_lower = lower
        self.iris_offset = limit(
            median(i for i, y in ends.items() if y >= lower - 1), -3, 3
        )
        # Gradually enable the large-eye registration above the standard opening.
        self.iris_blend = limit((lower - 10.5) / 3, 0, 1)

        # On bald frontal sheets the pinna interrupts the narrowing temple.
        # Detect that rise and the sharper taper beneath the lobe in the same
        # eye/lip coordinate frame as the face. Ignore isolated pixel outliers.
        widths = {
            y: median(
                face.width(chin * self.face_y(72 + (k - 19) * 590 / 128))
                for k in (y - 1, y, y + 1)
            )
            * 22
            / self.radius
            for y in range(79, 131)
        }
        start = max(range(84, 100), key=lambda y: widths[y + 2] - widths[y - 2])
        end = max(range(113, 127), key=lambda y: widths[y - 2] - widths[y + 2])
        if widths[start + 2] - widths[start - 2] < 1.5:
            start = 89
        self.ear_top = start - 1
        self.ear_height = limit(end - self.ear_top, 27, 34)
        self.ear_flare = limit(
            (max(widths[y] for y in range(start, start + 16)) - 49) / 9, -0.24, 0.15
        )

        # Neck transition on the body image and cranial width on the close-up
        # provide independent estimates of head size.
        def notch(n):
            return side.runs((n - 4) / 1000)[-1][1] - side.runs((n + 4) / 1000)[-1][1]

        neck = max(range(95, 208), key=notch)
        width = body_width(self.views)
        self.hh = limit(
            0.65 * neck * 0.945 + 0.35 * width * chin * face.height / face.width(0.35),
            90,
            181,
        )
        # Register the same character in every projection, preserving the
        # body sheet's head size even if the separately drawn bust differs.
        self.hx = width / 92
        self.hz = median(side.span(t) for t in (0.046, 0.053, 0.06)) / 111
        # Match pixels per model unit on both axes. The body registration
        # scales head width and height independently. Reserve room for the lids.
        iris_top = self.face_y(417 - 2 * 590 / 128)
        iris_bottom = self.face_y(417 + lower * 590 / 128)
        pixels = (iris_bottom - iris_top) * chin * face.height
        rate = pixels / (2 * self.eye_open - 2.3) * self.hx * 128 / self.hh
        self.iris_scale = limit(rate * 43.8 / self.radius, 1, 1.5)
        # A very large iris hits the opening cap and the vertical registration
        # can then squeeze the entire fissure horizontally. Restore some of that
        # width locally. Limit the side correction to a visible profile iris.
        self.eye_spread = self.iris_blend * limit((self.iris_scale - 1.12) / 0.23, 0, 1)
        self.profile_iris = (
            profile_iris_ratio(self.head, profile, self.hs, chin, self.face_y, lower)
            if self.eye_spread
            else 0
        )
        # Recover actual nose and chin projection from the right-facing bust.
        brow = profile.runs(chin * eye)[-1][1]
        self.profile = curve(
            [
                (
                    v,
                    (profile.runs(chin * self.face_y(v))[-1][1] - brow)
                    * 110
                    / profile.width(0.32),
                )
                for v in range(385, 644, 7)
            ]
        )
        # Fit a few local depths instead of imprinting every contour pixel
        # onto the surface. All values use the neutral 128 unit head height.
        self.nose_height = max(range(484, 532), key=self.profile)
        self.nose_projection = limit(self.profile(self.nose_height), 4.0, 11.0)
        self.mouth_projection = limit(
            median(self.profile(i) for i in range(548, 581)), -2, 4
        )
        self.chin_projection = limit(
            median(self.profile(i) for i in range(600, 626)), -8, 0
        )
        self.jaw = limit(face.width(chin * 0.83) / (2 * self.radius) / 0.70, 0.77, 1.18)
        self.waist = limit(
            min(front.span(t / 1000, True) for t in range(285, 352, 4)) / 83, 0.62, 1.6
        )
        self.hips = limit(
            median(front.span(t, True) for t in (0.401, 0.417, 0.432)) / 178, 0.63, 1.42
        )
        self.shoulders = limit(front.span(0.208) / 175, 0.77, 1.37)
        self.trunk = curve(
            [
                (107, self.hx),
                (150, self.hx),
                (199, self.shoulders),
                (241, self.shoulders),
                (323, self.waist),
                (389, self.hips),
                (490, self.hips),
            ]
        )
        self.arm = curve(
            [
                (182, self.shoulders),
                (224, front.span(0.217) / 180),
                (280, front.span(0.276) / 241),
                (340, front.span(0.34) / 330),
                (392, front.span(0.395) / 390),
                (418, front.span(0.422) / 430),
            ]
        )
        # Use the front of the profile for the chest. The rear contour can
        # include an arm until the waist, which would overestimate torso depth.
        profile_axis = sum(side.runs(0.05)[0]) / 2

        def anterior(y):
            return median(
                (side.runs((y - 19 + k) / 945)[-1][1] - profile_axis)
                * 945
                / side.height
                for k in range(-4, 5)
            )

        chest = limit(anterior(246) / 92, 0.7, 1.16)
        belly = limit(anterior(320) / 74, 0.75, 1.08)

        def trunk_depth(y):
            intervals = side.runs((y - 19) / 945)
            left, right = max(intervals, key=lambda r: r[1] - r[0])
            return (right - left) * 945 / side.height

        self.depth = curve(
            [
                (107, self.hz),
                (155, self.hz),
                (230, chest),
                (274, chest * 0.45 + belly * 0.55),
                (320, belly),
                (396, limit(trunk_depth(398) / 110, 0.8, 1.14)),
                (424, limit(trunk_depth(424) / 112, 0.8, 1.15)),
                (475, limit(side.span(0.503, True) / 95, 0.7, 1.32)),
            ]
        )
        # Fit the gap and the thickness separately for wide and narrow stances.
        leg = []
        for y, half in [
            (487, 42),
            (526, 36),
            (558, 31),
            (596, 27),
            (636, 24),
            (680, 24),
            (715, 29),
            (745, 29),
            (800, 21),
            (843, 15),
            (880, 13),
            (914, 14),
        ]:
            t = max(0.549, (y - 19) / 945)
            runs = front.runs(t)
            size = front.span(t) / 2
            r = (
                median((b - a + 1) * 472.5 / front.height for a, b in runs)
                if len(runs) == 2
                else (size - 4.5) / 2
            )
            leg.append((y, size, limit(r / half, 0.65, 1.45)))
        self.outer = curve([(y, x) for y, x, _ in leg])
        self.thick = curve([(y, r) for y, _, r in leg])
        self.leg_depth = curve(
            [
                # A fingertip can extend below the hem in profile. Measure the
                # thigh interval instead of the span from the finger to the leg.
                (y, limit(side.span((y - 19) / 945, center=True) / w, 0.69, 1.42))
                for y, w in [
                    (510, 90),
                    (560, 74),
                    (620, 56),
                    (680, 59),
                    (735, 65),
                    (800, 48),
                    (872, 35),
                ]
            ]
        )
        # Register each lateral section to the measured silhouette in depth.
        # The same offsets are shared by trousers, abdomen and upper thighs.
        self.spine = curve(
            [
                (320, 0),
                (360, 0),
                (396, limit(anterior(396) - 65 * self.depth(396), -10, 10)),
                (425, limit(anterior(425) - 63 * self.depth(425), -13, 9)),
                (475, limit(anterior(475) - 63 * self.leg_depth(510), -19, 9)),
                (510, limit(anterior(510) - 59 * self.leg_depth(510), -19, 9)),
                (595, limit(anterior(595) - 43 * self.leg_depth(595), -18, 10)),
                (720, limit(anterior(720) - 24 * self.leg_depth(720), -18, 10)),
                (868, limit(anterior(868) - 11 * self.leg_depth(868), -22, 10)),
            ]
        )
        self.arm_length = limit(
            max(
                (i for i in range(415, 560) if front.span((i - 19) / 945) > 255),
                default=477,
            )
            / 478,
            0.93,
            1.13,
        )

        # Skin colours are sampled from the clear forehead, fabric from a thigh.
        def tone(image, cx, cy):
            values = [
                image.getpixel((int(cx) + i, int(cy) + j))
                for i in range(-4, 5)
                for j in range(-4, 5)
            ]
            return tuple(median(chan) for chan in zip(*values))

        self.skin = tone(
            self.head, face.cx / self.hs, (face.top + 0.27 * face.height) / self.hs
        )
        self.cloth = tone(
            self.body,
            (front.cx + front.width(0.41, True) * 0.24) / self.bs,
            (front.top + 0.41 * front.height) / self.bs,
        )
        self.straps = gender == "female" and shoulder_straps(
            self.body, front, self.bs, self.cloth
        )
        # Keep the original outfit's hem preset even when a repair changes only the top.
        self.hem_lift = 24 if self.straps else 12
        self.thigh_opening = thigh_opening(front, 488 - self.hem_lift)
        self.summary = {
            "straps": self.straps,
            "ear_top": self.ear_top,
            "ear_height": self.ear_height,
            "ear_flare": round(self.ear_flare, 3),
            "head_fraction": round(self.hh / 945, 4),
            "eye_tilt": self.eye_tilt,
            "eye_open": self.eye_open,
            "iris_lower": self.iris_lower,
            "iris_offset": self.iris_offset,
            "eye_offset": round(self.eye_x, 4),
            "eye_row": round(eye, 4),
            "lip_row": round(lip, 4),
            "jaw": round(self.jaw, 3),
            "waist": round(self.waist, 3),
            "hips": round(self.hips, 3),
            "skin": self.skin,
            "fabric": self.cloth,
        }

    def face_scales(self, y, fit):
        jaw = limit((y - 99) / 44, 0, 1)
        jaw = jaw * jaw * (3 - 2 * jaw)
        return self.hx * (1 + jaw * (self.jaw * fit.get("jaw", 1) - 1)), self.hz

    def facial_depth(self, y, depth, x, facing, fit):
        """Local relief in head coordinates. No hard cut at a latitude or temple."""
        if facing <= 0:
            return depth
        v = (y - 19) * 590 / 128 + 72
        # Smoothly confine the modelling to the front hemisphere.
        front = min(1, facing / 0.67) * limit((661 - v) / 33, 0, 1) ** 2
        front = front * front * (3 - 2 * front)
        dx = abs(x)
        orbit = self.orbit_x(fit) + 0.8
        u = (dx - orbit) / 12.4
        arch = gaussian(u * 0.91)
        brow = (
            2.53
            * fit.get("brow", 1)
            * arch
            * gaussian((v - 347 + 16 * arch - 7 * u) / 37)
        )
        socket = (
            -4.28 * fit.get("socket", 1) * gaussian(u * 0.88) * gaussian((v - 401) / 54)
        )
        cheek = (
            (1.26 if self.toon else 1)
            * self.oblique
            * fit.get("cheek", 1)
            * 2.5
            * gaussian((dx - 21) / 16)
            * gaussian((v - 505 + 8 * u) / 69)
        )
        # A continuous radix, bridge, rounded tip and two nasal wings.
        tip = 505 + (self.nose_height - 505) * 0.35
        nasal = (
            2.65 * gaussian((v - 466) / 63) * gaussian(x / 5.8)
            + (0.43 * self.nose_projection + 0.62)
            * gaussian((v - tip) / 32)
            * gaussian(x / 6.1)
            + fit.get("ala", 1)
            * 0.62
            * gaussian((v - tip - 7) / 24)
            * gaussian((dx - 4.0) / 3.6)
        )
        # Lip corners taper laterally. Keep the vermilion border local so
        # it cannot emboss a horizontal seam across the face.
        lip_x = x / fit.get("lip_width", 1)
        line = (
            v
            - 575
            - 48 * (fit.get("lip_level", 1) - 1)
            + fit.get("lip_arc", 1) * 7 * (lip_x / 10) ** 2
        )
        lips = gaussian(lip_x / 4.45) * (
            1.18 * gaussian((line + 12) / 11)
            + 1.22 * gaussian((line - 10) / 10)
            - 0.77 * gaussian(line / 6.5)
        )
        muzzle = (
            (1.4 + 0.27 * self.mouth_projection)
            * gaussian(x / 14)
            * gaussian((v - 561) / 60)
        )
        # Move the jaw and chin together, without a shelf under the lips.
        depth += (fit.get("chin", 1) - 1) * 9 * gaussian((v - 626) / 57) * facing**2
        chin = (
            gaussian(x / 15)
            * (0.88 + 0.10 * self.chin_projection)
            * gaussian((v - 620) / 38)
        )
        relief = (
            brow
            + socket
            + cheek
            + nasal * fit.get("nose", 1)
            + muzzle
            + lips * fit.get("lips", 1)
            + chin
        )
        return depth + front * relief

    def register_profile(self, sections, fit):
        """Fit the central facial meridian to the character's own side view.

        Apply a soft, bounded displacement to the nose, mouth and chin.
        Keep the cheeks and the posterior arc independent of the profile.
        """

        def row(y):
            return 72 + (y - 19) * 590 / self.hh

        softness = fit.get("softness", 1)
        eye = min(sections, key=lambda ring: abs(row(ring[0]) - 420))[1][0][1]
        offsets = [
            (
                row(y),
                limit(
                    eye + self.hz * limit(self.profile(row(y)), -10, 12) - points[0][1],
                    -5,
                    7,
                ),
            )
            for y, points in sections
            if 365 < row(y) < 655
        ]
        chin_trials = []
        for y, points in sections:
            v = row(y)
            if not 394 < v < 656:
                continue
            fade = min(1, (v - 394) / 48, (656 - v) / 29)
            # Keep only low frequencies on the broad facial plane. Confine
            # finer contour changes to the central nose tip and lip border.
            weights = [
                (gaussian((v - u) / (29 * softness**0.5)), d)
                for u, d in offsets
                if abs(v - u) < 90
            ]
            base = sum(w * d for w, d in weights) / sum(w for w, _ in weights)
            delta = limit(
                eye + self.hz * limit(self.profile(v), -10, 12) - points[0][1], -5, 7
            )
            width = self.hx * (9.5 + 6 * gaussian((v - 625) / 46))
            blend = fade * fade * (3 - 2 * fade)
            # A narrow chin still has nonzero profile displacement at a
            # quarter turn. Cutting it off there can reverse the next edge.
            # Ease across that meridian only on the static lower jaw.
            jaw = 0.
            if getattr(self, "static_detail", False) and getattr(self, "static_registration", False):
                # Finish the blend before the jaw narrows at lip height.
                ramp = limit((v - 548) / 27, 0, 1)
                jaw = ramp * ramp * (3 - 2*ramp)
            if jaw:
                trial = points.copy()
                chin_trials.append((points, trial))
            for i, (x, z) in enumerate(points):
                arc = min(i, len(points) - i) / len(points)
                if arc < (.30 if jaw else .25):
                    shift = 0.85 * base * gaussian(x / width)
                    detail = gaussian(x / (3.15 * self.hx))
                    shift += (0.66 / softness) * (delta - base) * detail
                    # Avoid losing the small S-curve of the lip to the
                    # wider profile smoothing kernel.
                    lip = (
                        gaussian((v - 562) / 10)
                        + gaussian((v - 586) / 9)
                        - gaussian((v - 575) / 7)
                    )
                    # Already modelled on the skull. Avoid a second sharp
                    # ridge from superposing the profile on the same border.
                    shift += 0.25 * fit.get("lips", 1) * lip * detail / softness**2
                    # Preserve a receding chin in profile after smoothing.
                    # The pre-fit chin control was largely cancelled by registration.
                    inset = limit(self.profile(565) - self.chin_projection, 0, 8)
                    correction = (fit.get("chin", 1) - 1) * 7 - (
                        0.12 if self.toon else 0.33
                    ) * inset
                    shift += (
                        correction
                        * gaussian((v - 622) / 40)
                        * gaussian(x / (16 * self.hx))
                    )
                    if arc < .25:
                        points[i] = (x, z + blend * shift)
                    if jaw:
                        w = limit((.30 - arc) / .10, 0, 1)
                        weight = (1-jaw) * float(arc < .25) + jaw * w*w*(3-2*w)
                        trial[i] = (x, z + blend * (shift*weight))
        if chin_trials:
            from static_joint import choose_chin_seam
            self.chin_seam = choose_chin_seam(chin_trials)

    def deformation(self, name, y, params, fit):
        sx = sz = 1
        offset = 0
        if name.startswith("Eye_"):
            sx, sz = self.face_scales(y, fit)
        elif name.startswith("Ear_"):
            # Register the ear root to the jaw at its new height.
            # For a short upper arch, grow the cartilage before the boolean.
            # Keep the lobe at the established jaw attachment.
            default=(getattr(self,"landmarks",None) or {}).get("arch",1)
            growth=fit.get("ear_height",default)
            if getattr(self,"lip_planes",False) and getattr(self,"profile_chart",None) and growth>1:
                u=limit((106.8-y)/14,0,1)
                growth=1+min(.10,growth-1)*u*u*(3-2*u)
            new_row = self.ear_top + self.ear_height * (
                0.65 + (y - 106.8) * growth / 32
            )
            new_row += (fit.get("ear_level", 1) - 1) * 12
            offset = (y - new_row) * (0.30 + 0.007 * (y + new_row - 204))
            sx, sz = self.face_scales(new_row, fit)
            offset *= sx
            if self.toon:
                sz *= 1.23
                new_row -= 2.47
            y = new_row
        elif name == "Face":
            sx, sz = self.face_scales(y, fit)
        elif name.startswith(("Leg_", "Toe_")):
            sz = self.leg_depth(y) * fit.get("depth", 1)
            if name.startswith("Leg_") and y <= 914:
                cx, r = params[:2]
                f = limit((y - 487) / 52, 0, 1)
                # Ease out of a shared hem section, leaving a central gap.
                leg_scale = fit.get("legs", 1)
                initial = self.hips * 1.004 * min(1, fit.get("hem", 1)) / leg_scale
                # Preserve the measured inner contour continuously. Capping a
                # narrow gap at 6 until it reached 12 created a step above the
                # knee. Only enforce clearance where the silhouettes touch.
                outer = self.outer(y)
                gap = max(3, outer - 2 * self.thick(y) * r)
                # Move only the inner thigh. Fade out before the hip and joint.
                gap *= 1 + (fit.get("inner_thigh", 1) - 1) * gaussian((y - 589) / 30)
                half = (outer - gap * fit.get("gap", 1)) / 2
                sx = initial * (1 - f) + half / r * f
                offset = f * (outer - (cx + r) * half / r)
                if 466 < y < 540:
                    # Register the bare thigh even where f == 0. Stay level
                    # through hip flexion and hold the lateral boundary fixed.
                    t = limit((y - 466) / 21, 0, 1)
                    u = limit((540 - y) / 26, 0, 1)
                    weight = t * t * (3 - 2 * t) * u * u * (3 - 2 * u)
                    target = max(2 * initial, self.thigh_opening / (2 * leg_scale))
                    delta = target * fit.get("inner_thigh", 1) - 2 * initial
                    q = weight * limit(delta, -0.5 * initial, 3 * initial) / (2 * r)
                    sx -= q
                    offset += (cx + r) * q
                blend = limit((y - 866) / 48, 0, 1)
                offset = offset * (1 - blend) + blend * max(
                    0, self.outer(914) - 36 * self.thick(914)
                )
                sx = sx * (1 - blend) + blend * self.thick(914)
                sz = self.leg_depth(510) * (1 - f) + sz * f
            else:
                sx = self.thick(914)
                offset = max(0, self.outer(914) - 36 * sx)
        elif name.startswith(("Arm_", "Finger_")):
            # Longer forearms meet each measured height earlier along the loft.
            stretch = limit((self.arm_length - 1.04) * 0.9, 0, 0.065)
            sx = self.arm(y) * (1 + stretch * limit((y - 216) / 90, 0, 1))
            sz = self.shoulders
            y += max(0, y - 213) * (self.arm_length - 1) * 1.8
        else:
            sx = self.trunk(y)
            sz = self.depth(y)
            if name.startswith("Hem_"):
                blend = limit((y - 418) / 60, 0, 1)
                sx = (
                    self.hips
                    * (1 + 0.008 * blend)
                    * (1 + (fit.get("hem", 1) - 1) * blend)
                )
                sz = sz * (1 - blend) + self.leg_depth(510) * blend
            sx *= 1 + (fit.get("waist", 1) - 1) * max(0, 1 - abs(y - 322) / 70)
        if name.startswith(("Hem_", "Leg_")):
            y -= self.hem_lift * max(0, 1 - abs(y - 488) / 78)
        new_y = (
            19 + (y - 19) * self.hh / 128
            if y < 147
            else y + (self.hh - 128) * max(0, (293 - y) / 146)
        )
        return new_y, sx, sz, offset

    def material(self, fit):
        # Bake a feathered facial decal into the GLB. Its outer margin is the
        # skin albedo, so the side UVs never pick up the sheet or a second ear.
        f = self.faces[0]
        cx, top = f.cx / self.hs, f.top / self.hs
        h = f.height * self.chin / self.hs
        radius = self.radius / self.hs
        mask = Image.new("L", self.head.size)
        draw = ImageDraw.Draw(mask)
        boundary = curve(
            [
                (150, 0),
                (275, 0.65),
                (400, 0.83),
                (530, 0.81),
                (620, 0.758),
                (710, 0.63),
                (790, 0.51),
                (880, 0.4),
                (950, 0),
            ]
        )
        for y in range(round(top + 0.15 * h), round(top + 0.95 * h)):
            t = (y - top) / h
            # Keep the additional UV margin above the ear, even if the
            # reviewer requests more eyebrow coverage.
            allowance = 1 + 0.05 * gaussian((t - 0.44) / 0.1)
            edge = boundary(1000 * t)
            if self.toon:
                edge = max(
                    edge, 0.843 * gaussian(max(0, abs(t - 0.576) - 0.042) / 0.091)
                )
            w = radius * edge * min(allowance, fit.get("decal", 1))
            if self.toon and getattr(self, "static_detail", False):
                # Stop the decal before the inner ear stroke can wrap onto the temple.
                w = min(w, radius * (.86 - .154 * limit((t-.552)/.072,0,1)))
            draw.line((cx - w, y, cx + w, y), fill=255)
        # Separate skin albedo from broad painted shadows. Keep high contrast
        # features and pigment inside the orbital and lip regions.
        base = Image.new("RGB", self.head.size, self.skin)
        pigment = (
            ImageChops.difference(self.head, base)
            .convert("L")
            .point(lambda d: round(255 * limit((d - 21) / 52, 0, 1)))
        )
        features = Image.new("L", self.head.size)
        zones = ImageDraw.Draw(features)
        for sign in (-1, 1):
            center = cx + sign * radius * self.eye_x
            ey = top + h * self.summary["eye_row"]
            zones.ellipse(
                (
                    center - 0.4 * radius,
                    ey - 0.175 * h,
                    center + 0.4 * radius,
                    ey + 0.085 * h,
                ),
                fill=255,
            )
        mouth = top + h * self.summary["lip_row"]
        zones.ellipse(
            (
                cx - 0.24 * radius,
                mouth - 0.042 * h,
                cx + 0.24 * radius,
                mouth + 0.04 * h,
            ),
            fill=237,
        )
        pigment = ImageChops.lighter(
            pigment, features.filter(ImageFilter.GaussianBlur(radius * 0.045))
        )
        if self.toon:
            zones.ellipse(
                (
                    cx - 0.69 * radius,
                    top + 0.645 * h,
                    cx + 0.69 * radius,
                    top + 0.794 * h,
                ),
                fill=255,
            )
            for sign in (-1, 1):
                mid = cx + sign * 0.57 * radius
                zones.ellipse(
                    (
                        mid - 0.124 * radius,
                        top + 0.711 * h,
                        mid + 0.124 * radius,
                        top + 0.788 * h,
                    ),
                    fill=255,
                )
            pigment = ImageChops.lighter(
                pigment, features.filter(ImageFilter.GaussianBlur(radius * 0.03))
            )
        diffuse = pigment.point(lambda d: round(100 + 0.608 * d))
        opacity = ImageChops.multiply(
            mask.filter(
                ImageFilter.GaussianBlur(radius * (0.004 if self.toon else 0.042))
            ),
            diffuse,
        )
        decal = Image.composite(self.head, base, opacity)
        if getattr(self, "profile_chart", None):
            from static_registration import bake_chart
            decal = bake_chart(decal, self)
        elif (look:=getattr(self,"surface_look",None)) and look["eyes"]:
            # Keep the side eye in its own unused atlas region. Do not alter front UVs.
            side=self.faces[2]
            x,y,h=side.cx/self.hs,side.top/self.hs,side.height*self.chin/self.hs
            box=(round(x+.064*h),round(y+.275*h),round(x+.456*h),round(y+.76*h))
            decal.paste(self.head.crop(box),box)
        buf = BytesIO()
        decal.save(buf, format="PNG")
        return buf.getvalue()

    def iris_uv(self, x, row, s, v, fit):
        """Share a continuous projection across the globe and eyelid seam."""
        from sculta_model import HEAD_SCALE, Orbit, smoothstep

        eye = Orbit(self, fit)
        blend = self.iris_blend
        dx = abs(x) - eye.x
        centre = eye.y - 0.6 * blend
        dy = row - centre
        h = eye.h * fit.get("aperture", 1)
        # Stop the two mirrored fields before they overlap at the nose.
        extent = min(19, eye.x)
        weight = smoothstep((extent - abs(dx)) / (extent - 8)) * smoothstep(
            (h + 18 - abs(dy)) / 18
        )
        if not weight:
            return s, v

        # Use one affine map across the entire iris. A different vertical
        # stretch at each x would cut a slanted notch into its lower edge.
        face_scale = fit.get("face_uv", 1)
        shift_x = self.eye_x * 43.8 + self.iris_offset - eye.x * face_scale
        width = 1 + self.eye_spread * limit(0.05 + 0.8 * (h / eye.h - 1), 0, 0.14)
        shift_x += limit(dx, -7, 7) * (self.iris_scale / width - face_scale)
        # Smoothstep's peak derivative is 1.5. Keep the fade monotone even
        # at the narrowest eye spacing and largest permitted face scale.
        bound = 0.6 * face_scale * (extent - 8)
        shift_x = limit(shift_x, -bound, bound)
        shift_y = (self.iris_lower - 2) / 2 - (centre - 19 - 345 * HEAD_SCALE)
        scale = (self.iris_lower + 2) / (2 * h - 2.3)
        shift_y += limit(dy, -h, h) * (scale - 1)

        # A repair resizes the pigment around the pupil without moving the
        # lid margin, brow, cheek or gaze. Fade the adjustment before the rim.
        strength = smoothstep((0.94 - abs(dy) / h) / 0.34)
        delta = dy * (1 / fit.get("iris_height", 1) - 1) * strength
        s += (1 if s >= 0 else -1) * weight * blend * shift_x / 43.8
        v += weight * (blend * shift_y + delta * (1 + (scale - 1) * blend)) / HEAD_SCALE
        return s, v

    def uv(self, name, x, y, d, fit):
        if name.startswith("FaceLash"):
            return self.lashes[name]
        f = self.faces[0]
        row = (y - 19) * 128 / self.hh + 19
        sx, sz = self.face_scales(row, fit)
        x /= sx
        d /= sz
        if name.startswith("Ear_"):
            return 0.01, 0.01
        v = 72 + (row - 19) * 590 / 128
        from sculta_model import SKULL

        height, _, back, front = zip(*SKULL)
        mid = (_pchip(height, back, v) + _pchip(height, front, v)) / 2
        depth = ((d + 1) * 590 / 128 + 1444 - mid) / max(
            2, mid - _pchip(height, back, v)
        )
        s = x / (128 / 590 * 202) * fit.get("face_uv", 1)
        if self.portrait and "spacing" in self.portrait:
            from sculta_model import Orbit, smoothstep

            # One inverse projection on both sides of the seam. Translate the
            # opening independently from the pigment scale and facial decal.
            eye = Orbit(self, fit)
            dx, dy = abs(x) - eye.x, row - eye.y
            rate = self.hx * self.hs * self.head_height / (self.hh * self.radius)
            w = smoothstep((24 - abs(dy)) / 10)
            local = smoothstep((eye.x - abs(dx)) / max(1, eye.x - 9))
            delta = limit(dx, -9, 9) * (1 / fit.get("iris_width", 1) - 1)
            u = (abs(x) + local * (delta + eye.source_x - eye.x)) * rate
            s += w * ((u if x >= 0 else -u) - s)
            source_y = self.portrait["eye_y"] + dy / (128 * fit.get("iris_height", 1))
            t = self.face_y(v)
            t += w * (source_y - t)
            if self.toon:
                t += 0.016 * smoothstep((-dy - 13) / 6) * smoothstep((dy + 42) / 11)
                bend = sin(pi * min(1, max(0, (abs(s) - 0.502) / 0.27))) ** 2
                t += bend * (
                    0.016 * gaussian((dy + 7) / 5) - 0.006 * gaussian((dy - 6) / 5)
                )
                t += (
                    0.003 * smoothstep((abs(s) - 0.6) / 0.22) * gaussian((v - 433) / 40)
                )
                if eye.join and "canthus" in self.portrait and "lash_w" in self.portrait:
                    # With the stroke carried by the lid, its outer quarter must
                    # turn with the measured aperture. Keep the pupil and brow pinned.
                    lateral = smoothstep((dx / eye.half_width - .30) / .58)
                    arc = gaussian((dy + .42 * eye.h) / eye.h)
                    turn = .66 * self.portrait["canthus"] + (eye.tilt - self.eye_tilt) / 128
                    t -= limit(turn, -.027, .027) * lateral * arc
            # Keep the central smile at its original width. Fade before the
            # turning cheek so the profile never samples the far corner.
            centre = gaussian((v - 575) / 31) * gaussian(s / 0.44)
            s += centre * (
                x
                * rate
                * (self.face_scales(row, fit)[0] / self.hx)
                / fit.get("lip_width", 1)
                - s
            )
        elif self.iris_blend or fit.get("iris_height", 1) != 1:
            s, v = self.iris_uv(x, row, s, v, fit)
        if not (self.portrait and "spacing" in self.portrait):
            t = self.face_y(v)
            s *= 1 - (1 - 0.88 / fit.get("lip_width", 1)) * gaussian(
                (v - 575) / 28
            ) * gaussian(s / 0.35)
        # Compensate planar projection stretching at the outer canthus.
        s *= 1 + (0.99 if self.toon else 1.65) * max(0, abs(s) - 0.57) ** 2 * gaussian(
            (v - 425) / 45
        )
        if (getattr(self, "static_registration", False) and not self.toon
                and "lash_span" in fit and "spacing" not in self.portrait):
            # Grey and brown irises lack the pigment anchor. Scale the full
            # eye strip about the orbit centre rather than extending only the tip.
            from sculta_model import Orbit
            orbit = Orbit(self, fit)
            anchor = orbit.x / (128 / 590 * 202)
            radius = abs(s)
            gain = limit((1 - 1 / fit["lash_span"]) * 1.6, -.24, .26)
            weight = gaussian((row-orbit.y) / 14) * min(1, radius / .18)
            s -= (1 if s>=0 else -1) * gain * (radius-anchor) * weight
        elif "lash_span" in fit or self.toon:
            # Reclaim the area previously reserved for the separate lash.
            embedded = (self.toon and getattr(self, "static_detail", False)
                        and self.portrait and "spacing" in self.portrait and "lash_w" in self.portrait)
            stretch = .30 if embedded else .085 if self.toon else 0
            u = max(0, abs(s) - 0.645)
            s += (
                (1 if s >= 0 else -1)
                * u
                * (1 / fit.get("lash_span", 1) - 1 - stretch)
                * 1.65
                * gaussian((v - 420) / 53)
            )
        if self.toon and self.portrait and getattr(self, "lashes", None):
            # A shorter return along the temple now meets the free lash instead
            # of duplicating its length on the skin as the face turns away.
            s += (
                (1 if s >= 0 else -1)
                * max(0, abs(s) - 0.719)
                * 0.31
                * gaussian((v - 420) / 39)
            )
            t += 0.009 * smoothstep((abs(s) - 0.65) / 0.19) * gaussian((v - 439) / 38)
        t -= 0.08 * (fit.get("lip_level", 1) - 1) * gaussian((v - 575) / 32)
        # A painted lash terminates before the skull turns away. Continue
        # past its tip instead of stretching a dark texel down the temple.
        s += (1 if s >= 0 else -1) * max(0, abs(s) - 0.785) ** 2 * 5
        if depth < 0:
            # Keep the posterior seam in the blank margin.
            s = (1 if x > 0 else -1) * max(abs(s), min(1.06, abs(s) - depth * 3))
            t = (
                t + (1 - t) * min(1, -depth * 2)
                if v > 530
                else t * (1 - min(1, -depth * 2))
            )
        if getattr(self, "static_detail", False) and getattr(self, "core_target", None):
            # Inverse map the registered head-height change on the central orbit
            # only. Keep the bridge, lateral decal edge and cheek unchanged.
            gain = getattr(self, "neutral_height", self.hh) / self.hh
            window = gaussian(((v-423)/70)**2) * limit((.86-abs(s))/.24,0,1)
            s *= 1+(gain-1)*window
        if getattr(self, "static_detail", False) and getattr(self, "core_offset", 0):
            # Transport the entire painted orbit through the same inverse map
            # on the globe and eyelid; preserve the bridge and the mouth.
            t += self.core_offset * gaussian(((v-423)/73)**2) * limit((abs(s)-.06)/.12,0,1)
        u = f.cx + limit(s, -1.1, 1.1) * self.radius
        return u / self.hs / self.head.width, (
            f.top + t * self.chin * f.height
        ) / self.hs / self.head.height
