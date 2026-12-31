"""Secant reference laws for the two regions of the motion artist.

Positive magnitudes. No extrapolation beyond the last test strain. These
anchors describe different specimens, not an individual character's tissues.
"""
import json
import math
from hashlib import sha256

# Strain fraction and kPa. Van Loocke et al. Table 1, mean relaxed
# compression magnitudes at 30%, porcine, not tensile data.
MUSCLE = {
    "bflh": [[.08, 63.7]], "semimem": [[.08, 53.7]], "semiten": [[.08, 21.]],
    "axial": [[.30, .61]], "cross": [[.30, .90]],
}
# WE14, tables 2 and 5. Elastic limit strain fraction and newtons.
# Use the nominal ISO strip width; the paper doesn't give an individual width.
FABRIC = {"widthMM": 50, "thicknessMM": 1.13, "course": [[.508, 3.23]],
          "wale": [[.5824, 6.58]]}
SOURCES = {"tension": "10.1016/j.jmbbm.2024.106473",
           "compression": "10.1016/j.jbiomech.2008.02.007",
           "fabric": "10.3390/ma15196512"}


def number(x, maximum):
    if type(x) not in (int, float) or not 1e-7 < x <= maximum:
        raise ValueError("材料试验数值无效或超出范围")
    return x


def fit(rows, multiplier=1.):
    """Least squares through the origin. Report residuals in kPa."""
    if not isinstance(rows, list) or not 1 <= len(rows) <= 2048:
        raise ValueError("缺少材料试验点")
    points = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("每个试验点须有应变和载荷或应力")
        x, y = number(row[0], 3), number(row[1], 1e5)*multiplier
        if points and (x <= points[-1][0] or y < points[-1][1]):
            raise ValueError("材料加载曲线应变必须递增，应力不可递减")
        points.append((x, y))
    modulus = sum(x*y for x,y in points)/sum(x*x for x,_ in points)
    error = math.sqrt(sum((modulus*x-y)**2 for x,y in points)/len(points))
    return dict(kPa=number(modulus, 1e7), limit=points[-1][0], count=len(points),
                rmseKPa=error if len(points)>1 else None)


def profile(folder):
    path = folder/"material-tests.json"
    custom = {}
    if path.is_symlink():
        raise ValueError("不接受材料试验文件链接")
    if path.exists():
        if not path.is_file() or path.stat().st_size > 512*1024:
            raise ValueError("材料试验文件无效")
        custom = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(custom, dict) or not set(custom) <= {"source", "muscle", "fabric"}
                or not isinstance(custom.get("source"), str) or not custom["source"].strip()
                or len(custom["source"]) > 180 or len(custom) < 2):
            raise ValueError("请标明试验来源及材料数据")
    tissue, textile = custom.get("muscle", MUSCLE), custom.get("fabric", FABRIC)
    if (not isinstance(tissue, dict) or tissue.keys()!=MUSCLE.keys()
            or not isinstance(textile, dict) or textile.keys()!=FABRIC.keys()):
        raise ValueError("材料试验缺少肌束方向或布样尺寸及纵横向数据")
    width = number(textile["widthMM"], 2000)
    thickness = number(textile["thicknessMM"], 50)
    laws = {k:fit(rows) for k,rows in tissue.items()}
    for key in ("course", "wale"):
        laws[key] = fit(textile[key], 1000/(width*thickness))
    config = dict(model="secant-v1", laws=laws, thicknessMM=thickness, widthMM=width,
                  muscle=custom["source"] if "muscle" in custom else "人体离体拉伸 + 猪肌肉松弛压缩",
                  fabric=custom["source"] if "fabric" in custom else "WE14 针织试样，假定条宽 50 mm",
                  custom=[k for k in ("muscle","fabric") if k in custom],
                  references={k:v for k,v in SOURCES.items()
                              if ("fabric" if k=="fabric" else "muscle") not in custom})
    payload = json.dumps([config,custom], sort_keys=True, allow_nan=False).encode()
    return dict(config, digest=sha256(payload).hexdigest())
