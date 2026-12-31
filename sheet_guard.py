"""Source-locked edits for registered character sheets. No grading or model requests."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

import sheet_landmarks
import lid_intent
import medial_lid
import drawing_plan
import numpy as np
from PIL import Image

from recognition import SheetIssue, chin_fraction, split_views


# Coarse editing envelopes in crown-relative coordinates, per viewing angle.
# Keep separate islands for paired organs and taper within each boundary.
HEAD = {
    "眼睑": (((-.18,.59,.147,.145),(.18,.59,.147,.145)),
            ((.085,.59,.162,.145),(.352,.59,.085,.133)),
            ((.284,.59,.15,.14),)),
    "耳廓": (((-.364,.68,.091,.17),(.364,.68,.091,.17)),
            ((-.24,.68,.136,.177),), ((-.084,.68,.142,.179),)),
    "鼻部": (((0,.763,.093,.064),),((.296,.758,.098,.067),),((.43,.758,.081,.068),)),
    "唇部": (((0,.858,.129,.055),),((.26,.856,.107,.056),),((.404,.86,.082,.054),)),
}
BODY = {
    # The normalized head size is adjusted from the measured silhouette per sheet.
    "面部轮廓": (((0,.110,.061,.040),),((.016,.110,.064,.040),),((.022,.110,.061,.04),)),
    "腰部": tuple(((0,.343,rx,.082),) for rx in (.092,.087,.083)),
    "膝部": (((-.048,.704,.041,.058),(.048,.704,.041,.058)),
            ((-.035,.704,.046,.058),(.035,.704,.046,.058)),((0,.704,.057,.059),)),
    "足部": (((-.055,.965,.058,.052),(.055,.965,.058,.052)),
            ((0,.965,.143,.053),),((.025,.965,.114,.052),)),
}
PATTERNS = {
    "面部轮廓": "颧|颊|颏|下颌|下巴|下颚|颌角",
    "眼睑": "眼睑|上睑|下睑|眼球|内眦|外眦|眼角|眼窝|眉弓|眼尾|眼下|眶下|虹膜|睫毛",
    "耳廓": "耳廓|耳轮|耳屏|耳甲|耳垂|耳根|三角窝",
    "鼻部": "鼻翼|鼻尖|鼻孔|鼻底",
    "唇部": "唇|嘴角|口角|口缝",
    "腰部": "腰部|腰线|腰侧|腰围",
    "膝部": "膝|髌骨",
    "足部": "足部|足趾|足弓|脚趾|脚背|脚跟|趾根",
}
VIEWS = ("正面", "斜侧", "正侧")

# Observation windows are deliberately separate from the painter's permissions.
# Include the section plane and exterior on both sides of the neck silhouette.
OBSERVATIONS={
    "颈根":(r"颈根|脖根|颈底|颈部(?:底部|下端|截面)|颈(?:部)?切面",1.02,1.45,.37),
    "额颅":(r"额头|额骨|颅顶|后颅|头顶轮廓",-.04,.39,.49),
}


def _mentions(text,target):
    return [n for n in (HEAD if target=="head" else BODY) if re.search(PATTERNS[n],text)]


# Only remove the matched *occurrence* used as a landmark. A separate
# complaint about that same structure (or a shared seam) remains actionable.
_RELATIONS=(
    ("耳廓","颧颊",r"耳屏|耳甲(?:前缘|前下缘)|对耳屏",
     r"(?:与|同|和)(?:前方的?)?(?:面颊|颊面|脸颊)(?:的)?(?:过渡处|过渡区|过渡时)?"
     r"(?:几乎|近乎|基本|完全)?(?:连成|融成|融为|并成)(?:同一平面|一平面|一个面|一面|一片)"
     r"(?=[，；。！？、,;]|$)"),
    ("耳廓","颧颊",r"耳屏|耳甲(?:前缘|前下缘)|对耳屏",
     r"(?:与|同|和)(?:前方的?)?(?:面颊|颊面|脸颊)(?:轮廓)?(?:连成一片|融成一片|混在一起|融为一体|连为一体|难以分辨)"
     r"(?=[，；。！？、,;]|$|的(?:隆起|突起|形态))"),
    ("耳廓","颧颊",r"耳屏|耳甲|耳廓|耳根",
     r"(?:与|同|和)(?:前方的?)?(?:面颊|颊面|脸颊)(?:相连|相接|连接|连在一起|连续)的(?=圆|平|缓|突|隆|小|软|凸|弧)"),
    ("眼睑","鼻部",r"眦|眼角|眼睑|上睑|下睑|眼裂",
     r"(?:靠近?|临近|贴近|偏向)(?:鼻根|鼻梁|鼻背)(?:的)?(?:一侧|侧|方向)|(?:向|朝|往)(?:鼻根|鼻梁|鼻背)(?:方向)?(?:横向|水平|斜向|略微|稍)?(?:延伸|伸出|拉长|延展|伸展)"),
    ("耳廓","颧颊",r"耳屏|耳甲|耳廓|耳根",
     r"(?:靠近?|朝向|贴近)(?:面颊|颊面|脸颊)(?:的)?(?:一侧|侧|方向)"),
    ("眼睑","颧颊",r"眦|眼角|眼睑|上睑|下睑|眼裂",
     r"(?:向|朝|往)(?:颧峰|颧弓|面颊)(?:方向)?(?:斜向|横向)?(?:延伸|伸出|延展)"),
)


_BROW=r"眉弓|眉骨|眶上缘|眶上沟|上眼窝|眼窝(?:上部|上沿|上缘)|眼眶上缘"
_BROW_REFERENCE=("上面部","鼻部",_BROW,
                 r"(?:靠近?|临近|贴近|偏向|朝向)(?:鼻根|鼻梁|鼻背)(?:的)?(?:一端|一侧|侧|方向|端)")


def attribution(text,target,*,upper=False):
    """Bind each finding to its own cameras. Keep the original quote for audit."""
    groups=re.split(r"[；;。！？\n]+|[，,](?=(?:而|在|但|另)?(?:正面|斜侧|正侧|三视|各视))"
                    r"|(?<!正面)(?<!斜侧)(?<!正侧)(?<!双眼)(?<!近眼)(?<!可见眼)、(?=正面|斜侧|正侧)",text)
    rows=[]
    cameras=list(VIEWS)
    for clause in filter(None,map(str.strip,groups)):
        explicit=[v for v in VIEWS if v in clause]
        if "三视" in clause or "各视" in clause:
            cameras=list(VIEWS)
        elif explicit:
            cameras=explicit
        references=[]
        core=clause
        brow=target=="head" and upper and re.search(_BROW,core)
        if target=="head":
            for owner,near,anchor,pattern in ((_BROW_REFERENCE,*_RELATIONS) if brow else _RELATIONS):
                def replace(m):
                    prefix=core[:m.start()]
                    # Require the named subject in this clause. Do not demote
                    # a neighbor mentioned independently or by an unknown subject.
                    anchors=list(re.finditer(anchor,prefix))
                    if not anchors:
                        return m.group()
                    if owner=="上面部" and re.search(
                            r"内眦|外眦|眼角|上睑|下睑|眼睑|鼻翼|耳屏|另有|此外",prefix[anchors[-1].end():]):
                        return m.group()
                    if owner=="耳廓" and re.search(
                            r"鼻翼|口角|眼睑|眼角|下颌|颏部|颧(?:骨|弓|峰)|另有|此外",
                            prefix[anchors[-1].end():]):
                        return m.group()
                    if owner=="耳廓" and re.search(
                            r"(?:面颊|颊面|脸颊).{0,6}(?:接缝|交界处|连接处|共同边界|断层)"
                            r"|两者之间的断|跨越.{0,5}颊|延伸至颊面",core):
                        return m.group()
                    references.append(dict(owner=owner,neighbor=near,phrase=m.group()))
                    return " "
                core=re.sub(pattern,replace,core)
        if brow:
            # An upper socket finding and a canthus finding may coexist.
            # Treat the repeated socket in 眉弓与眼窝之间 as a landmark.
            # Keep independent lid, lower socket and nasal findings.
            rest=re.sub(r"(?:眉弓|眉骨)(?:下缘)?(?:与|和|到|至)眼窝(?!下)(?:之间)?"," ",core)
            owners=_mentions(re.sub(_BROW," ",rest),target)+["上面部"]
        else:
            owners=_mentions(core,target)
        if target=="head":
            owners.extend(k for k,(pattern,*_) in OBSERVATIONS.items() if re.search(pattern,core))
        if rows and not owners and re.fullmatch(r"(正面|斜侧|正侧)(尤其|尤为|更|最|较)?明显",clause):
            rows[-1]["quote"]+="，"+clause
            rows[-1]["views"]=list(dict.fromkeys(rows[-1]["views"]+cameras))
            continue
        rows.append(dict(quote=clause,owners=owners,views=cameras,references=references))
    return rows


def locations(text,target,*,upper=False):
    names={n for row in attribution(text,target,upper=upper) for n in row["owners"]}
    return [n for n in ((*HEAD,"上面部") if target=="head" else BODY) if n in names]


FACE = ("颧颊", "下颌角", "颏底")
HEAD.update({
    "颧颊": (((-.232,.698,.116,.134),(.232,.698,.116,.134)),
             ((.032,.704,.164,.128),(.362,.71,.078,.095)),
             ((.16,.69,.14,.136),)),
    "下颌角": (((-.19,.827,.138,.139),(.19,.827,.138,.139)),
               ((-.035,.826,.165,.132),(.303,.837,.091,.101)),
               ((.086,.836,.168,.128),)),
    "颏底": (((0,.962,.206,.105),),((.202,.955,.175,.106),),((.298,.961,.137,.095),)),
})
PATTERNS.update({
    "颧颊": "颧|颊|面中|面宽|中庭",
    "下颌角": "颌|下颚|腮|颏颈|下庭",
    "颏底": "颏|下巴",
})
PATTERNS["眼睑"] += "|眼裂|眼型|眼形|眼眶|眼神|双眼|眼白|瞳孔|上眼皮|下眼皮"
PATTERNS["耳廓"] += "|耳内|耳部|耳窝|耳朵"
PATTERNS["鼻部"] += "|鼻梁|鼻背|鼻根"
FACE_HINTS = {
    "颧颊": "正面控制颧宽，斜侧体现颧峰与颊面转折，正侧保持眶下连续",
    "下颌角": "正面调整下颌收束，斜侧和正侧清楚表现耳下升支到下颌体的转角，保留颈根",
    "颏底": "正面单独控制颏底宽度和弧度，斜侧同步，正侧核对颏尖前突和颏颈过渡",
}


def face_direction(job):
    spec = job.get("spec", {})
    traits = spec.get("traits", {})
    if job["target"] != "head" or job["i"] != 0:
        return ""
    instructions = ["分开塑造颧颊、下颌角、颏底。正面定宽，斜侧定转折，正侧定前突，逐项对齐三视图。"]
    if traits.get("face_shape") == "defined":
        instructions.append("保留有宽度的颏底和耳下下颌角，颊面向下颌体有明确转折。")
    if traits.get("bone") == "angular":
        instructions.append("以颧峰、下颌升支和颏面朝向表现骨点，不能用沟线或加深阴影代替体积。")
    if (spec.get("age") or 0) >= 25:
        instructions.append("依照设定年龄塑造成年面中和下庭，眼睑贴合眼球，眼裂比例遵循本人设定。")
    return "".join(instructions)


_PRESERVE = r"保持|保留|维持|锁定|固定|不动|不改|不要|禁止|不得|不再|不可|无需|避免|不加宽|不展宽|不收窄"
_WIDEN = (r"加宽|放宽|拓宽|外展|展宽|增宽|略宽|微扩|稍宽|撑开|向(?:左右|两侧)(?:略|稍|轻微|小幅)?(?:展开|展|扩)|"
          r"(?:增加|增大|扩大|提升).{0,7}宽度|宽度.{0,4}(?:增加|增大|扩大)")
_NARROW = r"收窄|变窄|缩窄|减窄|内收|(?:减小|减少|缩小).{0,7}宽度|宽度.{0,4}(?:减小|缩小)"


def clauses(text):
    """Keep view-qualified prohibitions separate from adjacent actions."""
    view = r"(?:(?:三视角|三个视角|三视图|正面|正视|斜侧|正侧|侧面|侧视|各视角)(?:图|面|角度)?(?:均|同步|只|仍|要|需|中|上|时|先|应|须|请|\s|[：:])*)?"
    verbs = _PRESERVE + "|加宽|展宽|拓宽|加强|强化|收窄|增加|抬高|调整|明确|缩短|突出|微扩"
    for part in re.split(r"[，。；,;\n]|(?:同时|但|并且|并)(?=(?:略|稍|适度|轻微|仅)?(?:"+verbs+"))", text):
        part = part.strip()
        if not part:
            continue
        core = re.sub(r"^(?:请|并|同时|在|从)?"+view, "", part)
        fixed = re.match(r"^(?:请|并|同时|继续|原位|务必|严格|仅|仍|需|要|应|须)*(?:"+_PRESERVE+")",core)
        yield part, bool(fixed or re.search(r"(?:保持不变|不变|不做调整|原样保留|维持原状)$",core))


def actionable(text):
    return "，".join(c for c,locked in clauses(text) if not locked)


def assessment(job, row):
    """Combine all current blockers, including hard grades missing from blind feedback."""
    target = job["target"]
    notes = (row.get("blind") or {}).get("surface_issues", [])
    issues = [msg for msg in row.get("issues", []) if not msg.startswith("白模曲面需返修")]
    fix = actionable(row.get("fix") or "")
    reasons = list(dict.fromkeys([*notes, *issues, *([fix] if fix and fix != "无" else [])]))
    zones, unknown = set(), []
    scores = row.get("scores", [])
    face_failed = (target == "head" and job.get("mode") == "full" and job.get("i") == 0
                   and len(scores) == 5 and scores[1] < job["threshold"])
    if face_failed:
        face = set(locations(fix + "。" + (row.get("note") or ""), target)).intersection(FACE)
        zones.update(face or FACE)
    for reason in reasons:
        if target=="head":
            # Direction of a canthus stroke is not a temple reconstruction.
            reason = re.sub(r"(?<=向)太阳穴(?=方向|延伸|拉长|伸出)", "外侧", reason)
            if reason.startswith("盲审") and re.search("女性|男性|成熟感|年龄",reason):
                reason = reason.replace("体型","脸型")
        names = set(locations(reason, target,upper=job.get("finding_scope")==2))
        if target == "head" and re.search("脸型|年龄|外观像|成熟感|幼态|面部轮廓", reason):
            names.update(FACE)
        if target=="body" and "面部轮廓" in names and (
                job.get("i")!=0 or job.get("mode")!="full" or
                re.search("颅顶|颅宽|面部上半|颈部|锁骨|肩|肘|上臂|前臂|躯干|手掌|手指|髋|大腿|小腿|肤色|虹膜|眼型|眼裂|鼻尖|眉毛",reason)):
            unknown.append(reason)
        elif (not names or re.search("换脸|整图|重新构图|体型|头身比|全身比例|眼距|骨相过于接近|贴边|裁切|身份不|建模预检|差异审查|跨版本身份|后颅|颅顶|发际线", reason)
                or (target == "head" and re.search("额头|额骨|太阳穴|眉毛|眉形|眉色|肤色|光照|画风|描边|后颈|锁骨|背景",reason))):
            unknown.append(reason)
        zones.update(names)
    return sorted(zones), reasons, unknown


_JAW_PATH = re.compile(
    r"(?P<source>(?:下颌下缘|下颌轮廓|下颌线|颌体|颌缘|颌线|颌角|耳下转角|耳下|下颌缘|颌体下缘))"
    r"(?:的|后|再|沿|沿下缘|自转角|转折后|过渡后|逐渐|平顺|自然|继续|轮廓线?|线条){0,5}"
    r"(?:向|朝|往|至|到|通向|过渡到)(?:正中)?(?P<end>颏部|颏底|颏尖|下巴)"
    r"(?:方向|两侧|的线条|的轮廓|过渡时|的|逐渐|渐进|斜向|自然|平顺|轻微|略微|适度|略|稍|微|地){0,5}"
    r"(?P<flow>内收|收窄|收束|斜收|收拢|外扩|外展)(?!颏底|下巴|宽度|截宽)")
_TURN = re.compile(r"收紧((?:耳下|下颌|颌体)?(?:转角|折角|转折|折点))")
_JAW_ROUTE = re.compile(
    r"(?:沿|循)(?P<source>下颌缘|下颌体|颌体|颌缘|颌线)(?:原有)?(?:轮廓|边缘)?向"
    r"(?P<flow>内收束|内斜收|内延伸|外延伸)(?:至|到)(?P<end>颏部|颏底|颏尖|下巴)"
    r"(?=$|[，。；,;])")


def geometric_subject(clause):
    """Extract directed paths before reading sizes. Keep the rest of the clause."""
    paths=[]
    def path(m):
        paths.append(dict(source=m["source"],destination=m["end"],phrase=m.group(),
                          direction=1 if m["flow"].startswith("外") else -1))
        return m["source"]+"走向"
    core=_JAW_PATH.sub(path,_JAW_ROUTE.sub(path,clause))
    core=re.sub(r"在原颌宽内|原有颌宽内|原宽度内","",core)
    core=re.sub(r"(?:外展|内收)(?=的?(?:转面|转折|折面|朝向|明暗))","",core)
    return _TURN.sub(r"明确\1",core),paths


def width_subject(clause):
    return geometric_subject(clause)[0]


def controls(fix):
    """Only determine the sign of explicitly requested contour changes."""
    result = {}
    ambiguous = set()
    for clause in re.split("[，；。 、]", actionable(fix)):
        if re.search("禁止|不要|避免|不可|不再|不宜|无需|不改变|不加", clause):
            continue
        clause=width_subject(clause)
        for region in set(locations(clause,"head")).intersection(FACE):
            out = bool(re.search(_WIDEN,clause))
            inward = bool(re.search(_NARROW,clause))
            sign = 1 if out else -1
            if (out and inward) or ((out or inward) and result.get(region, sign)!=sign):
                ambiguous.add(region)
            elif out or inward:
                result[region] = sign
            if region=="颏底" and re.search("收平|压平|平直|平缓|展平|削平|短平|拉平",clause):
                result["平颏"] = 1
            if region=="下颌角" and re.search("明确|加强|强化|突出|利落",clause):
                result["转角"] = 1
    return {k:v for k,v in result.items() if k not in ambiguous}


def sculpt(image, windows, frames, commands):
    """Apply small view-dependent contour controls inside the registered face masks."""
    if not commands:
        return {}
    source = image.copy()
    peaks = {}
    for i,(cx,top,h) in enumerate(frames):
        islands = [(z,b,w) for view,z,b,w in windows if view==i and z in FACE]
        if not islands:
            continue
        left=min(b[0] for _,b,_ in islands)
        right=max(b[2] for _,b,_ in islands)
        start=min(b[1] for _,b,_ in islands)
        end=max(b[3] for _,b,_ in islands)
        dx=np.zeros((end-start,right-left),dtype=float)
        dy=np.zeros_like(dx)
        for z,(a,b,c,d),weight in islands:
            # Taper to zero before crossing the join. Lateral width has no profile component.
            yy,xx=np.ogrid[b:d,a:c]
            t=(yy-top)/h
            u=(xx-cx)/h
            lateral=np.tanh((u-(0,.19,.31)[i])/.055)*(1,.68,0)[i]
            move=commands.get(z,0)*lateral*.009
            lift=0
            if z=="颏底" and commands.get("平颏"):
                lift=-.005*np.exp(-((u-(0,.24,.34)[i])/.077)**2-((t-.983)/.045)**2)
            if z=="下颌角" and commands.get("转角"):
                move=move+.006*(lateral if i==0 else -1)*np.exp(-((t-.833)/.049)**2)
                lift=.004*np.exp(-((t-.83)/.05)**2)
            fade=np.clip((weight-.48)/.52,0,1)
            fade=fade*fade*(3-2*fade)
            dx[b-start:d-start,a-left:c-left]+=fade*move*h
            dy[b-start:d-start,a-left:c-left]+=fade*lift*h
        if min(dx.shape)<3:
            raise SheetIssue("脸型控制区域分辨率不足")
        # Limit strain at narrow protected boundaries before inverse sampling.
        slope=max(float(np.max(abs(k))) for field in (dx,dy) for k in np.gradient(field))
        factor=min(1,.30/max(slope,1e-8))
        y,x=np.nonzero((dx!=0)|(dy!=0))
        if not x.size:
            continue
        sx=(left+x-factor*dx[y,x]).clip(0,image.shape[1]-1.001)
        sy=(start+y-factor*dy[y,x]).clip(0,image.shape[0]-1.001)
        ix,iy=sx.astype(int),sy.astype(int)
        u,v=(sx-ix)[:,None],(sy-iy)[:,None]
        image[start+y,left+x]=np.rint(
            (1-v)*((1-u)*source[iy,ix]+u*source[iy,ix+1])
            +v*((1-u)*source[iy+1,ix]+u*source[iy+1,ix+1])).astype(np.uint8)
        peaks[VIEWS[i]]=round(float(factor*np.hypot(dx,dy).max()),3)
    return peaks


def local_veto(job, row):
    """Locate a rejected surface for editing. Never changes acceptance or its veto."""
    if (not row.get("fatal") or not drawing_plan.typed(job) or row.get("i") != 0
            or row.get("same_identity") is not True or row.get("unresolved")
            or row.get("version_review",{}).get("approved") is False
            or row.get("local_edit",{}).get("error") or row.get("preflight",{}).get("passed") is False):
        return {}
    measure = row.get("measure") or {}
    if measure.get("views_separated") is not True or measure.get("touches_edge") is not False:
        return {}
    claims = (row.get("blind") or {}).get("surface_issues", [])
    scope = {}
    for finding in row["fatal"]:
        if re.search("身份|非同一|换脸|不同人|全图|裁切|比例|缺失视|遮挡|水印|画幅|错位|多余|重影|重复人|出框",finding):
            return {}
        names = locations(finding,"head",upper=job.get("finding_scope")==2)
        if len(names)!=1 or not re.search("正面|斜侧|正侧|三视|各视",finding):
            return {}
        part = names[0]
        if part=="眼睑" and re.search(medial_lid.INNER,finding):
            return {}
        patterns = {"眼睑": ("悬挑|尖片|尖薄|尖锐|尖长|尖角|超出外眦|外伸|伸出|超出.*交会",),
                    "耳廓": ("分叉|两脚|三角窝","耳屏|切迹")}
        views = claim_views(finding,part,upper=job.get("finding_scope")==2)
        if not views or part not in patterns:
            return {}
        matched = False
        for pattern in patterns[part]:
            if not re.search(pattern,finding):
                continue
            matched = True
            supported = {v for msg in claims if re.search(pattern,msg)
                         and (part!="眼睑" or medial_lid.temporal_claim(msg))
                         and re.search("正面|斜侧|正侧|三视|各视",msg) for v in claim_views(msg,part,upper=job.get("finding_scope")==2)}
            if not views.issubset(supported):
                return {}
        if not matched:
            return {}
        scope.setdefault(part,set()).update(views)
    return {part:sorted(views) for part,views in scope.items()}


def _bound_ruling(job,row):
    import cranial_fit
    ruling=row.get("arbitration",{})
    hashes=[row.get("hash")]
    if job.get("design_reference"):
        hashes.append(job["design_reference"]["sha256"])
    hashes.append(job["body_identity"])
    if cranial_fit.review_source(job):
        hashes.append(job["body_clay"]["sha256"])
        proof=row.get("shape_comparison") or {}
        if cranial_fit.comparison_path(job,proof):
            if proof["candidate"]!=row.get("hash"):
                return False
            hashes.append(proof["face_board"]["sha256"])
    return bool(all(hashes) and ruling.get("decision")=="resolve" and ruling.get("hashes")==hashes)


def rebuild_scope(job,row,ops):
    """A nonfatal repair also needs an independent, same-camera reading of the corner."""
    if (not drawing_plan.typed(job) or not _bound_ruling(job,row)
            or any(op not in row["arbitration"].get("ops",[]) for op in ops)):
        return {}
    if row.get("fatal"):
        return local_veto(job,row)
    measure=row.get("measure") or {}
    if (row.get("same_identity") is not True or row.get("i")!=0 or row.get("unresolved")
            or row.get("version_review",{}).get("approved") is False
            or row.get("preflight",{}).get("passed") is False or row.get("local_edit",{}).get("error")
            or measure.get("views_separated") is not True or measure.get("touches_edge") is not False):
        return {}
    lid=next((o for o in ops if o["part"]=="眼睑" and o["op"]=="曲面"),None)
    if not lid:
        return {}
    if lid.get("lid",{}).get("corner")=="内眦收口":
        claims=medial_lid.editable(row)
        return {"内眦":sorted(claims)} if claims and set(claims)==set(lid["views"]) else {}
    claims=(row.get("blind") or {}).get("surface_issues",[])
    views={v for msg in claims if re.search("正面|斜侧|正侧|三视|各视",msg)
           and re.search("悬挑|尖片|超出外眦|外伸|伸出|短钩|收口|尖折",msg)
           for v in claim_views(msg,"眼睑",upper=job.get("finding_scope")==2)}
    return {"眼睑":sorted(views)} if views and views==set(lid["views"]) else {}


def veto_plan(job, row, edit):
    """A local rejection must reach the same registered operation on every camera."""
    if not (row.get("fatal") and drawing_plan.typed(job)):
        return
    required=local_veto(job,row)
    ruling=row.get("arbitration",{})
    if (not required or not edit or edit.get("sha256")!=row["hash"] or not edit.get("geometry_lock")
            or not _bound_ruling(job,row)):
        raise SheetIssue("否决项没有同身份、同视角的局部返修证据，禁止整头重绘")
    for part,views in required.items():
        op=next((o for o in edit.get("operations",[]) if o["part"]==part and o["op"]=="曲面"),None)
        if not op or op not in ruling.get("ops",[]) or not set(views)<=set(op["views"]):
            raise SheetIssue("局部否决项没有可执行的修法 · "+part)
        if part=="眼睑" and op.get("lid",{}).get("corner") not in ("回收悬挑","重建收口"):
            raise SheetIssue("眼尾否决项缺少立体收口操作")


def plan(job, history):
    """Use a bounded union when all causes fit, otherwise inherit the complete sheet."""
    import chin_fit
    import body_skin
    import body_face
    if face := body_face.plan(job,history):
        return face
    if skin := body_skin.plan(job,history):
        return skin
    if locked := chin_fit.reference_edit(job, history):
        return locked
    if not history or not job.get("fix") or "drawing_limit" not in job or job.get("refine_base"):
        return
    last = history[-1]
    if ((last.get("fatal") and not local_veto(job,last))
            or last.get("version_review",{}).get("approved") is False):
        return
    if any(msg.startswith("差异审查") for msg in last.get("issues",[])):
        return
    ruling = last.get("arbitration", {})
    if ruling.get("decision") == "resolve":
        # Keep all raw opinions on the event. Do not leak competing actions via the edit list.
        last = dict(last, fix=ruling["fix"], note="", issues=[], blind={})
    zones, reasons, unknown = assessment(job, last)
    if not reasons:
        return
    plan = dict(file=last["file"], sha256=last["hash"], zones=zones, reasons=reasons)
    # Retain a verified reference for specific losses, while editing the latest draft.
    if (risk := last.get("regression")) and last.get("visual_check",{}).get("decision")!="stable":
        plan["protect"] = risk["reopened"] + risk["losses"]
        prior = next((a for a in history[:-1] if a["file"]==risk["base"]), None)
        if prior and prior.get("version_review",{}).get("approved") is not False and not prior.get("fatal"):
            plan["restore"] = dict(file=prior["file"],sha256=prior["hash"])
    if "面部轮廓" in zones:
        pct = (last.get("measure") or {}).get("head_pct")
        if isinstance(pct, (int,float)) and 9 <= pct <= 17:
            plan["head_fraction"] = pct/100
        else:
            unknown.append("头高无法定位")
    if unknown or not zones:
        if job.get("mode") not in ("full","direct"):
            return
        plan.update(whole=True, unbounded=unknown)
    if job["target"]=="head" and job.get("i")==0 and job["mode"]=="full":
        fix = last.get("fix") or ""
        plan["controls"] = controls(fix)
        inherited_locks=last.get("local_edit",{}).get("preserve",[])
        plan["preserve"] = list(dict.fromkeys([*inherited_locks,*(c for c,fixed in clauses(fix) if fixed)]))
        if any(re.search(r"颏底宽度|下巴宽度|不(?:再)?(?:加宽|展宽)颏底",c) for c in plan["preserve"]):
            plan["controls"].pop("颏底",None)
        if (job.get("chin_target") or plan.get("whole") or last.get("local_edit",{}).get("geometry_lock")
                or ((job.get("body_identity") or job.get("design_reference")) and set(zones).intersection((*FACE,"鼻部","唇部")))):
            first = next((r for r in history if not r.get("fatal") and r.get("version_review",{}).get("approved") is not False),last)
            inherited = last.get("local_edit",{}).get("geometry_lock")
            plan["geometry_lock"] = inherited or dict(file=first["file"],sha256=first["hash"])
            if plan.get("whole"):
                # The artist can coordinate across the face, never replace the sheet.
                if any("眼距" in text for text in unknown):
                    zones[:] = sorted(set(zones)|{"眼睑"})
                if any(re.search("太阳穴|额头|额骨|眉毛|眉形|眉色|颅顶|后颅",t) for t in unknown):
                    zones.append("上面部")
                if not zones:
                    zones.extend(HEAD)
        if ruling.get("ops"):
            drawing_plan.bind(job,history[-1],plan,ruling)
            plan["reconstruction"]="fit"
            threshold=job.get("threshold",90)
            if reason:=switch_reason(history,threshold):
                basis=switch_basis(history,threshold)
                if not basis:
                    raise SheetIssue(reason+"，缺少可独立验证的替代修法")
                import shape_contribution
                proof=last["local_edit"]
                with Image.open(source(job,plan)) as im:
                    effects=shape_contribution.load(job,proof,im.size)
                    if not effects or any(e["part"] not in effects for e in basis):
                        raise SheetIssue("无法复核上轮实际贡献")
                    if reason!="连续降分":
                        prior=history[-2]
                        source(job,dict(file=prior["file"],sha256=prior["hash"]))
                        old=shape_contribution.load(job,prior["local_edit"],im.size)
                        if not old or any(e["part"] not in old for e in basis):
                            raise SheetIssue("无法复核连续两轮实际贡献")
                plan.update(reconstruction="residual",switch_basis=basis,switch_reason=reason)
            elif len(history)>1 and last.get("local_edit",{}).get("reconstruction")=="residual":
                _inherit_solver(job,history[-2],history[-1],plan)
    routes=last.get("region_routes",[])
    if routes and not plan.get("operations"):
        if plan.get("whole") or any(q["owner"]!=q["region"] or q["owner"] not in zones for q in routes):
            raise SheetIssue("缺少可锁定复核部位的局部操作")
        plan["review_sites"]=[{k:r[k] for k in ("owner","view","box","id")} for r in routes]
        plan["review_views"]={r["owner"]:sorted(reported_views(history[-1],r["owner"],job["target"],upper=job.get("finding_scope")==2)) for r in routes}
    return plan


def _inherit_solver(job,previous,last,plan):
    """Retain a measured local improvement only in the same approved cameras."""
    import shape_contribution
    proof=last.get("local_edit",{})
    initial=proof.get("reconstruction")=="fit"
    if initial and (last.get("same_identity") is not True or previous.get("same_identity") is not True
            or last.get("fatal") or last.get("score",0)<previous.get("score",0)
            or proof.get("deferred") or proof.get("inherited_solver")
            or not proof.get("orbit_preview") or not proof.get("effects")):
        return
    if (proof.get("reconstruction") not in ("fit","residual") or last.get("unresolved")
            or (last.get("fatal") and not rebuild_scope(job,last,plan["operations"]))
            or last.get("same_identity") is False or proof.get("outside")!=0 or proof.get("error")
            or last.get("scores",[0,0])[1]<previous["scores"][1]):
        return
    authorized={v for op in plan["operations"] if op["part"]=="眼睑"
                and sheet_landmarks.retraction_requested(op) for v in op["views"]}
    if initial:
        # A complete first reconstruction may already have shortened the
        # overhang. Confirm the exact command, side and camera before reuse.
        requested={v for o in plan["operations"] if o["part"]=="眼睑"
                   and o.get("lid",{}).get("corner")=="重建收口"
                   and not o["lid"].get("arch_views") for v in o["views"]}
        active={p["view"] for p in proof["orbit_preview"] if p.get("method")=="globe"}
        if not requested or authorized!=requested or not requested.issubset(active):
            return
        for ev in (previous,last):
            if not requested.issubset(reported_views(ev,"眼睑","head",upper=job.get("finding_scope")==2)):
                return
    else:
        authorized &= {v for s in proof.get("switch_basis",[]) if s["part"]=="眼睑" for v in s["views"]}
    ears={v for op in plan["operations"] if op["part"]=="耳廓" and op["op"]=="曲面" for v in op["views"]}
    ears &= {v for s in proof.get("switch_basis",[]) if s["part"]=="耳廓" for v in s["views"]}
    if not authorized and not ears:
        return
    if (proof.get("output")!=last["hash"] or proof.get("sha256")!=previous["hash"]
            or plan["sha256"]!=last["hash"] or proof.get("file")!=previous["file"]
            or proof.get("plan_hash")!=previous.get("repair_check",{}).get("plan_hash")):
        raise SheetIssue("继承修法缺少相邻两稿与原计划的匹配证据")
    source(job,proof)
    with Image.open(source(job,plan)) as im:
        effects=shape_contribution.load(job,proof,im.size)
    if not effects or (authorized and "眼睑" not in effects) or (ears and "耳廓" not in effects):
        raise SheetIssue("继承修法缺少已核验的局部贡献")
    metrics=proof.get("contour",{}).get("shape_metrics",[])
    retained=[]
    for view in sorted(authorized):
        eyes=[p for p in proof.get("landmarks",[]) if p.get("orbit") and p["view"]==view]
        if not eyes or not any(r["part"]=="眼睑" and r["views"].get(view,0)>=3
                               for r in proof["effects"]["records"]):
            continue
        labels=[view+("左" if p["side"]==1 else "右") if view=="正面" else view for p in eyes]
        methods=("globe",) if initial else ("globe-fillet","globe-fillet-turn")
        if initial and (len(eyes)!=(2 if view=="正面" else 1) or
                any(not p["orbit"].get("closure") or not p["orbit"].get("contact") for p in eyes)):
            continue
        if sum(m["feature"]=="睑缘求解" and m["view"]==view and m["after"] in methods
               for m in metrics)!=len(labels):
            continue
        def gain(label):
            values={m["feature"]:m["before"]-m["after"] for m in metrics
                    if m["view"]==label and m["unit"] in ("px","灰阶")}
            if any(p["orbit"].get("upper_trace") for p,key in zip(eyes,labels) if key==label):
                if min(values.get(k,-1) for k in ("上睑外侧亮边覆盖","双缘间暗谷"))<0:
                    return False
            if initial and (values.get("上睑尖端至交会点",0)<1
                    or values.get("固定外眦区域暗缝与折痕",0)<=0):
                return False
            return (values.get("上睑尖端至交会点",-1)>=0 and values.get("悬挑暗缝反差",0)>=0
                    and max(values.get("悬挑暗缝反差",0),values.get("上睑外侧亮边覆盖",0))>0
                    and values.get("交会点外侧暗缝反差",-1)>=0)
        if all(gain(label) for label in labels):
            retained.append(view)
    if initial and set(retained)!=authorized:
        return
    basis=[dict(part="眼睑",views=retained,defect="睑缘收束")] if retained else []
    for view in sorted(ears):
        if not any(r["part"]=="耳廓" and r["views"].get(view,0)>=3 for r in proof["effects"]["records"]):
            continue
        # Reuse only the same cartilage operation. Compare the independently
        # measured branches to the original fit targets, not raw darkness.
        detail=" ".join(o["detail"] for o in plan["operations"] if o["part"]=="耳廓" and view in o["views"])
        for defect,pattern,features,goal in (("对耳轮分叉","分叉|两脚|三角窝|上下脚",("对耳轮上脚","对耳轮下脚"),21),
                                             ("耳屏切迹","耳屏|切迹",("耳屏",),15)):
            if not re.search(pattern,detail) or not any(s["part"]=="耳廓" and s["defect"]==defect
                    and view in s["views"] for s in proof["switch_basis"]):
                continue
            if defect=="对耳轮分叉" and job.get("cartilage_registration") in (1,2):
                import ear_relief
                if (proof.get("cartilage_sections")!=job["cartilage_registration"]
                        or not ear_relief.verified(proof.get("ear_preview",[]),view)):
                    continue
                with Image.open(source(job,proof)) as old, Image.open(source(job,plan)) as new:
                    if not ear_relief.reproduce(old,new,proof,metrics,view):
                        continue
            gains=[abs(m["before"]-goal)-abs(m["after"]-goal) for m in metrics
                   if m["view"]==view and m["feature"] in features]
            if len(gains)==len(features) and min(gains)>=0 and max(gains)>0:
                basis.append(dict(part="耳廓",views=[view],defect=defect))
    if basis:
        light=[dict(view=p["view"],side=p.get("side"),contact=p["orbit"].get("contact"),
                    contrast=p["orbit"].get("contact_contrast"),reach=p["orbit"].get("closure"))
               for p in proof.get("landmarks",[]) if p.get("orbit") and p["view"] in retained]
        for p in light:
            matches=[entry for entry in proof.get("contour",{}).get("landings",[])
                     if entry["view"]==p["view"] and entry["side"]==p["side"]]
            if len(matches)>1:
                raise SheetIssue("同一眼角存在多份衔接测量")
            if matches:
                p["landing"]=matches[0]
        plan.update(reconstruction="residual",switch_reason="继承已验证的局部改善",
            switch_basis=basis,
            inherited_solver=dict(source=last["hash"],prior=previous["hash"],
                                  evidence=proof["effects"]["sha256"],views=retained,light=light))
        if initial:
            plan["inherited_solver"]["initial_fit"]=True


def regression(job, history, row):
    """A comparison is diagnostic only. It never promotes an older rejected candidate."""
    if not history or row.get("fatal") or history[-1].get("fatal"):
        return {}
    old = history[-1]
    losses = []
    labels = ("三视图", "骨相与脸型" if job["target"]=="head" else "比例与体型",
              "五官与风格", "阶段完成度", "渲染质量")
    for i, (before, after) in enumerate(zip(old["scores"], row["scores"])):
        lower = job["threshold"] if i == 1 and job["i"] == 0 else 68
        if after < lower <= before or before-after >= 4:
            losses.append(f"{labels[i]} {before}→{after}")
    def reported(event):
        return {z for msg in (event.get("blind") or {}).get("surface_issues", [])
                for z in locations(msg,job["target"],upper=job.get("finding_scope")==2)}
    def age(event):
        return any("外观像" in msg for msg in event.get("issues", []))
    reopened = sorted((reported(row)-reported(old)) & set().union(*(reported(x) for x in history[:-1])))
    if age(row) and not age(old) and row.get("age_audit",{}).get("decision")!="current_veto":
        reopened.append("年龄感")
    return dict(losses=losses, reopened=reopened, base=old["file"]) if losses or reopened else {}


def lost_lock(history, proposed):
    """Reject a fallback to a fresh image when a geometry contract is active."""
    proposed = proposed or {}
    if proposed.get("facial_planes") and history and proposed.get("sha256")==history[-1].get("hash"):
        # The preflight compares every locked contour and the full silhouette
        # against this exact latest image. No old chin displacement is repeated.
        return False
    for row in reversed(history):
        previous = row.get("local_edit", {})
        if previous.get("skin_lock"):
            return proposed.get("skin_lock")!=previous["skin_lock"]
        anchor = previous.get("geometry_lock")
        if anchor:
            return proposed.get("geometry_lock") != anchor
        if previous.get("chin_anchor") and previous.get("contour"):
            if proposed.get("geometry_lock"):
                return False
            return not (proposed.get("chin_anchor") and
                        proposed.get("sha256")==previous.get("sha256") and
                        proposed.get("width_lock")==previous.get("width_lock"))
    return False


def switch_reason(history,threshold=90):
    """Do not count a trivial rebound after two edits as recovery."""
    if declining(history):
        return "连续降分"
    rows=history[-3:]
    if len(rows)!=3 or any(e.get("fatal") or e.get("local_edit",{}).get("error") for e in rows):
        return ""
    for label,values in (("总分",[e["score"] for e in rows]),
                         ("脸型",[e["scores"][1] for e in rows])):
        if max(values)<threshold and max(values[1:])<values[0]+2:
            return label+"连续三稿低于门槛且改善不足 2 分"
    return ""


def switch_basis(history,threshold=90):
    """Require repeated visual evidence in the very cameras actually modified."""
    reason=switch_reason(history,threshold)
    if not reason:
        return []
    plateau=reason!="连续降分"
    previous,last=history[-2:]
    ruling=last.get("arbitration",{})
    if (ruling.get("decision")!="resolve" or any(e.get("fatal") or e.get("unresolved") for e in (previous,last))
            or any(e.get("local_edit",{}).get("reconstruction")=="residual" for e in history)):
        return []
    proof=last.get("local_edit",{})
    if (proof.get("reconstruction")!="fit" or proof.get("output")!=last.get("hash")
            or proof.get("sha256")!=previous.get("hash") or proof.get("outside")!=0):
        return []
    earlier=previous.get("local_edit",{})
    if plateau and (earlier.get("output")!=previous.get("hash") or earlier.get("outside")!=0
                    or earlier.get("sha256")!=history[-3].get("hash") or earlier.get("reconstruction")!="fit"):
        return []
    patterns=[("眼睑",lid_intent.OVERHANG,"睑缘收束"),
              ("眼睑","短钩|钩状短折|下垂小钩","外眦短钩"),
              ("耳廓","分叉|两脚|三角窝|上下脚","对耳轮分叉"),
              ("耳廓","耳屏|切迹","耳屏切迹")]
    evidence=[]
    for part,pattern,defect in patterns:
        def views(event):
            routes={(r.get("claim"),r["view"],r["region"],r.get("location")):r for r in event.get("region_routes",[])}
            messages=[m for m in (event.get("blind") or {}).get("surface_issues",[]) if re.search(pattern,m)
                      and (pattern!=lid_intent.OVERHANG or lid_intent.overhang_claim(m))
                      and (part!="眼睑" or medial_lid.temporal_claim(m))]
            matching={k:r for k,r in routes.items() if k[0] in messages}
            return {v for name,v in _prior_sites(messages,"head",matching) if name==part}
        confirmed=views(previous)&views(last)
        supported={v for op in proof.get("effects",{}).get("records",[]) if op["part"]==part
                   for v,n in op["views"].items() if n>=3}
        if plateau:
            confirmed &= views(history[-3])
            supported &= {v for op in earlier.get("effects",{}).get("records",[]) if op["part"]==part
                          for v,n in op["views"].items() if n>=3}
        for op in ruling.get("ops",[]):
            if op["part"]!=part or op["op"]!="曲面" or part in last.get("frozen",[]):
                continue
            if part=="眼睑" and not sheet_landmarks.retraction_requested(op):
                continue
            if part=="耳廓" and not re.search(pattern,op["detail"]):
                continue
            visible=sorted(confirmed & supported & set(op["views"]))
            if visible:
                evidence.append(dict(part=part,defect=defect,views=visible))
    return evidence


def declining(history):
    last = history[-3:]
    if len(last) < 3 or any(e.get("local_edit",{}).get("error") for e in last):
        return False
    return any(a > b > c for a,b,c in zip(*([e["score"],e["scores"][1]] for e in last)))


def source(job, edit):
    path = Path(job["dir"])/edit["file"]
    if (path.parent != Path(job["dir"]) or path.is_symlink()
            or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=edit["sha256"]):
        raise ValueError("局部返修底稿已变化，停止返修")
    return path


def frames(image, target):
    views, scale = split_views(image)
    fraction = chin_fraction(views[-1]) if target=="head" else 1
    return [(v.cx/scale,v.top/scale,v.height*fraction/scale) for v in views]


def _windows(size, frame, regions, target, halo=0, head_fraction=.138):
    table = HEAD if target=="head" else BODY
    if "上面部" in regions and target=="head":
        table = dict(HEAD, 上面部=tuple(((0,.34,.395,.28),) for _ in VIEWS))
    width,height=size
    for i,(cx,top,h) in enumerate(frame):
        left = 0 if i==0 else round((frame[i-1][0]+cx)/2)
        right = width if i==2 else round((cx+frame[i+1][0])/2)
        for name in regions:
            for u,t,rx,ry in table[name][i]:
                if name == "面部轮廓":
                    ratio=head_fraction/.138
                    u,t,rx,ry=u*ratio,t*ratio,rx*ratio,ry*ratio
                rx,ry=rx+halo,ry+halo
                x,y=cx+u*h,top+t*h
                a,b=max(left,round(x-rx*h)),max(0,round(y-ry*h))
                c,d=min(right,round(x+rx*h)),min(height,round(y+ry*h))
                if c<=a or d<=b:
                    raise SheetIssue("局部保护范围无法落到三视图")
                yy,xx=np.ogrid[b:d,a:c]
                r=np.hypot((xx-x)/(rx*h),(yy-y)/(ry*h))
                w=np.clip((1-r)/.22,0,1)
                # The frontal outer canthus and helix envelopes meet at the temple.
                # Taper both inside the boundary so an eyelid edit never reaches an ear.
                if i==0 and name in ("眼睑","耳廓"):
                    distance=(np.abs(xx-cx)/h-.30)*(1 if name=="耳廓" else -1)
                    w=np.minimum(w,np.clip(distance/.017,0,1))
                yield i,name,(a,b,c,d),w*w*(3-2*w)


def masks(size, frame, regions, target, head_fraction=.138):
    """Subtract protected features from overlapping cheek/jaw/chin masks."""
    locks = None
    if target == "head" and set(regions).intersection(FACE):
        locks = np.zeros(size[::-1], dtype=np.float32)
        preserve = [z for z in HEAD if z not in regions and z not in FACE]
        for margin in (.012,0):
            for _, _, (a,b,c,d), weight in _windows(size,frame,preserve,target,halo=margin):
                field = locks[b:d,a:c]
                np.maximum(field, np.clip(weight*6,0,1) if margin else weight>0, out=field)
    for i,name,box,weight in _windows(size,frame,regions,target,head_fraction=head_fraction):
        if locks is not None and name in FACE:
            a,b,c,d = box
            weight = weight*(1-locks[b:d,a:c])
        yield i,name,box,weight


def review_masks(size,frame,name,target,pct):
    if name=="上面部" and target=="head":
        # Include the nasal end of both brows and the far socket in oblique
        # view. This rectangle is never used for the artist's edit mask.
        width,height=size
        for i,(cx,top,h) in enumerate(frame):
            back,front=((-.38,.38),(-.15,.46),(.085,.49))[i]
            l=max(0 if not i else round((frame[i-1][0]+cx)/2),round(cx+h*back))
            r=min(width if i==2 else round((cx+frame[i+1][0])/2),round(cx+h*front))
            y=max(0,round(top+.355*h))
            b=min(height,round(top+.654*h))
            if b<=y or r<=l:
                raise SheetIssue(VIEWS[i]+"眉眶复核范围越界")
            yield i,name,(l,y,r,b),np.ones((b-y,r-l),np.float32)
        return
    if name not in OBSERVATIONS or target!="head":
        yield from masks(size,frame,[name],target,pct)
        return
    _,start,end,span=OBSERVATIONS[name]
    width,height=size
    for i,(cx,top,h) in enumerate(frame):
        l=max(0 if not i else round((frame[i-1][0]+cx)/2),round(cx-h*span))
        r=min(width if i==2 else round((frame[i+1][0]+cx)/2),round(cx+h*span))
        y=max(0,round(top+start*h))
        b=min(height,round(top+end*h))
        if b<=y or r<=l:
            raise SheetIssue(VIEWS[i]+name+"无可复核的画幅")
        yield i,name,(l,y,r,b),np.ones((b-y,r-l),np.float32)


def refine_offset(base, donor, windows, strength, view, anchor, other):
    """Search translation along the common seam, never fit the editable interior."""
    cx, top, h = anchor
    u, v, span = other
    scale = span / h
    samples = []
    for i, _, (a,b,c,d), w in windows:
        if i != view:
            continue
        ys, xs = np.nonzero((w>.02) & (strength[b:d,a:c]<.45))
        if not len(xs):
            continue
        step = max(1,len(xs)//450)
        x, y = xs[::step]+a, ys[::step]+b
        samples.append((np.rint(u+(x-cx)*scale).astype(int),
                        np.rint(v+(y-top)*scale).astype(int),base[y,x].astype(np.int16)))
    if not samples:
        raise SheetIssue("未能定位可核对的修复边界")
    def cost(dx,dy):
        errors = []
        for x,y,ref in samples:
            val = donor[(y+dy).clip(0,donor.shape[0]-1),(x+dx).clip(0,donor.shape[1]-1)]
            delta = np.max(abs(val-ref),axis=1)
            k = int(.9*(len(delta)-1))
            errors.append(float(np.partition(delta,k)[k]))
        return max(errors) + np.mean(errors) + .35*(abs(dx)+abs(dy))
    radius = round(.016*span)
    x = y = 0
    if radius and cost(0,0)>25:
        for step in (max(1,radius//3), 1):
            offsets=range(-radius,radius+1,step) if step>1 else range(-2,3)
            candidates={(x+dx,y+dy) for dx in offsets for dy in offsets
                        if max(abs(x+dx),abs(y+dy))<=radius}
            x,y=min(sorted(candidates | {(x,y)}), key=lambda p:cost(*p))
    return x,y


def protect(job, edit, raw):
    """Register the artist's returned PNG separately for each view, then pin the exterior."""
    path=source(job,edit)
    if edit.get("facial_planes"):
        import body_face
        if sha256(raw).hexdigest()!=edit["sha256"]:
            raise SheetIssue("颧颌转面不得引入外部图稿")
        return body_face.apply(job,edit)
    direct=edit.get("contour_only")
    if direct:
        row=job["events"][-1]
        if (not (scope:=rebuild_scope(job,row,edit["operations"]))
                or scope!=edit.get("local_veto" if row.get("fatal") else "corner_evidence")
                or row.get("hash")!=edit.get("sha256")
                or not drawing_plan.can_reconstruct(edit) or sha256(raw).hexdigest()!=edit["sha256"]
                or edit.get("plan_hash")!=drawing_plan.fingerprint(edit)
                or not edit.get("plan_hash") or edit["plan_hash"]!=row.get("repair_check",{}).get("plan_hash")):
            raise SheetIssue("原稿重建缺少已验证的定位计划")
        veto_plan(job,row,edit)
    with Image.open(path) as im, Image.open(BytesIO(raw)) as revised:
        original, donor=im.convert("RGB"),revised.convert("RGB")
        if any("A" in frame.getbands() or "transparency" in frame.info for frame in (im, revised)):
            if any(frame.convert("RGBA").getchannel("A").getextrema()[0] != 255 for frame in (im, revised)):
                raise SheetIssue("透明底图无法确认局部边界")
    target=job["target"]
    if edit.get("skin_lock"):
        import body_skin
        return body_skin.protect(job,edit,original,donor,raw)
    if abs(original.width/original.height - donor.width/donor.height)>.05:
        raise SheetIssue("返修稿画幅变化过大")
    lock=edit.get("geometry_lock")
    if not lock and edit.get("whole") and target=="head" and job.get("mode")=="full" and job.get("i")==0:
        raise SheetIssue("头部整稿协调缺少几何基准")
    if edit.get("whole") and not lock:
        # Even an unlocalized edit may not discard a previously measured contour.
        if original.size!=donor.size or np.array_equal(original,donor):
            raise SheetIssue("整稿协调改变了画幅或未落实修改")
        check = {}
        if job.get("chin_target") or any(r.get("local_edit",{}).get("contour") for r in job.get("events",[])):
            import chin_fit
            old,new=frames(original,target),frames(donor,target)
            if any(max(abs(a-b) for a,b in zip(f,g))>.02*f[2] for f,g in zip(old,new)):
                raise SheetIssue("整稿协调导致视角位置或比例漂移")
            before,after=(chin_fit.measure(pic,target) for pic in (original,donor))
            chin_fit.check_lock(before,after,0)
            check=dict(before=before,after=after)
        return raw, dict(**edit, output=sha256(raw).hexdigest(), donor=sha256(raw).hexdigest(),geometry_check=check)
    old,new=frames(original,target),frames(donor,target)
    base=np.asarray(original)
    out=base.copy()
    strength=np.zeros(base.shape[:2],dtype=np.float32)
    evidence=[]
    windows = drawing_plan.windows(edit,masks(original.size,old,edit["zones"],target,edit.get("head_fraction",.138)))
    if edit.get("landmarks"):
        windows=sheet_landmarks.support(windows,edit["landmarks"],original.size)
    windows=drawing_plan.exclude_frozen(edit,windows,original.size,old)
    components=np.zeros_like(base,dtype=np.int16) if edit.get("attribution_version")==1 else None
    opacity=np.zeros_like(strength)
    for i,n,(a,b,c,d),weight in windows:
        value=drawing_plan.strength(edit,"曲面",n,VIEWS[i])
        field=opacity[b:d,a:c]
        np.maximum(field,weight*value,out=field)
    for _,_,(a,b,c,d),weight in windows:
        field=strength[b:d,a:c]
        np.maximum(field,weight,out=field)
    offsets = {}
    donor_pixels = np.asarray(donor)
    for i,name,box,weight in windows:
        a,b,c,d=box
        cx,top,h=old[i]
        x,y,span=new[i]
        k=span/h
        if (abs(k*original.height/donor.height-1)>.075
                or abs(cx/original.width-x/donor.width)>.04
                or abs(top/original.height-y/donor.height)>.06):
            raise SheetIssue(f"{VIEWS[i]}比例或机位漂移，局部配准不可靠")
        if i not in offsets:
            offsets[i] = refine_offset(base, donor_pixels, windows, strength, i, old[i], new[i])
        dx,dy=offsets[i]
        x+=dx
        y+=dy
        patch=donor.transform((c-a,d-b),Image.Transform.AFFINE,
            (k,0,x+(a-cx)*k,0,k,y+(b-top)*k),Image.Resampling.BICUBIC)
        ref=base[b:d,a:c]
        delta=np.asarray(patch,dtype=float)-ref
        if components is not None:
            components[b:d,a:c]=delta
        # A shared internal edge between two targeted zones is not a join.
        field=strength[b:d,a:c]
        seam=np.max(abs(delta),axis=2)[(weight>.02)&(field<.45)]
        if seam.size and np.percentile(seam,90)>42:
            raise SheetIssue(f"{VIEWS[i]}{name}修复边界无法对齐")
        out[b:d,a:c]=np.rint(ref+opacity[b:d,a:c,None]*delta).clip(0,255).astype(np.uint8)
        evidence.append(dict(view=VIEWS[i],zone=name,box=list(box),offset=[dx,dy],
            edge=round(float(np.percentile(seam,90)),2) if seam.size else None))
    if not direct and not np.any(out!=base):
        raise SheetIssue("目标区域没有可见改动")
    contour = {}
    cmd = edit.get("controls") or {}
    if edit.get("surface_lock"):
        import chin_fit
        if not lock or target!="head":
            raise SheetIssue("局部返修缺少头部几何基准")
        with Image.open(source(job,lock)) as original_lock:
            if original_lock.size!=original.size:
                raise SheetIssue("基准画幅不匹配")
            contour=chin_fit.surface_only(base,out,windows,edit,original_lock.convert("RGB"))
        displacement=dict(zip(VIEWS,contour["peak"]))
    elif lock or edit.get("chin_anchor"):
        import chin_fit
        anchor=None
        if lock:
            with Image.open(source(job,lock)) as original_lock:
                if original_lock.size!=original.size:
                    raise SheetIssue("基准画幅不匹配")
                anchor=chin_fit.measure(original_lock.convert("RGB"),target)
        contour=chin_fit.constrain(base,out,windows,edit,target,anchor=anchor)
        displacement=dict(zip(VIEWS,contour["peak"]))
    else:
        displacement=sculpt(out,windows,old,cmd)
    changed=np.any(out!=base,axis=2)
    if np.any(changed & (strength==0)):
        raise SheetIssue("保护区像素发生变化")
    if not np.any(changed):
        raise SheetIssue("目标区域没有可见改动")
    counts = {}
    for i,name,(a,b,c,d),weight in windows:
        count=int((changed[b:d,a:c] & (weight>.5)).sum())
        counts.setdefault(name,{}).setdefault(VIEWS[i],0)
        counts[name][VIEWS[i]] += count
    for name,views in counts.items():
        if not any(views.values()):
            raise SheetIssue(f"{name}核心区域未落实修改")
    try:
        drawing_plan.verify(edit,counts,contour)
    except ValueError as exc:
        raise SheetIssue(str(exc)) from exc
    if edit.get("frozen"):
        for _,name,(a,b,c,d),w in masks(original.size,old,edit["frozen"],target):
            if np.any(changed[b:d,a:c] & (w>0)):
                raise SheetIssue(name+"冻结区像素变化")
    for site in edit.get("review_sites",[]):
        x,y,r,t=site["box"]
        if not changed[y:t,x:r].any():
            raise SheetIssue("复核定位范围没有实际修改 · "+site["id"])
    if (edit.get("lid_hold") or edit.get("ear_hold") or edit.get("medial_hold")) and np.any(changed & drawing_plan.held_pixels(edit,original.size,old)):
        raise SheetIssue("暂缓部位的保护区发生变化")
    if any(q.get("runs") for q in edit.get("site_checks",[])):
        import chin_fit
        ref=edit.get("surface_lock",{}).get("frame") or chin_fit.measure(original,target)
        pin=chin_fit.protection(base,ref,edit)
        if sheet_landmarks.coverage(edit["landmarks"],windows,pin)!=edit["site_checks"]:
            raise SheetIssue("实际睑缘采样位置与生成前核验不一致")
    site_result=sheet_landmarks.evidence(edit,base,out)
    final_gray=None
    for point in edit.get("landmarks",[]):
        model=point.get("orbit",{})
        if model.get("canthus_fit") or model.get("retained_canthus"):
            import canthus_fit,clay_relief
            if final_gray is None:
                final_gray=clay_relief._gray(out)
            contour.setdefault("canthi",[]).append(canthus_fit.verify(final_gray,point))
        if move:=point.get("orbit",{}).get("landing"):
            import orbit_patch,clay_relief
            if final_gray is None:
                final_gray=clay_relief._gray(out)
            measured=orbit_patch.check_landing(final_gray,point)
            contour.setdefault("landings",[]).append(
                dict(view=point["view"],side=point["side"],reference=point["orbit"]["landing_ref"],
                     measured=measured,before=move["before"]))
            if "inset_px" in move:
                contour["landings"][-1]["inset_px"]=move["inset_px"]
        if point.get("orbit",{}).get("rim_light_version")==1:
            import orbit_patch
            light=[orbit_patch.rim_light(img,point) for img in (base,out)]
            if light[1]>light[0]+6:
                raise SheetIssue(point["view"]+"外眦亮边超过皮肤实测范围")
            contour.setdefault("rim_light",[]).append(dict(view=point["view"],side=point["side"],levels=light))
    if job.get("corner_join")==1 and job.get("i")==0 and target=="head":
        import canthus_fit
        canthus_fit.carry(job,edit,base,out,contour)
    if edit.get("medial_preview"):
        checks=[medial_lid.verify(base,out,q,old[VIEWS.index(q["view"])])
                for q in edit["landmarks"] if q.get("medial")]
        if checks!=edit["medial_preview"]:
            raise SheetIssue("内眦实际重建与预检有差异")
        contour["medial"]=checks
    if edit.get("subnasal_lock"):
        import cranial_fit
        import facial_planes
        evidence={}
        cranial_fit.measure(Image.fromarray(out),"head",evidence=evidence)
        if not evidence.get("lower"):
            raise SheetIssue("返修后不能确认鼻底高度 · "+evidence.get("missing_lower",""))
        contour["subnasal"]=facial_planes.check_lower(edit,evidence["lower"])
    if pair:=edit.get("aperture_lock"):
        import clay_study
        import chin_fit
        picture=Image.fromarray(out)
        measure=chin_fit.measure(picture,"head")
        contour["opening"]=clay_study.check_opening(pair,clay_study.aperture(picture,measure),measure["head"])
        if reference:=edit.get("arch_reference"):
            import orbit_patch
            contour["arch_samples"]=orbit_patch.verify_arch(base,out,edit)
            if contour["opening"]["after"]!=reference["expected"]:
                raise SheetIssue("联合修复未保持独立弧顶实测开度")
        if ((edit.get("medial_preview") and edit["lid_plan"]["arch_views"])
                or edit.get("arch_floor") is not None):
            if not pair["opening"]<=contour["opening"]["after"]<pair["measured"]:
                raise SheetIssue("上睑中央开度未向实测目标收敛")
    stream=BytesIO()
    Image.fromarray(out).save(stream,format="PNG")
    data=stream.getvalue()
    extra={}
    if components is not None:
        import shape_contribution
        fixed=edit["surface_lock"]["frame"] if edit.get("surface_lock") else chin_fit.measure(original,target)
        extra["effects"]=shape_contribution.record(job,edit,base,out,components,windows,
            sha256(data).hexdigest(),fixed,None if edit.get("surface_lock") else anchor)
    return data,dict(**edit, **extra, output=sha256(data).hexdigest(), donor=sha256(raw).hexdigest(),
                     changed=int(changed.sum()),outside=0,site_result=site_result,windows=evidence,coverage=counts,displacement=displacement,contour=contour)


def claim_views(issue,region=None,target="head",*,upper=False):
    if region is not None:
        return {v for q in attribution(issue,target,upper=upper) if region in q["owners"] for v in q["views"]}
    views={view for view in VIEWS if view in issue}
    return set(VIEWS) if not views or "三视" in issue or "各视" in issue else views


def reported_views(row, region, target,*,upper=False):
    issues=(row.get("blind") or {}).get("surface_issues", [])
    return {v for msg in issues for v in claim_views(msg,region,target,upper=upper)} or set(VIEWS)


def _prior_sites(issues,target,transfers,*,upper=False):
    sites=set()
    for msg in issues:
        for finding in attribution(msg,target,upper=upper):
            for name in finding["owners"]:
                for view in finding["views"]:
                    owners={r["owner"] for key,r in transfers.items() if key[:3]==(msg,view,name)}
                    sites.update((owner,view) for owner in owners or {name})
    return sites|{(r["owner"],r["view"]) for r in transfers.values()}


def compare(job, previous, event):
    """Check a newly reported defect against actual registered pixels, never drop a veto."""
    target=job["target"]
    prev=(previous.get("blind") or {}).get("surface_issues",[])
    current=(event.get("blind") or {}).get("surface_issues",[])
    upper=job.get("finding_scope")==2
    prior={k for k,_ in _prior_sites(prev,target,{},upper=upper)}
    now={k for k,_ in _prior_sites(current,target,{},upper=upper)}
    if not (prior or now) or (previous.get("fatal") and not local_veto(job,previous)):
        return []
    def read(row):
        with Image.open(source(job,dict(file=row["file"],sha256=row["hash"]))) as im:
            return im.convert("RGB")
    a,b=read(previous),read(event)
    old=frames(a,target)
    anchored=((not event.get("local_edit",{}).get("whole") or event.get("local_edit",{}).get("geometry_lock")) and event.get("local_edit",{}).get("sha256")==previous["hash"] and a.size==b.size)
    new=old if anchored else frames(b,target)
    left=np.asarray(a)
    records=[]
    pct = (previous.get("measure") or {}).get("head_pct") or 13.8
    edit=event.get("local_edit",{})
    actual=effects=None
    if anchored and edit.get("operations") and edit.get("output")==event["hash"]:
        import shape_contribution
        effects=shape_contribution.load(job,edit,a.size)
        actual=drawing_plan.windows(edit,masks(a.size,old,edit["zones"],target,pct/100))
        actual=sheet_landmarks.support(actual,edit.get("landmarks",[]),a.size)
        actual=drawing_plan.exclude_frozen(edit,actual,a.size,old)
        logged=[(z["view"],z["zone"],list(z["box"])) for z in edit["windows"]]
        if logged!=[(VIEWS[k],z,list(box)) for k,z,box,_ in actual]:
            raise SheetIssue("无法还原各视角实际修改范围")
    import region_evidence
    transfers=region_evidence.inherit(job,previous,edit,actual,effects,left,np.asarray(b))
    sites=_prior_sites(prev,target,transfers,upper=upper)
    prior={name for name,view in sites}
    areas=[m for name in sorted(prior|now) for m in review_masks(a.size,old,name,target,pct/100)]
    if anchored:
        points=[p for p in edit.get("landmarks",[]) if p["part"] in prior|now]
        areas=sheet_landmarks.support(areas,points,a.size,execution=False)
    for i,name,box,weight in areas:
        x,y,r,t=box
        cx,top,h=old[i]
        u,v,H=new[i]
        k=H/h
        patch=b.crop(box) if anchored else b.transform((r-x,t-y),Image.Transform.AFFINE,
                (k,0,u+(x-cx)*k,0,k,v+(y-top)*k),Image.Resampling.BICUBIC)
        pixels=np.max(abs(np.asarray(patch,dtype=int)-left[y:t,x:r]),axis=2)
        delta=pixels[weight>0]
        proof={}
        if actual is not None:
            owned=region_evidence._union(actual,VIEWS[i],name,box)
            if effects is not None:
                owned &= shape_contribution.supported(effects,name,box)
            proof["owned_changed"]=int(np.count_nonzero((pixels>=2)&(weight>0)&owned))
        status="持续报告" if name in prior and name in now else "本轮未再报告" if name in prior else "本轮首次报告"
        def fingerprint(pixels):
            return sha256(np.ascontiguousarray(pixels[weight>0]).tobytes()).hexdigest()
        was=(name,VIEWS[i]) in sites
        inherited=[row for row in transfers.values() if (row["owner"],row["view"])==(name,VIEWS[i])]
        if inherited:
            proof["inherited"]=inherited
        here=name in now and VIEWS[i] in reported_views(event,name,target,upper=upper)
        view_report=("持续报告" if was and here else "本轮未再报告" if was else
                     "本轮首次报告" if here else "未涉及")
        records.append(dict(view=VIEWS[i],region=name,report=status,view_report=view_report,
                            box=[x,y,r,t],before=fingerprint(left[y:t,x:r]),after=fingerprint(np.asarray(patch)),
                            changed=int(np.count_nonzero(delta)),pixels=int(delta.size),
                            mean=round(float(delta.mean()),3),**proof))
    return records
