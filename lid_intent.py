"""Resolve one synchronized eyelid operation before locating or drawing it."""
import re

VIEWS=("正面","斜侧","正侧")
RETRACT="回收悬挑"
JOIN="重建收口"
SURFACE="局部曲面"
MEDIAL="内眦收口"
OVERHANG=r"悬挑|悬尖|悬空|尖片|(?:越过|超出)[^。，、；\n]{0,10}(?:交会|交汇|交接)点?|外伸薄片|悬片"


def overhang_claim(text):
    """Do not turn a negative comparison or a shape lock into a new finding."""
    for clause in re.split(r"[，。；,;\n]",text):
        if (re.search(OVERHANG,clause)
                and not re.search(r"未见|未再|没有|不再|未超出|未越过|不得|不能|禁止|无明显|已消失|已消退|无悬挑|无尖片",clause)):
            return True
    return False
SITE=r"外眦|外眼角|眼尾|眼角|交会|交汇|交界|收口|接合点|汇合点"
FLAW=r"悬挑|悬尖|悬片|悬空|尖片|薄片|外伸|尖折|尖刺|尖角|残尖|长尖|突出段|越过|超出"
REMOVE=r"收回|回收|回卷|缩回|缩短|收短|收至|收拢至|回接至|回接到|收接至|收接到|融回|接回|并回|消解|修除|撤去|修整|修正|修复|消除|去除|削除|消退|削减|减弱|消减|化解|抹去|去掉|压回|收束|消掉"
NEG=r"保留|保持|维持|锁定|固定|不动|不改|不要|禁止|不得|不再|不可|无需|避免|不许|不应|不能|不做|不予|拒绝|不(?=收|回|消|缩|修|重建|去除)"
ARCH=r"(?:上睑|上眼睑|眼裂)(?:的)?(?:中段|中部|中央|弧顶|中间)"
ARCH_LOCK=ARCH+r"|(?:整条|整个)上睑|眼裂高度|眼裂开度|眼裂轮廓|上睑弧度"
FLATTEN=r"压低|轻压|微压|下移|降低|减缓|放缓|舒平|减小|削弱|减弱|压平|收窄"
FLOOR=re.compile(r"正面眼裂开度(?:占头高(?:比例)?)?不得低于(0\.\d{2,6})")
CORNER_LOCK=re.compile(r"外眦收口不得改变眼裂开度(?:及中央弧顶)?")


class Conflict(ValueError):
    """A known target needs an independent direction reading on the same evidence."""


def validate(op):
    """Malformed fields or expanded cameras are not recoverable language conflicts."""
    value=op.get("lid")
    if "lid" not in op:
        return
    if (op.get("part")!="眼睑" or op.get("op")!="曲面" or not isinstance(value,dict)
            or set(value)!={"corner","arch_views"} or value["corner"] not in (RETRACT,JOIN,SURFACE,MEDIAL)):
        raise ValueError("眼睑结构化动作无效")
    views=value["arch_views"]
    if (not isinstance(views,list) or any(v not in VIEWS or v not in op["views"] for v in views)
            or len(set(views))!=len(views)):
        raise ValueError("拱度操作超出眼睑授权视角")


def _clauses(text,view):
    scope=()
    for clause in re.split(r"[，。；,;\n]|(?:并且|同时|但|并)(?=(?:"+NEG+"|"+REMOVE+"|重建|延长))",text):
        cameras=[v for v in VIEWS if v in clause]
        if "三视" in clause or "各视角" in clause:
            scope=()
        elif cameras:
            scope=cameras
        if not view or not scope or view in scope:
            yield clause


def arch_limits(locks,view):
    """Separate a scoped prohibition, a measured lower bound and a corner-only lock."""
    bounds=[]
    separate=False
    for line in locks:
        for c in re.split(r"[，。；,;\n]",line):
            c=c.strip()
            if not re.search(ARCH_LOCK,c):
                continue
            if CORNER_LOCK.fullmatch(c):
                separate=True
                continue
            if match:=FLOOR.fullmatch(c):
                if view=="正面":
                    bounds.append(float(match[1]))
                continue
            # Only an explicit camera subject restricts a lock to that view.
            # An ambiguous lock still blocks all cameras.
            cameras=re.match(r"^(?:仅)?(?:正面|斜侧|正侧)(?:[、与和及]*(?:正面|斜侧|正侧))*",c)
            if (cameras and view and view not in cameras[0]
                    and not re.search("三视|各视|所有|全部|"+view,c)):
                continue
            return True,bounds,separate
    return False,bounds,separate


def central_request(text,locks,view=None):
    if arch_limits(locks,view)[0]:
        return False
    return any(not re.search(NEG+r"|不(?:予|做|进行|再)?(?:微压|轻压|压低|下移|降低|减小|压平|收窄|放缓|减缓|舒平|削弱|减弱)",c)
               and re.search(ARCH,c) and re.search(FLATTEN,c)
               for c in _clauses(text,view))


def _corner(text,view=None,declared=None):
    # A description of a defect, an unchanged hinge position or a dark seam
    # alone does not authorize removing or shortening an eyelid.
    active=[]
    blocked=False
    for c in _clauses(text,view):
        if re.search(NEG,c) or re.search("不变|原样",c):
            if (re.search(FLAW,c) or re.search(r"收回|回收|回卷|重建.{0,6}收口|缩短.{0,5}(?:上睑末端|外伸段)",c)):
                blocked=True
            continue
        if re.search(r"延长|外拉|向外延伸|外移|拉长|加长|外扩",c) and not re.search(r"消除|去除|消解|收回|修正",c):
            raise Conflict("外眦外伸方向与收口保护冲突")
        active.append(c)
    action="，".join(active)
    contact=bool(re.search(SITE,action))
    join=contact and bool(re.search(r"(?:重建|重塑|重构|重做|重接|重整|塑出|形成|恢复).{0,18}(?:收口|交会|交汇|闭合|汇合|接合|衔接)|"
                                    r"(?:上[下眼]?睑|睑缘).{0,12}(?:共同收口|合拢|闭接|收尾|平滑汇合)",action))
    def removal(c):
        # A shadow under a wing is not the wing itself.
        target=re.sub(r"(?:悬挑|尖片|薄片|悬空|尖端)(?:的)?(?:下方|下侧|下缘|下面|底部)?(?:的)?(?:短|深|三角|楔形)*(?:暗缝|阴影|投影|暗带)","",c)
        return re.search(REMOVE,target) and re.search(FLAW,target)
    remove=any(removal(c) for c in active)
    direct=any(re.search(r"(?:外眦|上睑|睑缘|眼角|薄片|末端).{0,8}(?:收回|回收|回卷|缩回|收至|收拢至)|"
                         r"(?:回收|收回|缩回).{0,8}(?:外眦|上睑|眼角|薄片)",c) for c in active)
    if blocked and (remove or direct or join):
        raise Conflict("同时要求保留与回收外眦缺陷")
    if blocked:
        return SURFACE
    hook=any(re.search(REMOVE,c) and re.search(r"短钩|钩状短折|下垂小钩",c)
             and not re.search("投影|阴影|暗影|明暗|暗线",c) for c in active)
    if hook and contact and join and not re.search("超出|越过|外伸",action):
        return JOIN
    residual=re.search("残余|残留|短尖|尖折|夹缝|短折",action)
    if join and (residual or not re.search("悬挑|超出|越过|外伸",action)) and (
            remove or direct or (declared==JOIN and residual)):
        return JOIN
    return RETRACT if remove or direct else SURFACE


def requested(op):
    """Single predicate for legacy measurements and the residual-solver gate."""
    try:
        if "lid" in op:
            return op["lid"]["corner"] in (RETRACT,JOIN)
        return _corner(op.get("detail",""))!=SURFACE
    except Conflict:
        return False


def compile_action(op,locks=(),required=False):
    validate(op)
    text=op["detail"]
    views=op["views"]
    typed=op.get("lid")
    if typed and typed["corner"]==MEDIAL:
        from medial_lid import INNER,OUTER
        active=[c for c in _clauses(text,None) if not re.search(NEG,c)]
        if (not any(re.search(INNER,c) and re.search("回贴|回收|收口|接回|重建|收束|消解",c) for c in active)
                or any(re.search(OUTER+"|远眼|移动|前移|外移|内移|拉长|缩短|延长",c) for c in active)
                or any(re.search("冻结.*(?:眼睑|内眦)|(?:禁止|不改|不得|锁定)(?:调整|修改|修复)?(?:眼睑|内眦|内眼角)(?!位置|间距)",c) for c in locks)):
            raise Conflict("内眦收口缺少独立动作或触及保护项")
        arch=[v for v in views if central_request(text,[],v)]
        if set(arch)!=set(typed["arch_views"]):
            raise Conflict("内眦与中央弧顶的作用视角不一致")
        for lock in locks if arch else []:
            for clause in re.split("[。；，,]",lock):
                if (re.search(ARCH_LOCK,clause)
                        and not re.search("内眦收口不得改变|中央弧顶调整独立执行|不得低于|不得小于",clause)):
                    raise Conflict("上睑中央触及已锁定的几何参数")
        return dict(corner=MEDIAL,arch_views=arch,views=list(views),amount=op["amount"],
                    source="typed",target="原内眦交会点")
    parsed={v:_corner(text,v,typed and typed["corner"]) for v in views}
    if len(set(parsed.values()))!=1:
        raise Conflict("外眦动作未覆盖全部联动视角")
    action=next(iter(parsed.values()))
    if typed:
        chosen=typed["corner"]
        if chosen!=action:
            # A repair may both remove a wing and rebuild the contact.
            if action!=JOIN or chosen!=RETRACT:
                raise Conflict("眼睑动作与交会点修法不一致")
        action=chosen
    if required and action==SURFACE:
        raise Conflict("外眦悬挑缺少明确回收操作")
    if action!=SURFACE:
        if any(re.search(r"(?:保留|保持|锁定).{0,7}(?:短钩|钩状短折|下垂小钩)",s) for s in locks):
            raise Conflict("外眦短钩触及保护项")
        if any(re.search(r"(?:保留|保持|锁定).{0,8}(?:悬挑|尖片|薄片)|(?:禁止|不得|不再|不要|不许).{0,8}(?:回收|收回|重建收口|回卷).{0,6}(?:眼角|外眦|上睑|睑缘|尖片)|(?:冻结|锁定)(?:整个|全部)?(?:眼部|眼睑|上睑外端)(?:区域|不变|像素|[，。；、]|$)",s) for s in locks):
            raise Conflict("外眦修法触及保护项")
        for clause in _clauses(text,None):
            if not re.search(NEG,clause) and re.search(r"内眦|内眼角|鼻侧眼头|远眼|移动外眦|移动交会点|移动交汇点",clause):
                raise Conflict("外眦操作越过保护范围")
    arch=[v for v in views if central_request(text,[],v)]
    if typed and set(typed["arch_views"])!=set(arch):
        raise Conflict("上睑拱度动作与指定视角不一致")
    for view in arch:
        blocked,bounds,separate=arch_limits(locks,view)
        if (action==SURFACE or blocked or ((bounds or separate) and not typed)
                or (separate and (view!="正面" or not bounds))):
            raise Conflict("上睑中央调整缺少独立授权或触及几何锁")
    return dict(corner=action,arch_views=arch,views=list(views),amount=op["amount"],
                source="typed" if typed else "legacy",target="原外眦交会点" if action!=SURFACE else "原曲面")
