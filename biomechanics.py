"""Run OpenSim in an isolated process. Coordinates in SI, positive extension torque."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def study(trajectory):
    # Native solver logging and model state must never share the desktop JSON pipe.
    with tempfile.TemporaryDirectory() as folder:
        result = subprocess.run([sys.executable, "-EsB", str(Path(__file__).resolve())],
                                input=json.dumps(trajectory, allow_nan=False), cwd=folder,
                                capture_output=True, encoding="utf8", timeout=90)
        if result.returncode:
            raise ValueError("OpenSim 动作计算失败 " + result.stderr[-400:])
        return json.loads(result.stdout)


def coordinates(row, origin):
    r = row["rotations"]
    x, y, z = np.subtract(row["root"], origin)
    a, b, c = r["Spine"]
    values = dict(pelvis_tx=z, pelvis_ty=.94+y, pelvis_tz=-x,
                  lumbar_extension=-a, lumbar_rotation=b, lumbar_bending=-c)
    for side, sign in (("L", 1), ("R", -1)):
        h, rot, add = r["Hip"+side]
        k = r["Knee"+side][0]
        arm, _, lateral = r["Shoulder"+side]
        for key, value in dict(hip_flexion=-h, hip_adduction=-sign*add, hip_rotation=sign*rot,
                               knee_angle=k, ankle_angle=-r["Ankle"+side][0],
                               arm_flex=-arm, arm_add=-sign*lateral,
                               elbow_flex=-r["Elbow"+side][0]).items():
            values[key+"_"+side.lower()] = value
        values["knee_angle_"+side.lower()+"_beta"] = k  # Rajagopal 1:1 coupler
    return values


GROUPS = {"quads": ("recfem", "vasmed", "vaslat", "vasint"),
          "hamstrings": ("bflh", "bfsh", "semimem", "semiten"),
          "calf": ("gaslat", "gasmed")}


def recruit(actuators, state, knee, moment, flex):
    # Single joint static optimization, rigid tendon approximation. Minimize
    # squared activation at prescribed torque with bounded co-contraction.
    arms, capacity, names = [], [], []
    for name, m in actuators.items():
        arms.append(-m.computeMomentArm(state, knee))
        length = (m.getLength(state)-m.getTendonSlackLength()) / m.getOptimalFiberLength()
        capacity.append(m.getMaxIsometricForce()*np.exp(-((length-1)/.55)**2))
        names.append(name)
    arms, capacity = np.array(arms), np.array(capacity)
    leverage = arms*capacity
    active = np.zeros_like(arms)
    reserve = .04*abs(moment)+2*np.sin(flex)
    for sign in (1, -1):
        target = max(0., sign*moment)+reserve
        free = sign*leverage > 0
        while free.any():
            v = sign*leverage[free]
            active[free] = target*v/(v@v)
            saturated = (active > 1) & free
            if not saturated.any():
                break
            active[saturated] = 1
            target -= sign*sum(leverage[saturated])
            free[saturated] = False
    forces = active*capacity
    residual = moment-arms@forces
    if abs(residual) > .1:
        raise ValueError(f"肌力不足以支撑关节力矩 {residual:.2f} Nm")
    out = dict(moment=moment, residualNm=residual, forces=dict(zip(names, forces)))
    for group, members in GROUPS.items():
        ids = [names.index(n) for n in members]
        out[group] = dict(active=active[ids].mean(), force=forces[ids].sum())
    return out


def fit_model(osim, model, state, profile):
    """Fit body frames and inertia, then remeasure the assembled skeleton."""
    bodies = model.getBodySet()
    pivots = {k: np.array(v) for k, v in profile["joints"].items()}

    def position(name):
        p = bodies.get(name).getPositionInGround(state)
        return np.array([p.get(i) for i in range(3)])

    def length(a, b):
        return np.linalg.norm(position(a)-position(b))

    factors = {}
    def assign(names, xyz):
        if not np.isfinite(xyz).all() or min(xyz) < .42 or max(xyz) > 1.85:
            raise ValueError("骨段比例超出可标定范围 " + names[0])
        for name in names:
            factors[name] = list(xyz)

    hips = np.linalg.norm(pivots["HipL"]-pivots["HipR"])
    pelvis = hips/length("femur_l", "femur_r")
    assign(["pelvis"], [pelvis]*3)
    shoulder = np.linalg.norm(pivots["ShoulderL"]-pivots["ShoulderR"])
    torso = (pivots["ShoulderL"][1]-pivots["HipL"][1]) / (
        position("humerus_l")[1]-position("femur_l")[1])
    assign(["torso"], [np.sqrt(torso*pelvis), torso, shoulder/length("humerus_l","humerus_r")])
    targets = {}
    for side in "LR":
        suffix = "_"+side.lower()
        def distance(a, b):
            return np.linalg.norm(pivots[a+side]-pivots[b+side])

        for segment, distal, a, b in (("femur","tibia","Hip","Knee"),
                                         ("tibia","talus","Knee","Ankle")):
            name = segment+suffix
            target = distance(a,b)
            rest = length(name,distal+suffix)
            targets[name] = (distal+suffix, target)
            # Cross section of the character against the model's equivalent
            # cylinder at nominal tissue density. Retain a prior for stylized legs.
            area = profile["areas"][name]
            ratio = area * rest * 1000 / bodies.get(name).getMass()
            width = np.sqrt(.25+.75*ratio)
            assign([name], [width, target/rest, width])
        assign(["patella"+suffix], factors["femur"+suffix])
        foot = profile["feet"][side]/.25
        assign([part+suffix for part in ("talus","calcn","toes")], [foot]*3)
        upper = distance("Shoulder","Elbow")/length("humerus"+suffix,"ulna"+suffix)
        lower = distance("Elbow","Wrist")/length("ulna"+suffix,"hand"+suffix)
        assign(["humerus"+suffix], [np.sqrt(upper),upper,np.sqrt(upper)])
        assign(["ulna"+suffix,"radius"+suffix,"hand"+suffix], [lower]*3)
    scales = osim.ScaleSet()
    for body in bodies:
        name = body.getName()
        scale = osim.Scale()
        scale.setSegmentName(name)
        scale.setScaleFactors(osim.Vec3(*factors[name]))
        scale.setApply(True)
        scales.cloneAndAppend(scale)
    original_mass = model.getTotalMass(state)
    # Redistribute mass with each segment's scaled volume, without normalizing
    # back to an arbitrary total. fit results are character estimates.
    if not model.scale(state, scales, False, -1.):
        raise ValueError("OpenSim 缩放失败")
    state = model.initSystem()
    errors = {name: 1000*(length(name,tip)-target) for name,(tip,target) in targets.items()}
    if max(map(abs,errors.values())) > 2:
        raise ValueError(f"骨长回读偏差超限 {errors}")
    return state, dict(originalKg=original_mass, scales=factors, errorsMM=errors,
                       estimatedKg=model.getTotalMass(state),
                       lengthsMM={k: 1000*t for k,(_,t) in targets.items()},
                       areas=profile["areas"], feet=profile["feet"])


def solve(frames, fps, profile):
    import opensim as osim
    osim.Logger.setLevelString("error")
    model = osim.Model(str(Path(__file__).parent/"references"/"Rajagopal2016.osim"))
    for force in model.getForceSet():
        force.set_appliesForce(False)
    state = model.initSystem()
    state, calibration = fit_model(osim, model, state, profile)
    mass = calibration["estimatedKg"]
    order = model.getCoordinateNamesInMultibodyTreeOrder()
    keys = [order.getElt(i) for i in range(order.size())]
    cs = model.getCoordinateSet()
    reference = model.getTotalMass(state)
    inverse = osim.InverseDynamicsSolver(model)
    muscles = {s: {n: model.getMuscles().get(n+"_"+s) for group in GROUPS.values()
                   for n in group} for s in "lr"}
    q, centers, levers = [], [], []
    for row in frames:
        values = coordinates(row, frames[0]["root"])
        for key, value in values.items():
            cs.get(key).setValue(state, float(value), False)
        model.realizePosition(state)
        center = model.calcMassCenterPosition(state)
        centers.append([center.get(i) for i in range(3)])
        q.append([state.getQ().get(i) for i in range(len(keys))])
        # Virtual work at an assumed plantar contact on each calcaneus.
        pair = {}
        for side in "lr":
            knee = cs.get("knee_angle_"+side)
            foot = model.getBodySet().get("calcn_"+side)
            angle = knee.getValue(state)
            points = []
            for d in (-1e-5, 1e-5):
                knee.setValue(state, angle+d, False)
                model.realizePosition(state)
                p = foot.findStationLocationInGround(state, osim.Vec3(.36*profile["feet"][side.upper()], 0., 0.))
                points.append([p.get(j) for j in range(3)])
            knee.setValue(state, angle, False)
            pair[side] = np.subtract(*points[::-1])/2e-5
        levers.append(pair)
    u = np.gradient(q, axis=0)*fps
    accel = np.gradient(u, axis=0)*fps
    reaction = mass*(np.gradient(np.gradient(centers, axis=0), axis=0)*fps**2+[0, 9.80665, 0])
    if np.min(reaction[:, 1]) < 0:
        raise ValueError("支撑脚地面反力异常")
    rows = []
    for i, row in enumerate(frames):
        state.setTime(i/fps)
        udot = osim.Vector(len(keys), 0.)
        for j in range(len(keys)):
            state.updQ().set(j, q[i][j])
            state.updU().set(j, u[i, j])
            udot.set(j, accel[i, j])
        model.realizeVelocity(state)
        torques = inverse.solve(state, udot)
        output = {}
        for side, sign in (("l", -1), ("r", 1)):
            key = "knee_angle_"+side
            k = keys.index(key)
            if abs(cs.get(key).getValue(state)-q[i][k]) > 1e-6:
                raise ValueError("OpenSim 关节映射异常")
            grf = reaction[i]*(1+sign*row["release"])*.5
            # Both generalized forces contribute to the independent knee coordinate.
            load = (torques.get(k)+torques.get(keys.index(key+"_beta")))*mass/reference
            moment = levers[i][side]@grf-load
            output[side.upper()] = dict(vertical=grf[1], **recruit(
                muscles[side], state, cs.get(key), moment, q[i][k]))
        rows.append(output)
    return dict(frames=rows, info=dict(engine="OpenSim", version=osim.GetVersion(),
                model="Rajagopal2016", mass=mass, modelMass=reference, calibration=calibration,
                actuatorsPerKnee=len(muscles["l"]), grf="estimated", frames=len(rows)))


if __name__ == "__main__":
    print(json.dumps(solve(**json.load(sys.stdin)), allow_nan=False))
