"""EVA — RetargetMap VRM↔MJCF (Этап 2, docs § 3.5).

Сопоставление визуального VRM-скелета (desktop-avatar/web/models/avatar_a.vrm,
VRM 0.x, VRoid) с физическим MJCF-телом (body/humanoid.xml).

Две системы координат:
  VRM : Y — вверх, правая сторона персонажа = +X, персонаж смотрит в -Z
        (все ноды в покое имеют единичный поворот: локальные оси = мировые).
  MJCF: X — вперёд, Y — влево, Z — вверх (правосторонняя).

Жёсткое преобразование кадров VRM -> MJCF (правильное, det=+1):
  X_vrm -> -Y_mjcf,  Y_vrm -> +Z_mjcf,  Z_vrm -> -X_mjcf.

Каждая запись RETARGET_MAP: шарнир MJCF -> кость VRM + ось вращения в
локальном фрейме кости VRM + знак + масштаб. Оси выводятся численно
(derive_axis): поворот кости VRM и поворот шарнира MJCF на +theta должны
дать одинаковое ВРАЩЕНИЕ конечности-индикатора после преобразования кадров
(сравнение векторов поворота rotvec) — это не зависит от пропорций тел.

Конвертеры:
  vrm_pose_to_targets(pose)  — поза VRM {кость: {ось: угол}} -> 65 целей MJCF
  targets_to_vrm_pose(t)     — 65 целей -> повороты костей VRM
Обе карты взаимно обратны на пересечении отображённых осей; записи с
accuracy="none" (forearm_rot) в VRM-карту не отображаются.
"""
from __future__ import annotations

import json
import struct

import numpy as np

# ---------------------------------------------------------------------------
# Преобразование кадров VRM -> MJCF
# ---------------------------------------------------------------------------
# Столбцы: образы базисных осей VRM в системе MJCF.
FRAME_VRM_TO_MJCF = np.array([
    [0.0, 0.0, -1.0],
    [-1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
])


def vrm_vec_to_mjcf(v):
    return FRAME_VRM_TO_MJCF @ np.asarray(v, dtype=float)


# ---------------------------------------------------------------------------
# Математика поворотов
# ---------------------------------------------------------------------------
def _quat_about(axis, angle):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    s = np.sin(angle / 2)
    return np.array([a[0] * s, a[1] * s, a[2] * s, np.cos(angle / 2)])  # x,y,z,w


def _mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def _rot(q, v):
    x, y, z, w = q
    v = np.asarray(v, dtype=float)
    t = 2.0 * np.cross(np.array([x, y, z]), v)
    return v + w * t + 2.0 * np.cross(np.array([x, y, z]), np.cross(np.array([x, y, z]), v))


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotvec(R):
    """Вектор поворота (ось*угол) из матрицы поворота."""
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    ang = np.arccos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if abs(np.sin(ang)) < 1e-9:  # угол ~ pi: ось из диагонали
        d = np.array([R[0, 0], R[1, 1], R[2, 2]])
        i = int(np.argmax(d))
        axis = np.zeros(3)
        axis[i] = np.sign(d[i])
        j, k = (i + 1) % 3, (i + 2) % 3
        axis[j] = R[i, j] / max(np.sqrt(max(1 - d[i], 0)), 1e-9) * np.sign(R[i, j] or 1)
        return ang * axis / max(np.linalg.norm(axis), 1e-9)
    return (ang / (2.0 * np.sin(ang))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rotvec_angle_deg(rv1, rv2):
    n1, n2 = np.linalg.norm(rv1), np.linalg.norm(rv2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 90.0
    cos = float(np.dot(rv1, rv2) / (n1 * n2))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


# ---------------------------------------------------------------------------
# Скелет VRM: покои нод (все повороты в покое единичны)
# ---------------------------------------------------------------------------
VRM_PARENTS = {
    "spine": "hips", "chest": "spine", "upperChest": "chest",
    "neck": "upperChest", "head": "neck",
    "leftShoulder": "upperChest", "rightShoulder": "upperChest",
    "leftUpperArm": "leftShoulder", "rightUpperArm": "rightShoulder",
    "leftLowerArm": "leftUpperArm", "rightLowerArm": "rightUpperArm",
    "leftHand": "leftLowerArm", "rightHand": "rightLowerArm",
    "leftUpperLeg": "hips", "rightUpperLeg": "hips",
    "leftLowerLeg": "leftUpperLeg", "rightLowerLeg": "rightUpperLeg",
    "leftFoot": "leftLowerLeg", "rightFoot": "rightLowerLeg",
    "leftToes": "leftFoot", "rightToes": "rightFoot",
}
# пальцевые цепи VRM 0.x (Proximal/Intermediate/Distal на каждый палец)
for _side in ("left", "right"):
    for _f in ("Thumb", "Index", "Middle", "Ring", "Little"):
        VRM_PARENTS[f"{_side}{_f}Proximal"] = f"{_side}Hand"
        VRM_PARENTS[f"{_side}{_f}Intermediate"] = f"{_side}{_f}Proximal"
        VRM_PARENTS[f"{_side}{_f}Distal"] = f"{_side}{_f}Intermediate"


def load_vrm_rest_positions(vrm_path: str) -> dict:
    """Имена человеческих костей -> мировые позиции нод в покое (VRM-мир)."""
    with open(vrm_path, "rb") as f:
        data = f.read()
    length = struct.unpack("<I", data[8:12])[0]
    off = 12
    chunk = None
    while off < length:
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        if ctype == 0x4E4F534A:
            chunk = data[off + 8:off + 8 + clen]
        off += 8 + clen
    g = json.loads(chunk.decode("utf-8"))
    nodes = g["nodes"]
    human = g["extensions"]["VRM"]["humanoid"]["humanBones"]
    bone_node = {b["bone"]: b["node"] for b in human}

    world = {}

    def walk(i, parent_pos):
        n = nodes[i]
        t = n.get("translation", [0.0, 0.0, 0.0])
        pos = np.array(parent_pos, dtype=float) + np.array(t, dtype=float)
        world[i] = pos
        for c in n.get("children", []) or []:
            walk(c, pos)

    for root in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(root, [0.0, 0.0, 0.0])

    return {bone: world[node] for bone, node in bone_node.items()}


def vrm_children() -> dict:
    children: dict = {}
    for c, p in VRM_PARENTS.items():
        children.setdefault(p, []).append(c)
    return children


def vrm_fk(rest: dict, rotations: dict, ee_nodes: list) -> dict:
    """(позиция, кватернион) нод VRM при поворотах rotations {кость: quat}.

    Поворот кости вращает её потомков вокруг начала кости; локальные оси
    кости в покое совпадают с мировыми, повороты задаются в этих осях.
    """
    pos = {b: np.array(p, dtype=float) for b, p in rest.items()}
    rot = {b: np.array([0.0, 0.0, 0.0, 1.0]) for b in rest}
    children = vrm_children()
    order: list = []
    seen = set()

    def visit(b):
        if b in seen:
            return
        seen.add(b)
        for c in children.get(b, []):
            visit(c)
        order.append(b)

    for b in rest:
        visit(b)
    for b in order:
        if b in rotations:
            q = rotations[b]
            pivot = pos[b]
            rot[b] = _mul(q, rot[b])
            stack = list(children.get(b, []))
            while stack:
                c = stack.pop()
                pos[c] = pivot + _rot(q, pos[c] - pivot)
                rot[c] = _mul(q, rot[c])
                stack.extend(children.get(c, []))
    return {n: (pos[n], rot[n]) for n in ee_nodes if n in pos}


# ---------------------------------------------------------------------------
# Карта ретаргетинга (axis выводится численно; см. tests/test_retarget_map.py)
# ---------------------------------------------------------------------------
_FINGERS_EE = ("index", "middle", "ring", "little")
_FING_VRM = {"index": "Index", "middle": "Middle", "ring": "Ring",
             "little": "Little"}

RETARGET_MAP: dict[str, dict] = {
    # Оси выведены численно (derive_axis, ошибка <= 2° по вращению
    # индикатора) и зафиксированы здесь как версия карты (Этап 2.5).
    # accuracy: exact — совпадение вращения <= 2°; approximate — монотонное
    # приближение без точного соответствия; none — источника в VRM нет.
    "spine":           {"vrm": "spine",          "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "spine_lat":       {"vrm": "spine",          "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "spine_twist":     {"vrm": "spine",          "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "chest":           {"vrm": "chest",          "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "chest_lat":       {"vrm": "chest",          "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "chest_twist":     {"vrm": "chest",          "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "neck":            {"vrm": "neck",           "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "neck_lat":        {"vrm": "neck",           "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "neck_yaw":        {"vrm": "neck",           "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_flex_r":      {"vrm": "rightUpperLeg",  "axis": (1, 0, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_abd_r":       {"vrm": "rightUpperLeg",  "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_rot_r":       {"vrm": "rightUpperLeg",  "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "knee_r":          {"vrm": "rightLowerLeg",  "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "ankle_r":         {"vrm": "rightFoot",      "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "toe_r":           {"vrm": "rightToes",      "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_flex_l":      {"vrm": "leftUpperLeg",   "axis": (1, 0, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_abd_l":       {"vrm": "leftUpperLeg",   "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "hip_rot_l":       {"vrm": "leftUpperLeg",   "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "knee_l":          {"vrm": "leftLowerLeg",   "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "ankle_l":         {"vrm": "leftFoot",       "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "toe_l":           {"vrm": "leftToes",       "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_flex_r": {"vrm": "rightUpperArm",  "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_abd_r":  {"vrm": "rightUpperArm",  "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_rot_r":  {"vrm": "rightUpperArm",  "axis": (1, 0, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "elbow_r":         {"vrm": "rightLowerArm",  "axis": (0, 0, 1),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    # пронация/супинация: в VRM 0.x отдельной кости нет — без источника
    "forearm_rot_r":   {"vrm": None,             "axis": None, "sign": 1, "scale": 1.0, "accuracy": "none"},
    "forearm_rot_l":   {"vrm": None,             "axis": None, "sign": 1, "scale": 1.0, "accuracy": "none"},
    "wrist_flex_r":    {"vrm": "rightHand",      "axis": (0, 0, 1),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "wrist_dev_r":     {"vrm": "rightHand",      "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_flex_l": {"vrm": "leftUpperArm",   "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_abd_l":  {"vrm": "leftUpperArm",   "axis": (0, 0, 1),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "shoulder_rot_l":  {"vrm": "leftUpperArm",   "axis": (-1, 0, 0),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "elbow_l":         {"vrm": "leftLowerArm",   "axis": (0, 0, 1),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "wrist_flex_l":    {"vrm": "leftHand",       "axis": (0, 0, -1),  "sign": 1, "scale": 1.0, "accuracy": "exact"},
    "wrist_dev_l":     {"vrm": "leftHand",       "axis": (0, 1, 0),   "sign": 1, "scale": 1.0, "accuracy": "exact"},
}
# пальцевые цепи: оси выведены численно; большой палец mcp/ip — approximate
# (кость VRM не совпадает по оси с фреймом MJCF: ошибка 30°/40.7°/10.7°).
_FINGER_AX = {"r": {"mcp_flex": (0, 0, 1), "mcp_abd": (0, 1, 0),
                    "pip_flex": (0, 0, 1)},
              "l": {"mcp_flex": (0, 0, -1), "mcp_abd": (0, 1, 0),
                    "pip_flex": (0, 0, -1)}}
for _side in ("r", "l"):
    _sc = "right" if _side == "r" else "left"
    for _f in _FINGERS_EE:
        _F = _FING_VRM[_f]
        _a = _FINGER_AX[_side]
        RETARGET_MAP[f"{_f}_mcp_flex_{_side}"] = {
            "vrm": f"{_sc}{_F}Proximal", "axis": _a["mcp_flex"],
            "sign": 1, "scale": 1.0, "accuracy": "exact"}
        RETARGET_MAP[f"{_f}_mcp_abd_{_side}"] = {
            "vrm": f"{_sc}{_F}Proximal", "axis": _a["mcp_abd"],
            "sign": 1, "scale": 1.0, "accuracy": "exact"}
        RETARGET_MAP[f"{_f}_pip_flex_{_side}"] = {
            "vrm": f"{_sc}{_F}Intermediate", "axis": _a["pip_flex"],
            "sign": 1, "scale": 1.0, "accuracy": "exact"}
    RETARGET_MAP[f"thumb_cmc_{_side}"] = {
        "vrm": f"{_sc}ThumbProximal", "axis": (0, -1, 0),
        "sign": 1, "scale": 1.0, "accuracy": "approximate"}
    RETARGET_MAP[f"thumb_mcp_{_side}"] = {
        "vrm": f"{_sc}ThumbIntermediate",
        "axis": (0, 0, 1) if _side == "r" else (0, 0, -1),
        "sign": 1, "scale": 1.0, "accuracy": "approximate"}
    RETARGET_MAP[f"thumb_ip_{_side}"] = {
        "vrm": f"{_sc}ThumbDistal",
        "axis": (0, 0, 1) if _side == "r" else (1, 0, 0),
        "sign": 1, "scale": 1.0, "accuracy": "approximate"}

# Индикаторы для вывода/проверки: конечность VRM и тело MJCF.
_EE_VRM_NODE = {
    "head": "head", "hand_r": "rightHand", "hand_l": "leftHand",
    "foot_r": "rightFoot", "foot_l": "leftFoot",
    "toe_r": "rightToes", "toe_l": "leftToes",
}
_EE_MJCF_BODY = {
    # голова в MJCF — это geom тела "neck" (отдельного тела head нет);
    # для индикаторов spine/chest/neck используется вращение тела neck.
    "head": "neck", "hand_r": "hand_r", "hand_l": "hand_l",
    "foot_r": "foot_r", "foot_l": "foot_l",
    "toe_r": "toe_r", "toe_l": "toe_l",
}
# фаланговые индикаторы (Этап 2.5): EE-ключ -> (нода VRM, тело MJCF)
for _side in ("r", "l"):
    _sc = "right" if _side == "r" else "left"
    for _f in _FINGERS_EE:
        _EE_VRM_NODE[f"{_f}_dist_{_side}"] = f"{_sc}{_FING_VRM[_f]}Distal"
        _EE_MJCF_BODY[f"{_f}_dist_{_side}"] = f"{_f}_dist_{_side}"
    _EE_VRM_NODE[f"thumb_dist_{_side}"] = f"{_sc}ThumbDistal"
    _EE_MJCF_BODY[f"thumb_dist_{_side}"] = f"thumb_dist_{_side}"
_JOINT_EE = {
    "spine": "head", "chest": "head", "neck": "head",
    "spine_lat": "head", "spine_twist": "head",
    "chest_lat": "head", "chest_twist": "head",
    "neck_lat": "head", "neck_yaw": "head",
    "hip_flex_r": "foot_r", "hip_abd_r": "foot_r", "hip_rot_r": "foot_r",
    "knee_r": "foot_r", "ankle_r": "foot_r", "toe_r": "toe_r",
    "hip_flex_l": "foot_l", "hip_abd_l": "foot_l", "hip_rot_l": "foot_l",
    "knee_l": "foot_l", "ankle_l": "foot_l", "toe_l": "toe_l",
    "shoulder_flex_r": "hand_r", "shoulder_abd_r": "hand_r", "elbow_r": "hand_r",
    "shoulder_rot_r": "hand_r", "forearm_rot_r": "hand_r",
    "wrist_flex_r": "hand_r", "wrist_dev_r": "hand_r",
    "shoulder_flex_l": "hand_l", "shoulder_abd_l": "hand_l", "elbow_l": "hand_l",
    "shoulder_rot_l": "hand_l", "forearm_rot_l": "hand_l",
    "wrist_flex_l": "hand_l", "wrist_dev_l": "hand_l",
}
for _side in ("r", "l"):
    for _f in _FINGERS_EE:
        _JOINT_EE[f"{_f}_mcp_flex_{_side}"] = f"{_f}_dist_{_side}"
        _JOINT_EE[f"{_f}_mcp_abd_{_side}"] = f"{_f}_dist_{_side}"
        _JOINT_EE[f"{_f}_pip_flex_{_side}"] = f"{_f}_dist_{_side}"
    for _t in ("thumb_cmc", "thumb_mcp", "thumb_ip"):
        _JOINT_EE[f"{_t}_{_side}"] = f"thumb_dist_{_side}"


# ---------------------------------------------------------------------------
# FK MJCF: углы задаются в qpos (статическая FK), таз в покое
# ---------------------------------------------------------------------------
def mjcf_fk_ee(env, targets, ee_bodies) -> dict:
    """{(тело): (xpos, xmat)} при заданных углах суставов."""
    import mujoco
    from sim.env import JOINT_NAMES
    env.reset(stand=True)
    for i, jname in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        env.data.qpos[env.model.jnt_qposadr[jid]] = float(targets[i])
    mujoco.mj_forward(env.model, env.data)
    return {n: (env.data.xpos[mujoco.mj_name2id(env.model,
            mujoco.mjtObj.mjOBJ_BODY, n)].copy(),
            env.data.xmat[mujoco.mj_name2id(env.model,
            mujoco.mjtObj.mjOBJ_BODY, n)].reshape(3, 3).copy())
            for n in ee_bodies}


# ---------------------------------------------------------------------------
# Численный вывод оси для одного шарнира
# ---------------------------------------------------------------------------
CANDIDATE_AXES = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]


def derive_axis(env, rest_vrm, joint: str, theta: float = 0.5) -> dict:
    """Подбор оси (в локальном фрейме VRM-кости) по совпадению вращения."""
    from sim.env import JOINT_NAMES
    entry = RETARGET_MAP[joint]
    vrm_bone = entry["vrm"]
    if vrm_bone is None:
        return {"axis": None, "sign": 1, "err_deg": 90.0}
    ee = _JOINT_EE[joint]
    ee_vrm = _EE_VRM_NODE[ee]
    ee_mjcf = _EE_MJCF_BODY[ee]

    t0 = np.zeros(len(JOINT_NAMES))
    t1 = t0.copy()
    t1[JOINT_NAMES.index(joint)] = theta
    m0 = mjcf_fk_ee(env, t0, [ee_mjcf])[ee_mjcf]
    m1 = mjcf_fk_ee(env, t1, [ee_mjcf])[ee_mjcf]
    rv_m = rotvec(m1[1] @ m0[1].T)

    best = None
    for ax in CANDIDATE_AXES:
        res = vrm_fk(rest_vrm, {vrm_bone: _quat_about(ax, theta)}, [ee_vrm])
        if ee_vrm not in res:
            continue
        rv_v = rotvec(quat_to_mat(res[ee_vrm][1]))
        rv_mapped = vrm_vec_to_mjcf(rv_v)
        ang = rotvec_angle_deg(rv_m, rv_mapped)
        if best is None or ang < best[0]:
            best = (ang, ax)
    if best is None:
        return {"axis": None, "sign": 1, "err_deg": 90.0}
    ang, ax = best
    return {"axis": ax, "sign": 1, "err_deg": ang}


# ---------------------------------------------------------------------------
# Конвертеры поз
# ---------------------------------------------------------------------------
def vrm_pose_to_targets(pose: dict, joint_names=None) -> np.ndarray:
    """Поза VRM {кость: {ось(кортеж из 3): угол_рад}} -> 19 целей MJCF."""
    from sim.env import JOINT_NAMES
    names = joint_names or JOINT_NAMES
    targets = np.zeros(len(names))
    for bone, axes in pose.items():
        for axis, angle in axes.items():
            for joint, entry in RETARGET_MAP.items():
                if entry["vrm"] != bone or entry["axis"] is None:
                    continue
                ea = np.array(entry["axis"], dtype=float)
                ea = ea / np.linalg.norm(ea)
                aa = np.array(axis, dtype=float)
                aa = aa / np.linalg.norm(aa)
                if abs(float(np.dot(ea, aa))) > 0.99:
                    targets[names.index(joint)] = entry["sign"] * entry["scale"] * angle
    return targets


def targets_to_vrm_pose(targets, joint_names=None) -> dict:
    """19 целей MJCF -> повороты костей VRM {кость: quat(x,y,z,w)}."""
    from sim.env import JOINT_NAMES
    names = joint_names or JOINT_NAMES
    per_bone: dict = {}
    for i, joint in enumerate(names):
        if joint not in RETARGET_MAP:
            continue
        entry = RETARGET_MAP[joint]
        if entry["axis"] is None:
            continue
        ang = entry["sign"] * entry["scale"] * float(targets[i])
        if abs(ang) < 1e-9:
            continue
        per_bone.setdefault(entry["vrm"], []).append(
            _quat_about(entry["axis"], ang))
    out = {}
    for bone, qs in per_bone.items():
        q = qs[0]
        for q2 in qs[1:]:
            q = _mul(q, q2)
        out[bone] = q
    return out