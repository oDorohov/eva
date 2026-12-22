"""EVA — параметрическое физическое тело (Этап 2.5, спецификация docs/06).

Генерирует MJCF-модель гуманоида: 65 шарнирных суставов + свободный таз
(71 DoF), 38 тел, 38 геометрий тел; упрощённая анатомическая кисть
(15 DoF на руку: запястье 2, пронация 1, пальцы 3×4 + большой 3),
суставы носка, дополнительные оси торса/шеи/плеч.

Контакты: bitmask contype/conaffinity по 20 группам сегментов (цепочные
соседние пары отключены масками); соседние фаланги одного пальца —
точечные <exclude> (10 пар). Ограничение моментов: forcerange на каждом
приводе (стартовые значения docs/06 § 5).

Система координат MJCF: x — вперёд, y — влево, z — вверх (правая).
Покой (rest): ноги прямые, руки в T-pose (в стороны вдоль ±y).

Запуск:  python -m body.params   (из каталога eva/)
Создаёт body/humanoid.xml.
"""
from __future__ import annotations

import math
import os

# ---------------------------------------------------------------------------
# Параметры по умолчанию. Линейные размеры — метры при height_m = 1.6,
# масштабируются коэффициентом s = height_m / 1.6.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "height_m": 1.60,
    "mass_kg": 50.0,
    "mass_fractions": {
        "head": 0.055,
        "pelvis": 0.115,
        "spine": 0.120,
        "chest": 0.210,
        "upperarm": 0.025,   # на каждую
        "forearm": 0.016,
        "hand": 0.006,       # на каждую (делится palm/fingers по HAND_SPLIT)
        "thigh": 0.105,      # на каждую
        "shank": 0.048,
        "foot": 0.016,       # на каждую (делится foot/toe по FOOT_SPLIT)
    },
    # распределение массы кисти: palm / все prox / все dist
    "hand_split": {"palm": 0.5, "prox": 0.3, "dist": 0.2},
    # распределение массы стопы: стопа / носок
    "foot_split": {"foot": 0.85, "toe": 0.15},
    # ограничения суставов в градусах: (мин, макс); знак «+» — оси ниже.
    "limits_deg": {
        # торс
        "spine":      (-30.0, 30.0),   # флексия/экстензия
        "spine_lat":  (-25.0, 25.0),   # боковое сгибание
        "spine_twist": (-30.0, 30.0),  # осевая ротация
        "chest":      (-30.0, 30.0),
        "chest_lat":  (-25.0, 25.0),
        "chest_twist": (-30.0, 30.0),
        "neck":       (-35.0, 45.0),
        "neck_lat":   (-40.0, 40.0),
        "neck_yaw":   (-80.0, 80.0),
        # ноги
        "hip_flex":   (-30.0, 125.0),
        "hip_abd":    (-45.0, 45.0),
        "hip_rot":    (-45.0, 45.0),
        "knee":       (0.0, 150.0),
        "ankle":      (-30.0, 50.0),
        "toe":        (-10.0, 70.0),
        # руки
        "shoulder_flex": (-60.0, 150.0),
        "shoulder_abd":  (-70.0, 100.0),
        "shoulder_rot":  (-90.0, 90.0),
        "elbow":         (0.0, 140.0),
        "forearm_rot":   (-90.0, 90.0),
        "wrist_flex":    (-70.0, 80.0),
        "wrist_dev":     (-25.0, 35.0),
        # кисть (на палец; суффиксы сторон добавляются генератором)
        "mcp_flex":  (0.0, 95.0),
        "mcp_abd":   (-25.0, 25.0),
        "pip_flex":  (0.0, 110.0),
        "thumb_cmc": (-10.0, 60.0),
        "thumb_mcp": (0.0, 90.0),
        "thumb_ip":  (0.0, 90.0),
    },
    # жёсткости PD-приводов (position actuators), Нм/рад
    "kp": {"leg": 80.0, "arm": 40.0, "torso": 60.0, "finger": 2.0, "toe": 40.0},
    "kp_damping": 2.0,          # вязкое трение крупных суставов, Нм·с/рад
    "kp_damping_finger": 0.1,   # вязкое трение пальцев, Нм·с/рад
    # стартовые ограничители моментов приводов, Нм (docs/06 § 5)
    "forcerange_nm": {
        "neck": 25.0, "spine": 60.0, "chest": 80.0,
        "shoulder": 90.0, "elbow": 100.0, "forearm_rot": 40.0,
        "wrist": 40.0, "finger": 5.0,
        "hip_flex": 180.0, "hip_abd": 120.0, "hip_rot": 100.0,
        "knee": 200.0, "ankle": 120.0, "toe": 40.0,
    },
    "timestep": 1.0 / 120.0,  # 120 Гц (docs § 3.4)
}

FINGERS = ("index", "middle", "ring", "little")
FINGER_SCALE = {"index": 1.0, "middle": 1.05, "ring": 0.95, "little": 0.8}


def _fmt(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Контактные группы (bitmask contype/conaffinity), docs/06 § 4
# ---------------------------------------------------------------------------
_GROUPS = ("PELVIS", "SPINE", "CHEST", "NECK",
           "THIGH_R", "SHANK_R", "FOOT_R", "TOE_R",
           "UPARM_R", "FORE_R", "PALM_R", "FING_R",
           "THIGH_L", "SHANK_L", "FOOT_L", "TOE_L",
           "UPARM_L", "FORE_L", "PALM_L", "FING_L")
_BIT = {g: 1 << i for i, g in enumerate(_GROUPS)}
_ALL = (1 << len(_GROUPS)) - 1
# цепочная смежность (симметрична): отключается масками
_ADJ = {
    "PELVIS": ("SPINE",), "SPINE": ("PELVIS", "CHEST"),
    "CHEST": ("SPINE", "NECK"), "NECK": ("CHEST",),
    "THIGH_R": ("SHANK_R",), "SHANK_R": ("THIGH_R", "FOOT_R"),
    "FOOT_R": ("SHANK_R", "TOE_R"), "TOE_R": ("FOOT_R",),
    "UPARM_R": ("FORE_R",), "FORE_R": ("UPARM_R", "PALM_R"),
    "PALM_R": ("FORE_R",), "FING_R": (),
    "THIGH_L": ("SHANK_L",), "SHANK_L": ("THIGH_L", "FOOT_L"),
    "FOOT_L": ("SHANK_L", "TOE_L"), "TOE_L": ("FOOT_L",),
    "UPARM_L": ("FORE_L",), "FORE_L": ("UPARM_L", "PALM_L"),
    "PALM_L": ("FORE_L",), "FING_L": (),
}
# соседние фаланги одного пальца — точечные <exclude> (маска группу не режет)
_EXCLUDE_FINGERS = (
    ("index_prox", "index_dist"), ("middle_prox", "middle_dist"),
    ("ring_prox", "ring_dist"), ("little_prox", "little_dist"),
    ("thumb_prox", "thumb_dist"),
)


def _contype(group: str) -> str:
    return str(_BIT[group])


def _conaffinity(group: str) -> str:
    m = _ALL
    for nb in _ADJ[group]:
        m &= ~_BIT[nb]
    return str(m)


# ---------------------------------------------------------------------------
# Геометрия скелета при s = 1 (рост 1.6 м)
# ---------------------------------------------------------------------------
def _skeleton(s: float):
    k = {}
    k["thigh_len"] = 0.38 * s
    k["shank_len"] = 0.36 * s
    k["thigh_r"] = 0.055 * s
    k["shank_r"] = 0.045 * s
    k["foot_l"] = 0.30 * s
    k["foot_w"] = 0.14 * s
    k["foot_h"] = 0.05 * s
    k["hip_dx"] = 0.12 * s
    k["hip_dz"] = -0.04 * s
    k["ankle_z"] = k["foot_h"]
    k["hip_z"] = k["ankle_z"] + k["shank_len"] + k["thigh_len"]
    k["pelvis_z"] = k["hip_z"] - k["hip_dz"]
    k["pelvis_hw"] = (0.115, 0.085, 0.075)
    k["spine_len"] = 0.10 * s
    k["chest_len"] = 0.15 * s
    k["chest_hw"] = (0.085, 0.135, 0.115)
    k["neck_len"] = 0.07 * s
    k["head_r"] = 0.088 * s
    k["shoulder_dy"] = 0.17 * s
    k["shoulder_dz"] = 0.06 * s
    k["upperarm_len"] = 0.28 * s
    k["forearm_len"] = 0.24 * s
    k["upperarm_r"] = 0.040 * s
    k["forearm_r"] = 0.034 * s
    # кисть (docs/06 § 3): palm box + фаланговые капсулы
    k["palm_hw"] = tuple(v * s for v in (0.040, 0.010, 0.050))  # полуоси (x, y, z)
    k["knuckle_z"] = 0.095 * s                    # линия MCP от запястья
    k["finger_dx"] = tuple(v * s for v in (0.030, 0.010, -0.010, -0.030))
    k["prox_r"] = 0.011 * s
    k["prox_len"] = 0.045 * s
    k["dist_r"] = 0.010 * s
    k["dist_len"] = 0.030 * s
    k["thumb_base"] = tuple(v * s for v in (0.055, -0.010, 0.035))
    k["thumb_prox_r"] = 0.011 * s
    k["thumb_prox_len"] = 0.040 * s
    k["thumb_dist_r"] = 0.010 * s
    k["thumb_dist_len"] = 0.032 * s
    k["thumb_tilt_deg"] = 30.0
    # носок
    k["toe_r"] = 0.020 * s
    k["toe_len"] = 0.060 * s
    return k


# ---------------------------------------------------------------------------
# Осевые векторы шарниров (локальные оси тела-потомка в покое).
# ---------------------------------------------------------------------------
AXES = {
    # торс
    "spine": "0 1 0", "spine_lat": "1 0 0", "spine_twist": "0 0 1",
    "chest": "0 1 0", "chest_lat": "1 0 0", "chest_twist": "0 0 1",
    "neck": "0 1 0", "neck_lat": "1 0 0", "neck_yaw": "0 0 1",
    # ноги
    "hip_flex": "0 -1 0", "hip_abd": "1 0 0", "hip_rot": "0 0 1",
    "knee": "0 1 0", "ankle": "0 1 0", "toe": "0 1 0",
    # руки (фрейм T-pose: z вдоль руки, x вперёд, y — норма ладони)
    "shoulder_flex_r": "0 1 0", "shoulder_abd_r": "1 0 0",
    "shoulder_rot_r": "0 0 1",
    "elbow_r": "-1 0 0",
    "forearm_rot_r": "0 0 1",
    "wrist_flex_r": "-1 0 0", "wrist_dev_r": "0 1 0",
    "shoulder_flex_l": "0 1 0", "shoulder_abd_l": "1 0 0",
    "shoulder_rot_l": "0 0 1",
    "elbow_l": "1 0 0",
    "forearm_rot_l": "0 0 1",
    "wrist_flex_l": "-1 0 0", "wrist_dev_l": "0 1 0",
    # пальцы: флексия к ладони (ось -x), разведение (ось y = норма ладони)
    "mcp_flex": "-1 0 0", "mcp_abd": "0 1 0", "pip_flex": "-1 0 0",
    # thumb_mcp и thumb_ip — параллельные шарниры одной пары тел: оси не
    # должны совпадать (иначе вырожденная effective-mass в контактах);
    # ось IP — флексия с небольшим наклоном в отведение.
    "thumb_cmc": "-0.5 -0.8 0", "thumb_mcp": "-1 0 0", "thumb_ip": "-1 0 -0.35",
}


def _quat_x(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{_fmt(math.cos(a))} {_fmt(math.sin(a))} 0 0"


def _quat_z(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{_fmt(math.cos(a))} 0 0 {_fmt(math.sin(a))}"


def _quat_y(deg: float) -> str:
    a = math.radians(deg) / 2.0
    return f"{_fmt(math.cos(a))} 0 {_fmt(math.sin(a))} 0"


def build_humanoid_xml(p: dict | None = None) -> str:
    p = {**DEFAULTS, **(p or {})}
    s = p["height_m"] / 1.6
    k = _skeleton(s)
    mf = p["mass_fractions"]
    M = p["mass_kg"]
    total_eff = (mf["head"] + mf["pelvis"] + mf["spine"] + mf["chest"]
                 + 2 * (mf["upperarm"] + mf["forearm"] + mf["hand"]
                        + mf["thigh"] + mf["shank"] + mf["foot"]))
    mass = {name: M * f / total_eff for name, f in mf.items()}
    lim = {n: (math.radians(a), math.radians(b))
           for n, (a, b) in p["limits_deg"].items()}
    kp, kd = p["kp"], p["kp_damping"]
    kdf = p["kp_damping_finger"]
    fr = p["forcerange_nm"]
    hs = p["hand_split"]
    fs = p["foot_split"]

    acts: list[str] = []

    def hinge(name, jname, axis, kpv, kpd=None, frname=None):
        a, b = lim[jname]
        frv = fr[frname] if frname else 0.0
        frs = f' forcerange="{_fmt(-frv)} {_fmt(frv)}"' if frname else ""
        acts.append(
            f'    <position name="a_{name}" joint="{name}" kp="{_fmt(kpv)}" '
            f'ctrlrange="{_fmt(a)} {_fmt(b)}"{frs}/>\n')
        return (
            f'    <joint name="{name}" type="hinge" axis="{axis}" '
            f'limited="true" range="{_fmt(a)} {_fmt(b)}" '
            f'damping="{_fmt(kpd if kpd is not None else kd)}"/>\n')

    def geom(name, gtype, contype_g, extra):
        return (f'      <geom name="{name}" type="{gtype}" '
                f'contype="{_contype(contype_g)}" '
                f'conaffinity="{_conaffinity(contype_g)}" {extra}/>\n')

    x = []
    x.append('<mujoco model="eva_humanoid">\n')
    x.append('  <compiler angle="radian"/>\n')
    x.append('  <visual>\n    <global offwidth="1280" offheight="960"/>\n  </visual>\n')
    x.append('  <option timestep="%.6f" gravity="0 0 -9.81" integrator="Euler"/>\n' % p["timestep"])
    x.append('  <default>\n    <geom solref="0.02 1"/>\n  </default>\n')
    x.append('  <worldbody>\n')
    x.append('    <light name="top" pos="0 0 3" directional="true"/>\n')
    x.append('    <geom name="floor" type="plane" size="10 10 0.1" '
             'friction="1.0 0.005 0.0001" rgba="0.7 0.7 0.7 1"/>\n')

    # --- таз ---
    px, py, pz = k["pelvis_hw"]
    x.append(f'    <body name="pelvis" pos="0 0 {_fmt(k["pelvis_z"])}">\n')
    x.append('      <joint name="root" type="free"/>\n')
    x.append(geom("g_pelvis", "box", "PELVIS",
                  f'size="{_fmt(px)} {_fmt(py)} {_fmt(pz)}" '
                  f'mass="{_fmt(mass["pelvis"])}" rgba="0.3 0.35 0.6 1"'))
    x.append('      <site name="com_ref" pos="0 0 0" size="0.01"/>\n')

    # --- ноги ---
    for side, sy in (("r", -1.0), ("l", 1.0)):
        x.append(f'    <body name="thigh_{side}" pos="0 {_fmt(sy * k["hip_dx"])} '
                 f'{_fmt(k["hip_dz"])}">\n')
        x.append('    ' + hinge(f"hip_flex_{side}", "hip_flex", AXES["hip_flex"], kp["leg"], frname="hip_flex"))
        x.append('    ' + hinge(f"hip_abd_{side}", "hip_abd", AXES["hip_abd"], kp["leg"], frname="hip_abd"))
        x.append('    ' + hinge(f"hip_rot_{side}", "hip_rot", AXES["hip_rot"], kp["leg"], frname="hip_rot"))
        x.append(geom(f"g_thigh_{side}", "capsule", f"THIGH_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(-k["thigh_len"])}" '
                      f'size="{_fmt(k["thigh_r"])}" mass="{_fmt(mass["thigh"])}" '
                      f'rgba="0.3 0.35 0.6 1"'))
        x.append(f'      <body name="shank_{side}" pos="0 0 {_fmt(-k["thigh_len"])}">\n')
        x.append('      ' + hinge(f"knee_{side}", "knee", AXES["knee"], kp["leg"], frname="knee"))
        x.append(geom(f"g_shank_{side}", "capsule", f"SHANK_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(-k["shank_len"])}" '
                      f'size="{_fmt(k["shank_r"])}" mass="{_fmt(mass["shank"])}" '
                      f'rgba="0.3 0.35 0.6 1"'))
        # стопа
        x.append(f'        <body name="foot_{side}" pos="0 0 {_fmt(-k["shank_len"])}">\n')
        x.append('        ' + hinge(f"ankle_{side}", "ankle", AXES["ankle"],
                                    kp["leg"] * 0.5, frname="ankle"))
        fl, fw, fh = k["foot_l"], k["foot_w"], k["foot_h"]
        x.append(geom(f"g_foot_{side}", "box", f"FOOT_{side.upper()}",
                      f'pos="{_fmt(fl * 0.20)} 0 {_fmt(-fh / 2 + 0.005)}" '
                      f'size="{_fmt(fl * 0.42)} {_fmt(fw / 2)} {_fmt(fh / 2)}" '
                      f'mass="{_fmt(mass["foot"] * fs["foot"])}" '
                      f'rgba="0.2 0.2 0.2 1"'))
        # носок — отдельное тело
        x.append(f'          <body name="toe_{side}" '
                 f'pos="{_fmt(fl * 0.62)} 0 {_fmt(-fh / 2)}">\n')
        x.append('          ' + hinge(f"toe_{side}", "toe", AXES["toe"],
                                      kp["toe"], frname="toe"))
        x.append(geom(f"g_toe_{side}", "capsule", f"TOE_{side.upper()}",
                      f'fromto="0 0 0 {_fmt(k["toe_len"])} 0 0" '
                      f'size="{_fmt(k["toe_r"])}" '
                      f'mass="{_fmt(mass["foot"] * fs["toe"])}" '
                      f'rgba="0.2 0.2 0.2 1"'))
        x.append('          </body>\n')
        x.append('        </body>\n      </body>\n    </body>\n')

    # --- торс ---
    x.append(f'    <body name="spine" pos="0 0 {_fmt(k["spine_len"])}">\n')
    x.append('    ' + hinge("spine", "spine", AXES["spine"], kp["torso"], frname="spine"))
    x.append('    ' + hinge("spine_lat", "spine_lat", AXES["spine_lat"], kp["torso"], frname="spine"))
    x.append('    ' + hinge("spine_twist", "spine_twist", AXES["spine_twist"], kp["torso"], frname="spine"))
    x.append(geom("g_spine", "box", "SPINE",
                  f'pos="0 0 {_fmt(k["spine_len"] / 2)}" '
                  f'size="0.08 0.11 {_fmt(k["spine_len"] / 2)}" '
                  f'mass="{_fmt(mass["spine"])}" rgba="0.35 0.4 0.65 1"'))
    x.append(f'      <body name="chest" pos="0 0 {_fmt(k["spine_len"])}">\n')
    x.append('      ' + hinge("chest", "chest", AXES["chest"], kp["torso"], frname="chest"))
    x.append('      ' + hinge("chest_lat", "chest_lat", AXES["chest_lat"], kp["torso"], frname="chest"))
    x.append('      ' + hinge("chest_twist", "chest_twist", AXES["chest_twist"], kp["torso"], frname="chest"))
    cx, cy, cz = k["chest_hw"]
    x.append(geom("g_chest", "box", "CHEST",
                  f'pos="0 0 {_fmt(cz)}" size="{_fmt(cx)} {_fmt(cy)} {_fmt(cz)}" '
                  f'mass="{_fmt(mass["chest"])}" rgba="0.35 0.4 0.65 1"'))
    x.append(f'        <body name="neck" pos="0 0 {_fmt(k["neck_len"] + cz)}">\n')
    x.append('        ' + hinge("neck", "neck", AXES["neck"], kp["torso"] * 0.5, frname="neck"))
    x.append('        ' + hinge("neck_lat", "neck_lat", AXES["neck_lat"], kp["torso"] * 0.5, frname="neck"))
    x.append('        ' + hinge("neck_yaw", "neck_yaw", AXES["neck_yaw"], kp["torso"] * 0.5, frname="neck"))
    x.append(geom("g_head", "sphere", "NECK",
                  f'pos="0 0 {_fmt(k["head_r"] * 0.9)}" size="{_fmt(k["head_r"])}" '
                  f'mass="{_fmt(mass["head"])}" rgba="0.9 0.75 0.6 1"'))
    x.append('          <site name="head_ref" pos="0 0 0" size="0.01"/>\n')
    x.append('        </body>\n')

    # --- руки и кисти ---
    for side, sy in (("r", -1.0), ("l", 1.0)):
        # фрейм руки: правая R_x(+90) (z->-y), левая R_x(-90)*R_z(180)
        # (z->+y, y->+z, x->-x): фреймы зеркальны, норма ладони +y у обеих.
        if side == "r":
            cq = _quat_x(90.0)
        else:
            # явное умножение кватернионов R_x(-90) * R_z(180), порядок (w,x,y,z)
            q1 = (math.cos(math.radians(-45)), math.sin(math.radians(-45)), 0.0, 0.0)
            q2 = (math.cos(math.radians(90)), 0.0, 0.0, math.sin(math.radians(90)))
            w = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3]
            ix = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2]
            iy = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1]
            iz = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0]
            cq = f"{_fmt(w)} {_fmt(ix)} {_fmt(iy)} {_fmt(iz)}"
        sh_pos = (0, sy * k["shoulder_dy"], k["shoulder_dz"])
        x.append(f'        <body name="upperarm_{side}" pos="{_fmt(sh_pos[0])} '
                 f'{_fmt(sh_pos[1])} {_fmt(sh_pos[2])}" quat="{cq}">\n')
        x.append('        ' + hinge(f"shoulder_flex_{side}", "shoulder_flex",
                                    AXES[f"shoulder_flex_{side}"], kp["arm"], frname="shoulder"))
        x.append('        ' + hinge(f"shoulder_abd_{side}", "shoulder_abd",
                                    AXES[f"shoulder_abd_{side}"], kp["arm"], frname="shoulder"))
        x.append('        ' + hinge(f"shoulder_rot_{side}", "shoulder_rot",
                                    AXES[f"shoulder_rot_{side}"], kp["arm"], frname="shoulder"))
        x.append(geom(f"g_upperarm_{side}", "capsule", f"UPARM_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(k["upperarm_len"])}" '
                      f'size="{_fmt(k["upperarm_r"])}" mass="{_fmt(mass["upperarm"])}" '
                      f'rgba="0.9 0.8 0.7 1"'))
        x.append(f'          <body name="forearm_{side}" pos="0 0 {_fmt(k["upperarm_len"])}">\n')
        x.append('          ' + hinge(f"elbow_{side}", "elbow", AXES[f"elbow_{side}"],
                                      kp["arm"], frname="elbow"))
        x.append('          ' + hinge(f"forearm_rot_{side}", "forearm_rot",
                                      AXES[f"forearm_rot_{side}"], kp["arm"], frname="forearm_rot"))
        x.append(geom(f"g_forearm_{side}", "capsule", f"FORE_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(k["forearm_len"])}" '
                      f'size="{_fmt(k["forearm_r"])}" mass="{_fmt(mass["forearm"])}" '
                      f'rgba="0.9 0.8 0.7 1"'))
        # --- кисть ---
        x.append(f'            <body name="hand_{side}" pos="0 0 {_fmt(k["forearm_len"])}">\n')
        x.append('            ' + hinge(f"wrist_flex_{side}", "wrist_flex",
                                        AXES[f"wrist_flex_{side}"], kp["arm"], frname="wrist"))
        x.append('            ' + hinge(f"wrist_dev_{side}", "wrist_dev",
                                        AXES[f"wrist_dev_{side}"], kp["arm"], frname="wrist"))
        phx, phy, phz = k["palm_hw"]
        x.append(geom(f"g_palm_{side}", "box", f"PALM_{side.upper()}",
                      f'pos="0 0 {_fmt(phz)}" size="{_fmt(phx)} {_fmt(phy)} {_fmt(phz)}" '
                      f'mass="{_fmt(mass["hand"] * hs["palm"])}" rgba="0.9 0.75 0.6 1"'))
        # пальцы
        m_hand = mass["hand"]
        m_prox = m_hand * hs["prox"] / 5.0
        m_dist = m_hand * hs["dist"] / 5.0
        for fi, fname in enumerate(FINGERS):
            sc = FINGER_SCALE[fname]
            fx = k["finger_dx"][fi] * (1.0 if side == "r" else -1.0)
            x.append(f'              <body name="{fname}_prox_{side}" '
                     f'pos="{_fmt(fx)} 0 {_fmt(k["knuckle_z"])}">\n')
            x.append('              ' + hinge(f"{fname}_mcp_flex_{side}", "mcp_flex",
                                              AXES["mcp_flex"], kp["finger"], kdf, "finger"))
            x.append('              ' + hinge(f"{fname}_mcp_abd_{side}", "mcp_abd",
                                              AXES["mcp_abd"], kp["finger"], kdf, "finger"))
            x.append(geom(f"g_{fname}_prox_{side}", "capsule", f"FING_{side.upper()}",
                          f'fromto="0 0 0 0 0 {_fmt(k["prox_len"] * sc)}" '
                          f'size="{_fmt(k["prox_r"] * sc)}" '
                          f'mass="{_fmt(m_prox)}" rgba="0.9 0.75 0.6 1"'))
            x.append(f'              <inertial pos="0 0 0" mass="{_fmt(m_prox)}" '
                     f'diaginertia="4e-05 4e-05 4e-05"/>\n')
            x.append(f'                <body name="{fname}_dist_{side}" '
                     f'pos="0 0 {_fmt(k["prox_len"] * sc)}">\n')
            x.append('                ' + hinge(f"{fname}_pip_flex_{side}", "pip_flex",
                                                AXES["pip_flex"], kp["finger"], kdf, "finger"))
            x.append(geom(f"g_{fname}_dist_{side}", "capsule", f"FING_{side.upper()}",
                          f'fromto="0 0 0 0 0 {_fmt(k["dist_len"] * sc)}" '
                          f'size="{_fmt(k["dist_r"] * sc)}" '
                          f'mass="{_fmt(m_dist)}" rgba="0.9 0.75 0.6 1"'))
            x.append(f'                <inertial pos="0 0 0" mass="{_fmt(m_dist)}" '
                     f'diaginertia="1.5e-05 1.5e-05 1.5e-05"/>\n')
            x.append('                </body>\n              </body>\n')
        # большой палец
        tb = k["thumb_base"]
        tbx = tb[0] * (1.0 if side == "r" else -1.0)
        tilt = k["thumb_tilt_deg"] * (1.0 if side == "r" else -1.0)
        x.append(f'              <body name="thumb_prox_{side}" '
                 f'pos="{_fmt(tbx)} {_fmt(tb[1])} {_fmt(tb[2])}" '
                 f'quat="{_quat_y(tilt)}">\n')
        x.append('              ' + hinge(f"thumb_cmc_{side}", "thumb_cmc",
                                          AXES["thumb_cmc"], kp["finger"], kdf, "finger"))
        x.append(geom(f"g_thumb_prox_{side}", "capsule", f"FING_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(k["thumb_prox_len"])}" '
                      f'size="{_fmt(k["thumb_prox_r"])}" '
                      f'mass="{_fmt(m_prox)}" rgba="0.9 0.75 0.6 1"'))
        x.append(f'              <inertial pos="0 0 0" mass="{_fmt(m_prox)}" '
                 f'diaginertia="4e-05 4e-05 4e-05"/>\n')
        x.append(f'                <body name="thumb_dist_{side}" '
                 f'pos="0 0 {_fmt(k["thumb_prox_len"])}">\n')
        x.append('                ' + hinge(f"thumb_mcp_{side}", "thumb_mcp",
                                            AXES["thumb_mcp"], kp["finger"], kdf, "finger"))
        x.append('                ' + hinge(f"thumb_ip_{side}", "thumb_ip",
                                            AXES["thumb_ip"], kp["finger"], kdf, "finger"))
        x.append(geom(f"g_thumb_dist_{side}", "capsule", f"FING_{side.upper()}",
                      f'fromto="0 0 0 0 0 {_fmt(k["thumb_dist_len"])}" '
                      f'size="{_fmt(k["thumb_dist_r"])}" '
                      f'mass="{_fmt(m_dist)}" rgba="0.9 0.75 0.6 1"'))
        x.append(f'                <inertial pos="0 0 0" mass="{_fmt(m_dist)}" '
                 f'diaginertia="1.5e-05 1.5e-05 1.5e-05"/>\n')
        x.append('                </body>\n              </body>\n')
        x.append('              <site name="hand_ref_' + side + '" pos="0 0 0" size="0.01"/>\n')
        x.append('            </body>\n          </body>\n        </body>\n')

    x.append('      </body>\n    </body>\n  </body>\n')
    x.append('  </worldbody>\n')
    # точечные исключения: соседние фаланги одного пальца
    x.append('  <contact>\n')
    for side in ("r", "l"):
        for a, b in _EXCLUDE_FINGERS:
            x.append(f'    <exclude body1="{a}_{side}" body2="{b}_{side}"/>\n')
    x.append('  </contact>\n')
    x.append('  <actuator>\n')
    x.extend(acts)
    x.append('  </actuator>\n')
    x.append('</mujoco>\n')
    return "".join(x)


def write_humanoid(path: str | None = None, p: dict | None = None) -> str:
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "humanoid.xml")
    xml = build_humanoid_xml(p)
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml)
    return path


def body_params_hash(xml: str) -> str:
    import hashlib
    return hashlib.sha256(xml.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    path = write_humanoid()
    import mujoco
    xml = build_humanoid_xml()
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    print(f"OK: {path}")
    print(f"  nq={m.nq} nv={m.nv} nactuators={m.nu} bodies={m.nbody} njnt={m.njnt}")
    print(f"  total mass={sum(m.body_mass):.2f} kg")
    print(f"  params hash={body_params_hash(xml)}")