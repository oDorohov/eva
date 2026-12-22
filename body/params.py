"""EVA — параметрическое физическое тело (Этап 2).

Генерирует MJCF-модель гуманоида из параметров (рост, масса, пропорции,
углы ограничений суставов). Тело полностью независимо от визуальной
VRM-модели: связь через RetargetMap (см. sim/retarget.py, docs § 3.5).

Система координат MJCF: x — вперёд, y — влево, z — вверх (правая).
Покой (rest): ноги прямые, руки в T-pose (в стороны вдоль ±y).

Запуск:  python -m body.params   (из каталога eva/)
        или python body/params.py
Создаёт body/humanoid.xml.
"""
from __future__ import annotations

import math
import os

# ---------------------------------------------------------------------------
# Параметры по умолчанию. Все линейные размеры — метры при height_m = 1.6,
# масштабируются коэффициентом s = height_m / 1.6.
# ---------------------------------------------------------------------------
DEFAULTS = {
    "height_m": 1.60,
    "mass_kg": 50.0,
    # доли массы сегментов (нормализуются в сумме к mass_kg)
    "mass_fractions": {
        "head": 0.055,
        "pelvis": 0.115,
        "spine": 0.120,
        "chest": 0.210,
        "upperarm": 0.025,   # на каждую
        "forearm": 0.016,
        "hand": 0.006,
        "thigh": 0.105,      # на каждую
        "shank": 0.048,
        "foot": 0.016,
    },
    # ограничения суставов в градусах: (мин, макс) в покое rest
    # знак «положительного» направления задаётся осями ниже; здесь —
    # анатомический диапазон, покрывающий обе стороны где нужно.
    "limits_deg": {
        "spine":    (-30.0, 30.0),
        "chest":    (-30.0, 30.0),
        "neck":     (-35.0, 45.0),
        # правая/левая нога:
        "hip_flex": (-30.0, 125.0),   # + = сгибание вперёд
        "hip_abd":  (-45.0, 45.0),    # + = отведение левой ноги
        "hip_rot":  (-45.0, 45.0),
        "knee":     (0.0, 150.0),     # + = сгибание (пятка к ягодице)
        "ankle":    (-30.0, 50.0),    # + = подошвенное сгибание
        # руки (+ = подъём вперёд / отведение в сторону, сгибание локтя):
        "shoulder_flex": (-60.0, 150.0),
        "shoulder_abd":  (-70.0, 100.0),
        "elbow":         (0.0, 140.0),
    },
    # жёсткости PD-приводов (position actuators), Нм/рад
    "kp": {"leg": 80.0, "arm": 40.0, "torso": 60.0},
    "kp_damping": 2.0,   # вязкое трение суставов, Нм·с/рад
    "timestep": 1.0 / 120.0,  # 120 Гц (docs § 3.4)
}


def _fmt(v: float) -> str:
    return f"{v:.6f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------
# Геометрия скелета при s = 1 (рост 1.6 м). Значения подобраны по
# антропометрии: высота бедра ~0.49 роста и т.д.
# ---------------------------------------------------------------------------
def _skeleton(s: float):
    """Возвращает словарь ключевых размеров и положений (умножено на s)."""
    k = {}
    # ноги
    k["thigh_len"] = 0.38 * s
    k["shank_len"] = 0.36 * s
    k["thigh_r"] = 0.055 * s
    k["shank_r"] = 0.045 * s
    k["foot_l"] = 0.30 * s
    k["foot_w"] = 0.14 * s
    k["foot_h"] = 0.05 * s
    k["hip_dx"] = 0.12 * s          # смещение бедра вбок (±y)
    k["hip_dz"] = -0.04 * s         # бедро ниже центра таза
    k["ankle_z"] = k["foot_h"]  # низ стопы на уровне пола при покое
    k["hip_z"] = k["ankle_z"] + k["shank_len"] + k["thigh_len"]  # ~0.81
    # таз и торс
    k["pelvis_z"] = k["hip_z"] - k["hip_dz"]
    k["pelvis_hw"] = (0.115, 0.085, 0.075)   # полуоси (x,y,z)
    k["spine_len"] = 0.10 * s
    k["chest_len"] = 0.15 * s
    k["chest_hw"] = (0.085, 0.135, 0.115)
    k["neck_len"] = 0.07 * s
    k["head_r"] = 0.088 * s
    # руки (T-pose)
    k["shoulder_dy"] = 0.17 * s      # плечо вбок от грудины
    k["shoulder_dz"] = 0.06 * s
    k["upperarm_len"] = 0.28 * s
    k["forearm_len"] = 0.24 * s
    k["upperarm_r"] = 0.040 * s
    k["forearm_r"] = 0.034 * s
    k["hand_r"] = 0.036 * s
    return k


# ---------------------------------------------------------------------------
# Осевые векторы для шарниров (локальные оси тела-потомка в покое).
# Подбор знаков проверен probe-скриптом tools/probe_axes.py (Этап 2).
# ---------------------------------------------------------------------------
AXES = {
    # торс (оба сегмента: флексия/разгибание вокруг y)
    "spine": "0 1 0",
    "chest": "0 1 0",
    "neck": "0 1 0",
    # ноги: локальный фрейм ноги совпадает с фреймом таза (z вниз вдоль
    # ноги не нужен — используем фрейм таза: x вперёд, y влево, z вверх)
    "hip_flex": "0 -1 0",   # + = сгибание вперёд
    "hip_abd": "1 0 0",     # + = отведение (наружу для левой ноги)
    "hip_rot": "0 0 1",     # + = внутренняя ротация
    "knee": "0 1 0",        # + = сгибание колена
    "ankle": "0 1 0",       # + = подошвенное сгибание
    # руки (фрейм T-pose: локальный x — вперёд, y — вверх (правая)/вниз
    # (левая), z — вдоль руки от плеча к кисти). Ось локтя выбрана так,
    # чтобы положительный угол сгибал руку к плечу (кисть вверх).
    "shoulder_flex_r": "0 1 0",    # + = подъём руки вперёд
    "shoulder_abd_r": "1 0 0",     # + = опускание руки к туловищу
    "elbow_r": "-1 0 0",           # + = сгибание (кисть к плечу, вверх)
    # левая рука (fрейм: локальный z вдоль руки в +y, y — вниз)
    "shoulder_flex_l": "0 1 0",    # + = подъём руки вперёд
    "shoulder_abd_l": "1 0 0",     # + = отведение (подъём руки вверх)
    "elbow_l": "1 0 0",            # + = сгибание (кисть к плечу, вверх)
}


def build_humanoid_xml(p: dict | None = None) -> str:
    p = {**DEFAULTS, **(p or {})}
    s = p["height_m"] / 1.6
    k = _skeleton(s)
    mf = p["mass_fractions"]
    M = p["mass_kg"]
    # доли заданы: центральные сегменты — одна штука, конечности — на каждую.
    # Нормируем на эффективную сумму (с учётом парности).
    total_eff = (mf["head"] + mf["pelvis"] + mf["spine"] + mf["chest"]
                 + 2 * (mf["upperarm"] + mf["forearm"] + mf["hand"]
                        + mf["thigh"] + mf["shank"] + mf["foot"]))
    mass = {name: M * f / total_eff for name, f in mf.items()}
    lim = {name: (math.radians(a), math.radians(b)) for name, (a, b) in p["limits_deg"].items()}
    kp, kd = p["kp"], p["kp_damping"]

    def hinge(name, jname, axis, lo, hi, kpv):
        a, b = lim[jname]
        acts.append(
            f'    <position name="a_{name}" joint="{name}" kp="{_fmt(kpv)}" '
            f'ctrlrange="{_fmt(a)} {_fmt(b)}"/>\n'
        )
        return (
            f'    <joint name="{name}" type="hinge" axis="{axis}" '
            f'limited="true" range="{_fmt(a)} {_fmt(b)}" '
            f'damping="{_fmt(kd)}"/>\n'
        )

    acts: list[str] = []

    x = []
    x.append('<mujoco model="eva_humanoid">\n')
    x.append('  <compiler angle="radian"/>\n')
    x.append('  <visual>\n    <global offwidth="1280" offheight="960"/>\n  </visual>\n')
    x.append('  <option timestep="%.6f" gravity="0 0 -9.81" integrator="Euler"/>\n' % p["timestep"])
    x.append('  <default>\n    <geom contype="1" conaffinity="1" solref="0.02 1"/>\n  </default>\n')
    x.append('  <worldbody>\n')
    x.append('    <light name="top" pos="0 0 3" directional="true"/>\n')
    x.append('    <geom name="floor" type="plane" size="10 10 0.1" '
             'friction="1.0 0.005 0.0001" rgba="0.7 0.7 0.7 1"/>\n')

    # --- таз (корневое тело, свободный сустав) ---
    px, py, pz = k["pelvis_hw"]
    x.append(f'    <body name="pelvis" pos="0 0 {_fmt(k["pelvis_z"])}">\n')
    x.append(f'      <joint name="root" type="free"/>\n')
    x.append(f'      <geom name="g_pelvis" type="box" size="{_fmt(px)} {_fmt(py)} {_fmt(pz)}" '
             f'mass="{_fmt(mass["pelvis"])}" rgba="0.3 0.35 0.6 1"/>\n')
    x.append('      <site name="com_ref" pos="0 0 0" size="0.01"/>\n')

    # --- ноги ---
    for side, sy in (("r", -1.0), ("l", 1.0)):
        hip_pos = (0, sy * k["hip_dx"], k["hip_dz"])
        x.append(f'    <body name="thigh_{side}" pos="{_fmt(hip_pos[0])} {_fmt(hip_pos[1])} {_fmt(hip_pos[2])}">\n')
        x.append('    ' + hinge(f"hip_flex_{side}", "hip_flex", AXES["hip_flex"], None, None, kp["leg"]))
        x.append('    ' + hinge(f"hip_abd_{side}", "hip_abd", AXES["hip_abd"], None, None, kp["leg"]))
        x.append('    ' + hinge(f"hip_rot_{side}", "hip_rot", AXES["hip_rot"], None, None, kp["leg"]))
        x.append(f'      <geom name="g_thigh_{side}" type="capsule" fromto="0 0 0 0 0 {_fmt(-k["thigh_len"])}" '
                 f'size="{_fmt(k["thigh_r"])}" mass="{_fmt(mass["thigh"])}" rgba="0.3 0.35 0.6 1"/>\n')
        # голень
        x.append(f'      <body name="shank_{side}" pos="0 0 {_fmt(-k["thigh_len"])}">\n')
        x.append('      ' + hinge(f"knee_{side}", "knee", AXES["knee"], None, None, kp["leg"]))
        x.append(f'        <geom name="g_shank_{side}" type="capsule" fromto="0 0 0 0 0 {_fmt(-k["shank_len"])}" '
                 f'size="{_fmt(k["shank_r"])}" mass="{_fmt(mass["shank"])}" rgba="0.3 0.35 0.6 1"/>\n')
        # стопа
        x.append(f'        <body name="foot_{side}" pos="0 0 {_fmt(-k["shank_len"])}">\n')
        x.append('        ' + hinge(f"ankle_{side}", "ankle", AXES["ankle"], None, None, kp["leg"] * 0.5))
        fl, fw, fh = k["foot_l"], k["foot_w"], k["foot_h"]
        x.append(f'          <geom name="g_foot_{side}" type="box" '
                 f'pos="{_fmt(fl * 0.28)} 0 {_fmt(-fh / 2 + 0.005)}" '
                 f'size="{_fmt(fl / 2)} {_fmt(fw / 2)} {_fmt(fh / 2)}" '
                 f'mass="{_fmt(mass["foot"])}" rgba="0.2 0.2 0.2 1"/>\n')
        x.append('          <site name="toe_' + side + '" pos="' + _fmt(fl * 0.78) + ' 0 0" size="0.01"/>\n')
        x.append('        </body>\n      </body>\n    </body>\n')

    # --- торс ---
    x.append(f'    <body name="spine" pos="0 0 {_fmt(k["spine_len"])}">\n')
    x.append('    ' + hinge("spine", "spine", AXES["spine"], None, None, kp["torso"]))
    x.append(f'      <geom name="g_spine" type="box" pos="0 0 {_fmt(k["spine_len"] / 2)}" '
             f'size="{_fmt(0.08)} {_fmt(0.11)} {_fmt(k["spine_len"] / 2)}" '
             f'mass="{_fmt(mass["spine"])}" rgba="0.35 0.4 0.65 1"/>\n')
    x.append(f'      <body name="chest" pos="0 0 {_fmt(k["spine_len"])}">\n')
    x.append('      ' + hinge("chest", "chest", AXES["chest"], None, None, kp["torso"]))
    cx, cy, cz = k["chest_hw"]
    x.append(f'        <geom name="g_chest" type="box" pos="0 0 {_fmt(cz)}" '
             f'size="{_fmt(cx)} {_fmt(cy)} {_fmt(cz)}" mass="{_fmt(mass["chest"])}" rgba="0.35 0.4 0.65 1"/>\n')
    # шея и голова
    x.append(f'        <body name="neck" pos="0 0 {_fmt(k["neck_len"] + cz)}">\n')
    x.append('        ' + hinge("neck", "neck", AXES["neck"], None, None, kp["torso"] * 0.5))
    x.append(f'          <geom name="g_head" type="sphere" pos="0 0 {_fmt(k["head_r"] * 0.9)}" '
             f'size="{_fmt(k["head_r"])}" mass="{_fmt(mass["head"])}" rgba="0.9 0.75 0.6 1"/>\n')
    x.append('          <site name="head_ref" pos="0 0 0" size="0.01"/>\n')
    x.append('        </body>\n')

    # --- руки (T-pose) ---
    for side, sy in (("r", -1.0), ("l", 1.0)):
        # фрейм плеча: локальный z вдоль руки (в сторону), x вперёд, y вверх.
        # quat: поворот вокруг x на -90*sy? Для правой (рука в -y): R_x(+90): z->-y.
        # Для левой (рука в +y): R_x(-90): z->+y.
        ang = 90.0 if side == "r" else -90.0
        # Поворот фрейма руки вокруг x: правая (R_x +90): z->-y (рука вбок
        # вправо); левая (R_x -90): z->+y. Порядок кватернионов MuJoCo:
        # (w, x, y, z)!
        cq = (f"{_fmt(math.cos(math.radians(ang) / 2))} "
              f"{_fmt(math.sin(math.radians(ang) / 2))} 0 0")
        ax_flex = AXES[f"shoulder_flex_{side}"]
        ax_abd = AXES[f"shoulder_abd_{side}"]
        ax_elb = AXES[f"elbow_{side}"]
        sh_pos = (0, sy * k["shoulder_dy"], k["shoulder_dz"])
        x.append(f'        <body name="upperarm_{side}" pos="{_fmt(sh_pos[0])} {_fmt(sh_pos[1])} {_fmt(sh_pos[2])}" '
                 f'quat="{cq}">\n')
        x.append('        ' + hinge(f"shoulder_flex_{side}", "shoulder_flex", ax_flex, None, None, kp["arm"]))
        x.append('        ' + hinge(f"shoulder_abd_{side}", "shoulder_abd", ax_abd, None, None, kp["arm"]))
        x.append(f'          <geom name="g_upperarm_{side}" type="capsule" '
                 f'fromto="0 0 0 0 0 {_fmt(k["upperarm_len"])}" '
                 f'size="{_fmt(k["upperarm_r"])}" mass="{_fmt(mass["upperarm"])}" rgba="0.9 0.8 0.7 1"/>\n')
        x.append(f'          <body name="forearm_{side}" pos="0 0 {_fmt(k["upperarm_len"])}">\n')
        x.append('          ' + hinge(f"elbow_{side}", "elbow", ax_elb, None, None, kp["arm"]))
        x.append(f'            <geom name="g_forearm_{side}" type="capsule" '
                 f'fromto="0 0 0 0 0 {_fmt(k["forearm_len"])}" '
                 f'size="{_fmt(k["forearm_r"])}" mass="{_fmt(mass["forearm"])}" rgba="0.9 0.8 0.7 1"/>\n')
        x.append(f'            <body name="hand_{side}" pos="0 0 {_fmt(k["forearm_len"])}">\n')
        x.append(f'              <geom name="g_hand_{side}" type="sphere" size="{_fmt(k["hand_r"])}" '
                 f'mass="{_fmt(mass["hand"])}" rgba="0.9 0.75 0.6 1"/>\n')
        x.append(f'              <site name="hand_ref_{side}" pos="0 0 0" size="0.01"/>\n')
        x.append('            </body>\n          </body>\n        </body>\n')

    # закрываем chest -> spine -> pelvis
    x.append('      </body>\n    </body>\n  </body>\n')
    x.append('  </worldbody>\n')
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
    m = mujoco.MjModel.from_xml_string(build_humanoid_xml())
    d = mujoco.MjData(m)
    print(f"OK: {path}")
    print(f"  nq={m.nq} nv={m.nv} nactuators={m.nu} bodies={m.nbody}")
    print(f"  total mass={sum(m.body_mass):.2f} kg")
    print(f"  params hash={body_params_hash(build_humanoid_xml())}")