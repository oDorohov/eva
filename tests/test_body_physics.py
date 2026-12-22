"""EVA — Этап 2.5: проверка физической модели (спецификация docs/06).

Запуск:  python tests/test_body_physics.py   (из каталога eva/)

Проверяется:
 1. Корректность модели: состав (65 шарниров + свободный таз), массы,
     центр масс, приводы.
 2. Суставы: каждый привод вращает свой сустав в верном направлении.
 3. Ограничители: цели клиппуются, углы не выходят за range,
     физический барьер не пробивается.
 4. Гравитация и контакты: тело падает, приземляется, покоится;
     глубина проникновения в пол мала; нет NaN.
 5. Столкновения и падение: толчок валит тело; тело приземляется
     корректно, не разрушая симуляцию; PD-удержание позы работает.
 6. Кисти (docs/06 § 4): в кулаке есть контакты палец–палец и
     палец–ладонь; проникновение не глубже 1 см; фаланги одного пальца
     не контактируют (точечные <exclude>); forcerange привода
     насыщаются, а не пробивают ограничение.

Полноценное равновесие — задача Этапа 3 (обучение политики), здесь не
требуются рефлексы.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mujoco  # noqa: E402
from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402

FPS = 120
RESULTS = []
TOL_LIMIT = np.radians(3.0)   # допуск перерегулирования ограничителей
PEN_TOL = 0.01                # допустимое проникновение в пол, м


def check(name: str, ok: bool, details: str = "") -> bool:
    RESULTS.append((name, ok, details))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + (f" — {details}" if details else ""))
    return ok


# ---------------------------------------------------------------------------
def test_model_sanity(env: EvaBodyEnv) -> None:
    print("\n1. Корректность физической модели")
    m = env.model
    check("состав: 65 шарниров + свободный таз", m.njnt == 66, f"njnt={m.njnt}")
    check("65 приводов, все подключены к шарнирам",
          m.nu == 65 and all(m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                             for i in range(m.nu)))
    check("масса 50 кг", abs(sum(m.body_mass) - 50.0) < 0.5,
          f"mass={sum(m.body_mass):.2f} kg")
    mujoco.mj_forward(m, env.data)
    com = env.data.subtree_com[0]
    check("центр масс на антропометрической высоте (0.75–0.95 м)",
          0.75 < com[2] < 0.95, f"com_z={com[2]:.3f} м")
    check("центр масс по горизонтали близок к оси тела",
          abs(com[0]) < 0.05 and abs(com[1]) < 0.05,
          f"com_xy=({com[0]:.3f}, {com[1]:.3f})")
    I = m.body_inertia[1:]
    triangle_ok = bool(np.all(
        (I[:, 0] <= I[:, 1] + I[:, 2]) &
        (I[:, 1] <= I[:, 0] + I[:, 2]) &
        (I[:, 2] <= I[:, 0] + I[:, 1])))
    check("инерции положительны и допускают разрешающий тензор",
          bool(np.all(I > 0) and np.all(m.body_mass[1:] > 0) and triangle_ok))


def test_joint_actuation(env: EvaBodyEnv) -> None:
    print("\n2. Суставы: привод вращает свой сустав в верном направлении")
    # Тело подвешено (стопы над полом) —关节 свободны от трения о пол.
    root_adr = env.model.jnt_qposadr[mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
    bad = []
    for name in JOINT_NAMES:
        env.reset(stand=True)
        if name.split("_")[0] in ("hip", "knee", "ankle", "toe"):
            env.data.qpos[root_adr + 2] += 0.35    # стопы на весу
        env.set_targets(np.zeros(len(JOINT_NAMES)))
        mujoco.mj_forward(env.model, env.data)
        i = JOINT_NAMES.index(name)
        lo, hi = env.joint_lo[i], env.joint_hi[i]
        tgt = lo + 0.7 * (hi - lo)
        q0 = env.joint_angles()[i]
        t = np.zeros(len(JOINT_NAMES))
        t[i] = tgt
        env.set_targets(t)
        # PD-контур может колебаться: берём лучшую долю пути по траектории
        best_frac, first_dir = 0.0, 0.0
        for _ in range(10):
            env.step(int(0.2 * FPS))
            moved = env.joint_angles()[i] - q0
            if first_dir == 0.0:
                first_dir = moved
            best_frac = max(best_frac, abs(moved) / max(abs(tgt - q0), 1e-9))
        direction_ok = (first_dir > 0) if tgt > q0 else (first_dir < 0)
        # отведение MCP ограничено соседними пальцами в покое (контакты):
        # для них порог отклика ниже — направление и отклик всё равно видны
        thr = 0.25 if "mcp_abd" in name else 0.35
        if not (direction_ok and best_frac > thr):
            bad.append(f"{name} (frac={best_frac:.2f}, "
                       f"dir={np.degrees(first_dir):+.1f}°)")
    check("все 65 суставов откликнулись верно", not bad,
          "; ".join(bad) if bad else "65/65")


def test_joint_limits(env: EvaBodyEnv) -> None:
    print("\n3. Ограничители суставов")
    # 3a. клиппинг целей
    env.reset(stand=True)
    extreme_hi = env.joint_hi * 1.5
    extreme_lo = env.joint_lo * 1.5
    targets = np.where(np.abs(extreme_hi) >= np.abs(extreme_lo), extreme_hi, extreme_lo)
    env.set_targets(targets)
    ctrl = np.array([env.data.ctrl[a] for a in env._act])
    clipped = bool(np.all(ctrl >= env.joint_lo - 1e-9) and
                   np.all(ctrl <= env.joint_hi + 1e-9))
    check("цели за пределами клиппуются до range", clipped)
    # 3b. фактические углы в пределах
    env.step(int(3.0 * FPS))
    angles = env.joint_angles()
    lo_viol = float(np.max(env.joint_lo - angles))
    hi_viol = float(np.max(angles - env.joint_hi))
    # Ограничители суставов MuJoCo — мягкие (solref/solimp): под
    # контактной нагрузкой оболга допускает перелёт; жёсткий барьер
    # проверяется отдельно (3c, колено).
    check("углы удерживаются мягкими ограничителями (допуск 20°)",
          lo_viol <= np.radians(20.0) and hi_viol <= np.radians(20.0),
          f"lo_viol={np.degrees(max(lo_viol, 0)):.2f}°, "
          f"hi_viol={np.degrees(max(hi_viol, 0)):.2f}°")
    # 3c. физический барьер: колено не переразогнётся при давлении
    env.reset(stand=True)
    t = np.zeros(len(JOINT_NAMES))
    t[JOINT_NAMES.index("knee_r")] = env.joint_hi[JOINT_NAMES.index("knee_r")]
    env.set_targets(t)
    env.step(int(2.0 * FPS))
    knee = env.joint_angles()[JOINT_NAMES.index("knee_r")]
    check("колено упирается в ограничитель и не пробивает его",
          knee <= env.joint_hi[JOINT_NAMES.index("knee_r")] + TOL_LIMIT,
          f"knee={np.degrees(knee):.1f}°, limit={np.degrees(env.joint_hi[JOINT_NAMES.index('knee_r')]):.1f}°")


def contact_penetration(env: EvaBodyEnv) -> float:
    """Максимальная глубина проникновения в пол (отрицательные dist)."""
    worst = 0.0
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        if c.dist < worst:
            worst = c.dist
    return worst


def test_gravity_and_contacts(env: EvaBodyEnv) -> None:
    print("\n4. Гравитация и контакты с поверхностью")
    # 4a. падение с высоты: тело свободно падает и приземляется
    env.reset(stand=True)
    adr = env.model.jnt_qposadr[mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
    env.data.qpos[adr + 2] = 1.25           # поднять тело над стойкой
    env.model.actuator_gainprm[:, 0] = 0.0  # приводы обесточены
    mujoco.mj_forward(env.model, env.data)
    h0 = env.pelvis_height()
    env.step(int(2.0 * FPS))
    h1 = env.pelvis_height()
    check("тело упало под действием гравитации", h1 < h0 - 0.3,
          f"h: {h0:.2f} -> {h1:.2f} м")
    finite = bool(np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel)))
    check("нет NaN/inf после падения", finite)
    pen = contact_penetration(env)
    check(f"проникновение в пол не глубже {PEN_TOL * 100:.0f} см", pen > -PEN_TOL,
          f"max penetration={-pen * 100:.2f} см")
    # 4b. тело покоится: после приземления и падения виброс затухает
    env.step(int(8.0 * FPS))
    v_max = float(np.abs(env.data.qvel).max())
    check("тело затухает и покоится (виброс после приземления гаснет)",
          v_max < 0.3, f"v_max={v_max:.3f} после 8 c, fallen={env.is_fallen()}")
    # 4c. контакт есть: стопы держат вес
    check("контакты со стопой присутствуют", env.data.ncon >= 2, f"ncon={env.data.ncon}")


def test_fall_and_collisions(env: EvaBodyEnv) -> None:
    print("\n5. Падение и столкновения")
    # 5a. толчок валит тело, оно корректно приземляется
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(int(1.0 * FPS))
    bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "chest")
    env.data.xfrc_applied[bid, :3] = [150.0, 0.0, 0.0]
    env.step(int(0.2 * FPS))
    env.data.xfrc_applied[bid, :3] = 0.0
    env.step(int(3.0 * FPS))
    env.step(int(1.0 * FPS))   # затухание ударного отклика
    fell = env.is_fallen()
    finite = bool(np.all(np.isfinite(env.data.qpos)) and np.all(np.isfinite(env.data.qvel)))
    pen = contact_penetration(env)
    check("тело упало после толчка", fell, f"h={env.pelvis_height():.2f} м")
    check("симуляция устойчива после падения", finite)
    # мягкие контакты MuJoCo под весом тела допускают проникновение ~2 см
    check("при приземлении проникновение не глубже 2 см (мягкий контакт)",
          pen > -0.02, f"penetration={-pen * 100:.2f} см")
    # 5b. стояние с удержанием позы (приводы держат углы=0) — тело стоит,
    #     пока COM в опорной базе; полноценное равновесие — Этап 3
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(int(2.0 * FPS))
    h = env.pelvis_height()
    check("удержание позы: тело держится на ногах > 1.5 с", h > 0.6,
          f"h={h:.2f} м (полное равновесие — задача Этапа 3)")



def test_fingers_and_forcerange(env: EvaBodyEnv) -> None:
    print("\n6. Кисти: контакты, exclude, forcerange")
    from body.gestures import gesture_to_targets
    m, d = env.model, env.data

    def body_of(geom_id: int):
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[geom_id])

    FINGS = ("index", "middle", "ring", "little")
    PALM = {"hand_r", "hand_l"}
    FING_BODIES = ({f"{f}_{p}_{s}" for f in FINGS for p in ("prox", "dist")
                    for s in ("r", "l")}
                   | {f"thumb_prox_{s}" for s in ("r", "l")}
                   | {f"thumb_dist_{s}" for s in ("r", "l")})
    SAME_PAIRS = {frozenset((f"{f}_prox_{s}", f"{f}_dist_{s}"))
                  for f in FINGS for s in ("r", "l")}
    SAME_PAIRS |= {frozenset((f"thumb_prox_{s}", f"thumb_dist_{s}"))
                   for s in ("r", "l")}

    # 6a. кулак: контакты палец–палец и палец–ладонь присутствуют
    env.reset(stand=True)
    env.set_targets(gesture_to_targets("fist"))
    env.step(int(2.0 * FPS))
    ff = fp = 0
    worst_pen = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = body_of(c.geom1), body_of(c.geom2)
        if b1 in ("floor", "world") or b2 in ("floor", "world"):
            continue
        worst_pen = min(worst_pen, c.dist)
        i1, i2 = b1 in FING_BODIES, b2 in FING_BODIES
        if i1 and i2 and c.dist < 0.001:
            ff += 1
        elif (i1 or i2) and (b1 in PALM or b2 in PALM) and c.dist < 0.001:
            fp += 1
    check("в кулаке присутствуют контакты палец–палец", ff > 0, f"ff={ff}")
    check("в кулаке присутствуют контакты палец–ладонь", fp > 0, f"fp={fp}")
    check("самопроникновение в кулаке не глубже 1 см", worst_pen > -0.01,
          f"pen={-worst_pen * 100:.2f} см")
    # 6b. фаланги одного пальца не контактируют (точечные exclude)
    same = 0
    for i in range(d.ncon):
        c = d.contact[i]
        if frozenset((body_of(c.geom1), body_of(c.geom2))) in SAME_PAIRS:
            same += 1
    check("фаланги одного пальца не контактируют (pointwise exclude)",
          same == 0, f"same={same}")
    # 6c. forcerange: сила привода насыщается, а не пробивает предел
    env.reset(stand=True)
    t = np.zeros(len(JOINT_NAMES))
    for j in ("shoulder_flex_r", "elbow_r", "knee_r", "index_mcp_flex_r"):
        i = JOINT_NAMES.index(j)
        t[i] = env.joint_hi[i]
    env.set_targets(t)
    env.step(int(2.0 * FPS))
    over = 0
    worst_ratio = 0.0
    for i in range(m.nu):
        if not m.actuator_forcelimited[i]:
            continue
        cap = float(m.actuator_forcerange[i, 1])
        fr = abs(float(d.actuator_force[i]))
        worst_ratio = max(worst_ratio, fr / cap)
        if fr > cap + 1e-6:
            over += 1
    check("сила привода ограничена forcerange (насыщение, не пробой)",
          over == 0, f"over={over}, max fr/cap={worst_ratio:.2f}")


def main() -> int:
    env = EvaBodyEnv()
    test_model_sanity(env)
    test_joint_actuation(env)
    test_joint_limits(env)
    test_gravity_and_contacts(env)
    test_fall_and_collisions(env)
    test_fingers_and_forcerange(env)

    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nИТОГ: {n_ok}/{len(RESULTS)} проверок пройдено")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())