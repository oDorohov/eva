"""EVA — сравнение политик «без толчков» vs «с толчками»: восстановление.

Мериим НЕ только время до падения, а именно восстановление после толчка:
- выживаемость и время до падения;
- максимальный наклон после толчка;
- recovery_s: время, за которое наклон вернулся ниже RECOVERED_TILT (10°)
  И таз выше STAND_HEIGHT, удержанные HOLD_S (0.3 с);
- ДВИЖЕНИЕ при восстановлении (запрос пользователя 23.12: видно ли, что
  она переставляет ноги и двигает тазом/корпусом, а не случайно
  оказалась в вертикали):
    leg_motion  — работа суставов ног (интеграл |qvel| по бёдрам/коленям/
                  лодыжкам, рад);
    torso_motion — работа позвоночника/груди (рад);
    pelvis_disp — максимальное горизонтальное смещение таза от позиции
                  в момент толчка (м): вернуть центр масс над ногами —
                  это шаг, а не «гравитация вернула»;
    foot_switches — смены набора стоп на полу (переступание/перенос
                  веса), по контактам с полом;
  активное восстановление = восстановилась И (leg_motion >= 0.5 рад
  ИЛИ pelvis_disp >= 5 см ИЛИ foot_switches >= 1);
- пассивная база: тот же толчок при нулевом управлении — те же метрики
  для контраста.

Использование:
  python tools/eval_recovery.py ckpt1.pt [ckpt2.pt ...]
  python tools/eval_recovery.py runs\\<run>\\ckpts   (последний ckpt)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sim.env import JOINT_NAMES, EvaBodyEnv  # noqa: E402
from train.ppo import ActorCritic, action_to_targets  # noqa: E402

FPS = 120
DT = 1.0 / FPS
KICKS = [(10.0, 1.0), (20.0, 1.0), (35.0, 1.0),
         (20.0, -1.0), (35.0, -1.0)]   # (град, сторона вбок)
# 0.5 с, а не 1.0: собственная стойка политики «без толчков» — около 1 с,
# и при 1-секундном settle толчок приходил уже на падающее тело
# (диагностика 23.12: наклон к 0.8 с достигал 19–37°, fall_t ≈ 0.2 с
# после кика независимо от его силы). На 0.5 с тело ещё устойчиво
# (наклон 2–7°), и толчок меряет именно восстановление.
SETTLE_S = 0.5
WATCH_S = 4.0
RECOVERED_TILT = 10.0
STAND_HEIGHT = 0.70    # м: таз выше — «снова стоит» (как upright в stages)
HOLD_S = 0.3
# пороги «настоящего» движения при восстановлении
LEG_MOTION_MIN = 0.5   # рад суммарной работы ног
PELVIS_DISP_MIN = 0.05  # м горизонтального смещения таза
FOOT_SWITCH_MIN = 1    # смен опоры стоп

LEG_JOINTS = ("hip_flex_r", "hip_abd_r", "knee_r", "ankle_r",
              "hip_flex_l", "hip_abd_l", "knee_l", "ankle_l")
TORSO_JOINTS = ("spine", "spine_lat", "spine_twist",
                "chest", "chest_lat", "chest_twist")
LEG_IDX = [JOINT_NAMES.index(n) for n in LEG_JOINTS]
TORSO_IDX = [JOINT_NAMES.index(n) for n in TORSO_JOINTS]
FOOT_GEOMS = {"r": ("g_foot_r", "g_toe_r"), "l": ("g_foot_l", "g_toe_l")}


def _feet_on_floor(env, floor_id, leg_ids) -> frozenset:
    """Какие стопы сейчас в контакте с полом."""
    out = set()
    for c in env.data.contact[:env.data.ncon]:
        for side, ids in leg_ids.items():
            if (c.geom1 in ids and c.geom2 == floor_id) or \
               (c.geom2 in ids and c.geom1 == floor_id):
                out.add(side)
    return frozenset(out)


def _root_dof(env):
    return env.model.jnt_dofadr[
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]


def kick(env, deg: float, side: float) -> None:
    """Тот же механизм, что в обучении (train/pushes.py)."""
    rd = _root_dof(env)
    k = np.radians(deg)
    env.data.qvel[rd + 3] += k
    env.data.qvel[rd + 4] += side * 0.4 * k
    env.data.qvel[rd + 0] += 0.5


def trial(env, net, deg: float, side: float) -> dict:
    env.reset(stand=True)
    if net is not None:
        for _ in range(int(SETTLE_S * FPS)):
            o = env.observation()
            with torch.no_grad():
                a, _, _ = net.act(o, deterministic=True)
            env.set_targets(action_to_targets(a, env.joint_lo,
                                              env.joint_hi))
            env.step(1)
    else:
        # пассивная база: нейтральные цели, политика не помогает
        env.set_targets(np.zeros(65))
        for _ in range(int(SETTLE_S * FPS)):
            env.step(1)
    st_tilt = env.trunk_tilt_deg()     # состояние тела В момент толчка
    st_h = env.pelvis_height()
    kick(env, deg, side)
    t_push = env.data.time
    max_tilt = env.trunk_tilt_deg()
    fall_t = None
    hold_start = None
    recovered_t = None
    # метрики движения: копятся весь промежуток наблюдения; в момент
    # восстановления снимается снапшот (движение ДО восстановления)
    p0 = env.data.qpos[0:2].copy()
    floor_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM,
                                 "floor")
    leg_ids = {s: frozenset(
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in names) for s, names in FOOT_GEOMS.items()}
    feet_prev = _feet_on_floor(env, floor_id, leg_ids)
    leg_motion = torso_motion = 0.0
    pelvis_disp = 0.0
    foot_switches = 0
    snap = None
    for _ in range(int(WATCH_S * FPS)):
        if net is not None:
            o = env.observation()
            with torch.no_grad():
                a, _, _ = net.act(o, deterministic=True)
            env.set_targets(action_to_targets(a, env.joint_lo,
                                              env.joint_hi))
        env.step(1)
        t = env.data.time - t_push
        tilt = env.trunk_tilt_deg()
        h = env.pelvis_height()
        max_tilt = max(max_tilt, tilt)
        qv = env.joint_velocities()
        leg_motion += float(np.abs(qv[LEG_IDX]).sum()) * DT
        torso_motion += float(np.abs(qv[TORSO_IDX]).sum()) * DT
        pelvis_disp = max(pelvis_disp,
                          float(np.hypot(*(env.data.qpos[0:2] - p0))))
        feet_now = _feet_on_floor(env, floor_id, leg_ids)
        if feet_now != feet_prev:
            foot_switches += 1
            feet_prev = feet_now
        if env.is_fallen() and fall_t is None:
            fall_t = t
        # восстановилась = СТОИТ: наклон ниже порога И таз выше
        # STAND_HEIGHT (иначе «вернула торс на коленях» считалось бы
        # восстановлением, хотя тело всё ещё fallen)
        if tilt < RECOVERED_TILT and h > STAND_HEIGHT:
            if hold_start is None:
                hold_start = t
            if recovered_t is None and t - hold_start >= HOLD_S:
                recovered_t = t
                snap = dict(leg_motion=leg_motion,
                            torso_motion=torso_motion,
                            pelvis_disp=pelvis_disp,
                            foot_switches=foot_switches)
        else:
            hold_start = None
    m = snap if snap is not None else dict(
        leg_motion=leg_motion, torso_motion=torso_motion,
        pelvis_disp=pelvis_disp, foot_switches=foot_switches)
    recovered = recovered_t is not None
    # активное восстановление: не «случайно вернулась в вертикаль»,
    # а с реальным движением — шаги/таз/корпус
    active = recovered and (
        m["leg_motion"] >= LEG_MOTION_MIN
        or m["pelvis_disp"] >= PELVIS_DISP_MIN
        or m["foot_switches"] >= FOOT_SWITCH_MIN)
    return dict(kick=deg, side=side, survived=fall_t is None,
                fall_t=fall_t, max_tilt=max_tilt,
                recovered=recovered, recovery_s=recovered_t,
                active=active, **m, st_tilt=st_tilt, st_h=st_h,
                h_end=env.pelvis_height(), tilt_end=env.trunk_tilt_deg())


def resolve_ckpt(p: str) -> str:
    if os.path.isdir(p):
        cks = sorted(glob.glob(os.path.join(p, "ckpt_*.pt")),
                     key=os.path.getmtime)
        if not cks:
            raise SystemExit(f"в {p} нет чекпоинтов")
        return cks[-1]
    return p


def evaluate(ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    net = ActorCritic()
    net.load_state_dict({k: torch.as_tensor(v)
                         for k, v in ckpt["policy"].items()})
    net.eval()
    print(f"\n=== {ckpt_path}")
    print(f"    чекпоинт: update={ckpt.get('update')}, "
          f"stage={ckpt.get('stage')}, эпизодов={ckpt.get('episodes')}")
    env = EvaBodyEnv()
    rows = []
    for deg, side in KICKS:
        r = trial(env, net, deg, side)
        p = trial(env, None, deg, side)     # пассивная база
        rows.append((r, p))
        print("  толчок %2.0f°%s (в момент толчка: наклон %.0f°, "
              "таз %.2f м): политика — выжила=%s, recovery=%s%s, "
              "макс.наклон=%.0f°"
              % (deg, "+" if side > 0 else "-", r["st_tilt"], r["st_h"],
                 r["survived"], r["recovered"],
                 (" %.2f с" % r["recovery_s"]) if r["recovered"] else "",
                 r["max_tilt"]))
        if r["recovered"]:
            print("      движение при восстановлении: ноги %.2f рад, "
                  "корпус %.2f рад, таз %.1f см, смен опоры %d "
                  "-> %s"
                  % (r["leg_motion"], r["torso_motion"],
                     r["pelvis_disp"] * 100, r["foot_switches"],
                     "АКТИВНОЕ" if r["active"] else "пассивное/случайное"))
        print("      пассив: ноги %.2f рад, таз %.1f см, выжила=%s"
              % (p["leg_motion"], p["pelvis_disp"] * 100, p["survived"]))
    surv = sum(r["survived"] for r, _ in rows)
    rec = sum(r["recovered"] for r, _ in rows)
    active = sum(1 for r, _ in rows if r["active"])
    rec_times = [r["recovery_s"] for r, _ in rows if r["recovered"]]
    print("  ИТОГ: выжила %d/%d, восстановилась %d/%d "
          "(из них с настоящим движением: %d), ср. recovery %s"
          % (surv, len(rows), rec, len(rows), active,
             ("%.2f с" % float(np.mean(rec_times))) if rec_times else "—"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+",
                    help="чекпоинты .pt или каталоги ckpts/")
    a = ap.parse_args()
    for p in a.paths:
        evaluate(resolve_ckpt(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())