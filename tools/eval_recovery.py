"""EVA — сравнение политик «без толчков» vs «с толчками»: восстановление.

Мериим НЕ только время до падения, а именно восстановление после толчка:
- выживаемость и время до падения;
- максимальный наклон после толчка;
- recovery_s: время, за которое наклон вернулся ниже RECOVERED_TILT (10°)
  и продержался там HOLD_S (0.3 с);
- пассивная база: тот же толчок при нулевом управлении. Если политика
  выжила там, где пассив упал (или восстановилась с большого наклонa),
  восстановление АКТИВНОЕ, а не «повезло».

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

from sim.env import EvaBodyEnv  # noqa: E402
from train.ppo import ActorCritic, action_to_targets  # noqa: E402

FPS = 120
KICKS = [(10.0, 1.0), (20.0, 1.0), (35.0, 1.0),
         (20.0, -1.0), (35.0, -1.0)]   # (град, сторона вбок)
SETTLE_S = 1.0
WATCH_S = 4.0
RECOVERED_TILT = 10.0
STAND_HEIGHT = 0.70    # м: таз выше — «снова стоит» (как upright в stages)
HOLD_S = 0.3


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
    kick(env, deg, side)
    t_push = env.data.time
    max_tilt = env.trunk_tilt_deg()
    fall_t = None
    hold_start = None
    recovered_t = None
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
        else:
            hold_start = None
    return dict(kick=deg, side=side, survived=fall_t is None,
                fall_t=fall_t, max_tilt=max_tilt,
                recovered=recovered_t is not None,
                recovery_s=recovered_t,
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
        print("  толчок %2.0f°%s: политика — выжила=%s, "
              "recovery=%s%s, макс.наклон=%.0f° | пассив — выжила=%s"
              % (deg, "+" if side > 0 else "-",
                 r["survived"], r["recovered"],
                 (" %.2f с" % r["recovery_s"]) if r["recovered"] else "",
                 r["max_tilt"], p["survived"]))
    surv = sum(r["survived"] for r, _ in rows)
    rec = sum(r["recovered"] for r, _ in rows)
    # активное восстановление: политика восстановилась там, где пассив
    # не выжил ИЛИ наклон до восстановления был > 15° (пассив такое не
    # держит — это уже видно по строкам выше)
    active = sum(1 for r, p in rows
                 if r["recovered"] and ((not p["survived"])
                                        or r["max_tilt"] > 15.0))
    rec_times = [r["recovery_s"] for r, _ in rows if r["recovered"]]
    print("  ИТОГ: выжила %d/%d, восстановилась %d/%d "
          "(активно: %d), ср. recovery %s"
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