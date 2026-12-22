"""Подбор增益 рефлекс-регулятора равновесия для стояния.

Сетка по (kp, kd) лодыжек + hip-стратегия; критерий — время простоя.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import itertools
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


def lean(env):
    p = env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
    c = env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "chest")]
    d = c - p
    d /= np.linalg.norm(d)
    return np.arctan2(d[0], d[2]), np.arctan2(d[1], d[2])


def run(kp_a, kd_a, kp_h, seconds=8.0, disturb=0.0):
    env = EvaBodyEnv()
    env.reset(True)
    prev_f = 0.0
    n = int(seconds * 120)
    fell_at = None
    for i in range(n):
        f, l = lean(env)
        fd = f - prev_f
        prev_f = f
        t = np.zeros(len(JOINT_NAMES))
        ank = np.clip(kp_a * f + kd_a * fd, -0.6, 0.6)
        hip = np.clip(-kp_h * f, -0.4, 0.4)  # знак: наклон вперёд -> hip тянет назад
        for s, sgn in (("r", 1.0), ("l", -1.0)):
            t[IDX[f"ankle_{s}"]] = ank
            t[IDX[f"hip_flex_{s}"]] = hip
            t[IDX[f"hip_abd_{s}"]] = np.clip(-15.0 * l * sgn, -0.3, 0.3)
        env.set_targets(t)
        if disturb and i == int(1.0 * 120):
            bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "chest")
            env.data.xfrc_applied[bid, :3] = [disturb, 0, 0]
        if disturb and i == int(1.2 * 120):
            env.data.xfrc_applied[:, :3] = 0.0
        env.step(1)
        if fell_at is None and env.is_fallen():
            fell_at = env.data.time
            break
    return fell_at if fell_at is not None else seconds


results = []
for kp_a in (30, 60, 100):
    for kd_a in (5, 15, 40):
        for kp_h in (0, 20, 40):
            t0 = run(kp_a, kd_a, kp_h, seconds=6.0)
            t1 = run(kp_a, kd_a, kp_h, seconds=6.0, disturb=100.0)
            results.append((kp_a, kd_a, kp_h, t0, t1))
            print(f"kp_a={kp_a:3d} kd_a={kd_a:2d} kp_h={kp_h:2d}: "
                  f"stand={t0:.1f}s  after_push={t1:.1f}s")

best = max(results, key=lambda r: min(r[3], r[4]))
print("\nЛУЧШИЙ:", best)