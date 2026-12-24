"""Зонд: насколько фактические углы выходят за анатомические пределы.

Сценарии:
  A. Стatically: все цели = верхний предел, стоя на полу, 5 с.
  B. Динамически: цели качаются между lo и hi с периодом 0.5 с, 5 с.
  C. Под нагрузкой: все цели = hi, плюс толчок qvel всем суставам в сторону hi.
Меряем max(angles - hi) и max(lo - angles) в градусах по каждому суставу.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

FPS = 120


def viol(env):
    a = env.joint_angles()
    return np.maximum(env.joint_lo - a, 0), np.maximum(a - env.joint_hi, 0)


def report(tag, lo_v, hi_v):
    worst = np.argsort(-(lo_v + hi_v))[:8]
    print(f"\n[{tag}] суммарный перелёт: {np.degrees((lo_v + hi_v).sum()):.2f}°")
    for i in worst:
        s = np.degrees(lo_v[i] + hi_v[i])
        if s > 0.05:
            print(f"  {JOINT_NAMES[i]:22s} lo:{np.degrees(lo_v[i]):+.2f}° "
                  f"hi:{np.degrees(hi_v[i]):+.2f}°")


def main():
    env = EvaBodyEnv()
    n = len(JOINT_NAMES)

    # A. статически к верхнему пределу
    env.reset(stand=True)
    t = env.joint_hi.copy()
    env.set_targets(t)
    lo_v = hi_v = np.zeros(n)
    for _ in range(int(5 * FPS) // 60):
        env.step(60)
        l, h = viol(env)
        lo_v, hi_v = np.maximum(lo_v, l), np.maximum(hi_v, h)
    report("A: все цели = hi, 5 c", lo_v, hi_v)

    # B. динамика: качели lo<->hi
    env.reset(stand=True)
    lo_v = hi_v = np.zeros(n)
    phase = 0
    for _ in range(int(5 * FPS) // 60):
        for _ in range(12):  # 0.1 с
            phase += 1
            frac = 0.5 + 0.5 * np.sin(2 * np.pi * phase / 60)
            env.set_targets(env.joint_lo + frac * (env.joint_hi - env.joint_lo))
            env.step(1)
        l, h = viol(env)
        lo_v, hi_v = np.maximum(lo_v, l), np.maximum(hi_v, h)
    report("B: качели lo<->hi, 5 c", lo_v, hi_v)

    # C. под нагрузкой: цели = hi + толчок в сторону hi
    env.reset(stand=True)
    env.set_targets(env.joint_hi.copy())
    env.step(int(2 * FPS))
    for d in env._jvel:
        env.data.qvel[d] += 8.0  # сильный толчок в сторону роста угла
    lo_v = hi_v = np.zeros(n)
    for _ in range(int(3 * FPS) // 60):
        env.step(60)
        l, h = viol(env)
        lo_v, hi_v = np.maximum(lo_v, l), np.maximum(hi_v, h)
    report("C: толчок qvel +8 рад/с к hi, 3 c", lo_v, hi_v)


if __name__ == "__main__":
    main()