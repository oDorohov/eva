"""Чистый эксперимент: знак влияния лодыжки/бёдер на ускорение COM."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

IDX = {n: i for i, n in enumerate(JOINT_NAMES)}


def com(env):
    return env.data.subtree_com[0].copy()


def lean(env):
    p = env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")]
    c = env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "chest")]
    d = c - p
    d /= np.linalg.norm(d)
    return np.arctan2(d[0], d[2])


def experiment(joint, value, seconds=0.8):
    """Из состояния покоя: подаём постоянную команду и меряем дрейф COM и наклон."""
    env = EvaBodyEnv()
    env.reset(True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(60)  # устоялось
    c0 = com(env)
    l0 = lean(env)
    t = np.zeros(len(JOINT_NAMES))
    t[IDX[joint]] = value
    env.set_targets(t)
    env.step(int(seconds * 120))
    c1 = com(env)
    l1 = lean(env)
    return c1[0] - c0[0], np.degrees(l1 - l0)


print("=== Влияние constante-команды на COM_x и наклон за 0.8с ===")
for joint, val in [
    ("ankle_r", +0.3), ("ankle_r", -0.3),
    ("ankle_l", +0.3), ("ankle_l", -0.3),
    ("hip_flex_r", +0.3), ("hip_flex_r", -0.3),
    ("hip_flex_l", +0.3), ("hip_flex_l", -0.3),
    ("knee_r", +0.3), ("knee_r", -0.3),
]:
    dx, dlean = experiment(joint, val)
    print(f"{joint:>12} = {val:+.1f}:  dCOM_x = {dx:+.4f} m,  dlean = {dlean:+.2f} deg")