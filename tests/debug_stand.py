"""Диагностика: скольжение стоп и насыщение приводов при стоянии."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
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


env = EvaBodyEnv()
env.reset(True)
fr = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "foot_r")
prev = 0.0
for i in range(480):
    f, l = lean(env)
    fd = f - prev
    prev = f
    t = np.zeros(len(JOINT_NAMES))
    ank = np.clip(60 * f + 200 * fd, -0.5, 0.5)
    for s in ("r", "l"):
        t[IDX[f"ankle_{s}"]] = ank
        t[IDX[f"hip_flex_{s}"]] = np.clip(-25 * f, -0.4, 0.4)
    env.set_targets(t)
    env.step(1)
    if i in (60, 120, 180, 240, 300, 360, 420, 479):
        com = env.data.subtree_com[0]
        ank_q_deg = np.degrees(env.joint_angles()[IDX["ankle_r"]])
        print(f"t={env.data.time:.1f} lean={np.degrees(f):+.1f} "
              f"com_x={com[0]:+.3f} foot_x={env.data.xpos[fr][0]:+.3f} "
              f"foot_z={env.data.xpos[fr][2]:.3f} ank_cmd={ank:+.2f} ank_q={ank_q_deg:+.1f}")