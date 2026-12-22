"""Диагностика: откуда берётся дрейф COM у зафиксированного тела."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

env = EvaBodyEnv()
env.reset(True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
mujoco.mj_forward(env.model, env.data)

com0 = env.data.subtree_com[0].copy()
print("COM at reset:", np.round(com0, 4))
print("qvel at reset (max abs):", np.abs(env.data.qvel).max())
fr = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "foot_r")
fl = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "foot_l")
print("foot_r pos:", np.round(env.data.xpos[fr], 4))
print("foot_l pos:", np.round(env.data.xpos[fl], 4))
# низ стопы
for b in (fr, fl):
    print("foot geom zmin approx:", round(env.data.xpos[b][2] - 0.045, 4))

print("\n--- drift trace (joints locked) ---")
for i in range(12):
    env.step(30)
    com = env.data.subtree_com[0]
    print(f"t={env.data.time:.2f} com=({com[0]:+.4f},{com[1]:+.4f},{com[2]:.3f}) "
          f"foot_r_x={env.data.xpos[fr][0]:+.4f} pelvis_qvel_max={np.abs(env.data.qvel[:6]).max():.4f}")