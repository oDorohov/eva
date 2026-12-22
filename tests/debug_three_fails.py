"""Диагностика трёх провалов тестов."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

env = EvaBodyEnv()

# 1. параметры приводов и суставов
print("=== actuator/joint table ===")
for i in range(env.model.nu):
    jid = env.model.actuator_trnid[i, 0]
    jname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    kp = env.model.actuator_gainprm[i, 0]
    lo = env.model.jnt_range[jid, 0]
    hi = env.model.jnt_range[jid, 1]
    crlo = env.model.actuator_ctrlrange[i, 0] if env.model.actuator_ctrlrange[i].size else float('nan')
    crhi = env.model.actuator_ctrlrange[i, 1] if env.model.actuator_ctrlrange[i].size else float('nan')
    print(f"{jname:>16}: range=[{lo:+.3f},{hi:+.3f}] ctrlrange=[{crlo:+.3f},{crhi:+.3f}] kp={kp:.1f}")

# 2. hip_abd / hip_rot отклик
print("\n=== hip_abd_r / hip_rot_r отклик ===")
for name in ("hip_abd_r", "hip_rot_r", "hip_abd_l", "hip_rot_l", "shoulder_flex_r"):
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(30)
    i = JOINT_NAMES.index(name)
    lo, hi = env.joint_lo[i], env.joint_hi[i]
    tgt = lo + 0.7 * (hi - lo)
    q0 = env.joint_angles()[i]
    t = np.zeros(len(JOINT_NAMES))
    t[i] = tgt
    env.set_targets(t)
    env.step(int(1.5 * 120))
    q1 = env.joint_angles()[i]
    print(f"{name:>16}: q0={np.degrees(q0):+.1f}° tgt={np.degrees(tgt):+.1f}° "
          f"q1={np.degrees(q1):+.1f}° ctrl={np.degrees(env.data.ctrl[env._act[env.model.actuator_trnid[JOINT_NAMES.index(name)] if False else 0]]):.1f}")

# 3. затухание после падения
print("\n=== settling after drop ===")
env.reset(stand=True)
adr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
env.data.qpos[adr + 2] = 1.25
env.model.actuator_gainprm[:, 0] = 0.0
mujoco.mj_forward(env.model, env.data)
for s in range(6):
    env.step(60)
    print(f"t={env.data.time:.1f}s v_max={np.abs(env.data.qvel).max():.3f} h={env.pelvis_height():.3f}")