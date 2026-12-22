"""Точная диагностика: все контакты по именам + силы приводов."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES


def all_contacts(env):
    out = []
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        g1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
        g2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
        out.append(f"{g1}|{g2} d={c.dist:.4f}")
    return out


# --- hip_abd_r ---
print("=== hip_abd_r ===")
env = EvaBodyEnv()
env.reset(stand=True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(30)
jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abd_r")
aid = [a for a in range(env.model.nu) if env.model.actuator_trnid[a, 0] == jid][0]
vadr = env._jvel[jid]
print(f"joint id={jid} vadr={vadr} actuator id={aid}")
print(f"gainprm={env.model.actuator_gainprm[aid]}, biasprm={env.model.actuator_biasprm[aid]}, gear={env.model.actuator_gear[aid]}")
i = JOINT_NAMES.index("hip_abd_r")
t = np.zeros(len(JOINT_NAMES))
t[i] = 0.314
env.set_targets(t)
for s in range(4):
    env.step(int(0.25 * 120))
    q = env.joint_angles()[i]
    print(f"t={env.data.time:.2f} q={np.degrees(q):+.2f}° ctrl={env.data.ctrl[aid]:.3f} "
          f"qfrc_act[vadr]={env.data.qfrc_actuator[vadr]:+.2f} contacts={all_contacts(env)}")

# --- shoulder_flex_r ---
print("\n=== shoulder_flex_r ===")
env.reset(stand=True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(30)
jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder_flex_r")
aid = [a for a in range(env.model.nu) if env.model.actuator_trnid[a, 0] == jid][0]
i = JOINT_NAMES.index("shoulder_flex_r")
t = np.zeros(len(JOINT_NAMES))
t[i] = 1.52
env.set_targets(t)
ub = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "upperarm_r")
hb = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "head") if mujoco.mj_name2id(
    env.model, mujoco.mjtObj.mjOBJ_BODY, "head") >= 0 else None
for s in range(4):
    env.step(int(0.25 * 120))
    q = env.joint_angles()[i]
    print(f"t={env.data.time:.2f} q={np.degrees(q):+.2f}° upperarm_x={np.round(env.data.xpos[ub],3)} "
          f"head_x={np.round(env.data.xpos[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, 'neck')],3)} "
          f"contacts={all_contacts(env)}")