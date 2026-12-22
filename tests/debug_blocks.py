"""Что блокирует hip_abd и shoulder_flex? Список контактов + траектории."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES


def geom_name(env, gid):
    return mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid)


def contacts_involving(env, *body_names):
    ids = {mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, b) for b in body_names}
    out = []
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        if c.geom1 in ids or c.geom2 in ids:
            out.append((geom_name(env, c.geom1), geom_name(env, c.geom2), round(c.dist, 4)))
    return out


# --- hip_abd_r ---
print("=== hip_abd_r: траектория и контакты ===")
env = EvaBodyEnv()
env.reset(stand=True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(30)
i = JOINT_NAMES.index("hip_abd_r")
t = np.zeros(len(JOINT_NAMES))
t[i] = 0.314  # +18 deg
env.set_targets(t)
for s in range(6):
    env.step(int(0.25 * 120))
    q = env.joint_angles()[i]
    aid = [a for a in env._act if env.model.actuator_trnid[a, 0] == env.model.jnt_autoname.index(i)] if False else None
    # привod через имя
    jid = env.model.jnt_autoname.index(i) if hasattr(env.model, "jnt_autoname") else None
    print(f"t={env.data.time:.2f} q={np.degrees(q):+.2f}° contacts(thigh_r,pelvis,thigh_l,foot_r): {contacts_involving(env, 'thigh_r', 'pelvis', 'thigh_l', 'foot_r')}")

# привод: найти actuator id для hip_abd_r
jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "hip_abd_r")
aid = [a for a in range(env.model.nu) if env.model.actuator_trnid[a, 0] == jid][0]
print(f"\nactuator id={aid}, ctrl={env.data.ctrl[aid]:.3f}, qfrc_act={env.data.qfrc_actuator[env._jvel[jid]]:.2f}")
print(f"jnt_range={env.model.jnt_range[jid]}, ctrlrange={env.model.actuator_ctrlrange[aid]}")

# --- shoulder_flex_r ---
print("\n=== shoulder_flex_r: траектория и контакты ===")
env.reset(stand=True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(30)
i = JOINT_NAMES.index("shoulder_flex_r")
t = np.zeros(len(JOINT_NAMES))
t[i] = 1.52  # +87 deg
env.set_targets(t)
for s in range(6):
    env.step(int(0.25 * 120))
    q = env.joint_angles()[i]
    print(f"t={env.data.time:.2f} q={np.degrees(q):+.2f}° contacts(upperarm_r,chest,pelvis): {contacts_involving(env, 'upperarm_r', 'chest', 'pelvis')}")

# --- hip_abd без Feet (тело в воздухе, без контакта с полом) ---
print("\n=== hip_abd_r в воздухе (тело поднято, приводы вкл) ===")
env.reset(stand=True)
adr = env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
env.data.qpos[adr + 2] = 1.1  # стопы над полом
mujoco.mj_forward(env.model, env.data)
i = JOINT_NAMES.index("hip_abd_r")
t = np.zeros(len(JOINT_NAMES))
t[i] = 0.314
env.set_targets(t)
for s in range(6):
    env.step(int(0.25 * 120))
    print(f"t={env.data.time:.2f} q={np.degrees(env.joint_angles()[i]):+.2f}°")