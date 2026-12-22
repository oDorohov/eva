"""Проверка направления усилия привода лодыжки."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

IDX = {n: i for i, n in enumerate(JOINT_NAMES)}
env = EvaBodyEnv()
env.reset(True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(120)

# команда -0.5 на правую лодыжку, остальные 0
t = np.zeros(len(JOINT_NAMES))
t[IDX["ankle_r"]] = -0.5
env.set_targets(t)
act_id = [a for a in env._act]
print("act id ankle_r:", env._act[IDX["ankle_r"]])
print("ctrl:", env.data.ctrl[env._act[IDX["ankle_r"]]])

mujoco.mj_forward(env.model, env.data)
q0 = env.joint_angles()[IDX["ankle_r"]]
env.step(1)
q1 = env.joint_angles()[IDX["ankle_r"]]
dof = env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ankle_r")]
print(f"ankle_r q: {np.degrees(q0):+.2f} -> {np.degrees(q1):+.2f} deg")
print("qfrc_actuator on that dof:", env.data.qfrc_actuator[dof])
print("qfrc_bias (gravity) on that dof:", env.data.qfrc_bias[dof])
print("qacc:", env.data.qacc[dof])
print("actuator_force:", env.data.actuator_force[env._act[IDX["ankle_r"]]])
# transmission check
tr = env.model.actuator_trntype[env._act[IDX["ankle_r"]]]
print("trntype:", tr, "(should be", mujoco.mjtTrn.mjTRN_JOINT, ")")
trid = env.model.actuator_trnid[env._act[IDX["ankle_r"]]]
print("trnid:", trid)