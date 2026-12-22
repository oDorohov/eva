"""Изолированная проверка set_targets -> ctrl."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sim.env import EvaBodyEnv, JOINT_NAMES

env = EvaBodyEnv()
env.reset(True)
print("joint_lo:", np.round(np.degrees(env.joint_lo), 1))
print("joint_hi:", np.round(np.degrees(env.joint_hi), 1))
t = np.zeros(len(JOINT_NAMES))
t[4] = -0.5
print("t[4] =", t[4])
env.set_targets(t)
print("ctrl right after set:", env.data.ctrl[env._act[4]])
env.step(1)
print("ctrl after step:", env.data.ctrl[env._act[4]])
env.set_targets({JOINT_NAMES[4]: -0.3})
print("ctrl after dict set:", env.data.ctrl[env._act[4]])
print("actuator ctrlrange:", env.model.actuator_ctrllrange[env._act[4]])