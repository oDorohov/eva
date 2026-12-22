"""Влияние жёсткости приводов на пассивную устойчивость (суставы 'заклеены')."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sim.env import EvaBodyEnv, JOINT_NAMES

def stand_time(kp_scale, seconds=12.0):
    env = EvaBodyEnv()
    env.reset(True)
    env.model.actuator_gainprm[:, 0] *= kp_scale
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    n = int(seconds * 120)
    for i in range(n):
        env.step(1)
        if env.is_fallen():
            return env.data.time
    return seconds

for kp in (1, 2, 4, 8, 16):
    t = stand_time(kp)
    print(f"kp x{kp}: stood {t:.1f}s")