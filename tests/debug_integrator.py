"""Стоит ли тело с зафиксированными суставами: влияние интегратора и шага."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

def stand_time(integrator, timestep, solref, iters, seconds=10.0):
    env = EvaBodyEnv()
    env.model.opt.integrator = int(integrator)
    env.model.opt.timestep = timestep
    env.model.opt.iterations = iters
    # contacts stiffness
    env.model.geom_solref[:] = solref
    env.reset(True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    n = int(seconds / timestep)
    for i in range(n):
        env.step(1)
        if env.is_fallen():
            return env.data.time
    return seconds

cases = [
    ("Euler 120Hz solref0.02 it100", mujoco.mjtIntegrator.mjINT_EULER, 1/120, [0.02, 1.0], 100),
    ("Euler 240Hz solref0.01 it100", mujoco.mjtIntegrator.mjINT_EULER, 1/240, [0.01, 1.0], 100),
    ("imprFast 120Hz solref0.01 it100", mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 1/120, [0.01, 1.0], 100),
    ("imprFast 240Hz solref0.005 it200", mujoco.mjtIntegrator.mjINT_IMPLICITFAST, 1/240, [0.005, 1.0], 200),
    ("RK4 120Hz solref0.01 it100", mujoco.mjtIntegrator.mjINT_RK4, 1/120, [0.01, 1.0], 100),
    ("Implicit 120Hz solref0.01 it100", mujoco.mjtIntegrator.mjINT_IMPLICIT, 1/120, [0.01, 1.0], 100),
]
for name, integ, ts, solref, iters in cases:
    t = stand_time(integ, ts, solref, iters)
    print(f"{name}: stood {t:.1f}s")