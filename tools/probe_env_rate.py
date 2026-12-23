"""Зонд: скорость шага среды — отдельно mujoco и с политикой."""
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402
from train.ppo import ActorCritic, action_to_targets  # noqa: E402
from train.stages import EpisodeState, initial_pose, step_reward  # noqa: E402


def main():
    env = EvaBodyEnv()
    env.reset(stand=True)
    tgt = np.zeros(65)
    env.set_targets(tgt)
    t0 = time.perf_counter()
    for _ in range(2000):
        env.step(1)
    r1 = 2000 / (time.perf_counter() - t0)
    pol = ActorCritic()
    env.reset(stand=True)
    ep = initial_pose(0, env)
    t0 = time.perf_counter()
    n = 0
    while time.perf_counter() - t0 < 3.0:
        o = env.observation()
        with torch.no_grad():
            a, _, _ = pol.act(o)
        env.set_targets(action_to_targets(a, env.joint_lo, env.joint_hi))
        env.step(1)
        step_reward(0, env, ep)
        n += 1
        if env.is_fallen():
            ep = initial_pose(0, env)
    r2 = n / 3.0
    print(f"mujoco-only {r1:.0f} steps/s; с политикой {r2:.0f} steps/s")


if __name__ == "__main__":
    main()