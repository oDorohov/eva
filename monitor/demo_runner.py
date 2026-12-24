"""Deterministic demo runner for goal-conditioned whole-body checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import numpy as np  # noqa: E402

from monitor.trainer import (EPISODE_MAX_S, FPS, PUBLISH_HZ,
                             StubPolicy)
from sim.env import EvaBodyEnv  # noqa: E402
from train.stages import STAGE_NAMES, initial_pose, step_reward  # noqa: E402
from train.goals import sample_pose_goal, start_pose_episode, pose_step_reward  # noqa: E402
from train.ppo import (ARCHITECTURE_VERSION, HISTORY_LEN, HISTORY_FRAME_DIM,
                       ActorCritic, action_to_targets, push_history)  # noqa: E402


def run_demo(ckpt_path: str, bus_name: str | None = None,
             trace_steps: int | None = None, realtime: bool = False):
    """Run a checkpoint deterministically; return qpos hashes for tests."""
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    seed = int(ck.get("seed", 0))
    stage = int(ck.get("stage", 0))
    env = EvaBodyEnv()
    from monitor.bus import FrameBus, SRC_DEMO
    bus = FrameBus(name=bus_name, create=False) if bus_name else None
    trace = []
    steps = 0
    ep = 0
    reward = 0.0
    rng = np.random.default_rng(seed + 9109)
    is_learned = ck.get("policy") is not None
    if is_learned:
        if ck.get("architecture") != ARCHITECTURE_VERSION:
            raise ValueError(
                f"checkpoint architecture must be {ARCHITECTURE_VERSION}; "
                f"got {ck.get('architecture')!r}")
        net = ActorCritic()
        net.load_state_dict({k: torch.as_tensor(v)
                             for k, v in ck["policy"].items()})
        net.eval()
        initial_pose(stage, env)
        ep_t0 = env.data.time
        goal, family = sample_pose_goal(env, rng, ep)
        goal_ep = start_pose_episode(env, goal, family)
        history = np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)
    else:
        policy = StubPolicy(seed)
        env.reset(stand=True)
        ep_t0 = env.data.time
        goal = policy.new_episode_goal(env)
        env.set_targets(goal)

    wall0 = time.perf_counter()
    while trace_steps is None or steps < trace_steps:
        if is_learned:
            obs = env.observation()
            action, _, _ = net.act(obs, goal, history, deterministic=True)
            targets = action_to_targets(action, env.joint_lo, env.joint_hi)
        else:
            obs = None
            action = None
            targets = goal
        env.set_targets(targets)
        env.step(1)
        steps += 1
        if is_learned:
            history = push_history(history, obs, action)
            step_r, info = pose_step_reward(env, goal_ep)
            reward += step_r
            fallen = info["fallen"]
            episode_done = fallen or env.data.time - ep_t0 >= 10.0
        else:
            fallen = env.is_fallen()
            episode_done = fallen or env.data.time - ep_t0 >= EPISODE_MAX_S[
                STAGE_NAMES[stage]]
        if realtime:
            target_time = wall0 + steps / FPS
            lag = target_time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        if trace_steps is not None:
            trace.append(hashlib.sha1(env.data.qpos.tobytes()).hexdigest())
        if bus is not None and steps % (FPS // PUBLISH_HZ) == 0:
            bus.publish(env.data.qpos.copy(), env.data.qvel.copy(),
                        time.monotonic(), reward, stage, SRC_DEMO, ep)
        if episode_done:
            ep += 1
            if is_learned:
                initial_pose(stage, env)
                ep_t0 = env.data.time
                goal, family = sample_pose_goal(env, rng, ep)
                goal_ep = start_pose_episode(env, goal, family)
                history.fill(0.0)
            else:
                env.reset(stand=True)
                ep_t0 = env.data.time
                goal = policy.demo_goal if policy.demo_goal is not None else goal
                env.set_targets(goal)
            reward = 0.0
            ep_t0 = env.data.time
    if bus is not None:
        bus.close()
    return trace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bus", default=None)
    ap.add_argument("--trace", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--realtime", action="store_true",
                    help="темп реального времени (120 Гц wall-clock)")
    a = ap.parse_args()
    steps = a.trace or (int(a.seconds * FPS) if a.seconds else None)
    tr = run_demo(a.ckpt, a.bus, steps, realtime=a.realtime)
    if tr:
        print("demo trace sha1[0..2]:", tr[0], tr[1], tr[2])
    return 0


if __name__ == "__main__":
    sys.exit(main())
