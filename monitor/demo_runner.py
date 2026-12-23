"""EVA — monitoring, demo runner (этап 3.0.5).

Процесс демонстрации checkpoint'а без exploration-шума: детерминированная
политика (noise=0, цель эпизода из seed checkpoint'а), 1 среда, снимки
в отдельный demo-bus (30 Гц). Обучение при этом не прерывается.

Запуск:  python monitor/demo_runner.py --ckpt PATH --bus NAME
Трассировка для теста детерминизма:  --trace N  (печать хешей qpos).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import numpy as np  # noqa: E402

from monitor.trainer import (EPISODE_MAX_S, FPS, PUBLISH_HZ, STAGE,  # noqa: E402
                             StubPolicy)
from sim.env import EvaBodyEnv  # noqa: E402


def run_demo(ckpt_path: str, bus_name: str | None = None,
             trace_steps: int | None = None, realtime: bool = False):
    """Прогнать детерминированное демо; вернуть trace (список хешей qpos).

    realtime=True: шаг с темпом реального времени (120 Гц wall-clock),
    чтобы демо можно было рассматривать в вьюере, а не мельком.
    """
    import torch
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    seed = int(ck.get("seed", 0))
    policy = StubPolicy(seed)
    env = EvaBodyEnv()
    env.reset(stand=True)
    goal = policy.new_episode_goal(env)
    env.set_targets(goal)
    from monitor.bus import FrameBus, SRC_DEMO
    bus = FrameBus(name=bus_name, create=False) if bus_name else None
    trace = []
    steps = 0
    ep = 0
    reward = 0.0
    t0 = env.data.time
    wall0 = time.perf_counter()
    while trace_steps is None or steps < trace_steps:
        env.step(1)
        steps += 1
        if realtime:
            target = wall0 + steps / FPS
            lag = target - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        reward += 1.0 / FPS
        if trace_steps is not None:
            trace.append(hashlib.sha1(env.data.qpos.tobytes()).hexdigest())
        if bus is not None and steps % (FPS // PUBLISH_HZ) == 0:
            bus.publish(env.data.qpos.copy(), env.data.qvel.copy(),
                        time.monotonic(), reward, STAGE, SRC_DEMO, ep)
        t = env.data.time - t0
        if env.is_fallen() or t >= EPISODE_MAX_S:
            ep += 1
            env.reset(stand=True)
            goal = policy.demo_goal if policy.demo_goal is not None else goal
            env.set_targets(goal)
            reward = 0.0
            t0 = env.data.time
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