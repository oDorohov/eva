"""EVA — preview of the goal-conditioned whole-body motor policy.

The viewer runs a deterministic policy against a sampled procedural pose
goal. R resets the physical body and samples the next goal.
"""
from __future__ import annotations

import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402
from train.goals import sample_pose_goal  # noqa: E402
from train.ppo import (ARCHITECTURE_VERSION, HISTORY_LEN,
                       HISTORY_FRAME_DIM, ActorCritic, action_to_targets,
                       push_history)  # noqa: E402
from train.stages import initial_pose  # noqa: E402


def latest_ckpt() -> str:
    runs = sorted(glob.glob(os.path.join(HERE, "..", "runs", "2026*")))
    if not runs:
        raise SystemExit("нет прогонов в runs/")
    cks = sorted(glob.glob(os.path.join(runs[-1], "ckpts", "ckpt_*.pt")),
                 key=os.path.getmtime)
    if not cks:
        raise SystemExit(f"нет чекпоинтов в {runs[-1]}")
    return cks[-1]


def main() -> int:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else latest_ckpt()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if ck.get("policy") is None:
        raise SystemExit(f"в {ckpt} нет policy-векторов")
    if ck.get("architecture") != ARCHITECTURE_VERSION:
        raise SystemExit(
            "чекпоинт несовместим с текущей архитектурой: "
            f"ожидалась {ARCHITECTURE_VERSION}, "
            f"получена {ck.get('architecture')!r}")
    policy = ActorCritic()
    policy.load_state_dict({k: torch.as_tensor(v)
                            for k, v in ck["policy"].items()})
    policy.eval()
    print("чекпоинт: %s (update %s, stage %s)"
          % (os.path.basename(ckpt), ck.get("update"), ck.get("stage")),
          flush=True)

    env = EvaBodyEnv()
    stage = int(ck.get("stage", 0))
    rng = np.random.default_rng(int(ck.get("seed", 0)) + 9109)
    history = np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)
    episode_index = 0
    goal_family = ""
    goal = None
    t0 = time.monotonic()

    def reset_episode():
        nonlocal episode_index, goal_family, goal, t0
        initial_pose(stage, env)
        goal, goal_family = sample_pose_goal(env, rng, episode_index)
        history.fill(0.0)
        episode_index += 1
        t0 = time.monotonic()

    reset_episode()
    r_on, l_on = env.feet_on_floor()
    print("старт: таз=%.3f м, наклон=%.1f°, стопы=(%s, %s), цель=%s"
          % (env.pelvis_height(), env.trunk_tilt_deg(),
             r_on, l_on, goal_family), flush=True)

    last_tel = time.monotonic()

    # трекинг «максимумов»: до какой амплитуды модель доводит суставы
    nj = len(env._jaddr)
    max_abs_action = np.zeros(nj)
    q_min = np.full(nj, np.inf)
    q_max = np.full(nj, -np.inf)

    def track(action):
        nonlocal q_min, q_max
        max_abs_action[:] = np.maximum(
            max_abs_action, np.abs(np.asarray(action, dtype=float)))
        q = np.array([env.data.qpos[a] for a in env._jaddr])
        q_min = np.minimum(q_min, q)
        q_max = np.maximum(q_max, q)

    def max_report():
        travel = np.degrees(q_max - q_min)
        top = np.argsort(-max_abs_action)[:5]
        parts = ["j%d: |a|max=%.2f ход=%.0f°"
                 % (j, max_abs_action[j], travel[j]) for j in top]
        return "  ".join(parts)

    def key_callback(keycode):
        if keycode == ord("R"):
            reset_episode()

    print("R — новая процедурная цель и сброс; Esc — выход.", flush=True)
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      key_callback=key_callback) as viewer:
        while viewer.is_running():
            target_t = time.monotonic() - t0
            guard = 0
            while env.data.time < target_t and guard < 240:
                obs = env.observation()
                action, _, _ = policy.act(
                    obs, goal, history, deterministic=True)
                track(action)
                env.set_targets(action_to_targets(
                    action, env.joint_lo, env.joint_hi))
                mujoco.mj_step(env.model, env.data)
                history[:] = push_history(history, obs, action)
                guard += 1
                if not (np.isfinite(env.data.qpos).all()
                        and np.isfinite(env.data.qvel).all()):
                    print("NaN в симуляции — сброс позы и новая цель",
                          flush=True)
                    reset_episode()
                    break
            viewer.sync()
            now = time.monotonic()
            if now - last_tel >= 2.0:  # телеметрия + максимумы
                last_tel = now
                r_on, l_on = env.feet_on_floor()
                print("t=%.1f с  таз=%.3f м  наклон=%.0f°  fallen=%s  "
                      "стопы=(%s, %s)  goal=%s"
                      % (env.data.time, env.pelvis_height(),
                         env.trunk_tilt_deg(), env.is_fallen(),
                         r_on, l_on, goal_family), flush=True)
                print("максимумы: " + max_report(), flush=True)
    print("итог по суставам: " + max_report(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
