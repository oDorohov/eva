"""Probe: how hard does the policy actually drive the body?"""
from __future__ import annotations
import sys
sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np
import torch

from sim.env import EvaBodyEnv
from train.stages import initial_pose
from train.goals import sample_pose_goal, start_pose_episode, pose_step_reward
from train.ppo import (ARCHITECTURE_VERSION, HISTORY_LEN, HISTORY_FRAME_DIM,
                       ActorCritic, action_to_targets, push_history)

CK = sys.argv[1]
STEPS = 1200

ck = torch.load(CK, map_location="cpu", weights_only=False)
env = EvaBodyEnv()
net = ActorCritic()
net.load_state_dict({k: torch.as_tensor(v) for k, v in ck["policy"].items()})
net.eval()
rng = np.random.default_rng(int(ck.get("seed", 0)) + 9109)

initial_pose(0, env)
ep_t0 = env.data.time
goal, family = sample_pose_goal(env, rng, 0)
goal_ep = start_pose_episode(env, goal, family)
history = np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)

acts, qposes, roots = [], [], []
prev_t = None
for s in range(STEPS):
    obs = env.observation()
    action, _, _ = net.act(obs, goal, history, deterministic=True)
    a = np.asarray(action, dtype=float)
    acts.append(a)
    targets = action_to_targets(a, env.joint_lo, env.joint_hi)
    env.set_targets(targets)
    env.step(1)
    history = push_history(history, obs, action)
    qa = env.model.jnt_qposadr[0:1]
    qposes.append(env.data.qpos.copy())
    roots.append(env.data.qpos[:3].copy())
    step_r, info = pose_step_reward(env, goal_ep)
    if info["fallen"] or env.data.time - ep_t0 >= 10.0:
        initial_pose(0, env)
        ep_t0 = env.data.time
        goal, family = sample_pose_goal(env, rng, s + 1)
        goal_ep = start_pose_episode(env, goal, family)
        history.fill(0.0)

acts = np.array(acts)            # (S, 65)
qposes = np.array(qposes)        # (S, nq)
roots = np.array(roots)

print(f"checkpoint: {CK}")
print(f"steps: {len(acts)}, joints: {acts.shape[1]}")
print()
print("=== ACTIONS (normalized [-1,1]) ===")
print(f"|action| mean per step: {np.abs(acts).mean(axis=1).mean():.3f}")
print(f"|action| max per step:  {np.abs(acts).max(axis=1).mean():.3f}")
print(f"per-joint |action| averaged over steps: mean={np.abs(acts).mean():.3f} "
      f"max joint={np.abs(acts).mean(axis=0).max():.3f}")
print(f"action change between consecutive steps: mean|dA|={np.abs(np.diff(acts,axis=0)).mean():.3f}")
print()
print("=== JOINT TARGETS vs ACTUAL (deg) ===")
# joint qpos addresses
jaddrs = [env.model.jnt_qposadr[i] for i in range(env.model.njnt)]
qp = qposes[:, jaddrs]           # (S, njnt) joint positions
span = qp.max(axis=0) - qp.min(axis=0)
per_step = np.abs(np.diff(qp, axis=0))
print(f"joint travel range over episode: mean={np.degrees(span).mean():.1f} deg, "
      f"median={np.degrees(np.median(span)):.1f} deg, max={np.degrees(span.max()):.1f} deg")
print(f"per-step joint change: mean={np.degrees(per_step).mean(axis=1).mean():.2f} deg/step, "
      f"p95={np.percentile(np.degrees(per_step.mean(axis=1)),95):.2f} deg/step")
top = np.argsort(-np.degrees(span))[:8]
print("most-moved joints (travel range deg):")
for j in top:
    print(f"  joint {j}: {np.degrees(span[j]):.1f} deg")
print()
print("=== ROOT MOTION ===")
z = roots[:, 2]
xy = np.hypot(roots[:, 0] - roots[0, 0], roots[:, 1] - roots[0, 1])
print(f"root height z: min={z.min():.2f} max={z.max():.2f} (range {z.max()-z.min():.2f} m)")
print(f"root xy travel from start: mean={xy.mean():.2f} m, max={xy.max():.2f} m")