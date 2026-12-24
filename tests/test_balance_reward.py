"""Tests for the dynamic-balance reward channel and the near-fall signal.

Covers: capture point inside/outside the support region, approach and
retreat from the support region, the no-support fallback estimate,
recovery after a tilt, the near-fall distinction between recovering and
still-collapsing states, NaN/Inf freedom over a random rollout, and the
observation/PPO dimension contract.
"""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import mujoco
import numpy as np
import torch

from sim.env import EvaBodyEnv, JOINT_NAMES
from train.ppo import (OBS_DIM, ACT_DIM, GOAL_DIM, HISTORY_LEN,
                       HISTORY_FRAME_DIM, ActorCritic, push_history)
from train.goals import (
    BALANCE_WEIGHT, INSIDE_MARGIN, NEAR_FALL_MARGIN, sample_pose_goal,
    start_pose_episode, pose_step_reward,
)


def _standing_env(settle: int = 24):
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    if settle:
        env.step(settle)
    return env


def _root_dof(env):
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    return env.model.jnt_dofadr[root_id]


def _set_com_velocity(env, vx: float):
    """Impulse the whole-body COM horizontally without stepping physics."""
    env.data.qvel[_root_dof(env)] = vx
    mujoco.mj_forward(env.model, env.data)


def _make_episode(env, seed: int = 0):
    rng = np.random.default_rng(seed)
    goal, family = sample_pose_goal(env, rng, 0)
    return env, goal, start_pose_episode(env, goal, family)


def test_capture_point_inside_support_gives_positive_margin():
    env = _standing_env()
    support = env.support_state()
    assert support["contact_count"] > 0
    assert not support["support_fallback"]
    # Standing with the COM over the feet: the capture point is inside a
    # genuine contact region, so the support is confirmed.
    assert support["support_region_ok"]
    assert support["support_confirmed"]
    assert support["dynamic_margin"] > 0.0
    assert np.isfinite(support["dynamic_margin"])


def test_capture_point_outside_support_gives_negative_margin():
    env = _standing_env()
    # A strong horizontal COM velocity pushes the capture point well past
    # the toe of the support hull.
    _set_com_velocity(env, 1.5)
    support = env.support_state()
    assert support["dynamic_margin"] < 0.0
    assert support["capture_point"][0] > env.data.subtree_com[0][0]


def test_balance_reward_positive_when_approaching_support():
    env, goal, episode = _make_episode(_standing_env())
    # Far outside first, so the next transition moves the capture point
    # back toward (and inside) the support region.
    _set_com_velocity(env, 1.5)
    _, info_out = pose_step_reward(env, episode)
    assert info_out["dynamic_margin_used"] < 0.0
    # Return toward the feet: the margin improves -> positive balance.
    _set_com_velocity(env, 0.0)
    _, info_in = pose_step_reward(env, episode)
    assert info_in["dynamic_margin_used"] > info_out["dynamic_margin_used"]
    assert info_in["reward_components"]["balance"] > 0.0
    # Re-entering the support region pays the one-time bonus.
    assert info_in["reward_components"]["inside_bonus"] > 0.0


def test_balance_reward_negative_when_moving_away_from_support():
    env, goal, episode = _make_episode(_standing_env())
    # Start over the feet (inside), then push the capture point away.
    _set_com_velocity(env, 0.0)
    _, info_in = pose_step_reward(env, episode)
    assert info_in["dynamic_margin_used"] > 0.0
    _set_com_velocity(env, 1.5)
    _, info_out = pose_step_reward(env, episode)
    assert info_out["dynamic_margin_used"] < info_in["dynamic_margin_used"]
    assert info_out["reward_components"]["balance"] < 0.0


def test_fallback_support_not_counted_as_real_recovery():
    env = _standing_env()
    _, goal, episode = _make_episode(env)
    # Leave the danger zone first so the next transition is a recovery.
    _set_com_velocity(env, 1.5)
    _, outside = pose_step_reward(env, episode)
    assert outside["dynamic_margin_used"] < 0.0
    assert episode.recovery_attempts >= 1
    # Pretend the support is the unconfirmed kinematic fallback estimate but
    # the margin reads inside: no inside bonus, no recovery success.
    real_state = env.support_state

    def patched():
        s = dict(real_state())
        s["dynamic_margin"] = 0.05
        s["support_fallback"] = True
        s["support_confirmed"] = False
        return s

    env.support_state = patched
    try:
        _, inside = pose_step_reward(env, episode)
    finally:
        env.support_state = real_state
    assert inside["dynamic_margin_used"] >= INSIDE_MARGIN
    assert inside["support_fallback"]
    assert not inside["support_confirmed"]
    assert inside["reward_components"]["inside_bonus"] == 0.0
    assert episode.recovery_successes == 0
    # The continuous balance signal still works on the fallback estimate.
    assert inside["reward_components"]["balance"] > 0.0
    assert np.isfinite(inside["reward_components"]["balance"])


def test_confirmed_contact_recovery_counts_success():
    env = _standing_env()
    _, goal, episode = _make_episode(env)
    assert env.support_state()["support_confirmed"]
    # Push the capture point into the danger zone, then bring it back onto
    # the real contact region: the recovery is confirmed and counted.
    _set_com_velocity(env, 1.5)
    _, outside = pose_step_reward(env, episode)
    assert outside["dynamic_margin_used"] < NEAR_FALL_MARGIN
    assert episode.recovery_attempts >= 1
    _set_com_velocity(env, 0.0)
    _, inside = pose_step_reward(env, episode)
    assert inside["support_confirmed"]
    assert inside["reward_components"]["inside_bonus"] > 0.0
    assert episode.recovery_successes >= 1


def test_balance_reward_works_in_fallback_mode():
    env = _standing_env()
    # Lift the body: feet leave the floor, support falls back to the
    # kinematic foot segment (a line, not a region).
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr + 2] += 0.25
    mujoco.mj_forward(env.model, env.data)
    support = env.support_state()
    assert support["contact_count"] == 0
    assert support["support_fallback"]
    assert not support["support_confirmed"]

    _, goal, episode = _make_episode(env, seed=2)
    _set_com_velocity(env, 0.0)
    _, base = pose_step_reward(env, episode)
    _set_com_velocity(env, 1.5)
    _, away = pose_step_reward(env, episode)
    _set_com_velocity(env, -0.5)
    _, toward = pose_step_reward(env, episode)
    for info in (base, away, toward):
        assert np.isfinite(info["dynamic_margin_used"])
        assert np.isfinite(info["reward_components"]["balance"])
        # The segment estimate never certifies an inside state.
        assert info["reward_components"]["inside_bonus"] == 0.0
        assert not info["support_confirmed"]
    # Moving the capture point away from the foot segment is penalised,
    # moving back toward it is rewarded: the balance channel stays alive
    # in fallback mode.
    assert away["reward_components"]["balance"] < 0.0
    assert toward["reward_components"]["balance"] > 0.0
    assert episode.recovery_successes == 0


def test_no_support_uses_finite_fallback_estimate_without_nan():
    env = _standing_env()
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    # Raise the body so no foot touches the floor: flight-like phase.
    env.data.qpos[qadr + 2] += 0.25
    mujoco.mj_forward(env.model, env.data)

    support = env.support_state()
    assert support["contact_count"] == 0
    assert support["support_fallback"]
    # The kinematic foot estimate is a segment, not a region: degenerate
    # margin, unconfirmed support.
    assert not support["support_region_ok"]
    assert not support["support_confirmed"]
    assert support["dynamic_margin"] <= 0.0
    assert np.isfinite(support["dynamic_margin"])
    assert np.isfinite(support["support_margin"])
    assert not support["supported"]

    _, goal, episode = _make_episode(env, seed=1)
    reward, info = pose_step_reward(env, episode)
    assert np.isfinite(reward)
    assert all(np.isfinite(v)
               for v in info["reward_components"].values())
    assert np.isfinite(info["dynamic_margin_used"])
    # The legacy stability bonus still reads zero without contact support,
    # but the balance channel keeps a finite signal.
    assert info["stability_score"] == 0.0
    assert info["support_fallback"]


def test_recovery_after_tilt_improves_margin_and_counts_success():
    env, goal, episode = _make_episode(_standing_env())
    # Lean the trunk forward and add horizontal momentum: the capture point
    # leaves the support region (danger zone). The lean stays below the
    # terminal-fall tilt threshold, so the state is recoverable, not fallen.
    for name in JOINT_NAMES:
        if name.startswith(("spine", "chest")):
            i = JOINT_NAMES.index(name)
            env.data.qpos[env._jaddr[i]] = 0.3
    env.data.qvel[_root_dof(env)] = 1.2
    mujoco.mj_forward(env.model, env.data)
    _, tilted = pose_step_reward(env, episode)
    assert not tilted["fallen"]
    tilted_margin = tilted["dynamic_margin_used"]
    assert tilted_margin < 0.0

    # Recover: upright trunk, no horizontal momentum.
    for name in JOINT_NAMES:
        if name.startswith(("spine", "chest")):
            i = JOINT_NAMES.index(name)
            env.data.qpos[env._jaddr[i]] = 0.0
    env.data.qvel[_root_dof(env)] = 0.0
    mujoco.mj_forward(env.model, env.data)
    _, recovered = pose_step_reward(env, episode)

    assert recovered["dynamic_margin_used"] > tilted_margin
    assert recovered["reward_components"]["balance"] > 0.0
    assert np.isfinite(recovered["capture_point_error"])
    if tilted_margin < NEAR_FALL_MARGIN:
        # The attempt was registered and the recovery resolved it.
        assert episode.recovery_attempts >= 1
        assert episode.recovery_successes >= 1


def test_near_fall_distinguishes_recovering_from_collapsing():
    env, goal, episode = _make_episode(_standing_env())
    # Deep danger, still collapsing (margin decreasing).
    _set_com_velocity(env, 1.5)
    _, first = pose_step_reward(env, episode)
    _set_com_velocity(env, 3.0)
    _, collapsing = pose_step_reward(env, episode)
    assert collapsing["near_fall"]
    assert collapsing["danger"] > 0.5
    nf_collapsing = collapsing["reward_components"]["near_fall"]
    assert nf_collapsing < 0.0

    # Same danger zone, but the margin is improving (recovering).
    env2, goal2, episode2 = _make_episode(_standing_env())
    _set_com_velocity(env2, 3.0)
    _, first2 = pose_step_reward(env2, episode2)
    _set_com_velocity(env2, 1.5)
    _, recovering = pose_step_reward(env2, episode2)
    assert recovering["near_fall"]
    nf_recovering = recovering["reward_components"]["near_fall"]
    # Recovering in danger is penalised less than collapsing in danger,
    # and the signal never becomes positive (falling stays unprofitable).
    assert nf_recovering > nf_collapsing
    assert nf_recovering < 0.0


def test_near_fall_never_positive_outside_danger():
    env, goal, episode = _make_episode(_standing_env())
    _set_com_velocity(env, 0.0)
    _, info = pose_step_reward(env, episode)
    assert not info["near_fall"]
    assert info["danger"] == 0.0
    assert info["reward_components"]["near_fall"] == 0.0


def test_reward_components_sum_to_total_over_random_rollout():
    env = _standing_env(settle=0)
    rng = np.random.default_rng(7)
    goal, family = sample_pose_goal(env, rng, 0)
    episode = start_pose_episode(env, goal, family)
    total = 0.0
    for _ in range(150):
        action = rng.uniform(-1.0, 1.0, size=ACT_DIM)
        from train.ppo import action_to_targets
        env.set_targets(action_to_targets(
            action, env.joint_lo, env.joint_hi))
        env.step(1)
        reward, info = pose_step_reward(env, episode)
        assert np.isfinite(reward)
        comps = info["reward_components"]
        assert abs(sum(comps.values()) - reward) < 1e-9
        assert np.isfinite(info["capture_point_error"])
        assert 0.0 <= info["danger"] <= 1.0
        total += reward
        if info["fallen"]:
            break
    assert np.isfinite(total)


def test_observation_dimension_and_ppo_compatibility():
    env = _standing_env()
    obs = env.observation()
    assert obs.shape == (OBS_DIM,) == (182,)
    assert np.isfinite(obs).all()
    # Legacy indices are preserved; the balance block is appended.
    assert abs(obs[177]) <= 0.5
    assert obs[178] in (0.0, 1.0)
    assert obs[179] in (0.0, 1.0)
    assert np.all(np.abs(obs[180:182]) <= 3.0)

    rng = np.random.default_rng(3)
    goal, _ = sample_pose_goal(env, rng, 0)
    history = np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)
    assert HISTORY_FRAME_DIM == OBS_DIM + ACT_DIM == 247

    policy = ActorCritic()
    action, logp, value = policy.act(obs, goal, history)
    assert action.shape == (ACT_DIM,) and np.isfinite(action).all()
    assert np.isfinite(logp) and np.isfinite(value)
    assert np.isfinite(policy.value_of(obs, goal, history))

    # The rollout buffer contract used by the trainer/learner.
    row_width = OBS_DIM + GOAL_DIM + HISTORY_LEN * HISTORY_FRAME_DIM \
        + ACT_DIM + 4
    row = np.concatenate([obs, goal, history.reshape(-1), action,
                          np.array([logp, value, 0.0, 0.0])])
    assert row.shape == (row_width,)
    history[:] = push_history(history, obs, action)
    assert history.shape == (HISTORY_LEN, HISTORY_FRAME_DIM)

    # One PPO step on a minimal batch with the new dimensionality.
    from train.ppo import PPOCfg, make_ppo_optimizer, ppo_update, gae
    cfg = PPOCfg()
    assert cfg.gamma == 0.999
    assert cfg.lam == 0.985
    T, B = 8, 2
    buf = {
        "obs": torch.randn(T, B, OBS_DIM),
        "goal": torch.randn(T, B, GOAL_DIM),
        "history": torch.randn(T, B, HISTORY_LEN, HISTORY_FRAME_DIM),
        "acts": torch.tanh(torch.randn(T, B, ACT_DIM)),
        "logp": torch.randn(T, B),
        "value": torch.randn(T, B),
        "rew": torch.randn(T, B),
        "done": torch.zeros(T, B),
        "last_value": torch.randn(B),
    }
    opt = make_ppo_optimizer(policy, PPOCfg())
    stats = ppo_update(buf, policy, opt, PPOCfg())
    assert all(np.isfinite(v) for v in stats.values())