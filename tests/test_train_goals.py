"""Tests for procedural goal-conditioned whole-body tasks."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import mujoco
import numpy as np

from sim.env import EvaBodyEnv, JOINT_NAMES
from train.ppo import GOAL_DIM
from train.goals import (
    CONTACT_TARGET, JOINT_MASK, JOINT_TARGET, ROOT_HEIGHT, ROOT_QUAT,
    ROOT_WEIGHT, _angles_to_normalized, _goal_errors, pose_step_reward,
    sample_pose_goal, start_pose_episode,
)


def test_sampled_goal_contract_and_does_not_mutate_physics():
    env = EvaBodyEnv()
    env.reset(stand=True)
    before = env.data.qpos.copy()
    goal, family = sample_pose_goal(env, np.random.default_rng(42), 0)
    assert goal.shape == (GOAL_DIM,)
    assert np.isfinite(goal).all()
    assert family in {"arms", "hands", "legs", "torso"}
    assert 0 < float(goal[JOINT_MASK].sum()) <= 65
    assert np.all(np.abs(goal[JOINT_TARGET]) <= 0.32)
    assert np.array_equal(goal[CONTACT_TARGET], [1, 1, 0, 0, 0, 0])
    _goal_errors(env, goal)
    assert np.array_equal(env.data.qpos, before)


def test_goal_curriculum_introduces_combined_body_regions():
    env = EvaBodyEnv()
    env.reset(stand=True)
    rng = np.random.default_rng(2026)
    families = {
        sample_pose_goal(env, rng, 1500)[1]
        for _ in range(100)
    }
    assert any("+" in family for family in families)


def test_goal_success_requires_holding_pose_and_contacts():
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    # Settle the initial 5 mm foot-floor gap before defining an exact hold goal.
    env.step(60)
    env.set_targets(env.joint_angles())

    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_TARGET] = _angles_to_normalized(
        env.joint_angles(), env.joint_lo, env.joint_hi)
    goal[JOINT_MASK] = 1.0
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    goal[ROOT_QUAT] = env.data.qpos[qadr + 3:qadr + 7]
    goal[ROOT_HEIGHT] = env.pelvis_height()
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (
        *env.feet_on_floor(), *env.hand_on_floor(),
        *env.leg_support_on_floor())
    assert goal[CONTACT_TARGET][0] and goal[CONTACT_TARGET][1]
    episode = start_pose_episode(env, goal, "all")
    total_reward = 0.0
    for _ in range(60):
        env.step()
        reward, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
        total_reward += reward
    assert info["success"]
    assert info["hold_s"] >= 0.5
    assert info["pose_error"] < 0.05
    assert total_reward > 2.0  # explicit reward for a sustained valid pose
    assert info["root_angle_error"] < 0.02
    assert info["root_height_error"] < 0.02
    assert info["contact_error"] < 1e-6
    assert info["stable"]
    assert 0.0 < info["stability_score"] <= 1.0
    assert info["dynamic_margin_m"] >= 0.015


def test_fall_is_a_terminal_negative_reward():
    env = EvaBodyEnv()
    env.reset(stand=True)
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1, 1, 0, 0, 0, 0)
    episode = start_pose_episode(env, goal, "fall-test")
    env.data.qpos[2] = 0.1
    mujoco.mj_forward(env.model, env.data)
    reward, info = pose_step_reward(env, episode)
    assert info["fallen"]
    assert not info["stable"]
    assert reward == -8.0
    assert info["hold_s"] == 0.0


def test_non_upright_goal_does_not_use_standing_fall_thresholds():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    lying_quat = np.array([0.70710678, 0.0, 0.70710678, 0.0])
    env.data.qpos[qadr:qadr + 3] = [0.0, 0.0, 0.12]
    env.data.qpos[qadr + 3:qadr + 7] = lying_quat
    mujoco.mj_forward(env.model, env.data)

    # Legacy classifier remains upright-only and would reject this pose.
    assert env.is_fallen()
    # The same physical state is not a terminal fall for a matching
    # intentionally non-upright task.
    assert not env.is_fallen_for_goal(lying_quat, 0.12)
    # A standing goal still uses the original fall thresholds.
    assert env.is_fallen_for_goal((1.0, 0.0, 0.0, 0.0), 0.83)

    env.data.qpos[qadr + 2] = -0.06
    mujoco.mj_forward(env.model, env.data)
    assert env.is_fallen_for_goal(lying_quat, 0.12)


def test_invalid_goal_orientation_is_a_terminal_failure():
    env = EvaBodyEnv()
    env.reset(stand=True)
    assert env.is_fallen_for_goal((0.0, 0.0, 0.0, 0.0), 0.12)
    assert env.is_fallen_for_goal((float("nan"), 0.0, 0.0, 0.0), 0.12)


def test_pose_match_without_observable_support_is_not_marked_stable():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr:qadr + 3] = [0.0, 0.0, 0.30]
    env.data.qpos[qadr + 3:qadr + 7] = [0.70710678, 0.0, 0.70710678, 0.0]
    mujoco.mj_forward(env.model, env.data)

    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_TARGET] = _angles_to_normalized(
        env.joint_angles(), env.joint_lo, env.joint_hi)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = env.data.qpos[qadr + 3:qadr + 7]
    goal[ROOT_HEIGHT] = env.pelvis_height()
    goal[ROOT_WEIGHT] = 0.75
    # Current contact contract has no torso/back support channel.
    goal[CONTACT_TARGET] = 0.0

    episode = start_pose_episode(env, goal, "lying-unobservable-support")
    _, info = pose_step_reward(env, episode)

    assert not info["fallen"]
    assert not info["support_observable"]
    assert not info["stable"]
    assert info["stability_score"] == 0.0


def test_support_state_uses_real_contacts_and_com_motion():
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(24)

    support = env.support_state()
    assert support["contact_count"] > 0
    assert "feet" in support["categories"] or "legs" in support["categories"]
    assert np.isfinite(support["support_margin"])
    assert np.isfinite(support["dynamic_margin"])
    assert support["com_velocity_xy"].shape == (2,)
    assert support["capture_point"].shape == (2,)

    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    root_dof = env.model.jnt_dofadr[root_id]
    env.data.qvel[root_dof] = 1.0
    mujoco.mj_forward(env.model, env.data)
    moving = env.support_state()
    assert moving["dynamic_margin"] < support["dynamic_margin"]


def test_support_hull_reports_torso_contacts_when_present():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr + 2] = 0.10
    env.data.qpos[qadr + 3:qadr + 7] = [0.70710678, 0.0, 0.70710678, 0.0]
    mujoco.mj_forward(env.model, env.data)
    # mj_forward above computes the initial collision manifold. Do not step
    # the PD-controlled body: the test is about contact classification,
    # not about whether the controller moves it away from the floor.
    support = env.support_state()
    assert "torso" in support["categories"]


def test_transition_oriented_goal_is_not_failed_by_low_pelvis_or_tilt():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr + 2] = 0.08
    env.data.qpos[qadr + 3:qadr + 7] = [0.70710678, 0.0, 0.70710678, 0.0]
    mujoco.mj_forward(env.model, env.data)

    assert not env.is_fallen_for_goal(
        (0.70710678, 0.0, 0.70710678, 0.0), 0.12)

def test_explicit_transition_mode_prevents_false_fall_during_stand_up():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr + 2] = 0.08
    env.data.qpos[qadr + 3:qadr + 7] = [0.70710678, 0.0, 0.70710678, 0.0]
    mujoco.mj_forward(env.model, env.data)

    upright = (1.0, 0.0, 0.0, 0.0)
    assert env.is_fallen_for_goal(upright, 0.83)
    assert not env.is_fallen_for_goal(
        upright, 0.83, allow_transition=True)



def test_pose_episode_carries_transition_intent_without_changing_goal_tensor():
    env = EvaBodyEnv()
    env.reset(stand=True)
    root_id = mujoco.mj_name2id(
        env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    env.data.qpos[qadr + 2] = 0.08
    env.data.qpos[qadr + 3:qadr + 7] = [0.70710678, 0.0, 0.70710678, 0.0]
    mujoco.mj_forward(env.model, env.data)
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1, 1, 0, 0, 0, 0)

    episode = start_pose_episode(
        env, goal, "stand-up-transition", transition_allowed=True)
    assert episode.transition_allowed
    assert episode.goal.shape == (GOAL_DIM,)
    _, info = pose_step_reward(env, episode)
    assert not info["fallen"]
    assert info["transition_allowed"]

