"""Tests for procedural goal-conditioned whole-body tasks."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import mujoco
import numpy as np

from sim.env import EvaBodyEnv, JOINT_NAMES
from train.ppo import GOAL_DIM, action_to_targets
from train.goals import (
    CONTACT_TARGET, FALL_PENALTY, FALL_STATE_TICK_PENALTY, FALL_STATE_TICK_S,
    GRACE_PERIOD_S, HOLD_STABLE_WEIGHT, JOINT_MASK, JOINT_TARGET,
    ROOT_HEIGHT, ROOT_QUAT, ROOT_WEIGHT, STAND_UP_BONUS,
    STABLE_MILESTONE_BONUS, STABLE_MILESTONE_S,
    _angles_to_normalized, _goal_errors,
    pose_step_reward, sample_pose_goal, start_pose_episode,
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


def test_goal_curriculum_starts_with_one_region_and_expands_gradually():
    env = EvaBodyEnv()
    env.reset(stand=True)
    rng = np.random.default_rng(2026)

    early = {sample_pose_goal(env, rng, 9_999)[1] for _ in range(20)}
    middle = {sample_pose_goal(env, rng, 10_000)[1] for _ in range(100)}
    late = {sample_pose_goal(env, rng, 30_000)[1] for _ in range(100)}
    whole_body = {sample_pose_goal(env, rng, 60_000)[1] for _ in range(100)}

    assert all("+" not in family for family in early)
    assert all(len(family.split("+")) == 2 for family in middle)
    assert all(len(family.split("+")) == 3 for family in late)
    assert all(len(family.split("+")) == 4 for family in whole_body)


def test_sampled_joint_targets_are_reachable_for_one_sided_joints():
    env = EvaBodyEnv()
    env.reset(stand=True)
    rng = np.random.default_rng(20261224)

    one_sided = np.isclose(env.joint_lo, 0.0)
    assert np.any(one_sided)
    saw_one_sided_goal = False
    for episode_index in (0, 10_000, 30_000, 60_000):
        for _ in range(100):
            goal, _ = sample_pose_goal(env, rng, episode_index)
            mask = goal[JOINT_MASK] > 0
            legal_lo = _angles_to_normalized(
                env.joint_lo, env.joint_lo, env.joint_hi)
            legal_hi = _angles_to_normalized(
                env.joint_hi, env.joint_lo, env.joint_hi)
            assert np.all(goal[JOINT_TARGET][mask] >= legal_lo[mask] - 1e-6)
            assert np.all(goal[JOINT_TARGET][mask] <= legal_hi[mask] + 1e-6)
            selected_one_sided = one_sided & mask
            if np.any(selected_one_sided):
                saw_one_sided_goal = True
                assert np.all(
                    goal[JOINT_TARGET][selected_one_sided] >= 0.0)
    assert saw_one_sided_goal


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


def test_hold_stable_pays_for_plain_stability_without_any_prior_fall():
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(60)
    env.set_targets(env.joint_angles())

    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = env.pelvis_height()
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (
        *env.feet_on_floor(), *env.hand_on_floor(),
        *env.leg_support_on_floor())
    episode = start_pose_episode(env, goal, "hold-stable-test")
    # The body never fell before this episode: `was_fallen` must stay False
    # and the plain-hold reward must still pay for holding.
    assert not episode.was_fallen

    hold_stable_sum = 0.0
    stable_steps = 0
    milestone_paid_before_fall = None
    for _ in range(480):  # 4 s at 120 Hz: at least one milestone is due
        env.step()
        _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
        hold_stable_sum += info["reward_components"]["hold_stable"]
        if info["stable"]:
            stable_steps += 1
        if (milestone_paid_before_fall is None
                and episode.stable_milestones >= 1):
            # The body may fall later in the window (a passive stance does);
            # what matters is that the milestone was paid while the body had
            # never fallen — plain holding pays without any recovery history.
            milestone_paid_before_fall = not episode.was_fallen

    assert stable_steps > 0
    assert episode.stable_milestones >= 1
    assert milestone_paid_before_fall is True
    dt = 1.0 / 120.0
    expected = (HOLD_STABLE_WEIGHT * dt * stable_steps
                + STABLE_MILESTONE_BONUS * episode.stable_milestones)
    assert abs(hold_stable_sum - expected) < 1e-6
    # And the reward for a plain hold beats merely surviving: the stable
    # window here is worth far more than the +0.05/s alive trickle.
    assert hold_stable_sum > 4 * 0.05


def test_stable_streak_resets_when_stability_is_lost():
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(60)
    env.set_targets(env.joint_angles())

    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = env.pelvis_height()
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (
        *env.feet_on_floor(), *env.hand_on_floor(),
        *env.leg_support_on_floor())
    episode = start_pose_episode(env, goal, "streak-reset-test")

    for _ in range(120):  # 1 s of stable stance builds a streak
        env.step()
        _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert episode.stable_streak_s > 0.5

    # Tip the body over: stability is lost, the streak resets to zero and no
    # further plain-hold reward is paid while unstable.
    env.data.qpos[2] = 0.3
    mujoco.mj_forward(env.model, env.data)
    for _ in range(24):
        env.step()
        _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert info["reward_components"]["hold_stable"] == 0.0
    assert episode.stable_streak_s == 0.0
    assert episode.stable_milestones == 0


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

    # First step past the fall threshold: the grace window opens, the body is
    # marked fallen but the episode is NOT terminal yet and pays no -8.
    reward, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert info["fallen"]
    assert not info["fallen_terminal"]
    assert info["in_grace"]
    assert info["reward_components"]["fall"] == 0.0
    assert info["hold_s"] == 0.0

    # Held fallen through the whole window: the terminal cost is applied once
    # when the grace expires and the episode ends.
    terminal = False
    for _ in range(int(GRACE_PERIOD_S * 120) + 12):
        reward, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
        if info["fallen_terminal"]:
            assert reward == FALL_PENALTY
            assert info["hold_s"] == 0.0
            terminal = True
            break
    assert terminal


def test_fallen_state_charges_a_penalty_per_tick():
    env = EvaBodyEnv()
    env.reset(stand=True)
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1, 1, 0, 0, 0, 0)
    episode = start_pose_episode(env, goal, "fall-state-test")

    # Tip the body down: it is now fallen inside the grace window. The same
    # setup as the terminal-fall test, where the body stays down for the
    # whole window.
    env.data.qpos[2] = 0.1
    mujoco.mj_forward(env.model, env.data)

    dt = 1.0 / 120.0
    rate = FALL_STATE_TICK_PENALTY / FALL_STATE_TICK_S
    fall_state_sum = 0.0
    fallen_steps = 0
    # The passive body may pop back up after being tipped (the rest-state
    # legs extend), so the loop watches whatever fallen steps the physics
    # produces and checks the charge on each of them: fallen steps pay the
    # per-tick rate, every other step pays nothing.
    for _ in range(120):
        env.step()
        _, info = pose_step_reward(env, episode, dt=dt)
        comp = info["reward_components"]["fall_state"]
        if info["fallen"] and not info["fallen_terminal"]:
            fallen_steps += 1
            fall_state_sum += comp
            assert abs(comp - rate * dt) < 1e-12
        else:
            assert comp == 0.0

    assert fallen_steps >= 2
    expected = rate * dt * fallen_steps
    assert abs(fall_state_sum - expected) < 1e-9
    # The charge is strictly negative and proportional to fallen time.
    assert fall_state_sum < 0.0
    assert abs(fall_state_sum
               - FALL_STATE_TICK_PENALTY * (fallen_steps * dt
                                            / FALL_STATE_TICK_S)) < 1e-9

    # Once the body is back up, the charge stops.
    env.data.qpos[2] = 0.83
    mujoco.mj_forward(env.model, env.data)
    env.step()
    _, info = pose_step_reward(env, episode, dt=dt)
    if not info["fallen"]:
        assert info["reward_components"]["fall_state"] == 0.0


def test_grace_recovery_cancels_terminal_fall():
    # A body that recovers within the grace window is not terminated and the
    # grace timer resets, so a later fall starts a fresh window.
    env = EvaBodyEnv()
    env.reset(stand=True)
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1, 1, 0, 0, 0, 0)
    episode = start_pose_episode(env, goal, "grace-recovery")

    env.data.qpos[2] = 0.1
    mujoco.mj_forward(env.model, env.data)
    _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert info["fallen"] and not info["fallen_terminal"] and info["in_grace"]
    assert episode.grace_s > 0.0

    # Recover to an upright, supported state before the window expires.
    env.reset(stand=True)
    mujoco.mj_forward(env.model, env.data)
    _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert not info["fallen"]
    assert not info["fallen_terminal"]
    assert not info["in_grace"]
    assert episode.grace_s == 0.0


def test_stand_up_bonus_on_recovery_to_upright_standing():
    # The stand-up reward pays a one-time bonus when the body recovers from a
    # fallen state to full upright standing with confirmed support. It must
    # not fire while the body is still fallen, and the flag must clear so the
    # bonus is not re-awarded on the same recovery.
    env = EvaBodyEnv()
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(60)  # settle the foot-floor gap so real contacts form
    env.set_targets(env.joint_angles())
    # Anchor the goal to the actual settled standing pose so height/angle
    # errors are ~0 once the body is back on its feet.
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
    episode = start_pose_episode(env, goal, "stand-up-test")

    # Drop the pelvis below the fall threshold: fallen, flag set, no bonus yet.
    env.data.qpos[2] = 0.10
    mujoco.mj_forward(env.model, env.data)
    _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert info["fallen"]
    assert episode.was_fallen
    assert info["reward_components"]["stand_up"] == 0.0

    # Recover to the supported upright standing pose: the bonus fires once.
    env.reset(stand=True)
    env.set_targets(np.zeros(len(JOINT_NAMES)))
    env.step(60)
    env.set_targets(env.joint_angles())
    mujoco.mj_forward(env.model, env.data)
    _, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert not info["fallen"]
    assert info["reward_components"]["stand_up"] == STAND_UP_BONUS
    assert not episode.was_fallen


def test_physics_invalid_bypasses_grace():
    # Pelvis through the floor is a physically invalid state: it terminates
    # immediately with the fall cost, with no grace window.
    env = EvaBodyEnv()
    env.reset(stand=True)
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1, 1, 0, 0, 0, 0)
    episode = start_pose_episode(env, goal, "invalid")
    env.data.qpos[2] = -0.1
    mujoco.mj_forward(env.model, env.data)

    reward, info = pose_step_reward(env, episode, dt=1.0 / 120.0)
    assert info["fallen"]
    assert info["fallen_terminal"]
    assert not info["in_grace"]
    assert reward == FALL_PENALTY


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


def test_angle_normalization_is_continuous_near_zero_and_at_limits():
    # One-sided joint (lo = 0, like the elbow and the finger MCPs) versus a
    # two-sided joint.
    lo_one, hi_one = np.array([0.0]), np.array([2.44])
    lo_two, hi_two = np.array([-0.30]), np.array([0.50])

    near_zero_one = _angles_to_normalized(
        np.array([-0.005, 0.0, 0.005]), lo_one, hi_one)
    near_zero_two = _angles_to_normalized(
        np.array([-0.005, 0.0, 0.005]), lo_two, hi_two)
    # One-sided joint: -0.005 rad clamps onto the neutral position, +0.005
    # rad moves a tiny bit in the positive direction. No flip to -1.
    assert abs(near_zero_one[0]) < 1e-3
    assert near_zero_one[1] == 0.0
    assert 0.0 < near_zero_one[2] < 0.01
    # Two-sided joint: the sign of the deviation is preserved.
    assert -0.05 < near_zero_two[0] < 0.0
    assert near_zero_two[1] == 0.0
    assert 0.0 < near_zero_two[2] < 0.05

    # The ends of the legal range map exactly onto the ends of [-1, 1]; on a
    # one-sided joint the lo end coincides with the neutral position (0.0).
    limits_one = _angles_to_normalized(np.array([0.0, 2.44]), lo_one, hi_one)
    limits_two = _angles_to_normalized(np.array([-0.30, 0.50]), lo_two, hi_two)
    assert limits_one[0] == 0.0
    assert limits_one[1] == 1.0
    assert limits_two[0] == -1.0
    assert limits_two[1] == 1.0

    # Continuity: sweeping small angles must not produce jumps. With the old
    # degenerate denominator the same sweep jumped ~1.0 across zero on the
    # one-sided joint.
    sweep = np.linspace(-0.05, 0.05, 201)
    norm_one = _angles_to_normalized(sweep, lo_one, hi_one)
    norm_two = _angles_to_normalized(sweep, lo_two, hi_two)
    assert np.abs(np.diff(norm_one)).max() < 0.05
    assert np.abs(np.diff(norm_two)).max() < 0.05
    assert np.all(np.diff(norm_one) >= -1e-12)
    assert np.all(np.diff(norm_two) >= -1e-12)

    # The policy's inverse mapping shares the same neutral-position system:
    # a two-sided joint round-trips exactly; on a one-sided joint a negative
    # action collapses onto the neutral position (the range has no negative
    # side) while non-negative actions round-trip.
    actions = np.array([-0.7, -0.2, 0.0, 0.3, 1.0])
    targets = action_to_targets(actions, lo_two, hi_two)
    assert np.allclose(
        _angles_to_normalized(targets, lo_two, hi_two), actions, atol=1e-6)
    one_sided = action_to_targets(
        np.array([-0.5, 0.0, 0.6, 1.0]), lo_one, hi_one)
    assert one_sided[0] == 0.0
    assert np.allclose(
        _angles_to_normalized(one_sided[1:], lo_one, hi_one),
        np.array([0.0, 0.6, 1.0]), atol=1e-6)

