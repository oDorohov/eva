"""Procedural pose goals and task reward for EVA's whole-body policy.

The first goal curriculum samples conservative, bounded joint targets around
a stable upright base. It is not a collection of baked animations. Dynamic
reachability is learned through MuJoCo rollouts; a separate offline
configuration-feasibility filter is not implemented yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.env import JOINT_NAMES
from train.ppo import GOAL_DIM

JOINT_TARGET = slice(0, 65)
JOINT_MASK = slice(65, 130)
ROOT_QUAT = slice(130, 134)
ROOT_HEIGHT = 134
ROOT_WEIGHT = 135
CONTACT_TARGET = slice(136, 142)  # feet, hands, leg-support contacts

_GROUPS = {
    "torso": tuple(n for n in JOINT_NAMES if n.startswith(
        ("spine", "chest", "neck"))),
    "arms": tuple(n for n in JOINT_NAMES if n.startswith(
        ("shoulder_", "elbow_", "forearm_", "wrist_"))),
    "hands": tuple(n for n in JOINT_NAMES if n.startswith(
        ("index_", "middle_", "ring_", "little_", "thumb_"))),
    "legs": tuple(n for n in JOINT_NAMES if n.startswith(
        ("hip_", "knee_", "ankle_", "toe_"))),
}


def _angles_to_normalized(angles, lo, hi):
    """Map joint angles to [-1, 1] around the neutral position (0 rad).

    The legal range of each joint is split at the neutral position: the
    positive half maps to (0, 1], the negative half to [-1, 0). A joint
    whose range touches the neutral position on one side (lo = 0.0 for the
    elbow and finger MCPs) has no span on that side, so that branch is
    skipped instead of dividing by a degenerate width. The old 1e-8
    denominator flipped any noise around zero (e.g. -0.005 rad) to -1.0,
    which broke pose-hold metrics whenever a joint jittered across the
    neutral position. Angles are clamped to [lo, hi] first, so the degenerate
    branch is unreachable and the mapping is continuous over the whole range.
    """
    angles = np.clip(np.asarray(angles, dtype=float), lo, hi)
    neutral = np.clip(np.zeros_like(lo, dtype=float), lo, hi)
    delta = angles - neutral
    pos_span = np.where(hi > neutral, hi - neutral, 1.0)
    neg_span = np.where(neutral > lo, neutral - lo, 1.0)
    return np.where(delta >= 0.0, delta / pos_span,
                    delta / neg_span).clip(-1.0, 1.0)


def sample_pose_goal(env, rng: np.random.Generator,
                     episode_index: int = 0) -> tuple[np.ndarray, str]:
    """Sample a procedural, bounded goal; complexity grows with experience."""
    # Expand only after substantial experience: one region first, then
    # progressively larger combinations. The previous 1500-episode steps
    # were too aggressive because episode_index is global across all worker
    # streams; whole-body goals appeared while the policy could not yet
    # reliably hold a single region.
    episode_index = max(0, int(episode_index))
    if episode_index < 10_000:
        group_count = 1
    elif episode_index < 30_000:
        group_count = 2
    elif episode_index < 60_000:
        group_count = 3
    else:
        group_count = 4
    names = list(_GROUPS)
    selected = list(rng.choice(names, size=group_count, replace=False))
    target = np.zeros(65, dtype=np.float32)
    mask = np.zeros(65, dtype=np.float32)
    for group in selected:
        for name in _GROUPS[group]:
            i = JOINT_NAMES.index(name)
            mask[i] = 1.0
            # Keep early targets in a conservative part of each joint's
            # legal range. More complex goals are introduced by group mix,
            # not by immediately commanding extreme joint limits.
            span = 0.22 if group == "hands" else 0.32
            # Goal targets are normalized actions, not raw symmetric angles.
            # One-sided joints (lo == 0, e.g. elbow flexion and MCP flexion)
            # can only represent [0, 1]; sampling negative targets made half
            # of their goals physically unreachable because action_to_targets
            # maps negative actions back to the neutral angle.
            legal_lo = float(_angles_to_normalized(
                np.array([env.joint_lo[i]]), env.joint_lo[i:i + 1],
                env.joint_hi[i:i + 1])[0])
            legal_hi = float(_angles_to_normalized(
                np.array([env.joint_hi[i]]), env.joint_lo[i:i + 1],
                env.joint_hi[i:i + 1])[0])
            target[i] = rng.uniform(max(legal_lo, -span),
                                    min(legal_hi, span))
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_TARGET] = target
    goal[JOINT_MASK] = mask
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    # Root pose and support are first-class parts of the task, not weak
    # side constraints. Future sitting/lying goals can change these targets.
    goal[ROOT_WEIGHT] = 0.75
    # First curriculum keeps a standing support base while allowing the
    # upper/lower body pose to vary. Later goal families can request other
    # contact combinations (kneeling, sitting, hand support).
    goal[CONTACT_TARGET] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    return goal, "+".join(sorted(selected))


def _goal_errors(env, goal: np.ndarray) -> tuple[float, float, float, float]:
    actual = _angles_to_normalized(env.joint_angles(),
                                   env.joint_lo, env.joint_hi)
    target = goal[JOINT_TARGET]
    mask = goal[JOINT_MASK]
    denom = max(float(mask.sum()), 1.0)
    joint_error = float((np.abs(actual - target) * mask).sum() / denom)

    root_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    qadr = env.model.jnt_qposadr[root_id]
    q = np.asarray(env.data.qpos[qadr + 3:qadr + 7], dtype=float).copy()
    q /= max(float(np.linalg.norm(q)), 1e-8)
    q_goal = np.asarray(goal[ROOT_QUAT], dtype=float).copy()
    q_goal /= max(float(np.linalg.norm(q_goal)), 1e-8)
    dot = float(np.clip(abs(np.dot(q, q_goal)), 0.0, 1.0))
    root_angle = float(2.0 * np.arccos(dot) / np.pi)
    height_error = float(min(abs(env.pelvis_height() - goal[ROOT_HEIGHT]) / 0.4, 1.0))
    contacts = np.asarray([
        *env.feet_on_floor(), *env.hand_on_floor(),
        *env.leg_support_on_floor()], dtype=np.float32)
    contact_error = float(np.mean(np.abs(
        contacts - goal[CONTACT_TARGET])))
    return joint_error, root_angle, height_error, contact_error


def _potential(errors, root_weight: float) -> float:
    joint_error, root_angle, height_error, contact_error = errors
    combined = (joint_error
                + root_weight * (0.5 * root_angle + 0.5 * height_error)
                + 0.5 * contact_error)
    return float(np.exp(-4.0 * combined))


@dataclass
class PoseEpisode:
    goal: np.ndarray
    family: str
    previous_potential: float
    hold_s: float = 0.0
    best_hold_s: float = 0.0
    best_potential: float = 0.0
    success_awarded: bool = False
    transition_allowed: bool = False
    steps: int = 0


def start_pose_episode(env, goal: np.ndarray, family: str,
                       transition_allowed: bool = False) -> PoseEpisode:
    """Start a goal episode.

    transition_allowed is task metadata, not a policy input: it tells the
    terminal-state classifier that temporarily leaving the usual upright
    envelope is intentional while changing between body configurations.
    """
    errors = _goal_errors(env, goal)
    potential = _potential(errors, float(goal[ROOT_WEIGHT]))
    return PoseEpisode(goal=goal.copy(), family=family,
                       previous_potential=potential,
                       best_potential=potential,
                       transition_allowed=bool(transition_allowed))


def pose_step_reward(env, episode: PoseEpisode, dt: float = 1.0 / 120.0):
    """Reward reaching and holding a task-relative whole-body pose.

    Per-step terms are scaled by dt: the reward no longer grows merely
    because an episode survives for more 120 Hz simulation frames.
    Progress shaping is bounded by the potential range, while falling is
    an explicit terminal failure with a cost larger than ordinary progress.
    """
    errors = _goal_errors(env, episode.goal)
    potential = _potential(errors, float(episode.goal[ROOT_WEIGHT]))
    joint_error, root_angle, height_error, contact_error = errors
    fallen = env.is_fallen_for_goal(
        episode.goal[ROOT_QUAT], float(episode.goal[ROOT_HEIGHT]),
        allow_transition=episode.transition_allowed)
    reached = (joint_error < 0.09 and root_angle < 0.12
               and height_error < 0.12 and contact_error < 0.15)

    # Physical support comes from actual MuJoCo contacts, not the goal
    # vector. The support hull includes torso/back and limbs; the capture
    # point accounts for horizontal COM velocity.
    support = env.support_state()
    support_observable = support["contact_count"] > 0
    dynamic_margin = support["dynamic_margin"]
    if support_observable and np.isfinite(dynamic_margin):
        dynamic_support_score = float(
            1.0 / (1.0 + np.exp(-np.clip(dynamic_margin / 0.04, -30.0, 30.0))))
    else:
        dynamic_support_score = 0.0
    stable = (support_observable and not fallen
              and dynamic_margin >= 0.015
              and root_angle < 0.18 and height_error < 0.18
              and contact_error < 0.20)
    pose_quality = float(np.exp(-3.0 * (
        root_angle + height_error + contact_error)))
    stability_score = pose_quality * dynamic_support_score

    if fallen:
        episode.hold_s = 0.0
        reward = -8.0
    else:
        # Potential-difference shaping rewards actual movement toward the
        # requested pose and penalizes moving away from it.
        reward = 4.0 * (potential - episode.previous_potential)
        reward += 0.05 * dt  # small alive term; not a substitute for skill
        # A deliberately small, task-relative stability signal. It rewards
        # controlled support without imposing a permanently upright posture.
        # Make balance a learnable dense signal rather than a nearly
        # invisible bonus next to the terminal fall penalty. This term is
        # independent of joint-goal completion: staying upright and supported
        # is useful even while the requested limb pose is still inaccurate.
        reward += 1.0 * stability_score * dt
        if reached:
            # Damping is useful while holding a completed pose, but must
            # not punish the movement required to reach or transition
            # between poses.
            reward -= 0.015 * float(
                np.mean(np.abs(env.joint_velocities()))) * dt
            episode.hold_s += dt
            reward += 1.5 * dt  # explicit reward for maintaining the pose
        else:
            episode.hold_s = 0.0
        episode.best_hold_s = max(episode.best_hold_s, episode.hold_s)
        if episode.hold_s >= 0.5 and not episode.success_awarded:
            reward += 2.5
            episode.success_awarded = True

    episode.previous_potential = potential
    episode.best_potential = max(episode.best_potential, potential)
    episode.steps += 1
    return float(reward), {
        "pose_error": float(errors[0] + float(episode.goal[ROOT_WEIGHT])
                             * (errors[1] + errors[2]) + 0.5 * errors[3]),
        "joint_error": float(joint_error),
        "root_angle_error": float(root_angle),
        "root_height_error": float(height_error),
        "contact_error": float(contact_error),
        "pose_potential": potential,
        "hold_s": episode.hold_s,
        "best_hold_s": episode.best_hold_s,
        "stable": bool(stable),
        "support_observable": support_observable,
        "support_contact_count": int(support["contact_count"]),
        "support_surface_contact_count": int(support["surface_contact_count"]),
        "support_categories": list(support["categories"]),
        "horizontal_support_categories": list(support["support_categories"]),
        "support_margin_m": (float(support["support_margin"])
                             if np.isfinite(support["support_margin"]) else -1.0),
        "dynamic_margin_m": (float(dynamic_margin)
                             if np.isfinite(dynamic_margin) else -1.0),
        "transition_allowed": bool(episode.transition_allowed),
        "com_speed_m_s": float(np.linalg.norm(support["com_velocity_xy"])),
        "stability_score": stability_score,
        "success": episode.best_hold_s >= 0.5,
        "fallen": fallen,
    }
