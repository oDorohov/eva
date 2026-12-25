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

# --- dynamic balance reward ------------------------------------------------
# The dynamic margin (signed distance from the LIP capture point to the
# support hull) is the only balance quantity that survives the onset of a
# fall. It is rewarded as a *potential difference* so the signal does not
# vanish when the capture point leaves the support region, and so it does
# not reward absolute position (which would freeze the recovery phase).
MARGIN_CLIP = 1.0             # metres, sanity clip of the margin
BALANCE_WEIGHT = 8.0          # reward per metre of margin improvement
BALANCE_STEP_CAP = 0.05       # metres per step: rate limit at 120 Hz
INSIDE_MARGIN = 0.015         # same dynamic threshold as `stable`
INSIDE_BONUS = 0.5            # one-time bonus for re-entering the region
INSIDE_BONUS_COOLDOWN_S = 0.25
# --- near-fall signal -------------------------------------------------------
# Intermediate dynamic state between "stable" and the terminal fall. It
# penalises the danger zone and distinguishes states that are still losing
# balance from states that are recovering. It is never positive, so
# lingering in the danger zone can never beat standing outside of it.
NEAR_FALL_MARGIN = -0.08      # danger zone boundary (capture point outside)
NEAR_FALL_FULL = -0.30        # deep danger: full penalty
NEAR_FALL_WEIGHT = 2.0        # max penalty rate in the danger zone
NEAR_FALL_RATE = 0.3          # m/s margin speed for full worse/better
# --- fall grace period ------------------------------------------------------
# The first crossing of the fall threshold no longer terminates at once: the
# simulation keeps running for GRACE_PERIOD_S so the policy can attempt a
# recovery (return the capture point / catch the body with the legs). The
# dense progress/balance/near-fall signals keep accruing during the window, so
# a recovering state is still rewarded. The terminal fall cost is applied
# once, only if the body is still fallen when the window expires. NaN/Inf and
# physically invalid states (pelvis through the floor) stay immediate.
GRACE_PERIOD_S = 0.4          # recovery window after the first fall crossing
FALL_PENALTY = -8.0           # terminal cost, applied once on an unrecovered fall
# --- fallen-state cost -------------------------------------------------------
# Time cost of *being down*, charged while the body is actually fallen (any
# moment inside the grace window): FALL_STATE_TICK_PENALTY for every
# FALL_STATE_TICK_S of the fallen state, applied continuously as a rate.
# The near-fall term only sees the danger *zone* around the support region;
# this sees the fallen *state* itself, so lying on the floor is expensive
# even when the capture point never re-enters the danger margin, and every
# 0.1 s spent down pushes the policy toward the fastest possible recovery.
# At -0.5 per 0.1 s a full 0.4 s grace window costs -2.0 on top of the
# terminal -8, while a quick 0.2 s recovery costs only -1.0: the slower the
# body stays down, the more the fall costs.
FALL_STATE_TICK_S = 0.1        # charging interval of the fallen state
FALL_STATE_TICK_PENALTY = -0.5  # charged per 0.1 s spent fallen
# --- stand-up reward --------------------------------------------------------
# One-time bonus for *completing* a recovery: the body was fallen (pelvis
# below the fall threshold or strongly tilted) and is now fully upright at
# standing height with confirmed support. The balance-margin reward alone
# does not capture this: the policy can re-enter the capture region while
# still crouched or tilted and fall straight back over. The stand-up bonus
# pays for the transition itself, so getting back to a real standing pose is
# worth more than merely re-centring the capture point. It stays modest
# relative to FALL_PENALTY, so standing up is a recovery, not a loophole
# around the fall cost.
STAND_UP_BONUS = 1.5
STAND_UP_HEIGHT_ERROR = 0.15  # pelvis within ~6 cm of the goal height
STAND_UP_ROOT_ANGLE = 0.15    # trunk essentially vertical
STAND_UP_COOLDOWN_S = 0.3     # prevents farming by bouncing at the threshold
# --- plain-hold reward -------------------------------------------------------
# Pays for *holding a stable stance as such*, with no reference to any
# prior fall or stand-up: every second of confirmed stability earns a rate,
# and each additional STABLE_MILESTONE_S of continuous stability pays a
# one-time milestone bonus that repeats as long as the streak grows. This
# gives "stay upright" its own economic value against the stand-up -> fall
# cycle without waiting for the full-pose `reached` bar. The bar is the
# existing, deliberately looser `stable` predicate (confirmed support,
# capture point inside the region, trunk vertical, supported height), so
# the term is reachable before full-pose success and never rewards a
# fallen or unsupported state.
HOLD_STABLE_WEIGHT = 0.8        # reward per second while `stable`
STABLE_MILESTONE_S = 2.0        # seconds of continuous stability per milestone
STABLE_MILESTONE_BONUS = 1.0    # one-time bonus per milestone reached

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


def neutral_stand_goal() -> np.ndarray:
    """Warm-up task: every joint neutral, root upright at standing height.

    Used before the policy can stand on its own: the pose-error channel
    then pulls towards the same neutral configuration the body already
    starts in, and the hold_stable/stand-up channels pay for staying
    upright, so the first learned skill is simply "do not fall".
    """
    goal = np.zeros(GOAL_DIM, dtype=np.float32)
    goal[JOINT_TARGET] = 0.0
    goal[JOINT_MASK] = 1.0
    goal[ROOT_QUAT] = (1.0, 0.0, 0.0, 0.0)
    goal[ROOT_HEIGHT] = 0.83
    goal[ROOT_WEIGHT] = 0.75
    goal[CONTACT_TARGET] = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    return goal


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
    # Dynamic-balance reward state and recovery diagnostics:
    prev_dynamic_margin: float = 0.0
    inside_bonus_cooldown_s: float = 0.0
    outside_margin: bool = False
    recovery_attempts: int = 0
    recovery_successes: int = 0
    near_fall_seen: bool = False
    near_fall_steps: int = 0
    # Fall grace-period state: seconds accumulated while the body is fallen
    # but the episode has not been terminated yet. Reset to 0 on recovery.
    grace_s: float = 0.0
    in_grace: bool = False
    # Stand-up reward state: the body has been fallen at some point and has
    # not yet completed a recovery to full upright standing. The flag
    # persists through intermediate crouched states (not fallen but not yet
    # standing) so the bonus still fires exactly once when the recovery is
    # truly complete. stand_up_cooldown_s rate-limits re-awards.
    was_fallen: bool = False
    stand_up_cooldown_s: float = 0.0
    # Plain-hold reward state: seconds of continuous stability and the
    # number of milestone bonuses already paid. The streak resets whenever
    # the body stops being `stable`; milestones repeat every
    # STABLE_MILESTONE_S of further continuous stability.
    stable_streak_s: float = 0.0
    stable_milestones: int = 0


def start_pose_episode(env, goal: np.ndarray, family: str,
                       transition_allowed: bool = False) -> PoseEpisode:
    """Start a goal episode.

    transition_allowed is task metadata, not a policy input: it tells the
    terminal-state classifier that temporarily leaving the usual upright
    envelope is intentional while changing between body configurations.
    """
    errors = _goal_errors(env, goal)
    potential = _potential(errors, float(goal[ROOT_WEIGHT]))
    support = env.support_state()
    margin0 = float(np.clip(support["dynamic_margin"],
                            -MARGIN_CLIP, MARGIN_CLIP))
    return PoseEpisode(goal=goal.copy(), family=family,
                       previous_potential=potential,
                       best_potential=potential,
                       transition_allowed=bool(transition_allowed),
                       prev_dynamic_margin=margin0,
                       outside_margin=margin0 < NEAR_FALL_MARGIN)


def pose_step_reward(env, episode: PoseEpisode, dt: float = 1.0 / 120.0):
    """Reward reaching and holding a task-relative whole-body pose.

    Per-step terms are scaled by dt: the reward no longer grows merely
    because an episode survives for more 120 Hz simulation frames.
    Progress shaping is bounded by the potential range, while falling is
    an explicit terminal failure with a cost larger than ordinary progress.

    Balance is a separate dense channel: the dynamic margin (capture point
    to support hull) is rewarded as a potential difference, so improving
    balance pays even while the capture point is outside the support
    region, and a one-time bonus rewards re-entering the region. The
    near-fall term adds an intermediate danger signal that distinguishes
    recovering states from states still losing balance; it is never
    positive, so falling is never made profitable. All components are
    returned separately in pose_info["reward_components"].
    """
    errors = _goal_errors(env, episode.goal)
    potential = _potential(errors, float(episode.goal[ROOT_WEIGHT]))
    joint_error, root_angle, height_error, contact_error = errors
    fallen = env.is_fallen_for_goal(
        episode.goal[ROOT_QUAT], float(episode.goal[ROOT_HEIGHT]),
        allow_transition=episode.transition_allowed)
    # Immediate terminations (NaN/Inf, pelvis through the floor): these get no
    # grace window, unlike an ordinary balance fall.
    physics_invalid = env.is_physics_invalid()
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

    # Per-step reward components, kept separate for diagnostics. The total
    # reward is their sum; each component is reported in pose_info so the
    # trainer can aggregate them per episode and per update window.
    components = {"progress": 0.0, "alive": 0.0, "stability": 0.0,
                  "balance": 0.0, "inside_bonus": 0.0, "near_fall": 0.0,
                  "fall_state": 0.0,
                  "stand_up": 0.0, "hold_stable": 0.0,
                  "hold": 0.0, "damping": 0.0, "success": 0.0, "fall": 0.0}
    # The margin used by the balance terms is always finite: support_state()
    # falls back to a kinematic foot estimate when there is no contact.
    margin = float(np.clip(support["dynamic_margin"],
                           -MARGIN_CLIP, MARGIN_CLIP))
    danger = float(np.clip(
        (NEAR_FALL_MARGIN - margin) / (NEAR_FALL_MARGIN - NEAR_FALL_FULL),
        0.0, 1.0))
    near_fall_active = danger > 0.0

    # Fall grace period: the first crossing of the fall threshold starts a
    # recovery window instead of terminating at once. While the body is fallen
    # (and physics is still valid) the episode keeps running and the dense
    # progress/balance/near-fall signals below keep accruing, so a recovering
    # state is still rewarded. The terminal fall cost is applied once, only if
    # the body is still fallen when the window expires. Recovery resets it.
    if fallen and not physics_invalid:
        episode.in_grace = True
        episode.grace_s += dt
    else:
        episode.in_grace = False
        episode.grace_s = 0.0
    grace_expired = episode.grace_s >= GRACE_PERIOD_S
    fallen_terminal = physics_invalid or (fallen and grace_expired)

    # Stand-up detection: track the fallen -> upright-standing transition.
    # `was_fallen` is only cleared once the body is genuinely standing (near
    # goal height, vertical, supported); an intermediate crouched state keeps
    # the flag set so a delayed recovery still earns the bonus. The bonus
    # itself is paid in the non-terminal branch below.
    standing_upright = (not fallen
                        and height_error < STAND_UP_HEIGHT_ERROR
                        and root_angle < STAND_UP_ROOT_ANGLE
                        and support["support_confirmed"])
    stand_up = False
    if standing_upright:
        if episode.was_fallen and episode.stand_up_cooldown_s <= 0.0:
            stand_up = True
        episode.was_fallen = False
    elif fallen and not physics_invalid:
        episode.was_fallen = True
    episode.stand_up_cooldown_s = max(
        0.0, episode.stand_up_cooldown_s - dt)

    if fallen_terminal:
        episode.hold_s = 0.0
        episode.stable_streak_s = 0.0
        components["fall"] = FALL_PENALTY
        reward = FALL_PENALTY
    else:
        reward = 0.0
        # Potential-difference shaping rewards actual movement toward the
        # requested pose and penalizes moving away from it.
        components["progress"] = 4.0 * (potential - episode.previous_potential)
        reward += components["progress"]
        components["alive"] = 0.05 * dt  # not a substitute for skill
        reward += components["alive"]
        # A deliberately small, task-relative stability signal. It rewards
        # controlled support without imposing a permanently upright posture.
        components["stability"] = 1.0 * stability_score * dt
        reward += components["stability"]
        # Continuous balance progress: the dynamic margin as a potential.
        # Moving the capture point toward (or inside) the support region is
        # rewarded; moving away is penalised. This survives the recovery
        # transient where the old stability bonus collapsed to zero.
        prev_margin = episode.prev_dynamic_margin
        dm_delta = float(np.clip(margin - prev_margin,
                                 -BALANCE_STEP_CAP, BALANCE_STEP_CAP))
        components["balance"] = BALANCE_WEIGHT * dm_delta
        reward += components["balance"]
        episode.prev_dynamic_margin = margin
        # One-time bonus when the capture point re-enters a CONFIRMED support
        # region (physical contacts forming a proper 2D area). The fallback
        # foot-segment estimate never certifies an inside state: its margin
        # is <= 0 by construction and only feeds the balance signal above.
        # Rate-limited so oscillation at the boundary cannot farm.
        if (margin >= INSIDE_MARGIN and prev_margin < INSIDE_MARGIN
                and support["support_confirmed"]
                and episode.inside_bonus_cooldown_s <= 0.0):
            components["inside_bonus"] = INSIDE_BONUS
            reward += INSIDE_BONUS
            episode.inside_bonus_cooldown_s = INSIDE_BONUS_COOLDOWN_S
        else:
            episode.inside_bonus_cooldown_s = max(
                0.0, episode.inside_bonus_cooldown_s - dt)
        # Near-fall: penalise the danger zone; halve the penalty while the
        # margin is improving so recovering states are distinguishable from
        # states that are still losing balance. Never positive. Scaled by dt
        # like the other per-second terms so the danger phase cannot
        # accumulate into a penalty larger than the terminal fall.
        dm_rate = dm_delta / dt
        better = float(np.clip(dm_rate / NEAR_FALL_RATE, 0.0, 1.0))
        components["near_fall"] = (
            -NEAR_FALL_WEIGHT * danger * (1.0 - 0.5 * better) * dt)
        reward += components["near_fall"]
        # Recovery bookkeeping for diagnostics: an attempt starts when the
        # capture point enters the danger zone. A success requires the margin
        # to return past the stable inside threshold AND the support to be
        # confirmed (real contacts forming a proper region); the fallback
        # segment estimate cannot certify a recovery.
        outside_now = margin < NEAR_FALL_MARGIN
        if outside_now and not episode.outside_margin:
            episode.recovery_attempts += 1
        elif not outside_now and episode.outside_margin \
                and margin >= INSIDE_MARGIN \
                and support["support_confirmed"]:
            episode.recovery_successes += 1
        episode.outside_margin = outside_now
        if near_fall_active:
            episode.near_fall_seen = True
            episode.near_fall_steps += 1
        # Fallen-state cost: charge the per-tick penalty for every moment
        # the body is actually fallen (inside the grace window). Applied
        # continuously as a rate, so the total equals
        # FALL_STATE_TICK_PENALTY per FALL_STATE_TICK_S of fallen time.
        if fallen:
            components["fall_state"] = (
                FALL_STATE_TICK_PENALTY * (dt / FALL_STATE_TICK_S))
            reward += components["fall_state"]
        # Stand-up reward: pay the one-time bonus for completing a recovery
        # to full upright standing. See STAND_UP_BONUS above.
        if stand_up:
            components["stand_up"] = STAND_UP_BONUS
            reward += STAND_UP_BONUS
            episode.stand_up_cooldown_s = STAND_UP_COOLDOWN_S
        # Plain-hold reward: pay for confirmed stability *as such*, whether
        # or not the body has fallen before. The rate accrues every step
        # while `stable`; each additional STABLE_MILESTONE_S of continuous
        # stability pays a one-time milestone bonus, so long holds keep
        # out-earning the stand-up -> fall cycle. The streak resets the
        # moment the body stops being `stable`, so oscillation cannot farm.
        if stable:
            episode.stable_streak_s += dt
            hold_stable = HOLD_STABLE_WEIGHT * dt
            if episode.stable_streak_s >= (
                    episode.stable_milestones + 1) * STABLE_MILESTONE_S:
                episode.stable_milestones += 1
                hold_stable += STABLE_MILESTONE_BONUS
            components["hold_stable"] = hold_stable
            reward += hold_stable
        else:
            episode.stable_streak_s = 0.0
        if reached:
            # Damping is useful while holding a completed pose, but must
            # not punish the movement required to reach or transition
            # between poses.
            components["damping"] = -0.015 * float(
                np.mean(np.abs(env.joint_velocities()))) * dt
            reward += components["damping"]
            episode.hold_s += dt
            components["hold"] = 1.5 * dt  # maintaining the pose
            reward += components["hold"]
        else:
            episode.hold_s = 0.0
        episode.best_hold_s = max(episode.best_hold_s, episode.hold_s)
        if episode.hold_s >= 0.5 and not episode.success_awarded:
            components["success"] = 2.5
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
        "stable_streak_s": episode.stable_streak_s,
        "stable_milestones": episode.stable_milestones,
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
        "fallen_terminal": bool(fallen_terminal),
        "in_grace": bool(episode.in_grace),
        "grace_s": float(episode.grace_s),
        # --- balance diagnostics -----------------------------------------
        "reward_components": components,
        "dynamic_margin_used": margin,
        "capture_point_error": float(max(0.0, -margin)),
        "danger": danger,
        "near_fall": bool(near_fall_active),
        "support_fallback": bool(support["support_fallback"]),
        "support_confirmed": bool(support.get("support_confirmed", False)),
        "recovery_attempts": episode.recovery_attempts,
        "recovery_successes": episode.recovery_successes,
    }
