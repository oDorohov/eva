"""EVA — goal-conditioned whole-body PPO policy.

The policy receives physical state, an explicit pose goal and a causal
history of previous observations/actions. It outputs bounded targets for
all 65 actuated joints. MuJoCo remains the authority on the resulting pose.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 182
ACT_DIM = 65
GOAL_DIM = 142  # joint target/mask + root quat/height/weight + 6 contact targets
HISTORY_LEN = 8
HISTORY_FRAME_DIM = OBS_DIM + ACT_DIM
ARCHITECTURE_VERSION = "goal-conditioned-tcn-v3"


@dataclass
class PPOCfg:
    # Policy acts at 120 Hz. gamma=0.999 gives an effective
    # discounted horizon of roughly 8 seconds instead of <1 second.
    gamma: float = 0.999
    # lam=0.985: GAE trace ~62 steps (~0.5 s) spans the full recovery
    # sequence (capture-point return + leg catch), so credit for a
    # successful recovery reaches the actions that started it. The earlier
    # 0.97 (~0.27 s) covered only the margin-improvement window; the
    # hour-long run showed the policy recovering (26% rate) yet still
    # falling 100% because the follow-through got no credit. gamma stays
    # 0.999; the dense balance/near-fall channel carries the local signal,
    # so the longer trace no longer smears the fall penalty as before.
    lam: float = 0.985
    clip: float = 0.15
    epochs: int = 4
    target_kl: float = 0.015
    learning_rate: float = 1e-4
    ent_coef: float = 1e-3
    vf_coef: float = 0.5
    clip_grad: float = 0.5
    # 0.1 instead of 0.2: at +/-20% of each joint's range per action the
    # exploration noise alone toppled the body (mean episode life 1.4 s,
    # upright_total_s = 0 in every run) while a neutral standing body is
    # stable in sim (probe_support). Halving the std keeps goal tracking
    # reachable before the policy owns a stable stance.
    init_log_std: float = np.log(0.1)


class ActorCritic(nn.Module):
    """Goal-conditioned whole-body policy with a causal TCN history encoder."""

    architecture_version = ARCHITECTURE_VERSION

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM,
                 goal_dim: int = GOAL_DIM, hidden: int = 256,
                 init_log_std: float = float(np.log(0.3))):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.goal_dim = goal_dim
        self.state_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, 128), nn.Tanh())
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh())
        self.history_conv1 = nn.Conv1d(HISTORY_FRAME_DIM, 64, kernel_size=3)
        self.history_conv2 = nn.Conv1d(64, 64, kernel_size=3, dilation=2)
        self.history_projection = nn.Sequential(nn.Linear(64, 64), nn.Tanh())
        # Actor owns the shared state/goal/history encoders and its policy
        # trunk. Critic receives detached encoder features and has a private
        # trunk: value gradients can never move the actor representation.
        self.fusion = nn.Sequential(
            nn.Linear(128 + 128 + 64, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.value_fusion = nn.Sequential(
            nn.Linear(128 + 128 + 64, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, act_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std)))

    def encode_history(self, history: torch.Tensor) -> torch.Tensor:
        if history.shape[-2:] != (HISTORY_LEN, HISTORY_FRAME_DIM):
            raise ValueError(
                f"history must end with {(HISTORY_LEN, HISTORY_FRAME_DIM)}, "
                f"got {tuple(history.shape)}")
        shape = history.shape[:-2]
        x = history.reshape(-1, HISTORY_LEN, HISTORY_FRAME_DIM).transpose(1, 2)
        # Explicit left padding makes both convolutions causal.
        x = torch.tanh(self.history_conv1(F.pad(x, (2, 0))))
        x = torch.tanh(self.history_conv2(F.pad(x, (4, 0))))
        x = self.history_projection(x[:, :, -1])
        return x.reshape(*shape, 64)

    def forward(self, obs: torch.Tensor, goal: torch.Tensor | None = None,
                history: torch.Tensor | None = None):
        lead = obs.shape[:-1]
        if goal is None:
            goal = torch.zeros(*lead, self.goal_dim,
                               dtype=obs.dtype, device=obs.device)
        if history is None:
            history = torch.zeros(*lead, HISTORY_LEN, HISTORY_FRAME_DIM,
                                  dtype=obs.dtype, device=obs.device)
        if goal.shape[-1] != self.goal_dim:
            raise ValueError(f"goal must end in {self.goal_dim} values")
        state_h = self.state_encoder(obs)
        goal_h = self.goal_encoder(goal)
        history_h = self.encode_history(history)
        actor_features = torch.cat([state_h, goal_h, history_h], dim=-1)
        actor_latent = self.fusion(actor_features)
        # Detach at the feature boundary. Critic learns its own value trunk
        # without sending gradients into the Actor's encoders or fusion.
        critic_features = torch.cat([
            state_h.detach(), goal_h.detach(), history_h.detach()], dim=-1)
        critic_latent = self.value_fusion(critic_features)
        return self.mu(actor_latent), self.value(critic_latent).squeeze(-1)

    def dist(self, obs: torch.Tensor, goal: torch.Tensor | None = None,
             history: torch.Tensor | None = None):
        mu, val = self.forward(obs, goal, history)
        std = self.log_std.exp().expand(mu.shape)
        return torch.distributions.Normal(mu, std), val

    @staticmethod
    def squashed_log_prob(dist, action: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        a = action.clamp(-1.0 + eps, 1.0 - eps)
        pre_tanh = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        log_det = 2.0 * (np.log(2.0) - pre_tanh
                         - F.softplus(-2.0 * pre_tanh))
        return (dist.log_prob(pre_tanh) - log_det).sum(-1)

    def value_of(self, obs: np.ndarray, goal: np.ndarray | None = None,
                 history: np.ndarray | None = None) -> float:
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            g = None if goal is None else torch.as_tensor(
                goal, dtype=torch.float32).unsqueeze(0)
            h = None if history is None else torch.as_tensor(
                history, dtype=torch.float32).unsqueeze(0)
            _, value = self.forward(o, g, h)
        return float(value[0])

    def act(self, obs: np.ndarray, goal: np.ndarray | None = None,
            history: np.ndarray | None = None, deterministic: bool = False):
        with torch.no_grad():
            o = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            g = None if goal is None else torch.as_tensor(
                goal, dtype=torch.float32).unsqueeze(0)
            h = None if history is None else torch.as_tensor(
                history, dtype=torch.float32).unsqueeze(0)
            d, val = self.dist(o, g, h)
            raw = d.mean if deterministic else d.sample()
            action = torch.tanh(raw)
            lp = self.squashed_log_prob(d, action)
        return action[0].cpu().numpy(), float(lp[0]), float(val[0])


def push_history(history: np.ndarray, obs: np.ndarray,
                 action: np.ndarray) -> np.ndarray:
    """Return history after appending the transition's state and action."""
    out = np.asarray(history, dtype=np.float32).copy()
    out[:-1] = out[1:]
    out[-1] = np.concatenate([
        np.asarray(obs, dtype=np.float32),
        np.asarray(action, dtype=np.float32)])
    return out


def gae(rewards, values, dones, gamma, lam, last_values=None):
    if rewards.ndim != 2 or values.shape != rewards.shape or dones.shape != rewards.shape:
        raise ValueError("rewards, values и dones должны иметь одинаковую форму (T, B)")
    T, B = rewards.shape
    if last_values is None:
        last_values = torch.zeros(B, dtype=values.dtype, device=values.device)
    else:
        last_values = torch.as_tensor(last_values, dtype=values.dtype,
                                      device=values.device)
        if last_values.shape != (B,):
            raise ValueError(f"last_values должны иметь форму ({B},)")
    adv = torch.zeros_like(rewards)
    last = torch.zeros(B, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        next_value = values[t + 1] if t + 1 < T else last_values
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last = delta + gamma * lam * next_nonterminal * last
        adv[t] = last
    return adv


def gae_targets(rewards, values, dones, gamma, lam, last_values=None):
    raw_adv = gae(rewards, values, dones, gamma, lam, last_values)
    returns = raw_adv + values
    advantages = (raw_adv - raw_adv.mean()) / (
        raw_adv.std(unbiased=False) + 1e-8)
    return advantages, returns


def make_ppo_optimizer(policy: ActorCritic, cfg: PPOCfg):
    """Separate optimizer groups so KL backtracking can reduce Actor LR only."""
    actor_params = []
    critic_params = []
    for name, parameter in policy.named_parameters():
        (critic_params if name.startswith(("value_fusion.", "value."))
         else actor_params).append(parameter)
    return torch.optim.Adam([
        {"params": actor_params, "lr": cfg.learning_rate, "name": "actor"},
        {"params": critic_params, "lr": cfg.learning_rate, "name": "critic"},
    ])


def _policy_kl(old_dist, new_dist):
    return torch.distributions.kl_divergence(
        old_dist, new_dist).sum(-1).mean()


def ppo_update(buf: dict, policy: ActorCritic, opt: torch.optim.Optimizer,
               cfg: PPOCfg = PPOCfg()):
    """PPO update on time-major independent streams (T, B, ...)."""
    obs = buf["obs"]
    acts = buf["acts"]
    old_lp = buf["logp"]
    old_val = buf["value"]
    goal = buf.get("goal")
    history = buf.get("history")
    adv, ret = gae_targets(buf["rew"], old_val, buf["done"],
                           cfg.gamma, cfg.lam, buf.get("last_value"))
    obs = obs.reshape(-1, obs.shape[-1])
    acts = acts.reshape(-1, acts.shape[-1])
    old_lp = old_lp.reshape(-1)
    adv = adv.reshape(-1)
    ret = ret.reshape(-1)
    goal = None if goal is None else goal.reshape(-1, goal.shape[-1])
    history = None if history is None else history.reshape(
        -1, HISTORY_LEN, HISTORY_FRAME_DIM)
    with torch.no_grad():
        initial_dist, _ = policy.dist(obs, goal, history)
        initial_logratio = policy.squashed_log_prob(initial_dist, acts) - old_lp
        initial_ratio = initial_logratio.clamp(-20.0, 20.0).exp()
        initial_approx_kl = ((initial_ratio - 1.0) - initial_logratio).mean()
        initial_ratio_mean = initial_ratio.mean()
        # tanh is bijective on the action support, so KL between the
        # squashed policies equals KL between their base Normal policies.
        old_policy_dist = torch.distributions.Normal(
            initial_dist.loc.detach(), initial_dist.scale.detach())
    stats = {}
    epochs_completed = 0
    early_stopped = False
    for _ in range(cfg.epochs):
        d, val = policy.dist(obs, goal, history)
        lp = policy.squashed_log_prob(d, acts)
        logratio = lp - old_lp
        ratio = logratio.clamp(-20.0, 20.0).exp()
        surr1 = ratio * adv
        surr2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
        l_clip = -torch.min(surr1, surr2).mean()
        l_vf = ((val - ret) ** 2).mean()
        l_ent = -d.entropy().sum(-1).mean()
        loss = l_clip + cfg.vf_coef * l_vf + cfg.ent_coef * l_ent
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), cfg.clip_grad)

        # Keep a transaction copy of Actor parameters. A single Adam step can
        # overshoot target_kl even with a small LR; backtrack only the Actor
        # update while leaving the independent Critic update intact.
        actor_params = [
            parameter for name, parameter in policy.named_parameters()
            if not name.startswith(("value_fusion.", "value."))
        ]
        actor_before = [parameter.detach().clone() for parameter in actor_params]
        opt.step()
        epochs_completed += 1

        with torch.no_grad():
            updated_dist, _ = policy.dist(obs, goal, history)
            approx_kl = _policy_kl(old_policy_dist, updated_dist)
            kl_limited = False
            if float(approx_kl) > cfg.target_kl:
                actor_after = [parameter.detach().clone()
                               for parameter in actor_params]
                accepted = False
                # Geometric line search: find the largest safe fraction of
                # this optimizer step that respects the policy trust region.
                for fraction in (0.5, 0.25, 0.125, 0.0625,
                                 0.03125, 0.015625, 0.0):
                    for parameter, before, after in zip(
                            actor_params, actor_before, actor_after):
                        parameter.copy_(before + fraction * (after - before))
                    candidate_dist, _ = policy.dist(obs, goal, history)
                    candidate_kl = _policy_kl(old_policy_dist, candidate_dist)
                    if float(candidate_kl) <= cfg.target_kl:
                        approx_kl = candidate_kl
                        accepted = True
                        break
                if not accepted:
                    for parameter, before in zip(actor_params, actor_before):
                        parameter.copy_(before)
                    approx_kl = torch.zeros((), device=obs.device)
                # Lower only Actor's future step size after a trust-region
                # intervention. Critic keeps learning at its configured LR.
                for group in opt.param_groups:
                    if group.get("name") == "actor":
                        group["lr"] = max(group["lr"] * 0.5, 1e-6)
                kl_limited = True

            updated_dist, _ = policy.dist(obs, goal, history)
            updated_lp = policy.squashed_log_prob(updated_dist, acts)
            updated_logratio = updated_lp - old_lp
            updated_ratio = updated_logratio.clamp(-20.0, 20.0).exp()
            clip_fraction = ((updated_ratio - 1.0).abs()
                             > cfg.clip).float().mean()
            stats = {
                "clip": float(l_clip), "vf": float(l_vf), "ent": float(l_ent),
                "initial_approx_kl": float(initial_approx_kl),
                "initial_ratio_mean": float(initial_ratio_mean),
                "approx_kl": float(approx_kl),
                "clip_fraction": float(clip_fraction),
                "policy_std": float(updated_dist.scale.mean()),
                "mu_abs": float(updated_dist.mean.abs().mean()),
                "action_saturation": float((acts.abs() >= 0.99).float().mean()),
                "grad_norm": float(grad_norm),
                "return_mean": float(ret.mean()),
                "return_std": float(ret.std(unbiased=False)),
                "epochs_completed": float(epochs_completed),
                "kl_limited": float(kl_limited),
                "actor_learning_rate": float(next(
                    (group["lr"] for group in opt.param_groups
                     if group.get("name") == "actor"),
                    opt.param_groups[0]["lr"])),
            }
        if kl_limited:
            early_stopped = True
            break
    stats["early_stopped"] = float(early_stopped)
    return stats


def action_to_targets(action: np.ndarray, lo: np.ndarray,
                      hi: np.ndarray) -> np.ndarray:
    """Map normalized actions [-1,1] to bounded joint target angles."""
    a = np.clip(np.asarray(action), -1.0, 1.0)
    neutral = np.clip(np.zeros_like(lo, dtype=float), lo, hi)
    positive_span = hi - neutral
    negative_span = neutral - lo
    return neutral + np.where(a >= 0.0, a * positive_span,
                              a * negative_span)
