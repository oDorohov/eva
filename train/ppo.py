"""EVA — этап 3.2: PPO-политика и clip-update (torch, GPU).

Контракты:
- наблюдение = env.observation() (173): базовое состояние + суставы +
  контакты стоп/кистей/ног, локальная гравитация и опорная геометрия
  (docs/09 § 2);
- действие = 65 значений в [-1, 1] от tanh-squashed Gaussian policy;
  log-probability учитывает якобиан tanh-преобразования;
- value head для GAE; log_std — общий параметр, инициализация 0.3 рад.

Реализация минимальная и читаемая (PPO-clip + GAE-lambda), чтобы её
можно было было ревьюить и расширять; сложность добавляется только
при застревании стадии.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

OBS_DIM = 173   # состояние + суставы + контакты/опорные точки для stand-up
ACT_DIM = 65


@dataclass
class PPOCfg:
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    ent_coef: float = 1e-3
    vf_coef: float = 0.5
    clip_grad: float = 0.5
    init_log_std: float = np.log(0.3)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM,
                 hidden: int = 256,
                 init_log_std: float = float(np.log(0.3))):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, act_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((1,), float(init_log_std)))

    def forward(self, obs: torch.Tensor):
        h = self.trunk(obs)
        return self.mu(h), self.value(h).squeeze(-1)

    def dist(self, obs: torch.Tensor):
        mu, val = self.forward(obs)
        std = self.log_std.exp().expand(mu.shape)
        d = torch.distributions.Normal(mu, std)
        return d, val

    @staticmethod
    def squashed_log_prob(dist, action: torch.Tensor) -> torch.Tensor:
        """Log-probability of tanh-squashed Gaussian actions.

        action must be in (-1, 1). The inverse tanh recovers the Gaussian
        sample and the Jacobian term accounts for the tanh transform.
        """
        eps = 1e-6
        a = action.clamp(-1.0 + eps, 1.0 - eps)
        pre_tanh = 0.5 * (torch.log1p(a) - torch.log1p(-a))
        log_det = 2.0 * (np.log(2.0) - pre_tanh
                         - torch.nn.functional.softplus(-2.0 * pre_tanh))
        return (dist.log_prob(pre_tanh) - log_det).sum(-1)

    def value_of(self, obs: np.ndarray) -> float:
        """Оценка V(s) для bootstrap на границе rollout."""
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            _, value = self.forward(t)
        return float(value[0])

    def act(self, obs: np.ndarray, deterministic: bool = False):
        """Один шаг: obs (OBS_DIM,) -> bounded action (65,), logprob, value."""
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            d, val = self.dist(t)
            raw = d.mean if deterministic else d.sample()
            action = torch.tanh(raw)
            lp = self.squashed_log_prob(d, action)
        return action[0].numpy(), float(lp[0]), float(val[0])


def gae(rewards, values, dones, gamma, lam, last_values=None):
    """GAE для независимых сред: входы (T, B), bootstrap (B,).

    last_values — V(s_T) каждой среды на границе rollout. Терминальные
    переходы маскируют bootstrap через dones; временная ось никогда не
    соединяет разные среды.
    """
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
    """Преимущества Actor и исходные returns Critic для (T, B).

    Returns вычисляются до нормализации advantages. Bootstrap последнего
    состояния передаётся отдельно для каждой независимой среды.
    """
    raw_adv = gae(rewards, values, dones, gamma, lam, last_values)
    returns = raw_adv + values
    advantages = (raw_adv - raw_adv.mean()) / (raw_adv.std(unbiased=False) + 1e-8)
    return advantages, returns


def ppo_update(buf: dict, policy: ActorCritic, opt: torch.optim.Optimizer,
               cfg: PPOCfg = PPOCfg()):
    """Один PPO-апдейт; ожидает time-major буфер (T, B, ...)."""
    obs = buf["obs"]
    acts = buf["acts"]
    old_lp = buf["logp"]
    old_val = buf["value"]
    adv, ret = gae_targets(buf["rew"], old_val, buf["done"],
                           cfg.gamma, cfg.lam, buf.get("last_value"))
    # Для PPO-суррогата порядок (T, B) не важен после GAE; GAE уже
    # посчитан отдельно по каждой среде.
    obs = obs.reshape(-1, obs.shape[-1])
    acts = acts.reshape(-1, acts.shape[-1])
    old_lp = old_lp.reshape(-1)
    adv = adv.reshape(-1)
    ret = ret.reshape(-1)
    with torch.no_grad():
        initial_dist, _ = policy.dist(obs)
        initial_logratio = (
            policy.squashed_log_prob(initial_dist, acts) - old_lp)
        initial_ratio = initial_logratio.clamp(-20.0, 20.0).exp()
        initial_approx_kl = (
            (initial_ratio - 1.0) - initial_logratio).mean()
        initial_ratio_mean = initial_ratio.mean()
    stats = {}
    for _ in range(cfg.epochs):
        d, val = policy.dist(obs)
        lp = policy.squashed_log_prob(d, acts)
        logratio = lp - old_lp
        ratio = logratio.exp()
        surr1 = ratio * adv
        surr2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
        l_clip = -torch.min(surr1, surr2).mean()
        l_vf = ((val - ret) ** 2).mean()
        # Энтропия Normal до tanh — известное приближение, сохраняем
        # его как regularizer, но отдельно диагностируем KL и clipping.
        l_ent = -d.entropy().sum(-1).mean()
        loss = l_clip + cfg.vf_coef * l_vf + cfg.ent_coef * l_ent
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(policy.parameters(), cfg.clip_grad)
        opt.step()
        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - logratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > cfg.clip).float().mean()
            stats = {
                "clip": float(l_clip),
                "vf": float(l_vf),
                "ent": float(l_ent),
                "initial_approx_kl": float(initial_approx_kl),
                "initial_ratio_mean": float(initial_ratio_mean),
                "approx_kl": float(approx_kl),
                "clip_fraction": float(clip_fraction),
                "policy_std": float(d.scale.mean()),
                "mu_abs": float(d.mean.abs().mean()),
                "action_saturation": float((acts.abs() >= 0.99).float().mean()),
                "grad_norm": float(grad_norm),
                "return_mean": float(ret.mean()),
                "return_std": float(ret.std(unbiased=False)),
            }
    return stats


def action_to_targets(action: np.ndarray, lo: np.ndarray,
                      hi: np.ndarray) -> np.ndarray:
    """[-1,1] -> целевые углы; нулевое действие соответствует нейтрали.

    Нейтраль — 0 рад, ограниченная диапазоном сустава. Положительная и
    отрицательная половины диапазона масштабируются независимо.
    """
    a = np.clip(np.asarray(action), -1.0, 1.0)
    neutral = np.clip(np.zeros_like(lo, dtype=float), lo, hi)
    positive_span = hi - neutral
    negative_span = neutral - lo
    return neutral + np.where(a >= 0.0, a * positive_span,
                              a * negative_span)