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
                 hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.mu = nn.Linear(hidden, act_dim)
        self.value = nn.Linear(hidden, 1)
        self.log_std = nn.Parameter(torch.full((1,), float(
            np.log(0.3))))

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

    def act(self, obs: np.ndarray, deterministic: bool = False):
        """Один шаг: obs (OBS_DIM,) -> bounded action (65,), logprob, value."""
        with torch.no_grad():
            t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            d, val = self.dist(t)
            raw = d.mean if deterministic else d.sample()
            action = torch.tanh(raw)
            lp = self.squashed_log_prob(d, action)
        return action[0].numpy(), float(lp[0]), float(val[0])


def gae(rewards, values, dones, gamma, lam):
    """values/rewards/dones: (T, B) float tensors; returns (T, B) adv."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        next_value = values[t + 1] if t + 1 < T else 0.0
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last = delta + gamma * lam * next_nonterminal * last
        adv[t] = last
    return adv


def gae_targets(rewards, values, dones, gamma, lam):
    """Вернуть нормализованные преимущества Actor и исходные returns Critic.

    Returns вычисляются ДО нормализации advantages: Value Head должен
    обучаться на реальной шкале discounted returns, а не на z-score.
    """
    raw_adv = gae(rewards, values, dones, gamma, lam)
    returns = raw_adv + values
    advantages = (raw_adv - raw_adv.mean()) / (raw_adv.std() + 1e-8)
    return advantages, returns


def ppo_update(buf: dict, policy: ActorCritic, opt: torch.optim.Optimizer,
               cfg: PPOCfg = PPOCfg()):
    """Один PPO-апдейт по буферу; возвращает статистику лоссов."""
    obs = buf["obs"]
    acts = buf["acts"]
    old_lp = buf["logp"]
    old_val = buf["value"]
    adv, ret = gae_targets(buf["rew"], old_val, buf["done"],
                           cfg.gamma, cfg.lam)
    stats = {}
    for _ in range(cfg.epochs):
        d, val = policy.dist(obs)
        lp = policy.squashed_log_prob(d, acts)
        ratio = (lp - old_lp).exp()
        surr1 = ratio * adv
        surr2 = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
        l_clip = -torch.min(surr1, surr2).mean()
        l_vf = ((val - ret) ** 2).mean()
        l_ent = -d.entropy().sum(-1).mean()
        loss = l_clip + cfg.vf_coef * l_vf + cfg.ent_coef * l_ent
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), cfg.clip_grad)
        opt.step()
        stats = {"clip": float(l_clip.detach()), "vf": float(l_vf.detach()),
                 "ent": float(l_ent.detach())}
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