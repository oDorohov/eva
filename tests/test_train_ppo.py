"""EVA — этап 3.2: smoke-тесты PPO (rollout, GAE, clip-update,
преобразование действия в целевые углы)."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402
from train.ppo import (OBS_DIM, ACT_DIM, GOAL_DIM, HISTORY_LEN,
                       HISTORY_FRAME_DIM, ActorCritic, PPOCfg,
                       action_to_targets, gae, gae_targets, make_ppo_optimizer, ppo_update)
from train.stages import EpisodeState, initial_pose, step_reward  # noqa: E402

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def collect(policy, env, T=200):
    ep = initial_pose(0, env)
    obs, acts, logps, vals, rews, dones = [], [], [], [], [], []
    for t in range(T):
        o = env.observation()
        a, lp, v = policy.act(o, deterministic=False)
        env.set_targets(action_to_targets(a, env.joint_lo, env.joint_hi))
        env.step(1)
        r = step_reward(0, env, ep)
        done = env.is_fallen() or env.data.time - ep.height_prev >= 1e9  # never
        obs.append(o)
        acts.append(a)
        logps.append(lp)
        vals.append(v)
        rews.append(r)
        dones.append(1.0 if done else 0.0)
        if done:
            ep = initial_pose(0, env)
    z = lambda lst, n: torch.tensor(lst, dtype=torch.float32).reshape(len(lst), n)  # noqa: E731
    return {"obs": torch.tensor(np.array(obs), dtype=torch.float32),
            "acts": torch.tensor(np.array(acts), dtype=torch.float32),
            "logp": torch.tensor(logps, dtype=torch.float32),
            "value": torch.tensor(vals, dtype=torch.float32),
            "rew": torch.tensor(rews, dtype=torch.float32),
            "done": torch.tensor(dones, dtype=torch.float32)}




def test_squashed_actions_match_ppo_logprob():
    torch.manual_seed(17)
    policy = ActorCritic()
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    action, old_logp, _ = policy.act(obs)
    assert action.shape == (65,)
    assert np.all(np.abs(action) < 1.0)
    with torch.no_grad():
        dist, _ = policy.dist(torch.as_tensor(obs).unsqueeze(0))
        new_logp = policy.squashed_log_prob(
            dist, torch.as_tensor(action).unsqueeze(0))
    assert np.isfinite(old_logp)
    assert torch.allclose(new_logp, torch.tensor([old_logp]), atol=1e-5)


def test_squashed_actions_never_need_environment_clipping():
    torch.manual_seed(23)
    policy = ActorCritic()
    for _ in range(32):
        action, _, _ = policy.act(np.zeros(OBS_DIM, dtype=np.float32))
        assert np.all(action >= -1.0) and np.all(action <= 1.0)

def test_gae_targets_keep_critic_returns_unnormalized():
    rewards = torch.tensor([[1.0], [2.0]])
    values = torch.tensor([[10.0], [20.0]])
    dones = torch.zeros_like(rewards)
    advantages, returns = gae_targets(
        rewards, values, dones, gamma=1.0, lam=1.0,
        last_values=torch.tensor([30.0]))
    assert torch.allclose(returns, torch.tensor([[33.0], [32.0]]))
    assert torch.allclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(advantages.std(unbiased=False),
                          torch.tensor(1.0), atol=1e-6)


def test_gae_keeps_parallel_environments_independent_and_bootstraps():
    # Две независимые среды: bootstrap второй среды не должен попадать
    # в траекторию первой, а terminal первой маскирует её bootstrap.
    rewards = torch.tensor([[1.0, 10.0], [2.0, 20.0]])
    values = torch.zeros_like(rewards)
    dones = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    last_values = torch.tensor([100.0, 30.0])
    adv = gae(rewards, values, dones, gamma=1.0, lam=1.0,
              last_values=last_values)
    expected = torch.tensor([[3.0, 60.0], [2.0, 50.0]])
    assert torch.allclose(adv, expected)


def test_actor_critic_respects_configured_initial_std():
    policy = ActorCritic(init_log_std=float(np.log(0.12)))
    assert np.isclose(float(policy.log_std.exp()), 0.12, atol=1e-6)


def test_ppo_config_matches_120hz_control_horizon():
    cfg = PPOCfg()
    assert cfg.gamma == 0.999
    assert cfg.lam == 0.995
    assert cfg.learning_rate == 1e-4
    assert cfg.target_kl == 0.015
    assert cfg.clip == 0.15


def test_ppo_stops_epochs_when_exact_kl_exceeds_target():
    torch.manual_seed(303)
    policy = ActorCritic()
    T, B = 8, 2
    obs = torch.randn(T, B, OBS_DIM)
    goal = torch.randn(T, B, GOAL_DIM)
    history = torch.randn(T, B, HISTORY_LEN, HISTORY_FRAME_DIM)
    with torch.no_grad():
        dist, values = policy.dist(
            obs.reshape(-1, OBS_DIM),
            goal.reshape(-1, GOAL_DIM),
            history.reshape(-1, HISTORY_LEN, HISTORY_FRAME_DIM))
        actions = torch.tanh(dist.sample())
        logp = policy.squashed_log_prob(dist, actions)
    buf = {
        "obs": obs, "goal": goal, "history": history,
        "acts": actions.reshape(T, B, ACT_DIM),
        "logp": logp.reshape(T, B), "value": values.reshape(T, B),
        "rew": torch.randn(T, B), "done": torch.zeros(T, B),
        "last_value": torch.zeros(B),
    }
    cfg = PPOCfg(learning_rate=0.1, target_kl=1e-8, epochs=4)
    opt = make_ppo_optimizer(policy, cfg)
    stats = ppo_update(buf, policy, opt, cfg)
    assert stats["early_stopped"] == 1.0
    assert stats["kl_limited"] == 1.0
    assert stats["epochs_completed"] == 1.0
    assert stats["approx_kl"] <= cfg.target_kl + 1e-8
    assert stats["actor_learning_rate"] < cfg.learning_rate



def test_goal_and_history_condition_the_policy():
    torch.manual_seed(101)
    policy = ActorCritic()
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    history = np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)
    goal_a = np.zeros(GOAL_DIM, dtype=np.float32)
    goal_b = goal_a.copy()
    goal_b[0] = 0.4
    goal_b[65] = 1.0
    a1, _, _ = policy.act(obs, goal_a, history, deterministic=True)
    a2, _, _ = policy.act(obs, goal_b, history, deterministic=True)
    assert a1.shape == (ACT_DIM,)
    assert not np.allclose(a1, a2)
    history[-1, 0] = 0.8
    a3, _, _ = policy.act(obs, goal_a, history, deterministic=True)
    assert not np.allclose(a1, a3)


def test_goal_history_ppo_update_is_finite():
    torch.manual_seed(102)
    policy = ActorCritic()
    cfg = PPOCfg()
    opt = make_ppo_optimizer(policy, cfg)
    T, B = 8, 2
    obs = torch.randn(T, B, OBS_DIM)
    goal = torch.randn(T, B, GOAL_DIM)
    history = torch.randn(T, B, HISTORY_LEN, HISTORY_FRAME_DIM)
    with torch.no_grad():
        dist, values = policy.dist(
            obs.reshape(-1, OBS_DIM),
            goal.reshape(-1, GOAL_DIM),
            history.reshape(-1, HISTORY_LEN, HISTORY_FRAME_DIM))
        actions = torch.tanh(dist.sample())
        logp = policy.squashed_log_prob(dist, actions)
    buf = {
        "obs": obs, "goal": goal, "history": history,
        "acts": actions.reshape(T, B, ACT_DIM),
        "logp": logp.reshape(T, B), "value": values.reshape(T, B),
        "rew": torch.randn(T, B), "done": torch.zeros(T, B),
        "last_value": torch.zeros(B),
    }
    stats = ppo_update(buf, policy, opt, cfg)
    assert all(np.isfinite(list(stats.values())))
    assert 1 <= stats["epochs_completed"] <= cfg.epochs
    assert np.isfinite(stats["approx_kl"])


def test_ppo():
    torch.manual_seed(0)
    policy = ActorCritic()
    cfg = PPOCfg()
    opt = make_ppo_optimizer(policy, cfg)
    env = EvaBodyEnv()
    buf = collect(policy, env, 200)
    env.reset(stand=True)
    obs = env.observation()
    check("env observation: 182 компонента", obs.shape == (OBS_DIM,) and OBS_DIM == 182)
    check("observation: локальная гравитация направлена вниз в стойке",
          np.allclose(obs[145:148], [0.0, 0.0, -1.0], atol=1e-6))
    check("observation: опорные координаты конечны",
          np.isfinite(obs[148:169]).all())
    check("observation: шесть контактных флагов бинарны",
          np.isin(obs[143:145].tolist() + obs[169:173].tolist(),
                  [0.0, 1.0]).all())
    check("observation: блок равновесия конечен и в допустимых границах",
          np.isfinite(obs[173:182]).all()
          and abs(obs[177]) <= 0.5
          and obs[178] in (0.0, 1.0) and obs[179] in (0.0, 1.0)
          and np.all(np.abs(obs[180:182]) <= 3.0))
    check("rollout: формы буфера", buf["obs"].shape == (200, OBS_DIM)
          and OBS_DIM == 182 and buf["acts"].shape == (200, 65)
          and buf["rew"].shape == (200,))
    adv = gae(buf["rew"].unsqueeze(1), buf["value"].unsqueeze(1),
              buf["done"].unsqueeze(1), 0.99, 0.95)
    check("gae: форма (T,1) и конечность", adv.shape == (200, 1)
          and torch.isfinite(adv).all())
    buf1 = {k: v.unsqueeze(1) for k, v in buf.items()}
    params_before = [p.detach().clone() for p in policy.parameters()]
    s1 = ppo_update(buf1, policy, opt, cfg)
    params_changed = any(
        not torch.equal(before, after.detach())
        for before, after in zip(params_before, policy.parameters()))
    check("ppo_update: лоссы конечны",
          all(np.isfinite(list(s1.values()))), str(s1))
    check("ppo_update: rollout собран текущей политикой",
          abs(s1["initial_approx_kl"]) < 1e-5
          and abs(s1["initial_ratio_mean"] - 1.0) < 1e-5,
          f"KL={s1['initial_approx_kl']:.2e}, "
          f"ratio={s1['initial_ratio_mean']:.6f}")
    check("ppo_update: параметры Actor/Critic реально изменились",
          params_changed)
    check("ppo_update: Critic использует отдельный value trunk",
          hasattr(policy, "value_fusion"))
    # A value-only loss must not produce gradients in Actor encoders/trunk.
    policy.zero_grad(set_to_none=True)
    _, value_only = policy.dist(
        torch.randn(4, OBS_DIM), torch.randn(4, GOAL_DIM),
        torch.randn(4, HISTORY_LEN, HISTORY_FRAME_DIM))
    value_only.sum().backward()
    actor_grads = [
        p.grad for name, p in policy.named_parameters()
        if not name.startswith(("value_fusion.", "value."))
    ]
    check("ppo_update: Critic gradient не проникает в Actor",
          all(g is None for g in actor_grads))
    s2 = ppo_update(buf1, policy, opt, cfg)
    check("ppo_update: второй апдейт конечен",
          all(np.isfinite(list(s2.values()))), str(s2))
    a, lp, v = policy.act(env.observation(), deterministic=True)
    check("deterministic act: форма (65,) и конечность",
          a.shape == (65,) and np.isfinite(a).all() and np.isfinite(lp))
    lo = env.joint_lo
    hi = env.joint_hi
    tgt = action_to_targets(a, lo, hi)
    check("targets внутри joint-ограничений",
          bool(((tgt >= lo - 1e-9) & (tgt <= hi + 1e-9)).all()))
    neutral = np.clip(np.zeros_like(lo), lo, hi)
    zero_targets = action_to_targets(np.zeros_like(lo), lo, hi)
    check("нулевое действие соответствует нейтральной позе",
          np.allclose(zero_targets, neutral, atol=1e-9))
    check("границы действия отображаются в границы суставов",
          np.allclose(action_to_targets(-np.ones_like(lo), lo, hi), lo)
          and np.allclose(action_to_targets(np.ones_like(hi), lo, hi), hi))
    check("grads flowing", any(p.grad is not None and p.grad.abs().sum() > 0
                               for p in policy.parameters()))


def main():
    print("1. Squashed Gaussian action/log-probability")
    test_squashed_actions_match_ppo_logprob()
    test_squashed_actions_never_need_environment_clipping()
    print("  [OK] bounded actions and corrected log-probability")
    print("2. PPO GAE targets")
    test_gae_targets_keep_critic_returns_unnormalized()
    test_gae_keeps_parallel_environments_independent_and_bootstraps()
    test_actor_critic_respects_configured_initial_std()
    test_goal_and_history_condition_the_policy()
    test_goal_history_ppo_update_is_finite()
    print("  [OK] per-environment GAE, bootstrap, goal/history conditioning")
    print("3. PPO smoke")
    test_ppo()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())