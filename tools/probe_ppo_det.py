"""Зонд: детерминирован ли ppo_update при одинаковом буфере."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402
import torch  # noqa: E402

from train.ppo import ActorCritic, PPOCfg, ppo_update  # noqa: E402


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    n = 512
    buf = {
        "obs": torch.tensor(rng.standard_normal((n, 140)),
                            dtype=torch.float32),
        "acts": torch.tensor(rng.standard_normal((n, 65)),
                             dtype=torch.float32),
        "logp": torch.tensor(rng.standard_normal(n), dtype=torch.float32),
        "value": torch.tensor(rng.standard_normal(n), dtype=torch.float32),
        "rew": torch.tensor(rng.standard_normal(n), dtype=torch.float32),
        "done": torch.tensor((rng.random(n) < 0.05).astype(np.float32),
                             dtype=torch.float32),
    }
    outs = []
    for _ in range(2):
        torch.manual_seed(123)
        pol = ActorCritic()
        opt = torch.optim.Adam(pol.parameters(), lr=3e-4)
        ppo_update(buf, pol, opt, PPOCfg())
        outs.append({k: v.clone() for k, v in pol.state_dict().items()})
    a, b = outs
    print("max diff", max(float((a[k] - b[k]).abs().max()) for k in a))
    import hashlib
    h = hashlib.md5(np.concatenate(
        [a[k].detach().cpu().numpy().ravel() for k in sorted(a)]
    ).tobytes()).hexdigest()[:12]
    print("hash", h)


if __name__ == "__main__":
    main()