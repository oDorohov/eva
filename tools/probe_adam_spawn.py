"""Репро: Adam-конструктор на фоне spawn-детей, грузящих torch."""
import multiprocessing as mp
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import torch  # noqa: E402


def child_importer():
    import torch  # noqa: F401
    time.sleep(5)


def main():
    t0 = time.time()
    ps = [mp.Process(target=child_importer, daemon=True) for _ in range(2)]
    for p in ps:
        p.start()
    from train.ppo import ActorCritic
    t1 = time.time()
    p = ActorCritic()
    o = torch.optim.Adam(p.parameters(), lr=3e-4)
    print(f"torch import {t1 - t0:.1f}s, adam {time.time() - t1:.1f}s")
    for p in ps:
        p.join(timeout=10)


if __name__ == "__main__":
    main()