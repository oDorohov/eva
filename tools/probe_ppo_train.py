"""Зонд: сколько строк transition'ов набирает trainer за N секунд."""
import os
import sys
import tempfile
import time
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_worker  # noqa: E402


def main():
    rq = Queue()
    eq = Queue()
    cq = CtrlChannel.create()
    run_dir = tempfile.mkdtemp(prefix="eva_ppo_")
    import multiprocessing as mp
    w = mp.Process(target=_run_worker,
                   args=(0, 2, 7, cq, eq, None, run_dir, rq, "ppo"),
                   daemon=True)
    w.start()
    t0 = time.monotonic()
    rows = 0
    eps = 0
    ver = 0
    import torch
    from train.ppo import ActorCritic
    dummy = {k: torch.zeros_like(v).numpy()
             for k, v in ActorCritic().state_dict().items()}
    wdir = os.path.join(run_dir, "weights")
    os.makedirs(wdir, exist_ok=True)
    while time.monotonic() - t0 < 30:
        ver += 1
        np.savez(os.path.join(wdir, f"w_{ver}.npz"), **dummy)
        cq.put("weights", ver)
        time.sleep(1.0)
        try:
            item = rq.get(timeout=0.2)
            rows += item[2].shape[0]
        except Exception:
            pass
        try:
            eq.get_nowait()
            eps += 1
        except Exception:
            pass
    print(f"rows={rows} episodes={eps} rate={rows/30:.0f} rows/s")
    cq.put("stop")
    w.join(timeout=5)

if __name__ == "__main__":
    main()