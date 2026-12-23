"""Зонд: воркер в том же процессе; печатает шаги/чанки/гейты."""
import os
import sys
import tempfile
import threading
import time
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import monitor.trainer as T  # noqa: E402
from monitor.ctrl import CtrlChannel  # noqa: E402


def main():
    rq = Queue()
    eq = Queue()
    cq = CtrlChannel.create()
    run_dir = tempfile.mkdtemp(prefix="eva_wi_")
    th = threading.Thread(target=T._run_worker,
                          args=(0, 1, 7, cq, eq, None, run_dir, rq, "ppo",
                                4096),
                          daemon=True)
    th.start()
    t0 = time.monotonic()
    chunks = 0
    eps = 0

    def phase(sec):
        nonlocal chunks, eps
        t = time.monotonic()
        c0, e0 = chunks, eps
        while time.monotonic() - t < sec:
            try:
                rq.get(timeout=0.2)
                chunks += 1
            except Exception:
                pass
            try:
                eq.get_nowait()
                eps += 1
            except Exception:
                pass
        print(f"  phase {sec}s: +chunks={chunks - c0} +eps={eps - e0}",
              flush=True)

    phase(6)
    cq.put("pause")
    phase(3)
    cq.put("resume")
    phase(6)
    print(f"chunks={chunks} episodes={eps} alive={th.is_alive()}")
    cq.put("stop")


if __name__ == "__main__":
    main()