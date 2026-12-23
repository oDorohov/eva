"""Зонд: pause/resume в живом trainer'е со счётчиками и stderr воркеров."""
import json
import os
import sys
import tempfile
import threading
import time
from multiprocessing import Process, Queue  # noqa: F401

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402


def count(path):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        return sum(1 for l in f if l.strip() and '"episode"' in l)


def main():
    tmp = tempfile.mkdtemp(prefix="eva_ctl_")
    path = os.path.join(tmp, "metrics.jsonl")
    cmd_q, ep_q = CtrlChannel.create(), Queue()
    p = Process(target=_run_trainer,
                args=(tmp, 1, 2, 7, None, 10 ** 9, cmd_q, ep_q),
                daemon=False)
    p.start()
    time.sleep(8)
    n1 = count(path)
    cmd_q.put("pause")
    time.sleep(2)
    n2 = count(path)
    time.sleep(3)
    n2b = count(path)
    cmd_q.put("resume")
    for _ in range(10):
        time.sleep(2)
        n3 = count(path)
        if n3 > n2b:
            break
    print(f"n1={n1} n2={n2} n2b={n2b} n3={n3} alive={p.is_alive()}",
          flush=True)
    with open(path, encoding="utf-8") as f:
        for l in f:
            if '"event"' in l:
                print("  event:", json.loads(l)["msg"], flush=True)
    cmd_q.put("stop")
    p.join(timeout=30)
    print("run_end:", any('"run_end"' in l for l in open(path, encoding="utf-8")))


if __name__ == "__main__":
    main()