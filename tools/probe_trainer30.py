"""Зонд: trainer 30 секунд, печать счётчиков метрик по времени."""
import json
import os
import sys
import tempfile
import threading
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402


def main():
    import faulthandler
    import time
    faulthandler.dump_traceback_later(15, repeat=True)
    t0 = time.monotonic()
    tmp = tempfile.mkdtemp(prefix="eva_probe_")
    th = threading.Thread(target=_run_trainer,
                          args=(tmp, 1, 2, 7, None, 3, CtrlChannel.create(),
                                Queue()),
                          daemon=True)
    th.start()
    path = os.path.join(tmp, "metrics.jsonl")
    for mark in (10, 30, 60, 90):
        while __import__("time").monotonic() < t0 + mark:
            pass
        recs = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(l) for l in f if l.strip()]
        types = {}
        for r in recs:
            types[r["type"]] = types.get(r["type"], 0) + 1
        print(f"t={mark:>2}s {types}", flush=True)
        if r and recs and recs[-1]["type"] == "run_end":
            break
    t0 = None
    th.join(timeout=5)


if __name__ == "__main__":
    import time
    t0 = time.monotonic()
    main()