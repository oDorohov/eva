"""EVA probe: ring-команда pause доходит до воркера?"""
import os
import sys
import tempfile
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.ctrl import CtrlChannel, _from_name
from monitor.trainer import _run_trainer


def main():
    # 1. семантика кольца в одном процессе
    c = CtrlChannel.create()
    c.put("pause", 0)
    c.put("resume", 0)
    a = c.poll()
    b = c.poll()
    d = c.poll()
    print(f"ring: poll1={a} poll2={b} poll3={d}")
    # 2. второй аттаччик видит то же
    c2 = _from_name(c._shm.name)
    e = c2.poll()
    print(f"attach2 poll={e}")
    c.close()
    c2.close()

    # 3. pause в живом训练ере
    tmp = tempfile.mkdtemp(prefix="eva_pause_")
    cmd = CtrlChannel.create()
    from multiprocessing import Process, Queue
    p = Process(target=_run_trainer,
                args=(tmp, 1, 2, 7, None, 10 ** 9, cmd, Queue()),
                daemon=False)
    p.start()
    import json

    def n_eps():
        recs = []
        path = os.path.join(tmp, "metrics.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(l) for l in f if l.strip()]
        return sum(r["type"] == "episode" for r in recs)

    t0 = time.monotonic()
    while time.monotonic() - t0 < 15 and n_eps() < 5:
        time.sleep(0.2)
    n1 = n_eps()
    cmd.put("pause", 0)
    time.sleep(2.0)
    n2 = n_eps()
    time.sleep(3.0)
    n3 = n_eps()
    print(f"eps: before={n1} after_pause+2s={n2} +3s={n3} "
          f"{'FROZEN' if n2 == n3 else 'STILL RUNNING'}")
    cmd.put("stop", 0)
    p.join(timeout=30)
    print(f"run_end written: {os.path.exists(os.path.join(tmp, 'metrics.jsonl'))}")


if __name__ == "__main__":
    main()