"""Зонд T1: два прогона (bus/без bus) раздельно с WDBG-трейсом."""
import contextlib
import os
import sys
import tempfile
from multiprocessing import Process, Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.bus import FrameBus  # noqa: E402
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402


def _seed_run(path, bus_name, out_path):
    out = open(out_path, "w", encoding="utf-8")
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        _run_trainer(path, 1, 2, 42, bus_name, 4, CtrlChannel.create(),
                     Queue(), policy_mode="ppo", log=lambda *a: None)
    out.close()


def main():
    bus = FrameBus(create=True)
    procs = []
    for tag, bus_name in (("a", None), ("b", bus.name)):
        d = tempfile.mkdtemp(prefix=f"t1s_{tag}_")
        out_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "..", f"t1s_{tag}.txt")
        p = Process(target=_seed_run, args=(d, bus_name, out_path),
                    daemon=False)
        p.start()
        procs.append((p, tag))
    for p, tag in procs:
        p.join(timeout=120)
        print("done", tag, p.exitcode, flush=True)
    bus.unlink()


if __name__ == "__main__":
    main()