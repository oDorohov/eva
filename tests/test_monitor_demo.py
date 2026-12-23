"""EVA — этап 3.0.5: тесты demo runner (детерминизм trace,
публикация в demo-bus)."""
import os
import sys
import tempfile
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.bus import FrameBus, SRC_DEMO  # noqa: E402
from monitor.demo_runner import run_demo  # noqa: E402
from monitor.trainer import save_ckpt  # noqa: E402

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main():
    tmp = tempfile.mkdtemp()
    ck = save_ckpt(tmp, 3, [{"reward": -1.0, "length": 1.0, "ep": 0,
                             "worker": 0, "env": 0, "balance_s": 1.0,
                             "falls": 1, "success": False, "stage": 0}], 42)
    print("1. Детерминизм demo")
    t1 = run_demo(ck, trace_steps=240)
    t2 = run_demo(ck, trace_steps=240)
    check("два прогона одного checkpoint дают идентичный trace",
          t1 == t2 and len(t1) == 240, f"len {len(t1)}")
    print("2. Публикация в demo-bus")
    import threading
    bus = FrameBus(create=True)
    done = threading.Event()

    def go():
        run_demo(ck, bus_name=bus.name, trace_steps=300)
        done.set()

    threading.Thread(target=go, daemon=True).start()
    frames = 0
    demo_src = 0
    t0 = time.monotonic()
    while not done.is_set() and time.monotonic() - t0 < 10:
        r = bus.read()
        if r is not None:
            frames += 1
            demo_src += (r["source"] == SRC_DEMO)
    done.wait(10)
    # дочитываем остаток
    while True:
        r = bus.read()
        if r is None:
            break
        frames += 1
        demo_src += (r["source"] == SRC_DEMO)
    check("demo-кадры публикуются в bus", frames > 3, f"frames={frames}")
    check("все кадры помечены source=demo", frames == demo_src)
    bus.unlink()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())