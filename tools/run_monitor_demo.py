"""EVA — запуск живьём: trainer + native viewer + web-дашборд.

Тренировка (стабовая политика) пишет метрики в runs/<ts>/metrics.jsonl
и кадры в train-bus; viewer читает train-bus (Tab — переключение на
demo-bus); дашборд на :8766 читает метрики и шлёт команды в trainer.
Демо-checkpoint: после первого saveckpt можно смотреть демо
(kommandой demo_runner с --bus demo-bus).

Запуск:  python tools/run_monitor_demo.py [--minutes N]
Остановка: Ctrl+C (trainer получает stop и сохраняет checkpoint).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from multiprocessing import Process, Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

from monitor.bus import FrameBus  # noqa: E402
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.dashboard import serve  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402

EVA = r'C:\Users\User\Documents\Strata\Workspace\eva'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--warm-start", default=None,
                    help="путь к ckpt_<N>.pt: дообучение с прошлых весов")
    ap.add_argument("--ent-coef", type=float, default=None,
                    help="override PPO entropy coefficient (exploration "
                         "pressure); default keeps PPOCfg.ent_coef")
    ap.add_argument("--lr", type=float, default=None,
                    help="override PPO learning rate; default keeps "
                         "PPOCfg.learning_rate")
    ap.add_argument("--pushes", action="store_true",
                    help="эксперимент «возмущения»: случайные толчки во "
                         "время обучения + награда за активное "
                         "восстановление (порог curriculum не меняется)")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()

    run_dir = os.path.join(EVA, "runs", datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    bus_train = FrameBus(create=True)
    bus_demo = FrameBus(create=True)
    cmd_q = CtrlChannel.create()
    ep_q = Queue()
    demo_q = Queue()

    trainer = Process(target=_run_trainer,
                      # позиция 10 = policy_mode ("ppo"), 11 = pushes,
                      # 12 = ent_coef, 13 = lr: процесс стартует через
                      # args-кортеж, не kwargs
                      args=(run_dir, a.workers, a.envs, a.seed, bus_train.name,
                            10 ** 9, cmd_q, ep_q, a.warm_start, None, "ppo",
                            a.pushes, a.ent_coef, a.lr),
                      daemon=False)
    trainer.start()

    viewer_lock = threading.Lock()
    viewer_proc = None

    def start_viewer(source="train"):
        nonlocal viewer_proc
        command = [sys.executable,
                   os.path.join(EVA, "monitor", "viewer_ext.py"),
                   "--bus", bus_train.name, "--demo-bus", bus_demo.name]
        if source == "demo":
            command.extend(["--source", "demo"])
        viewer_proc = subprocess.Popen(command)
        print(f"viewer started (source={source}, pid={viewer_proc.pid})",
              flush=True)
        return viewer_proc

    def ensure_viewer(source="train"):
        with viewer_lock:
            if viewer_proc is not None and viewer_proc.poll() is None:
                return False
            start_viewer(source)
            return True

    ensure_viewer()

    def demo_watcher():
        print("demo watcher: started", flush=True)
        while True:
            try:
                c = demo_q.get(timeout=0.5)
            except Exception:
                continue
            if c != "demo":
                continue
            try:
                reopened = ensure_viewer(source="demo")
                if reopened:
                    print("viewer was closed; reopened directly in demo mode",
                          flush=True)
                ck_dir = os.path.join(run_dir, "ckpts")
                cks = sorted((os.path.join(ck_dir, f) for f in os.listdir(ck_dir)
                              if f.startswith("ckpt_") and f.endswith(".pt")),
                             key=os.path.getmtime) if os.path.isdir(ck_dir) else []
                if not cks:
                    print("demo: no checkpoint yet", flush=True)
                    continue
                subprocess.Popen([sys.executable,
                                  os.path.join(EVA, "monitor", "demo_runner.py"),
                                  "--ckpt", cks[-1], "--bus", bus_demo.name,
                                  "--seconds", "900", "--realtime"])
                print(f"demo launched: {cks[-1]} -> {bus_demo.name}",
                      flush=True)
            except BaseException:
                import traceback
                traceback.print_exc()
                sys.stdout.flush()

    threading.Thread(target=demo_watcher, daemon=True).start()
    srv = serve(run_dir, cmd_q, a.port, demo_q=demo_q)

    print(f"run_dir : {run_dir}")
    print(f"dashboard: http://127.0.0.1:{a.port}")
    print(f"viewer  : native MuJoCo window (Tab — train/demo, F — оверлей)")
    print(f"авто-стоп через {a.minutes:.0f} мин или Ctrl+C")
    t_end = time.monotonic() + a.minutes * 60
    try:
        while time.monotonic() < t_end and trainer.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    cmd_q.put("stop")
    trainer.join(timeout=30)
    with viewer_lock:
        if viewer_proc is not None and viewer_proc.poll() is None:
            viewer_proc.terminate()
            try:
                viewer_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                viewer_proc.kill()
    srv.shutdown()
    bus_train.close()
    bus_demo.close()
    print("сессия завершена; checkpoint'ы в", os.path.join(run_dir, "ckpts"))
    return 0


if __name__ == "__main__":
    sys.exit(main())