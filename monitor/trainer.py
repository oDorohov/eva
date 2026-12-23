"""EVA — monitoring, trainer-скелет (этап 3.0.3).

Процесс обучения: пул воркеров (вариант B из docs/08 § 7), каждый
воркер шагает M сред EvaBodyEnv со стабовой политикой (заглушка вместо
PPO: цель эпизода — случайный набор углов в средних 60% диапазонов;
реальная политика подменится в этапе 3.x без изменения контуров
мониторинга).

Trainer:
  - собирает посepisodeльные метрики из очередей воркеров и пишет
    runs/<ts>/metrics.jsonl (append-only);
  - слушает mailbox-команды из дашборда: pause / resume / stop /
    saveckpt и пересылает их в отдельные очереди воркеров;
  - сохраняет checkpoint'ы runs/<ts>/ckpts/ckpt_<update>.pt
    (атомарно: временный файл + os.replace);
  - выбранная среда (worker 0, env 0) публикуется через FrameBus 30 Гц.

Инвариант RNG (docs/08 § 3): seed'ы сред и стабовой политики
инициализируются только здесь и в воркерах; компоненты мониторинга
training-поток не трогают (детерминированный тест T1 — tests/test_monitor_trainer.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Process, Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import numpy as np  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402

FPS = 120
PUBLISH_HZ = 30
EPISODE_MAX_S = 10.0
SUCCESS_BALANCE_S = 5.0
STAGE = 0          # curriculum: 0=balance (этап 3.x переключит)
STAGE_NAMES = ("balance", "stand-up", "walking")
BATCH_EPISODES = 8


class StubPolicy:
    """Заглушка политики: стабильный набор углов на эпизод.

    deterministic=True (demo): цель из checkpoint'а (demo_goal);
    deterministic=False (train): новая цель на эпизод из своего RNG.
    """

    def __init__(self, seed: int, demo_goal: np.ndarray | None = None):
        self.rng = np.random.default_rng(seed)
        self.demo_goal = demo_goal
        self._ranges = None

    def new_episode_goal(self, env):
        if self._ranges is None:
            self._ranges = (env.joint_lo, env.joint_hi)
        lo, hi = self._ranges
        return self.rng.uniform(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo))

    def act(self, goal, deterministic=False):
        if deterministic and self.demo_goal is not None:
            return self.demo_goal
        return goal


def _run_worker(worker_id, n_envs, seed0, wcmd_q, ep_q, bus_name):
    from monitor.bus import FrameBus, SRC_TRAIN
    bus = FrameBus(name=bus_name, create=False) if bus_name else None
    envs = [EvaBodyEnv() for _ in range(n_envs)]
    policies = [StubPolicy(seed0 + 1000 * worker_id + 7 * i)
                for i in range(n_envs)]
    publish = (worker_id, -1)
    paused = False
    ep_ids = [0] * n_envs
    states = [None] * n_envs          # None = эпизод не начат
    while True:
        while True:
            try:
                cmd = wcmd_q.get_nowait()
            except Exception:
                break
            if cmd[0] == "pause":
                paused = True
            elif cmd[0] == "resume":
                paused = False
            elif cmd[0] == "stop":
                if bus is not None:
                    bus.close()
                return
            elif cmd[0] == "publish":
                publish = (worker_id, cmd[1])
        if paused:
            time.sleep(0.05)
            continue
        for j, env in enumerate(envs):
            st = states[j]
            if st is None:
                env.reset(stand=True)
                st = states[j] = {"t0": env.data.time, "reward": 0.0,
                                  "falls": 0, "was_fallen": env.is_fallen(),
                                  "balance": None, "steps": 0,
                                  "goal": policies[j].new_episode_goal(env)}
                env.set_targets(st["goal"])
            env.step(1)
            st["steps"] += 1
            t = env.data.time - st["t0"]
            fallen = env.is_fallen()
            if fallen and not st["was_fallen"]:
                st["falls"] += 1
                if st["balance"] is None:
                    st["balance"] = t
            st["was_fallen"] = fallen
            st["reward"] += (0.0 if fallen else 1.0) / FPS
            if bus is not None and publish == (worker_id, j) \
                    and st["steps"] % (FPS // PUBLISH_HZ) == 0:
                bus.publish(env.data.qpos.copy(), env.data.qvel.copy(),
                            time.monotonic(), st["reward"], STAGE,
                            SRC_TRAIN, ep_ids[j])
            if fallen or t >= EPISODE_MAX_S:
                ep_q.put({"worker": worker_id, "env": j, "ep": ep_ids[j],
                          "reward": round(st["reward"], 3),
                          "length": round(t, 3),
                          "balance_s": round(st["balance"] if st["balance"]
                                             is not None else t, 3),
                          "falls": st["falls"],
                          "success": (not fallen) and t >= SUCCESS_BALANCE_S,
                          "stage": STAGE})
                states[j] = None
                ep_ids[j] += 1


def save_ckpt(run_dir, update, episodes, seed):
    import torch
    ck_dir = os.path.join(run_dir, "ckpts")
    os.makedirs(ck_dir, exist_ok=True)
    path = os.path.join(ck_dir, f"ckpt_{update}.pt")
    tmp = path + ".tmp"
    torch.save({"update": update,
                "episodes": len(episodes),
                "seed": seed,
                "last_episode": episodes[-1] if episodes else None,
                "stage": STAGE,
                "stage_names": STAGE_NAMES}, tmp)
    os.replace(tmp, path)
    return path


def _run_trainer(run_dir, n_workers, n_envs, seed0, bus_name,
                 max_updates, cmd_q, ep_q, log=print):
    os.makedirs(run_dir, exist_ok=True)
    fm = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")

    def log_rec(rec):
        fm.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fm.flush()

    log_rec({"type": "run_start", "ts": time.time(), "run_dir": run_dir,
             "workers": n_workers, "envs": n_envs, "seed": seed0,
             "bus": bus_name})
    wcmds = [Queue() for _ in range(n_workers)]
    workers = [Process(target=_run_worker,
                       args=(i, n_envs, seed0, wcmds[i], ep_q, bus_name),
                       daemon=True) for i in range(n_workers)]
    for w in workers:
        w.start()
    if bus_name:
        for q in wcmds:
            q.put(("publish", 0))
    episodes: list = []
    update = 0
    paused = False
    t_start = time.monotonic()

    def drain():
        nonlocal paused
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except Exception:
                return
            kind = cmd[0]
            if kind == "pause":
                paused = True
                for q in wcmds:
                    q.put(("pause",))
                log_rec({"type": "event", "ts": time.time(),
                         "msg": "pause (dashboard)"})
            elif kind == "resume":
                paused = False
                for q in wcmds:
                    q.put(("resume",))
                log_rec({"type": "event", "ts": time.time(),
                         "msg": "resume (dashboard)"})
            elif kind == "saveckpt":
                save_ckpt(run_dir, update, episodes, seed0)
                log_rec({"type": "event", "ts": time.time(),
                         "msg": f"saveckpt {update} (dashboard)"})
            elif kind == "stop":
                raise StopIteration

    try:
        while update < max_updates:
            drain()
            if paused:
                time.sleep(0.05)
                continue
            t_ep0 = time.monotonic()
            got = 0
            while got < BATCH_EPISODES and time.monotonic() - t_ep0 < 10.0:
                drain()
                try:
                    rec = ep_q.get(timeout=0.2)
                except Exception:
                    break
                episodes.append(rec)
                log_rec({"type": "episode", **rec, "ts": time.time()})
                got += 1
            if got:
                update += 1
                recent = episodes[-20:]
                log_rec({"type": "update", "ts": time.time(),
                         "update": update,
                         "reward_mean20": round(float(np.mean(
                             [r["reward"] for r in recent])), 3),
                         "success_rate20": round(float(np.mean(
                             [r["success"] for r in recent])), 3),
                         "balance_mean20": round(float(np.mean(
                             [r["balance_s"] for r in recent])), 3),
                         "falls_sum20": int(sum(r["falls"] for r in recent)),
                         "updates_per_s": round(
                             update / max(time.monotonic() - t_start, 1e-9), 3)})
    except StopIteration:
        pass
    save_ckpt(run_dir, update, episodes, seed0)
    log_rec({"type": "run_end", "ts": time.time(), "update": update,
             "episodes": len(episodes)})
    fm.close()
    for q in wcmds:
        q.put(("stop",))
    for w in workers:
        w.join(timeout=15)
    log(f"trainer done: update={update} episodes={len(episodes)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bus", default=None)
    ap.add_argument("--max-updates", type=int, default=10 ** 9)
    a = ap.parse_args()
    _run_trainer(a.run_dir, a.workers, a.envs, a.seed, a.bus,
                 a.max_updates, Queue(), Queue())
    return 0


if __name__ == "__main__":
    sys.exit(main())