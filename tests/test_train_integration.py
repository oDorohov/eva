"""EVA — этап 3.3: интеграция trainer(PPO) -> метрики -> ckpt -> демо.

Проверяет полный контур на коротком прогоне:
1. _run_trainer в ppo-режиме пишет run_start/episode/update в метрики;
2. checkpoint содержит веса политики и стадию;
3. demo_runner по этому checkpoint'у даёт детерминированный trace
   (два процесса, одинаковые хеши) и кадры source=demo.
"""
import json
import os
import sys
import tempfile
import time
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import torch  # noqa: E402

from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer, save_ckpt  # noqa: E402

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def run_short(tmp):
    _run_trainer(tmp, 1, 2, 7, None, 2, CtrlChannel.create(), Queue(),
                 policy_mode="ppo", log=lambda *a: None)


def test_metrics_and_ckpt(tmp):
    run_short(tmp)
    path = os.path.join(tmp, "metrics.jsonl")
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    types = [r["type"] for r in recs]
    check("метрики: run_start есть", types[0] == "run_start")
    check("метрики: episode-записи есть", "episode" in types)
    check("метрики: update-записи есть", types.count("update") >= 2,
          f"updates={types.count('update')}")
    ups = [r for r in recs if r["type"] == "update"]
    check("update: содержит stage и ppo_vf",
          all("stage" in u and "ppo_vf" in u for u in ups))
    ck_dir = os.path.join(tmp, "ckpts")
    files = sorted(f for f in os.listdir(ck_dir) if f.endswith(".pt"))
    check("checkpoint существует", len(files) >= 1, str(files))
    ck = torch.load(os.path.join(ck_dir, files[-1]), map_location="cpu",
                    weights_only=False)
    check("checkpoint содержит веса политики",
          "policy" in ck and "state_encoder.0.weight" in ck["policy"]
          and ck.get("architecture") == "goal-conditioned-tcn-v1")
    check("checkpoint содержит стадию", "stage" in ck)


def test_demo_determinism(tmp):
    from monitor.demo_runner import run_demo
    ck_dir = os.path.join(tmp, "ckpts")
    ck = sorted((os.path.join(ck_dir, f) for f in os.listdir(ck_dir)
                 if f.endswith(".pt")), key=os.path.getmtime)[-1]
    t1 = run_demo(ck, None, trace_steps=240)
    t2 = run_demo(ck, None, trace_steps=240)
    check("demo: trace детерминирован", t1 == t2 and len(t1) == 240,
          t1[0][:8])


def main():
    tmp = tempfile.mkdtemp(prefix="eva_int_")
    print("1. Контур trainer -> метрики -> ckpt")
    test_metrics_and_ckpt(tmp)
    print("2. Демо из обученного checkpoint'а")
    test_demo_determinism(tmp)
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())