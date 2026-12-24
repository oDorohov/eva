"""EVA — превью ПОД УПРАВЛЕНИЕМ НЕЙРОСЕТИ: MuJoCo Viewer + политика.

Скелет ставится в идеальную вертикальную позу (та же, с которой стартует
обучение); с первого же шага приводами управляет PPO-политика из
чекпоинта (детерминированный режим — среднее распределения, без шума).
Никаких толчков и внешних сил — чистая гравитация и контакты.

Запуск:  python tools/view_policy.py [путь_к_ckpt.pt]
        без аргумента берётся последний чекпоинт последнего прогона.

Управление в окне:
- R — сброс в вертикальную позу (повторить падение);
- Esc или закрыть окно — выход.

Телеметрия каждые 2 с: время, высота таза, наклон, fallen, контакт стоп.
"""
from __future__ import annotations

import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402
from train.ppo import ActorCritic, action_to_targets  # noqa: E402


def latest_ckpt() -> str:
    runs = sorted(glob.glob(os.path.join(HERE, "..", "runs", "2026*")))
    if not runs:
        raise SystemExit("нет прогонов в runs/")
    cks = sorted(glob.glob(os.path.join(runs[-1], "ckpts", "ckpt_*.pt")),
                 key=os.path.getmtime)
    if not cks:
        raise SystemExit(f"нет чекпоинтов в {runs[-1]}")
    return cks[-1]


def main() -> int:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else latest_ckpt()
    ck = torch.load(ckpt, map_location="cpu")
    if ck.get("policy") is None:
        raise SystemExit(f"в {ckpt} нет policy-векторов")
    policy = ActorCritic()
    policy.load_state_dict({k: torch.as_tensor(v) for k, v in ck["policy"].items()})
    policy.eval()
    print("чекпоинт: %s (update %s, stage %s)"
          % (os.path.basename(ckpt), ck.get("update"), ck.get("stage")),
          flush=True)

    env = EvaBodyEnv()
    env.reset(stand=True)
    env.step(10)          # посадка: стопы были в 5 мм над полом
    r_on, l_on = env.feet_on_floor()
    print("старт: таз=%.3f м, наклон=%.1f°, стопы=(%s, %s)"
          % (env.pelvis_height(), env.trunk_tilt_deg(), r_on, l_on),
          flush=True)

    t0 = time.monotonic()
    last_tel = t0

    def key_callback(keycode):
        nonlocal t0
        if keycode == ord("R"):
            env.reset(stand=True)
            env.step(10)
            t0 = time.monotonic()

    print("R — сброс в вертикальную позу; Esc — выход.", flush=True)
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      key_callback=key_callback) as viewer:
        while viewer.is_running():
            target_t = time.monotonic() - t0
            guard = 0
            while env.data.time < target_t and guard < 240:
                o = env.observation()
                a, _, _ = policy.act(o, deterministic=True)
                env.set_targets(action_to_targets(a, env.joint_lo,
                                                  env.joint_hi))
                mujoco.mj_step(env.model, env.data)
                guard += 1
                if not (np.isfinite(env.data.qpos).all()
                        and np.isfinite(env.data.qvel).all()):
                    # Слайсер словил NaN (экстремальные углы суставов):
                    # без guard'а MuJoCo роняет процесс — сбрасываем позу.
                    print("NaN в симуляции — сброс в вертикальную позу",
                          flush=True)
                    env.reset(stand=True)
                    env.step(10)
                    t0 = time.monotonic()
                    break
            viewer.sync()
            now = time.monotonic()
            if now - last_tel >= 2.0:
                last_tel = now
                r_on, l_on = env.feet_on_floor()
                print("t=%.1f с  таз=%.3f м  наклон=%.0f°  fallen=%s  "
                      "стопы=(%s, %s)"
                      % (env.data.time, env.pelvis_height(),
                         env.trunk_tilt_deg(), env.is_fallen(), r_on, l_on),
                      flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())