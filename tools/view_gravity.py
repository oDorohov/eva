"""EVA — чистая физика без нейросети: MuJoCo Viewer в реальном времени.

Условия (запрос 23.12):
- текущая модель EVA (body/humanoid.xml, та же, что в обучении);
- исходная вертикальная поза (стойка: таз 0.83 м, свободный сустав в
  типичной стойке — как env.reset(stand=True));
- приводы обесточены: у position-актюаторов gainprm (kp) и gainprm (kv)
  обнулены — нейросеть не управляет и привода тоже не толкают;
- никаких внешних сил и толчков;
- симуляция под действием гравитации, темп — реальное время.

Управление в окне:
- R — сброс в исходную вертикальную позу (повторить падение);
- Esc или закрыть окно — выход.

Телеметрия каждые 2 с пишется в stdout: время, высота таза, наклон,
признак падения, число контактов — чтобы «как падает» можно было
соотнести с числами.

Запуск:  python tools/view_gravity.py
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                ".."))
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402


def main() -> int:
    env = EvaBodyEnv()

    def zero_gains():
        # position-актюатор: сила = kp*(ctrl - q) + kv*qd; kp = kv = 0
        # => привода не создают усилий. mj_resetData усиления не сбрасывает,
        # поэтому обнуляем после каждого reset.
        env.model.actuator_gainprm[:, 0] = 0.0
        env.model.actuator_gainprm[:, 1] = 0.0

    env.reset(stand=True)      # исходная вертикальная поза
    zero_gains()               # обесточить приводы
    for i in range(env.model.nu):
        env.data.ctrl[i] = 0.0  # цели тоже нулевые (на случай чего)

    t0 = time.monotonic()
    last_tel = t0

    def key_callback(keycode):
        nonlocal t0
        if keycode == ord("R"):
            env.reset(stand=True)
            zero_gains()
            for i in range(env.model.nu):
                env.data.ctrl[i] = 0.0
            t0 = time.monotonic()

    print("MuJoCo Viewer: EVA без нейросети, чистая гравитация.")
    print("R — сброс в вертикальную позу; Esc — выход.", flush=True)
    with mujoco.viewer.launch_passive(env.model, env.data,
                                      key_callback=key_callback) as viewer:
        while viewer.is_running():
            # реальное время: догоняем симуляцию под часы
            target_t = time.monotonic() - t0
            guard = 0
            while env.data.time < target_t and guard < 240:
                mujoco.mj_step(env.model, env.data)
                guard += 1
            viewer.sync()
            now = time.monotonic()
            if now - last_tel >= 2.0:
                last_tel = now
                print("t=%.1f с  таз=%.3f м  наклон=%.0f°  fallen=%s  "
                      "контактов=%d"
                      % (env.data.time, env.pelvis_height(),
                         env.trunk_tilt_deg(), env.is_fallen(),
                         env.data.ncon), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())