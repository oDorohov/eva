"""EVA — визуализатор физического тела (Этап 2).

Запуск (из каталога eva/):
    python tools/view_body.py

Открывает окно MuJoCo с физическим телом непосредственно из MJCF-модели
(body/humanoid.xml) — без заготовленных анимаций: в реальном времени
работают гравитация, контакты с полом и приводы суставов.

Управление:
    мышь, левая кнопка  — вращение камеры
    колесо мыши         — приближение / отдаление
    Пробел              — пауза / продолжение симуляции
    R                   — сброс: тело снова стоит
    P                   — толчок в корпус (возмущение)
    H                   — приводы: удержание позы / свободное падение
    G                   — следующий жест кисти (по кругу библиотеки)
    Esc / закрыть окно  — выход

Режимы:
    HOLD (по умолчанию) — приводы удерживают позу покоя (цели = 0),
                          тело стоит на ногах.
    FREE                — усиление приводов обнуляется, работает только
                          гравитация: тело падает — можно наблюдать
                          гравитацию, контакты и падение.

Для наблюдений за обучением (Этап 3) достаточно заменить содержимое
controller_step() на вызов политики (наблюдение -> действие); цикл
реального времени и синхронизация с окном не меняются.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
from body.gestures import GESTURE_ORDER, gesture_to_targets  # noqa: E402
from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402

# GLFW-коды клавиш (key_callback получает их напрямую).
KEY_SPACE = 32
KEY_R = 82
KEY_P = 80
KEY_H = 72
KEY_G = 71

PUSH_FORCE_N = 150.0        # сила толчка в корпус, Н
PUSH_DURATION_S = 0.2       # длительность толчка, с
MAX_CATCHUP_S = 0.1         # максимум догона физики за один кадр, с


class ViewerApp:
    """Состояние визуализатора: режим, пауза, толчки, сброс."""

    def __init__(self) -> None:
        self.env = EvaBodyEnv()
        self.env.reset(stand=True)
        self.env.set_targets(np.zeros(len(JOINT_NAMES)))
        self._kp0 = self.env.model.actuator_gainprm[:, 0].copy()
        self.hold = True          # True: приводы держат позу; False: свободное тело
        self.paused = False
        self.gesture_idx = 0      # текущий жест из GESTURE_ORDER
        self.action: str | None = None   # команда из окна, обрабатывается в цикле
        self._push_left = 0
        self._chest = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_BODY, "chest")

    # --- команды -------------------------------------------------------------
    def on_key(self, key: int) -> None:
        """Обработчик окна (вызывается из потока рендеринга): ставим задачу."""
        if key == KEY_SPACE:
            self.action = "pause"
        elif key == KEY_R:
            self.action = "reset"
        elif key == KEY_P:
            self.action = "push"
        elif key == KEY_H:
            self.action = "hold"
        elif key == KEY_G:
            self.action = "gesture"

    def current_gesture(self) -> str:
        return GESTURE_ORDER[self.gesture_idx]

    def controller_step(self) -> None:
        """Управляющие воздействия текущего кадра.

        HOLD — приводы держат текущий жест (или позу покоя);
        FREE — приводы обесточены.
        Этап 3: здесь будет вызов обученной политики (наблюдение -> действие).
        """
        if self.hold:
            self.env.model.actuator_gainprm[:, 0] = self._kp0
            name = self.current_gesture()
            self.env.set_targets(gesture_to_targets(name))
        else:
            self.env.model.actuator_gainprm[:, 0] = 0.0

    def _apply_action(self) -> None:
        a, self.action = self.action, None
        env = self.env
        if a == "pause":
            self.paused = not self.paused
        elif a == "reset":
            env.reset(stand=True)
            self.gesture_idx = 0
            env.set_targets(gesture_to_targets(self.current_gesture()))
            self._push_left = 0
            self.hold = True
        elif a == "push":
            env.data.xfrc_applied[self._chest, :3] = [PUSH_FORCE_N, 0.0, 0.0]
            self._push_left = int(PUSH_DURATION_S * 120)
        elif a == "hold":
            self.hold = not self.hold
        elif a == "gesture":
            self.gesture_idx = (self.gesture_idx + 1) % len(GESTURE_ORDER)

    # --- статус ----------------------------------------------------------------
    def status(self) -> tuple[str, str]:
        env = self.env
        left = (f"t = {env.data.time:6.1f} c   tаз h = {env.pelvis_height():.2f} m   "
                f"{'ПАЛ' if env.is_fallen() else 'СТОИТ'}")
        right = (f"режим: {'HOLD (приводы)' if self.hold else 'FREE (гравитация)'}   "
                 f"жест: {self.current_gesture()}   "
                 f"{'ПАУЗА' if self.paused else 'СИМУЛЯЦИЯ'}\n"
                 "Пробел — пауза | R — сброс | P — толчок | H — приводы | G — жест")
        return left, right


def main() -> int:
    app = ViewerApp()
    env = app.env
    dt = env.model.opt.timestep

    with mujoco.viewer.launch_passive(
            env.model, env.data, key_callback=app.on_key) as viewer:
        # камера: смотреть на тело сбоку-сверху
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -15.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.8]

        last = time.perf_counter()
        acc = 0.0
        while viewer.is_running():
            now = time.perf_counter()
            frame = now - last
            last = now

            app._apply_action()

            if not app.paused:
                # реальное время: догоняем физику до Wall-clock
                acc += min(frame, MAX_CATCHUP_S)
                n = int(acc / dt)
                if n > 0:
                    acc -= n * dt
                    app.controller_step()
                    for _ in range(min(n, 30)):
                        env.step(1)
                        if app._push_left > 0:
                            app._push_left -= 1
                            if app._push_left == 0:
                                env.data.xfrc_applied[app._chest, :3] = 0.0

            left, right = app.status()
            viewer.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150,
                 mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right),
            ])
            viewer.sync()
            time.sleep(0.002)   # не грузить CPU, пока окно рисует

    return 0


if __name__ == "__main__":
    sys.exit(main())