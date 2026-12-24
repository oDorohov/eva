"""EVA — monitoring, external viewer (этап 3.0.2).

Нативное окно MuJoCo, которое НЕ шагает физику обучения: читает
снимки qpos/qvel из shared-state bus (docs/08 § 2) и выставляет их
в свою копию MjData (только кинематика mj_forward). Клавиши:
    Tab — переключение источника train/demo;
    F   — вкл/выкл оверлей.
Если кадры протухли (trainer на паузе/упал) — последний кадр с меткой
STALE и временем последнего снимка. Частично записанные кадры bus
отсекает сам (seqlock + crc), вьюер их просто не видит.

Запуск:  python monitor/viewer_ext.py --bus NAME [--demo-bus NAME]
"""
from __future__ import annotations

import argparse
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402,F401
import numpy as np  # noqa: E402

from monitor.bus import FrameBus, SRC_DEMO, SRC_TRAIN  # noqa: E402

DEFAULT_XML = r'C:\Users\User\Documents\Strata\Workspace\eva\body\humanoid.xml'
STALE_S = 1.0
KEY_TAB = 258           # GLFW_KEY_TAB (специальный ключ, не ASCII-код 9)
KEY_F = 70
from train.stages import STAGE_NAMES as STAGES  # noqa: E402


def apply_frame(bus: FrameBus, model, data) -> tuple[dict | None, bool]:
    """Один шаг вьюера: прочитать кадр, выставить в data.

    Возвращает (запись или None, stale-флаг). None означает «нового
    кадра нет» (в т.ч. частично записанный — bus его пропустил).
    """
    r = bus.read()
    stale = False
    if r is not None:
        nq = model.nq
        data.qpos[:nq] = r["qpos"][:nq]
        nv = model.nv
        data.qvel[:nv] = r["qvel"][:nv]
        mujoco.mj_forward(model, data)
        stale = (time.monotonic() - r["ts"]) > STALE_S
    return r, stale


class ExternalViewer:
    def __init__(self, xml: str, bus_train: FrameBus,
                 bus_demo: FrameBus | None,
                 initial_source: str = SRC_TRAIN):
        self.model = mujoco.MjModel.from_xml_path(xml)
        self.data = mujoco.MjData(self.model)
        self.buses = {SRC_TRAIN: bus_train}
        if bus_demo is not None:
            self.buses[SRC_DEMO] = bus_demo
        if initial_source not in self.buses:
            raise ValueError(f"Источник {initial_source!r} недоступен")
        self.source = initial_source
        self.overlay = True
        self.fps = 0.0
        self._last_rec: dict | None = None
        self._last_ts = 0.0
        self._t_fps = time.monotonic()
        self._n_fps = 0

    def on_key(self, key: int) -> None:
        if key == KEY_TAB and self.buses:
            others = [s for s in (SRC_TRAIN, SRC_DEMO) if s in self.buses]
            self.source = others[(others.index(self.source) + 1) % len(others)]
        elif key == KEY_F:
            self.overlay = not self.overlay

    def step(self, viewer) -> None:
        rec, stale = apply_frame(self.buses[self.source],
                                 self.model, self.data)
        if rec is not None:
            self._last_rec = rec
            self._last_ts = rec["ts"]
        self._n_fps += 1
        now = time.monotonic()
        if now - self._t_fps >= 1.0:
            self.fps = self._n_fps / (now - self._t_fps)
            self._t_fps = now
            self._n_fps = 0
        if not self.overlay:
            viewer.set_texts([])
            viewer.sync()
            return
        rec = self._last_rec
        if rec is None:
            left = "ожидание кадров…"
            right = "Tab — train/demo | F — оверлей"
        else:
            age = now - self._last_ts
            src = "demo" if rec["source"] == SRC_DEMO else "train"
            left = (f"src={src} stage={STAGES[rec['stage']]} "
                    f"reward(эп)={rec['reward']:+.1f} ep={rec['ep']} "
                    f"viewer {self.fps:.0f} Hz"
                    + ("  [STALE]" if stale or age > STALE_S else ""))
            right = (f"Tab — train/demo | F — оверлей"
                     f" | снимок {age:.1f} c назад")
        viewer.set_texts([
            (mujoco.mjtFontScale.mjFONTSCALE_150,
             mujoco.mjtGridPos.mjGRID_TOPLEFT, left, right),
        ])
        viewer.sync()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bus", required=True)
    ap.add_argument("--demo-bus", default=None)
    ap.add_argument("--source", choices=("train", "demo"), default="train",
                    help="источник кадров при открытии окна")
    ap.add_argument("--xml", default=DEFAULT_XML)
    a = ap.parse_args()
    app = ExternalViewer(a.xml, FrameBus(name=a.bus, create=False),
                         FrameBus(name=a.demo_bus, create=False)
                         if a.demo_bus else None,
                         initial_source=(SRC_DEMO if a.source == "demo"
                                         else SRC_TRAIN))
    with mujoco.viewer.launch_passive(app.model, app.data,
                                     key_callback=app.on_key) as viewer:
        viewer.cam.distance = 3.2
        viewer.cam.azimuth = 125.0
        viewer.cam.elevation = -15.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.8]
        while viewer.is_running():
            app.step(viewer)
            time.sleep(1.0 / 30.0)      # контракт PoseState 30 Гц
    return 0


if __name__ == "__main__":
    sys.exit(main())