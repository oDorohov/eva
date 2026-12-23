"""EVA — этап 3.0.2: тесты external viewer (синхронность с bus,
stale-поведение, переключение источников, оверлей)."""
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.bus import FrameBus, SRC_DEMO, SRC_TRAIN  # noqa: E402
from monitor.viewer_ext import (KEY_F, KEY_TAB, ExternalViewer,  # noqa: E402
                                apply_frame, DEFAULT_XML)

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


class FakeViewer:
    def __init__(self):
        self.texts = None

    def set_texts(self, t):
        self.texts = t

    def sync(self):
        pass


def test_apply():
    bus = FrameBus(create=True)
    import mujoco
    model = mujoco.MjModel.from_xml_path(DEFAULT_XML)
    data = mujoco.MjData(model)
    q = np.zeros(72)
    q[2] = 0.83
    v = np.zeros(71)
    bus.publish(q, v, time.monotonic(), -3.0, 0, SRC_TRAIN, 1)
    r, stale = apply_frame(bus, model, data)
    check("кадр из bus выставляет qpos в data",
          r is not None and abs(data.qpos[2] - 0.83) < 1e-12, f"stale={stale}")
    r2, _ = apply_frame(bus, model, data)
    check("без нового кадра — None (без stale-ложы)", r2 is None)
    # протухший кадр: ts в прошлом
    bus.publish(q, v, time.monotonic() - 5.0, -3.0, 0, SRC_TRAIN, 2)
    r, stale = apply_frame(bus, model, data)
    check("протухший кадр помечен stale", r is not None and stale)
    bus.unlink()


def test_source_switch():
    b1 = FrameBus(create=True)
    b2 = FrameBus(create=True)
    app = ExternalViewer(DEFAULT_XML, b1, b2)
    check("источник по умолчанию train", app.source == SRC_TRAIN)
    app.on_key(KEY_TAB)
    check("Tab переключает на demo", app.source == SRC_DEMO)
    app.on_key(KEY_TAB)
    check("Tab возвращает на train", app.source == SRC_TRAIN)
    app.on_key(KEY_F)
    check("F выключает оверлей", app.overlay is False)
    app.on_key(KEY_F)
    check("F включает оверлей", app.overlay is True)
    fv = FakeViewer()
    q = np.zeros(72)
    q[2] = 0.5
    b1.publish(q, np.zeros(71), time.monotonic(), -1.0, 1, SRC_TRAIN, 7)
    app.step(fv)
    txt = str(fv.texts)
    check("оверлей содержит src/stage/reward",
          "src=train" in txt and "stage=" in txt and "reward" in txt, txt[:120])
    b1.unlink()
    b2.unlink()


import numpy as np  # noqa: E402


def main():
    print("1. apply_frame: синхронность и stale")
    test_apply()
    print("2. Внешний вьюер: источники, оверлей")
    test_source_switch()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())