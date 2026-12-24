"""EVA — joint-command visualization test.

The body commands one joint at a time to a large, clearly-printed target
angle; you watch whether the joint actually moves by that many degrees.
Each command starts from a clean standing pose so the motion is unambiguous.

R — reset to standing; Esc — quit.
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402

from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402
from train.stages import initial_pose  # noqa: E402

# (joint name, target angle in degrees) — big, visible commands
SEQUENCE = [
    ("ankle_r", 40.0),
    ("ankle_r", -25.0),
    ("knee_r", 90.0),
    ("knee_r", 20.0),
    ("shoulder_flex_r", 120.0),
    ("shoulder_flex_l", 100.0),
    ("chest", -25.0),
    ("spine", 25.0),
]
HOLD_S = 3.0


def main() -> int:
    env = EvaBodyEnv()
    initial_pose(0, env)
    idx = {nm: JOINT_NAMES.index(nm) for nm in JOINT_NAMES}

    state = {"cmd": 0, "t_cmd0": time.monotonic(), "last_tel": 0.0}

    def reset_standing():
        initial_pose(0, env)

    def hold_others(commanded_i: int, target_rad: float) -> None:
        """All joints hold their current angle except the commanded one."""
        t = np.array([env.data.qpos[a] for a in env._jaddr])
        t[commanded_i] = target_rad
        env.set_targets(t)

    def key_callback(keycode):
        if keycode == ord("R"):
            reset_standing()
            state["t_cmd0"] = time.monotonic()
            state["cmd"] = 0
            print("-- сброс: тело снова стоит --", flush=True)

    print("тест команд суставам: каждый сустав -> напечатанный угол.",
          flush=True)
    print("R — сброс в стойку; Esc — выход.", flush=True)

    with mujoco.viewer.launch_passive(env.model, env.data,
                                      key_callback=key_callback) as viewer:
        while viewer.is_running():
            now = time.monotonic()
            name, deg = SEQUENCE[state["cmd"] % len(SEQUENCE)]
            ci = idx[name]
            target_rad = np.radians(deg)
            hold_others(ci, target_rad)
            mujoco.mj_step(env.model, env.data)

            # печатать крупную строку команды раз в HOLD_S
            if now - state["t_cmd0"] >= HOLD_S:
                state["cmd"] += 1
                state["t_cmd0"] = now
            if now - state["last_tel"] >= 0.5:
                state["last_tel"] = now
                actual_deg = np.degrees(env.data.qpos[env._jaddr[ci]])
                nxt = SEQUENCE[state["cmd"] % len(SEQUENCE)]
                print("КОМАНДА: %s -> %+.0f°   (сейчас реально %+.1f°)   "
                      "следующая: %s %+.0f°"
                      % (name, deg, actual_deg, nxt[0], nxt[1]),
                      flush=True)
            viewer.sync()
    return 0


if __name__ == "__main__":
    sys.exit(main())