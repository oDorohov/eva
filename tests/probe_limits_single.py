"""Изолированный зонд: один сустав тянем к своему пределу, остальное — нули.

Так отделяем мягкость ограничителя самого сустава от контактов,
которые давят на сустав из-за chungого положения тела.
Сценарии: (1) цель=hi, стоим; (2) цель=hi + толчок qvel в сторону hi.
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

FPS = 120
WATCH = ["shoulder_rot_l", "shoulder_rot_r", "thumb_cmc_l", "thumb_cmc_r",
         "index_mcp_abd_l", "index_mcp_abd_r", "wrist_dev_l", "elbow_r",
         "knee_r", "hip_flex_l"]


def main():
    env = EvaBodyEnv()
    n = len(JOINT_NAMES)
    for name in WATCH:
        i = JOINT_NAMES.index(name)
        for tag, kick in (("цель=hi        ", 0.0), ("цель=hi + qvel 8", 8.0)):
            env.reset(stand=True)
            t = np.zeros(n)
            t[i] = env.joint_hi[i]
            env.set_targets(t)
            if kick:
                env.step(int(1.0 * FPS))
                for d in env._jvel:
                    env.data.qvel[d] += kick
            worst = 0.0
            for _ in range(int(3 * FPS) // 60):
                env.step(60)
                worst = max(worst, env.joint_angles()[i] - env.joint_hi[i])
            print(f"{name:18s} {tag} перелёт: {np.degrees(worst):+.2f}°")


if __name__ == "__main__":
    main()