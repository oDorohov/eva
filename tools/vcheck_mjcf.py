"""EVA — оффскрин-рендер MuJoCo в той же позе, что и vcheck.html.

Поза читается из desktop-avatar/web/vcheck_pose.json (поле targets).
Вид спереди-справа, как и у VRM-рендера, для зрительного сравнения.
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import mujoco  # noqa: E402
from PIL import Image  # noqa: E402

from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "artifacts")
POSE = os.path.join(HERE, "..", "..", "desktop-avatar", "web", "vcheck_pose.json")


def main() -> int:
    import numpy as np
    azimuth = float(sys.argv[1]) if len(sys.argv) > 1 else -50.0
    tag = sys.argv[2] if len(sys.argv) > 2 else "vcheck"
    with open(POSE, encoding="utf-8") as f:
        pose = json.load(f)
    targets = [pose["targets"][j] for j in JOINT_NAMES]

    env = EvaBodyEnv()
    renderer = mujoco.Renderer(env.model, height=960, width=1280)
    cam = mujoco.MjvCamera()
    cam.distance = 3.0
    cam.azimuth = azimuth
    cam.elevation = -15
    cam.lookat[:] = [0, 0, 0.8]

    env.reset(stand=True)
    # статическая поза: углы задаются в qpos (приводы в статике qpos не двигают)
    for i, j in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, j)
        env.data.qpos[env.model.jnt_qposadr[jid]] = float(np.radians(targets[i]))
    mujoco.mj_forward(env.model, env.data)
    applied = {j: round(float(np.degrees(env.data.qpos[
        env.model.jnt_qposadr[mujoco.mj_name2id(env.model,
        mujoco.mjtObj.mjOBJ_JOINT, j)]])), 1)
        for j in ("spine", "shoulder_flex_r", "elbow_r", "hip_flex_r", "knee_r")}
    print("qpos applied:", applied)
    renderer.update_scene(env.data, cam)
    img = renderer.render()
    path = os.path.join(OUT, f"stage2_{tag}.png")
    Image.fromarray(img).save(path)
    print("saved", os.path.abspath(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())