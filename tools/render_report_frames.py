"""Оффскрин-рендер для отчёта: stood / falling / fallen кадры."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import mujoco
from sim.env import EvaBodyEnv, JOINT_NAMES

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")
os.makedirs(OUT, exist_ok=True)

env = EvaBodyEnv()
renderer = mujoco.Renderer(env.model, height=720, width=960)
cam = mujoco.MjvCamera()
cam.distance = 3.0
cam.azimuth = 125
cam.elevation = -15
cam.lookat[:] = [0, 0, 0.8]


def snap(name):
    mujoco.mj_forward(env.model, env.data)
    renderer.update_scene(env.data, cam)
    img = renderer.render()
    from PIL import Image
    Image.fromarray(img).save(os.path.join(OUT, name))
    print("saved", name)


# 1. стойка (приводы держат позу)
env.reset(stand=True)
env.set_targets(np.zeros(len(JOINT_NAMES)))
env.step(120)
snap("stage2_standing.png")

# 2. свободное падение (приводы обесточены)
env.model.actuator_gainprm[:, 0] = 0.0
env.step(60)
snap("stage2_falling.png")

# 3. после приземления
env.step(int(2.0 * 120))
snap("stage2_landed.png")

print("h=", round(env.pelvis_height(), 3), "fallen=", env.is_fallen())