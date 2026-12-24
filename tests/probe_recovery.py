"""Тест «коррекция vs случайность»: recovering после толчка.

Берём чекпоинт политики, ставим EVA в стойку, даём ей устояться 1 с,
затем толчок (угловая скорость таза + линейный push). Дальше политика
сама решает. Мериим: удержалась ли (не упала ли к концу), минимальную
высоту таза и время до падения. Сравнение: свежая нетронутая сеть.
"""
import os
import sys
import glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch
import mujoco
from sim.env import EvaBodyEnv
from train.ppo import ActorCritic, action_to_targets

FPS = 120


def run_trial(net, kick_deg=35.0, settle_s=1.0, watch_s=3.0, seed=0):
    env = EvaBodyEnv()
    torch.manual_seed(seed)
    env.reset(stand=True)
    root_adr = env.model.jnt_qposadr[
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]

    def act():
        o = env.observation()
        with torch.no_grad():
            a, _, _ = net.act(o, deterministic=True)
        env.set_targets(action_to_targets(a, env.joint_lo, env.joint_hi))

    # устояться
    for _ in range(int(settle_s * FPS)):
        act()
        env.step(1)
    h0 = env.pelvis_height()
    tilt0 = env.trunk_tilt_deg()

    # толчок: наклон таза вперёд + немного вбок + push
    if kick_deg > 0:
        root_dof = env.model.jnt_dofadr[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        k = np.radians(kick_deg)
        env.data.qvel[root_dof + 3] += k      # wx
        env.data.qvel[root_dof + 4] += 0.4 * k
        env.data.qvel[root_dof + 0] += 0.5    # linear push

    min_h = h0
    fall_t = None
    for i in range(int(watch_s * FPS)):
        act()
        env.step(1)
        h = env.pelvis_height()
        min_h = min(min_h, h)
        if env.is_fallen() and fall_t is None:
            fall_t = (i + 1) / FPS
    survived = fall_t is None
    return dict(h0=h0, tilt0=tilt0, min_h=min_h,
                fall_t=fall_t, survived=survived,
                h_end=env.pelvis_height(),
                tilt_end=env.trunk_tilt_deg())


def main():
    runs = [r"C:\Users\User\Documents\Strata\Workspace\eva\runs"
            r"\20261223_195039\ckpts",
            r"C:\Users\User\Documents\Strata\Workspace\eva\runs"
            r"\20261223_211613\ckpts"]
    for ck_dir in runs:
        cks = sorted(glob.glob(os.path.join(ck_dir, "ckpt_*.pt")),
                     key=os.path.getmtime)
        if not cks:
            continue
        ck = cks[-1]
        print("\n=== чекпоинт:", ck_dir.split("\\")[-2],
              os.path.basename(ck), "===", flush=True)
        ckpt = torch.load(ck, map_location="cpu")
        trained = ActorCritic()
        trained.load_state_dict({k: torch.as_tensor(v)
                                 for k, v in ckpt["policy"].items()})
        trained.eval()
        res = []
        for seed in range(3):
            for kick in (0.0, 10.0, 20.0, 35.0):
                r = run_trial(trained, kick_deg=kick, seed=seed)
                r["kick"] = kick
                res.append(r)
        for kick in (0.0, 10.0, 20.0, 35.0):
            sub = [r for r in res if r["kick"] == kick]
            surv = sum(r["survived"] for r in sub)
            times = [r["fall_t"] for r in sub if r["fall_t"] is not None]
            print("  толчок %2.0f°: выжило %d/3, время до падения: %s"
                  % (kick, surv,
                     ", ".join("%.2f" % t for t in times) or "—"))


if __name__ == "__main__":
    main()