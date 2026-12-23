"""EVA — этап 3.1: тесты наград и curriculum-стейт-машины."""
import sys

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402

from sim.env import EvaBodyEnv  # noqa: E402
from train.stages import (Curriculum, EpisodeState, FALL_PENALTY,  # noqa: E402
                          initial_pose, set_lying_pose, step_reward)

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def test_balance_reward():
    env = EvaBodyEnv()
    env.reset(stand=True)
    ep = initial_pose(0, env)
    r = step_reward(0, env, ep)
    check("balance: upright-шаг даёт +1", abs(r - 1.0) < 1e-9, f"r={r}")
    # роняем: таз низко
    env.data.qpos[2] = 0.30
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    r2 = step_reward(0, env, ep)
    check("balance: падение = 0 + штраф один раз",
          abs(r2 - FALL_PENALTY) < 1e-9, f"r={r2}")
    r3 = step_reward(0, env, ep)
    check("balance: повторного штрафа нет", r3 == 0.0, f"r={r3}")


def test_standup_reward():
    env = EvaBodyEnv()
    ep = initial_pose(1, env)
    check("stand-up: старт лёжа (fallen)", ep.fallen_prev is True)
    env.data.qpos[2] = 0.50
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    r = step_reward(1, env, ep)
    check("stand-up: подъём таза даёт положительную награду",
          r > 3.0, f"r={r}")


def test_walking_reward():
    env = EvaBodyEnv()
    env.reset(stand=True)
    ep = initial_pose(2, env)
    env.data.qpos[0] += 0.01
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    r = step_reward(2, env, ep)
    check("walking: движение вперёд даёт награду > 0", r > 1.0, f"r={r}")


def test_success():
    env = EvaBodyEnv()
    env.reset(stand=True)
    ep = initial_pose(0, env)
    ep.upright_time = 5.0
    check("success balance: upright_time >= 5",
          __import__("train.stages", fromlist=["episode_success"]).episode_success(0, ep, 6.0))
    ep2 = EpisodeState()
    ep2.x_prev = ep2.start_x + 0.6
    check("success walking: прогресс >= 0.5 м",
          __import__("train.stages", fromlist=["episode_success"]).episode_success(2, ep2, 8.0))
    check("success balance: мало времени — нет",
          not __import__("train.stages", fromlist=["episode_success"]).episode_success(0, EpisodeState(), 6.0))


def test_curriculum():
    c = Curriculum()
    check("curriculum: старт stage 0", c.stage == 0)
    for _ in range(19):
        c.record(True)
    check("curriculum: 19 успехов — без перехода", c.stage == 0)
    c.record(True)
    check("curriculum: 20 успехов — переход на stage 1", c.stage == 1)
    for _ in range(20):
        c.record(False)
    check("curriculum: 20 провалов — отката нет", c.stage == 1)
    check("curriculum: история переходов записана",
          c.history and c.history[0] == (0, 1.0), str(c.history))


def test_lying_pose():
    env = EvaBodyEnv()
    set_lying_pose(env)
    check("лёжа: is_fallen == True", env.is_fallen())
    check("лёжа: наклон корпуса > 60°", env.trunk_tilt_deg() > 60.0,
          f"tilt={env.trunk_tilt_deg():.1f}")
    env.reset(stand=True)
    check("стойка: is_fallen == False", not env.is_fallen())


def main():
    print("1. Награды стадий")
    test_balance_reward()
    test_standup_reward()
    test_walking_reward()
    print("2. Критерии успеха")
    test_success()
    print("3. Curriculum")
    test_curriculum()
    print("4. Позы")
    test_lying_pose()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())