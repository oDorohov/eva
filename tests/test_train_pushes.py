"""EVA — эксперимент «возмущения»: тесты.

1. PushDisturber: детерминированность (один seed — одинаковые толчки),
   гейты (нет толчка раньше first_s; падающее тело не толкается),
   сброс статистики.
2. Награда за активное восстановление: прогресс-бонус только при
   падении наклонa; событийный бонус один раз; падение и просрочка
   окна = толчок не пройден, бонусов нет.
3. Обратная совместимость: step_reward без pusher не меняется
   (дополнительно покрыто tests/test_train_stages.py).
"""
import sys
import types

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402

from train.pushes import PushDisturber  # noqa: E402
from train.stages import (FOOT_UNDER_BONUS, EpisodeState, REC_BONUS,  # noqa: E402
                          REC_RATE, RECOVERED_TILT, step_reward)

OK, BAD = [], []
DT = 1.0 / 120


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


_MODEL = None


def _model():
    """Одна общая MuJoCo-модель: нужна только для индексов qvel в кике."""
    global _MODEL
    if _MODEL is None:
        from sim.env import EvaBodyEnv
        _MODEL = EvaBodyEnv().model
    return _MODEL


class FakeEnv:
    """Минимальная среда для наград: step_reward трогает
    pelvis_height/trunk_tilt_deg/is_fallen/joint_velocities/feet/data.*.
    Стопы по умолчанию на полу и под тазом (стоящее тело)."""

    def __init__(self, height=0.83, tilt=5.0, fallen=False, time=0.0,
                 pelvis_tilt=0.0):
        self._h = height
        self._tilt = tilt
        self._pelvis_tilt = pelvis_tilt
        self._fallen = fallen
        self.model = _model()
        self.data = types.SimpleNamespace(
            qpos=np.array([0.0, 0.0, height]),
            qvel=np.zeros(self.model.nv), time=time)

    def pelvis_height(self):
        return self._h

    def trunk_tilt_deg(self):
        return self._tilt

    def pelvis_tilt_deg(self):
        return self._pelvis_tilt

    def is_fallen(self):
        return self._fallen

    def joint_velocities(self):
        return np.zeros(65)

    def feet_on_floor(self):
        return (True, True)

    def foot_xy(self, side):
        return (0.0, 0.0)      # под проекцией таза (qpos x=y=0)

    def foot_slide_speeds(self):
        return (0.0, 0.0)

    def joint_angles(self):
        return np.zeros(65)


def fresh_ep(height=0.83, fallen_prev=False):
    ep = EpisodeState()
    ep.height_prev = height
    ep.fallen_prev = fallen_prev
    return ep


def scripted_pusher(tilt_at_push=30.0, push_t=0.0):
    d = PushDisturber(0)
    d.push_t = push_t
    d.tilt_at_push = tilt_at_push
    return d


def test_disturber_determinism():
    """Один seed — идентичная последовательность толчков."""
    def timeline(seed):
        env = FakeEnv()
        d = PushDisturber(seed, first_s=(0.3, 0.5), gap_s=(0.4, 0.6),
                          kick_deg=(15.0, 25.0))
        events = []
        t = 0.0
        for _ in range(int(3.0 * 120)):
            t += DT
            env.data.time = t
            if d.maybe_push(env, t):
                events.append((round(t, 4), round(d.last_kick_deg, 4)))
        return events

    a, b = timeline(42), timeline(42)
    check("детерминизм: один seed — одинаковые толчки", a == b,
          f"n={len(a)}")
    check("детерминизм: толчки действительно случились", len(a) >= 3,
          f"{a}")
    c = timeline(43)
    check("детерминизм: другой seed — другие времена/амплитуды",
          c != a)


def test_disturber_gates():
    env = FakeEnv()
    d = PushDisturber(1, first_s=(1.0, 1.0), gap_s=(1.0, 1.0))
    check("гейт: раньше first_s толчка нет",
          d.maybe_push(env, 0.5) is False)
    check("гейт: в момент first_s толчок есть",
          d.maybe_push(env, 1.0) is True)
    # падающее тело не толкаем
    env2 = FakeEnv(fallen=True)
    d2 = PushDisturber(1, first_s=(0.0, 0.0), gap_s=(1.0, 1.0))
    d2._next = 0.0
    r1 = d2.maybe_push(env2, 0.5)
    check("гейт: падающее тело не толкают", r1 is False)
    check("гейт: таймер перепланирован вперёд", d2._next > 0.5,
          f"next={d2._next:.2f}")


def test_disturber_reset():
    d = PushDisturber(1, first_s=(0.0, 0.0))
    d._next = 0.0
    env = FakeEnv()
    d.maybe_push(env, 0.0)
    check("до сброса: статистика толчка есть", d.n_pushes == 1)
    d.reset(5.0)
    check("сброс: статистика очищена",
          d.n_pushes == 0 and d.push_t is None and d.recovered is None
          and d.recovery_times == [])
    check("сброс: следующий толчок не раньше t0 + first_s",
          d._next >= 5.0)


def test_progress_bonus():
    """Прогресс-бонус получает только тот, у кого наклон УПАЛ ниже
    наклона в момент толчка (активное восстановление, не пассив)."""
    # наклон 25° при tilt_at_push 30° — выпрямляется на 5°
    env_a = FakeEnv(tilt=25.0, time=0.5)
    r_a = step_reward(0, env_a, fresh_ep(), dt=DT,
                      pusher=scripted_pusher())
    # наклон 35° — торс ушёл ЕЩЁ дальше: прогресса нет
    env_b = FakeEnv(tilt=35.0, time=0.5)
    r_b = step_reward(0, env_b, fresh_ep(), dt=DT,
                      pusher=scripted_pusher())
    # оба тела не упали: стопы на полу под тазом -> базовые 2*FOOT_UNDER_BONUS
    feet = 2 * FOOT_UNDER_BONUS
    base_25 = 1.5 * (1.0 - 25.0 / 45.0)
    base_35 = 1.5 * (1.0 - 35.0 / 45.0)
    expect = base_25 + feet + REC_RATE * DT * (5.0 / 20.0)
    check("прогресс-бонус: выпрямление получает бонус",
          abs(r_a - expect) < 1e-9, f"r={r_a:.4f} expect={expect:.4f}")
    check("прогресс-бонус: пассив (наклон растёт) — без recovery-бонуса",
          abs(r_b - (base_35 + feet)) < 1e-9, f"r={r_b:.4f}")
    check("прогресс-бонус: активный > пассивного", r_a > r_b)


def test_event_bonus_once():
    """Событийный бонус: только после реального сдвига тела и один раз."""
    d = scripted_pusher()          # tilt_at_push = 30°
    # 1) толчок должен реально сдвинуть тело: наклон выше tilt_at_push+2°
    env = FakeEnv(tilt=35.0, time=0.1)
    r1 = step_reward(0, env, fresh_ep(), dt=DT, pusher=d)
    check("событие: сдвиг тела фиксируется", d.disturbed is True)
    # наклон 35° — не стоит вертикально, но не упал: градуированная
    # оценка корпуса остаётся, событийный recovery-бонус ещё не положен.
    feet = 2 * FOOT_UNDER_BONUS
    base_35 = 1.5 * (1.0 - 35.0 / 45.0)
    check("событие: сдвиг без возврата — только градуированная база",
          abs(r1 - (base_35 + feet)) < 1e-9, f"r={r1:.4f}")
    # 2) возврат ниже порога в пределах окна — событийный бонус
    env.data.time = 0.3
    env._tilt = RECOVERED_TILT - 2.0   # 8° — устойчиво стоит
    r2 = step_reward(0, env, fresh_ep(), dt=DT, pusher=d)
    # upright(1.0) + наклон-бонус 0.5*(1-8/15) + стопы + прогресс 4*DT*1.0
    # + событийный REC_BONUS
    expect2 = (1.0 + 0.5 * (1.0 - 8.0 / 15.0) + feet
               + REC_RATE * DT * 1.0 + REC_BONUS)
    check("событие: восстановление после сдвига даёт REC_BONUS",
          abs(r2 - expect2) < 1e-9, f"r={r2:.4f} expect={expect2:.4f}")
    check("событие: статус восстановлена", d.recovered is True
          and d.recovery_s == 0.3 and d.n_recovered == 1)
    # 3) следующий шаг в пределах окна: событие разрешено (recovered=True),
    # весь блок толчка пропускается — остаётся только базовая награда
    env.data.time = 0.4
    r3 = step_reward(0, env, fresh_ep(), dt=DT, pusher=d)
    expect3 = 1.0 + 0.5 * (1.0 - 8.0 / 15.0) + feet
    check("событие: повторного REC_BONUS нет", abs(r3 - expect3) < 1e-9,
          f"r={r3:.4f}")
    check("событие: счётчик восстановлений не растёт", d.n_recovered == 1)


def test_trivial_push_no_bonus():
    """Толчок, который не сдвинул тело, бонусов не приносит: без него
    стоящему ровно телу +3 капали бы в шаге толчка до всякой физики."""
    d = scripted_pusher(tilt_at_push=5.0)
    env = FakeEnv(tilt=5.0, time=0.0)
    r0 = step_reward(0, env, fresh_ep(), dt=DT, pusher=d)
    r_base = step_reward(0, FakeEnv(tilt=5.0, time=0.0), fresh_ep(), dt=DT)
    check("тривиальный толчок: в шаге толчка бонуса нет",
          abs(r0 - r_base) < 1e-9, f"r={r0:.4f} base={r_base:.4f}")
    check("тривиальный толчок: disturbed не ставится", d.disturbed is False)
    # окно истекло, тело так и не сдвинулось
    env.data.time = 2.0
    r2 = step_reward(0, env, fresh_ep(), dt=DT, pusher=d)
    r_base2 = step_reward(0, FakeEnv(tilt=5.0, time=2.0), fresh_ep(), dt=DT)
    check("тривиальный толчок: recovered False и без бонуса",
          d.recovered is False and abs(r2 - r_base2) < 1e-9)


def test_failures_no_bonus():
    """Падение в окне и просрочка окна: толчок не пройден, бонусов нет."""
    # падение
    d = scripted_pusher()
    env = FakeEnv(height=0.30, tilt=70.0, fallen=True, time=0.5)
    r = step_reward(0, env, fresh_ep(fallen_prev=True), dt=DT, pusher=d)
    check("провал: падение в окне — recovered False", d.recovered is False)
    check("провал: падение в окне — без бонусов", r == 0.0, f"r={r:.4f}")
    # просрочка окна (2.0 с > RECOVERY_WINDOW 1.5)
    d2 = scripted_pusher()
    env2 = FakeEnv(tilt=5.0, time=2.0)     # стоит ровно, но поздно
    r2 = step_reward(0, env2, fresh_ep(), dt=DT, pusher=d2)
    r_base = step_reward(0, FakeEnv(tilt=5.0, time=2.0), fresh_ep(), dt=DT)
    check("провал: просрочка окна — recovered False", d2.recovered is False)
    check("провал: просрочка окна — награда как без толчка",
          abs(r2 - r_base) < 1e-9, f"r={r2:.4f} base={r_base:.4f}")


def test_no_pusher_unchanged():
    """Без pusher step_reward работает как раньше (стопы на полу)."""
    env = FakeEnv(tilt=5.0, time=0.5)
    r = step_reward(0, env, fresh_ep(), dt=DT)
    expect = 1.0 + 0.5 * (1.0 - 5.0 / 15.0) + 2 * FOOT_UNDER_BONUS
    check("без pusher: базовая награда стояния",
          abs(r - expect) < 1e-9, f"r={r:.4f} expect={expect:.4f}")


def test_real_kick_determinism():
    """Кики на реальной среде: один seed — одинаковый qvel-удар."""
    import mujoco
    from sim.env import EvaBodyEnv

    def kick(seed):
        env = EvaBodyEnv()
        env.reset(stand=True)
        d = PushDisturber(seed)
        d._apply_kick(env)
        root_dof = env.model.jnt_dofadr[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        return np.array([env.data.qvel[root_dof + 0],
                         env.data.qvel[root_dof + 3],
                         env.data.qvel[root_dof + 4]]), d.last_kick_deg

    a, ka = kick(7)
    b, kb = kick(7)
    check("кик на среде: один seed — идентичный удар",
          np.allclose(a, b) and ka == kb, f"{a} vs {b}")
    c, _ = kick(8)
    check("кик на среде: другой seed — другой удар", not np.allclose(a, c))


def main():
    print("1. PushDisturber")
    test_disturber_determinism()
    test_disturber_gates()
    test_disturber_reset()
    print("2. Награда за активное восстановление")
    test_progress_bonus()
    test_event_bonus_once()
    test_trivial_push_no_bonus()
    test_failures_no_bonus()
    print("3. Совместимость и реальная среда")
    test_no_pusher_unchanged()
    test_real_kick_determinism()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())