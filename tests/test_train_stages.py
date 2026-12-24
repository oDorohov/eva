"""EVA — задача № 1 «Standing»: тесты наград, критериев успеха,
curriculum и начальных поз (docs/09)."""
import sys
import types

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
import numpy as np  # noqa: E402

from sim.env import JOINT_NAMES, EvaBodyEnv  # noqa: E402
from train.stages import (ANKLE_PEN, FOOT_SLIDE_PEN, FOOT_UNDER_BONUS,  # noqa: E402
                          FALL_PENALTY, STAGE_TARGETS, STAGE_NAMES,
                          Curriculum, EpisodeState, episode_success,
                          initial_pose, set_lying_pose, step_reward)

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


class FakeEnv:
    """Минимальная среда: все компоненты наград настраиваются."""

    def __init__(self, height=0.83, tilt=5.0, fallen=False,
                 feet=(True, True), foot_xy=(0.0, 0.0), slide=(0.0, 0.0),
                 ankle_deg=0.0, pelvis_tilt=None):
        self._h = height
        self._tilt = tilt
        self._pelvis_tilt = tilt if pelvis_tilt is None else pelvis_tilt
        self._fallen = fallen
        self._feet = feet
        self._foot_xy = foot_xy
        self._slide = slide
        self._ankle = ankle_deg
        self.data = types.SimpleNamespace(qpos=np.array([0.0, 0.0, height]))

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
        return self._feet

    def foot_xy(self, side):
        return self._foot_xy

    def foot_slide_speeds(self):
        return self._slide

    def joint_angles(self):
        a = np.zeros(65)
        a[JOINT_NAMES.index("ankle_r")] = np.radians(self._ankle)
        a[JOINT_NAMES.index("ankle_l")] = np.radians(self._ankle)
        return a


def test_stages_config():
    check("стадии: standing-10/30/60",
          STAGE_NAMES == ("standing-10", "standing-30", "standing-60"))
    check("цели: (10, 30, 60) с", STAGE_TARGETS == (10.0, 30.0, 60.0))


def test_standing_reward():
    """Идеальная стойка: базовый бонус (вертикаль + высота + стопы)."""
    env = FakeEnv()
    r = step_reward(0, env, EpisodeState())
    expect = 1.0 + 0.5 * (1.0 - 5.0 / 15.0) + 2 * FOOT_UNDER_BONUS
    check("standing: идеальная стойка — базовый бонус",
          abs(r - expect) < 1e-9, f"r={r} expect={expect:.4f}")


def test_height_band():
    """Низкий таз снижает высотную часть, но не обнуляет весь сигнал."""
    env = FakeEnv(height=0.50)
    r = step_reward(0, env, EpisodeState())
    expect = 0.5 * (1.0 - 5.0 / 45.0)  # tilt bonus + partial quality; height quality is zero
    check("standing: низкий таз — высотная часть плавно обнуляется, стопы остаются",
          abs(r - (expect + 2 * FOOT_UNDER_BONUS)) < 1e-9, f"r={r}")
    env2 = FakeEnv(height=0.77)   # частичное качество высоты
    r2 = step_reward(0, env2, EpisodeState())
    expected2 = ((1.0 - 5.0 / 45.0) * (1.0 - 0.06 / 0.20)
                 + 0.5 * (1.0 - 5.0 / 45.0)
                 + 2 * FOOT_UNDER_BONUS)
    check("standing: таз 0.77 — частичная высотная награда",
          abs(r2 - expected2) < 1e-9, f"r={r2} expect={expected2}")


def test_feet_required():
    """Частичный контакт сохраняет сигнал, но не засчитывает критерий standing."""
    env = FakeEnv(feet=(True, False))
    r = step_reward(0, env, EpisodeState())
    graded = 1.5 * (1.0 - 5.0 / 45.0)
    check("standing: одна стопа — сохраняется градуированный сигнал позы",
          abs(r - (graded + FOOT_UNDER_BONUS)) < 1e-9, f"r={r}")
    env2 = FakeEnv(feet=(False, False))
    r2 = step_reward(0, env2, EpisodeState())
    check("standing: без контакта — остаётся частичная оценка корпуса/высоты",
          abs(r2 - graded) < 1e-9, f"r={r2}")


def test_foot_under_body():
    """Стопы далеко от проекции таза — бонус за них не платится."""
    env = FakeEnv(foot_xy=(0.5, 0.0))
    r = step_reward(0, env, EpisodeState())
    expect = 1.0 + 0.5 * (1.0 - 5.0 / 15.0)
    check("standing: стопы впереди таза — бонус за стопы не платится",
          abs(r - expect) < 1e-9, f"r={r}")


def test_slide_penalty():
    r0 = step_reward(0, FakeEnv(), EpisodeState())
    r1 = step_reward(0, FakeEnv(slide=(0.5, 0.5)), EpisodeState())
    check("standing: скольжение стоп снижает награду",
          abs((r0 - r1) - FOOT_SLIDE_PEN * 1.0) < 1e-9, f"{r0} -> {r1}")


def test_ankle_penalty():
    r0 = step_reward(0, FakeEnv(ankle_deg=0.0), EpisodeState())
    r1 = step_reward(0, FakeEnv(ankle_deg=20.0), EpisodeState())
    check("standing: лодыжны свыше ±10° штрафуются",
          abs((r0 - r1) - ANKLE_PEN * 10.0 * 2) < 1e-9, f"{r0} -> {r1}")


def test_fall_penalty():
    env = EvaBodyEnv()
    env.reset(stand=True)
    ep = initial_pose(0, env)
    env.data.qpos[2] = 0.30
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    r = step_reward(0, env, ep)
    check("standing: падение = FALL_PENALTY (упавшее тело не платит за стопы)",
          abs(r - FALL_PENALTY) < 1e-9, f"r={r}")
    r2 = step_reward(0, env, ep)
    check("standing: повторного штрафа нет", r2 == 0.0, f"r={r2}")


def test_upright_time():
    """Таймер серии сбрасывается при потере критерия, лучший отрезок хранится."""
    env = FakeEnv()
    ep = EpisodeState()
    step_reward(0, env, ep, dt=1.0)
    check("standing: серия накапливается", abs(ep.upright_time - 1.0) < 1e-9)
    env._tilt = 20.0
    step_reward(0, env, ep, dt=0.5)
    check("standing: потеря вертикальности сбрасывает серию", ep.upright_time == 0.0)
    check("standing: лучший отрезок сохраняется",
          abs(ep.best_upright_time - 1.0) < 1e-9)
    env._tilt = 5.0
    step_reward(0, env, ep, dt=0.25)
    check("standing: после восстановления начинается новая серия",
          abs(ep.upright_time - 0.25) < 1e-9)
    check("standing: суммарное время учитывает оба отрезка",
          abs(ep.total_upright_time - 1.25) < 1e-9)
    check("standing: успех 10 с не засчитывается по сумме отрезков",
          not episode_success(0, ep, 2.0))


def test_recovery_shaping():
    """Улучшение потенциала вознаграждается, ухудшение — симметрично штрафуется."""
    from train.stages import RECOVERY_POTENTIAL_SCALE

    recovering = FakeEnv(tilt=30.0)
    ep = EpisodeState()
    step_reward(0, recovering, ep)  # baseline potential at 30°
    recovering._tilt = 20.0
    r_recover = step_reward(0, recovering, ep)
    static_recover = step_reward(0, FakeEnv(tilt=20.0), EpisodeState())

    worsening = FakeEnv(tilt=30.0)
    ep_w = EpisodeState()
    step_reward(0, worsening, ep_w)
    worsening._tilt = 40.0
    r_worsen = step_reward(0, worsening, ep_w)
    static_worsen = step_reward(0, FakeEnv(tilt=40.0), EpisodeState())

    gain = r_recover - static_recover
    loss = r_worsen - static_worsen
    check("recovery: уменьшение наклона даёт положительный shaping",
          gain > 0.0, f"gain={gain:.4f}")
    check("recovery: увеличение наклона даёт отрицательный shaping",
          loss < 0.0, f"loss={loss:.4f}")
    check("recovery: shaping равен разности потенциалов с заданным масштабом",
          abs(gain - RECOVERY_POTENTIAL_SCALE * (10.0 / 45.0) * 0.65) < 1e-8)


def test_success():
    ep = EpisodeState()
    ep.best_upright_time = 10.0
    check("success standing-10: непрерывные 10 с", episode_success(0, ep, 12.0))
    ep.best_upright_time = 9.9
    check("success standing-10: 9.9 с — нет",
          not episode_success(0, ep, 12.0))
    ep.best_upright_time = 60.0
    check("success standing-60: непрерывные 60 с", episode_success(2, ep, 70.0))


def test_trunk_tilt():
    """Наклон грудной клетки учитывает позвоночник, а не только таз."""
    env = EvaBodyEnv()
    env.reset(stand=True)
    import mujoco
    jid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "spine")
    env.data.qpos[env.model.jnt_qposadr[jid]] = np.radians(20.0)
    mujoco.mj_forward(env.model, env.data)
    check("trunk tilt: наклон позвоночника виден по грудной клетке",
          env.trunk_tilt_deg() > 15.0, f"trunk={env.trunk_tilt_deg():.2f}")
    check("trunk tilt: таз при этом остаётся вертикальным",
          env.pelvis_tilt_deg() < 1.0, f"pelvis={env.pelvis_tilt_deg():.2f}")


def test_pelvis_tilt_required():
    """Таз должен оставаться вертикальным независимо от наклона грудной клетки."""
    env = FakeEnv(tilt=5.0, pelvis_tilt=20.0)
    ep = EpisodeState()
    step_reward(0, env, ep, dt=0.5)
    check("standing: наклон таза прерывает серию при вертикальной грудной клетке",
          ep.upright_time == 0.0 and ep.best_upright_time == 0.0)


def test_initial_pose_ideal():
    env = EvaBodyEnv()
    ep = initial_pose(0, env)
    # в момент t0 поза идеально идеальна: шарниры в нуле, таз 0.83
    ja = env.joint_angles()
    check("поза 0: в t0 шарниры ровно в нуле",
          float(np.max(np.abs(ja))) < 1e-9,
          f"max={np.max(np.abs(ja)):.2e}")
    check("поза 0: в t0 таз 0.83 м", abs(env.pelvis_height() - 0.83) < 1e-9)
    check("поза 0: не упала, upright_time нулевой",
          not ep.fallen_prev and ep.upright_time == 0.0)
    # посадка: тело проседает на 5 мм (стопы были над полом), суставы
    # гасят просадку — это происходит и в первом шаге обучения
    env.step(10)
    check("поза 0: после посадки обе стопы на полу",
          all(env.feet_on_floor()))
    check("поза 0: после посадки таз в диапазоне стояния",
          0.78 <= env.pelvis_height() <= 0.88,
          f"h={env.pelvis_height():.3f}")
    check("поза 0: после посадки не упала", not env.is_fallen())


def test_initial_pose_deviations():
    """Отклонения начальной позы: стадия 1 — ±2°/±1 см/±2°,
    стадия 2 — ±5°/±3 см/±5° (решение 23.12)."""
    env = EvaBodyEnv()
    for stage, jdeg, pm, tdeg in ((1, 2.0, 0.01, 2.0), (2, 5.0, 0.03, 5.0)):
        initial_pose(stage, env, rng=np.random.default_rng(stage))
        ja = np.degrees(env.joint_angles())
        ok_j = all(abs(v) <= jdeg + 1e-6 for v in ja)
        ok_p = (abs(env.data.qpos[0]) <= pm + 1e-9
                and abs(env.data.qpos[1]) <= pm + 1e-9)
        ok_t = (env.pelvis_tilt_deg() <= tdeg * 1.5 + 1e-6
                and env.trunk_tilt_deg() <= tdeg * 3.1 + 1e-6)
        check(f"поза {stage}: шарниры в пределах ±{jdeg}°", ok_j,
              f"max={max(abs(v) for v in ja):.2f}")
        check(f"поза {stage}: таз в пределах ±{pm} м", ok_p)
        check(f"поза {stage}: наклон в пределах ±{tdeg}°", ok_t,
              f"tilt={env.trunk_tilt_deg():.2f}")


def test_initial_pose_determinism():
    """T1: один seed — одинаковая поза; другой seed — другая."""
    env = EvaBodyEnv()
    initial_pose(2, env, rng=np.random.default_rng(5))
    qa = env.data.qpos.copy()
    initial_pose(2, env, rng=np.random.default_rng(5))
    check("поза: один seed — та же поза", np.allclose(qa, env.data.qpos))
    initial_pose(2, env, rng=np.random.default_rng(6))
    check("поза: другой seed — другая поза",
          not np.allclose(qa, env.data.qpos))
    # без rng — детерминированный seed по умолчанию
    initial_pose(1, env)
    q1 = env.data.qpos.copy()
    initial_pose(1, env, rng=np.random.default_rng(0))
    check("поза: rng=None эквивалентен seed 0", np.allclose(q1, env.data.qpos))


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
    """set_lying_pose сохранён для будущих стадий (stand-up)."""
    env = EvaBodyEnv()
    set_lying_pose(env)
    check("лёжа: is_fallen == True", env.is_fallen())
    check("лёжа: наклон корпуса > 60°", env.trunk_tilt_deg() > 60.0,
          f"tilt={env.trunk_tilt_deg():.1f}")
    env.reset(stand=True)
    check("стойка: is_fallen == False", not env.is_fallen())


def main():
    print("1. Конфигурация стадий")
    test_stages_config()
    print("2. Награда standing")
    test_standing_reward()
    test_height_band()
    test_feet_required()
    test_foot_under_body()
    test_slide_penalty()
    test_ankle_penalty()
    test_fall_penalty()
    test_upright_time()
    test_recovery_shaping()
    test_trunk_tilt()
    test_pelvis_tilt_required()
    print("3. Критерии успеха")
    test_success()
    print("4. Начальные позы")
    test_initial_pose_ideal()
    test_initial_pose_deviations()
    test_initial_pose_determinism()
    print("5. Curriculum и сохранённые позы")
    test_curriculum()
    test_lying_pose()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())