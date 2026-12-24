"""EVA — задача № 1 «Standing»: curriculum-стадии и награда (docs/09).

Стадии: standing-10 → standing-30 → standing-60. Каждая стадия задаёт:
- начальную позу эпизода (идеальная стойка / стойка с отклонениями);
- пошаговую награду;
- критерий успеха эпизода (время устойчивого стояния);
- правило продвижения curriculum'а (доля успехов в окне эпизодов).

Награда (docs/09 § 3) построена по урокам направления balance+pushes
(docs/10): бонус за «дрожать и не падать» (только наклон) дал плато
~0.85–1.1 с, поэтому качество позы встроено в базовый бонус:
- вертикаль: наклон < UPRIGHT_TILT;
- правильная высота таза: PELVIS_LO..PELVIS_HI (исключает сидение и
  полуприсед: при падении таз 0.12–0.45 м — вне диапазона);
- обе стопы на полу (исключает восстановление «на коленях»);
- стопы под телом, без скольжения, лодыжны в пределах ±ANKLE_DEV_MAX;
- штраф за дрожь суставов и за падение.

Толчки выключены (PushDisturber в standing не создаётся), но код-путь
pusher сохранён: если планировщик передан, награда за активное
восстановление работает как в эксперименте 23.12.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim.env import JOINT_NAMES

STAGE_NAMES = ("standing-10", "standing-30", "standing-60")
STAGE_TARGETS = (10.0, 30.0, 60.0)   # время устойчивого стояния, с
FPS = 120
FALL_PENALTY = -5.0
WINDOW = 20          # окно эпизодов для решения о переходе
SUCCESS_FRAC = 0.7   # доля успехов для продвижения

# --- награда standing (docs/09 § 3) ---------------------------------------
UPRIGHT_TILT = 15.0        # град: наклон таза «вертикаль»
PELVIS_LO = 0.78           # м: нижняя граница правильной высоты таза
PELVIS_HI = 0.88           # м: верхняя граница правильной высоты таза
FOOT_UNDER_BONUS = 0.25    # за каждую стопу под проекцией таза
FOOT_DIST_MAX = 0.10       # м: горизонт. расстояние стопа-таз
FOOT_SLIDE_PEN = 0.01      # за (м/с) скольжения подошвы
ANKLE_DEV_MAX = 10.0       # град: допустимое отклонение лодыжны от 0
ANKLE_PEN = 0.02           # за градус превышения
JERK_PEN = 0.02            # за среднюю модульную скорость суставов
QUALITY_TILT_RANGE = 45.0  # град: плавная оценка наклона, не бинарные 15°
QUALITY_HEIGHT_TOL = 0.20  # м: плавная оценка высоты вокруг 0.83 м
RECOVERY_POTENTIAL_SCALE = 12.0  # signed potential-difference shaping
_ANKLE_IDX = [JOINT_NAMES.index("ankle_r"), JOINT_NAMES.index("ankle_l")]

# --- отклонения начальной позы (docs/09 § 4, решение 23.12) ---------------
# стадия 0 — идеальная стойка; стадия 1 — ±2°/±1 см/±2°;
# стадия 2 — ±5°/±3 см/±5° (после успешного освоения предыдущей).
_DEVIATIONS = {
    0: None,
    1: {"joint_deg": 2.0, "pos_m": 0.01, "tilt_deg": 2.0},
    2: {"joint_deg": 5.0, "pos_m": 0.03, "tilt_deg": 5.0},
}
# Шарниры, получающие отклонения (ноги и позвоночник; руки — ноль):
_POSE_JOINTS = ("spine", "spine_lat", "spine_twist",
                "chest", "chest_lat", "chest_twist",
                "hip_flex_r", "hip_abd_r", "hip_rot_r", "knee_r",
                "ankle_r", "toe_r",
                "hip_flex_l", "hip_abd_l", "hip_rot_l", "knee_l",
                "ankle_l", "toe_l")

# --- толчки: сохранены из эксперимента «возмущения» (docs/10) -------------
RECOVERY_WINDOW = 1.5    # с: за это время толчок считается «пройденным»
RECOVERED_TILT = 10.0    # град: наклон ниже — восстановилась
PUSH_DETECT_DEG = 2.0    # град: сдвиг тела = «толчок действителен»
REC_BONUS = 3.0          # разовый бонус за событие восстановления
REC_RATE = 4.0           # в секунду за прогресс к вертикали


@dataclass
class EpisodeState:
    """Состояние эпизода, нужное наградe и критерию успеха."""
    fallen_prev: bool = False
    height_prev: float = 0.0
    x_prev: float = 0.0
    upright_time: float = 0.0     # текущая непрерывная серия стояния
    best_upright_time: float = 0.0  # лучшая непрерывная серия за эпизод
    total_upright_time: float = 0.0 # суммарное время стояния за эпизод
    start_x: float = 0.0
    start_height: float = 0.0
    prev_potential: float | None = None  # качество позы на предыдущем шаге


def _quality_components(env) -> tuple[float, float, float, float]:
    """Нормированные качества наклона, высоты, контакта и положения стоп.

    Все компоненты лежат в [0, 1]. Оценка плавная: потеря строгого
    критерия standing не обнуляет весь полезный сигнал.
    """
    tilt = max(env.trunk_tilt_deg(), env.pelvis_tilt_deg())
    tilt_q = float(np.clip(1.0 - tilt / QUALITY_TILT_RANGE, 0.0, 1.0))
    height_q = float(np.clip(
        1.0 - abs(env.pelvis_height() - 0.83) / QUALITY_HEIGHT_TOL,
        0.0, 1.0))
    contacts = env.feet_on_floor()
    contact_q = 0.5 * (float(contacts[0]) + float(contacts[1]))
    px, py = float(env.data.qpos[0]), float(env.data.qpos[1])
    under = []
    for on, side in zip(contacts, ("r", "l")):
        if on:
            fx, fy = env.foot_xy(side)
            under.append(float(np.hypot(fx - px, fy - py) < FOOT_DIST_MAX))
        else:
            under.append(0.0)
    under_q = 0.5 * sum(under)
    return tilt_q, height_q, contact_q, under_q


def _posture_potential(env) -> float:
    """Ограниченный potential для signed shaping восстановления.

    Разность потенциалов награждает улучшение и симметрично штрафует
    ухудшение: возвратно-поступательное раскачивание не даёт бесплатный
    бесконечный бонус.
    """
    tilt_q, height_q, _, _ = _quality_components(env)
    # Не включаем контакт стоп в potential: краткий отрыв стопы может
    # быть необходимым шагом для спасения равновесия и не должен
    # получать отдельный recovery-штраф. Контакты остаются в base reward.
    return 0.65 * tilt_q + 0.35 * height_q


def _is_standing(env) -> bool:
    """Стойка: таз и грудная клетка вертикальны, таз в диапазоне, обе стопы на полу."""
    if env.is_fallen():
        return False
    if (env.trunk_tilt_deg() >= UPRIGHT_TILT
            or env.pelvis_tilt_deg() >= UPRIGHT_TILT):
        return False
    h = env.pelvis_height()
    if not (PELVIS_LO <= h <= PELVIS_HI):
        return False
    r_on, l_on = env.feet_on_floor()
    return r_on and l_on


def step_reward(stage: int, env, ep: EpisodeState, dt: float = 1.0 / FPS,
                pusher=None) -> float:
    """Пошаговая награда. ep мутируется (накопление времени стояния).

    stage используется только для совместимости вызова: награда одна
    для всех стадий standing, различаются лишь целевое время успеха и
    начальная поза (initial_pose).

    pusher (train.pushes.PushDisturber или None) — сохранённый код-путь
    эксперимента «возмущения»; в standing планировщик не передаётся.
    """
    height = env.pelvis_height()
    x = float(env.data.qpos[0])
    fallen = env.is_fallen()
    standing = _is_standing(env)
    if standing:
        ep.upright_time += dt
        ep.total_upright_time += dt
        ep.best_upright_time = max(ep.best_upright_time, ep.upright_time)
    else:
        # Цель стадий — непрерывная стойка: любое нарушение критерия
        # обнуляет текущую серию, но сохраняет лучший отрезок эпизода.
        ep.upright_time = 0.0
    r = 0.0
    tilt = max(env.trunk_tilt_deg(), env.pelvis_tilt_deg())
    if not fallen:
        # Градуированная базовая оценка: наклон и высота продолжают
        # приносить частичный сигнал за пределами строгой зоны standing.
        tilt_q, height_q, _, _ = _quality_components(env)
        r += tilt_q * height_q
        r += 0.5 * tilt_q
        # Устойчивость стоп поощряется и когда тело ещё не полностью
        # вертикально: восстановление после отклонения — тоже прогресс.
        r_on, l_on = env.feet_on_floor()
        px, py = float(env.data.qpos[0]), float(env.data.qpos[1])
        for on, side in ((r_on, "r"), (l_on, "l")):
            if not on:
                continue
            fx, fy = env.foot_xy(side)
            if np.hypot(fx - px, fy - py) < FOOT_DIST_MAX:
                r += FOOT_UNDER_BONUS
        sr, sl = env.foot_slide_speeds()
        r -= FOOT_SLIDE_PEN * (sr + sl)
        ja = env.joint_angles()
        for i in _ANKLE_IDX:
            dev = abs(float(ja[i])) * 180.0 / np.pi
            if dev > ANKLE_DEV_MAX:
                r -= ANKLE_PEN * (dev - ANKLE_DEV_MAX)
    # Дрожь суставов: гасит рывки, из которых чаще всего следует падение.
    r -= JERK_PEN * float(np.mean(np.abs(env.joint_velocities())))
    if fallen and not ep.fallen_prev:
        r += FALL_PENALTY
    # Signed potential difference: улучшение позы вознаграждается,
    # ухудшение получает симметричный сигнал. На терминальном падении
    # potential сбрасывается без дополнительного shaping-штрафа.
    if fallen:
        ep.prev_potential = 0.0
    else:
        potential = _posture_potential(env)
        if ep.prev_potential is not None:
            r += RECOVERY_POTENTIAL_SCALE * (potential - ep.prev_potential)
        ep.prev_potential = potential
    # --- толчки: награда за активное восстановление (эксперимент 23.12) --
    # Пассивное «выжила после толчка» бонусов не получает: прогресс-бонус
    # требует падения наклона ниже tilt_at_push, событийный — возврата
    # ниже RECOVERED_TILT без падения и только после того, как толчок
    # реально сдвинул тело (PUSH_DETECT_DEG).
    if pusher is not None and pusher.push_t is not None \
            and pusher.recovered is None:
        since = env.data.time - pusher.push_t
        if tilt > pusher.tilt_at_push + PUSH_DETECT_DEG:
            pusher.disturbed = True
        if fallen or since > RECOVERY_WINDOW:
            pusher.recovered = False
        else:
            prog = max(0.0, pusher.tilt_at_push - tilt)
            r += REC_RATE * dt * min(prog / 20.0, 1.0)
            if pusher.disturbed and tilt < RECOVERED_TILT:
                pusher.recovered = True
                pusher.recovery_s = since
                pusher.n_recovered += 1
                pusher.recovery_times.append(since)
                r += REC_BONUS
    ep.fallen_prev = fallen
    ep.height_prev = height
    ep.x_prev = x
    return float(r)


def episode_success(stage: int, ep: EpisodeState, length_s: float) -> bool:
    """Успех = хотя бы один непрерывный отрезок стойки целевой длины."""
    return ep.best_upright_time >= STAGE_TARGETS[stage]


@dataclass
class Curriculum:
    """Стейт-машина стадий: окно из WINDOW успехов, порог SUCCESS_FRAC."""
    stage: int = 0
    _window: list = field(default_factory=list)
    history: list = field(default_factory=list)   # (stage, frac) при смене

    def record(self, success: bool) -> int:
        """Записать исход эпизода; вернуть НОВУЮ стадию, если был переход."""
        self._window.append(1 if success else 0)
        if len(self._window) > WINDOW:
            self._window.pop(0)
        if self.stage < len(STAGE_NAMES) - 1 and len(self._window) == WINDOW:
            frac = sum(self._window) / len(self._window)
            if frac >= SUCCESS_FRAC:
                self.history.append((self.stage, frac))
                self.stage += 1
                self._window = []
                return self.stage
        return self.stage


def set_lying_pose(env) -> None:
    """Начальная поза stand-up (сохранена для будущих стадий): лёжа на
    спине, таз у пола, тело горизонтально."""
    env.reset(stand=False)
    adr = env.model.jnt_qposadr[
        __import__("mujoco").mj_name2id(env.model,
                                        __import__("mujoco").mjtObj.mjOBJ_JOINT,
                                        "root")]
    env.data.qpos[adr:adr + 3] = [0.0, 0.0, 0.12]
    # кватернион: поворот таза на 90° вокруг Y (локальная Z -> мировая X)
    env.data.qpos[adr + 3:adr + 7] = [0.7071, 0.0, 0.7071, 0.0]
    __import__("mujoco").mj_forward(env.model, env.data)


def _quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)


def _small_rotation(rx_deg: float, ry_deg: float):
    import math
    rx = math.radians(rx_deg)
    ry = math.radians(ry_deg)
    qx = (math.cos(rx / 2.0), math.sin(rx / 2.0), 0.0, 0.0)
    qy = (math.cos(ry / 2.0), 0.0, math.sin(ry / 2.0), 0.0)
    return _quat_mul(qx, qy)


def initial_pose(stage: int, env, rng=None) -> EpisodeState:
    """Поставить среду в начальную позу стадии; вернуть свежий EpisodeState.

    стадия 0 — идеальная стойка (reset(stand=True): таз 0.83 м, шарниры
    в qpos0, обе стопы на полу);
    стадии 1–2 — стойка с небольшими случайными отклонениями
    (docs/09 § 4): шарниры ног и позвоночника ±joint_deg, таз ±pos_m
    по x/y, наклон ±tilt_deg.

    rng — генератор начальных поз (тренер передаёт per-worker seed —
    воспроизводимость T1); по умолчанию фиксированный seed 0.
    """
    import mujoco
    env.reset(stand=True)
    dev = _DEVIATIONS.get(stage)
    if dev is not None:
        if rng is None:
            rng = np.random.default_rng(0)
        adr = env.model.jnt_qposadr[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        env.data.qpos[adr + 0] += rng.uniform(-dev["pos_m"], dev["pos_m"])
        env.data.qpos[adr + 1] += rng.uniform(-dev["pos_m"], dev["pos_m"])
        rx = rng.uniform(-dev["tilt_deg"], dev["tilt_deg"])
        ry = rng.uniform(-dev["tilt_deg"], dev["tilt_deg"])
        q0 = tuple(float(v) for v in env.data.qpos[adr + 3:adr + 7])
        env.data.qpos[adr + 3:adr + 7] = _quat_mul(_small_rotation(rx, ry), q0)
        for name in _POSE_JOINTS:
            i = JOINT_NAMES.index(name)
            a = env._jaddr[i]
            env.data.qpos[a] += rng.uniform(-np.radians(dev["joint_deg"]),
                                            np.radians(dev["joint_deg"]))
            env.data.qpos[a] = float(np.clip(env.data.qpos[a],
                                             env.joint_lo[i], env.joint_hi[i]))
        mujoco.mj_forward(env.model, env.data)
    ep = EpisodeState()
    ep.height_prev = env.pelvis_height()
    ep.x_prev = float(env.data.qpos[0])
    ep.start_x = ep.x_prev
    ep.start_height = ep.height_prev
    ep.fallen_prev = env.is_fallen()
    ep.prev_potential = None if ep.fallen_prev else _posture_potential(env)
    return ep