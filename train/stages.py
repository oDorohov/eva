"""EVA — этап 3.1: curriculum-стадии и награда (docs/07 § 7, docs/06 § 2).

Стадии: balance → stand-up → walking. Каждая стадия задаёт:
- начальную позу эпизода (стойка / лёжа / стойка);
- пошаговую награду;
- критерий успеха эпизода;
- правило продвижения curriculum'а (доля успехов в окне эпизодов).

Награда намеренно простая и читаемая: PPO-политика подстроится;
сложные бонус-шэйпы добавятся только если stage-0 застрянет.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STAGE_NAMES = ("balance", "stand-up", "walking")
FPS = 120
FALL_PENALTY = -5.0
WINDOW = 20          # окно эпизодов для решения о переходе
SUCCESS_FRAC = 0.7   # доля успехов для продвижения

# Эксперимент «возмущения» (23.12): награда за АКТИВНОЕ восстановление
# после толчка, а не за простое выживание. Два компонента, которых
# пассивно «пережившее» толчок тело не получает:
#  - прогресс-бонус: REC_RATE * dt за то, насколько наклон УПАЛ ниже
#    tilt_at_push (тело, которое не выпрямляется, получает 0);
#  - событийный бонус REC_BONUS один раз, если наклон вернулся ниже
#    RECOVERED_TILT в пределах RECOVERY_WINDOW и тело не упало.
RECOVERY_WINDOW = 1.5    # с: за это время толчок считается «пройденным»
RECOVERED_TILT = 10.0    # град: наклон ниже — восстановилась
PUSH_DETECT_DEG = 2.0    # град: настолько сдвиг тела = «толчокдействителен»
REC_BONUS = 3.0          # разовый бонус за событие восстановления
REC_RATE = 4.0           # в секунду за прогресс к вертикали


@dataclass
class EpisodeState:
    """Состояние эпизода, нужное наградe и критерию успеха."""
    fallen_prev: bool = False
    height_prev: float = 0.0
    x_prev: float = 0.0
    upright_time: float = 0.0     # время без падения (balance)
    standing_time: float = 0.0   # время в стойке (stand-up success)
    start_x: float = 0.0
    start_height: float = 0.0


def step_reward(stage: int, env, ep: EpisodeState, dt: float = 1.0 / FPS,
                pusher=None) -> float:
    """Пошаговая награда. ep мутируется (накопление времени/координат).

    pusher (train.pushes.PushDisturber или None) — если задан и только
    что был толчок, добавляется награда за активное восстановление;
    без толчков поведение полностью совпадает со старым.
    """
    height = env.pelvis_height()
    x = float(env.data.qpos[0])
    fallen = env.is_fallen()
    upright = (not fallen) and env.trunk_tilt_deg() < 20.0 and height > 0.70
    if upright:
        ep.upright_time += dt
    if upright and height > 0.75 and env.trunk_tilt_deg() < 15.0:
        ep.standing_time += dt
    r = 0.0
    if stage == 0:      # balance: стоять ровно + shaping устойчивости
        # Прямой бонус за upright. Шейпинг (прогон 23.12: политика зависла
        # на «дрожать и не падать» ~0.85 с, успехи 0.06%):
        #  - чем ровнее торс, тем больше бонус — «плавно стоять» выгоднее
        #    «дрожать»;
        #  - штраф за среднюю модульную скорость суставов — гасит рывки,
        #    из которых чаще всего и следует падение.
        if upright:
            r += 1.0
            tilt = env.trunk_tilt_deg()
            r += 0.5 * max(0.0, 1.0 - tilt / 20.0)
        r -= 0.02 * float(np.mean(np.abs(env.joint_velocities())))
        if fallen and not ep.fallen_prev:
            r += FALL_PENALTY
    elif stage == 1:    # stand-up: подниматься из положения лёжа
        r += 10.0 * (height - ep.height_prev)
        r += 0.5 if upright else 0.0
        if fallen and not ep.fallen_prev:
            r += FALL_PENALTY
    else:               # walking: движение вперёд + равновесие
        r += 5.0 * (x - ep.x_prev)
        r += 1.0 if upright else 0.0
        if fallen and not ep.fallen_prev:
            r += FALL_PENALTY
    # --- толчки: награда за активное восстановление -------------------
    # Пассивное «выжила после толчка» (просто не упала) бонусов не
    # получает: прогресс-бонус требует падения наклонa ниже tilt_at_push,
    # событийный — возврата ниже RECOVERED_TILT без падения.
    # Событийный бонус ЗАСЛУЖИВАЕТСЯ только после того, как толчок
    # реально сдвинул тело (наклон превысил tilt_at_push на
    # PUSH_DETECT_DEG): иначе стоящему ровно телу бонус капал бы в шаге
    # толчка, до всякой физики (дымовой прогон 23.12: recovery_s = 0.0).
    if pusher is not None and pusher.push_t is not None \
            and pusher.recovered is None:
        since = env.data.time - pusher.push_t
        tilt = env.trunk_tilt_deg()
        if tilt > pusher.tilt_at_push + PUSH_DETECT_DEG:
            pusher.disturbed = True
        if fallen or since > RECOVERY_WINDOW:
            # упала или не успела за окно — толчок не пройден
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
    if stage == 0:
        # 2.0 с: за 60-мин прогоне политика выходила на плато ~0.66 с;
        # порог 5 с недостижим на CPU-конфигурации. 2 с — честная планка
        # стадии «стоит», более длинное равновесие останется целью
        # следующей стадии.
        return ep.upright_time >= 2.0
    if stage == 1:
        return ep.standing_time >= 2.0 and not ep.fallen_prev
    return (ep.x_prev - ep.start_x) >= 0.5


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
    """Начальная поза stand-up: лёжа на спине, таз у пола, тело горизонтально."""
    env.reset(stand=False)
    adr = env.model.jnt_qposadr[
        __import__("mujoco").mj_name2id(env.model, __import__("mujoco").mjtObj.mjOBJ_JOINT, "root")]
    env.data.qpos[adr:adr + 3] = [0.0, 0.0, 0.12]
    # кватернион: поворот таза на 90° вокруг Y (локальная Z -> мировая X)
    env.data.qpos[adr + 3:adr + 7] = [0.7071, 0.0, 0.7071, 0.0]
    __import__("mujoco").mj_forward(env.model, env.data)


def initial_pose(stage: int, env) -> EpisodeState:
    """Поставить среду в начальную позу стадии; вернуть свежий EpisodeState."""
    if stage == 1:
        set_lying_pose(env)
    else:
        env.reset(stand=True)
    ep = EpisodeState()
    ep.height_prev = env.pelvis_height()
    ep.x_prev = float(env.data.qpos[0])
    ep.start_x = ep.x_prev
    ep.start_height = ep.height_prev
    ep.fallen_prev = env.is_fallen()
    return ep