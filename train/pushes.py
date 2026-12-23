"""EVA — эксперимент «возмущения»: случайные толчки для одной среды.

Дизайн-решения (docs: эксперимент 23.12, инструкция пользователя):
- Толчок — мгновенная угловая скорость таза (тот же механизм, что в
  оценочной пробe tests/probe_recovery.py), поэтому распределение
  возмущений при обучении и при оценке совпадает.
- Детерминированность (инвариант T1): весь поток толчков задаётся
  одним np.random.default_rng(seed); при одинаковом seed времена и
  амплитуды толчков воспроизводимы между прогонами.
- Толчок НЕ применяется к уже падающему телу (иначе оценка
  «восстановления» смешивалась бы с падением на ходу): при is_fallen
  или наклоне > FALLEN_TILT таймер перепланируется.
- Состояние восстановления (recovered/recovery_s) заполняется наградой
  в train.stages.step_reward (единственное место, где считаются fallen
  и наклон); воркер читает статистику при конце эпизода.
"""
from __future__ import annotations

import numpy as np

FIRST_PUSH_S = (0.8, 2.0)     # первый толчок: окно от начала эпизода
GAP_PUSH_S = (1.2, 3.0)       # интервал между последующими толчками
KICK_DEG = (10.0, 35.0)       # амплитуда углового кика таза, град
FALLEN_TILT = 55.0            # уже почти упав — не толкаем


class PushDisturber:
    """Планировщик толчков одной среды; один экземпляр на (worker, env)."""

    def __init__(self, seed: int, first_s=FIRST_PUSH_S, gap_s=GAP_PUSH_S,
                 kick_deg=KICK_DEG):
        self.rng = np.random.default_rng(seed)
        self.first_s = first_s
        self.gap_s = gap_s
        self.kick_deg = kick_deg
        self.push_t: float | None = None    # env-время последнего толчка
        self.tilt_at_push: float = 0.0     # наклон в момент толчка
        self.disturbed: bool = False       # толчок реально сдвинул тело?
        self.last_kick_deg: float = 0.0
        self.n_pushes: int = 0
        self.n_recovered: int = 0
        self.recovered: bool | None = None  # исход ПОСЛЕДНЕГО толчка;
                                            # None = ещё не разрешён
        self.recovery_s: float | None = None
        self.recovery_times: list = []     # все recovery за эпизод
        self._next: float = 0.0
        self.reset(0.0)

    def reset(self, t0: float) -> None:
        """Новый эпизод: сбросить всю по-эпизодную статистику."""
        self._next = t0 + float(self.rng.uniform(*self.first_s))
        self.push_t = None
        self.tilt_at_push = 0.0
        self.disturbed = False
        self.last_kick_deg = 0.0
        self.n_pushes = 0
        self.n_recovered = 0
        self.recovered = None
        self.recovery_s = None
        self.recovery_times = []

    def maybe_push(self, env, t: float) -> bool:
        """Толкнуть среду, если пришёл срок. True — толчок в этом шаге.

        Вызывается ПОСЛЕ env.step и ДО step_reward: наклон в момент
        толчка ещё не изменён киком (кид — это qvel), поэтому
        tilt_at_push = наклон «до возмущения», и прогресс-бонус в
        награде меряется относительно него.
        """
        if t < self._next:
            return False
        if env.is_fallen() or env.trunk_tilt_deg() > FALLEN_TILT:
            # падающее тело не толкаем — перепланируем
            self._next = t + float(self.rng.uniform(*self.gap_s))
            return False
        self._apply_kick(env)
        self.push_t = t
        self.tilt_at_push = env.trunk_tilt_deg()
        self.disturbed = False
        self.n_pushes += 1
        self.recovered = None
        self.recovery_s = None
        self._next = t + float(self.rng.uniform(*self.gap_s))
        return True

    def _apply_kick(self, env) -> None:
        import mujoco
        root_dof = env.model.jnt_dofadr[
            mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        deg = float(self.rng.uniform(*self.kick_deg))
        side = 1.0 if self.rng.random() < 0.5 else -1.0
        k = np.radians(deg)
        env.data.qvel[root_dof + 3] += k          # наклон вперёд (wx)
        env.data.qvel[root_dof + 4] += side * 0.4 * k   # вбок (wy)
        env.data.qvel[root_dof + 0] += 0.5        # линейный пинок
        self.last_kick_deg = deg