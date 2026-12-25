"""Зонд: стоит ли тело вертикально и почему upright/support не срабатывают.

Резет в standing, держим нейтральные цели (action=0) 2 секунды и печатаем
состояние опоры: контакты, выпуклую оболочку, подтверждённость, capture point.
"""
import sys

import numpy as np

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from sim.env import EvaBodyEnv  # noqa: E402


def main():
    env = EvaBodyEnv()
    env.reset(stand=True)
    for t in range(240):  # 2 секунды при 120 Гц
        env.step(1)
        if t % 60 == 0 or t == 239:
            s = env.support_state()
            print(f"t={t / 120:.2f}s "
                  f"pelvis={env.pelvis_height():.3f} "
                  f"contacts={s['contact_count']} "
                  f"confirmed={s.get('support_confirmed')} "
                  f"fallback={s.get('support_fallback')} "
                  f"dyn_margin={s['dynamic_margin']:.3f} "
                  f"com_vel={np.round(s['com_velocity'][:2], 3).tolist()} "
                  f"fallen={env.is_fallen()}")


if __name__ == "__main__":
    main()