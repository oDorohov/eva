"""Р—РѕРЅРґ: РІРѕСЃРїСЂРѕРёР·Р¶РґРµРЅРёРµ Р·Р°РІРёСЃР°РЅРёСЏ Р¶РёРІРѕРіРѕ РїСЂРѕРіРѕРЅР° (2 РІРѕСЂРєРµСЂР° x 4 СЃСЂРµРґС‹)."""
import os
import sys
import tempfile
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402


def main():
    tmp = tempfile.mkdtemp(prefix="eva_frz_")
    _run_trainer(tmp, 2, 4, 7, None, 60, CtrlChannel.create(), Queue(),
                 policy_mode="ppo", log=lambda *a: None)
    print("done", tmp, flush=True)


if __name__ == "__main__":
    main()
