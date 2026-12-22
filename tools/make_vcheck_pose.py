"""EVA — поза для визуальной сверки VRM↔MJCF.

Считает вектор целей 19 шарниров и кватернионы костей VRM (через
RetargetMap) и пишет desktop-avatar/web/vcheck_pose.json — его читают
и three-vrm-страница (vcheck.html), и оффскрин-рендер MuJoCo.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sim import retarget as rt  # noqa: E402
from sim.env import JOINT_NAMES  # noqa: E402

POSE_DEG = {
    "shoulder_flex_r": 90.0,   # правая рука вперёд
    "elbow_r": 90.0,           # локоть согнут
    "hip_flex_r": 45.0,        # правое бедро вперёд
    "knee_r": 60.0,            # колено согнуто
    "spine": 15.0,             # наклон корпуса
}


def main() -> int:
    targets = np.zeros(len(JOINT_NAMES))
    for name, deg in POSE_DEG.items():
        targets[JOINT_NAMES.index(name)] = np.radians(deg)
    quats = rt.targets_to_vrm_pose(targets)
    out = {
        "pose_deg": POSE_DEG,
        "targets": {j: float(np.degrees(t)) for j, t in zip(JOINT_NAMES, targets)},
        "vrm_quats": {b: [float(x) for x in q] for b, q in quats.items()},
    }
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                        "desktop-avatar", "web", "vcheck_pose.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("written:", os.path.abspath(path))
    print("vrm_quats:", {b: [round(x, 3) for x in q] for b, q in quats.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())