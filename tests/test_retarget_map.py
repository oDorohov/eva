"""EVA — RetargetMap: численный вывод осей и проверка соответствия поз.

Запуск:  python tests/test_retarget_map.py   (из каталога eva/)

1. Для каждого из 19 шарниров MJCF подбирается ось в локальном фрейме кости
   VRM по совпадению ВРАЩЕНИЯ конечности-индикатора (не зависит от пропорций).
2. Синтетические позы VRM конвертируются в цели MJCF и обратно; вращение
   конечностей в VRM- и MJCF-скелетах (после преобразования кадров) должно
   совпадать в пределах 2 градусов.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from sim.env import EvaBodyEnv, JOINT_NAMES  # noqa: E402
from sim import retarget as rt  # noqa: E402

VRM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "desktop-avatar", "web", "models", "avatar_a.vrm")

RESULTS = []


def check(name, ok, details=""):
    RESULTS.append((name, ok, details))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}" + (f" — {details}" if details else ""))


def pose_for(joint: str, angle_deg: float) -> dict:
    """Поза VRM с поворотом кости шарнира joint вокруг его выведенной оси."""
    e = rt.RETARGET_MAP[joint]
    return {e["vrm"]: {tuple(e["axis"]): np.radians(angle_deg)}}


def main() -> int:
    rest = rt.load_vrm_rest_positions(VRM_PATH)
    env = EvaBodyEnv()

    print("1. Численный вывод осей (axis) для 19 шарниров")
    hardcoded = {j: (tuple(rt.RETARGET_MAP[j]["axis"]), rt.RETARGET_MAP[j]["sign"])
                 for j in JOINT_NAMES}
    worst = 0.0
    mismatch = []
    for joint in JOINT_NAMES:
        d = rt.derive_axis(env, rest, joint)
        if d["axis"] is not None:
            rt.RETARGET_MAP[joint]["axis"] = d["axis"]
            rt.RETARGET_MAP[joint]["sign"] = d["sign"]
            worst = max(worst, d["err_deg"])
            hc = hardcoded[joint]
            same = (tuple(d["axis"]) == hc[0] and d["sign"] == hc[1])
            if not same:
                mismatch.append(f"{joint}: выведено {d['axis']} vs карта {hc}")
            print(f"   {joint:16s} vrm={rt.RETARGET_MAP[joint]['vrm']:16s} "
                  f"axis={d['axis']} err={d['err_deg']:.2f}° "
                  f"{'== карта' if same else '!= КАРТА ' + str(hc)}")
        else:
            print(f"   {joint:16s} vrm={rt.RETARGET_MAP[joint]['vrm']:16s} "
                  f"axis=??? err={d['err_deg']:.2f}°")
    check("все 19 осей выведены с ошибкой < 2°",
          all(rt.RETARGET_MAP[j]["axis"] is not None for j in JOINT_NAMES) and worst < 2.0,
          f"worst={worst:.2f}°")
    check("выведенные оси совпадают с зафиксированной картой",
          not mismatch, "; ".join(mismatch))

    print("\n2. Синтетические позы VRM -> цели MJCF -> совпадение вращения")
    poses = {
        "правая рука вперёд 90°": ("shoulder_flex_r", 90, "hand_r"),
        "правая рука отведена 60°": ("shoulder_abd_r", 60, "hand_r"),
        "локоть правой 90°": ("elbow_r", 90, "hand_r"),
        "правое бедро вперёд 60°": ("hip_flex_r", 60, "foot_r"),
        "бедро отведено 30°": ("hip_abd_r", 30, "foot_r"),
        "колено правой 90°": ("knee_r", 90, "foot_r"),
        "голеностоп правой 30°": ("ankle_r", 30, "foot_r"),
        "наклон корпуса 20°+20°": None,  # составная: spine+chest
        "отведение левого бедра 30°": ("hip_abd_l", 30, "foot_l"),
        "шея 25°": ("neck", 25, "head"),
    }
    for pname, spec in poses.items():
        if spec is None:
            pose = {"spine": {tuple(rt.RETARGET_MAP["spine"]["axis"]): np.radians(20)},
                    "chest": {tuple(rt.RETARGET_MAP["chest"]["axis"]): np.radians(20)}}
            ees = ["head"]
        else:
            joint, ang, ee = spec
            pose = pose_for(joint, ang)
            ees = [ee]
        targets = rt.vrm_pose_to_targets(pose)
        rots = {b: rt._quat_about(ax, a) for b, axes in pose.items()
                for ax, a in axes.items()}
        bodies = sorted({rt._EE_MJCF_BODY[e] for e in ees})
        vr = rt.vrm_fk(rest, rots, [rt._EE_VRM_NODE[e] for e in ees])
        vr0 = rt.vrm_fk(rest, {}, [rt._EE_VRM_NODE[e] for e in ees])
        m0 = rt.mjcf_fk_ee(env, np.zeros(len(JOINT_NAMES)), bodies)
        m1 = rt.mjcf_fk_ee(env, targets, bodies)
        worst_e = 0.0
        for e in ees:
            rv_v = rt.rotvec(rt.quat_to_mat(vr[rt._EE_VRM_NODE[e]][1]))
            rv_m = rt.rotvec(m1[rt._EE_MJCF_BODY[e]][1] @ m0[rt._EE_MJCF_BODY[e]][1].T)
            worst_e = max(worst_e,
                          rt.rotvec_angle_deg(rt.vrm_vec_to_mjcf(rv_v), rv_m))
        check(f"{pname}: совпадение вращения < 2°", worst_e < 2.0, f"err={worst_e:.2f}°")

    print("\n3. Обратимость: targets -> VRM-поза -> targets")
    for pname, spec in poses.items():
        if spec is None:
            pose = {"spine": {tuple(rt.RETARGET_MAP["spine"]["axis"]): np.radians(20)},
                    "chest": {tuple(rt.RETARGET_MAP["chest"]["axis"]): np.radians(20)}}
        else:
            joint, ang, _ee = spec
            pose = pose_for(joint, ang)
        t = rt.vrm_pose_to_targets(pose)
        back = rt.targets_to_vrm_pose(t)
        pose_back = {}
        for b, q in back.items():
            rv = rt.rotvec(rt.quat_to_mat(q))
            axes = {}
            for j in JOINT_NAMES:
                if rt.RETARGET_MAP[j]["vrm"] != b:
                    continue
                ax = np.array(rt.RETARGET_MAP[j]["axis"], float)
                axes[tuple(ax)] = float(np.dot(rv, ax))
            pose_back[b] = axes
        t2 = rt.vrm_pose_to_targets(pose_back)
        err = float(np.max(np.abs(t2 - t))) if len(t) else 0.0
        check(f"{pname}: round-trip целей < 1e-6", err < 1e-6, f"err={err:.2e}")

    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nИТОГ: {n_ok}/{len(RESULTS)} проверок пройдено")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())