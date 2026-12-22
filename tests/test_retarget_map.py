"""EVA — RetargetMap (Этап 2.5): численный вывод осей и проверка поз.

Запуск:  python tests/test_retarget_map.py   (из каталога eva/)

1. Для каждого из 65 шарниров MJCF ось в локальном фрейме кости VRM
   подбирается по совпадению ВРАЩЕНИЯ конечности-индикатора (не зависит
   от пропорций). Записи accuracy="exact" должны совпадать с картой и
   иметь ошибку < 2°; accuracy="approximate" — выводимая ось существует
   (монотонное приближение); accuracy="none" — источника в VRM нет.
2. Синтетические позы VRM конвертируются в цели MJCF и обратно; вращение
   конечностей в VRM- и MJCF-скелетах (после преобразования кадров)
   должно совпадать в пределах 2° (exact) / до 50° (approximate).
3. Обратимость целей: targets -> VRM-поза -> targets < 1e-6.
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

    print("1. Численный вывод осей (axis) для 65 шарниров")
    hardcoded = {j: (tuple(rt.RETARGET_MAP[j]["axis"])
                     if rt.RETARGET_MAP[j]["axis"] is not None else None,
                     rt.RETARGET_MAP[j]["sign"])
                 for j in JOINT_NAMES}
    worst_exact = 0.0
    mismatch = []
    no_axis_approx = []
    for joint in JOINT_NAMES:
        acc = rt.RETARGET_MAP[joint]["accuracy"]
        if rt.RETARGET_MAP[joint]["vrm"] is None:
            print(f"   {joint:22s} vrm={'None':20s} "
                  f"axis=??? err=--° acc={acc}")
            continue
        d = rt.derive_axis(env, rest, joint)
        if d["axis"] is not None:
            rt.RETARGET_MAP[joint]["axis"] = d["axis"]
            rt.RETARGET_MAP[joint]["sign"] = d["sign"]
            hc = hardcoded[joint]
            same = (tuple(d["axis"]) == hc[0] and d["sign"] == hc[1])
            if not same:
                mismatch.append(f"{joint}: выведено {d['axis']} vs карта {hc}")
            if acc == "exact":
                worst_exact = max(worst_exact, d["err_deg"])
            print(f"   {joint:22s} vrm={rt.RETARGET_MAP[joint]['vrm']:20s} "
                  f"axis={d['axis']} err={d['err_deg']:.2f}° acc={acc} "
                  f"{'== карта' if same else '!= КАРТА ' + str(hc)}")
        else:
            if acc in ("exact", "approximate"):
                no_axis_approx.append(joint)
            print(f"   {joint:22s} vrm={str(rt.RETARGET_MAP[joint]['vrm']):20s} "
                  f"axis=??? err={d['err_deg']:.2f}° acc={acc}")
    check("все exact-оси совпадают с картой", not mismatch, "; ".join(mismatch))
    check("ошибка exact-осей < 2°", worst_exact < 2.0, f"worst={worst_exact:.2f}°")
    check("approximate/exact без источника имеют ось или none",
          not no_axis_approx, "; ".join(no_axis_approx))
    none_joints = [j for j in JOINT_NAMES if rt.RETARGET_MAP[j]["vrm"] is None]
    check("записи accuracy='none' == записи без источника VRM",
          all(rt.RETARGET_MAP[j]["accuracy"] == "none" for j in none_joints)
          and len(none_joints) == 2,
          f"none={none_joints}")

    print("\n2. Синтетические позы VRM -> цели MJCF -> совпадение вращения")
    poses = {
        "правая рука вперёд 90°": ("shoulder_flex_r", 90, "hand_r", 2.0),
        "правая рука отведена 60°": ("shoulder_abd_r", 60, "hand_r", 2.0),
        "плечо пронация 45°": ("shoulder_rot_r", 45, "hand_r", 2.0),
        "локоть правой 90°": ("elbow_r", 90, "hand_r", 2.0),
        "правая кисть 40°": ("wrist_flex_r", 40, "hand_r", 2.0),
        "указательный MCP 60°": ("index_mcp_flex_r", 60, "index_dist_r", 2.0),
        "средний PIP 70°": ("middle_pip_flex_r", 70, "middle_dist_r", 2.0),
        "большой палец MCP 40°": ("thumb_mcp_r", 40, "thumb_dist_r", 50.0),
        "правое бедро вперёд 60°": ("hip_flex_r", 60, "foot_r", 2.0),
        "бедро отведено 30°": ("hip_abd_r", 30, "foot_r", 2.0),
        "колено правой 90°": ("knee_r", 90, "foot_r", 2.0),
        "голеностоп правой 30°": ("ankle_r", 30, "foot_r", 2.0),
        "носок правой 30°": ("toe_r", 30, "toe_r", 2.0),
        "отведение левого бедра 30°": ("hip_abd_l", 30, "foot_l", 2.0),
        "шея 25°": ("neck", 25, "head", 2.0),
        "поворот головы 30°": ("neck_yaw", 30, "head", 2.0),
        "наклон корпуса 20°+20°": None,  # составная: spine+chest
        "боковой наклон корпуса 20°": ("spine_lat", 20, "head", 2.0),
        "скручивание корпуса 25°": ("chest_twist", 25, "head", 2.0),
    }
    for pname, spec in poses.items():
        if spec is None:
            pose = {"spine": {tuple(rt.RETARGET_MAP["spine"]["axis"]): np.radians(20)},
                    "chest": {tuple(rt.RETARGET_MAP["chest"]["axis"]): np.radians(20)}}
            ees = ["head"]
            tol = 2.0
        else:
            joint, ang, ee, tol = spec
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
        check(f"{pname}: совпадение вращения < {tol}°", worst_e < tol,
              f"err={worst_e:.2f}°")

    print("\n3. Обратимость: targets -> VRM-поза -> targets")
    for pname, spec in poses.items():
        if spec is None:
            pose = {"spine": {tuple(rt.RETARGET_MAP["spine"]["axis"]): np.radians(20)},
                    "chest": {tuple(rt.RETARGET_MAP["chest"]["axis"]): np.radians(20)}}
        else:
            joint, ang, _ee, _tol = spec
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