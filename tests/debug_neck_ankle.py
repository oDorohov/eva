"""Отладка neck/ankle: векторы поворота m и v."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sim.env import EvaBodyEnv, JOINT_NAMES
from sim import retarget as rt

VRM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "desktop-avatar", "web", "models", "avatar_a.vrm")
rest = rt.load_vrm_rest_positions(VRM_PATH)
env = EvaBodyEnv()

for joint in ("neck", "ankle_r"):
    e = rt.RETARGET_MAP[joint]
    ee = rt._JOINT_EE[joint]
    ee_vrm = rt._EE_VRM_NODE[ee]
    ee_mjcf = rt._EE_MJCF_BODY[ee]
    t0 = np.zeros(19); t1 = t0.copy(); t1[JOINT_NAMES.index(joint)] = 0.5
    m0 = rt.mjcf_fk_ee(env, t0, [ee_mjcf])[ee_mjcf]
    m1 = rt.mjcf_fk_ee(env, t1, [ee_mjcf])[ee_mjcf]
    rv_m = rt.rotvec(m1[1] @ m0[1].T)
    print(joint, "ee:", ee, ee_vrm, ee_mjcf)
    print("  rv_m:", np.round(rv_m, 4), "norm", round(float(np.linalg.norm(rv_m)), 5))
    for ax in rt.CANDIDATE_AXES:
        res = rt.vrm_fk(rest, {e["vrm"]: rt._quat_about(ax, 0.5)}, [ee_vrm])
        rv_v = rt.rotvec(rt.quat_to_mat(res[ee_vrm][1]))
        print(f"   ax={ax} rv_v={np.round(rv_v,4)} mapped={np.round(rt.vrm_vec_to_mjcf(rv_v),4)}")