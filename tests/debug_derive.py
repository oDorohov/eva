"""Отладка derive_axis: величины перемещений."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from sim.env import EvaBodyEnv, JOINT_NAMES
from sim import retarget as rt

VRM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "desktop-avatar", "web", "models", "avatar_a.vrm")
rest = rt.load_vrm_rest_positions(VRM_PATH)
env = EvaBodyEnv()

joint = "hip_flex_r"
ee = rt._JOINT_EE[joint]
ee_vrm = rt._EE_VRM_NODE[ee]
ee_mjcf = rt._EE_MJCF_BODY.get(ee, ee)
print("ee:", ee, ee_vrm, ee_mjcf)

t0 = np.zeros(19)
p0 = rt.mjcf_fk_ee(env, t0, [ee_mjcf])[ee_mjcf]
t1 = t0.copy()
t1[JOINT_NAMES.index(joint)] = 0.5
p1 = rt.mjcf_fk_ee(env, t1, [ee_mjcf])[ee_mjcf]
d_mjcf = p1 - p0
print("p0:", np.round(p0, 4), "p1:", np.round(p1, 4), "d_mjcf:", np.round(d_mjcf, 4))

vrm_bone = rt.RETARGET_MAP[joint]["vrm"]
q = rt._quat_about((0, 0, 1), 0.5)
pos = rt.vrm_fk(rest, {vrm_bone: q}, [ee_vrm])
print("vrm p0:", np.round(rest[ee_vrm], 4), "vrm p1:", np.round(pos[ee_vrm], 4))
d_vrm = pos[ee_vrm] - rest[ee_vrm]
print("d_vrm:", np.round(d_vrm, 4), "mapped:", np.round(rt.vrm_vec_to_mjcf(d_vrm), 4))

print("\nrest keys sample:", [k for k in rest if "Leg" in k or "Foot" in k or "Arm" in k or "Hand" in k])