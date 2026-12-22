"""EVA — обёртка физической симуляции MuJoCo (Этап 2.5).

Одно тело (векторизация появится на Этапе 3 — интерфейс уже готов к
расширению: все операции над одним MjData).

Контракты (docs § 3, спецификация docs/06 § 2):
- Действие среды = целевые углы 65 шарниров (рад) — тот же формат,
  который в Этапе 3 выдаёт политика, а в Этапе 4 — Behavior Engine.
- Наблюдение = позиции/скорости суставов + база (позиция, кватернион,
  линейная скорость).
- Частота физики 120 Гц задаётся в MJCF (docs § 3.4).
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XML = os.path.join(HERE, "..", "body", "humanoid.xml")

# Канонический порядок шарниров в действии/наблюдении (docs/06 § 2).
# Фиксированный контракт: правится ДО обучения моторной политики.
_JOINT_ORDER = [
    "spine", "spine_lat", "spine_twist",
    "chest", "chest_lat", "chest_twist",
    "neck", "neck_lat", "neck_yaw",
    "shoulder_flex_r", "shoulder_abd_r", "shoulder_rot_r",
    "elbow_r", "forearm_rot_r", "wrist_flex_r", "wrist_dev_r",
    "index_mcp_flex_r", "index_mcp_abd_r", "index_pip_flex_r",
    "middle_mcp_flex_r", "middle_mcp_abd_r", "middle_pip_flex_r",
    "ring_mcp_flex_r", "ring_mcp_abd_r", "ring_pip_flex_r",
    "little_mcp_flex_r", "little_mcp_abd_r", "little_pip_flex_r",
    "thumb_cmc_r", "thumb_mcp_r", "thumb_ip_r",
    "shoulder_flex_l", "shoulder_abd_l", "shoulder_rot_l",
    "elbow_l", "forearm_rot_l", "wrist_flex_l", "wrist_dev_l",
    "index_mcp_flex_l", "index_mcp_abd_l", "index_pip_flex_l",
    "middle_mcp_flex_l", "middle_mcp_abd_l", "middle_pip_flex_l",
    "ring_mcp_flex_l", "ring_mcp_abd_l", "ring_pip_flex_l",
    "little_mcp_flex_l", "little_mcp_abd_l", "little_pip_flex_l",
    "thumb_cmc_l", "thumb_mcp_l", "thumb_ip_l",
    "hip_flex_r", "hip_abd_r", "hip_rot_r", "knee_r", "ankle_r", "toe_r",
    "hip_flex_l", "hip_abd_l", "hip_rot_l", "knee_l", "ankle_l", "toe_l",
]
assert len(_JOINT_ORDER) == 65 and len(set(_JOINT_ORDER)) == 65
JOINT_NAMES = _JOINT_ORDER


class EvaBodyEnv:
    """Физическое тело EVA: загрузка, шаг, PD-управление целевыми углами."""

    def __init__(self, xml_path: str | None = None):
        path = xml_path or DEFAULT_XML
        with open(path, encoding="utf-8") as f:
            self.xml = f.read()
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.joint_ids = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                          for n in JOINT_NAMES}
        assert len(self.joint_ids) == len(JOINT_NAMES), "не все шарниры найдены"
        self._jaddr = [self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]
        self._jvel = [self.model.jnt_dofadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES]
        self._act = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR,
                                       f"a_{n}") for n in JOINT_NAMES]
        # диапазоны ограничений (для проверки и для клиппинга целей)
        self.joint_lo = np.array([self.model.jnt_range[i][0] for i in
                                  [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                                   for n in JOINT_NAMES]])
        self.joint_hi = np.array([self.model.jnt_range[i][1] for i in
                                  [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                                   for n in JOINT_NAMES]])
        # усиления приводов: mj_resetData их не сбрасывает (это массив модели),
        # поэтому запоминаем и восстанавливаем в reset().
        self._kp0 = self.model.actuator_gainprm[:, 0].copy()

    # --- базовые операции -------------------------------------------------
    def reset(self, stand: bool = True) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.model.actuator_gainprm[:, 0] = self._kp0
        if stand:
            # свободный сустав: база в типичной стойке.
            # Кинематическая высота таза при прямых ногах:
            # ankle_z + shank + thigh - hip_dz = 0.05 + 0.36 + 0.38 + 0.04 = 0.83
            pelvis_adr = self.model.jnt_qposadr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
            self.data.qpos[pelvis_adr:pelvis_adr + 3] = [0.0, 0.0, 0.83]
            self.data.qpos[pelvis_adr + 3:pelvis_adr + 7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    # --- управление --------------------------------------------------------
    def set_targets(self, targets: np.ndarray | dict) -> None:
        """Целевые углы (рад) для 65 шарниров; клиппинг по ограничениям."""
        if isinstance(targets, dict):
            t = np.zeros(len(JOINT_NAMES))
            for name, val in targets.items():
                t[JOINT_NAMES.index(name)] = val
        else:
            t = np.asarray(targets, dtype=float)
            assert t.shape == (len(JOINT_NAMES),)
        t = np.clip(t, self.joint_lo, self.joint_hi)
        for i, act in enumerate(self._act):
            self.data.ctrl[act] = t[i]

    def targets_from_qpos(self) -> np.ndarray:
        return np.array([self.data.qpos[a] for a in self._jaddr])

    def joint_angles(self) -> np.ndarray:
        return self.targets_from_qpos().copy()

    def joint_velocities(self) -> np.ndarray:
        return np.array([self.data.qvel[d] for d in self._jvel])

    def observation(self) -> np.ndarray:
        """Наблюдение: база (pos, quat, linvel) + углы и скорости суставов."""
        pelvis_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        base = self.data.qpos[pelvis_adr:pelvis_adr + 7]
        linvel = self.data.qvel[0:3]
        return np.concatenate([base, linvel, self.joint_angles(), self.joint_velocities()])

    # --- метрики состояния --------------------------------------------------
    def pelvis_height(self) -> float:
        return float(self.data.qpos[2])

    def trunk_tilt_deg(self) -> float:
        """Угол между осью Z таза и вертикалью (град)."""
        pelvis_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        qw, qx, qy, qz = self.data.qpos[pelvis_adr + 3:pelvis_adr + 7]
        # ось Z таза в мировых координатах: R(q) @ (0,0,1)
        zx = 2 * (qx * qz + qw * qy)
        zy = 2 * (qy * qz - qw * qx)
        zz = 1 - 2 * (qx * qx + qy * qy)
        return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))

    def is_fallen(self, height_thresh: float = 0.45, tilt_thresh: float = 60.0) -> bool:
        return self.pelvis_height() < height_thresh or self.trunk_tilt_deg() > tilt_thresh

    def com_height(self) -> float:
        return float(self.data.subtree_com[0][2]) if hasattr(self.data, "subtree_com") \
            else float(self.data.qpos[2])

    # --- возмущения ----------------------------------------------------------
    def push(self, body: str = "chest", force=(0.0, 0.0, 0.0), duration: int = 2) -> None:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body)
        self.data.xfrc_applied[bid, :3] = force
        self._push_left = duration

    def push_step(self) -> None:
        """Шаг с удержанием толчка duration тиков (используется в тестах)."""
        self.step(1)
        if hasattr(self, "_push_left"):
            self._push_left -= 1
            if self._push_left <= 0:
                bid = int(np.nonzero(np.abs(self.data.xfrc_applied).sum(axis=1))[0][0]) \
                    if np.abs(self.data.xfrc_applied).any() else -1
                if bid >= 0:
                    self.data.xfrc_applied[bid, :3] = 0.0