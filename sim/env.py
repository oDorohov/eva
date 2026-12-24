"""EVA — обёртка физической симуляции MuJoCo (Этап 2.5).

Одно тело (векторизация появится на Этапе 3 — интерфейс уже готов к
расширению: все операции над одним MjData).

Контракты (docs § 3, спецификация docs/06 § 2):
- Действие среды = целевые углы 65 шарниров (рад) — тот же формат,
  который в Этапе 3 выдаёт политика, а в Этапе 4 — Behavior Engine.
- Наблюдение = база и скорости + суставы + контакты стоп/кистей/ног
  + локальная гравитация и положения опорных точек/центра масс
  + блок динамического равновесия (182 значения).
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
        # Нормирование усилий по реальным forcerange приводов.
        # Все 65 приводов — одноосевые position actuators с gear=1.
        self._act_force_limit = np.max(
            np.abs(self.model.actuator_forcerange[self._act]), axis=1)
        if np.any(self._act_force_limit <= 0):
            raise ValueError("у каждого привода должен быть ненулевой forcerange")
        self._actuator_groups = {
            "legs": np.array([i for i, n in enumerate(JOINT_NAMES)
                              if n.startswith(("hip_", "knee_", "ankle_", "toe_"))]),
            "torso": np.array([i for i, n in enumerate(JOINT_NAMES)
                               if n.startswith(("spine", "chest", "neck"))]),
            "arms": np.array([i for i, n in enumerate(JOINT_NAMES)
                              if n.startswith(("shoulder_", "elbow_", "forearm_",
                                               "wrist_", "index_", "middle_",
                                               "ring_", "little_", "thumb_"))]),
        }
        grouped = np.concatenate(list(self._actuator_groups.values()))
        if sorted(grouped.tolist()) != list(range(len(JOINT_NAMES))):
            raise ValueError("группы приводов должны покрывать все 65 суставов ровно один раз")
        # стопы и пол — для наград и наблюдения (standing, docs/09 § 3):
        self._floor_gid = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._foot_geoms = {
            s: [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                  f"g_foot_{s}"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                  f"g_toe_{s}")]
            for s in ("r", "l")}
        self._foot_bodies = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"foot_{s}")
            for s in ("r", "l")}
        # Кисти: ладонь и все фаланги — реальные геометрии, участвующие
        # в контакте с полом. Это позволяет учиться опираться не только
        # стопами, но и руками (будущая задача stand-up).
        self._hand_geoms = {
            s: [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                  f"g_{part}_{s}")
                for part in ("palm", "index_prox", "index_dist",
                             "middle_prox", "middle_dist", "ring_prox",
                             "ring_dist", "little_prox", "little_dist",
                             "thumb_prox", "thumb_dist")]
            for s in ("r", "l")}
        self._palm_geoms = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                 f"g_palm_{s}")
            for s in ("r", "l")}
        # Отдельной геометрии колена в модели нет. Контакт голени/бедра
        # с полом — честный сигнал опоры ногой; положение колена берём
        # из начала тела shank (там расположен knee hinge).
        self._leg_support_geoms = {
            s: [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM,
                                  f"g_{part}_{s}")
                for part in ("thigh", "shank")]
            for s in ("r", "l")}
        self._knee_bodies = {
            s: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"shank_{s}")
            for s in ("r", "l")}
        self._chest_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "chest")
        # трекинг стоп для оценки скольжения: (time, (xr, yr), (xl, yl))
        self._foot_track = None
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
        self._foot_track = None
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

    def actuator_effort(self) -> dict:
        """Снимок усилий приводов, нормированных по их forcerange.

        Это физическая метрика нагрузки сервоприводов, а не оценка
        метаболической энергии человека. Для каждого привода берётся
        |actuator_force| / max(|forcerange|); затем считаются среднее
        абсолютное значение, RMS и пик. Групповые значения позволяют
        сравнивать ноги, корпус и руки без перекоса из-за числа суставов.

        Вызывать после mj_step() или mj_forward(), чтобы MuJoCo обновил
        data.actuator_force. Метод не меняет состояние симуляции.
        """
        raw = np.abs(np.asarray(self.data.actuator_force)[self._act])
        normalized = np.clip(raw / self._act_force_limit, 0.0, 1.0)

        def summarize(values: np.ndarray) -> dict:
            return {
                "mean_abs": float(np.mean(values)),
                "rms": float(np.sqrt(np.mean(np.square(values)))),
                "peak": float(np.max(values)),
            }

        result = summarize(normalized)
        result["groups"] = {
            name: summarize(normalized[indices])
            for name, indices in self._actuator_groups.items()
        }
        return result

    # --- стопы и пол (standing, docs/09 § 3) ------------------------------
    def feet_on_floor(self) -> tuple:
        """(правая, левая): стоит ли стопа (подушка или носок) на полу.

        По реальному списку контактов (data.contact), не по приближениям.
        """
        res = {"r": False, "l": False}
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            for s in ("r", "l"):
                fg = self._foot_geoms[s]
                if (c.geom1 == self._floor_gid and c.geom2 in fg) or \
                   (c.geom2 == self._floor_gid and c.geom1 in fg):
                    res[s] = True
        return res["r"], res["l"]

    def hand_on_floor(self) -> tuple:
        """(правая, левая): есть ли реальный контакт кисти (ладонь/пальцы) с полом."""
        return self._geom_groups_on_floor(self._hand_geoms)

    def leg_support_on_floor(self) -> tuple:
        """(правая, левая): контакт бедра или голени с полом.

        Это общий сигнал опоры ногой, не утверждение о контакте именно
        коленной чашечки: отдельной геометрии колена в текущем скелете нет.
        """
        return self._geom_groups_on_floor(self._leg_support_geoms)

    def _geom_groups_on_floor(self, groups: dict) -> tuple:
        res = {"r": False, "l": False}
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            for side in ("r", "l"):
                ids = groups[side]
                if ((c.geom1 == self._floor_gid and c.geom2 in ids) or
                        (c.geom2 == self._floor_gid and c.geom1 in ids)):
                    res[side] = True
        return res["r"], res["l"]

    def _support_body_category(self, body_id: int) -> str | None:
        """Classify a body that can physically support EVA against the floor."""
        name = mujoco.mj_id2name(
            self.model, mujoco.mjtObj.mjOBJ_BODY, body_id) or ""
        if name in ("pelvis", "spine", "chest", "head"):
            return "torso"
        if name.startswith(("thigh_", "shank_")):
            return "legs"
        if name.startswith("foot_"):
            return "feet"
        if name.startswith(("hand_", "index_", "middle_", "ring_",
                            "little_", "thumb_")):
            return "hands"
        if name.startswith(("upperarm_", "forearm_")):
            return "arms"
        return None

    @staticmethod
    def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
        """Monotonic-chain convex hull, returned counter-clockwise."""
        pts = sorted(set((float(p[0]), float(p[1])) for p in points))
        if len(pts) <= 1:
            return np.asarray(pts, dtype=float).reshape((-1, 2))

        def cross(o, a, b):
            return ((a[0] - o[0]) * (b[1] - o[1])
                    - (a[1] - o[1]) * (b[0] - o[0]))

        lower = []
        for point in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1e-10:
                lower.pop()
            lower.append(point)
        upper = []
        for point in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1e-10:
                upper.pop()
            upper.append(point)
        return np.asarray(lower[:-1] + upper[:-1], dtype=float)

    @staticmethod
    def _support_polygon_margin(point: np.ndarray, hull: np.ndarray) -> float:
        """Signed distance to support hull: positive inside, negative outside."""
        p = np.asarray(point, dtype=float)
        if len(hull) == 0:
            return float("-inf")
        if len(hull) == 1:
            return -float(np.linalg.norm(p - hull[0]))
        if len(hull) == 2:
            a, b = hull
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12),
                              0.0, 1.0))
            return -float(np.linalg.norm(p - (a + t * ab)))

        margins = []
        for i in range(len(hull)):
            a, b = hull[i], hull[(i + 1) % len(hull)]
            edge = b - a
            length = max(float(np.linalg.norm(edge)), 1e-12)
            margins.append(float((edge[0] * (p[1] - a[1])
                                  - edge[1] * (p[0] - a[0])) / length))
        return min(margins)

    def support_state(self) -> dict:
        """Measure contacts with horizontal static surfaces and dynamic balance.

        Contact points include feet, legs, hands, arms, pelvis, torso and
        head. A world/static geom is treated as a support surface only when
        its contact normal is mostly vertical. Dynamic balance uses the
        linear-inverted-pendulum capture point, so horizontal COM velocity
        affects the support margin. Current MJCF has one such surface (floor).
        """
        points_3d = []
        surface_categories = set()
        support_categories = set()
        surface_contact_count = 0
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            g1_body = int(self.model.geom_bodyid[contact.geom1])
            g2_body = int(self.model.geom_bodyid[contact.geom2])
            if g1_body == 0 and g2_body != 0:
                body_id = g2_body
            elif g2_body == 0 and g1_body != 0:
                body_id = g1_body
            else:
                continue
            category = self._support_body_category(body_id)
            if category is None:
                continue
            # Record every contact with a static surface, including a
            # vertical backrest. Only near-horizontal contacts contribute
            # to the XY support polygon.
            surface_contact_count += 1
            surface_categories.add(category)
            normal_z = abs(float(contact.frame[2]))
            if normal_z >= 0.7:
                points_3d.append(np.asarray(contact.pos[:3], dtype=float).copy())
                support_categories.add(category)

        com = np.asarray(self.data.subtree_com[0], dtype=float)
        jac = np.zeros((3, self.model.nv), dtype=float)
        mujoco.mj_jacSubtreeCom(self.model, self.data, jac, 0)
        com_velocity = jac @ np.asarray(self.data.qvel, dtype=float)
        if points_3d:
            points_3d = np.asarray(points_3d, dtype=float)
            # One support plane is assumed per frame. Median rejects a
            # stray contact on a different level if extra static geometry
            # is introduced later.
            support_plane_z = float(np.median(points_3d[:, 2]))
            same_plane = np.abs(points_3d[:, 2] - support_plane_z) <= 0.08
            points_xy = points_3d[same_plane, :2]
        else:
            support_plane_z = 0.0
            points_xy = np.empty((0, 2), dtype=float)
        contact_count = len(points_xy)
        support_fallback = False
        if contact_count == 0:
            # No near-vertical contact (flight phase, tiptoe tilt, lying on
            # a non-supporting surface). Estimate the support region from
            # the kinematic foot positions instead of returning an empty
            # hull: dynamic_margin stays finite, so the balance signal
            # degrades gracefully rather than collapsing to -inf/zero.
            points_xy = np.array([self.foot_xy("r"), self.foot_xy("l")])
            support_fallback = True
        hull = self._convex_hull_2d(points_xy)
        # A genuine 2D support region needs at least three non-collinear
        # contact points. One foot on tiptoe, two collinear contacts, or the
        # kinematic fallback (two foot positions form a segment, not a
        # region) all collapse to a degenerate hull whose signed margin is
        # <= 0 everywhere.
        hull_area = 0.0
        if len(hull) >= 3:
            hx, hy = hull[:, 0], hull[:, 1]
            hull_area = 0.5 * abs(float(np.dot(hx, np.roll(hy, -1))
                                        - np.dot(hy, np.roll(hx, -1))))
        support_region_ok = bool(len(hull) >= 3 and hull_area > 1e-6)
        # Confirmed support: physical contacts exist AND they form a proper
        # region. Only this may certify "returned inside the real support"
        # semantics (inside_bonus, recovery_successes). The degenerate or
        # fallback margin still drives the continuous balance signal: it
        # measures approach toward the presumed support without certifying
        # an inside state.
        support_confirmed = bool(contact_count > 0 and support_region_ok)
        com_xy = com[:2].copy()
        height = max(float(com[2] - support_plane_z), 0.05)
        capture_point = com_xy + com_velocity[:2] / np.sqrt(9.81 / height)
        support_margin = self._support_polygon_margin(com_xy, hull)
        dynamic_margin = self._support_polygon_margin(capture_point, hull)
        return {
            "contact_count": contact_count,
            "surface_contact_count": surface_contact_count,
            "categories": tuple(sorted(surface_categories)),
            "support_categories": tuple(sorted(support_categories)),
            "hull": hull,
            "support_plane_z": support_plane_z,
            "com_xy": com_xy,
            "com_velocity": com_velocity.copy(),
            "com_velocity_xy": com_velocity[:2].copy(),
            "capture_point": capture_point,
            "support_margin": float(support_margin),
            "dynamic_margin": float(dynamic_margin),
            "supported": bool(contact_count > 0),
            "support_fallback": support_fallback,
            "support_region_ok": support_region_ok,
            "support_confirmed": support_confirmed,
        }

    def _root_pose(self):
        root_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        qa = self.model.jnt_qposadr[root_id]
        base_pos = self.data.qpos[qa:qa + 3]
        qw, qx, qy, qz = self.data.qpos[qa + 3:qa + 7]
        # Матрица поворота локальных координат таза в мировые.
        rot = np.array([
            [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qw*qz),
             2 * (qx*qz + qw*qy)],
            [2 * (qx*qy + qw*qz), 1 - 2 * (qx*qx + qz*qz),
             2 * (qy*qz - qw*qx)],
            [2 * (qx*qz - qw*qy), 2 * (qy*qz + qw*qx),
             1 - 2 * (qx*qx + qy*qy)],
        ])
        return base_pos, rot

    def _relative_to_root(self, world_pos: np.ndarray) -> np.ndarray:
        """Точка в координатах таза: локальный вектор в метрах."""
        base_pos, rot = self._root_pose()
        return rot.T @ (np.asarray(world_pos) - base_pos)

    def _gravity_in_root_frame(self) -> np.ndarray:
        """Единичный вектор гравитации в локальных координатах таза."""
        _, rot = self._root_pose()
        return rot.T @ np.array([0.0, 0.0, -1.0])

    def foot_xy(self, side: str) -> tuple:
        """Горизонтальные координаты (x, y) центра тела стопы в мире."""
        bid = self._foot_bodies[side]
        return float(self.data.xpos[bid, 0]), float(self.data.xpos[bid, 1])

    def foot_slide_speeds(self) -> tuple:
        """(правая, левая): скорость подошв в касательной плоскости (м/с).

        Оценивается по горизонтальному смещению тел стоп между вызовами
        (шаг среды 1/120 с); при первом вызове — (0, 0). Метод детерминирован
        и не зависит от внутренних структур MuJoCo (geom_xvel отсутствует
        в установленных биндингах).
        """
        cur = (self.foot_xy("r"), self.foot_xy("l"))
        t = float(self.data.time)
        out = (0.0, 0.0)
        if self._foot_track is not None:
            t0, pr, pl = self._foot_track
            dt = t - t0
            if dt > 1e-9:
                out = (float(np.hypot(cur[0][0] - pr[0], cur[0][1] - pr[1])) / dt,
                       float(np.hypot(cur[1][0] - pl[0], cur[1][1] - pl[1])) / dt)
        self._foot_track = (t, cur[0], cur[1])
        return out

    def observation(self) -> np.ndarray:
        """Наблюдение (182) для динамического равновесия и позы.

        Содержит базовое состояние и суставы, шесть сигналов контакта
        (стопы, кисти, бедро/голень), локальную гравитацию, координаты
        стоп/ладоней/коленей и COM относительно таза, а также блок
        динамического равновесия в конце: скорость COM (XY), capture point
        относительно таза, динамический запас (clip ±0.5 м), флаги
        наблюдаемости опоры и её fallback-оценки, нормированное отклонение
        capture point от области опоры.
        """
        root_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")
        qpos_adr = self.model.jnt_qposadr[root_id]
        dof_adr = self.model.jnt_dofadr[root_id]
        base = self.data.qpos[qpos_adr:qpos_adr + 7]
        linvel = self.data.qvel[dof_adr:dof_adr + 3]
        angvel = self.data.qvel[dof_adr + 3:dof_adr + 6]

        foot_contacts = self.feet_on_floor()
        hand_contacts = self.hand_on_floor()
        leg_contacts = self.leg_support_on_floor()
        gravity_local = self._gravity_in_root_frame()

        foot_positions = np.concatenate([
            self._relative_to_root(self.data.xpos[self._foot_bodies[s]])
            for s in ("r", "l")])
        palm_positions = np.concatenate([
            self._relative_to_root(self.data.geom_xpos[self._palm_geoms[s]])
            for s in ("r", "l")])
        knee_positions = np.concatenate([
            self._relative_to_root(self.data.xpos[self._knee_bodies[s]])
            for s in ("r", "l")])
        com_position = self._relative_to_root(self.data.subtree_com[0])

        # Dynamic-balance block for the goal-conditioned motor policy.
        # Appended at the end so every pre-existing observation index is
        # preserved: COM velocity XY, capture point relative to the pelvis,
        # clipped dynamic margin, support observability/fallback flags and
        # the capture point offset from the support region, normalized by
        # the hull extent.
        support = self.support_state()
        com_velocity_xy = support["com_velocity"][:2].copy()
        capture_point = np.asarray(support["capture_point"], dtype=float)
        root_xy = np.asarray(self.data.qpos[qpos_adr:qpos_adr + 2],
                             dtype=float)
        capture_point_rel = capture_point - root_xy
        dynamic_margin = float(np.clip(support["dynamic_margin"], -0.5, 0.5))
        support_observable = float(bool(support["contact_count"] > 0))
        support_fallback = float(bool(support["support_fallback"]))
        hull = np.asarray(support["hull"], dtype=float)
        if len(hull) > 0:
            centroid = hull.mean(axis=0)
            extent = max(float(np.max(np.linalg.norm(
                hull - centroid, axis=1))), 0.08)
        else:
            centroid = root_xy
            extent = 0.08
        capture_offset = np.clip((capture_point - centroid) / extent,
                                 -3.0, 3.0)
        balance_features = np.concatenate([
            com_velocity_xy, capture_point_rel,
            np.array([dynamic_margin, support_observable, support_fallback]),
            capture_offset,
        ])

        contacts = np.array([
            *foot_contacts, *hand_contacts, *leg_contacts], dtype=float)
        obs = np.concatenate([
            base, linvel, angvel,
            self.joint_angles(), self.joint_velocities(),
            np.asarray(foot_contacts, dtype=float),
            gravity_local, foot_positions, palm_positions,
            knee_positions, com_position, contacts[2:],
            balance_features,
        ])
        assert obs.shape == (182,), f"unexpected observation shape: {obs.shape}"
        return obs

    # --- метрики состояния --------------------------------------------------
    def pelvis_height(self) -> float:
        return float(self.data.qpos[2])

    @staticmethod
    def _z_axis_tilt_deg(z_axis: np.ndarray) -> float:
        return float(np.degrees(np.arccos(np.clip(float(z_axis[2]), -1.0, 1.0))))

    def pelvis_tilt_deg(self) -> float:
        """Наклон таза относительно мировой вертикали (град)."""
        pelvis_adr = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root")]
        qw, qx, qy, qz = self.data.qpos[pelvis_adr + 3:pelvis_adr + 7]
        z_axis = np.array([
            2 * (qx * qz + qw * qy),
            2 * (qy * qz - qw * qx),
            1 - 2 * (qx * qx + qy * qy),
        ])
        return self._z_axis_tilt_deg(z_axis)

    def trunk_tilt_deg(self) -> float:
        """Наклон грудной клетки в мировом пространстве, включая таз и позвоночник."""
        z_axis = self.data.xmat[self._chest_body_id].reshape(3, 3)[:, 2]
        return self._z_axis_tilt_deg(z_axis)

    def is_fallen(self, height_thresh: float = 0.45, tilt_thresh: float = 60.0) -> bool:
        max_tilt = max(self.pelvis_tilt_deg(), self.trunk_tilt_deg())
        return self.pelvis_height() < height_thresh or max_tilt > tilt_thresh

    def is_physics_invalid(self) -> bool:
        """States that must terminate immediately, with no fall grace.

        NaN/Inf anywhere in the state vector, or the pelvis pushed through
        the floor safety bound. These are not recoverable balance failures,
        so the grace window does not apply to them: they end the episode at
        once regardless of the fall timer.
        """
        if (not np.isfinite(self.data.qpos).all()
                or not np.isfinite(self.data.qvel).all()):
            return True
        return self.pelvis_height() < -0.05

    def is_fallen_for_goal(self, root_quat, root_height: float,
                           allow_transition: bool = False) -> bool:
        """Classify terminal failure using the requested root configuration.

        Upright standing goals retain the legacy height/tilt thresholds.
        For intentionally non-upright or low-root goals, verticality and
        pelvis height are not failure criteria: those configurations may be
        valid tasks. In that mode only invalid physics state or the pelvis
        crossing the hard floor safety bound is terminal. Goal mismatch and
        support quality are evaluated separately by the task reward.
        """
        target_q = np.asarray(root_quat, dtype=float)
        if (target_q.shape != (4,) or not np.isfinite(target_q).all()
                or not np.isfinite(root_height)):
            return True
        q_norm = float(np.linalg.norm(target_q))
        if q_norm < 1e-8:
            return True
        qw, qx, qy, qz = target_q / q_norm
        target_z_axis = np.array([
            2 * (qx * qz + qw * qy),
            2 * (qy * qz - qw * qx),
            1 - 2 * (qx * qx + qy * qy),
        ])
        target_tilt = self._z_axis_tilt_deg(target_z_axis)

        # Preserve legacy thresholds for an upright standing target.
        if (not allow_transition and float(root_height) >= 0.72
                and target_tilt <= 45.0):
            return self.is_fallen()
        # Sitting, kneeling, lying and transitions are not falls merely
        # because the body is low or non-vertical. Balance quality is
        # evaluated separately from terminal failure.
        if (not np.isfinite(self.data.qpos).all()
                or not np.isfinite(self.data.qvel).all()):
            return True
        if self.pelvis_height() < -0.05:
            return True
        if not allow_transition:
            support = self.support_state()
            # An unsupported body with a strong downward COM velocity is
            # an uncontrolled fall. Intentional transitions opt out of this
            # instantaneous test because temporary flight/no-contact phases
            # may be part of the planned movement.
            if (not support["supported"]
                    and float(support["com_velocity"][2]) < -1.0):
                return True
        return False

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