"""EVA — parallel MuJoCo training with goal-conditioned whole-body PPO.

Each worker advances M independent EvaBodyEnv instances. The PPO policy
conditions every action on physical observation, a sampled PoseGoal and
a causal history of recent observations/actions. Stub mode is retained
only for monitoring infrastructure tests.
- --policy ppo: goal-conditioned TCN ActorCritic; weights arrive
  от trainer'а командой "weights"; rollouts уходят в trainer'а,
  который делает PPO clip-update и рассылает веса обратно;
- --policy stub: стабовая политика (случайный набор углов на эпизод) —
  для демонстрационных прогонов мониторинга без обучения.

Trainer:
  - mailbox-команды дашборда: pause / resume / stop / saveckpt;
    плюс внутренние: publish / stage / weights для воркеров;
  - пишет runs/<ts>/metrics.jsonl (append-only: run_start, episode,
    update, event, run_end);
  - checkpoint'ы runs/<ts>/ckpts/ckpt_<update>.pt атомарно
    (tmp + os.replace); автосохранение каждые AUTO_SAVE_UPDATES
    updates или AUTO_SAVE_S секунд; хранится последних KEEP_LAST;
  - curriculum-стадии (train.stages.Curriculum): переходы шлются
    воркерам командой "stage" и пишутся в метрики;
  - выбранная среда (worker 0, env 0) публикуется через FrameBus 30 Гц.

Инвариант RNG (docs/08 § 3): training-RNG (seed'ы torch у воркеров,
seed'ы сред) живут только здесь и в воркерах; компоненты мониторинга
(busrviewer/dashboard/demo) training-поток и его RNG не трогают
(детерминированный тест T1 — tests/test_monitor_trainer.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Process, Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

import numpy as np  # noqa: E402
import torch  # noqa: E402

from monitor.ctrl import CtrlChannel  # noqa: E402
from sim.env import EvaBodyEnv  # noqa: E402
from train.ppo import (ACT_DIM, OBS_DIM, GOAL_DIM, HISTORY_LEN,
                       HISTORY_FRAME_DIM, ARCHITECTURE_VERSION,
                       ActorCritic, PPOCfg, make_ppo_optimizer, action_to_targets,
                       push_history, ppo_update)  # noqa: E402
from train.goals import (sample_pose_goal, start_pose_episode,
                         pose_step_reward, neutral_stand_goal)  # noqa: E402
from train.pushes import PushDisturber  # noqa: E402
from train.stages import (STAGE_NAMES, Curriculum,  # noqa: E402
                          episode_success, initial_pose, step_reward)

FPS = 120
PUBLISH_HZ = 30
# Warm-up phase: until the body's recent mean episode life reaches
# WARMUP_TARGET_S, every goal is the neutral standing goal (see
# goals.neutral_stand_goal). The policy must own "stand without falling"
# before pose goals are worth anything: every run so far died in ~1.4 s
# with success = 0 and upright_total_s = 0, so the pose channel never
# received a usable gradient.
WARMUP_TARGET_S = 3.0
WARMUP_WINDOW = 8
ROLL_T = 256          # строк transition'ов на один rollout-чанк
TARGET_ROWS = 2048    # строк transition'ов на один PPO update
BATCH_EPISODES = 8    # эпизодов на update в stub-режиме
EPISODE_MAX_S = {"standing-10": 12.0, "standing-30": 35.0,
                 "standing-60": 70.0}
POSE_STAGE_NAMES = ("pose-start-ideal", "pose-start-perturbed", "pose-start-robust")
STAGE = 0             # совместимость: начальная стадия
STAGE_NAMES_T = STAGE_NAMES
AUTO_SAVE_UPDATES = 500
AUTO_SAVE_S = 300.0
KEEP_LAST = 10

# Прогрев ленивой цепочки импортов torch.optim (dynamo/sympy) ДО spawn
# воркеров: в живом прогоне конструктор Adam внутри trainer-треда,
# пока spawn-дети грузили torch+mujoco, висел на import-lock'ах
# десятки секунд (faulthandler-стек: adam.py -> _compile -> dynamo).
torch.optim.Adam(torch.nn.Linear(1, 1).parameters(), lr=0.0)


class StubPolicy:
    """Заглушка политики: стабильный набор углов на эпизод.

    deterministic=True (demo): цель из checkpoint'а (demo_goal);
    deterministic=False (train): новая цель на эпизод из своего RNG.
    """

    def __init__(self, seed: int, demo_goal: np.ndarray | None = None):
        self.rng = np.random.default_rng(seed)
        self.demo_goal = demo_goal
        self._ranges = None

    def new_episode_goal(self, env):
        if self._ranges is None:
            self._ranges = (env.joint_lo, env.joint_hi)
        lo, hi = self._ranges
        return self.rng.uniform(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo))

    def act(self, goal, deterministic=False):
        if deterministic and self.demo_goal is not None:
            return self.demo_goal
        return goal


def _load_weights_npz(path):
    """Чтение весов с ретраем: на Windows np.load может получить
    sharing violation, пока тренер пишет файл; до ~3 с ждём, иначе
    None (гейт не снимется — снимет следующий broadcast)."""
    for _ in range(60):
        try:
            with np.load(path) as z:
                return {k: z[k] for k in z.files}
        except (PermissionError, OSError) as e:
            if os.environ.get("EVA_WDBG") and _ == 0:
                print(f"  load retry {type(e).__name__} errno="
                      f"{getattr(e, 'errno', None)} path={path}",
                      flush=True)
            time.sleep(0.05)
    return None


def _run_worker(worker_id, n_envs, seed0, ctrl, ep_q, bus_name, run_dir,
                rollout_q=None, policy_mode="ppo", gate_steps=4096,
                pushes=False, n_workers=1):
    from monitor.bus import FrameBus, SRC_TRAIN
    torch.set_num_threads(1)   # spin-wait пула torch душит гибридные
                               # ядра i9: шаг среды падал в ~6 раз
    bus = FrameBus(name=bus_name, create=False) if bus_name else None
    envs = [EvaBodyEnv() for _ in range(n_envs)]
    torch.manual_seed(seed0 + 1000 * worker_id)
    # Начальные позы эпизодов (отклонения standing-30/60): per-worker
    # seed — воспроизводимость T1 (docs/09 § 4).
    pose_rng = np.random.default_rng(seed0 + 1000 * worker_id + 777)
    if os.environ.get("EVA_WDBG"):
        import faulthandler
        faulthandler.dump_traceback_later(6, repeat=True)
    policy = ActorCritic()
    stubs = ([StubPolicy(seed0 + 1000 * worker_id + 7 * i)
              for i in range(n_envs)] if policy_mode == "stub" else None)
    # эксперимент «возмущения»: по одному планировщику толчков на среду;
    # seed фиксирован — временá и амплитуды толчков воспроизводимы (T1)
    disturbers = ([PushDisturber(seed0 + 1000 * worker_id + 31 * j)
                   for j in range(n_envs)] if pushes else None)
    env_stages = [0] * n_envs
    stage_queues = [[] for _ in range(n_envs)]
    eps = [initial_pose(env_stages[j], e, pose_rng)
           for j, e in enumerate(envs)]
    goals = []
    goal_families = []
    goal_eps = []
    histories = [np.zeros((HISTORY_LEN, HISTORY_FRAME_DIM), dtype=np.float32)
                 for _ in envs]
    # Warm-up state: recent episode lives per env; while the mean of the
    # last WARMUP_WINDOW episodes is below WARMUP_TARGET_S the neutral
    # standing goal stays active (see WARMUP_TARGET_S above).
    warmup_lens = [[] for _ in envs]
    warmup_done = [False] * n_envs
    for e in envs:
        g = neutral_stand_goal()
        family = "warmup"
        goals.append(g)
        goal_families.append(family)
        goal_eps.append(start_pose_episode(e, g, family))
    ep_t0 = [e.data.time for e in envs]
    was_fallen = [e.is_fallen() for e in envs]
    falls = [0] * n_envs
    pub_cnt = [0] * n_envs
    publish = (worker_id, -1)
    paused = False
    # Worker не начинает собирать rollout, пока не загрузит именно v0
    # Trainer. Иначе первый batch будет собран случайной независимой
    # инициализацией ActorCritic и не будет on-policy относительно learner.
    policy_version = None
    while policy_version is None:
        c = ctrl.poll()
        if c is None:
            time.sleep(0.005)
            continue
        cmd, ver = c
        if cmd == "stop":
            if bus is not None:
                bus.close()
            return
        if cmd == "pause":
            paused = True
        elif cmd == "resume":
            paused = False
        elif cmd == "publish":
            publish = (worker_id, ver)
        elif cmd == "weights" and ver == 0:
            path = os.path.join(run_dir, "weights", "w_0.npz")
            data = _load_weights_npz(path)
            if data is not None:
                policy.load_state_dict(
                    {k: torch.as_tensor(v) for k, v in data.items()})
                policy_version = 0
    ep_ids = [0] * n_envs
    buf = [[] for _ in range(n_envs)]
    ep_rew = [0.0] * n_envs
    # Episode-level pose telemetry: aggregate every physics step, not just
    # the final frame (which is often the frame immediately before a fall).
    pose_err_sum = [0.0] * n_envs
    pose_err_min = [float("inf")] * n_envs
    pose_pot_sum = [0.0] * n_envs
    pose_pot_max = [0.0] * n_envs
    contact_err_sum = [0.0] * n_envs
    root_angle_err_sum = [0.0] * n_envs
    root_height_err_sum = [0.0] * n_envs
    pose_samples = [0] * n_envs
    stable_current_s = [0.0] * n_envs
    stable_best_s = [0.0] * n_envs
    stable_total_s = [0.0] * n_envs
    stable_steps = [0] * n_envs
    stability_score_sum = [0.0] * n_envs
    dynamic_margin_sum = [0.0] * n_envs
    support_margin_sum = [0.0] * n_envs
    com_speed_sum = [0.0] * n_envs
    support_contact_sum = [0.0] * n_envs
    torso_support_steps = [0] * n_envs
    arm_support_steps = [0] * n_envs
    # Reward-component and balance-recovery telemetry (per episode):
    stability_rew_sum = [0.0] * n_envs
    balance_rew_sum = [0.0] * n_envs
    near_fall_rew_sum = [0.0] * n_envs
    fall_state_sum = [0.0] * n_envs
    stand_up_sum = [0.0] * n_envs
    hold_stable_sum = [0.0] * n_envs
    cp_error_sum = [0.0] * n_envs
    no_support_steps = [0] * n_envs
    near_fall_steps = [0] * n_envs
    ep_saw_nearfall = [False] * n_envs
    need_goal = [True] * n_envs
    steps_cnt = [0] * n_envs
    pending_weights = []
    waiting = [0] * n_envs   # версия гейта, ожидающая весов (0 = не ждёт)
    # Эпизоды — не через mp.Queue (на Windows pipe+feeder даёт
    # блокировки и отставание семафора), а в свой JSONL-файл воркера;
    # trainer читает его инкрементально с офсетом.
    ep_path = os.path.join(run_dir, f"ep_{worker_id}.jsonl")
    ep_f = open(ep_path, "a", encoding="utf-8")
    _it_prev = time.monotonic()
    while True:
        _now = time.monotonic()
        if os.environ.get("EVA_WDBG") and _now - _it_prev > 0.5:
            print(f" w{worker_id} ITER gap {_now - _it_prev:.2f}s", flush=True)
        _it_prev = _now
        # Управление через shared-memory CtrlChannel: mp.Queue на
        # Windows блокируется на пустых get_nowait/qsize и отстаёт
        # семафором от pipe (см. monitor/ctrl.py).
        while True:
            c = ctrl.poll()
            if c is None:
                break
            cmd, ver = c
            if os.environ.get("EVA_WDBG"):
                print(f" w{worker_id} cmd={cmd} ver={ver}", flush=True)
            if cmd == "pause":
                paused = True
            elif cmd == "resume":
                paused = False
            elif cmd == "stop":
                if bus is not None:
                    bus.close()
                return
            elif cmd == "publish":
                publish = (worker_id, ver)
            elif cmd == "stage":
                # Curriculum меняет стартовую сложность только на границе
                # эпизода конкретной среды. Нельзя сбрасывать физику посреди
                # rollout: такой переход не является MDP transition.
                for j, queue in enumerate(stage_queues):
                    last_target = queue[-1] if queue else env_stages[j]
                    if ver > last_target:
                        queue.append(ver)
            elif cmd == "weights":
                if ver not in pending_weights:
                    pending_weights.append(ver)
                if os.environ.get("EVA_WDBG"):
                    print(f" w{worker_id} pending+ v{ver}", flush=True)
            elif cmd == "gate_release":
                # Устаревшая команда совместимости. В on-policy режиме
                # barrier нельзя снимать без новых весов.
                pass
        # снятие гейтов: среде, ожидающей веса версии m, применяем его
        # сразу, как только он пришёл; остальные среды продолжают шагать
        # снятие гейтов: каждой среде, ожидающей веса версии m,
        # применяем ровно v_m (не ближайшую доступную — иначе одна
        # среда "съедала" версию другой и ждала её вечно); версии
        # удаляем из pending, когда все ждущие их закрыты
        max_applied = 0
        applied_any = False
        for j in range(n_envs):
            if waiting[j] and policy_mode == "ppo":
                hit = None
                for idx, ver in enumerate(pending_weights):
                    if ver == waiting[j]:
                        hit = idx
                        break
                if hit is not None:
                    ver = pending_weights[hit]
                    path = os.path.join(run_dir, "weights", f"w_{ver}.npz")
                    data = _load_weights_npz(path)
                    if data is not None:
                        policy.load_state_dict(
                            {k: torch.as_tensor(v) for k, v in data.items()})
                        policy_version = ver
                        waiting[j] = 0
                        applied_any = True
                        max_applied = max(max_applied, ver)
                        if os.environ.get("EVA_WDBG"):
                            print(f" w{worker_id} apply v{ver} env{j}",
                                  flush=True)
                    elif os.environ.get("EVA_WDBG"):
                        print(f" w{worker_id} env{j} load fail v{ver} "
                              f"exists={os.path.exists(path)}", flush=True)
                elif os.environ.get("EVA_WDBG") and waiting[j]:
                    import struct as _st
                    _seq = _st.unpack_from("=q", ctrl._shm.buf, 0)[0]
                    print(f" w{worker_id} env{j} release miss "
                          f"wait={waiting[j]} pending={pending_weights} "
                          f"seq={_seq} last={ctrl._last}", flush=True)
        if applied_any:
            # чистим только то, что применено всем и никто не ждёт:
            # отставшая среда может требовать старую версию, а по
            # max_applied мы её уже выкинули — и ждала бы до watchdog'а
            # (wall-clock → расходимость T1)
            pending_weights = [v for v in pending_weights
                               if v > max_applied
                               or v in waiting]
            pending_weights = pending_weights[-8:]
        if paused:
            time.sleep(0.05)
            continue
        _acc = [0.0, 0.0, 0.0]
        for j, env in enumerate(envs):
            if waiting[j]:
                continue
            _t0 = time.perf_counter()
            o = env.observation()
            if policy_mode == "ppo":
                with torch.no_grad():
                    a, lp, v = policy.act(o, goals[j], histories[j])
                tgt = action_to_targets(a, env.joint_lo, env.joint_hi)
            else:
                if need_goal[j]:
                    tgt = stubs[j].new_episode_goal(env)
                    need_goal[j] = False
                a, lp, v = np.zeros(65), 0.0, 0.0
            _t1 = time.perf_counter()
            env.set_targets(tgt)
            _t2 = time.perf_counter()
            env.step(1)
            _t3 = time.perf_counter()
            _acc[0] += _t1 - _t0
            _acc[1] += _t3 - _t2
            _acc[2] += time.perf_counter() - _t3
            if disturbers is not None:
                disturbers[j].maybe_push(env, env.data.time)
            if policy_mode == "ppo":
                r, pose_info = pose_step_reward(env, goal_eps[j])
            else:
                r = step_reward(env_stages[j], env, eps[j],
                                pusher=disturbers[j] if disturbers else None)
                pose_info = {}
            ep_rew[j] += r
            if policy_mode == "ppo":
                pe = float(pose_info["pose_error"])
                pp = float(pose_info["pose_potential"])
                ce = float(pose_info["contact_error"])
                pose_err_sum[j] += pe
                pose_err_min[j] = min(pose_err_min[j], pe)
                pose_pot_sum[j] += pp
                pose_pot_max[j] = max(pose_pot_max[j], pp)
                contact_err_sum[j] += ce
                root_angle_err_sum[j] += float(pose_info["root_angle_error"])
                root_height_err_sum[j] += float(pose_info["root_height_error"])
                pose_samples[j] += 1
                dt = 1.0 / FPS
                if pose_info.get("stable", False):
                    stable_current_s[j] += dt
                    stable_total_s[j] += dt
                    stable_steps[j] += 1
                    stable_best_s[j] = max(stable_best_s[j], stable_current_s[j])
                else:
                    stable_current_s[j] = 0.0
                stability_score_sum[j] += float(pose_info.get("stability_score", 0.0))
                dynamic_margin_sum[j] += float(pose_info.get("dynamic_margin_m", -1.0))
                support_margin_sum[j] += float(pose_info.get("support_margin_m", -1.0))
                com_speed_sum[j] += float(pose_info.get("com_speed_m_s", 0.0))
                support_contact_sum[j] += float(pose_info.get("support_contact_count", 0))
                categories = pose_info.get("support_categories", ())
                torso_support_steps[j] += int("torso" in categories)
                arm_support_steps[j] += int("arms" in categories)
                comps = pose_info.get("reward_components", {})
                stability_rew_sum[j] += float(comps.get("stability", 0.0))
                balance_rew_sum[j] += float(comps.get("balance", 0.0)
                                            + comps.get("inside_bonus", 0.0))
                near_fall_rew_sum[j] += float(comps.get("near_fall", 0.0))
                fall_state_sum[j] += float(comps.get("fall_state", 0.0))
                stand_up_sum[j] += float(comps.get("stand_up", 0.0))
                hold_stable_sum[j] += float(comps.get("hold_stable", 0.0))
                cp_error_sum[j] += float(
                    pose_info.get("capture_point_error", 0.0))
                if not pose_info.get("support_observable", False):
                    no_support_steps[j] += 1
                if pose_info.get("near_fall", False):
                    near_fall_steps[j] += 1
                    ep_saw_nearfall[j] = True
            fallen = (bool(pose_info["fallen"]) if policy_mode == "ppo"
                      else env.is_fallen())
            # Terminate only on a *terminal* fall. With the grace period a
            # fallen body keeps the episode alive for GRACE_PERIOD_S, so the
            # raw `fallen` flag no longer ends it; `fallen_terminal` is set
            # once the window expires (or immediately for NaN/invalid). Stub
            # mode has no grace and falls back to the raw flag.
            fallen_terminal = (bool(pose_info.get("fallen_terminal", fallen))
                               if policy_mode == "ppo" else fallen)
            if fallen and not was_fallen[j]:
                falls[j] += 1
            was_fallen[j] = fallen
            t = env.data.time - ep_t0[j]
            done = fallen_terminal or t >= (10.0 if policy_mode == "ppo"
                                            else EPISODE_MAX_S[
                                                STAGE_NAMES[env_stages[j]]])
            if policy_mode == "ppo":
                buf[j].append(np.concatenate([
                    o, goals[j], histories[j].reshape(-1), a,
                    np.array([lp, v, r, 1.0 if done else 0.0],
                             dtype=np.float32)]))
                histories[j] = push_history(histories[j], o, a)
            pub_cnt[j] += 1
            if bus is not None and publish == (worker_id, j) \
                    and pub_cnt[j] % (FPS // PUBLISH_HZ) == 0:
                bus.publish(env.data.qpos.copy(), env.data.qvel.copy(),
                            time.monotonic(), r, env_stages[j], SRC_TRAIN,
                            ep_ids[j])
            if done:
                succ = (goal_eps[j].best_hold_s >= 0.5
                        if policy_mode == "ppo"
                        else episode_success(env_stages[j], eps[j], t))
                if os.environ.get("EVA_WDBG"):
                    print(f" w{worker_id} env{j} EP done steps={steps_cnt[j]}",
                          flush=True)
                rec = {"worker": worker_id, "env": j, "ep": ep_ids[j],
                       "reward": round(ep_rew[j], 3),
                       "length": round(t, 3),
                       "balance_s": round(
                           stable_best_s[j] if policy_mode == "ppo"
                           else eps[j].best_upright_time, 3),
                       "balance_best_s": round(
                           stable_best_s[j] if policy_mode == "ppo"
                           else eps[j].best_upright_time, 3),
                       "balance_total_s": round(
                           stable_total_s[j] if policy_mode == "ppo"
                           else eps[j].total_upright_time, 3),
                       "balance_fraction": round(
                           stable_steps[j] / max(1, pose_samples[j]), 4)
                           if policy_mode == "ppo" else None,
                       "upright_total_s": (None if policy_mode == "ppo"
                                           else round(eps[j].total_upright_time, 3)),
                       "falls": falls[j],
                       "success": succ, "stage": env_stages[j]}
                if policy_mode == "ppo":
                    rec.update({
                        "goal_family": goal_families[j],
                        "pose_error_final": round(float(pose_info.get("pose_error", 0.0)), 4),
                        "pose_error_mean": round(pose_err_sum[j] / max(1, pose_samples[j]), 4),
                        "pose_error_min": round(pose_err_min[j], 4) if pose_samples[j] else None,
                        "pose_potential_final": round(float(pose_info.get("pose_potential", 0.0)), 4),
                        "pose_potential_mean": round(pose_pot_sum[j] / max(1, pose_samples[j]), 4),
                        "pose_potential_max": round(pose_pot_max[j], 4),
                        "contact_error_mean": round(contact_err_sum[j] / max(1, pose_samples[j]), 4),
                        "root_angle_error_mean": round(root_angle_err_sum[j] / max(1, pose_samples[j]), 4),
                        "root_height_error_mean": round(root_height_err_sum[j] / max(1, pose_samples[j]), 4),
                        "pose_samples": pose_samples[j],
                        "goal_hold_s": round(float(goal_eps[j].best_hold_s), 3),
                        "goal_current_hold_s": round(float(goal_eps[j].hold_s), 3),
                        "balance_current_s": round(stable_current_s[j], 3),
                        "balance_best_s": round(stable_best_s[j], 3),
                        "balance_total_s": round(stable_total_s[j], 3),
                        "balance_fraction": round(stable_steps[j] / max(1, pose_samples[j]), 4),
                        "stability_score_mean": round(stability_score_sum[j] / max(1, pose_samples[j]), 4),
                        "dynamic_margin_mean_m": round(dynamic_margin_sum[j] / max(1, pose_samples[j]), 4),
                        "support_margin_mean_m": round(support_margin_sum[j] / max(1, pose_samples[j]), 4),
                        "com_speed_mean_m_s": round(com_speed_sum[j] / max(1, pose_samples[j]), 4),
                        "support_contact_mean": round(support_contact_sum[j] / max(1, pose_samples[j]), 2),
                        "torso_support_fraction": round(torso_support_steps[j] / max(1, pose_samples[j]), 4),
                        "arm_support_fraction": round(arm_support_steps[j] / max(1, pose_samples[j]), 4),
                        "stability_reward_mean": round(stability_rew_sum[j] / max(1, pose_samples[j]), 4),
                        "balance_reward_mean": round(balance_rew_sum[j] / max(1, pose_samples[j]), 4),
                        "near_fall_reward_mean": round(near_fall_rew_sum[j] / max(1, pose_samples[j]), 4),
                        "fall_state_reward_mean": round(fall_state_sum[j] / max(1, pose_samples[j]), 4),
                        "stand_up_reward_mean": round(stand_up_sum[j] / max(1, pose_samples[j]), 4),
                        "stood_up": bool(stand_up_sum[j] > 0.0),
                        "hold_stable_reward_mean": round(hold_stable_sum[j] / max(1, pose_samples[j]), 4),
                        "stable_milestones": int(goal_eps[j].stable_milestones),
                        "capture_point_error_mean": round(cp_error_sum[j] / max(1, pose_samples[j]), 4),
                        "no_support_fraction": round(no_support_steps[j] / max(1, pose_samples[j]), 4),
                        "near_fall_steps": near_fall_steps[j],
                        "fell_after_nearfall": bool(ep_saw_nearfall[j] and fallen),
                        "recovery_attempts": goal_eps[j].recovery_attempts,
                        "recovery_successes": goal_eps[j].recovery_successes,
                    })
                if disturbers is not None and disturbers[j].n_pushes:
                    d = disturbers[j]
                    rec["pushes"] = d.n_pushes
                    rec["recovered"] = d.n_recovered
                    rec["recovery_s"] = (
                        round(float(np.mean(d.recovery_times)), 3)
                        if d.recovery_times else None)
                ep_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                ep_f.flush()
                if disturbers is not None:
                    disturbers[j].reset(env.data.time)
                if stage_queues[j]:
                    env_stages[j] = stage_queues[j].pop(0)
                eps[j] = initial_pose(env_stages[j], env, pose_rng)
                _dur = float(env.data.time - ep_t0[j])
                if not warmup_done[j]:
                    warmup_lens[j].append(_dur)
                    if (len(warmup_lens[j]) >= WARMUP_WINDOW
                            and float(np.mean(warmup_lens[j][-WARMUP_WINDOW:]))
                            >= WARMUP_TARGET_S):
                        warmup_done[j] = True
                        print(f"w{worker_id} env{j}: warmup done, mean life "
                              f"{np.mean(warmup_lens[j][-WARMUP_WINDOW:]):.2f}s"
                              " -> pose goals on", flush=True)
                ep_t0[j] = env.data.time
                was_fallen[j] = env.is_fallen()
                falls[j] = 0
                ep_rew[j] = 0.0
                pose_err_sum[j] = 0.0
                pose_err_min[j] = float("inf")
                pose_pot_sum[j] = 0.0
                pose_pot_max[j] = 0.0
                contact_err_sum[j] = 0.0
                root_angle_err_sum[j] = 0.0
                root_height_err_sum[j] = 0.0
                pose_samples[j] = 0
                stable_current_s[j] = 0.0
                stable_best_s[j] = 0.0
                stable_total_s[j] = 0.0
                stable_steps[j] = 0
                stability_score_sum[j] = 0.0
                dynamic_margin_sum[j] = 0.0
                support_margin_sum[j] = 0.0
                com_speed_sum[j] = 0.0
                support_contact_sum[j] = 0.0
                torso_support_steps[j] = 0
                arm_support_steps[j] = 0
                stability_rew_sum[j] = 0.0
                balance_rew_sum[j] = 0.0
                near_fall_rew_sum[j] = 0.0
                fall_state_sum[j] = 0.0
                stand_up_sum[j] = 0.0
                hold_stable_sum[j] = 0.0
                cp_error_sum[j] = 0.0
                no_support_steps[j] = 0
                near_fall_steps[j] = 0
                ep_saw_nearfall[j] = False
                need_goal[j] = True
                if policy_mode == "ppo":
                    global_episode_index = (
                        ep_ids[j] * n_workers * n_envs
                        + worker_id * n_envs + j)
                    if warmup_done[j]:
                        goals[j], goal_families[j] = sample_pose_goal(
                            env, pose_rng, global_episode_index)
                    else:
                        goals[j] = neutral_stand_goal()
                        goal_families[j] = "warmup"
                    goal_eps[j] = start_pose_episode(
                        env, goals[j], goal_families[j])
                    histories[j].fill(0.0)
                ep_ids[j] += 1
            if len(buf[j]) >= ROLL_T and rollout_q is not None \
                    and policy_mode == "ppo":
                arr = np.array(buf[j], dtype=np.float32)
                if os.environ.get("EVA_WDBG"):
                    import hashlib
                    print(f" w{worker_id} env{j} CHUNK {steps_cnt[j]} "
                          f"t={time.monotonic():.2f} "
                          f"{hashlib.md5(arr.tobytes()).hexdigest()[:10]}",
                          flush=True)
                # V(s_T) сохраняется политикой, которая собрала этот
                # чанк. На terminal transition bootstrap будет замаскирован
                # done; на обычной границе он необходим для GAE.
                last_value = policy.value_of(
                    env.observation(), goals[j], histories[j])
                rollout_q.put((worker_id, j, policy_version, arr, last_value))
                buf[j] = []
            # Синхронный on-policy barrier: после полного набора чанков
            # каждая среда останавливается до публикации следующей версии.
            # Нельзя молча продолжать со старыми весами: это превращает PPO
            # в обучение на stale/off-policy данных.
            steps_cnt[j] += 1
            if os.environ.get("EVA_WDBG") and steps_cnt[j] % 64 == 0:
                print(f"  w{worker_id} env{j} t={time.monotonic():.2f} "
                      f"steps={steps_cnt[j]} "
                      f"waiting={waiting[j]} "
                      f"tgtsum={round(float(np.sum(tgt)), 4)} "
                      f"acc=[{round(_acc[0], 2)},{round(_acc[1], 2)},"
                      f"{round(_acc[2], 2)}]",
                      flush=True)
                _acc = [0.0, 0.0, 0.0]
            if policy_mode == "ppo" and steps_cnt[j] % gate_steps == 0:
                waiting[j] = policy_version + 1


def save_ckpt(run_dir, update, episodes, seed, policy=None, stage=0):
    ck_dir = os.path.join(run_dir, "ckpts")
    os.makedirs(ck_dir, exist_ok=True)
    path = os.path.join(ck_dir, f"ckpt_{update}.pt")
    tmp = path + ".tmp"
    payload = {"update": update, "episodes": len(episodes), "seed": seed,
               "last_episode": episodes[-1] if episodes else None,
               "stage": stage, "stage_names": (POSE_STAGE_NAMES if policy is not None
                                      else STAGE_NAMES),
               "architecture": ARCHITECTURE_VERSION if policy is not None
               else "stub"}
    if policy is not None:
        payload["policy"] = {k: v.detach().cpu()
                             for k, v in policy.state_dict().items()}
    torch.save(payload, tmp)
    os.replace(tmp, path)
    files = sorted((f for f in os.listdir(ck_dir)
                    if f.startswith("ckpt_") and f.endswith(".pt")),
                   key=lambda f: int(f.split("_")[1].split(".")[0]))
    for f in files[:-KEEP_LAST]:
        try:
            os.remove(os.path.join(ck_dir, f))
        except OSError:
            pass
    return path


def _run_trainer(run_dir, n_workers, n_envs, seed0, bus_name,
                 max_updates, cmd, ep_q, warm_start=None,
                 rollout_q=None,
                 policy_mode="ppo", pushes=False, ent_coef=None,
                 lr=None, log=print):
    os.makedirs(run_dir, exist_ok=True)
    if os.environ.get("EVA_WDBG"):
        import faulthandler
        faulthandler.dump_traceback_later(6, repeat=True)
    fm = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")

    def log_rec(rec):
        fm.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fm.flush()

    log_rec({"type": "run_start", "ts": time.time(), "run_dir": run_dir,
             "workers": n_workers, "envs": n_envs, "seed": seed0,
             "bus": bus_name, "policy": policy_mode, "pushes": bool(pushes),
             "architecture": (ARCHITECTURE_VERSION if policy_mode == "ppo"
                              else "stub"),
             "goal_dim": GOAL_DIM if policy_mode == "ppo" else 0,
             "history_len": HISTORY_LEN if policy_mode == "ppo" else 0})
    rollout_q = rollout_q or Queue()
    n_streams = n_workers * n_envs
    chunks_per_upd = max(1, TARGET_ROWS // (n_streams * ROLL_T))
    wcmds = [CtrlChannel.create() for _ in range(n_workers)]
    workers = [Process(target=_run_worker,
                       args=(i, n_envs, seed0, wcmds[i], ep_q, bus_name,
                             run_dir, rollout_q, policy_mode,
                             chunks_per_upd * ROLL_T, pushes, n_workers),
                       daemon=True) for i in range(n_workers)]
    for w in workers:
        w.start()
    if bus_name:
        for ch in wcmds:
            ch.put("publish", 0)
    # Trainer'ный policy должен быть одинаков между прогонами:
    # глобальный torch RNG нового процесса не сеялся, и инициализация
    # trunk'а differed'ась между процессами (инвариант T1 ломался на v1).
    # CUDA learner сохраняет воспроизводимость T1: CUBLAS workspace
    # задаётся до первого CUDA-контекста, а nondeterministic kernels запрещены.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed0 * 7919 + 17)
    ppo_cfg = PPOCfg()
    if ent_coef is not None:
        ppo_cfg.ent_coef = ent_coef
        log_rec({"type": "event", "ts": time.time(),
                 "msg": f"ent_coef override: {ent_coef}"})
    if lr is not None:
        ppo_cfg.learning_rate = lr
        log_rec({"type": "event", "ts": time.time(),
                 "msg": f"learning_rate override: {lr}"})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ActorCritic(
        init_log_std=ppo_cfg.init_log_std).to(device)
    torch.set_num_threads(1)
    opt = make_ppo_optimizer(policy, ppo_cfg)
    log_rec({"type": "event", "ts": time.time(),
             "msg": f"PPO learner device: {device}"})
    if warm_start:
        # дообучение с чекпоинта прошлого прогона: веса загружаем,
        # оптимизатор и curriculum стартуют свежими (награда та же).
        ck = torch.load(warm_start, map_location="cpu")
        if ck.get("policy") is not None:
            if ck.get("architecture") != ARCHITECTURE_VERSION:
                raise ValueError(
                    "warm-start checkpoint architecture mismatch: "
                    f"expected {ARCHITECTURE_VERSION}, "
                    f"got {ck.get('architecture')!r}; old standing MLP "
                    "checkpoints cannot initialize the goal-conditioned policy")
            policy.load_state_dict(
                {k: torch.as_tensor(v) for k, v in ck["policy"].items()})
            # Inherited exploration noise can be wider than the new
            # default (PPOCfg.init_log_std = log(0.1)); a wide std alone
            # topples a body that is otherwise stable (probe_support), so
            # clamp it instead of inheriting it.
            with torch.no_grad():
                _std_cap = float(np.log(0.1))
                if float(policy.log_std.item()) > _std_cap:
                    policy.log_std.fill_(_std_cap)
                    log_rec({"type": "event", "ts": time.time(),
                             "msg": "warm start: clamped log_std to "
                                    f"exp={0.1}"})
            log_rec({"type": "event", "ts": time.time(),
                     "msg": f"warm start: {os.path.basename(warm_start)} "
                            f"(update {ck.get('update')}, "
                            f"stage {ck.get('stage')})"})
    curriculum = Curriculum()
    episodes: list = []
    update = 0
    paused = False
    t_start = time.monotonic()
    last_auto = time.monotonic()
    streams = {(i, j): [] for i in range(n_workers) for j in range(n_envs)}
    streams_ep = {(i, j): [] for i in range(n_workers) for j in range(n_envs)}
    pending_stages = []
    ep_paths = [os.path.join(run_dir, f"ep_{i}.jsonl")
                for i in range(n_workers)]
    ep_offs = [0] * n_workers

    def broadcast_weights():
        # Веса НЕ кладём в mp.Queue целиком: state_dict ~350 КБ не влезает
        # в pipe, feeder-тред держит lock'и очереди, writing в полный
        # pipe, а get_nowait воркера ждёт этот lock — классический
        # deadlock. Клаём npz-файл, в очереди только путь и версия.
        wdir = os.path.join(run_dir, "weights")
        os.makedirs(wdir, exist_ok=True)
        path = os.path.join(wdir, f"w_{update}.npz")
        # np.savez сам дописывает .npz к имени без него — tmp берём
        # уже с .npz, иначе replace получит другой файл
        tmp = os.path.join(wdir, f"w_{update}.tmp.npz")
        np.savez(tmp, **{k: v.detach().cpu().numpy()
                         for k, v in policy.state_dict().items()})
        # атомарная подмена: читатель на Windows может держать файл
        # открытым в момент savez — тогда replace повторяем
        for _ in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as e:
                if os.environ.get("EVA_WDBG") and _ == 0:
                    print(f"trainer: replace fail {type(e).__name__} "
                          f"src={os.path.exists(tmp)} dst={os.path.exists(path)}",
                          flush=True)
                time.sleep(0.05)
        # ретранслируем последние версии: если слот кольца/attach
        # потерял команду, воркер не остался бы ждать версию, которая
        # уже никогда не повторится
        for ch in wcmds:
            for v in range(max(1, update - 3), update + 1):
                ch.put("weights", v)
        if os.environ.get("EVA_WDBG"):
            print(f"trainer: broadcast v{update}", flush=True)
        # сортировка ЛЕКСИКОГРАФИЧЕСКАЯ ломала pruning: "w_10" < "w_2",
        # и свежие w_10..w_13 выкидывались как "самые старые" сразу после
        # создания — воркер ждал файл, которого уже нет (3 с ретраев на
        # среду = цикл 12.5 с). Сортируем по числовому хвосту.
        files = [f for f in os.listdir(wdir)
                 if f.startswith("w_") and f.endswith(".npz")
                 and not f.endswith(".tmp.npz")]
        files.sort(key=lambda f: int(f[2:-4]))
        for f in files[:-4]:
            try:
                os.remove(os.path.join(wdir, f))
            except OSError:
                pass

    # И чистый старт, и warm-start обязаны начать с одной общей v0.
    # Worker блокируется на старте до получения этого файла/сообщения.
    broadcast_weights()
    for ch in wcmds:
        ch.put("weights", 0)

    def drain():
        nonlocal paused
        while True:
            c = cmd.poll()
            if c is None:
                return
            kind, ver = c
            if kind == "pause":
                paused = True
                for ch in wcmds:
                    ch.put("pause")
                log_rec({"type": "event", "ts": time.time(),
                         "msg": "pause (dashboard)"})
            elif kind == "resume":
                paused = False
                for ch in wcmds:
                    ch.put("resume")
                log_rec({"type": "event", "ts": time.time(),
                         "msg": "resume (dashboard)"})
            elif kind == "saveckpt":
                save_ckpt(run_dir, update, episodes, seed0,
                          policy=policy if policy_mode == "ppo" else None,
                          stage=curriculum.stage)
                log_rec({"type": "event", "ts": time.time(),
                         "msg": f"saveckpt {update} (dashboard)"})
            elif kind == "stop":
                raise StopIteration

    def drain_episodes():
        """Съесть эпизоды из ep_q в каноническом порядке и записать.

        Порядок потребления канонический (round-robin по (worker, env)),
        а не порядок поступления в ep_q: иначе джиттер таймингов менял
        очередь curriculum'а и, следовательно, моменты переходов
        стадий (инвариант T1). Вызывается и на итерации главного
        цикла, и внутри ожидания rollouts, чтобы метрики не
        запаздывали за PPO-апдейтом.
        """
        nonlocal pending_stages
        got = 0
        new_recs = []
        for i, path in enumerate(ep_paths):
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8") as f:
                f.seek(ep_offs[i])
                while True:
                    pos = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if not line.endswith("\n"):
                        f.seek(pos)   # недоросшая строка: подождём
                        break
                    try:
                        new_recs.append(json.loads(line))
                    except Exception:
                        pass
                ep_offs[i] = f.tell()
        for rec in new_recs:
            streams_ep[(rec["worker"], rec["env"])].append(rec)
        while any(streams_ep.values()):
            for key in sorted(streams_ep):
                if not streams_ep[key]:
                    continue
                rec = streams_ep[key].pop(0)
                got += 1
                episodes.append(rec)
                log_rec({"type": "episode", **rec, "ts": time.time()})
                new_stage = curriculum.record(rec["success"])
                if new_stage != rec["stage"]:
                    if policy_mode == "ppo":
                        # Доставляем curriculum-команду только на policy
                        # barrier, а не посреди сбора rollout: иначе момент
                        # перехода зависел бы от скорости мониторинга.
                        if not pending_stages or pending_stages[-1] != new_stage:
                            pending_stages.append(new_stage)
                    else:
                        for ch in wcmds:
                            ch.put("stage", new_stage)
                    log_rec({"type": "event", "ts": time.time(),
                             "msg": f"stage -> {(POSE_STAGE_NAMES if policy_mode == 'ppo' else STAGE_NAMES)[new_stage]}"})
            if not any(streams_ep.values()):
                break
        return got

    try:
        while update < max_updates:
            drain()
            if paused:
                time.sleep(0.05)
                continue
            got = drain_episodes()
            if policy_mode == "stub":
                if got:
                    update += 1
                    recent = episodes[-20:]
                    log_rec({"type": "update", "ts": time.time(),
                             "update": update,
                             "reward_mean20": round(float(np.mean(
                                 [r["reward"] for r in recent])), 3),
                             "success_rate20": round(float(np.mean(
                                 [r["success"] for r in recent])), 3),
                             "balance_mean20": round(float(np.mean(
                                 [r["balance_s"] for r in recent])), 3),
                             "falls_sum20": int(sum(r["falls"]
                                                    for r in recent)),
                             "updates_per_s": round(
                                 update / max(time.monotonic() - t_start,
                                               1e-9), 3)})
                continue
            # --- rollouts -> PPO update ---
            # Порядок поступления чанков НЕ влияет на буфер апдейта:
            # каждый поток (worker, env) копится в свою очередь, и
            # апдейт собирается только когда каждый поток дал
            # chunks_per_upd чанков; забор — в фиксированном порядке
            # ключей. Иначе джиттер таймингов мониторинга менял
            # порядок склейки и, следовательно, веса (инвариант T1).
            t0 = time.monotonic()
            t_last = t0
            while True:
                try:
                    wid, j, rollout_version, arr, last_value = rollout_q.get(
                        timeout=0.5)
                except Exception:
                    drain()          # mailbox проверяется и во время
                    drain_episodes()  # набора rollouts: пауза <= 0.5 с
                    if paused:
                        break
                    # guard меряем от ПОСЛЕДНЕГО чанка, а не от начала
                    # цикла: пока хотя бы одна несветованная среда
                    # кормит чанками, get не таймаутится — и gated-среда
                    # голодала бы вечно
                    if time.monotonic() - t_last > 20:
                        # При строгом on-policy barrier нельзя снимать
                        # ожидание и продолжать со старыми весами.
                        log_rec({"type": "event", "ts": time.time(),
                                 "msg": "ERROR: PPO rollout stalled; "
                                        "training stopped without stale update"})
                        raise StopIteration
                    continue
                t_last = time.monotonic()
                if os.environ.get("EVA_WDBG"):
                    print(f"trainer: chunk w{wid}e{j} "
                          f"t={t_last:.2f}", flush=True)
                if rollout_version != update:
                    log_rec({"type": "event", "ts": time.time(),
                             "msg": f"ERROR: stale rollout from w{wid}e{j}; "
                                    f"got policy v{rollout_version}, "
                                    f"expected v{update}"})
                    raise StopIteration
                streams[(wid, j)].append((arr, float(last_value)))
                drain_episodes()   # ep_q дренируется на каждом чанке:
                                   # pipe эпизодов иначе забивается и
                                   # воркер встаёт на ep_q.put
                if all(len(s) >= chunks_per_upd for s in streams.values()):
                    break
            log_rec({"type": "event", "ts": time.time(),
                     "msg": "wait_end " + str(
                         {k: len(v) for k, v in streams.items()})})
            t1 = time.monotonic()
            if all(len(s) >= chunks_per_upd for s in streams.values()):
                # Сначала восстанавливаем отдельную временную последовательность
                # каждой среды, затем складываем их по batch-оси:
                # big.shape == (T, n_streams, transition_width).
                # GAE никогда не проходит из одной среды в другую.
                stream_rows = []
                last_values = []
                for key in sorted(streams):
                    selected = streams[key][:chunks_per_upd]
                    stream_rows.append(np.concatenate(
                        [item[0] for item in selected], axis=0))
                    last_values.append(selected[-1][1])
                    del streams[key][:chunks_per_upd]
                lengths = {rows.shape[0] for rows in stream_rows}
                if len(lengths) != 1:
                    raise RuntimeError(
                        f"inconsistent rollout lengths per stream: {lengths}")
                big = np.stack(stream_rows, axis=1)
                obs_end = OBS_DIM
                goal_end = obs_end + GOAL_DIM
                hist_end = goal_end + HISTORY_LEN * HISTORY_FRAME_DIM
                act_end = hist_end + ACT_DIM
                buf = {
                    "obs": torch.as_tensor(
                        big[:, :, :obs_end], device=device),
                    "goal": torch.as_tensor(
                        big[:, :, obs_end:goal_end], device=device),
                    "history": torch.as_tensor(
                        big[:, :, goal_end:hist_end].reshape(
                            big.shape[0], big.shape[1], HISTORY_LEN,
                            HISTORY_FRAME_DIM), device=device),
                    "acts": torch.as_tensor(
                        big[:, :, hist_end:act_end], device=device),
                    "logp": torch.as_tensor(big[:, :, act_end], device=device),
                    "value": torch.as_tensor(
                        big[:, :, act_end + 1], device=device),
                    "rew": torch.as_tensor(
                        big[:, :, act_end + 2], device=device),
                    "done": torch.as_tensor(
                        big[:, :, act_end + 3], device=device),
                    "last_value": torch.as_tensor(
                        np.asarray(last_values, dtype=np.float32),
                        device=device),
                }
                stats = ppo_update(buf, policy, opt, ppo_cfg)
                t2 = time.monotonic()
                update += 1
                for stage_value in pending_stages:
                    for ch in wcmds:
                        ch.put("stage", stage_value)
                pending_stages.clear()
                broadcast_weights()
                t3 = time.monotonic()
                if os.environ.get("EVA_WDBG"):
                    print(f"trainer: t={t1:.2f} wait={t1 - t0:.2f} "
                          f"upd={t2 - t1:.2f} bcast={t3 - t2:.2f}",
                          flush=True)
                recent = episodes[-20:]
                log_rec({"type": "update", "ts": time.time(),
                         "update": update,
                         "reward_mean20": round(float(np.mean(
                             [r["reward"] for r in recent])) if recent
                             else 0.0, 3),
                         "success_rate20": round(float(np.mean(
                             [r["success"] for r in recent])) if recent
                             else 0.0, 3),
                         "balance_mean20": round(float(np.mean(
                             [r["balance_s"] for r in recent])) if recent
                             else 0.0, 3),
                         "falls_sum20": int(sum(r["falls"] for r in recent))
                         if recent else 0,
                         "dynamic_margin_mean20": round(float(np.mean(
                             [r.get("dynamic_margin_mean_m", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "capture_point_error_mean20": round(float(np.mean(
                             [r.get("capture_point_error_mean", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "stability_reward_mean20": round(float(np.mean(
                             [r.get("stability_reward_mean", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "balance_reward_mean20": round(float(np.mean(
                             [r.get("balance_reward_mean", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "near_fall_reward_mean20": round(float(np.mean(
                             [r.get("near_fall_reward_mean", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "stood_up_fraction20": round(float(np.mean(
                             [1.0 if r.get("stood_up", False) else 0.0
                              for r in recent])) if recent else 0.0, 4),
                         "no_support_fraction_mean20": round(float(np.mean(
                             [r.get("no_support_fraction", 0.0)
                              for r in recent])) if recent else 0.0, 4),
                         "recovery_attempts_sum20": int(sum(
                             r.get("recovery_attempts", 0)
                             for r in recent)),
                         "recovery_successes_sum20": int(sum(
                             r.get("recovery_successes", 0)
                             for r in recent)),
                         "balance_recovery_rate20": round(
                             sum(r.get("recovery_successes", 0)
                                 for r in recent)
                             / max(1, sum(r.get("recovery_attempts", 0)
                                          for r in recent)), 3),
                         "falls_after_nearfall_sum20": int(sum(
                             bool(r.get("fell_after_nearfall"))
                             for r in recent)),
                         "stage": curriculum.stage,
                         "ppo_policy_loss": round(stats.get("clip", 0.0), 5),
                         "ppo_vf": round(stats.get("vf", 0.0), 4),
                         "ppo_return_mean": round(
                             stats.get("return_mean", 0.0), 4),
                         "ppo_return_std": round(
                             stats.get("return_std", 0.0), 4),
                         "ppo_initial_approx_kl": round(
                             stats.get("initial_approx_kl", 0.0), 7),
                         "ppo_initial_ratio_mean": round(
                             stats.get("initial_ratio_mean", 1.0), 6),
                         "ppo_approx_kl": round(stats.get("approx_kl", 0.0), 6),
                         "ppo_clip_fraction": round(
                             stats.get("clip_fraction", 0.0), 4),
                         "ppo_entropy": round(stats.get("ent", 0.0), 4),
                         "ppo_policy_std": round(stats.get("policy_std", 0.0), 5),
                         "ppo_mu_abs": round(stats.get("mu_abs", 0.0), 5),
                         "ppo_action_saturation": round(
                             stats.get("action_saturation", 0.0), 4),
                         "ppo_grad_norm": round(stats.get("grad_norm", 0.0), 5),
                         "ppo_epochs_completed": int(stats.get("epochs_completed", 0)),
                         "ppo_early_stopped": bool(stats.get("early_stopped", 0.0)),
                         "ppo_kl_limited": bool(stats.get("kl_limited", 0.0)),
                         "ppo_actor_learning_rate": round(
                             stats.get("actor_learning_rate",
                                       ppo_cfg.learning_rate), 8),
                         "ppo_gamma": ppo_cfg.gamma,
                         "ppo_lambda": ppo_cfg.lam,
                         "ppo_learning_rate": ppo_cfg.learning_rate,
                         "ppo_clip": ppo_cfg.clip,
                         "ppo_target_kl": ppo_cfg.target_kl,
                         "ppo_epochs_max": ppo_cfg.epochs,
                         "updates_per_s": round(
                             update / max(time.monotonic() - t_start,
                                          1e-9), 3)})
                now = time.monotonic()
                if (update % AUTO_SAVE_UPDATES == 0
                        or now - last_auto > AUTO_SAVE_S):
                    save_ckpt(run_dir, update, episodes, seed0,
                              policy=policy, stage=curriculum.stage)
                    last_auto = now
                    log_rec({"type": "event", "ts": time.time(),
                             "msg": f"autosave {update}"})
    except StopIteration:
        pass
    # финальный дрен: воркеры могли дописать эпизоды после последнего
    # дрена; без settle хвост списка эпизодов зависел бы от wall-clock
    # (инвариант T1 на хвосте)
    time.sleep(0.5)
    drain_episodes()
    save_ckpt(run_dir, update, episodes, seed0,
              policy=policy if policy_mode == "ppo" else None,
              stage=curriculum.stage)
    log_rec({"type": "run_end", "ts": time.time(), "update": update,
             "episodes": len(episodes), "stage": curriculum.stage})
    fm.close()
    for ch in wcmds:
        ch.put("stop")
    for w in workers:
        w.join(timeout=20)
    log(f"trainer done: update={update} episodes={len(episodes)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bus", default=None)
    ap.add_argument("--policy", default="ppo", choices=("ppo", "stub"))
    ap.add_argument("--max-updates", type=int, default=10 ** 9)
    ap.add_argument("--pushes", action="store_true",
                    help="случайные толчки + награда за восстановление")
    ap.add_argument("--warm-start", default=None,
                    help="путь к ckpt_<N>.pt: дообучение с прошлых весов")
    ap.add_argument("--ent-coef", type=float, default=None,
                    help="override PPO entropy coefficient (exploration "
                         "pressure); default keeps PPOCfg.ent_coef")
    ap.add_argument("--lr", type=float, default=None,
                    help="override PPO learning rate; default keeps "
                         "PPOCfg.learning_rate")
    a = ap.parse_args()
    _run_trainer(a.run_dir, a.workers, a.envs, a.seed, a.bus,
                 a.max_updates, CtrlChannel.create(), Queue(),
                 warm_start=a.warm_start,
                 policy_mode=a.policy, pushes=a.pushes, ent_coef=a.ent_coef,
                 lr=a.lr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
