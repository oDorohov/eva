"""EVA — этап 3.0.4: тесты дашборда (агрегация metrics.jsonl,
HTTP API, команды в mailbox)."""
import json
import os
import sys
import tempfile
import time
import urllib.request
from multiprocessing import Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.dashboard import aggregate, build_snapshot, serve, _learning_progress  # noqa: E402

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def main():
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "ckpts"), exist_ok=True)
    open(os.path.join(tmp, "ckpts", "ckpt_5.pt"), "wb").close()
    with open(os.path.join(tmp, "metrics.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "run_start", "ts": 1.0, "run_dir": tmp,
                            "workers": 2, "envs": 4, "seed": 7, "bus": None}) + "\n")
        for i in range(5):
            f.write(json.dumps({"type": "episode", "worker": 0, "env": 0,
                                "ep": i, "reward": -1.0 + i, "length": 1.0,
                                "balance_s": 0.5 * i, "falls": i % 2,
                                "success": i >= 3, "stage": 0, "ts": 2.0 + i,
                                "root_angle_error_mean": 0.1,
                                "root_height_error_mean": 0.2,
                                "contact_error_mean": 0.0,
                                "upright_total_s": None}) + "\n")
        f.write(json.dumps({"type": "update", "ts": 3.0, "update": 1,
                            "reward_mean20": -0.6, "success_rate20": 0.4,
                            "balance_mean20": 0.6, "falls_sum20": 2,
                            "updates_per_s": 0.1, "ppo_approx_kl": 0.012,
                            "ppo_clip_fraction": 0.18,
                            "ppo_epochs_completed": 2,
                            "ppo_early_stopped": True,
                            "ppo_kl_limited": True,
                            "ppo_actor_learning_rate": 0.00005}) + "\n")
        f.write(json.dumps({"type": "event", "ts": 4.0,
                            "msg": "pause (dashboard)"}) + "\n")
    print("1. Агрегация")
    agg = aggregate(tmp)
    check("aggregate: эпизоды/updates/events/ckpts и общий прогресс доступны",
          len(agg["episodes"]) == 5 and len(agg["updates"]) == 1
          and len(agg["events"]) == 1 and agg["ckpts"] == ["ckpt_5.pt"]
          and "learning_progress" in agg,
          str({k: len(v) if isinstance(v, list) else v
               for k, v in agg.items() if k != "run"}))
    snapshot = build_snapshot(tmp)
    trend_rows = [
        {"balance_fraction": i / 100, "pose_error_mean": 1.5 - i / 100,
         "goal_hold_s": i / 50, "success": i >= 60, "falls": 1 if i < 40 else 0}
        for i in range(100)
    ]
    trend = _learning_progress(trend_rows)
    check("learning progress: composite score detects improvement",
          trend["score"] is not None and trend["status"] == "improving"
          and len(trend["series"]) == 100, str(trend))
    check("snapshot: task-relative stability metrics present",
          snapshot["recent_episode_summary"]["root_angle_error_mean"] == 0.1
          and snapshot["recent_episode_summary"]["root_height_error_mean"] == 0.2
          and snapshot["recent_episode_summary"]["contact_error_mean"] == 0.0,
          str(snapshot["recent_episode_summary"]))
    check("snapshot: invalid upright metric is not reported",
          "upright_total_s_max" not in snapshot["recent_episode_summary"])
    check("snapshot: exact policy KL and PPO guard metrics present",
          snapshot["latest"]["policy_kl"] == 0.012
          and snapshot["latest"]["epochs_completed"] == 2
          and snapshot["latest"]["early_stopped"] is True
          and snapshot["latest"]["kl_limited"] is True
          and snapshot["latest"]["actor_learning_rate"] == 0.00005)
    print("2. HTTP-сервер")
    q = CtrlChannel.create()
    srv = serve(tmp, q, 8799)
    time.sleep(0.3)
    with urllib.request.urlopen("http://127.0.0.1:8799/api/metrics",
                                timeout=5) as r:
        d = json.loads(r.read())
    check("GET /api/metrics отдаёт ту же агрегацию",
          len(d["episodes"]) == 5 and d["ckpts"] == ["ckpt_5.pt"])
    with urllib.request.urlopen("http://127.0.0.1:8799/", timeout=5) as r:
        html = r.read().decode("utf-8")
    check("GET / отдаёт страницу дашборда", "EVA monitoring" in html)
    req = urllib.request.Request(
        "http://127.0.0.1:8799/cmd", method="POST",
        data=json.dumps({"cmd": "pause"}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        code = r.status
    cmd = q.poll()
    check("POST /cmd кладёт команду в mailbox", code == 200 and cmd == ("pause", 0),
          str(cmd))
    srv.shutdown()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())