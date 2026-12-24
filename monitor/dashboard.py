"""EVA — monitoring, web-дашборд (этап 3.0.4).

Локальный HTTP-сервер: графики и журнал читают runs/<ts>/metrics.jsonl
(append-only) и каталог ckpts/; кнопки управления шлют команды в
mailbox-очередь trainer'а (pause / resume / stop / saveckpt).
Сервер ничего не пишет в обучение: только чтение метрик и запись
в очередь команд.

Запуск:  python monitor/dashboard.py --run-dir DIR [--port 8766]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')

MAX_EPISODES_SHOWN = 400


def aggregate(run_dir: str, max_episodes: int = MAX_EPISODES_SHOWN) -> dict:
    """Собрать состояние дашборда из metrics.jsonl и каталога ckpts."""
    path = os.path.join(run_dir, "metrics.jsonl")
    episodes, updates, events, run_info = [], [], [], {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                t = rec.get("type")
                if t == "episode":
                    episodes.append(rec)
                elif t == "update":
                    updates.append(rec)
                elif t == "event":
                    events.append(rec)
                elif t in ("run_start", "run_end"):
                    run_info = rec
    all_episodes = episodes
    episodes = all_episodes[-max_episodes:]
    ck_dir = os.path.join(run_dir, "ckpts")
    ckpts = sorted(os.listdir(ck_dir)) if os.path.isdir(ck_dir) else []
    return {"run": run_info, "episodes": episodes, "updates": updates,
            "events": events[-50:], "ckpts": ckpts,
            "total_episodes": len(all_episodes),
            "learning_progress": _learning_progress(all_episodes),
            "points": _points_summary(all_episodes)}


def _points_summary(episodes, window: int = 40):
    """Game-style score: the reward points actually earned.

    total_points — cumulative reward over all episodes of the run;
    recent20_points / recent20_mean — points earned in the last 20 episodes;
    status — trend of the mean points per episode (last `window` episodes
    versus the previous `window`); series — cumulative points per episode,
    for the chart. Points are the honest bottom line: everything the task
    pays (progress, balance, holds, milestones) minus everything it charges
    (lying down, falls).
    """
    cumulative = []
    total = 0.0
    for e in episodes:
        r = e.get("reward")
        if isinstance(r, (int, float)):
            total += float(r)
        cumulative.append(round(total, 2))
    rewards = [float(e["reward"]) for e in episodes
               if isinstance(e.get("reward"), (int, float))]
    recent20 = sum(rewards[-20:])
    status, delta = "collecting_data", None
    if len(rewards) >= window * 2:
        delta = ((sum(rewards[-window:])
                  - sum(rewards[-2 * window:-window])) / window)
        status = ("improving" if delta >= 1.0
                  else "declining" if delta <= -1.0 else "plateau")
    elif len(rewards) >= window:
        status = "insufficient_history"
    prev_mean = (round(sum(rewards[-2 * window:-window]) / window, 2)
                 if len(rewards) >= window * 2 else None)
    return {"total_points": round(total, 1),
            "prev_window_mean": prev_mean,
            "recent20_points": round(recent20, 1),
            "recent20_mean": (round(recent20 / min(20, len(rewards)), 2)
                              if rewards else None),
            "status": status,
            "delta_points": round(delta, 2) if delta is not None else None,
            "series": cumulative[-200:]}


def _learning_progress(episodes, window: int = 40):
    """Composite trend from independent task and stability metrics."""
    weights = {"balance": 0.25, "pose": 0.25, "hold": 0.15,
               "success": 0.20, "falls": 0.15}
    series = []
    for end in range(1, len(episodes) + 1):
        rows = episodes[max(0, end - 20):end]
        def avg(key):
            vals = [float(e[key]) for e in rows
                    if isinstance(e.get(key), (int, float))]
            return sum(vals) / len(vals) if vals else None
        pose_error = avg("pose_error_mean")
        fall_rate = sum(1 for e in rows if (e.get("falls", 0) or 0) > 0) / len(rows)
        parts = {
            "balance": avg("balance_fraction"),
            "pose": 1.0 - min(1.0, max(0.0, pose_error / 2.0)) if pose_error is not None else None,
            "hold": min(1.0, max(0.0, avg("goal_hold_s") / 2.0)) if avg("goal_hold_s") is not None else None,
            "success": avg("success"),
            "falls": 1.0 - fall_rate,
        }
        active = [(weights[k], v) for k, v in parts.items() if v is not None]
        score = 100.0 * sum(w * v for w, v in active) / sum(w for w, _ in active) if active else None
        series.append({"score": round(score, 2) if score is not None else None,
                       "components": {k: round(v, 3) for k, v in parts.items() if v is not None}})
    valid = [x["score"] for x in series if x["score"] is not None]
    status, delta = "collecting_data", None
    if len(valid) >= window * 2:
        delta = sum(valid[-window:]) / window - sum(valid[-2*window:-window]) / window
        status = "improving" if delta >= 1.5 else "declining" if delta <= -1.5 else "plateau"
    elif len(valid) >= window:
        status = "insufficient_history"
    return {"score": valid[-1] if valid else None, "status": status,
            "delta_points": round(delta, 2) if delta is not None else None,
            "window_episodes": window, "series": series[-200:],
            "components": series[-1]["components"] if series else {},
            "weights": weights}


def build_snapshot(run_dir: str) -> dict:
    """Create a compact, paste-friendly snapshot without writing any files."""
    data = aggregate(run_dir, max_episodes=10000)
    episodes = data["episodes"]
    updates = data["updates"]
    recent_eps = episodes[-200:]
    recent_updates = updates[-100:]

    def mean(rows, key):
        values = [float(row[key]) for row in rows
                  if isinstance(row.get(key), (int, float))]
        return round(sum(values) / len(values), 6) if values else None

    families = {}
    for family in sorted({e.get("goal_family", "unknown")
                          for e in episodes}):
        rows = [e for e in episodes if e.get("goal_family", "unknown") == family]
        split = max(1, len(rows) // 2)
        early, late = rows[:split], rows[split:] or rows[-1:]
        families[family] = {
            "episodes": len(rows),
            "pose_error_early": mean(early, "pose_error_mean"),
            "pose_error_late": mean(late, "pose_error_mean"),
            "pose_potential_early": mean(early, "pose_potential_mean"),
            "pose_potential_late": mean(late, "pose_potential_mean"),
            "balance_best_s_max": max((float(e.get("balance_best_s", e.get("balance_s", 0)) or 0) for e in recent_eps), default=0.0),
            "balance_total_s_mean": mean(recent_eps, "balance_total_s"),
            "balance_fraction_mean": mean(recent_eps, "balance_fraction"),
            "stability_score_mean": mean(recent_eps, "stability_score_mean"),
            "goal_hold_max_s": max(
                (float(e.get("goal_hold_s", 0) or 0) for e in rows),
                default=0.0),
            "success_rate": mean(rows, "success"),
            "falls_rate": mean(
                [{"fallen": 1 if (e.get("falls", 0) or 0) > 0 else 0}
                 for e in rows], "fallen"),
        }

    latest_update = recent_updates[-1] if recent_updates else {}
    learning_progress = _learning_progress(episodes)
    return {
        "format": "eva-metrics-snapshot-v1",
        "captured_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "run_dir": os.path.abspath(run_dir),
        "run": data["run"],
        "totals": {
            "episodes_in_log": data["total_episodes"],
            "updates": len(updates),
            "checkpoints": data["ckpts"],
        },
        "latest": {
            "update": latest_update.get("update"),
            "reward_mean20": latest_update.get("reward_mean20"),
            "success_rate20": latest_update.get("success_rate20"),
            "falls_sum20": latest_update.get("falls_sum20"),
            "updates_per_s": latest_update.get("updates_per_s"),
            "policy_kl": latest_update.get("ppo_approx_kl"),
            "approx_kl": latest_update.get("ppo_approx_kl"),  # legacy alias
            "clip_fraction": latest_update.get("ppo_clip_fraction"),
            "policy_std": latest_update.get("ppo_policy_std"),
            "epochs_completed": latest_update.get("ppo_epochs_completed"),
            "early_stopped": latest_update.get("ppo_early_stopped"),
            "kl_limited": latest_update.get("ppo_kl_limited"),
            "actor_learning_rate": latest_update.get("ppo_actor_learning_rate"),
            "gamma": latest_update.get("ppo_gamma"),
            "lambda": latest_update.get("ppo_lambda"),
            "learning_rate": latest_update.get("ppo_learning_rate"),
            "clip": latest_update.get("ppo_clip"),
            "target_kl": latest_update.get("ppo_target_kl"),
            "epochs_max": latest_update.get("ppo_epochs_max"),
        },
        "recent_episode_summary": {
            "count": len(recent_eps),
            "reward_mean": mean(recent_eps, "reward"),
            "pose_error_mean": mean(recent_eps, "pose_error_mean"),
            "pose_error_min": min(
                (float(e["pose_error_min"]) for e in recent_eps
                 if isinstance(e.get("pose_error_min"), (int, float))),
                default=None),
            "pose_potential_mean": mean(recent_eps, "pose_potential_mean"),
            "pose_potential_max": max(
                (float(e.get("pose_potential_max", 0) or 0)
                 for e in recent_eps), default=None),
            "goal_hold_max_s": max(
                (float(e.get("goal_hold_s", 0) or 0)
                 for e in recent_eps), default=0.0),
            "root_angle_error_mean": mean(recent_eps, "root_angle_error_mean"),
            "root_height_error_mean": mean(recent_eps, "root_height_error_mean"),
            "contact_error_mean": mean(recent_eps, "contact_error_mean"),
            "dynamic_margin_mean_m": mean(recent_eps, "dynamic_margin_mean_m"),
            "support_margin_mean_m": mean(recent_eps, "support_margin_mean_m"),
            "com_speed_mean_m_s": mean(recent_eps, "com_speed_mean_m_s"),
            "support_contact_mean": mean(recent_eps, "support_contact_mean"),
            "torso_support_fraction": mean(recent_eps, "torso_support_fraction"),
            "arm_support_fraction": mean(recent_eps, "arm_support_fraction"),
            "success_rate": mean(recent_eps, "success"),
            "falls_rate": mean(
                [{"fallen": 1 if (e.get("falls", 0) or 0) > 0 else 0}
                 for e in recent_eps], "fallen"),
        },
        "goal_families": families,
        "learning_progress": learning_progress,
        "points": data.get("points"),
        "recent_episodes": recent_eps[-100:],
        "recent_updates": recent_updates[-50:],
        "notes": {
            "episode_window": "last 200 episodes for summary",
            "balance_s": "goal_relative_stable_support_duration",
            "learning_progress": "weighted_composite_trend_not_a_single_training_objective",
            "raw_episodes": "last 100 episodes",
            "raw_updates": "last 50 PPO updates",
            "metric_direction": {
                "pose_error": "lower_is_better",
                "root_angle_error": "lower_is_better",
                "root_height_error": "lower_is_better",
                "contact_error": "lower_is_better",
                "pose_potential": "higher_is_better",
                "goal_hold_s": "higher_is_better",
                "balance_best_s": "higher_is_better",
                "balance_total_s": "higher_is_better",
                "balance_fraction": "higher_is_better",
                "success_rate": "higher_is_better",
                "falls_rate": "lower_is_better",
                "policy_kl": "diagnostic_exact_gaussian_kl",
                "approx_kl": "legacy_alias_of_policy_kl",
                "clip_fraction": "diagnostic",
            },
        },
    }


PAGE = """<!doctype html>
<html lang="ru"><head><meta charset="utf-8">
<title>EVA — monitoring</title>
<style>
 body{background:#111417;color:#d5dbe1;font:14px/1.45 system-ui,sans-serif;margin:0}
 header{display:flex;gap:14px;align-items:center;padding:10px 16px;background:#181d22;
        border-bottom:1px solid #2a3138;flex-wrap:wrap}
 header b{color:#7fd1ae}
 button{background:#232a31;color:#d5dbe1;border:1px solid #3a444d;border-radius:6px;
        padding:6px 12px;cursor:pointer}
 button:hover{background:#2d3640}
 main{display:grid;grid-template-columns:1fr 1fr;gap:12px;padding:12px}
 .card{background:#181d22;border:1px solid #2a3138;border-radius:8px;padding:10px}
 .card h3{margin:0 0 6px;font-size:13px;color:#8fa1b3;font-weight:600}
 canvas{width:100%;height:150px}
 #log{grid-column:1/3;max-height:160px;overflow:auto;font:12px monospace;color:#9fb3c8}
 #ck{grid-column:1/3}
 #dictcard{grid-column:1/3}
 #dict{font:12px/1.55 system-ui;color:#9fb3c8;columns:2;column-gap:22px}
 #dict b{color:#d5dbe1}
 .sect{grid-column:1/3;margin:8px 0 0;font-size:14px;color:#7fd1ae;font-weight:600}
 .desc{font:11px/1.45 system-ui;color:#78889a;margin:2px 0 8px}
 details#diag{grid-column:1/3}
 details#diag summary{cursor:pointer;color:#8fa1b3;font-size:13px;font-weight:600}
 details#diag .dcard{border-top:1px solid #2a3138;padding:8px 0;margin-top:8px}
 details#diag .dcard h4{margin:0 0 2px;font-size:12px;color:#8fa1b3;font-weight:600}
</style></head><body>
<header>
  <b>EVA monitoring</b><span id="runinfo">—</span>
  <button onclick="cmd('pause')">Пауза</button>
  <button onclick="cmd('resume')">Продолжить</button>
  <button onclick="cmd('saveckpt')">Save checkpoint…</button>
  <button onclick="copySnapshot()">Скопировать снимок JSON</button>
  <button onclick="cmd('demo')">Смотреть демо</button>
  <button onclick="cmd('stop')">Стоп (+save)</button>
  <span id="state"></span>
</header>
<main>
  <div class="sect">Главное — учится ли она не падать</div>
  <div class="card"><h3>Доля времени в устойчивом состоянии (balance_fraction, rolling 20) — ↑</h3>
   <div class="desc">Доля шагов эпизода, когда тело устойчиво: опора подтверждена контактами, capture point внутри опорной области, корпус вертикально, высота под держанием. Главный признак «она не падает» — должен расти.</div>
   <canvas id="c14"></canvas></div>
  <div class="card"><h3>Лучшее непрерывное равновесие, сек (balance_best_s, rolling 20) — ↑</h3>
   <div class="desc">Самая длинная непрерывная серия устойчивого стояния за эпизод. Растёт — она учится стоять дольше без падения.</div>
   <canvas id="c13"></canvas></div>
  <div class="card"><h3>Доля эпизодов с падением (rolling 20) — ↓</h3>
   <div class="desc">Доля эпизодов с терминальным падением (−8 после окна восстановления 0.4 с). Должна снижаться.</div>
   <canvas id="c7"></canvas></div>
  <div class="card" id="progresscard"><h3>Очки — заработано наградой</h3>
   <div class="desc">Сколько очков она реально набрала: сумма наград за все эпизоды прогона — прогресс к цели, равновесие, удержание, вехи — минус штрафы за лежание и падения. Число может быть отрицательным — это нормально, пока каждый эпизод для неё в минусе (падения и лежание дороже, чем заработок). График ниже — доход за эпизод (rolling 20): его рост к нулю и выше и есть цель. Цвет показывает не знак числа, а ТРЕНД: 🟢 она начинает зарабатывать за эпизод больше, чем раньше; 🔴 меньше.</div>
   <div id="progressstatus" style="font-size:22px;color:#7fd1ae;font-weight:700;margin:4px 0">—</div>
   <div id="progresscomponents" class="desc">—</div>
   <canvas id="c15"></canvas></div>

  <div class="sect">Задача — поза и удержание</div>
  <div class="card"><h3>Success rate (rolling 20) — ↑</h3>
   <div class="desc">Доля эпизодов с success: полная целевая поза удержана непрерывно ≥ 0.5 с.</div>
   <canvas id="c2"></canvas></div>
  <div class="card"><h3>Удержание целевой позы, сек (goal_hold_s) — ↑</h3>
   <div class="desc">Секунды удержания полной позы за эпизод: все 65 суставов в допуске + вертикаль + высота + контакты.</div>
   <canvas id="c3"></canvas></div>
  <div class="card"><h3>Качество позы (potential 0–1) — ↑</h3>
   <div class="desc">Близость к целевой позе: 1 = поза достигнута, 0 = далеко (exp(−4 × суммарная ошибка)).</div>
   <canvas id="c5"></canvas></div>
  <div class="card"><h3>Ошибка позы — ↓</h3>
   <div class="desc">Средняя ошибка суставов относительно цели (нормированные углы; 0 = точно в цель).</div>
   <canvas id="c6"></canvas></div>

  <div class="sect">Равновесие — физика</div>
  <div class="card"><h3>Динамический запас опоры (capture point), м — ↑</h3>
   <div class="desc">Запас до края опорной области: ≥ 0 — точка внутри опоры, &lt; −0.08 — зона падения. Растёт — она лучше ловит баланс.</div>
   <canvas id="c16"></canvas></div>
  <div class="card"><h3>Скорость центра масс, м/с — диагностика</h3>
   <div class="desc">Горизонтальная скорость центра масс. Высокая при стоянии = тело дрожит и борется; низкая = устойчив.</div>
   <canvas id="c17"></canvas></div>

  <details class="card" id="diag"><summary>Диагностика — обучение, награда и данные (развернуть)</summary>
   <div class="dcard"><h4>Reward эпизодов (rolling 20)</h4>
    <div class="desc">Сумма наград за эпизод: прогресс к позе, равновесие, удержание, вехи; минус штрафы за лежание и падения.</div>
    <canvas id="c1"></canvas></div>
   <div class="dcard"><h4>Падения за update (falls_sum20)</h4>
    <div class="desc">Терминальные падения за окно обновлений — грубее, чем «доля эпизодов с падением» выше.</div>
    <canvas id="c4"></canvas></div>
   <div class="dcard"><h4>PPO: KL политики</h4>
    <div class="desc">Насколько сильно политика меняется за обновление. Всплески = обучение нестабильно.</div>
    <canvas id="c8"></canvas></div>
   <div class="dcard"><h4>PPO: clip fraction</h4>
    <div class="desc">Доля шагов, обрезанных PPO-клипом. Высокая = обновление слишком агрессивное.</div>
    <canvas id="c10"></canvas></div>
   <div class="dcard"><h4>Ошибка ориентации/высоты корня</h4>
    <div class="desc">Средняя ошибка наклона корпуса и высоты таза относительно цели.</div>
    <canvas id="c11"></canvas></div>
   <div class="dcard"><h4>Ошибка контактов целевой задачи</h4>
    <div class="desc">Расхождение контактов (стопы/кисти/опоры) с целевыми для данной цели.</div>
    <canvas id="c12"></canvas></div>
   <div class="dcard"><h4>Доля времени с опорой корпусом/спиной</h4>
    <div class="desc">Признак лежания/оползания: тело опирается на пол корпусом, а не только стопы.</div>
    <canvas id="c18"></canvas></div>
   <div class="dcard"><h4>Семейства целевых поз (последние 200)</h4>
    <div class="desc">Распределение целей arms/hands/legs/torso. Это распределение, не оценка качества.</div>
    <canvas id="c9"></canvas></div>
  </details>
  <div class="card" id="ck"><h3>Checkpoint'ы</h3><span id="cklist">—</span></div>
  <div class="card" id="logcard"><h3>Журнал</h3><div id="log"></div></div>
  <div class="card" id="dictcard"><h3>Словарь метрик — на что смотреть</h3>
   <div id="dict">
    <b>balance_fraction</b> — доля шагов эпизода в устойчивом состоянии: опора подтверждена контактами, capture point внутри опорной области, корпус вертикально, высота под держанием. Главный признак «она не падает»: <b>↑ больше лучше</b>.<br>
    <b>balance_best_s / balance_total_s</b> — лучшая непрерывная / суммарная секунды равновесия за эпизод. <b>↑</b>.<br>
    <b>goal_hold_s</b> — секунды удержания ПОЛНОЙ целевой позы (все 65 суставов в допуске + вертикаль + высота + контакты). success = непрерывно ≥ 0.5 с.<br>
    <b>stable_milestones</b> — сколько раз засчитано удержание ≥ 2 с непрерывной стабильности (рычаг hold_stable: +0.8/с + веха +1.0). Появление ненулевого значения = она начала удерживать, а не просто вставать.<br>
    <b>hold_stable_reward_mean</b> — средняя награда за просто удержание за эпизод. <b>↑</b>.<br>
    <b>stood_up</b> — был ли подъём после падения (рычаг stand_up +1.5). Навык «упала → встала».<br>
    <b>fall_state_reward_mean</b> — штраф за лежание (−0.5 за каждые 0.1 с в состоянии падения). Менее отрицательный = она меньше лежит.<br>
    <b>falls</b> — терминальные падения за эпизод (−8 каждое после grace-окна 0.4 с). <b>↓ меньше лучше</b>.<br>
    <b>pose_error_mean / pose_potential_mean</b> — ошибка / близость (0–1) к целевой позе. Potential <b>↑</b>, error <b>↓</b>.<br>
    <b>dynamic_margin_mean_m</b> — запас capture point до края опорной области; ≥ 0 = точка внутри опоры, &lt; −0.08 = зона падения.<br>
    <b>recovery_attempts / recovery_successes</b> — попытки и удачные выходы из зоны падения.<br>
    <b>policy_std / entropy (в update)</b> — исследование политики. Слишком низкая = залипание в одной схеме.<br>
    <b>policy_kl / clip_fraction</b> — диагностика PPO: скорость изменения политики; аномальные значения = обучение нестабильно.<br>
    <b>Очки</b> — суммарно заработанная награда за все эпизоды прогона (прогресс, равновесие, удержание, вехи минус штрафы за лежание и падения). Растут — она учится.
   </div>
  </div>
</main>
<script>
async function copySnapshot(){
 const state=document.getElementById('state');
 try{
   const r=await fetch('/api/snapshot');
   if(!r.ok)throw new Error('HTTP '+r.status);
   const snapshot=await r.json();
   const payload=JSON.stringify(snapshot,null,2);
   if(navigator.clipboard && window.isSecureContext){
     await navigator.clipboard.writeText(payload);
   }else{
     const box=document.createElement('textarea');
     box.value=payload;box.style.position='fixed';box.style.opacity='0';
     document.body.appendChild(box);box.select();
     const copied=document.execCommand('copy');box.remove();
     if(!copied)throw new Error('браузер запретил доступ к буферу');
   }
   state.textContent='JSON скопирован ('+payload.length.toLocaleString()+' символов)';
 }catch(e){state.textContent='Не удалось скопировать JSON: '+e.message;}
}
async function cmd(c){
 const state=document.getElementById('state');
 try{
   const r=await fetch('/cmd',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({cmd:c})});
   if(!r.ok)throw new Error('HTTP '+r.status+' — команда недоступна в этом режиме запуска');
   state.textContent=c==='demo'?'Команда демо отправлена':'Команда отправлена';
   poll();
 }catch(e){state.textContent='Ошибка: '+e.message;}
}
function draw(cv,vals,color,fill,min=0,max=1,zeroLine=false){const c=cv.getContext('2d');const W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight;
 c.clearRect(0,0,W,H);c.strokeStyle='#2a3138';c.strokeRect(.5,.5,W-1,H-1);
 for(let k=0;k<=4;k++){const y=H-8-k*(H-18)/4;c.beginPath();c.moveTo(30,y);c.lineTo(W-4,y);c.stroke();c.fillStyle='#8fa1b3';const v=min+(max-min)*k/4;c.fillText((max-min)>50?Math.round(v).toLocaleString("ru-RU"):v.toFixed(2),2,y+3);}
  if(zeroLine&&min<0&&max>0){const y0=H-8-(0-min)/(max-min)*(H-18);c.save();c.setLineDash([4,4]);c.strokeStyle="#7fd1ae";c.beginPath();c.moveTo(30,y0);c.lineTo(W-4,y0);c.stroke();c.restore();c.fillStyle="#7fd1ae";c.fillText("цель 0",32,y0-3);}
 if(!vals.length)return;c.strokeStyle=color;c.lineWidth=1.5;c.beginPath();
 vals.forEach((v,i)=>{const x=30+(vals.length<=1?0:i/(vals.length-1)*(W-36));const y=H-8-(Math.max(min,Math.min(max,v))-min)/(max-min||1)*(H-18);
   i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();
 c.fillStyle='#8fa1b3';c.fillText(Number(vals[vals.length-1]).toFixed(3),W-55,12);}
function bars(cv,vals,labels=[]){const c=cv.getContext('2d');const W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight;
 c.clearRect(0,0,W,H);if(!vals.length)return;const mx=Math.max(...vals,1),slot=(W-8)/vals.length;
 vals.forEach((v,i)=>{const h=v/mx*(H-30),x=4+i*slot;c.fillStyle='#7fa8d1';c.fillRect(x,H-22-h,Math.max(slot-3,1),h);
 c.fillStyle='#9eafbd';c.font='10px system-ui';c.fillText(String(labels[i]??''),x,H-7);c.fillText(String(v),x,H-25-h);});}
async function poll(){try{const r=await fetch('/api/metrics');const d=await r.json();
 document.getElementById('runinfo').textContent=
   `run ${d.run.run_dir||''} workers=${d.run.workers??'?'} envs=${d.run.envs??'?'} seed=${d.run.seed??'?'}`;
 const eps=d.episodes;const n=20;
 const roll=(f)=>{const out=[];for(let i=0;i<eps.length;i++){const s=eps.slice(Math.max(0,i-n+1),i+1);out.push(s.reduce((a,e)=>a+f(e),0)/s.length);}return out;};
  const rollAvg=(vals,w=20)=>{const out=[];let s=0;for(let i=0;i<vals.length;i++){s+=vals[i];if(i>=w)s-=vals[i-w];out.push(s/Math.min(i+1,w));}return out;};
 draw(document.getElementById('c1'),roll(e=>e.reward),'#7fd1ae',false,-100,300);
 draw(document.getElementById('c2'),roll(e=>e.success?1:0),'#7fa8d1',false,0,1);
 draw(document.getElementById('c3'),eps.map(e=>e.goal_hold_s??0),'#d1c07f',false,0,2);
 draw(document.getElementById('c13'),rollAvg(eps.map(e=>e.balance_best_s??e.balance_s??0)),'#7fd1ae',false,0,5);
 draw(document.getElementById('c14'),rollAvg(eps.map(e=>e.balance_fraction??0)),'#7fa8d1',false,0,1);
 bars(document.getElementById('c4'),d.updates.slice(-40).map(u=>u.falls_sum20));
 draw(document.getElementById('c5'),eps.map(e=>e.pose_potential_mean??e.pose_potential??e.pose_potential_final??0),'#7fd1ae',false,0,1);
 draw(document.getElementById('c6'),eps.map(e=>e.pose_error_mean??e.pose_error??e.pose_error_final??0),'#d18c7f',false,0,2);
 draw(document.getElementById('c11'),eps.map(e=>((e.root_angle_error_mean??0)+(e.root_height_error_mean??0))/2),'#7fa8d1',false,0,1);
 draw(document.getElementById('c12'),eps.map(e=>e.contact_error_mean??0),'#d1c07f',false,0,1);
 draw(document.getElementById('c16'),eps.map(e=>e.dynamic_margin_mean_m??-1),'#7fd1ae',false,-0.5,0.5);
 draw(document.getElementById('c17'),eps.map(e=>e.com_speed_mean_m_s??0),'#7fa8d1',false,0,2);
 draw(document.getElementById('c18'),eps.map(e=>e.torso_support_fraction??0),'#d1c07f',false,0,1);
 draw(document.getElementById('c7'),roll(e=>e.falls>0?1:0),'#d18c7f',false,0,1);
 draw(document.getElementById('c8'),d.updates.slice(-400).map(u=>u.ppo_approx_kl??0),'#7fa8d1',false,0,0.5);
 draw(document.getElementById('c10'),d.updates.slice(-400).map(u=>u.ppo_clip_fraction??0),'#d1c07f',false,0,1);
 const p=d.points||{};
 const labels={improving:"🟢 очки растут — она учится",declining:"🔴 очки падают — закрепляет плохое",plateau:"🟡 плато по очкам",collecting_data:"Сбор данных",insufficient_history:"Недостаточно истории"};
 document.getElementById("progressstatus").textContent=(p.total_points==null?"—":Number(p.total_points).toLocaleString("ru-RU"))+" очков";
  document.getElementById("progresscomponents").textContent=(labels[p.status]||p.status)+(p.recent20_mean==null?"":" · последние 20 эпизодов: в среднем "+p.recent20_mean+" очк./эпизод · предыдущие 40: "+(p.prev_window_mean==null?"—":p.prev_window_mean)+" очк./эпизод");
 const inc=rollAvg(eps.map(e=>e.reward??0));
 {const mn0=Math.min(...inc),mx0=Math.max(...inc);const pad=Math.max((mx0-mn0)*0.15,0.5);
  draw(document.getElementById("c15"),inc,"#7fd1ae",false,mn0-pad,mx0+pad,true);}
 const fam={};eps.slice(-200).forEach(e=>{if(e.goal_family)fam[e.goal_family]=(fam[e.goal_family]||0)+1;});
 bars(document.getElementById('c9'),Object.values(fam),Object.keys(fam));
 document.getElementById('cklist').textContent=d.ckpts.join('  ')||'—';
 document.getElementById('log').textContent=d.events.map(e=>`${(e.ts).toFixed(0)} ${e.msg}`).join('\\n');
 document.getElementById('state').textContent=d.run.run_end?'завершён':'работает';
 }catch(e){}}
poll();setInterval(poll,1000);
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    run_dir = ""
    cmd = None
    demo_q = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/snapshot"):
            body = json.dumps(build_snapshot(self.run_dir),
                              ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/api/metrics"):
            body = json.dumps(aggregate(self.run_dir),
                              ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"{}")
        c = payload.get("cmd")
        if c == "demo" and self.demo_q is not None:
            self.demo_q.put("demo")
            self.send_response(200)
        elif c in ("pause", "resume", "stop", "saveckpt") and self.cmd:
            self.cmd.put(c)
            self.send_response(200)
        else:
            self.send_response(400)
        self.send_header("Content-Length", "0")
        self.end_headers()


def serve(run_dir, cmd, port=8766, demo_q=None):
    Handler.run_dir = run_dir
    Handler.cmd = cmd
    Handler.demo_q = demo_q
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    srv = serve(a.run_dir, None, a.port)
    print(f"dashboard: http://127.0.0.1:{a.port}")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())