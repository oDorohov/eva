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
    episodes = episodes[-max_episodes:]
    ck_dir = os.path.join(run_dir, "ckpts")
    ckpts = sorted(os.listdir(ck_dir)) if os.path.isdir(ck_dir) else []
    return {"run": run_info, "episodes": episodes, "updates": updates,
            "events": events[-50:], "ckpts": ckpts}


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
</style></head><body>
<header>
  <b>EVA monitoring</b><span id="runinfo">—</span>
  <button onclick="cmd('pause')">Пауза</button>
  <button onclick="cmd('resume')">Продолжить</button>
  <button onclick="cmd('saveckpt')">Save checkpoint…</button>
  <button onclick="cmd('demo')">Смотреть демо</button>
  <button onclick="cmd('stop')">Стоп (+save)</button>
  <span id="state"></span>
</header>
<main>
  <div class="card"><h3>Reward эпизодов (rolling 20) — ↑ больше лучше</h3><canvas id="c1"></canvas></div>
  <div class="card"><h3>Success rate (rolling 20) — ↑ больше лучше</h3><canvas id="c2"></canvas></div>
  <div class="card"><h3>Удержание целевой позы, сек — ↑ больше лучше</h3><canvas id="c3"></canvas></div>
  <div class="card"><h3>Падения за update — ↓ меньше лучше</h3><canvas id="c4"></canvas></div>
  <div class="card"><h3>Качество позы (potential 0–1) — ↑ больше лучше</h3><canvas id="c5"></canvas></div>
  <div class="card"><h3>Ошибка позы — ↓ меньше лучше</h3><canvas id="c6"></canvas></div>
  <div class="card"><h3>Доля эпизодов с падением — ↓ меньше лучше</h3><canvas id="c7"></canvas></div>
  <div class="card"><h3>PPO: KL и clip fraction — диагностические метрики</h3><canvas id="c8"></canvas></div>
  <div class="card"><h3>Семейства целевых поз (последние 200) — распределение, не оценка качества</h3><canvas id="c9"></canvas></div>
  <div class="card"><h3>PPO: clip fraction — диагностическая метрика</h3><canvas id="c10"></canvas></div>
  <div class="card" id="ck"><h3>Checkpoint'ы</h3><span id="cklist">—</span></div>
  <div class="card" id="logcard"><h3>Журнал</h3><div id="log"></div></div>
</main>
<script>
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
function draw(cv,vals,color,fill,min=0,max=1){const c=cv.getContext('2d');const W=cv.width=cv.clientWidth,H=cv.height=cv.clientHeight;
 c.clearRect(0,0,W,H);c.strokeStyle='#2a3138';c.strokeRect(.5,.5,W-1,H-1);
 for(let k=0;k<=4;k++){const y=H-8-k*(H-18)/4;c.beginPath();c.moveTo(30,y);c.lineTo(W-4,y);c.stroke();c.fillStyle='#8fa1b3';c.fillText((min+(max-min)*k/4).toFixed(2),2,y+3);}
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
 draw(document.getElementById('c1'),roll(e=>e.reward),'#7fd1ae',false,-100,300);
 draw(document.getElementById('c2'),roll(e=>e.success?1:0),'#7fa8d1',false,0,1);
 draw(document.getElementById('c3'),eps.map(e=>e.goal_hold_s??e.balance_s??0),'#d1c07f',false,0,10);
 bars(document.getElementById('c4'),d.updates.slice(-40).map(u=>u.falls_sum20));
 draw(document.getElementById('c5'),eps.map(e=>e.pose_potential_mean??e.pose_potential??e.pose_potential_final??0),'#7fd1ae',false,0,1);
 draw(document.getElementById('c6'),eps.map(e=>e.pose_error_mean??e.pose_error??e.pose_error_final??0),'#d18c7f',false,0,2);
 draw(document.getElementById('c7'),roll(e=>e.falls>0?1:0),'#d18c7f',false,0,1);
 draw(document.getElementById('c8'),d.updates.slice(-400).map(u=>u.ppo_approx_kl??0),'#7fa8d1',false,0,0.5);
 draw(document.getElementById('c10'),d.updates.slice(-400).map(u=>u.ppo_clip_fraction??0),'#d1c07f',false,0,1);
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
        if self.path.startswith("/api/metrics"):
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