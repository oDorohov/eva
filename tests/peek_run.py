import json
import statistics as st

path = r"C:\Users\User\Documents\Strata\Workspace\eva\runs\20261223_163955\metrics.jsonl"
eps = []
with open(path, encoding="utf-8") as f:
    for line in f:
        if '"episode"' not in line:
            continue
        r = json.loads(line)
        if r.get("type") == "episode":
            eps.append(r)

print("эпизодов:", len(eps))
if not eps:
    raise SystemExit
succ = sum(1 for e in eps if e.get("success"))
print("успехов:", succ)
last = eps[-300:]
print("последние 300: success=%.3f balance_s=%.3f лучший=%.3f"
      % (sum(e["success"] for e in last) / len(last),
         st.mean(e["balance_s"] for e in last),
         max(e["balance_s"] for e in last)))
print("стадии:", sorted(set(e["stage"] for e in eps)))