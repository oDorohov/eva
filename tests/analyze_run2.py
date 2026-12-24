import json
import datetime
import statistics as st
import sys

path = sys.argv[1] if len(sys.argv) > 1 else \
    r"C:\Users\User\Documents\Strata\Workspace\eva\runs\20261223_163955\metrics.jsonl"
eps = []
with open(path, encoding="utf-8") as f:
    for line in f:
        if '"episode"' not in line:
            continue
        r = json.loads(line)
        if r.get("type") == "episode":
            eps.append(r)

t0 = eps[0]["ts"]
print("всего:", len(eps), "успехов:", sum(e["success"] for e in eps))

# успехи по 10-минутным отрезкам
buckets = {}
for e in eps:
    b = int((e["ts"] - t0) // 600)
    buckets.setdefault(b, [0, 0, 0.0])
    buckets[b][0] += 1
    buckets[b][1] += int(e["success"])
    buckets[b][2] += e["balance_s"]
for b in sorted(buckets):
    n, s, bs = buckets[b]
    print("мин %3d-%3d: эп=%6d успех=%3d (%.2f%%) balance_ср=%.3f"
          % (b * 10, b * 10 + 10, n, s, 100.0 * s / n, bs / n))

# максимальный rolling-20 success rate
best = 0.0
best_i = 0
win = []
for i, e in enumerate(eps):
    win.append(e["success"])
    if len(win) > 20:
        win.pop(0)
    if len(win) == 20:
        r = sum(win) / 20
        if r > best:
            best, best_i = r, i
print("максимум rolling-20 success: %.2f (на эпизоте %d, ~мин %.0f)"
      % (best, best_i, (eps[best_i]["ts"] - t0) / 60))

tail = eps[-2000:]
print("последние 2000: success=%.3f balance_ср=%.3f лучший=%.3f"
      % (sum(e["success"] for e in tail) / len(tail),
         st.mean(e["balance_s"] for e in tail),
         max(e["balance_s"] for e in tail)))