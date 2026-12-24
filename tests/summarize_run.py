import json
import statistics as st

eps = []
with open("runs/20261223_152701/metrics.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        if r.get("type") == "episode":
            eps.append(r)

print("всего эпизодов:", len(eps))
succ = [e for e in eps if e.get("success")]
print("успехов:", len(succ))
if succ:
    print("лучший balance_s среди успехов:", max(e["balance_s"] for e in succ))

n = len(eps)
step = max(1, n // 9)
for k in range(0, n - step + 1, step):
    chunk = eps[k:k + step]
    b = st.mean(e["balance_s"] for e in chunk)
    s = sum(e["success"] for e in chunk) / len(chunk)
    print("эпизоды %6d-%6d: balance_s=%.3f success=%.4f"
          % (chunk[0]["ep"], chunk[-1]["ep"], b, s))

tail = eps[-200:]
print("последние 200: balance_s=%.3f, лучший=%.3f"
      % (st.mean(e["balance_s"] for e in tail),
         max(e["balance_s"] for e in tail)))