"""Зонд: первый различающийся эпизод между двумя прогонами det1/det2."""
import json
import os
import sys


def _m(p):
    for cand in (p, os.path.join(p, "det1"), os.path.join(p, "det2")):
        f = os.path.join(cand, "metrics.jsonl")
        if os.path.exists(f):
            return f
    raise SystemExit("no metrics at " + p)


def eps(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            if '"episode"' in l:
                r = json.loads(l)
                out.append({k: r[k] for k in
                            ("worker", "env", "ep", "reward", "length",
                             "balance_s", "falls", "success", "stage")})
    return out


d = sys.argv[1]
e = sys.argv[2] if len(sys.argv) > 2 else d + "/det2"
a = eps(_m(d))
b = eps(_m(e))
n = min(len(a), len(b))
i = next((k for k in range(n) if a[k] != b[k]), None)
print("len", len(a), len(b), "first mismatch", i)
if i is not None:
    print("A", a[max(0, i - 2):i + 2])
    print("B", b[max(0, i - 2):i + 2])