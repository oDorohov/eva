"""EVA — этап 3.0.3: тесты trainer-скелета (управление pause/resume/
stop/saveckpt, заморозка эпизодов на паузе, T1: детерминизм при
включённом/выключенном мониторинге)."""
import json
import os
import sys
import time
from multiprocessing import Process, Queue

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.bus import FrameBus  # noqa: E402
from monitor.ctrl import CtrlChannel  # noqa: E402
from monitor.trainer import _run_trainer  # noqa: E402

OK, BAD = [], []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def read_metrics(run_dir):
    path = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def episodes_of(recs):
    return [(r["worker"], r["env"], r["ep"], r["reward"], r["length"],
             r["balance_s"], r["falls"], r["success"], r["stage"])
            for r in recs if r["type"] == "episode"]


def test_control(tmp):
    run_dir = os.path.join(tmp, "ctl")
    cmd_q, ep_q = CtrlChannel.create(), Queue()
    p = Process(target=_run_trainer,
                args=(run_dir, 1, 2, 7, None, 10 ** 9, cmd_q, ep_q),
                daemon=False)
    p.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20:
        recs = read_metrics(run_dir)
        if sum(r["type"] == "episode" for r in recs) >= 2:
            break
        time.sleep(0.2)
    n1 = sum(r["type"] == "episode" for r in read_metrics(run_dir))
    check("trainer пишет эпизоды в metrics.jsonl", n1 >= 2, f"n={n1}")

    cmd_q.put("pause")
    time.sleep(1.5)          # даём дренить уже буферизованные эпизоды
    n2 = sum(r["type"] == "episode" for r in read_metrics(run_dir))
    time.sleep(2.5)
    n2b = sum(r["type"] == "episode" for r in read_metrics(run_dir))
    check("пауза замораживает эпизоды", n2b == n2, f"было {n2}, стало {n2b}")

    cmd_q.put("resume")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20:
        n3 = sum(r["type"] == "episode" for r in read_metrics(run_dir))
        if n3 > n2b:
            break
        time.sleep(0.2)
    check("resume возобновляет эпизоды", n3 > n2b, f"стало {n3}")

    cmd_q.put("saveckpt")
    ck = os.path.join(run_dir, "ckpts")
    files = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 8:
        files = os.listdir(ck) if os.path.isdir(ck) else []
        if files:
            break
        time.sleep(0.2)
    check("saveckpt создаёт checkpoint-файл", len(files) >= 1, str(files))

    cmd_q.put("stop")
    p.join(timeout=30)
    recs = read_metrics(run_dir)
    check("stop завершает trainer и пишет run_end",
          any(r["type"] == "run_end" for r in recs))
    ck_files = sorted(os.listdir(os.path.join(run_dir, "ckpts")))
    end_up = next((r["update"] for r in recs if r["type"] == "run_end"), -1)
    # финальный save_ckpt может совпасть по номеру с ручным (между
    # командами не успевает пройти апдейт) — os.replace перезапишет тот
    # же файл; важно, что финальный чекпоинт существует
    check("stop сохраняет финальный checkpoint",
          any(f == f"ckpt_{end_up}.pt" for f in ck_files), str(ck_files))


def _run_seed(run_dir, bus_name):
    _run_trainer(run_dir, 1, 2, 42, bus_name, 4, CtrlChannel.create(),
                 Queue())


def test_determinism(tmp):
    # прогон без мониторинга
    d1 = os.path.join(tmp, "det1")
    p1 = Process(target=_run_seed, args=(d1, None), daemon=False)
    p1.start()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        recs = read_metrics(d1)
        if any(r["type"] == "run_end" for r in recs):
            break
        time.sleep(0.3)
    p1.join(timeout=20)
    recs1 = read_metrics(d1)
    eps1 = episodes_of(recs1)
    updates1 = [r for r in recs1 if r["type"] == "update"]
    if updates1:
        first = updates1[0]
        check("первый rollout собран той же политикой, что обучает Trainer",
              abs(first.get("ppo_initial_approx_kl", 1.0)) < 1e-5
              and abs(first.get("ppo_initial_ratio_mean", 0.0) - 1.0) < 1e-5,
              f"KL={first.get('ppo_initial_approx_kl')}, "
              f"ratio={first.get('ppo_initial_ratio_mean')}")
    else:
        check("Trainer выполнил PPO update", False, "нет update-записей")
    # прогон с включённым мониторингом (bus пишет, читатель медленный)
    bus = FrameBus(create=True)
    d2 = os.path.join(tmp, "det2")
    p2 = Process(target=_run_seed, args=(d2, bus.name), daemon=False)
    p2.start()
    frames = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30:
        r = bus.read()
        if r is not None:
            frames += 1
            time.sleep(0.03)      # медленный читатель
        recs = read_metrics(d2)
        if any(r2["type"] == "run_end" for r2 in recs):
            break
    p2.join(timeout=20)
    eps2 = episodes_of(read_metrics(d2))
    check("мониторинг работает: bus получил кадры", frames > 5, f"frames={frames}")
    # Последовательность завершённых эпизодов детерминирована (веса и
    # training-RNG не зависят от мониторинга), но точка отсечения
    # (update=4) приходится на разный wall-clock: с мониторингом воркеры
    # медленнее и в момент стопа находятся в другой фазе эпизода.
    # Сравниваем общий префикс — он и есть инвариант T1.
    # Порядок записи эпизодов между воркерами зависит от wall-clock
    # (дрен по arrival), а последний незавершённый эпизод каждой среды
    # обрывается в момент стопа по-разному. Инвариант T1 — по среде:
    # последовательность её эпизодов (в порядке ep) идентична на общем
    # префиксе; сравниваем пер-группу, а не глобально.
    groups = {}
    for r in eps1 + eps2:
        groups.setdefault((r[0], r[1]), {"a": [], "b": []})
    n_a = len(eps1)
    for r in eps1:
        groups[(r[0], r[1])]["a"].append(r)
    for r in eps2:
        groups[(r[0], r[1])]["b"].append(r)
    ok_t1, detail = True, []
    for k, g in sorted(groups.items()):
        na, nb = len(g["a"]), len(g["b"])
        n = min(na, nb)
        same = n >= 10 and g["a"][:n] == g["b"][:n]
        ok_t1 = ok_t1 and same
        detail.append(f"{k}:{n}/{na}/{nb}")
    check("T1: последовательность эпизодов идентична при вкл/выкл мониторинга",
          ok_t1, " ".join(detail))
    bus.unlink()


def main():
    tmp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.environ.get("TEMP", "."),
        f"eva_mon_test_{int(time.time())}")
    os.makedirs(tmp, exist_ok=True)
    print("1. Управление trainer'ом")
    test_control(tmp)
    print("2. T1: детерминизм при мониторинге")
    test_determinism(tmp)
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())