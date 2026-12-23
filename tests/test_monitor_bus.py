"""EVA — этапы 3.0.1: тесты shared-state bus (seqlock-целостность,
пропуск частично записанных кадров, mailbox-порядок, multiproc-поток)."""
import multiprocessing as mp
import sys
import time

sys.path.insert(0, r'C:\Users\User\Documents\Strata\Workspace\eva')
from monitor.bus import FrameBus, SRC_TRAIN  # noqa: E402

OK = []
BAD = []


def check(name, cond, detail=""):
    (OK if cond else BAD).append(name)
    print(f"  [{'OK ' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def frame(i):
    q = [float(i)] * 72
    v = [float(i) * 0.5] * 71
    return q, v


def _writer(name, n):
    bus = FrameBus(name=name, create=False)
    for i in range(n):
        q, v = frame(i)
        bus.publish(q, v, time.monotonic(), -i, 0, SRC_TRAIN, i)
        time.sleep(0.002)
    bus.close()


def test_roundtrip():
    bus = FrameBus(create=True)
    q, v = frame(3)
    bus.publish(q, v, 1.5, -7.25, 2, SRC_TRAIN, 9)
    r = bus.read()
    check("round-trip: qpos/qvel/meta сохранены",
          r is not None and r["qpos"][0] == 3.0 and r["qvel"][70] == 1.5
          and r["reward"] == -7.25 and r["stage"] == 2 and r["ep"] == 9,
          f"seq={r['seq'] if r else None}")
    r2 = bus.read()
    check("повторное чтение без нового кадра — None", r2 is None)
    # torn: нечётный seq (идёт запись) — кадр пропускается
    bus._seq[0] += 1
    bus._pay[0]["qpos"][:] = 999.0
    check("нечётный seq (запись) — пропуск, не частичный кадр",
          bus.read() is None)
    # torn: crc не совпадает (payload побит) — пропуск
    bus._seq[0] += 1
    check("битый crc — пропуск", bus.read() is None)
    # следующий целый кадр виден
    q, v = frame(4)
    bus.publish(q, v, 2.5, -1.0, 0, SRC_TRAIN, 10)
    r = bus.read()
    check("после пропусков читается следующий целый кадр",
          r is not None and r["qpos"][0] == 4.0 and r["ep"] == 10)
    bus.unlink()


def test_multiproc():
    bus = FrameBus(create=True)
    p = mp.Process(target=_writer, args=(bus.name, 150))
    p.start()
    got = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:
        r = bus.read()
        if r is not None:
            got.append(r)
    p.join(timeout=5)
    seqs = [r["seq"] for r in got]
    check("multiproc: кадры читаются из другого процесса", len(got) > 30,
          f"получено {len(got)}")
    check("multiproc: seq монотонно растут, без пропусков-повторов",
          all(b > a for a, b in zip(seqs, seqs[1:])))
    check("multiproc: payload валиден (crc проверен bus'ом)",
          all(abs(r["qpos"][0] - r["ep"]) < 1e-9 for r in got))
    bus.unlink()


def test_mailbox():
    q = mp.Queue()
    cmds = [f"cmd{i}" for i in range(50)]
    for c in cmds:
        q.put(c)
    out = [q.get(timeout=2) for _ in cmds]
    check("mailbox: порядок команд сохранён", out == cmds)


def main():
    print("1. Кольцевой буфер: целостность кадров")
    test_roundtrip()
    print("2. Межпроцессный обмен")
    test_multiproc()
    print("3. Mailbox")
    test_mailbox()
    print(f"\nИТОГ: {len(OK)}/{len(OK) + len(BAD)} проверок пройдено")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(main())