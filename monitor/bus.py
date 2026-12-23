"""EVA — мониторинг обучения, shared-state bus (этап 3.0.1).

Кольцевой буфер снимков состояния среды между обучающим процессом
(trainer/воркеры) и читателями (native viewer, demo viewer). Реализация
по docs/08 § 2: seqlock + crc32, чтобы читатель никогда не увидел
частично записанный кадр.

Раскладка буфера (bytes):
    [0:8]    seq      uint64  — нечётное = идёт запись, чётное = кадр цел
    [8:...]  payload:
        qpos   nq float64
        qvel   nv float64
        ts     float64  — время снимка (monotonic)
        reward float64  — накопленный reward эпизода
        stage  int32    — id curriculum-стадии
        source int32    — 0=train, 1=demo
        ep     int32    — id эпизода
        crc    uint32   — crc32 payload без поля crc

Читатель: читает seq; если нечётно — кадр пропускается (идёт запись);
иначе читает payload, проверяет crc и перечитывает seq: если seq
изменился — кадр был перезаписан во время чтения, пропускаем и
читаем следующий. Никогда не отдаёт частично записанный кадр.
"""
from __future__ import annotations

import zlib
from multiprocessing import shared_memory

import numpy as np

NQ = 72   # 7 (root) + 65 суставов (модель Этапа 2.5)
NV = 71
_META = np.dtype([("ts", "<f8"), ("reward", "<f8"), ("stage", "<i4"),
                  ("source", "<i4"), ("ep", "<i4"), ("crc", "<u4")])
_PAYLOAD = np.dtype([("qpos", "<f8", NQ), ("qvel", "<f8", NV),
                     ("meta", _META)])
SEQ_OFF = 0
SEQ_LEN = 8
PAYLOAD_OFF = SEQ_LEN
BUS_SIZE = SEQ_OFF + SEQ_LEN + _PAYLOAD.itemsize
SEQ_LOCK = 8          # макс. число повторов чтения подряд
SRC_TRAIN = 0
SRC_DEMO = 1


class FrameBus:
    """Один producer, один или несколько consumers (чтение без блокировок)."""

    def __init__(self, name: str | None = None, create: bool = True):
        if create:
            self._shm = shared_memory.SharedMemory(
                name=name, create=True, size=BUS_SIZE)
        else:
            self._shm = shared_memory.SharedMemory(name=name, create=False)
        self.name = self._shm.name
        self._seq = np.frombuffer(self._shm.buf, dtype="<u8",
                                  count=1, offset=SEQ_OFF)
        self._pay = np.frombuffer(self._shm.buf, dtype=_PAYLOAD, count=1,
                                  offset=PAYLOAD_OFF)
        self._counter = 0
        self._last = -1          # последний принятый seq этого читателя

    # --- producer --------------------------------------------------------
    def publish(self, qpos, qvel, ts, reward, stage, source, ep) -> None:
        seq = self._seq[0]
        self._seq[0] = seq + 1                      # нечётное: пишем
        rec = self._pay[0]
        rec["qpos"] = qpos
        rec["qvel"] = qvel
        rec["meta"]["ts"] = ts
        rec["meta"]["reward"] = reward
        rec["meta"]["stage"] = stage
        rec["meta"]["source"] = source
        rec["meta"]["ep"] = ep
        body = bytes(self._shm.buf[PAYLOAD_OFF:
                                   PAYLOAD_OFF + _PAYLOAD.itemsize - 4])
        rec["meta"]["crc"] = zlib.crc32(body)
        self._seq[0] = seq + 2                      # чётное: кадр цел

    # --- consumer --------------------------------------------------------
    def read(self):
        """Вернуть dict со снимком или None, если целостный кадр не читается."""
        for _ in range(SEQ_LOCK):
            s1 = int(self._seq[0])
            if s1 & 1:
                continue                            # идёт запись — пропуск
            if s1 == self._last:
                return None                         # нового кадра нет
            rec = self._pay[0]
            body = bytes(self._shm.buf[PAYLOAD_OFF:
                                       PAYLOAD_OFF + _PAYLOAD.itemsize - 4])
            if zlib.crc32(body) != int(rec["meta"]["crc"]):
                continue                            # torn/брак — пропуск
            s2 = int(self._seq[0])
            if s2 != s1:
                continue                            # перезаписан — следующий
            m = rec["meta"]
            self._last = s1
            return {"seq": s1, "qpos": rec["qpos"].copy(),
                    "qvel": rec["qvel"].copy(), "ts": float(m["ts"]),
                    "reward": float(m["reward"]), "stage": int(m["stage"]),
                    "source": int(m["source"]), "ep": int(m["ep"])}
        return None

    def close(self) -> None:
        for attr in ("_seq", "_pay"):              # снять exported pointers
            if hasattr(self, attr):
                delattr(self, attr)
        self._shm.close()

    def unlink(self) -> None:
        self.close()
        try:
            self._shm.unlink()
        except FileNotFoundError:
            pass