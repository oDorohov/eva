"""EVA — non-blocking control channel (этап 3.3).

Почему не multiprocessing.Queue: на Windows его get_nowait/qsize на
пустой очереди блокируются (Connection.poll(None)), а семафор очереди
опережает pipe (feeder не сбросил) — в живом trainer'е это давало
зависания воркеров и тренера на управленческих командах.

CtrlChannel — shared-memory слот из int64: [seq, code, ver]; writer
пишет code/ver и инкрементит seq; reader сравнивает seq со своим
последним и забирает команду без блокировок. Команды — короткие коды;
тяжёлые тела (веса политики) ходят файлами, в канал — только версия.
"""
from __future__ import annotations

from multiprocessing.shared_memory import SharedMemory

_CODES = {"pause": 1, "resume": 2, "stop": 3, "saveckpt": 4,
          "publish": 5, "stage": 6, "weights": 7, "gate_release": 8}
_REV = {v: k for k, v in _CODES.items()}
_HEADER = 3   # seq, code, ver


class CtrlChannel:
    def __init__(self, name: str, create: bool):
        self._shm = SharedMemory(name=name, create=create)
        self._last = -1

    @classmethod
    def create(cls, name: str | None = None):
        import uuid
        name = name or f"ctrl_{uuid.uuid4().hex[:8]}"
        ch = cls.__new__(cls)
        ch._shm = SharedMemory(name=name, create=True, size=_HEADER * 8)
        ch._last = 0
        return ch

    @property
    def name(self) -> str:
        return self._shm.name

    def put(self, code: str, ver: int = 0) -> None:
        import struct
        seq, _c, _v = struct.unpack("=" + "q" * _HEADER,
                                    self._shm.buf[:_HEADER * 8])
        struct.pack_into("=" + "q" * _HEADER, self._shm.buf, 0,
                         seq + 1, _CODES[code], ver)

    def poll(self):
        """(code, ver) если есть новая команда, иначе None."""
        import os
        import struct
        seq, code, ver = struct.unpack("=" + "q" * _HEADER,
                                       self._shm.buf[:_HEADER * 8])
        if os.environ.get("EVA_CDBG"):
            key = (seq, code, ver, self._last)
            if key != getattr(self, "_dbg", None):
                self._dbg = key
                print(f"  ctrl[{self._shm.name}] seq={seq} code={code} "
                      f"ver={ver} last={self._last}", flush=True)
        if seq == self._last:
            return None
        self._last = seq
        return _REV.get(int(code), "unknown"), int(ver)

    def close(self) -> None:
        self._shm.close()

    def unlink(self) -> None:
        try:
            self.close()
        finally:
            self._shm.unlink()

    def __reduce__(self):
        # pickle для Process(args=...): переподключаемся по имени;
        # _last=-1 заставляет первый poll отдать ТЕКУЩЕЕ состояние
        # (последняя команда), а не терять её
        return (_from_name, (self._shm.name,))


def _from_name(name: str) -> "CtrlChannel":
    ch = CtrlChannel.__new__(CtrlChannel)
    ch._shm = SharedMemory(name=name, create=False)
    ch._last = -1
    return ch