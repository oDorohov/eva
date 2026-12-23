"""EVA — non-blocking control channel (этап 3.3).

Почему не multiprocessing.Queue: на Windows его get_nowait/qsize на
пустой очереди блокируются (Connection.poll(None)), а семафор очереди
опережает pipe (feeder не сбросил) — в живом trainer'е это давало
зависания воркеров и тренера на управленческих командах.

CtrlChannel — shared-memory КОЛЬЦО из N слотов int64 [code, ver] +
заголовок [seq]. writer инкрементит seq и пишет слот seq % N; reader
потребляет слоты по порядку, пока отстал от seq. Кольцо, а не один
слот: если reader не успевает между двумя put'ами, один слот терял
команду — воркер ждал версию весов, которой в слоте уже не было
(кольцевой гейт 12.5 с на апдейт). Кольцо хранит N=64 последних
команд; тяжёлые тела (веса политики) ходят файлами, в канал — только
версия.
"""
from __future__ import annotations

import struct

from multiprocessing.shared_memory import SharedMemory

_CODES = {"pause": 1, "resume": 2, "stop": 3, "saveckpt": 4,
          "publish": 5, "stage": 6, "weights": 7, "gate_release": 8}
_REV = {v: k for k, v in _CODES.items()}
_SLOTS = 64
_HDR = 1            # seq
_SLOT = 2           # code, ver
_SIZE = (1 + _SLOTS * 2) * 8


class CtrlChannel:
    def __init__(self, name: str, create: bool):
        self._shm = SharedMemory(name=name, create=create)
        self._last = 0          # индекс последнего потреблённого слота

    @classmethod
    def create(cls, name: str | None = None):
        import uuid
        name = name or f"ctrl_{uuid.uuid4().hex[:8]}"
        ch = cls.__new__(cls)
        ch._shm = SharedMemory(name=name, create=True, size=_SIZE)
        ch._last = 0
        return ch

    @property
    def name(self) -> str:
        return self._shm.name

    def put(self, code: str, ver: int = 0) -> None:
        seq = struct.unpack_from("=q", self._shm.buf, 0)[0] + 1
        # _HDR/_SLOT — в КВОРДАХ (int64), смещение в БАЙТАХ: раньше
        # off=3 рвал слот пополам, и запись seq затирала младшие байты
        # кода — команды читались как "unknown" и терялись
        off = (_HDR + (seq % _SLOTS) * _SLOT) * 8
        struct.pack_into("=" + "q" * _SLOT, self._shm.buf, off,
                         _CODES[code], ver)
        struct.pack_into("=q", self._shm.buf, 0, seq)

    def poll(self):
        """(code, ver) следующей непотреблённой команды или None.
        drain-цикл воркера вызывает её до None."""
        import os
        seq = struct.unpack_from("=q", self._shm.buf, 0)[0]
        if self._last >= seq:
            return None
        self._last += 1
        off = (_HDR + (self._last % _SLOTS) * _SLOT) * 8
        code, ver = struct.unpack_from("=" + "q" * _SLOT,
                                       self._shm.buf, off)
        if os.environ.get("EVA_CDBG"):
            print(f"  ctrl[{self._shm.name}] seq={seq} "
                  f"got={self._last} code={code} ver={ver}", flush=True)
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
        # _last=0: воркер стартует (import torch ~2 с), пока тренер уже
        # разослал v1..vN — при _last=seq эти команды пропали бы и гейт
        # вечно ждал бы потерянную версию
        return (_from_name, (self._shm.name,))


def _from_name(name: str) -> "CtrlChannel":
    ch = CtrlChannel.__new__(CtrlChannel)
    ch._shm = SharedMemory(name=name, create=False)
    ch._last = 0
    return ch