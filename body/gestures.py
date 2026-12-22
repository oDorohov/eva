"""EVA — библиотека произвольных жестов кисти (Этап 2.5).

Жест = словарь {сустав: угол в градусах} для суставов кистей (и при
необходимости крупных суставов). Все значения в пределах ограничений
DEFAULTS["limits_deg"]; конвертер переводит в целевой вектор 65 суставов
(канонический порядок sim.env.JOINT_NAMES), остальные суставы — 0.

Архитектура (docs/06 § 7): жест — это лишь один из источников целевой
позы; в Этапе 4 те же векторы выдаёт Behavior Engine, в Этапе 3 —
политика. Никаких записанных анимаций: каждый кадр приводы держат
целевые углы, физика считается честно.
"""
from __future__ import annotations

import numpy as np

from sim.env import JOINT_NAMES

_SIDES = ("r", "l")


def _fist() -> dict[str, float]:
    """Кулак: все четыре пальца согнуты, большой палец прижат."""
    g: dict[str, float] = {}
    for s in _SIDES:
        for f in ("index", "middle", "ring", "little"):
            g[f"{f}_mcp_flex_{s}"] = 85.0
            g[f"{f}_pip_flex_{s}"] = 95.0
        g[f"thumb_cmc_{s}"] = 60.0
        g[f"thumb_mcp_{s}"] = 60.0
        g[f"thumb_ip_{s}"] = 45.0
    return g


def _point() -> dict[str, float]:
    """Указательный: индекс выпрямлен, остальные в кулак."""
    g = _fist()
    for s in _SIDES:
        g[f"index_mcp_flex_{s}"] = 5.0
        g[f"index_pip_flex_{s}"] = 0.0
        g[f"thumb_cmc_{s}"] = 30.0
        g[f"thumb_mcp_{s}"] = 25.0
        g[f"thumb_ip_{s}"] = 15.0
    return g


def _victory() -> dict[str, float]:
    """Победа: указательный и средний выпрямлены и разведены."""
    g = _fist()
    for s in _SIDES:
        g[f"index_mcp_flex_{s}"] = 5.0
        g[f"index_pip_flex_{s}"] = 0.0
        g[f"index_mcp_abd_{s}"] = 20.0
        g[f"middle_mcp_flex_{s}"] = 5.0
        g[f"middle_pip_flex_{s}"] = 0.0
        g[f"middle_mcp_abd_{s}"] = -20.0
        g[f"thumb_cmc_{s}"] = 30.0
        g[f"thumb_mcp_{s}"] = 25.0
        g[f"thumb_ip_{s}"] = 15.0
    return g


def _rock() -> dict[str, float]:
    """Rock: указательный и мизинец выпрямлены, средний и безымянный в кулак."""
    g = _fist()
    for s in _SIDES:
        g[f"index_mcp_flex_{s}"] = 5.0
        g[f"index_pip_flex_{s}"] = 0.0
        g[f"index_mcp_abd_{s}"] = 20.0
        g[f"little_mcp_flex_{s}"] = 5.0
        g[f"little_pip_flex_{s}"] = 0.0
        g[f"little_mcp_abd_{s}"] = -20.0
        g[f"thumb_cmc_{s}"] = 30.0
        g[f"thumb_mcp_{s}"] = 30.0
        g[f"thumb_ip_{s}"] = 20.0
    return g


def _ok() -> dict[str, float]:
    """OK: большой и указательный смыкаются, остальные выпрямлены."""
    g: dict[str, float] = {}
    for s in _SIDES:
        g[f"index_mcp_flex_{s}"] = 55.0
        g[f"index_pip_flex_{s}"] = 75.0
        for f in ("middle", "ring", "little"):
            g[f"{f}_mcp_flex_{s}"] = 10.0
            g[f"{f}_pip_flex_{s}"] = 15.0
        g[f"thumb_cmc_{s}"] = 25.0
        g[f"thumb_mcp_{s}"] = 30.0
        g[f"thumb_ip_{s}"] = 25.0
    return g


def _thumbs_up() -> dict[str, float]:
    """Big up: кулак, большой палец выпрямлен."""
    g = _fist()
    for s in _SIDES:
        g[f"thumb_cmc_{s}"] = 0.0
        g[f"thumb_mcp_{s}"] = 0.0
        g[f"thumb_ip_{s}"] = 0.0
    return g


def _thumbs_down() -> dict[str, float]:
    """Big down: кулак, большой палец отведён (ограничение модели —
    отведение в пределах ±60° CMC)."""
    g = _fist()
    for s in _SIDES:
        g[f"thumb_cmc_{s}"] = 55.0
        g[f"thumb_mcp_{s}"] = 0.0
        g[f"thumb_ip_{s}"] = 0.0
    return g


def _relaxed() -> dict[str, float]:
    """Расслабленная кисть: лёгкий естественный сгиб."""
    g: dict[str, float] = {}
    for s in _SIDES:
        for f in ("index", "middle", "ring", "little"):
            g[f"{f}_mcp_flex_{s}"] = 15.0
            g[f"{f}_pip_flex_{s}"] = 25.0
        g[f"thumb_mcp_{s}"] = 15.0
        g[f"thumb_ip_{s}"] = 10.0
    return g


GESTURES: dict[str, dict[str, float]] = {
    "open_palm": {},      # все суставы в нуле — базовая поза
    "fist": _fist(),
    "point": _point(),
    "victory": _victory(),
    "rock": _rock(),
    "ok": _ok(),
    "thumbs_up": _thumbs_up(),
    "thumbs_down": _thumbs_down(),
    "relaxed": _relaxed(),
}

GESTURE_ORDER = ["open_palm", "fist", "point", "victory", "rock", "ok",
                 "thumbs_up", "thumbs_down", "relaxed"]


def gesture_to_targets(name: str) -> np.ndarray:
    """Жест -> целевой вектор 65 суставов (рад, канонический порядок).

    Неизвестный сустав в словаре жеста — ошибка (защита от опечаток).
    """
    if name not in GESTURES:
        raise KeyError(f"unknown gesture {name!r}; known: {sorted(GESTURES)}")
    deg = GESTURES[name]
    known = set(JOINT_NAMES)
    bad = set(deg) - known
    if bad:
        raise KeyError(f"gesture {name!r} has unknown joints: {sorted(bad)}")
    vec = np.zeros(len(JOINT_NAMES))
    for j, a in deg.items():
        vec[JOINT_NAMES.index(j)] = np.deg2rad(a)
    return vec