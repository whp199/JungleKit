# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scene registry — the order here is the order of keys 1–9, 0."""

from __future__ import annotations

import importlib
from typing import Type

from .base import Scene

_REGISTRY_SPEC: tuple[tuple[str, str], ...] = (
    ("rave", "RaveScene"),
    ("ark", "ArkScene"),
    ("campfire", "CampfireScene"),
    ("snowboard", "SnowboardScene"),
    ("kart", "KartScene"),
    ("whiplash", "WhiplashScene"),
    ("christmas", "ChristmasScene"),
    ("jetski", "JetskiScene"),
    ("pacman", "PacmanScene"),
    ("band", "BandScene"),
    ("canal", "CanalScene"),
)

SCENES: list[Type[Scene]] = []
SCENE_MAP: dict[str, Type[Scene]] = {}


def _register(modname: str, clsname: str) -> None:
    try:
        mod = importlib.import_module(f"{__name__}.{modname}")
        cls = getattr(mod, clsname, None)
        if cls is not None:
            SCENES.append(cls)
            key = getattr(cls, "key", modname)
            SCENE_MAP[key] = cls
    except ImportError:
        pass


for _mod, _cls in _REGISTRY_SPEC:
    _register(_mod, _cls)


def get_scene_class(query: str | int | None) -> Type[Scene] | None:
    """Look up a Scene class by key, 1-based index, title, or unique partial match."""
    if query is None or not SCENES:
        return None
    if isinstance(query, int):
        idx = 10 if query == 0 else query
        if 1 <= idx <= len(SCENES):
            return SCENES[idx - 1]
        return None
    s = str(query).strip().lower()
    if not s:
        return None
    if s.isascii() and s.isdecimal() and len(s) <= 4:
        idx = int(s)
        if idx == 0:
            idx = 10
        if 1 <= idx <= len(SCENES):
            return SCENES[idx - 1]
        return None
    if s in SCENE_MAP:
        return SCENE_MAP[s]
    for cls in SCENES:
        if cls.key.lower() == s or cls.title.lower() == s:
            return cls
    hits = [cls for cls in SCENES if s in cls.key.lower() or s in cls.title.lower()]
    if len(hits) == 1:
        return hits[0]
    return hits[0] if hits else None


def resolve_scene_index(query: str | int | None, default: int = 0) -> int:
    """Resolve a scene key, 1-based number, or title to an index in SCENES."""
    if not SCENES:
        return 0
    cls = get_scene_class(query)
    if cls is not None:
        try:
            return SCENES.index(cls)
        except ValueError:
            pass
    return default % len(SCENES)


__all__ = ["SCENES", "SCENE_MAP", "Scene", "get_scene_class", "resolve_scene_index"]
