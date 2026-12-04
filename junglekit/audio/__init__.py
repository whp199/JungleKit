# SPDX-License-Identifier: AGPL-3.0-or-later
"""JungleKit audio: a virtual studio that plays an endless atmospheric jungle set.

``composer`` writes the music bar by bar, the instrument modules synthesise every sound (drum kit,
breaks, TR-808/909, bass, keys, pads, leads, atmospheres), ``render`` mixes them on seven stems
with convolution reverb and echo, and ``engine`` runs the desk and the player. Nothing here is
imported until it is used, so ``import junglekit.audio`` stays cheap.
"""
from __future__ import annotations

from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AudioClient": ("engine", "AudioClient"),
    "JungleEngine": ("engine", "JungleEngine"),
    "render_wav": ("engine", "render_wav"),
    "render_audio_array": ("engine", "render_audio_array"),
    "GENRES": ("styles", "STYLES"),
    "STYLES": ("styles", "STYLES"),
    "MOODS": ("styles", "MOODS"),
    "get_style": ("styles", "get_style"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        from importlib import import_module

        return getattr(import_module(f".{target[0]}", __name__), target[1])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(_LAZY_EXPORTS)
