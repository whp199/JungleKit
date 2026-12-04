# SPDX-License-Identifier: AGPL-3.0-or-later
"""Styles and moods: the names the app shows, and the knobs the composer reads.

JungleKit plays one family of music - nostalgic, atmospheric jungle and drum & bass - as an
endless DJ set. A *style* leans the set towards one corner of that family; a *mood* says how hard
it should push (work, cruise, party). Changing either never restarts the music: the track that is
playing is left as it was written, and the next one, written for the new target, is mixed in a few
bars later.

The six style keys are the ones saved in config and state files; ``ALIASES`` maps the titles that differ
from their key, and names from older versions, onto them.
"""
from __future__ import annotations

import math

from dataclasses import dataclass, field

STEM_KEYS = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
DEFAULT_VOLUMES = {"breaks": 0.8, "kick": 0.8, "bass": 0.8, "lead": 0.8, "pad": 0.8, "fx": 0.8, "grit": 0.8}


@dataclass(frozen=True)
class Mood:
    index: int
    key: str
    label: str
    blurb: str
    energy: float          # 0..1 centre of the energy curve
    edits: float           # 0..1 how much the breaks get chopped
    density: float         # 0..1 how many layers play at once
    bpm_offset: float = 0.0


MOODS = (
    Mood(0, "focus", "Focus", "steady and spacious, for working", energy=0.42, edits=0.22, density=0.45, bpm_offset=-2.0),
    Mood(1, "cruise", "Cruise", "rolling and melodic", energy=0.62, edits=0.45, density=0.65),
    Mood(2, "rave", "Rave", "bigger drops, busier breaks, for the party", energy=0.85, edits=0.75, density=0.9, bpm_offset=2.0),
)


@dataclass(frozen=True)
class Style:
    key: str
    title: str
    subtitle: str
    default_bpm: float
    bpm_range: tuple[float, float]
    # composer leanings, all 0..1 unless noted
    brightness: float = 0.5        # dark .. bright sound choices
    jazz: float = 0.5              # extended harmony, Rhodes, walking subs
    amen: float = 0.5              # amen-style break energy and chop grammar
    two_step: float = 0.3          # clean two-step kick/snare skeleton under the break
    reese: float = 0.3             # reese / mid bass against pure sub
    space: float = 0.6             # reverb and delay depth
    nature: float = 0.4            # rain, surf, birds, night beds
    halftime: float = 0.0          # share of the drum sections played in half time (0.5 and up: a half-time style)
    minor: float = 0.75            # minor / modal-minor centres against major and lydian
    volumes: dict = field(default_factory=lambda: dict(DEFAULT_VOLUMES))

    @property
    def variants(self) -> tuple[Mood, ...]:
        return MOODS

    @property
    def variant_labels(self) -> tuple[str, ...]:
        return tuple(m.label for m in MOODS)


STYLES: dict[str, Style] = {s.key: s for s in (
    Style("atmospheric", "Atmospheric", "deep pads, bells and floating breaks", 166.0, (160.0, 170.0),
          brightness=0.45, jazz=0.45, amen=0.35, two_step=0.25, reese=0.15, space=0.85, nature=0.7, minor=0.7),
    Style("liquid", "Liquid", "jazzy keys, warm sub, rolling breaks", 172.0, (168.0, 174.0),
          brightness=0.6, jazz=0.85, amen=0.3, two_step=0.6, reese=0.15, space=0.6, nature=0.3, minor=0.6),
    Style("jungle", "Jungle", "chopped breaks, deep sub pressure, misty pads", 164.0, (158.0, 168.0),
          brightness=0.5, jazz=0.35, amen=0.9, two_step=0.1, reese=0.45, space=0.65, nature=0.45, minor=0.85),
    Style("breakcore", "Drumfunk", "intricate live-sounding edits over sparse harmony", 170.0, (166.0, 174.0),
          brightness=0.45, jazz=0.5, amen=0.75, two_step=0.05, reese=0.3, space=0.55, nature=0.3, minor=0.8),
    Style("phonk", "Halftime", "slow-motion breaks, dub space, deep gliding kick", 160.0, (156.0, 164.0),
          brightness=0.35, jazz=0.4, amen=0.4, two_step=0.2, reese=0.35, space=0.9, nature=0.6, halftime=0.9, minor=0.85),
    Style("drill", "Techstep", "cold two-step, reese bass, city-light pads", 172.0, (168.0, 174.0),
          brightness=0.4, jazz=0.3, amen=0.35, two_step=0.8, reese=0.8, space=0.6, nature=0.25, minor=0.95),
)}

STYLE_ORDER = ("atmospheric", "liquid", "jungle", "breakcore", "phonk", "drill")
ALIASES = {"drumfunk": "breakcore", "halftime": "phonk", "techstep": "drill", "midnight": "drill",
           "dnb": "liquid", "ambient": "atmospheric"}
GENRES = STYLES                  # name used by older callers


TEMPO_HOLD = (120.0, 200.0)       # tempos the listener can hold the set at, BPM


def hold_tempo(bpm) -> float | None:
    """A tempo to hold, inside ``TEMPO_HOLD``; ``None`` (follow the set) for nothing, zero or junk."""
    try:
        b = float(bpm)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(b) or b <= 0.0:
        return None
    return min(TEMPO_HOLD[1], max(TEMPO_HOLD[0], b))


def style_key(name: str) -> str:
    k = str(name or "").strip().lower()
    k = ALIASES.get(k, k)
    return k if k in STYLES else "atmospheric"


def get_style(name: str, variant: int = 0) -> tuple[Style, Mood]:
    """Style and mood for a (possibly unknown) name and any integer variant."""
    try:
        v = int(variant) % len(MOODS)
    except (TypeError, ValueError):
        v = 0
    return STYLES[style_key(name)], MOODS[v]


get_genre = get_style
