# SPDX-License-Identifier: AGPL-3.0-or-later
"""TidalCycles-inspired cyclic rational pattern engine & mini-notation parser.

Implements exact rational time (``fractions.Fraction``), ``Arc``/``Event``/``Pattern``
functor-applicative-monad combinators, a recursive-descent mini-notation parser with
source-span tracking for live HUD highlighting, continuous control signals, and a safe
piped expression evaluator for live coding without ``eval()``.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import Any, Callable, Iterable, Sequence

# ---------------------------------------------------------------------------
# Core rational time & event types
# ---------------------------------------------------------------------------

Time = Fraction

_MAX_DENOM = 1_000_000


def to_time(value: int | float | str | Fraction) -> Time:
    """Coerce an int, float, string, or Fraction into exact rational ``Time``."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a valid Time value")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite time value: {value!r}")
        return Fraction(value).limit_denominator(_MAX_DENOM)
    if isinstance(value, str):
        s_val = value.strip()
        if "/" in s_val:
            return Fraction(s_val)
        return Fraction(float(s_val)).limit_denominator(_MAX_DENOM)
    raise TypeError(f"Cannot convert {type(value).__name__} to Time")


class PatternParseError(ValueError):
    """Raised when mini-notation or live pattern syntax is invalid."""

    def __init__(self, message: str, pos: int | None = None, text: str = "") -> None:
        self.pos = pos
        self.text = text
        full = f"{message} (at col {pos + 1})" if pos is not None else message
        super().__init__(full)


@dataclass(frozen=True, slots=True)
class Span:
    """Half-open character range ``[start, stop)`` inside a mini-notation string."""

    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class Arc:
    """Rational time interval ``[start, stop)`` measured in musical cycles."""

    start: Time
    stop: Time

    def __post_init__(self) -> None:
        if not isinstance(self.start, Fraction):
            object.__setattr__(self, "start", to_time(self.start))
        if not isinstance(self.stop, Fraction):
            object.__setattr__(self, "stop", to_time(self.stop))

    @property
    def duration(self) -> Time:
        return self.stop - self.start

    @property
    def midpoint(self) -> Time:
        return (self.start + self.stop) / 2

    def with_time(self, fn: Callable[[Time], Time]) -> Arc:
        return Arc(fn(self.start), fn(self.stop))

    def intersection(self, other: Arc) -> Arc | None:
        s = self.start if self.start >= other.start else other.start
        e = self.stop if self.stop <= other.stop else other.stop
        if s > e:
            return None
        if s == e and (self.start < self.stop or other.start < other.stop):
            return None
        return Arc(s, e)

    def split_cycles(self) -> list[Arc]:
        """Split this arc at integer cycle boundaries."""
        if self.start >= self.stop:
            return []
        out: list[Arc] = []
        cur = self.start
        while cur < self.stop:
            nxt = Fraction(math.floor(cur) + 1, 1)
            end = nxt if nxt < self.stop else self.stop
            out.append(Arc(cur, end))
            cur = end
        return out


@dataclass(frozen=True, slots=True)
class State:
    """Optional query state container (mirrors Tidal's ``State``)."""

    span: Arc
    controls: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Event:
    """A discrete or continuous event materialized over a queried ``Arc``."""

    whole: Arc | None
    part: Arc
    value: Any
    context: tuple[Span, ...] = ()

    def has_onset(self) -> bool:
        return self.whole is not None and self.whole.start == self.part.start

    def is_analog(self) -> bool:
        return self.whole is None

    @property
    def duration(self) -> Time:
        return self.whole.duration if self.whole is not None else self.part.duration

    def with_value(self, fn: Callable[[Any], Any]) -> Event:
        return Event(self.whole, self.part, fn(self.value), self.context)

    def with_time(self, fn: Callable[[Time], Time]) -> Event:
        w = self.whole.with_time(fn) if self.whole is not None else None
        return Event(w, self.part.with_time(fn), self.value, self.context)


def _merge_context(a: tuple[Span, ...], b: tuple[Span, ...]) -> tuple[Span, ...]:
    if not a:
        return b
    if not b:
        return a
    seen = set(a)
    extra = tuple(sp for sp in b if sp not in seen)
    return a + extra if extra else a


# ---------------------------------------------------------------------------
# Deterministic, PYTHONHASHSEED-independent PRNG over rational time
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def time_to_rand(t: Time, salt: int = 0) -> float:
    """Deterministic uniform float in ``[0.0, 1.0)`` hashed from rational time."""
    if not isinstance(t, Fraction):
        t = to_time(t)
    # Mix numerator, denominator, and salt independently so fractions never collide.
    h = _splitmix64((t.numerator & _MASK64) ^ ((salt * 0x517CC1B727220A95) & _MASK64))
    h = _splitmix64(h ^ (t.denominator & _MASK64))
    # Top 53 bits -> exact double in [0.0, 1.0)
    return (h >> 11) * (1.0 / float(1 << 53))


# ---------------------------------------------------------------------------
# Note & chord musical parsing helpers
# ---------------------------------------------------------------------------

_PITCH_CLASSES: dict[str, int] = {
    "c": 0,
    "d": 2,
    "e": 4,
    "f": 5,
    "g": 7,
    "a": 9,
    "b": 11,
}

_NOTE_RE = re.compile(r"^([a-gA-G])(##|bb|[#bs]|f(?=-?\d|$))?(-?\d+)?$")

_CHORD_INTERVALS: dict[str, tuple[str, tuple[int, ...]]] = {
    "": ("maj", (0, 4, 7)),
    "maj": ("maj", (0, 4, 7)),
    "major": ("maj", (0, 4, 7)),
    "m": ("min", (0, 3, 7)),
    "min": ("min", (0, 3, 7)),
    "minor": ("min", (0, 3, 7)),
    "5": ("5", (0, 7, 12)),
    "pow": ("5", (0, 7, 12)),
    "sus2": ("sus2", (0, 2, 7)),
    "sus4": ("sus4", (0, 5, 7)),
    "dim": ("dim", (0, 3, 6)),
    "dim7": ("dim7", (0, 3, 6, 9)),
    "m7b5": ("m7b5", (0, 3, 6, 10)),
    "halfdim": ("m7b5", (0, 3, 6, 10)),
    "aug": ("aug", (0, 4, 8)),
    "6": ("6", (0, 4, 7, 9)),
    "m6": ("min6", (0, 3, 7, 9)),
    "min6": ("min6", (0, 3, 7, 9)),
    "7": ("dom7", (0, 4, 7, 10)),
    "dom7": ("dom7", (0, 4, 7, 10)),
    "maj7": ("maj7", (0, 4, 7, 11)),
    "M7": ("maj7", (0, 4, 7, 11)),
    "m7": ("min7", (0, 3, 7, 10)),
    "min7": ("min7", (0, 3, 7, 10)),
    "9": ("dom9", (0, 4, 7, 10, 14)),
    "dom9": ("dom9", (0, 4, 7, 10, 14)),
    "maj9": ("maj9", (0, 4, 7, 11, 14)),
    "M9": ("maj9", (0, 4, 7, 11, 14)),
    "m9": ("min9", (0, 3, 7, 10, 14)),
    "min9": ("min9", (0, 3, 7, 10, 14)),
    "7#9": ("7#9", (0, 4, 7, 10, 15)),
    "7b9": ("7b9", (0, 4, 7, 10, 13)),
    "m11": ("min11", (0, 3, 7, 10, 14, 17)),
    "min11": ("min11", (0, 3, 7, 10, 14, 17)),
    "maj7#11": ("maj7#11", (0, 4, 7, 11, 18)),
    "maj11": ("maj11", (0, 4, 7, 11, 14, 18)),
    "add9": ("add9", (0, 4, 7, 14)),
    "madd9": ("madd9", (0, 3, 7, 14)),
    "phryg": ("phryg", (0, 1, 7, 10)),
}

_CHORD_INTERVALS_LOWER: dict[str, tuple[str, tuple[int, ...]]] = {
    k.lower(): v for k, v in _CHORD_INTERVALS.items()
}

_ROOTED_CHORD_RE = re.compile(r"^([A-Ga-g])([#b])?(-?\d)?(.*)$")


def note_to_midi(value: int | float | str) -> float:
    """Convert a note name (``c4`` -> 60, ``f3`` -> 53, ``c#4`` -> 61, ``bb2`` -> 46)
    or numeric string/number into a MIDI note number."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    tok = str(value).strip()
    try:
        return float(tok)
    except ValueError:
        pass
    m = _NOTE_RE.match(tok)
    if not m:
        raise PatternParseError(f"Invalid note token: {value!r}")
    letter = m.group(1).lower()
    acc = m.group(2) or ""
    oct_str = m.group(3)
    octave = int(oct_str) if oct_str is not None else 4
    semi = _PITCH_CLASSES[letter]
    if acc == "#" or acc == "s":
        semi += 1
    elif acc == "##":
        semi += 2
    elif acc == "b" or acc == "f":
        semi -= 1
    elif acc == "bb":
        semi -= 2
    return float((octave + 1) * 12 + semi)


def midi_to_hz(midi: float) -> float:
    """Convert a MIDI note number (A4 = 69 -> 440 Hz) to frequency in Hz."""
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def parse_chord_token(tok: str) -> dict[str, Any]:
    """Parse either a quality-only chord (``'min9'``, ``'maj7'``) or rooted chord
    (``'Fm9'``, ``'DbMaj9'``, ``'C7#9'``) into a ControlMap dictionary."""
    raw = str(tok).strip()
    # Check quality-only first (case-sensitive for M7/M9, then case-insensitive)
    if raw in _CHORD_INTERVALS and raw != "":
        qual, ivs = _CHORD_INTERVALS[raw]
        return {"chord": raw, "chord_quality": qual, "intervals": ivs}
    low = raw.lower()
    if low in _CHORD_INTERVALS_LOWER and low != "":
        qual, ivs = _CHORD_INTERVALS_LOWER[low]
        return {"chord": raw, "chord_quality": qual, "intervals": ivs}

    m = _ROOTED_CHORD_RE.match(raw)
    if m:
        letter = m.group(1).lower()
        acc = m.group(2) or ""
        oct_s = m.group(3)
        q_raw = m.group(4) or ""
        q_lookup = _CHORD_INTERVALS.get(q_raw) or _CHORD_INTERVALS_LOWER.get(q_raw.lower())
        if q_lookup is not None:
            qual, ivs = q_lookup
            octave = int(oct_s) if oct_s is not None else 3
            semi = _PITCH_CLASSES[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
            root_midi = (octave + 1) * 12 + semi
            return {
                "chord": raw,
                "chord_root": root_midi,
                "chord_quality": qual,
                "intervals": ivs,
                "notes": tuple(root_midi + i for i in ivs),
            }
    # Graceful fallback for custom chord labels
    return {"chord": raw, "chord_quality": raw, "intervals": (0, 4, 7)}


def split_sample_token(tok: str) -> tuple[str, int | None]:
    """Split ``'amen:3'`` -> ``('amen', 3)`` or ``'bd'`` -> ``('bd', None)``."""
    if ":" in tok:
        name, idx_s = tok.split(":", 1)
        return name, int(idx_s)
    return tok, None


# ---------------------------------------------------------------------------
# Bjorklund Euclidean rhythm generator
# ---------------------------------------------------------------------------

def bjorklund(pulses: int, steps: int, rotation: int = 0) -> list[bool]:
    """Generate a Bjorklund Euclidean rhythm of ``pulses`` hits across ``steps`` slots."""
    if steps <= 0:
        raise PatternParseError(f"Euclidean steps must be > 0, got {steps}")
    if pulses < 0:
        raise PatternParseError(f"Euclidean pulses must be >= 0, got {pulses}")
    if pulses == 0:
        return [False] * steps
    if pulses >= steps:
        return [True] * steps

    pattern: list[list[bool]] = [[True] for _ in range(pulses)]
    remainder: list[list[bool]] = [[False] for _ in range(steps - pulses)]
    while len(remainder) > 1:
        m = min(len(pattern), len(remainder))
        new_pat = [pattern[i] + remainder[i] for i in range(m)]
        new_rem = pattern[m:] + remainder[m:]
        pattern, remainder = new_pat, new_rem

    seq = [bit for group in (pattern + remainder) for bit in group]
    if rotation:
        r = rotation % steps
        seq = seq[r:] + seq[:r]
    return seq


# ---------------------------------------------------------------------------
# Merging helpers
# ---------------------------------------------------------------------------

def _merge_values(va: Any, vb: Any) -> Any:
    if isinstance(va, dict) and isinstance(vb, dict):
        merged = dict(va)
        merged.update(vb)
        return merged
    return vb


def _apply_n(fn: Callable[[Pattern], Pattern], count: int, pat: Pattern) -> Pattern:
    cur = pat
    for _ in range(count):
        cur = fn(cur)
    return cur


def _is_truthy_mask(val: Any) -> bool:
    if isinstance(val, dict):
        if "s" in val:
            val = val["s"]
        elif "n" in val:
            val = val["n"]
        else:
            return bool(val)
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, Fraction)):
        return val != 0
    s_val = str(val).strip().lower()
    if s_val in ("", "~", "0", "0.0", "f", "false", "no", "off"):
        return False
    try:
        return float(s_val) != 0.0
    except ValueError:
        return True


# ---------------------------------------------------------------------------
# Pattern core class
# ---------------------------------------------------------------------------

class Pattern:
    """Functional reactive pattern over cyclic rational time: ``Arc -> list[Event]``."""

    __slots__ = ("_query",)

    def __init__(self, query_fn: Callable[[Arc], list[Event]]) -> None:
        self._query = query_fn

    def query(self, arc: Arc | State) -> list[Event]:
        if isinstance(arc, State):
            arc = arc.span
        elif not isinstance(arc, Arc):
            raise TypeError(f"Pattern.query expects Arc or State, got {type(arc).__name__}")
        return self._query(arc)

    def query_arc(self, start: int | float | str | Fraction, stop: int | float | str | Fraction) -> list[Event]:
        return self._query(Arc(to_time(start), to_time(stop)))

    def onsets(self, arc: Arc | State) -> list[Event]:
        return [ev for ev in self.query(arc) if ev.has_onset()]

    def query_onsets(self, start: int | float | str | Fraction, stop: int | float | str | Fraction) -> list[Event]:
        return [ev for ev in self.query_arc(start, stop) if ev.has_onset()]

    def first_cycle(self) -> list[Event]:
        return self.query_arc(0, 1)

    # --- Functor / value helpers ---

    def fmap(self, fn: Callable[[Any], Any]) -> Pattern:
        q = self._query
        return Pattern(lambda arc: [ev.with_value(fn) for ev in q(arc)])

    def filter_events(self, pred: Callable[[Event], bool]) -> Pattern:
        q = self._query
        return Pattern(lambda arc: [ev for ev in q(arc) if pred(ev)])

    def range(self, lo: float, hi: float) -> Pattern:
        """Map a normalized ``[0, 1]`` signal linearly into ``[lo, hi]``."""
        span = float(hi) - float(lo)
        base = float(lo)
        return self.fmap(lambda v: base + float(v) * span)

    def rangex(self, lo: float, hi: float) -> Pattern:
        """Map a normalized ``[0, 1]`` signal exponentially into ``[lo, hi]``."""
        lo_f = max(1e-6, float(lo))
        ratio = max(1e-6, float(hi)) / lo_f
        return self.fmap(lambda v: lo_f * (ratio ** float(v)))

    def set_param(self, key: str, value: Any) -> Pattern:
        return self.fmap(lambda d: {**d, key: value} if isinstance(d, dict) else {key: value})

    def mul_param(self, key: str, factor: float, default: float = 1.0) -> Pattern:
        f = float(factor)

        def _mul(d: Any) -> dict[str, Any]:
            if isinstance(d, dict):
                out = dict(d)
                out[key] = float(out.get(key, default)) * f
                return out
            return {key: default * f}

        return self.fmap(_mul)

    def add_param(self, key: str, delta: float, default: float = 0.0) -> Pattern:
        dl = float(delta)

        def _add(d: Any) -> dict[str, Any]:
            if isinstance(d, dict):
                out = dict(d)
                out[key] = float(out.get(key, default)) + dl
                return out
            return {key: default + dl}

        return self.fmap(_add)

    # --- Structure-preserving merge & stack operators ---

    def merge_left(self, other: Pattern, combine: Callable[[Any, Any], Any] = _merge_values) -> Pattern:
        """Tidal ``#`` / ``|<``: take temporal structure from ``self`` (left)."""
        qa = self._query
        qb = _ensure_pattern(other)._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for ea in qa(arc):
                b_evs = qb(ea.part)
                for eb in b_evs:
                    part = ea.part.intersection(eb.part)
                    if part is None:
                        continue
                    val_b = eb.value
                    # Block-size invariance for continuous right-hand signals
                    if eb.whole is None and ea.whole is not None and ea.part.start != ea.whole.start:
                        ref = qb(ea.whole)
                        if ref:
                            val_b = ref[0].value
                    out.append(
                        Event(
                            whole=ea.whole,
                            part=part,
                            value=combine(ea.value, val_b),
                            context=_merge_context(ea.context, eb.context),
                        )
                    )
            return out

        return Pattern(_q)

    def merge_right(self, other: Pattern, combine: Callable[[Any, Any], Any] = _merge_values) -> Pattern:
        """Tidal ``>|``: take temporal structure from ``other`` (right)."""
        qa = self._query
        qb = _ensure_pattern(other)._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for eb in qb(arc):
                a_evs = qa(eb.part)
                for ea in a_evs:
                    part = ea.part.intersection(eb.part)
                    if part is None:
                        continue
                    val_a = ea.value
                    if ea.whole is None and eb.whole is not None and eb.part.start != eb.whole.start:
                        ref = qa(eb.whole)
                        if ref:
                            val_a = ref[0].value
                    out.append(
                        Event(
                            whole=eb.whole,
                            part=part,
                            value=combine(val_a, eb.value),
                            context=_merge_context(ea.context, eb.context),
                        )
                    )
            return out

        return Pattern(_q)

    def merge_both(self, other: Pattern, combine: Callable[[Any, Any], Any] = _merge_values) -> Pattern:
        """Tidal ``<*>`` / ``|+|``: intersect both temporal structures."""
        qa = self._query
        qb = _ensure_pattern(other)._query

        def _q(arc: Arc) -> list[Event]:
            a_evs = qa(arc)
            if not a_evs:
                return []
            b_evs = qb(arc)
            if not b_evs:
                return []
            out: list[Event] = []
            for ea in a_evs:
                for eb in b_evs:
                    part = ea.part.intersection(eb.part)
                    if part is None:
                        continue
                    if ea.whole is None and eb.whole is None:
                        whole = None
                    elif ea.whole is None:
                        whole = eb.whole
                    elif eb.whole is None:
                        whole = ea.whole
                    else:
                        whole = ea.whole.intersection(eb.whole)
                        if whole is None:
                            continue
                    out.append(
                        Event(
                            whole=whole,
                            part=part,
                            value=combine(ea.value, eb.value),
                            context=_merge_context(ea.context, eb.context),
                        )
                    )
            return out

        return Pattern(_q)

    def __rshift__(self, other: Pattern) -> Pattern:
        return self.merge_left(other)

    def __lshift__(self, other: Pattern) -> Pattern:
        return self.merge_right(other)

    def __and__(self, other: Pattern) -> Pattern:
        return self.merge_both(other)

    def __or__(self, other: Pattern) -> Pattern:
        return stack(self, other)

    # Numeric arithmetic convenience for continuous / numeric patterns
    def __add__(self, other: Pattern | int | float) -> Pattern:
        if isinstance(other, Pattern):
            return self.merge_left(other, lambda a, b: float(a) + float(b))
        v = float(other)
        return self.fmap(lambda a: float(a) + v)

    def __radd__(self, other: int | float) -> Pattern:
        return self.__add__(other)

    def __sub__(self, other: Pattern | int | float) -> Pattern:
        if isinstance(other, Pattern):
            return self.merge_left(other, lambda a, b: float(a) - float(b))
        v = float(other)
        return self.fmap(lambda a: float(a) - v)

    def __mul__(self, other: Pattern | int | float) -> Pattern:
        if isinstance(other, Pattern):
            return self.merge_left(other, lambda a, b: float(a) * float(b))
        v = float(other)
        return self.fmap(lambda a: float(a) * v)

    def __rmul__(self, other: int | float) -> Pattern:
        return self.__mul__(other)

    def __truediv__(self, other: Pattern | int | float) -> Pattern:
        if isinstance(other, Pattern):
            return self.merge_left(other, lambda a, b: float(a) / float(b))
        v = float(other)
        return self.fmap(lambda a: float(a) / v)

    # --- Time transformations ---

    def fast(self, factor: int | float | Fraction | Pattern) -> Pattern:
        if isinstance(factor, Pattern):
            return _pattern_fast(self, factor)
        f = to_time(factor)
        if f == 0:
            return silence
        if f < 0:
            return self.rev().fast(-f)
        q = self._query
        inv = Fraction(1, 1) / f

        def _q(arc: Arc) -> list[Event]:
            scaled = Arc(arc.start * f, arc.stop * f)
            return [ev.with_time(lambda t: t * inv) for ev in q(scaled)]

        return Pattern(_q)

    def slow(self, factor: int | float | Fraction | Pattern) -> Pattern:
        if isinstance(factor, Pattern):
            return _pattern_fast(self, factor.fmap(lambda v: Fraction(1, 1) / to_time(v)))
        f = to_time(factor)
        if f == 0:
            return silence
        return self.fast(Fraction(1, 1) / f)

    def rot_l(self, offset: int | float | Fraction) -> Pattern:
        """Shift pattern earlier by ``offset`` cycles (Tidal ``<~``)."""
        dt = to_time(offset)
        if dt == 0:
            return self
        q = self._query

        def _q(arc: Arc) -> list[Event]:
            shifted = Arc(arc.start + dt, arc.stop + dt)
            return [ev.with_time(lambda t: t - dt) for ev in q(shifted)]

        return Pattern(_q)

    def rot_r(self, offset: int | float | Fraction) -> Pattern:
        """Shift pattern later by ``offset`` cycles (Tidal ``~>``)."""
        return self.rot_l(-to_time(offset))

    def rev(self) -> Pattern:
        """Reverse event time within every integer cycle."""
        q = self._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = Fraction(math.floor(sub.start), 1)
                two_c_1 = c * 2 + 1
                rev_sub = Arc(two_c_1 - sub.stop, two_c_1 - sub.start)
                evs = q(rev_sub)
                rev_evs: list[Event] = []
                for ev in evs:
                    w = Arc(two_c_1 - ev.whole.stop, two_c_1 - ev.whole.start) if ev.whole is not None else None
                    p = Arc(two_c_1 - ev.part.stop, two_c_1 - ev.part.start)
                    rev_evs.append(Event(w, p, ev.value, ev.context))
                rev_evs.sort(key=lambda e: e.part.start)
                out.extend(rev_evs)
            return out

        return Pattern(_q)

    def zoom(self, start: int | float | Fraction, stop: int | float | Fraction) -> Pattern:
        """Zoom into fractional sub-window ``[start, stop)`` of each cycle."""
        s_t = to_time(start)
        e_t = to_time(stop)
        span = e_t - s_t
        if span <= 0:
            return silence
        inv_span = Fraction(1, 1) / span
        q = self._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = Fraction(math.floor(sub.start), 1)
                q_start = c + s_t + (sub.start - c) * span
                q_stop = c + s_t + (sub.stop - c) * span
                for ev in q(Arc(q_start, q_stop)):
                    def _map(t: Time, _c: Time = c) -> Time:
                        return _c + (t - (_c + s_t)) * inv_span

                    out.append(ev.with_time(_map))
            return out

        return Pattern(_q)

    # --- Breakbeat & electronic combinators ---

    def chop(self, count: int) -> Pattern:
        """Split each event into ``count`` sequential ``begin..end`` slices inside its slot."""
        n_slices = int(count)
        if n_slices <= 0:
            return silence
        q = self._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for ev in q(arc):
                base_arc = ev.whole if ev.whole is not None else ev.part
                dur = base_arc.duration
                if dur <= 0:
                    continue
                step = dur / n_slices
                orig = ev.value if isinstance(ev.value, dict) else {"s": ev.value}
                ob = float(orig.get("begin", 0.0))
                oe = float(orig.get("end", 1.0))
                b_span = oe - ob
                for i in range(n_slices):
                    w = Arc(base_arc.start + step * i, base_arc.start + step * (i + 1))
                    p = w.intersection(ev.part)
                    if p is None:
                        continue
                    val = dict(orig)
                    val["begin"] = ob + b_span * (i / n_slices)
                    val["end"] = ob + b_span * ((i + 1) / n_slices)
                    val["slice"] = i
                    val["slices"] = n_slices
                    out.append(Event(w, p, val, ev.context))
            return out

        return Pattern(_q)

    def striate(self, count: int) -> Pattern:
        """Granular interleaved slicing: plays slice ``i`` of every step before slice ``i+1``."""
        n_slices = int(count)
        if n_slices <= 0:
            return silence

        layers: list[Pattern] = []
        for i in range(n_slices):
            frac_b = i / n_slices
            frac_e = (i + 1) / n_slices

            def _make_mapper(fb: float = frac_b, fe: float = frac_e, idx: int = i) -> Callable[[Any], dict[str, Any]]:
                def _m(v: Any) -> dict[str, Any]:
                    orig = v if isinstance(v, dict) else {"s": v}
                    ob = float(orig.get("begin", 0.0))
                    oe = float(orig.get("end", 1.0))
                    span = oe - ob
                    out = dict(orig)
                    out["begin"] = ob + span * fb
                    out["end"] = ob + span * fe
                    out["slice"] = idx
                    out["slices"] = n_slices
                    return out

                return _m

            layers.append(self.fmap(_make_mapper()))
        return fastcat(*layers)

    def slice(self, count: int, idx_pat: str | int | Pattern) -> Pattern:
        """Divide sample into ``count`` slices and trigger them via ``idx_pat``."""
        n_slices = int(count)
        if n_slices <= 0:
            return silence
        ipat = _as_value_pattern(idx_pat)

        def _to_slice(v: Any) -> dict[str, Any]:
            if isinstance(v, dict):
                raw = v.get("n", v.get("slice", 0))
            else:
                raw = v
            k = int(float(raw)) % n_slices
            return {
                "begin": k / n_slices,
                "end": (k + 1) / n_slices,
                "slice": k,
                "slices": n_slices,
            }

        return self.merge_right(ipat.fmap(_to_slice))

    def splice(self, count: int, idx_pat: str | int | Pattern) -> Pattern:
        """Like ``slice``, auto-scaling ``speed`` so each slice fits its slot duration."""
        n_slices = int(count)
        if n_slices <= 0:
            return silence
        sliced = self.slice(n_slices, idx_pat)
        q = sliced._query
        nat_dur = Fraction(1, n_slices)

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for ev in q(arc):
                dur = ev.whole.duration if ev.whole is not None else ev.part.duration
                if dur <= 0:
                    continue
                val = dict(ev.value) if isinstance(ev.value, dict) else {"s": ev.value}
                base_speed = float(val.get("speed", 1.0))
                scale = float(nat_dur / dur)
                val["speed"] = base_speed * scale
                val["unit"] = "c"
                out.append(Event(ev.whole, ev.part, val, ev.context))
            return out

        return Pattern(_q)

    def loop_at(self, cycles: int | float | Fraction) -> Pattern:
        """Stretch a break/sample cleanly across ``cycles`` cycles."""
        c = to_time(cycles)
        if c <= 0:
            return silence
        spd_scale = 1.0 / float(c)
        return self.slow(c).mul_param("speed", spd_scale).set_param("unit", "c")

    def hurry(self, factor: int | float | Fraction) -> Pattern:
        """Speed up both pattern time and sample playback ``speed`` by ``factor``."""
        f = to_time(factor)
        if f == 0:
            return silence
        return self.fast(f).mul_param("speed", float(f))

    def stut_with(self, count: int, dt: int | float | Fraction, fn: Callable[[Pattern], Pattern]) -> Pattern:
        """Stack ``count`` copies shifted by ``i * dt`` with ``fn`` iterated ``i`` times."""
        n_echoes = int(count)
        if n_echoes <= 0:
            return silence
        step = to_time(dt)
        layers = [_apply_n(fn, i, self).rot_r(step * i) for i in range(n_echoes)]
        return stack(*layers)

    def stut(self, count: int, gain_decay: float, dt: int | float | Fraction) -> Pattern:
        """Stack ``count`` echoes spaced by ``dt`` cycles with gain decaying by ``gain_decay``."""
        dec = float(gain_decay)
        return self.stut_with(count, dt, lambda p: p.mul_param("gain", dec, default=1.0))

    def jux(self, fn: Callable[[Pattern], Pattern], width: float = 1.0) -> Pattern:
        """Stereo split: original panned left, ``fn(self)`` panned right."""
        w = max(0.0, min(1.0, float(width)))
        left_pan = 0.5 - 0.5 * w
        right_pan = 0.5 + 0.5 * w
        return stack(self.set_param("pan", left_pan), fn(self).set_param("pan", right_pan))

    def every(self, n_cycles: int, fn: Callable[[Pattern], Pattern]) -> Pattern:
        """Apply ``fn`` on every ``n_cycles``-th cycle (``cycle % n == 0``)."""
        nc = int(n_cycles)
        if nc <= 0:
            return self
        transformed = fn(self)
        q_orig = self._query
        q_fn = transformed._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = math.floor(sub.start)
                out.extend(q_fn(sub) if (c % nc == 0) else q_orig(sub))
            return out

        return Pattern(_q)

    def sometimes_by(self, prob: float, fn: Callable[[Pattern], Pattern], *, salt: int = 17) -> Pattern:
        """Deterministically apply ``fn`` with probability ``prob`` per cycle."""
        p = float(prob)
        if p <= 0.0:
            return self
        if p >= 1.0:
            return fn(self)
        transformed = fn(self)
        q_orig = self._query
        q_fn = transformed._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = Fraction(math.floor(sub.start), 1)
                out.extend(q_fn(sub) if time_to_rand(c, salt) < p else q_orig(sub))
            return out

        return Pattern(_q)

    def sometimes(self, fn: Callable[[Pattern], Pattern]) -> Pattern:
        return self.sometimes_by(0.5, fn)

    def degrade(self, prob: float = 0.5, *, salt: int = 31) -> Pattern:
        """Deterministically drop events with probability ``prob``."""
        p = float(prob)
        if p <= 0.0:
            return self
        if p >= 1.0:
            return silence
        q = self._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for ev in q(arc):
                key_t = ev.whole.start if ev.whole is not None else ev.part.start
                if time_to_rand(key_t, salt) >= p:
                    out.append(ev)
            return out

        return Pattern(_q)

    degrade_by = degrade

    def iter(self, n_steps: int) -> Pattern:
        """Rotate pattern left by ``i / n_steps`` on cycle ``i``."""
        ns = int(n_steps)
        if ns <= 1:
            return self
        rotated = [self.rot_l(Fraction(i, ns)) for i in range(ns)]

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = math.floor(sub.start)
                out.extend(rotated[c % ns].query(sub))
            return out

        return Pattern(_q)

    def linger(self, frac: int | float | Fraction) -> Pattern:
        """Loop the first ``frac`` portion of each cycle (negative loops the tail)."""
        f = to_time(frac)
        if f == 0:
            return silence
        if f > 0:
            f_clamped = f if f <= 1 else Fraction(1, 1)
            return self.zoom(Fraction(0, 1), f_clamped).fast(Fraction(1, 1) / f_clamped)
        af = -f
        af_clamped = af if af <= 1 else Fraction(1, 1)
        return self.zoom(Fraction(1, 1) - af_clamped, Fraction(1, 1)).fast(Fraction(1, 1) / af_clamped)

    def chunk(self, n_chunks: int, fn: Callable[[Pattern], Pattern]) -> Pattern:
        """Divide each cycle into ``n_chunks`` and apply ``fn`` to chunk ``cycle % n``."""
        nc = int(n_chunks)
        if nc <= 1:
            return fn(self)
        transformed = fn(self)
        q_orig = self._query
        q_fn = transformed._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for sub in arc.split_cycles():
                c = Fraction(math.floor(sub.start), 1)
                k = math.floor(sub.start) % nc
                chk_s = c + Fraction(k, nc)
                chk_e = c + Fraction(k + 1, nc)
                for ev in q_fn(sub):
                    t_ref = ev.whole.start if ev.whole is not None else ev.part.start
                    if chk_s <= t_ref < chk_e:
                        out.append(ev)
                for ev in q_orig(sub):
                    t_ref = ev.whole.start if ev.whole is not None else ev.part.start
                    if not (chk_s <= t_ref < chk_e):
                        out.append(ev)
            out.sort(key=lambda e: e.part.start)
            return out

        return Pattern(_q)

    def off(self, dt: int | float | Fraction, fn: Callable[[Pattern], Pattern]) -> Pattern:
        """Overlay ``self`` with ``fn(self)`` delayed by ``dt`` cycles."""
        return stack(self, fn(self).rot_r(to_time(dt)))

    def euclid(self, pulses: int, steps: int, rotation: int = 0) -> Pattern:
        """Distribute ``self`` across a Bjorklund Euclidean rhythm ``(pulses, steps, rotation)``."""
        bits = bjorklund(pulses, steps, rotation)
        return fastcat(*[self if bit else silence for bit in bits])

    def mask(self, mask_pat: str | Pattern) -> Pattern:
        """Keep only events that overlap truthy spans of ``mask_pat``."""
        mp = _as_value_pattern(mask_pat)
        qa = self._query
        qm = mp._query

        def _q(arc: Arc) -> list[Event]:
            out: list[Event] = []
            for ev in qa(arc):
                for mev in qm(ev.part):
                    if not _is_truthy_mask(mev.value):
                        continue
                    part = ev.part.intersection(mev.part)
                    if part is not None:
                        out.append(Event(ev.whole, part, ev.value, ev.context))
            return out

        return Pattern(_q)


# ---------------------------------------------------------------------------
# Internal helpers & fundamental pattern constructors
# ---------------------------------------------------------------------------

def _ensure_pattern(obj: Any) -> Pattern:
    if isinstance(obj, Pattern):
        return obj
    return pure(obj)


def _as_value_pattern(obj: Any) -> Pattern:
    if isinstance(obj, Pattern):
        return obj
    if isinstance(obj, str):
        return parse_mini(obj)
    return pure(obj)


def _pattern_fast(pat: Pattern, factor_pat: Pattern) -> Pattern:
    qf = factor_pat._query

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for fev in qf(arc):
            f_val = fev.value
            if isinstance(f_val, dict):
                f_val = next(iter(f_val.values()), 1)
            scaled = pat.fast(to_time(f_val))
            for ev in scaled.query(fev.part):
                out.append(ev)
        return out

    return Pattern(_q)


def _flatten_pats(pats: Sequence[Any]) -> list[Pattern]:
    if len(pats) == 1 and isinstance(pats[0], (list, tuple)):
        pats = pats[0]
    return [_ensure_pattern(p) for p in pats]


silence: Pattern = Pattern(lambda arc: [])


def pure(value: Any, *, context: tuple[Span, ...] = ()) -> Pattern:
    """Emit ``value`` once per cycle."""
    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for sub in arc.split_cycles():
            c = Fraction(math.floor(sub.start), 1)
            out.append(Event(Arc(c, c + 1), sub, value, context))
        return out

    return Pattern(_q)


def stack(*pats: Pattern | Sequence[Pattern]) -> Pattern:
    """Superimpose multiple patterns concurrently."""
    plist = _flatten_pats(pats)
    if not plist:
        return silence
    if len(plist) == 1:
        return plist[0]
    qs = [p._query for p in plist]

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for q in qs:
            out.extend(q(arc))
        return out

    return Pattern(_q)


def _fastcat_weighted(items: list[tuple[Pattern, Time]]) -> Pattern:
    if not items:
        return silence
    if len(items) == 1:
        return items[0][0]
    total_w = sum((w for _, w in items), Fraction(0, 1))
    if total_w <= 0:
        return silence

    slots: list[tuple[Time, Time, Time, Callable[[Arc], list[Event]]]] = []
    pos = Fraction(0, 1)
    for pat, w in items:
        s_frac = pos / total_w
        e_frac = (pos + w) / total_w
        slots.append((s_frac, e_frac, e_frac - s_frac, pat._query))
        pos += w

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for sub in arc.split_cycles():
            c = Fraction(math.floor(sub.start), 1)
            for s_frac, e_frac, dur_frac, q_child in slots:
                slot_arc = Arc(c + s_frac, c + e_frac)
                ov = sub.intersection(slot_arc)
                if ov is None:
                    continue
                inv = Fraction(1, 1) / dur_frac
                q_start = c + (ov.start - (c + s_frac)) * inv
                q_stop = c + (ov.stop - (c + s_frac)) * inv
                for ev in q_child(Arc(q_start, q_stop)):
                    def _map(t: Time, _c: Time = c, _sf: Time = s_frac, _df: Time = dur_frac) -> Time:
                        return _c + _sf + (t - _c) * _df

                    out.append(ev.with_time(_map))
        return out

    return Pattern(_q)


def fastcat(*pats: Pattern | Sequence[Pattern]) -> Pattern:
    """Pack all patterns sequentially inside a single cycle."""
    plist = _flatten_pats(pats)
    return _fastcat_weighted([(p, Fraction(1, 1)) for p in plist])


def slowcat(*pats: Pattern | Sequence[Pattern]) -> Pattern:
    """Concatenate patterns sequentially, playing one pattern per cycle."""
    plist = _flatten_pats(pats)
    if not plist:
        return silence
    if len(plist) == 1:
        return plist[0]
    n_pats = len(plist)
    qs = [p._query for p in plist]

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for sub in arc.split_cycles():
            c = math.floor(sub.start)
            idx = c % n_pats
            inner_c = c // n_pats
            shift = Fraction(c - inner_c, 1)
            q_arc = Arc(sub.start - shift, sub.stop - shift)
            for ev in qs[idx](q_arc):
                out.append(ev.with_time(lambda t, _sh=shift: t + _sh))
        return out

    return Pattern(_q)


def _slowcat_weighted(items: list[tuple[Pattern, Time]]) -> Pattern:
    """Weighted slowcat: each item spans ``weight`` cycles before repeating mod total weight."""
    if not items:
        return silence
    if len(items) == 1 and items[0][1] == 1:
        return items[0][0]
    if all(w == 1 for _, w in items):
        return slowcat(*[p for p, _ in items])

    total_w = sum((w for _, w in items), Fraction(0, 1))
    if total_w <= 0:
        return silence
    # Build cycle-period segments over [0, total_w)
    segs: list[tuple[Time, Time, Time, Callable[[Arc], list[Event]]]] = []
    pos = Fraction(0, 1)
    for pat, w in items:
        segs.append((pos, pos + w, w, pat._query))
        pos += w

    def _q(arc: Arc) -> list[Event]:
        if arc.start >= arc.stop:
            return []
        out: list[Event] = []
        k_start = math.floor(arc.start / total_w)
        k_end = math.floor((arc.stop - Fraction(1, 10_000_000)) / total_w)
        for k in range(k_start, k_end + 1):
            base = total_w * k
            for s_off, e_off, w, q_child in segs:
                seg_arc = Arc(base + s_off, base + e_off)
                ov = arc.intersection(seg_arc)
                if ov is None:
                    continue
                inv_w = Fraction(1, 1) / w
                q_s = Fraction(k, 1) + (ov.start - seg_arc.start) * inv_w
                q_e = Fraction(k, 1) + (ov.stop - seg_arc.start) * inv_w
                for ev in q_child(Arc(q_s, q_e)):
                    def _map(t: Time, _k: int = k, _sa: Time = seg_arc.start, _w: Time = w) -> Time:
                        return _sa + (t - _k) * _w

                    out.append(ev.with_time(_map))
        return out

    return Pattern(_q)


# In TidalCycles, ``cat`` is an alias for ``slowcat``.
cat = slowcat


def _choose(pats: list[Pattern], salt: int = 0) -> Pattern:
    if not pats:
        return silence
    if len(pats) == 1:
        return pats[0]
    n_opts = len(pats)
    qs = [p._query for p in pats]

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for sub in arc.split_cycles():
            c = Fraction(math.floor(sub.start), 1)
            idx = int(time_to_rand(c, salt) * n_opts) % n_opts
            out.extend(qs[idx](sub))
        return out

    return Pattern(_q)


def squeeze_join(pat_of_pats: Pattern) -> Pattern:
    """Monadic join that compresses each inner pattern into its outer event's ``whole`` slot."""
    q_outer = pat_of_pats._query

    def _q(arc: Arc) -> list[Event]:
        out: list[Event] = []
        for outer_ev in q_outer(arc):
            inner_pat = outer_ev.value
            if not isinstance(inner_pat, Pattern):
                continue
            w = outer_ev.whole if outer_ev.whole is not None else outer_ev.part
            dur = w.duration
            if dur <= 0:
                continue
            c = Fraction(math.floor(w.start), 1)
            inv = Fraction(1, 1) / dur
            q_s = c + (outer_ev.part.start - w.start) * inv
            q_e = c + (outer_ev.part.stop - w.start) * inv
            for iev in inner_pat.query(Arc(q_s, q_e)):
                def _map(t: Time, _c: Time = c, _ws: Time = w.start, _d: Time = dur) -> Time:
                    return _ws + (t - _c) * _d

                mapped = iev.with_time(_map)
                out.append(
                    Event(
                        mapped.whole,
                        mapped.part,
                        mapped.value,
                        _merge_context(outer_ev.context, mapped.context),
                    )
                )
        return out

    return Pattern(_q)


# ---------------------------------------------------------------------------
# Continuous signals (whole = None)
# ---------------------------------------------------------------------------

def _signal(fn: Callable[[Time], float]) -> Pattern:
    def _q(arc: Arc) -> list[Event]:
        if arc.start > arc.stop:
            return []
        return [Event(None, arc, fn(arc.start))]

    return Pattern(_q)


def _perlin_1d(t: Time) -> float:
    x = float(t)
    i0 = math.floor(x)
    f = x - i0
    # Quintic smoothstep fade for C2 continuity
    u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    v0 = time_to_rand(Fraction(i0, 1), salt=991)
    v1 = time_to_rand(Fraction(i0 + 1, 1), salt=991)
    return v0 + (v1 - v0) * u


sine: Pattern = _signal(lambda t: 0.5 + 0.5 * math.sin(2.0 * math.pi * float(t)))
saw: Pattern = _signal(lambda t: float(t - math.floor(t)))
tri: Pattern = _signal(lambda t: 1.0 - abs(2.0 * float(t - math.floor(t)) - 1.0))
square: Pattern = _signal(lambda t: 1.0 if float(t - math.floor(t)) < 0.5 else 0.0)
rand: Pattern = _signal(lambda t: time_to_rand(t, salt=503))
perlin: Pattern = _signal(_perlin_1d)


# ---------------------------------------------------------------------------
# Mini-notation recursive-descent parser (with Span tracking)
# ---------------------------------------------------------------------------

_DELIMS = set(" \t\r\n[]<>{}(),|*/!@?%")
_MAX_MINI_LEN = 4096
_MAX_MINI_DEPTH = 32
_MAX_FAST_FACTOR = 256
_MAX_REPEAT_COUNT = 256
_MAX_EUCLID_STEPS = 256
_MAX_LIVE_SLICE = 128


@dataclass(slots=True)
class _SeqItem:
    pat: Pattern
    weight: Time = Fraction(1, 1)
    repeat: int = 1


class _MiniParser:
    __slots__ = ("text", "n", "pos", "depth")

    def __init__(self, text: str) -> None:
        if len(text) > _MAX_MINI_LEN:
            raise PatternParseError(f"Pattern exceeds max length ({_MAX_MINI_LEN})", 0, text[:64])
        self.text = text
        self.n = len(text)
        self.pos = 0
        self.depth = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos] in " \t\r\n":
            self.pos += 1

    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < self.n else ""

    def parse(self) -> Pattern:
        self._skip_ws()
        if self.pos >= self.n:
            return silence
        pat = self._parse_stack(stop_chars=frozenset())
        self._skip_ws()
        if self.pos < self.n:
            ch = self.text[self.pos]
            raise PatternParseError(f"Unexpected character {ch!r}", self.pos, self.text)
        return pat

    def _parse_stack(self, stop_chars: frozenset[str]) -> Pattern:
        layers: list[Pattern] = []
        while True:
            items = self._parse_seq_items(stop_chars | frozenset({","}))
            layers.append(self._items_to_fastcat(items))
            self._skip_ws()
            if self._peek() == ",":
                self.pos += 1
                self._skip_ws()
                continue
            break
        return stack(*layers)

    def _items_to_fastcat(self, items: list[_SeqItem]) -> Pattern:
        expanded: list[tuple[Pattern, Time]] = []
        for it in items:
            for _ in range(it.repeat):
                expanded.append((it.pat, it.weight))
        return _fastcat_weighted(expanded)

    def _items_to_slowcat(self, items: list[_SeqItem]) -> Pattern:
        expanded: list[tuple[Pattern, Time]] = []
        for it in items:
            for _ in range(it.repeat):
                expanded.append((it.pat, it.weight))
        return _slowcat_weighted(expanded)

    def _parse_seq_items(self, stop_chars: frozenset[str]) -> list[_SeqItem]:
        items: list[_SeqItem] = []
        while True:
            self._skip_ws()
            ch = self._peek()
            if not ch or ch in stop_chars:
                break
            if ch in ("]", ">", "}", ")"):
                raise PatternParseError(f"Unmatched closing {ch!r}", self.pos, self.text)
            items.append(self._parse_choice_item())
        return items

    def _parse_choice_item(self) -> _SeqItem:
        first = self._parse_modified_primary()
        if self._peek() != "|":
            return first
        choices: list[Pattern] = [first.pat]
        choice_start = self.pos
        while self._peek() == "|":
            self.pos += 1
            if self.pos >= self.n or self._peek() in " \t\r\n[]<>{}(),|":
                raise PatternParseError("Expected pattern after '|'", self.pos, self.text)
            nxt = self._parse_modified_primary()
            choices.append(nxt.pat)
        chosen = _choose(choices, salt=choice_start * 131 + len(choices))
        item = _SeqItem(chosen, weight=first.weight, repeat=first.repeat)
        # Allow modifiers after a choice chain if any remain (e.g. a|b*2 -> already bound to b, or trailing)
        self._apply_postfix_modifiers(item)
        return item

    def _parse_modified_primary(self) -> _SeqItem:
        pat = self._parse_primary()
        item = _SeqItem(pat)
        self._apply_postfix_modifiers(item)
        return item

    def _parse_primary(self) -> Pattern:
        ch = self._peek()
        if ch in ("[", "<", "{"):
            if self.depth >= _MAX_MINI_DEPTH:
                raise PatternParseError(f"Nesting exceeds max depth ({_MAX_MINI_DEPTH})", self.pos, self.text)
            self.depth += 1
            try:
                if ch == "[":
                    start_pos = self.pos
                    self.pos += 1
                    pat = self._parse_stack(frozenset({"]"}))
                    self._skip_ws()
                    if self._peek() != "]":
                        raise PatternParseError("Unclosed '['", start_pos, self.text)
                    self.pos += 1
                    return pat
                if ch == "<":
                    start_pos = self.pos
                    self.pos += 1
                    branches: list[Pattern] = []
                    while True:
                        items = self._parse_seq_items(frozenset({">", ","}))
                        branches.append(self._items_to_slowcat(items))
                        self._skip_ws()
                        if self._peek() == ",":
                            self.pos += 1
                            continue
                        break
                    if self._peek() != ">":
                        raise PatternParseError("Unclosed '<'", start_pos, self.text)
                    self.pos += 1
                    return stack(*branches)
                return self._parse_polymeter()
            finally:
                self.depth -= 1
        if ch == "~":
            self.pos += 1
            return silence
        if ch in ("*", "/", "!", "@", "?", "%", "|", "("):
            raise PatternParseError(f"Unexpected operator {ch!r}", self.pos, self.text)
        return self._parse_atom()

    def _parse_polymeter(self) -> Pattern:
        start_pos = self.pos
        self.pos += 1  # consume '{'
        branches: list[list[_SeqItem]] = []
        while True:
            items = self._parse_seq_items(frozenset({"}", ","}))
            branches.append(items)
            self._skip_ws()
            if self._peek() == ",":
                self.pos += 1
                continue
            break
        if self._peek() != "}":
            raise PatternParseError("Unclosed '{'", start_pos, self.text)
        self.pos += 1  # consume '}'

        steps_per_cycle: Time | None = None
        if self._peek() == "%":
            op_pos = self.pos
            self.pos += 1
            steps_per_cycle = self._parse_positive_rational(op_pos, "polymeter '%'")
            if steps_per_cycle > _MAX_FAST_FACTOR:
                raise PatternParseError(f"Polymeter '%' exceeds max ({_MAX_FAST_FACTOR})", op_pos, self.text)

        if steps_per_cycle is None:
            first_w = sum((it.weight * it.repeat for it in branches[0]), Fraction(0, 1)) if branches else Fraction(0, 1)
            steps_per_cycle = first_w

        if steps_per_cycle <= 0:
            return silence

        layers: list[Pattern] = []
        for br in branches:
            if not br:
                continue
            layers.append(self._items_to_slowcat(br).fast(steps_per_cycle))
        return stack(*layers)

    def _parse_atom(self) -> Pattern:
        start = self.pos
        while self.pos < self.n and self.text[self.pos] not in _DELIMS:
            self.pos += 1
        tok = self.text[start:self.pos]
        if not tok:
            raise PatternParseError("Expected token", start, self.text)
        if ":" in tok:
            parts = tok.split(":")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise PatternParseError(f"Invalid index syntax {tok!r}", start, self.text)
            try:
                int(parts[1])
            except ValueError as exc:
                raise PatternParseError(f"Sample index must be integer in {tok!r}", start, self.text) from exc
        return pure(tok, context=(Span(start, self.pos),))

    def _parse_number_token(self, op_pos: int, label: str) -> str:
        start = self.pos
        if self.pos < self.n and self.text[self.pos] in "+-":
            self.pos += 1
        digits = 0
        dots = 0
        while self.pos < self.n:
            c = self.text[self.pos]
            if c.isdigit():
                digits += 1
                self.pos += 1
            elif c == "." and dots == 0:
                dots += 1
                self.pos += 1
            else:
                break
        if digits == 0:
            raise PatternParseError(f"Expected number after {label}", op_pos, self.text)
        return self.text[start:self.pos]

    def _parse_positive_rational(self, op_pos: int, label: str) -> Time:
        raw = self._parse_number_token(op_pos, label)
        val = to_time(raw)
        if val <= 0:
            raise PatternParseError(f"Value for {label} must be > 0, got {raw!r}", op_pos, self.text)
        return val

    def _parse_euclidean_args(self, op_pos: int) -> tuple[int, int, int]:
        # Consume '('
        self.pos += 1
        args: list[int] = []
        while True:
            self._skip_ws()
            if self._peek() == ")":
                self.pos += 1
                break
            arg_pos = self.pos
            raw = self._parse_number_token(arg_pos, "Euclidean argument")
            if "." in raw:
                raise PatternParseError(f"Euclidean argument must be integer, got {raw!r}", arg_pos, self.text)
            args.append(int(raw))
            self._skip_ws()
            if self._peek() == ",":
                self.pos += 1
                continue
            if self._peek() == ")":
                self.pos += 1
                break
            raise PatternParseError("Expected ',' or ')' in Euclidean rhythm", self.pos, self.text)
        if len(args) not in (2, 3):
            raise PatternParseError(f"Euclidean rhythm expects 2 or 3 arguments, got {len(args)}", op_pos, self.text)
        k, n_steps = args[0], args[1]
        rot = args[2] if len(args) == 3 else 0
        if n_steps <= 0 or k < 0 or n_steps > _MAX_EUCLID_STEPS:
            raise PatternParseError(f"Invalid Euclidean parameters ({k}, {n_steps})", op_pos, self.text)
        return k, n_steps, rot

    def _apply_postfix_modifiers(self, item: _SeqItem) -> None:
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch == "*":
                op_pos = self.pos
                self.pos += 1
                factor = self._parse_positive_rational(op_pos, "'*'")
                if factor > _MAX_FAST_FACTOR:
                    raise PatternParseError(f"'*' factor exceeds max ({_MAX_FAST_FACTOR})", op_pos, self.text)
                item.pat = item.pat.fast(factor)
            elif ch == "/":
                op_pos = self.pos
                self.pos += 1
                factor = self._parse_positive_rational(op_pos, "'/'")
                if factor > _MAX_FAST_FACTOR:
                    raise PatternParseError(f"'/' factor exceeds max ({_MAX_FAST_FACTOR})", op_pos, self.text)
                item.pat = item.pat.slow(factor)
            elif ch == "!":
                op_pos = self.pos
                self.pos += 1
                if self.pos < self.n and (self.text[self.pos].isdigit() or self.text[self.pos] in "+-"):
                    raw = self._parse_number_token(op_pos, "'!'")
                    if "." in raw:
                        raise PatternParseError(f"Replicate count must be integer, got {raw!r}", op_pos, self.text)
                    rep = int(raw)
                    if rep <= 0:
                        raise PatternParseError(f"Replicate count must be > 0, got {rep}", op_pos, self.text)
                elif self.pos < self.n and self.text[self.pos] not in _DELIMS:
                    raise PatternParseError("Expected integer count after '!'", op_pos, self.text)
                else:
                    rep = 2
                if item.repeat * rep > _MAX_REPEAT_COUNT:
                    raise PatternParseError(f"Replicate count exceeds max ({_MAX_REPEAT_COUNT})", op_pos, self.text)
                item.repeat *= rep
            elif ch == "@":
                op_pos = self.pos
                self.pos += 1
                w = self._parse_positive_rational(op_pos, "'@'")
                item.weight *= w
            elif ch == "?":
                op_pos = self.pos
                self.pos += 1
                if self.pos < self.n and (self.text[self.pos].isdigit() or self.text[self.pos] in "+-."):
                    raw = self._parse_number_token(op_pos, "'?'")
                    prob = float(raw)
                    if not (0.0 <= prob <= 1.0):
                        raise PatternParseError(f"Degrade probability must be in [0, 1], got {prob}", op_pos, self.text)
                elif self.pos < self.n and self.text[self.pos] not in _DELIMS:
                    raise PatternParseError("Expected probability in [0, 1] after '?'", op_pos, self.text)
                else:
                    prob = 0.5
                item.pat = item.pat.degrade(prob, salt=op_pos * 97 + 31)
            elif ch == "(":
                op_pos = self.pos
                k, n_steps, rot = self._parse_euclidean_args(op_pos)
                item.pat = item.pat.euclid(k, n_steps, rot)
            else:
                break


def parse_mini(text: str) -> Pattern:
    """Parse TidalCycles mini-notation into a ``Pattern`` with exact ``Span`` context."""
    if not isinstance(text, str):
        raise PatternParseError(f"Mini-notation must be str, got {type(text).__name__}")
    return _MiniParser(text).parse()


# ---------------------------------------------------------------------------
# Control constructors (ControlPattern = Pattern[dict[str, Any]])
# ---------------------------------------------------------------------------

def _ctrl(
    key: str,
    val: Any,
    cast: Callable[[Any], Any] | None = None,
) -> Pattern:
    pat = _as_value_pattern(val)

    def _wrap(v: Any) -> dict[str, Any]:
        if isinstance(v, dict):
            return dict(v)
        cv = cast(v) if cast is not None else v
        return {key: cv}

    return pat.fmap(_wrap)


def _to_float(v: Any) -> float:
    return float(v)


def _to_int_or_float(v: Any) -> int | float:
    f = float(v)
    return int(f) if f.is_integer() else f


def _to_int(v: Any) -> int:
    return int(float(v))


def s(pat: str | Pattern) -> Pattern:
    """Sound/sample/synth selector pattern supporting ``name:n`` index syntax."""
    vp = _as_value_pattern(pat)

    def _parse_s(v: Any) -> dict[str, Any]:
        if isinstance(v, dict):
            return dict(v)
        name, idx = split_sample_token(str(v))
        if idx is not None:
            return {"s": name, "n": idx}
        return {"s": name}

    return vp.fmap(_parse_s)


def n(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("n", pat, _to_int_or_float)


def note(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("note", pat, note_to_midi)


def chord(pat: str | Pattern) -> Pattern:
    vp = _as_value_pattern(pat)
    return vp.fmap(lambda v: dict(v) if isinstance(v, dict) else parse_chord_token(str(v)))


def speed(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("speed", pat, _to_float)


def gain(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("gain", pat, _to_float)


def pan(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("pan", pat, _to_float)


def begin(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("begin", pat, _to_float)


def end(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("end", pat, _to_float)


def cutoff(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("cutoff", pat, _to_float)


def resonance(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("resonance", pat, _to_float)


def crush(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("crush", pat, _to_float)


def coarse(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("coarse", pat, _to_float)


def delay(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("delay", pat, _to_float)


def delaytime(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("delaytime", pat, _to_float)


def delayfb(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("delayfb", pat, _to_float)


def room(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("room", pat, _to_float)


def orbit(pat: int | str | Pattern) -> Pattern:
    return _ctrl("orbit", pat, _to_int)


def attack(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("attack", pat, _to_float)


def release(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("release", pat, _to_float)


def shape(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("shape", pat, _to_float)


def slide(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("slide", pat, _to_float)


def unit(pat: str | Pattern) -> Pattern:
    return _ctrl("unit", pat, str)


def hcutoff(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("hcutoff", pat, _to_float)


def sustain(pat: int | float | str | Pattern) -> Pattern:
    return _ctrl("sustain", pat, _to_float)


# ---------------------------------------------------------------------------
# Functional-style combinator mirrors
# ---------------------------------------------------------------------------

def fast(factor: int | float | Fraction | Pattern, pat: Pattern) -> Pattern:
    return pat.fast(factor)


def slow(factor: int | float | Fraction | Pattern, pat: Pattern) -> Pattern:
    return pat.slow(factor)


def rev(pat: Pattern) -> Pattern:
    return pat.rev()


def chop(count: int, pat: Pattern) -> Pattern:
    return pat.chop(count)


def striate(count: int, pat: Pattern) -> Pattern:
    return pat.striate(count)


def slice(count: int, idx_pat: str | int | Pattern, pat: Pattern) -> Pattern:  # noqa: A001
    return pat.slice(count, idx_pat)


def splice(count: int, idx_pat: str | int | Pattern, pat: Pattern) -> Pattern:
    return pat.splice(count, idx_pat)


def loop_at(cycles: int | float | Fraction, pat: Pattern) -> Pattern:
    return pat.loop_at(cycles)


def hurry(factor: int | float | Fraction, pat: Pattern) -> Pattern:
    return pat.hurry(factor)


def stut(count: int, gain_decay: float, dt: int | float | Fraction, pat: Pattern) -> Pattern:
    return pat.stut(count, gain_decay, dt)


def stut_with(count: int, dt: int | float | Fraction, fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.stut_with(count, dt, fn)


def jux(fn: Callable[[Pattern], Pattern], pat: Pattern, width: float = 1.0) -> Pattern:
    return pat.jux(fn, width=width)


def every(n_cycles: int, fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.every(n_cycles, fn)


def sometimes(fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.sometimes(fn)


def sometimes_by(prob: float, fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.sometimes_by(prob, fn)


def degrade(pat: Pattern, prob: float = 0.5) -> Pattern:
    return pat.degrade(prob)


def iter_pat(n_steps: int, pat: Pattern) -> Pattern:
    return pat.iter(n_steps)


def linger(frac: int | float | Fraction, pat: Pattern) -> Pattern:
    return pat.linger(frac)


def chunk(n_chunks: int, fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.chunk(n_chunks, fn)


def off(dt: int | float | Fraction, fn: Callable[[Pattern], Pattern], pat: Pattern) -> Pattern:
    return pat.off(dt, fn)


def euclid(pulses: int, steps: int, pat: Pattern, rotation: int = 0) -> Pattern:
    return pat.euclid(pulses, steps, rotation)


def mask(mask_pat: str | Pattern, pat: Pattern) -> Pattern:
    return pat.mask(mask_pat)


# ---------------------------------------------------------------------------
# Safe live-coding expression parser (NO eval / NO exec)
# ---------------------------------------------------------------------------

_PARAM_CONSTRUCTORS: dict[str, Callable[[Any], Pattern]] = {
    "s": s,
    "n": n,
    "note": note,
    "chord": chord,
    "speed": speed,
    "gain": gain,
    "pan": pan,
    "begin": begin,
    "end": end,
    "cutoff": cutoff,
    "lpf": cutoff,
    "resonance": resonance,
    "res": resonance,
    "crush": crush,
    "coarse": coarse,
    "delay": delay,
    "delaytime": delaytime,
    "delayfb": delayfb,
    "room": room,
    "orbit": orbit,
    "attack": attack,
    "release": release,
    "shape": shape,
    "slide": slide,
    "unit": unit,
    "hcutoff": hcutoff,
    "hpf": hcutoff,
    "sustain": sustain,
}


def _split_live_pipes(text: str) -> list[str]:
    """Split on combinator pipes `` | `` outside quotes/brackets, keeping tight ``a|b`` choices intact."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    i = 0
    n_len = len(text)
    while i < n_len:
        ch = text[i]
        if in_quote is not None:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in "[<{":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch in "]>}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        if ch == "|" and depth == 0:
            prev_ws = i == 0 or text[i - 1] in " \t"
            next_ws = (i + 1) >= n_len or text[i + 1] in " \t"
            if prev_ws or next_ws:
                parts.append("".join(buf))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    if in_quote is not None:
        raise PatternParseError("Unclosed string quote in pattern line", text=text)
    parts.append("".join(buf))
    return parts


def _tokenize_op(stage: str) -> list[str]:
    """Tokenize one combinator pipe stage, preserving quoted strings and grouped mini-args."""
    tokens: list[str] = []
    i = 0
    n_len = len(stage)
    while i < n_len:
        while i < n_len and stage[i] in " \t\r\n":
            i += 1
        if i >= n_len:
            break
        ch = stage[i]
        if ch in ('"', "'"):
            q = ch
            i += 1
            start = i
            while i < n_len and stage[i] != q:
                i += 1
            if i >= n_len:
                raise PatternParseError("Unclosed quote in combinator argument", start, stage)
            tokens.append(stage[start:i])
            i += 1
            continue
        if ch == "(":
            # Group sub-combinator like every 4 (hurry 2)
            depth = 1
            i += 1
            start = i
            while i < n_len and depth > 0:
                if stage[i] == "(":
                    depth += 1
                elif stage[i] == ")":
                    depth -= 1
                i += 1
            if depth != 0:
                raise PatternParseError("Unclosed '(' in combinator", start, stage)
            tokens.append(stage[start : i - 1].strip())
            continue
        start = i
        while i < n_len and stage[i] not in " \t\r\n":
            i += 1
        tokens.append(stage[start:i])
    return tokens


def _parse_num_arg(tok: str, name: str) -> Time:
    try:
        return to_time(tok)
    except Exception as exc:
        raise PatternParseError(f"Combinator '{name}' expected numeric argument, got {tok!r}") from exc


def _parse_int_arg(tok: str, name: str) -> int:
    try:
        f = float(tok)
        if not f.is_integer():
            raise ValueError(tok)
        return int(f)
    except Exception as exc:
        raise PatternParseError(f"Combinator '{name}' expected integer argument, got {tok!r}") from exc


def _parse_combinator(tokens: list[str]) -> Callable[[Pattern], Pattern]:
    if not tokens:
        raise PatternParseError("Empty combinator stage after '|'")
    op = tokens[0].lower()
    args = tokens[1:]

    if op == "rev":
        if args:
            raise PatternParseError("'rev' takes no arguments")
        return lambda p: p.rev()
    if op == "fast":
        if len(args) != 1:
            raise PatternParseError("'fast' expects 1 argument")
        f = _parse_num_arg(args[0], "fast")
        if abs(f) > _MAX_FAST_FACTOR:
            raise PatternParseError(f"'fast' factor exceeds max ({_MAX_FAST_FACTOR})")
        return lambda p: p.fast(f)
    if op == "slow":
        if len(args) != 1:
            raise PatternParseError("'slow' expects 1 argument")
        f = _parse_num_arg(args[0], "slow")
        if abs(f) > _MAX_FAST_FACTOR:
            raise PatternParseError(f"'slow' factor exceeds max ({_MAX_FAST_FACTOR})")
        return lambda p: p.slow(f)
    if op == "chop":
        if len(args) != 1:
            raise PatternParseError("'chop' expects 1 integer argument")
        c = _parse_int_arg(args[0], "chop")
        if not (1 <= c <= _MAX_LIVE_SLICE):
            raise PatternParseError(f"'chop' count must be in 1..{_MAX_LIVE_SLICE}")
        return lambda p: p.chop(c)
    if op == "striate":
        if len(args) != 1:
            raise PatternParseError("'striate' expects 1 integer argument")
        c = _parse_int_arg(args[0], "striate")
        if not (1 <= c <= _MAX_LIVE_SLICE):
            raise PatternParseError(f"'striate' count must be in 1..{_MAX_LIVE_SLICE}")
        return lambda p: p.striate(c)
    if op in ("slice", "splice"):
        if len(args) < 2:
            raise PatternParseError(f"'{op}' expects count and index pattern")
        c = _parse_int_arg(args[0], op)
        if not (1 <= c <= _MAX_LIVE_SLICE):
            raise PatternParseError(f"'{op}' count must be in 1..{_MAX_LIVE_SLICE}")
        idx_str = " ".join(args[1:])
        idx_pat = parse_mini(idx_str)
        if op == "slice":
            return lambda p: p.slice(c, idx_pat)
        return lambda p: p.splice(c, idx_pat)
    if op in ("loop_at", "loopat"):
        if len(args) != 1:
            raise PatternParseError("'loop_at' expects 1 numeric argument")
        c = _parse_num_arg(args[0], "loop_at")
        if c <= 0 or c > _MAX_FAST_FACTOR:
            raise PatternParseError("'loop_at' cycles must be positive and reasonable")
        return lambda p: p.loop_at(c)
    if op == "hurry":
        if len(args) != 1:
            raise PatternParseError("'hurry' expects 1 numeric argument")
        f = _parse_num_arg(args[0], "hurry")
        if abs(f) > _MAX_FAST_FACTOR:
            raise PatternParseError(f"'hurry' factor exceeds max ({_MAX_FAST_FACTOR})")
        return lambda p: p.hurry(f)
    if op == "stut":
        if len(args) != 3:
            raise PatternParseError("'stut' expects 3 arguments: count decay dt")
        cnt = _parse_int_arg(args[0], "stut")
        if not (1 <= cnt <= _MAX_LIVE_SLICE):
            raise PatternParseError(f"'stut' count must be in 1..{_MAX_LIVE_SLICE}")
        dec = float(_parse_num_arg(args[1], "stut"))
        dt = _parse_num_arg(args[2], "stut")
        return lambda p: p.stut(cnt, dec, dt)
    if op == "jux":
        if not args:
            raise PatternParseError("'jux' expects a sub-combinator (e.g. jux rev)")
        sub_tokens = _tokenize_op(args[0]) if len(args) == 1 and " " in args[0] else args
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.jux(sub_fn)
    if op == "every":
        if len(args) < 2:
            raise PatternParseError("'every' expects cycle count and sub-combinator")
        nc = _parse_int_arg(args[0], "every")
        sub_tokens = _tokenize_op(args[1]) if len(args) == 2 and " " in args[1] else args[1:]
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.every(nc, sub_fn)
    if op == "sometimes":
        if not args:
            raise PatternParseError("'sometimes' expects a sub-combinator")
        sub_tokens = _tokenize_op(args[0]) if len(args) == 1 and " " in args[0] else args
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.sometimes(sub_fn)
    if op in ("sometimes_by", "sometimesby"):
        if len(args) < 2:
            raise PatternParseError("'sometimes_by' expects prob and sub-combinator")
        pr = float(_parse_num_arg(args[0], "sometimes_by"))
        sub_tokens = _tokenize_op(args[1]) if len(args) == 2 and " " in args[1] else args[1:]
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.sometimes_by(pr, sub_fn)
    if op in ("degrade", "degrade_by", "degradeby"):
        if len(args) > 1:
            raise PatternParseError("'degrade' expects 0 or 1 probability argument")
        pr = float(_parse_num_arg(args[0], "degrade")) if args else 0.5
        if not (0.0 <= pr <= 1.0):
            raise PatternParseError(f"'degrade' probability must be in [0, 1], got {pr}")
        return lambda p: p.degrade(pr)
    if op == "iter":
        if len(args) != 1:
            raise PatternParseError("'iter' expects 1 integer argument")
        ns = _parse_int_arg(args[0], "iter")
        return lambda p: p.iter(ns)
    if op == "linger":
        if len(args) != 1:
            raise PatternParseError("'linger' expects 1 numeric argument")
        fr = _parse_num_arg(args[0], "linger")
        return lambda p: p.linger(fr)
    if op == "chunk":
        if len(args) < 2:
            raise PatternParseError("'chunk' expects count and sub-combinator")
        nc = _parse_int_arg(args[0], "chunk")
        sub_tokens = _tokenize_op(args[1]) if len(args) == 2 and " " in args[1] else args[1:]
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.chunk(nc, sub_fn)
    if op == "off":
        if len(args) < 2:
            raise PatternParseError("'off' expects dt and sub-combinator")
        dt = _parse_num_arg(args[0], "off")
        sub_tokens = _tokenize_op(args[1]) if len(args) == 2 and " " in args[1] else args[1:]
        sub_fn = _parse_combinator(sub_tokens)
        return lambda p: p.off(dt, sub_fn)
    if op == "euclid":
        if len(args) not in (2, 3):
            raise PatternParseError("'euclid' expects 2 or 3 integer arguments")
        k = _parse_int_arg(args[0], "euclid")
        ns = _parse_int_arg(args[1], "euclid")
        if ns > _MAX_EUCLID_STEPS:
            raise PatternParseError(f"'euclid' steps exceed max ({_MAX_EUCLID_STEPS})")
        rot = _parse_int_arg(args[2], "euclid") if len(args) == 3 else 0
        return lambda p: p.euclid(k, ns, rot)
    if op == "mask":
        if not args:
            raise PatternParseError("'mask' expects a mini-notation mask pattern")
        mp = parse_mini(" ".join(args))
        return lambda p: p.mask(mp)
    if op in _PARAM_CONSTRUCTORS:
        if not args:
            raise PatternParseError(f"Parameter '{op}' expects a value or mini-notation pattern")
        val_str = " ".join(args)
        ctor = _PARAM_CONSTRUCTORS[op]
        ctrl_pat = ctor(val_str)
        return lambda p: p >> ctrl_pat

    raise PatternParseError(f"Unknown combinator: {tokens[0]!r}")


def eval_pattern_line(text: str, default_param: str = "s") -> Pattern:
    """Safely parse live-coding mini-notation with optional piped combinators.

    Examples::

        eval_pattern_line("amen:0*2 [~ amen:3] | fast 2 | rev")
        eval_pattern_line("0 1 2 3 [4 5] 6 7", default_param="n")
        eval_pattern_line("f3 ~ db3 [bb2 c3]", default_param="note")
        eval_pattern_line("bd|sn hh*4 | jux rev | degrade 0.2")

    Never calls ``eval()`` or ``exec()``. Raises ``PatternParseError`` on invalid syntax
    or unknown combinators.
    """
    if not isinstance(text, str):
        raise PatternParseError(f"Pattern line must be str, got {type(text).__name__}")
    raw = text.strip()
    if not raw:
        return silence

    stages = _split_live_pipes(raw)
    base_str = stages[0].strip()
    if not base_str:
        raise PatternParseError("Missing base pattern before '|'", 0, text)

    # Strip optional outer quotes on the base mini-notation
    if len(base_str) >= 2 and base_str[0] == base_str[-1] and base_str[0] in ('"', "'"):
        base_str = base_str[1:-1]

    # Check optional leading parameter constructor like: note "f3 c4 eb4"
    param_key = default_param
    ctor_match = re.match(r'^([a-zA-Z_]+)\s+["\'](.*)["\']$', base_str)
    if ctor_match and ctor_match.group(1).lower() in _PARAM_CONSTRUCTORS:
        param_key = ctor_match.group(1).lower()
        base_str = ctor_match.group(2)

    if param_key == "raw":
        pat = parse_mini(base_str)
    elif param_key in _PARAM_CONSTRUCTORS:
        pat = _PARAM_CONSTRUCTORS[param_key](base_str)
    else:
        pat = _ctrl(param_key, base_str)

    for stage in stages[1:]:
        tokens = _tokenize_op(stage)
        fn = _parse_combinator(tokens)
        pat = fn(pat)
    return pat


__all__ = [
    "Time",
    "to_time",
    "Arc",
    "Span",
    "State",
    "Event",
    "Pattern",
    "PatternParseError",
    "time_to_rand",
    "bjorklund",
    "note_to_midi",
    "midi_to_hz",
    "parse_chord_token",
    "split_sample_token",
    "parse_mini",
    "eval_pattern_line",
    "pure",
    "silence",
    "stack",
    "cat",
    "fastcat",
    "slowcat",
    "squeeze_join",
    "sine",
    "saw",
    "tri",
    "square",
    "rand",
    "perlin",
    "s",
    "n",
    "note",
    "chord",
    "speed",
    "gain",
    "pan",
    "begin",
    "end",
    "cutoff",
    "resonance",
    "crush",
    "coarse",
    "delay",
    "delaytime",
    "delayfb",
    "room",
    "orbit",
    "attack",
    "release",
    "shape",
    "slide",
    "unit",
    "hcutoff",
    "sustain",
    "fast",
    "slow",
    "rev",
    "chop",
    "striate",
    "slice",
    "splice",
    "loop_at",
    "hurry",
    "stut",
    "stut_with",
    "jux",
    "every",
    "sometimes",
    "sometimes_by",
    "degrade",
    "iter_pat",
    "linger",
    "chunk",
    "off",
    "euclid",
    "mask",
]
