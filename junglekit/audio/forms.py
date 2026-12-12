# SPDX-License-Identifier: AGPL-3.0-or-later
"""Song forms: an arrangement of its own for a track, put together from the rows of the written ones.

The style book holds twelve written arrangements, four for each mood letter (F, C, R), and its table
``SECTION_BIGRAMS`` counts which section type follows which in them. ``generate`` walks steps of that
kind, counted here from the written rows themselves, to a new order of sections and fills every section
from a written row:

    parts     where each row of an arrangement sits: before the first bass ("intro"), in the first
              run of bass ("first"), between two runs ("bridge"), in a later run ("later"), after
              the last ("outro")
    generate  a form for (letter, set seed, track index): a dict shaped like a row of
              ``stylebook.ARRANGEMENTS``, or None where no walk met the rules
    cues      the cue points of any section list, by the rule of ``STREAM_RULES["cue_rules"]``

The walk. The table does not say where in a track a step is taken (an "ambient" opens a track, is its
breakdown, or ends it), so the steps are counted again per part of the track. A form starts on the
first row of one of the letter's four arrangements. After a row comes any written row of the letter
that has the type and the part of the row that follows it in its own arrangement, and the form ends
where that row ended its own. So every row hands over to a section of the kind it was written to
hand over to: its fill, riser, drop-out or crash at the end still leads where it led. A row is taken
whole (stem code, filters, chop tags, devices at its end); only its length may be drawn anew, from the
lengths the written rows have that stand where it stands, and its energy wanders a little inside the
type's range. No row comes twice in a form.

A row was written for its place in one arrangement, and the walk puts it next to rows of the others,
so three things are settled as a row is drawn, from the rows before it. Inside a run of bass a full
section is at most ``E_FALL`` under the full section before it (a drop followed by the groove that was
written to bring the sub in would let the run sag in its middle). A section that brings the bass in
keeps ``E_ROOM`` under the lowest ceiling of the moods that play its letter (focus plays the cruise
forms and holds their drops at its own top: a build that had wandered up would lift into nothing). And
the row that brings the bass in is as long as it takes to give the track ``DRUMS`` bars of drums before
the bass (the DJ mixes it in over them).

The rules (``_sound``) are what the written arrangements of a letter have in common, and a walk that
breaks one is thrown away and walked again: two or three runs of bass; each part as long as that part
is in one of the letter's arrangements, and the whole within 16 bars of them; a section without drums
somewhere; from the first drop as many bars left as in the shortest of them, and the first run of bass
over no later than in the latest (the DJ's windows count on both); the energy rises into every run of
bass and falls out of it, by no more than the mood's largest step up; a later run comes up to the
first (in F, where one arrangement stays under it, to within the wander); the mean energy inside the
mood's range of ``ENERGY_MODEL``; the lead has as many bars of full sections with the keys on as in the
written arrangement that gives it the fewest; 16 bars of drums before the bass unless the bass follows
the first row at once; no three sections of one type and one length in a row; one tape stop at most.
The lengths come from the written rows, so every boundary falls on a multiple of 8 bars and a section
with bass is 16 or 32 bars long (the chords and the themes move in blocks of 8).

Everything is drawn from ``rng_for("form", seed, index, letter)``, so a form is the same whenever it
is asked for and nothing else a track draws moves with it. Nothing here makes sound, the module reads
only the style book, and no instrument imports it.
"""
from __future__ import annotations

from . import stylebook as SB
from .core import rng_for

TRIES = 140            # walks before a track keeps its written arrangement after all
P_LENGTH = 0.5         # share of sections whose length is drawn anew, from the lengths of the rows that stand there
E_WANDER = 0.04        # a section's energy moves by up to this much either way, inside its type's range
# Inside a run of bass a full section is at most this far under the full section before it. The written ones
# fall by 0.10 at most; a track plays its form up to a tenth higher, and this stays under 0.10 there too.
E_FALL = 0.09
# A section that brings the bass in stays this far under the lowest ceiling of the moods that play its letter:
# a lift of 0.10 into a drop held at that ceiling, on the tracks that play a tenth higher as well.
E_ROOM = 0.15
DRUMS = 16             # bars of drums before the bass that the DJ mixes a track in over, unless it opens on a pick-up

_MOOD = {"F": "focus", "C": "cruise", "R": "rave"}
# what a section is called on screen, by where it sits and what it is; a bass section goes by its type
_NAMES = {("intro", "build"): "build", ("bridge", "ambient"): "breakdown", ("bridge", "teaser"): "rebuild",
          ("bridge", "build"): "build", ("outro", "tail"): "outro_tail", ("outro", "ambient"): "outro_atmos"}
# the section types that always have bass: the body of a run of bass (a half-time with a sparse sub is a rest in it)
_FULL = frozenset(k for k, v in SB.SECTION_TYPES.items() if "0" not in v["bass"])
# by letter, how high a section may stand that brings the bass in (see E_ROOM)
_UNDER = {k: round(min(m["e_max"] for m in SB.ENERGY_MODEL["moods"].values() if m["templates"][k] > 0.0) - E_ROOM, 2)
          for k in _MOOD}


def _bass(section) -> bool:
    return section[3][2] != "0"


def _lead(section) -> int:
    """Bars of a section in which the lead is sure to play: a full section (a type that always has bass) with its
    keys full on."""
    return int(section[1]) if "0" not in SB.SECTION_TYPES[section[5]["type"]]["bass"] and section[3][4] == "1" else 0


def parts(sections) -> list[str]:
    """For every row of an arrangement, the part of the track it sits in."""
    has = [_bass(s) for s in sections]
    first = has.index(True)
    last = len(has) - 1 - has[::-1].index(True)
    out, runs = [], 0
    for i, on in enumerate(has):
        runs += on and (i == 0 or not has[i - 1])
        out.append("intro" if i < first else "outro" if i > last else
                   "bridge" if not on else "first" if runs == 1 else "later")
    return out


def _stretches(sections) -> list[tuple[str, int]]:
    """(part, bars) of every stretch of rows that share a part."""
    out = []
    for part, s in zip(parts(sections), sections):
        if out and out[-1][0] == part:
            out[-1] = (part, out[-1][1] + int(s[1]))
        else:
            out.append((part, int(s[1])))
    return out


def cues(sections) -> tuple[list, list]:
    """(cue_in, cue_out) of a section list, 1-based as the style book writes them: a track can come in on its
    first bar, on the first bar of a run of bass ("drop") and on the first bar without bass between two runs
    ("bassless"); it can go where a run of bass ends ("bass_end") and at its end. The twelve written
    arrangements carry exactly these."""
    has = [_bass(s) for s in sections]
    cue_in, cue_out, at = [(1, "start")], [], 1
    for i, s in enumerate(sections):
        if i and has[i] and not has[i - 1]:
            cue_in.append((at, "drop"))
        elif i and has[i - 1] and not has[i]:
            cue_out.append((at, "bass_end"))
            if any(has[i:]):
                cue_in.append((at, "bassless"))
        at += int(s[1])
    return cue_in, cue_out + [(at, "end")]


def _learn() -> tuple[dict, dict, dict]:
    """The written rows by letter and by where they stand ("start", or their (part, type)), each with the
    (part, type) that follows it in its own arrangement (None: it ends there); the lengths the rows of a type
    have where they stand; and, by letter, how long each part and the whole is in the letter's arrangements,
    how long they go on from their first bass ("rest"), where their first run of bass ends ("exit"), for how
    many bars the lead is sure to play ("lead"), how many runs of bass they have, and how far the top of their
    later runs lies under the top of the first ("dip"; negative where it lies over it)."""
    rows: dict = {k: {} for k in _MOOD}
    lens: dict = {k: {} for k in _MOOD}
    span: dict = {k: {} for k in _MOOD}
    for a in SB.ARRANGEMENTS:
        letter, secs = a["id"][0], a["sections"]
        states = [(p, s[5]["type"]) for p, s in zip(parts(secs), secs)]
        for i, s in enumerate(secs):
            here = "start" if i == 0 else states[i]
            rows[letter].setdefault(here, []).append(
                (here, states[i][0], states[i + 1] if i + 1 < len(secs) else None, s, (a["id"], i)))
            lens[letter].setdefault((here, states[i][1]), set()).add(max(8, int(s[1])))
        got = _stretches(secs)
        top = {p: max(s[2] for q, s in zip(parts(secs), secs) if q == p) for p in ("first", "later")}
        for part, n in got + [("bars", int(a["bars"])), ("rest", int(a["bars"]) - got[0][1]),
                              ("exit", got[0][1] + got[1][1]), ("lead", sum(_lead(s) for s in secs)),
                              ("runs", sum(p in ("first", "later") for p, _n in got)),
                              ("dip", round(top["first"] - top["later"], 2))]:
            lo, hi = span[letter].get(part, (n, n))
            span[letter][part] = (min(lo, n), max(hi, n))
    return rows, {k: {at: sorted(v) for at, v in d.items()} for k, d in lens.items()}, span


_ROWS, _LENS, _SPAN = _learn()


def _sound(letter: str, sections: list) -> bool:
    """Does a walked form keep the rules the written arrangements of its letter keep?"""
    span, model = _SPAN[letter], SB.ENERGY_MODEL["moods"][_MOOD[letter]]
    got = _stretches(sections)
    bars = sum(n for _p, n in got)
    runs = sum(p in ("first", "later") for p, _n in got)
    if not (span["bars"][0] - 16 <= bars <= span["bars"][1] + 16 and span["runs"][0] <= runs <= span["runs"][1]):
        return False
    if any(not span[p][0] <= n <= span[p][1] for p, n in got):
        return False
    # every written arrangement lets the drums rest somewhere; a walk can step round every such row (C1 has its
    # own before the first drop and none between its drops), and the track would have drums in every bar
    if all(s[3][0] != "0" for s in sections):
        return False
    # The DJ brings a track in on its first drop and takes it out where a run of bass ends, and the windows it
    # plays a track for were set with the written arrangements: from its first drop a form has as many bars left
    # as the shortest of them, and its first way out comes no later than their latest.
    if bars - got[0][1] < span["rest"][0] or got[0][1] + got[1][1] > span["exit"][1]:
        return False
    step = float(model["step_up_max"]) + 1e-9
    for a, b in zip(sections, sections[1:]):
        if b[2] - a[2] > step or (_bass(b) and not _bass(a) and b[2] <= a[2]) or (_bass(a) and not _bass(b) and b[2] >= a[2]):
            return False
    # A later run comes up to the first. C and R were written so that it does in every arrangement; F has one
    # whose last groove stays a little under, and only there may a walk stay under it, by the wander's width.
    top = {p: max(s[2] for q, s in zip(parts(sections), sections) if q == p) for p in ("first", "later")}
    if top["later"] < top["first"] - (E_WANDER if span["dip"][1] > 0.0 else 0.0) - 1e-9:
        return False
    lo, hi = model["e_mean"]
    if not lo <= sum(s[1] * s[2] for s in sections) / bars <= hi:
        return False
    # rows are drawn one by one, and a form of rows that all have their keys off or at half would leave a track
    # without its theme: the lead gets the bars it has in the written arrangement that gives it the fewest
    if sum(_lead(s) for s in sections) < span["lead"][0]:
        return False
    # the DJ mixes a track in over its drums: DRUMS bars of them before the bass, unless the bass follows the first
    # row at once (the 8-bar pick-up of C4 and R4). The walk sees to it where it can; an opening of drums that
    # was drawn short and is followed by a breakdown is turned down here.
    opening = sections[:next(i for i, s in enumerate(sections) if _bass(s))]
    if len(opening) > 1 and sum(s[1] for s in opening if s[3][0] != "0") < DRUMS:
        return False
    # three sections of one type and one length in a row are a loop, not a form (no written arrangement has them)
    if any(a[5]["type"] == b[5]["type"] == c[5]["type"] and a[1] == b[1] == c[1]
           for a, b, c in zip(sections, sections[1:], sections[2:])):
        return False
    # the tape stop is a trick for once in a track
    return sum("tape_stop" in s[5].get("out", ()) for s in sections) <= 1


def _walk(letter: str, rng) -> list | None:
    """One walk from the first row of an arrangement to the last row of one (None: it ran into a row it had)."""
    by, state, used, out, named = _ROWS[letter], "start", set(), [], {}
    drums = 0           # bars with drums so far, counted until the bass comes in
    while state is not None:
        pool = [r for r in by[state] if r[4] not in used]
        if not pool:
            return None
        here, part, state, (_name, bars, e, code, auto, meta), key = pool[int(rng.integers(len(pool)))]
        used.add(key)
        kind = meta["type"]
        if float(rng.random()) < P_LENGTH:
            lens = _LENS[letter][(here, kind)]
            bars = lens[int(rng.integers(len(lens)))]
        bars = max(8, int(bars))
        lo, hi = SB.SECTION_TYPES[kind]["e"]
        e = round(min(hi, max(lo, e + float(rng.uniform(-E_WANDER, E_WANDER)))), 2)
        # What the rows before decide (no draw: a walk that does not come here is the walk it always was).
        if code[2] == "0" and state is not None and state[0] in ("first", "later"):
            # this row brings the bass in: room to lift into it, and the drums the DJ needs before it
            e = min(e, _UNDER[letter])
            if part == "intro" and out and code[0] != "0":
                bars = max(bars, DRUMS - drums)
        elif kind in _FULL and out and out[-1][5]["type"] in _FULL:
            e = max(e, min(hi, round(out[-1][2] - E_FALL, 2)))
        if part == "intro" and code[0] != "0":
            drums += bars
        name = _NAMES.get((part, kind)) or (part if part in ("intro", "outro") else kind)
        named[name] = named.get(name, 0) + 1
        out.append((name if named[name] == 1 else f"{name}_{named[name]}", bars, e, code, auto, meta))
    return out


def generate(letter: str, seed: int, index: int) -> dict | None:
    """A form of its own for track ``index`` of set ``seed``, from the rows of the letter's arrangements."""
    rng = rng_for("form", int(seed), int(index), letter)
    for _ in range(TRIES):
        secs = _walk(letter, rng)
        if secs is not None and _sound(letter, secs):
            break
    else:
        return None
    bars = sum(s[1] for s in secs)
    cue_in, cue_out = cues(secs)
    share = {"ambient": sum(s[1] for s in secs if s[3][0] == "0") / bars, "full": sum(s[1] for s in secs if _bass(s)) / bars}
    quiet = [0]
    for s in secs:
        quiet.append(quiet[-1] + s[1] if s[3][0] == "0" else 0)
    bpm = sum(SB.ENERGY_MODEL["moods"][_MOOD[letter]]["tempo_bpm"]) // 2
    return {"id": f"{letter}g{int(seed)}.{int(index)}", "mood": _MOOD[letter], "bpm": bpm, "bars": bars,
            "minutes": round(bars * 4.0 / bpm, 2), "minutes_at_160_174": (round(bars / 40.0, 2), round(bars / 43.5, 2)),
            "e_mean": round(sum(s[1] * s[2] for s in secs) / bars, 3),
            "frac_e_ge_0p7": round(sum(s[1] for s in secs if s[2] >= 0.7) / bars, 3),
            "share": {"ambient": round(share["ambient"], 3),
                      "drums_nobass": round(1.0 - share["ambient"] - share["full"], 3), "full": round(share["full"], 3)},
            "max_step_up": round(max(b[2] - a[2] for a, b in zip(secs, secs[1:])), 2),
            "longest_beatless_bars": max(quiet), "cue_in": cue_in, "cue_out": cue_out, "sections": secs}
