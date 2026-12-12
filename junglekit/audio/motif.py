# SPDX-License-Identifier: AGPL-3.0-or-later
"""Themes, figures and development: the material that is written anew for every track.

The song book (``harmony``) holds hand-written melodic cells, arpeggios, comping rhythms and bass
lines. This module writes a track's own from its key, scale, chords and style, in the shapes of
the song book, so the part writers read them exactly as they read the written ones:

    compose       hook, answer, fill, slow top line and a second theme; one octave per voice
    figures       a sparse and a dense arpeggio, two comping rhythms
    bass_lines    the track's written bass lines, each with the second bar of another line of its kind
    chords        a chord loop drawn from what the song book's loops of the track's mode do, a line cliche, or
                  such a loop over a tonic pedal, as the written loop the track drew is one (``kind``)
    plan, block   what every 8-bar block of a main section with a lead does with the themes
                  (A theme, A' theme with one variation, B second theme, B', R the lead rests)
    vary          one variation of a cell
    follow        a cell moved in tonal sequence so that it meets the chords under it
    voice_shift   the one octave a voice keeps for the whole track

Every function is pure: it draws from generators named after the track (``rng_for("motif", ...)``,
``"motif.fig"``, ``"motif.bass"``, ``"motif.chords"``, ``"motif.plan"``, ``"motif.vary"``), never from the track's own
stream, so the same track always gets the same material and nothing the track drew before moves.
Nothing here makes sound, and the module reads only the song book: no instrument imports it and it
imports none.

Shapes (those of ``harmony``, with a few keys that older readers ignore)
    cell   {"id", "name", "bars": 1 | 2 | 4, "rel": "key" | "chord", "scale", "role", "mood", "modes", "inst",
            "notes": [(step16, dur_steps, degree, octave)]} plus "shift" (octave shift of the voice),
           "lim" (lowest and highest subset index a variant may reach and stay inside the instrument)
           and, for chord-relative cells, "ref" (the five semitones the cell was written on)
    arp    {"id", "name", "bars": 1 | 2, "mood", "notes": [(step16, dur_steps, pentad_index, octave, vel)]}
    comp   {"id", "name", "bars": 1 | 2, "mood", "hits": [(step16, dur_steps, part, vel)]}
    bass   {"id", "name", "tags", "notes": [(step16, len_steps, pitch_ref, slide_steps, vel)],
            "like": id of the written line it was made from}
    loop   {"id", "mode", "bars", "prog": [(root, quality, bars)], "mood", "dev", "rn"}: a row of
           ``harmony.PROGRESSIONS``, key for key; over a pedal with "bass" before "rn", as the written rows have it

A subset index counts the notes of a cell's scale subset upwards through the octaves:
index = degree + size * octave.
"""
from __future__ import annotations

import functools
import math

from . import harmony as H
from .core import rng_for

# ----------------------------------------------------------------------------- tables (starting values, tuned by ear)

GRAMMAR = {"liquid": "liquid", "atmospheric": "atmos", "phonk": "atmos",
           "jungle": "jungle", "breakcore": "jungle", "drill": "jungle"}
# share of lead onsets by 16th step: around the snares (4, 12), not on them
LEAD_W = {
    "liquid": [.17, .01, .06, .11, .04, .02, .13, .03, .09, .02, .09, .05, .04, .02, .09, .03],
    "atmos":  [.26, .00, .04, .06, .03, .00, .14, .02, .14, .00, .08, .03, .06, .00, .12, .02],
    "jungle": [.12, .02, .09, .10, .03, .03, .12, .05, .06, .04, .11, .06, .03, .03, .08, .03],
}
N_LEAD = {   # onsets in bar 1 of a hook
    "liquid": {2: .25, 3: .32, 4: .25, 5: .13, 6: .05},
    "atmos":  {2: .50, 3: .32, 4: .18},
    "jungle": {3: .25, 4: .35, 5: .25, 6: .15},
}
MOOD_SHIFT = {"focus": -1, "cruise": 0, "rave": 1}                  # onsets per bar
P_TWO_BARS = 0.65                                                    # share of hooks that are two bars long
PUSH = 14           # the last step of its last bar a phrase starts a note on: two steps long, ahead of the next bar
STEP = [.08, .46, .24, .09, .05]                                    # |move| in subset indices: repeat, step, skip, leaps
KEEP_ON = 2.0             # a step or skip that goes on the way the line was going, against one that turns back
END_Q = {7: .35, 2: .25, 10: .20, 9: .20, 5: .10, 3: .10, 4: .10}    # a question ends open ...
END_A = {0: .45, 7: .30, 3: .25, 4: .25}                            # ... an answer ends at home
SUBSET_W = {"min_pent": .40, "min9_pent": .30, "min6_pent": .15, "maj_pent": .45, "maj7_pent": .30}   # 7 notes: .15 + .25 jazz
CHORD_REL_DEVS = {"planing_m9", "planing_maj7", "chromatic_mediant"}   # progressions whose themes move with the chords
MARGIN = 0                 # semitones kept free at both ends of a range (fit_note moves long notes)

VARY = {"tail": .30, "rewalk": .15, "fragment": .12, "ornament": .14, "displace": .10, "thin": .12, "octave": .07}
FOLLOW_COST = 0.8          # what one subset step of sequence must earn in chord tones

TRANS = {"A": {"A": .20, "A'": .40, "B": .30, "R": .10}, "A'": {"A": .35, "A'": .20, "B": .35, "R": .10},
         "B": {"A": .50, "A'": .30, "B'": .10, "R": .10}, "B'": {"A": .60, "A'": .40},
         "R": {"A": .55, "A'": .25, "B": .20}}
LAST_SLOT = {"": .30, "fill": .35, "var": .35}     # the fourth slot of the second 8 bars of a 16-bar pair
MAIN = ("main_a", "main_b", "main_c")

ARP_W = [1.0, .30, .8, .45, .9, .30, .8, .30, 1.0, .30, .8, .45, .9, .30, .8, .30]
ARP_GRID = {(0, 3, 6, 9, 12): .25, (0, 2, 4, 6, 8, 10, 12, 14): .30, (0, 3, 6, 8, 11, 14): .25, (2, 6, 10, 14): .10,
            (0, 1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 15): .10}
ARP_SHAPE = {"up": .25, "down": .20, "wave": .25, "pedal": .15, "walk": .15}
COMP_W = [.22, .01, .05, .10, .02, .01, .18, .02, .06, .01, .10, .06, .03, .01, .11, .01]
N_COMP = {2: .35, 3: .40, 4: .20, 5: .05}
COMP_PART = {"all": .35, "hi3": .40, "top": .10, "lo2": .10, "inner": .05}     # every hit but the first of a bar

BASS_TURN = {"b7_": .30, "5_": .25, "2": .15, "R": .10, "8": .10, "b3": .10}   # last note of a line
BASS_SAFE = ("R", "8", "5", "5_", "b7_", "b3", "2", "4")                       # tokens a passing note may take

# chord loops (``chords``): the grammar is counted from the song book's loops; these weigh the count
LOOP_KEPT = ("line_cliche", "pedal")   # devices that are a formula or a written bass line: the grammar does not count such a loop
LOOP_MOOD = 3.0            # a written loop of the track's harmonic mood counts this many times
LOOP_NEW = 0.5             # a pair of chords no written loop has, against one a loop has, where the roots move as written
LOOP_STRAY = 0.05          # share of root moves the mode's loops do not make (drawn by how common the interval is in the book)
LOOP_PACE = {"liquid": 3.0}            # a rhythm whose chords last 2.5 bars or less on average counts this many times
PLANED = {"planing_m9": "minor", "planing_maj7": "major"}       # tag of a loop of one planed chord -> its chord family


def grammar(style_key: str) -> str:
    """Which of the three sets of tables a style writes with."""
    return GRAMMAR.get(style_key, "liquid")


def pick(rng, table):
    """Weighted draw of a key of a dict of weights, or of an index of a list of weights (one number
    from the generator). An entry of weight zero is never drawn while another has weight."""
    items = list(table.items()) if isinstance(table, dict) else list(enumerate(table))
    tot = sum(w for _, w in items)
    if tot <= 0.0:
        return items[int(rng.integers(len(items)))][0]
    r = float(rng.random()) * tot
    last = items[-1][0]
    for k, w in items:
        if w <= 0.0:
            continue
        r -= w
        if r <= 0.0:
            return k
        last = k
    return last


# ----------------------------------------------------------------------------- rhythm

def rhythm(rng, n: int, w, lo: int = 0, hi: int = 16, near: float = 0.12) -> list:
    """``n`` onsets in one bar, steps ``lo`` .. ``hi - 1``: drawn without replacement by weight; every
    chosen step damps its two neighbours by ``near``."""
    free = [x if lo <= i < hi else 0.0 for i, x in enumerate(w)]
    out = []
    for _ in range(n):
        if sum(free) <= 0.0:
            break
        s = pick(rng, free)
        out.append(s)
        free[s] = 0.0
        for d in (-1, 1):
            if 0 <= s + d < 16:
                free[s + d] *= near
    return sorted(out)


def mutate(rng, on, w, hi: int = 16) -> list:
    """One edit of an onset list: move an onset by 1-3 steps (.45), drop one that is not the first (.25),
    add one that is not next to another (.30)."""
    on = list(on)
    r = float(rng.random())
    if r < 0.45 and on:
        i = int(rng.integers(len(on)))
        s = on[i] + int(rng.choice([-3, -2, -1, 1, 2, 3]))
        if 0 <= s < hi and s not in on:
            on[i] = s
    elif r < 0.70 and len(on) > 2:
        on.pop(1 + int(rng.integers(len(on) - 1)))
    else:
        free = [0.0 if (i in on or i - 1 in on or i + 1 in on or i >= hi) else x for i, x in enumerate(w)]
        if sum(free) > 0.0:
            on.append(pick(rng, free))
    return sorted(s for s in on if s < hi)


def _durs(onsets, total: int, cap: int = 8, last: int = 10) -> list:
    """Every note lasts to the next onset, at most ``cap`` steps (the last one to the end, at most ``last``)."""
    n = len(onsets)
    return [max(1, min((onsets[k + 1] if k + 1 < n else total) - s, last if k == n - 1 else cap))
            for k, s in enumerate(onsets)]


# ----------------------------------------------------------------------------- pitch

def _tones(chord) -> tuple:
    """(chord tones, avoid notes) of chord = (root, quality), as pitch classes above the tonic."""
    root, quality = chord
    tones = {(root + x) % 12 for x in H.QUALITIES[quality]}
    return tones, {(root + a) % 12 for a in H.AVOID[H.FAMILY[quality]]} - tones


def _tone_w(ctx, s: int, du: int, pc: int, every: bool = False) -> float:
    """Weight of a pitch class against the chord of its bar: strong steps (0, 8) and notes of 4 steps or
    more lean on chord tones (``every``: all notes do), and a note of 4 steps or more never holds an avoid
    note."""
    if not ctx or not (every or s % 8 == 0 or du >= 4):
        return 1.0
    tones, bad = ctx[min(len(ctx) - 1, s // 16)]
    if pc in bad:
        return 0.0 if du >= 4 else 0.25
    return 1.6 if pc in tones else 0.8


def walk(rng, onsets, durs, size: int, start: int, ends: dict, subset, ctx=None, down: float = 0.55,
         lo: int | None = None, hi: int | None = None, every: bool = False) -> list:
    """Subset indices for the onsets, from ``start``, inside ``lo`` .. ``hi``: small moves, a pull to the
    middle of the octave, a line that moves by step or skip tends to keep its direction, a turn back after
    a leap, chord tones on strong and long notes, the last note weighted by ``ends`` (pitch class ->
    weight); never three equal notes in a row."""
    lo = -1 if lo is None else lo
    hi = size + 1 if hi is None else hi
    mu = size / 2.0
    a, prev, out = start, None, [start]
    n = len(onsets)
    for k in range(1, n):
        cand = {}
        for b in range(lo, hi + 1):
            d = b - a
            if abs(d) >= len(STEP):
                continue
            w = STEP[abs(d)] * math.exp(-((b - mu) ** 2) / (2.0 * (0.6 * size) ** 2))
            if d:
                w *= (down if d < 0 else 1.0 - down) if abs(d) < 3 else (0.4 if d < 0 else 0.6)
            if prev is not None and abs(prev) >= 3 and d * prev < 0 and abs(d) <= 2:
                w *= 2.3
            if prev and abs(prev) <= 2 and d * prev > 0 and abs(d) <= 2:
                w *= KEEP_ON
            if d == 0 and prev == 0:
                w = 0.0
            pc = subset[b % size] % 12
            w *= _tone_w(ctx, onsets[k], durs[k], pc, every)
            if k == n - 1:
                w *= 0.05 + 4.0 * ends.get(pc, 0.0)
            cand[b] = w
        if sum(cand.values()) <= 0.0:
            cand = {b: STEP[abs(b - a)] for b in range(lo, hi + 1) if 0 < abs(b - a) < len(STEP)} or {a: 1.0}
        b = pick(rng, cand)
        prev, a = b - a, b
        out.append(b)
    return out


def _subset(c: dict) -> list:
    """The semitones a cell's degrees index (a written chord-relative cell: any five-note set, for its size)."""
    return c.get("ref") or H.MELODY_SUBSETS.get(c["scale"]) or [0, 3, 5, 7, 10]


def _abs(c: dict) -> tuple:
    """(size of the cell's subset, subset index of every note)."""
    size = len(_subset(c))
    return size, [d + size * o for _s, _du, d, o in c["notes"]]


def _mk(c: dict, onsets, idx, suffix: str) -> dict:
    """The cell ``c`` with new onsets and subset indices: a copy with its own id that keeps everything else."""
    size = len(_subset(c))
    total = c["bars"] * 16
    keep = [(s, a) for s, a in zip(onsets, idx) if 0 <= s <= total - 1]
    while len(keep) > 1 and keep[-1][0] > total - 16 + PUSH:  # a phrase never ends on a clipped note
        keep.pop()
    onsets, idx = [s for s, _ in keep], [a for _, a in keep]
    out = dict(c)
    out["notes"] = [(s, du, a % size, a // size) for s, du, a in zip(onsets, _durs(onsets, total), idx)]
    out["id"] = c["id"] + suffix
    return out


def cell(rng, cid: str, role: str, scale: str, bars_on, subset, ctx=None, start: int | None = None,
         down: float = 0.55, rel: str = "key", span_max: int = 15) -> dict:
    """A melodic cell in the shape of ``harmony.MELODIC_CELLS``. ``bars_on`` = one onset list per bar;
    ``span_max`` = the widest it may be in semitones; ``ctx`` = (chord tones, avoid notes) per bar: strong
    and long notes are held against them, and every note of a fill. Up to 12 walks are drawn and the best
    is kept: narrow enough, and with at least three pitch classes for a hook, two for the others. A hook
    that still has fewer gets one note moved (no draw)."""
    size = len(subset)
    total = 16 * len(bars_on)
    onsets = [b * 16 + s for b, on in enumerate(bars_on) for s in on]
    durs = _durs(onsets, total)
    need = min(3 if role == "hook" else 2, len(onsets))
    ends = END_A if role == "answer" else END_Q
    every = role == "fill"                       # a fill is short notes only: all of them are held against the chord

    def pitch(a):
        return subset[a % size] + 12 * (a // size)

    w_lo, w_hi, top = -1, size + 1, True
    while pitch(w_hi) - pitch(w_lo) > span_max and w_hi - w_lo > 2:      # a narrow instrument: a narrower walk
        w_lo, w_hi, top = (w_lo, w_hi - 1, False) if top else (w_lo + 1, w_hi, True)
    best = None
    for _ in range(12):
        st = start
        if st is None:
            st = pick(rng, {i: (2.0 if subset[i % size] in (0, 3, 4, 7) else 1.0) *
                            max(0.05, _tone_w(ctx, onsets[0], durs[0], subset[i % size] % 12, every))
                            for i in range(max(0, w_lo), min(size, w_hi) + 1)})
        st = min(w_hi, max(w_lo, st))
        idx = walk(rng, onsets, durs, size, st, ends, subset, ctx, down, lo=w_lo, hi=w_hi, every=every)
        pit = [pitch(a) for a in idx]
        pcs, span = len({p % 12 for p in pit}), max(pit) - min(pit)
        ok = span <= span_max and pcs >= need
        score = (ok, min(pcs, need), -span)
        if best is None or score > best[0]:
            best = (score, idx)
        if ok:
            break
    idx = best[1]
    if role == "hook" and len({pitch(a) % 12 for a in idx}) < need:
        # no walk had three pitch classes (a short theme whose end is drawn back to its start): one note moves a
        # step or two, an inner note rather than the last, the last rather than the first
        n, widest = len(idx), max(span_max, -best[0][2])
        for k, d in ((k, d) for k in [*range(1, n - 1), n - 1, 0] for d in (1, -1, 2, -2)):
            alt = idx[:k] + [idx[k] + d] + idx[k + 1:]
            pit = [pitch(a) for a in alt]
            if w_lo <= alt[k] <= w_hi and len({p % 12 for p in pit}) >= need and max(pit) - min(pit) <= widest \
                    and _tone_w(ctx, onsets[k], durs[k], pit[k] % 12) > 0.0:
                idx = alt
                break
    c = {"id": cid, "name": cid, "bars": len(bars_on), "rel": rel, "scale": scale, "role": role,
         "mood": [], "modes": ["any"], "inst": [],
         "notes": [(s, du, a % size, a // size) for s, du, a in zip(onsets, durs, idx)]}
    if rel != "key":
        c["ref"] = list(subset)
    return c


# ----------------------------------------------------------------------------- variation and chord following

def vary(cell: dict, rng, op: str | None = None) -> dict:
    """One variation of a cell (same shape, new id): ``op`` or a draw from ``VARY``. The rhythm is kept
    more often than the pitches. The result stays inside the cell's index limits ("lim") and keeps its
    octave ("shift"); a variation that would leave the limits gives the statement as it was. Written
    cells have no limits: theirs are two subset steps either side of what they play."""
    c = cell
    op = op or pick(rng, VARY)
    subset = _subset(c)
    size, idx = _abs(c)
    total = c["bars"] * 16
    on = [n[0] for n in c["notes"]]
    lim = c.get("lim") or (min(idx) - 2, max(idx) + 2)
    lo, hi = max(lim[0], -1 - size), min(lim[1], 2 * size + 1)
    ends = END_A if c["role"] == "answer" else END_Q
    new_on, new = list(on), list(idx)
    if op == "tail" and len(on) >= 3:                       # the last two notes walked anew
        d = _durs(on, total)
        new = idx[:-2] + walk(rng, on[-3:], d[-3:], size, idx[-3], ends, subset, None, lo=max(lo, min(idx) - 2),
                              hi=min(hi, max(idx) + 2))[1:]
    elif op == "rewalk" and len(on) >= 3:                   # the same rhythm, new pitches from the same first note
        new = walk(rng, on, _durs(on, total), size, idx[0], ends, subset, None, lo=max(lo, min(idx) - 1),
                   hi=min(hi, max(idx) + 1))
    elif op == "fragment" and c["bars"] == 2:               # bar 1 twice
        head = [(s, i) for s, i in zip(on, idx) if s < 16]
        if head:
            new_on = [s for s, _ in head] + [s + 16 for s, _ in head]
            new = [i for _, i in head] * 2
    elif op == "ornament":                                  # a neighbour note a step before a note that follows a gap
        k = next((k for k in range(1, len(on)) if on[k] - on[k - 1] >= 3), None)
        if k is not None:
            new_on.insert(k, on[k] - 1)
            new.insert(k, idx[k] + (1 if float(rng.random()) < 0.5 else -1))
    elif op == "displace":                                  # everything two steps later or earlier
        d = 2 if float(rng.random()) < 0.5 else -2
        keep = [(s + d, i) for s, i in zip(on, idx) if 0 <= s + d < total]
        if len(keep) >= 2:
            new_on, new = [s for s, _ in keep], [i for _, i in keep]
    elif op == "thin" and len(on) > 3:                      # one inner note less
        k = 1 + int(rng.integers(len(on) - 2))
        new_on.pop(k)
        new.pop(k)
    elif op == "octave":                                    # the second half an octave up or down
        d = size if float(rng.random()) < 0.5 else -size
        for dd in (d, -d):
            cand = [i + (dd if s >= total // 2 else 0) for s, i in zip(on, idx)]
            if lim[0] <= min(cand) and max(cand) <= lim[1]:
                new = cand
                break
    if new and (min(new) < lim[0] or max(new) > lim[1]):
        new_on, new = list(on), list(idx)                   # out of the instrument: the statement stays as it was
    return _mk(c, new_on, new, f"~{op}{int(rng.integers(1000))}")


def follow(cell: dict, chords: list, home: list | None = None) -> dict:
    """The whole cell moved by 0, 1 or 2 subset steps so that its long and on-beat notes meet the chords
    under it: a tonal sequence, biased to staying put. ``chords`` = one (root, quality) as written per
    bar of the cell; ``home`` = the chords under the theme's first statement: over those the cell is
    never moved. Chord-relative cells follow their chords already and come back unchanged, and so does
    a cell that would leave its index limits ("lim"; a written cell has none and is never moved)."""
    c = cell
    if c["rel"] != "key" or not c["notes"] or not chords or (home is not None and list(chords) == list(home)):
        return c
    subset = H.MELODY_SUBSETS[c["scale"]]
    size, idx = _abs(c)
    lim = c.get("lim") or (min(idx), max(idx))
    tb = [_tones(ch) for ch in chords]

    def score(k):
        if k and (min(idx) + k < lim[0] or max(idx) + k > lim[1]):
            return -99.0
        sc = -FOLLOW_COST * abs(k)
        for (s, du, _d, _o), a in zip(c["notes"], idx):
            if du >= 3 or s % 8 == 0:
                tones, bad = tb[min(len(tb) - 1, s // 16)]
                pc = subset[(a + k) % size] % 12
                sc += 1.0 if pc in tones else (-2.0 if pc in bad else 0.0)
        return sc

    k = max((0, -1, 1, -2, 2), key=score)       # the first of equals: a tie stays put
    if k == 0:
        return c
    out = dict(c)
    out["notes"] = [(s, du, (a + k) % size, (a + k) // size) for (s, du, _d, _o), a in zip(c["notes"], idx)]
    out["id"] = f"{c['id']}{k:+d}"
    return out


# ----------------------------------------------------------------------------- octave: one shift per voice

def _pitches(c: dict, key_pc: int, voice: str, chords) -> tuple:
    """(subset size, anchors, subsets) of a cell as ``harmony.cell_to_midi`` will place it: one anchor and
    one subset for a key-relative cell, one of each per chord for a chord-relative one."""
    subset = _subset(c)
    size = len(subset)
    if c["rel"] == "key" or not chords:
        anchors = [H.cell_anchor(key_pc, voice)]
        subs = [subset]
    else:
        anchors = [H.cell_anchor(key_pc, voice, ch) for ch in chords]
        subs = [H.CHORD_PENT[ch[1]] for ch in chords]
    return size, anchors, subs


def voice_shift(cells: list, key_pc: int, voice: str, lo: int, hi: int, chords=()) -> int:
    """ONE octave shift for the cells a voice plays, so that the group lies inside the instrument
    (``harmony.INSTRUMENTS[voice]`` cut to the patch range ``lo`` .. ``hi``) and nearest its centre.
    ``chords`` = the (root, quality) pairs a chord-relative cell will meet. A cell that still leaves the
    range moves one octave as a whole. Sets "shift" and "lim" (the subset indices that stay in range) on
    every cell and returns the shift."""
    spec = H.INSTRUMENTS[voice]
    lo, hi = max(spec["lo"], lo) + MARGIN, min(spec["hi"], hi) - MARGIN
    centre = min(hi, max(lo, spec["centre"]))
    ext = []
    for c in cells:
        size, anchors, subs = _pitches(c, key_pc, voice, chords)
        _sz, idx = _abs(c)
        for a0, sub in zip(anchors, subs):
            ext += [a0 + sub[a % size] + 12 * (a // size) for a in idx]
    p_lo, p_hi = min(ext), max(ext)

    def cost(s):
        over = max(0, lo - (p_lo + 12 * s)) + max(0, (p_hi + 12 * s) - hi)
        return (over, abs((p_lo + p_hi) / 2.0 + 12 * s - centre))

    shift = min(range(-4, 5), key=cost)
    for c in cells:
        size, anchors, subs = _pitches(c, key_pc, voice, chords)
        _sz, idx = _abs(c)

        def out(d):          # how far the cell, moved d octaves, lies outside the range
            p = [a0 + 12 * (shift + d) + sub[a % size] + 12 * (a // size) for a0, sub in zip(anchors, subs) for a in idx]
            return max(0, lo - min(p)) + max(0, max(p) - hi)

        d = min((0, -1, 1), key=lambda d: (out(d), abs(d)))
        if d:                # a cell that leaves the instrument at the group's octave moves one octave as a whole
            c["notes"] = [(s, du, dg, o + d) for s, du, dg, o in c["notes"]]
            _sz, idx = _abs(c)
        a_lo, a_hi = min(idx), max(idx)

        def fits(a):
            return all(lo <= a0 + 12 * shift + sub[a % size] + 12 * (a // size) <= hi for a0, sub in zip(anchors, subs))

        while a_lo - 1 >= min(idx) - size and fits(a_lo - 1):
            a_lo -= 1
        while a_hi + 1 <= max(idx) + size and fits(a_hi + 1):
            a_hi += 1
        c["shift"], c["lim"] = int(shift), (a_lo, a_hi)
    return int(shift)


# ----------------------------------------------------------------------------- themes of a track

def hook_shape(hook: dict) -> tuple:
    """Compare a hook's rhythm and contour independently of key and patch."""
    _, degrees = _abs(hook)
    return tuple((n[0], n[1], d - degrees[0]) for n, d in zip(hook["notes"], degrees))


def compose(t, ranges: dict, attempt: int = 0) -> dict:
    """The lead material of one track -> {"hook", "answer", "fill", "topline", "theme_b": {"hook", "answer"}}.
    ``ranges`` = {"hook": (lo, hi), "answer": (lo, hi), "top": (lo, hi)}: MIDI range of each voice's patch.
    Reads the track's key, mode, progression, style, mood and voices; the themes are chord-relative on
    progressions of planed chords (``CHORD_REL_DEVS``) that leave both instruments room for a theme, and
    key-relative everywhere else."""
    g = grammar(t.style.key)
    key = ("motif", t.seed, t.index, t.style.key, t.mood.key)
    rng = rng_for(*key, attempt) if attempt else rng_for(*key)
    w = LEAD_W[g]
    minor = t.mode in ("aeolian", "dorian", "phrygian")
    prog = t.prog["prog"]
    per_bar = [(r, q) for r, q, b in prog for _ in range(b)]                 # written chord of every bar of the loop
    chords = sorted(set(per_bar))
    hv = t.hook_voice if t.hook_voice in H.INSTRUMENTS else "bell"
    av = t.answer_voice if t.answer_voice in H.INSTRUMENTS else "bell"
    tag = f"g{t.seed}.{t.index}"

    def room(voice, rg, planed):
        """The widest a cell of this voice may be and still fit its instrument in one octave shift or another
        (``planed``: the cell moves with the chords, so their spread comes off as well). Under 5 there is no
        room for a theme."""
        sp = H.INSTRUMENTS[voice]
        width = min(sp["hi"], rg[1]) - max(sp["lo"], rg[0]) - 2 * MARGIN - 11     # 11: an octave shift is coarse
        if planed:
            a = [H.cell_anchor(t.tonic, voice, ch) for ch in chords]
            width -= max(a) - min(a) + 1
        return min(15, width)

    # planed chords carry a theme with them, unless they move so far apart that an instrument has no room left for
    # one: such a track gets its themes in the key, like every other
    chord_rel = bool(set(t.prog["dev"]) & CHORD_REL_DEVS) and \
        min(room(hv, ranges["hook"], True), room(av, ranges["answer"], True)) >= 5
    if chord_rel:
        # planed chords: the theme is written on the first chord's five notes and moves in parallel with them
        scale, rel = "chord_pent", "chord"
        subset = list(H.CHORD_PENT[per_bar[0][1]])
        ctx = [(set(x % 12 for x in H.QUALITIES[q]), set(H.AVOID[H.FAMILY[q]]) - set(x % 12 for x in H.QUALITIES[q]))
               for _r, q in per_bar[:2]]
        # a chord-relative theme meets its chords as the pads play them: as written, thinned or enriched (colour 0..5)
        dev = t.prog["dev"]
        met = sorted(set(chords) | {(r, H.colour_at(r, q, t.mode, lv, dev)) for r, q in chords for lv in range(6)})
    else:
        sub = {s: SUBSET_W.get(s, 0.15 + 0.25 * t.style.jazz) for s in H.SUBSETS_FOR_MODE[t.mode]}
        scale, rel = pick(rng, sub), "key"
        subset = H.MELODY_SUBSETS[scale]
        ctx = [_tones(ch) for ch in per_bar[:2]]
        met = chords
    h_room, a_room = max(5, room(hv, ranges["hook"], chord_rel)), max(5, room(av, ranges["answer"], chord_rel))
    # rhythm: bar 1, and a second bar that is bar 1 with one edit or a thinner bar of its own
    two = float(rng.random()) < P_TWO_BARS
    n1 = min(6, max(2 if two else 3, pick(rng, N_LEAD[g]) + MOOD_SHIFT.get(t.mood.key, 0)))
    push = PUSH + 1                               # a theme may end on a pushed note
    for _ in range(8):
        r1 = rhythm(rng, n1, w, hi=16 if two else push)
        if r1 and r1[0] <= 3:
            break
    else:
        r1 = sorted(set([0] + r1[1:]))
    if two:
        r2 = mutate(rng, r1, w, hi=push) if float(rng.random()) < 0.6 else rhythm(rng, max(2, n1 - 1), w, hi=push)
        r2 = r2[:n1] or [0, 6]
        if len(r1) + len(r2) < 4:
            r2 = sorted(set(r2) | {6, 10})[:3]
    else:
        r2 = mutate(rng, r1, w, hi=push) or list(r1)

    def thin(on):
        on = [s for s in on if s < push]
        return (on if len(on) <= 2 else sorted(on[:1] + on[2:])) or [0]

    hook = cell(rng, tag + "h", "hook", scale, [r1, r2] if two else [r1], subset, ctx, rel=rel, span_max=h_room)
    size, hidx = _abs(hook)
    # the answer: thinner, from the hook's last pitch, ending at home
    ans = cell(rng, tag + "a", "answer", scale, [thin(r2), thin(mutate(rng, r1, w, hi=push))] if two else [thin(r2)],
               subset, ctx, start=hidx[-1], rel=rel, span_max=a_room)
    # the second theme: opens with the hook's second-bar rhythm, two subset steps above the hook's first note
    # and with the contour mirrored: where the hook comes down, it goes up
    up = hidx[-1] < hidx[0]
    b1 = r2 if (r2 and r2[0] <= 6) else sorted(set([0] + list(r2)))
    rb = [b1, mutate(rng, r1, w, hi=push) or thin(r1)] if two else [mutate(rng, b1, w, hi=push) or b1]
    short = 3 - sum(len(on) for on in rb)
    if short > 0:                                 # a theme has three notes at least
        rb[-1] = sorted(rb[-1] + [s for s in (6, 10, 0) if s not in rb[-1]][:short])
    hook_b = cell(rng, tag + "H", "hook", scale, rb, subset, ctx, start=min(size + 1, hidx[0] + 2),
                  down=0.35 if up else 0.7, rel=rel, span_max=h_room)
    ans_b = cell(rng, tag + "A", "answer", scale, [thin(r1), thin(r2)] if two else [thin(r1)], subset, ctx,
                 start=_abs(hook_b)[1][-1], rel=rel, span_max=a_room)
    # the fill and the slow top line are key-relative on every track, as the written ones are; the fill closes a
    # phrase, so it is written against the chord of the loop's last bar
    fscale = scale if rel == "key" else ("min_pent" if minor else "maj_pent")
    fsub = H.MELODY_SUBSETS[fscale]
    fill = cell(rng, tag + "f", "fill", fscale, [rhythm(rng, int(rng.integers(3, 5)), w, lo=8, near=0.6)], fsub,
                [_tones(per_bar[-1])], start=(hidx[0] + 1) if rel == "key" else None,
                span_max=max(5, room(hv, ranges["hook"], False)))
    ms = H.MELODY_SUBSETS[t.mode]
    good = set(H.MODE_COLOUR[t.mode]["sustain"]) | {0, 7, 3 if minor else 4}
    a = None
    if rel == "key":
        # the top line starts on the theme's longest note where that is a colour tone of the mode
        _s0, _du0, d0, _o0 = max(hook["notes"], key=lambda n: n[1])
        pc0 = subset[d0] % 12
        if pc0 in good and pc0 in ms:
            a = ms.index(pc0)
    if a is None:
        a = pick(rng, {i: 1.0 for i in range(len(ms) + 2) if ms[i % len(ms)] in good})
    t_room = max(5, room("pad_top", ranges["top"], False))

    def pitch(i):
        return ms[i % len(ms)] + 12 * (i // len(ms))

    top, at, heard = [], 0, []                   # 2-4 long notes that move by a step or two and stay inside t_room
    for _ in range(int(rng.integers(2, 5))):
        du = int(rng.choice([16, 16, 24, 32, 8]))
        if at + du > 64:
            break
        top.append((at, du, a % len(ms), a // len(ms)))
        heard.append(pitch(a))
        at += du
        step = [b for b in (a - 2, a - 1, a + 1, a + 2) if 0 <= b <= len(ms) + 1 and ms[b % len(ms)] in good
                and max(heard + [pitch(b)]) - min(heard + [pitch(b)]) <= t_room] or [a]
        a = step[int(rng.integers(len(step)))]
    topline = {"id": tag + "t", "name": tag + "t", "bars": 4, "rel": "key", "scale": t.mode, "role": "pad-top-line",
               "mood": [], "modes": ["any"], "inst": ["pad_top"], "notes": top}
    # one octave per voice; the fill plays on the hook's instrument and lies in its octave
    if av == hv and tuple(ranges["answer"]) == tuple(ranges["hook"]):
        voice_shift([hook, hook_b, ans, ans_b, fill], t.tonic, hv, *ranges["hook"], met)
    else:
        voice_shift([hook, hook_b, fill], t.tonic, hv, *ranges["hook"], met)
        voice_shift([ans, ans_b], t.tonic, av, *ranges["answer"], met)
    voice_shift([topline], t.tonic, "pad_top", *ranges["top"], met)
    return {"hook": hook, "answer": ans, "fill": fill, "topline": topline, "theme_b": {"hook": hook_b, "answer": ans_b}}


# ----------------------------------------------------------------------------- arp, comp

def arp(rng, pid: str, dense: bool) -> dict:
    """An arpeggio in the shape of ``harmony.ARP_PATTERNS``: 3-5 onsets per bar, or 6-12 when ``dense``;
    a shape over the chord's five notes; often a second bar that turns the first round."""
    for _ in range(12):
        if float(rng.random()) < 0.5:
            on = list(pick(rng, ARP_GRID))
            for _edit in range(int(rng.integers(0, 3))):
                on = mutate(rng, on, ARP_W)
        else:
            on = rhythm(rng, int(rng.integers(6, 11)) if dense else int(rng.integers(3, 6)), ARP_W, near=0.5)
        if (len(on) >= 6) == dense and 3 <= len(on) <= 12:
            break
    else:
        on = [0, 2, 4, 6, 8, 10, 12, 14] if dense else [0, 3, 6, 9, 12]
    shape = pick(rng, ARP_SHAPE)
    n = len(on)
    p0 = int(rng.integers(5))
    if shape == "up":
        seq = [(p0 + k) % 5 for k in range(n)]
    elif shape == "down":
        seq = [(p0 - k) % 5 for k in range(n)]
    elif shape == "wave":
        tri = [0, 1, 2, 3, 4, 3, 2, 1]
        seq = [tri[(p0 + k) % 8] for k in range(n)]
    elif shape == "pedal":
        seq = [4 if k % 2 == 0 else (p0 + k // 2) % 4 for k in range(n)]
    else:
        seq, a = [], p0
        for k in range(n):
            seq.append(a)
            a = min(4, max(0, a + int(rng.choice([-2, -1, -1, 1, 1, 2]))))
    lift = int(rng.integers(n)) if float(rng.random()) < 0.35 else -1      # one note an octave up

    def bar(seq_, off):
        out = []
        for k, (s, i) in enumerate(zip(on, seq_)):
            gap = (on[k + 1] if k + 1 < n else 16) - s
            vel = 0.9 if s == 0 else (0.8 if s % 4 == 0 else 0.7)
            out.append((off + s, min(gap, 4), i, 1 if k == lift else 0, vel))
        return out

    notes, bars = bar(seq, 0), 1
    if float(rng.random()) < 0.6:                 # a second bar: the first one turned round or started elsewhere
        seq2 = seq[::-1] if float(rng.random()) < 0.5 else seq[1:] + seq[:1]
        notes, bars = notes + bar(seq2, 16), 2
    return {"id": pid, "name": f"{shape}_{n}", "bars": bars, "mood": [], "notes": notes}


def comp(rng, pid: str, n: int | None = None) -> dict:
    """A comping rhythm in the shape of ``harmony.COMP_PATTERNS``: ``n`` hits per bar (or a draw from
    ``N_COMP``), the first of a bar the whole chord; often a second bar that is the first with one edit."""
    n = n or pick(rng, N_COMP)

    def bar(on, off):
        out = []
        for k, s in enumerate(on):
            gap = (on[k + 1] if k + 1 < len(on) else 16) - s
            du = min(gap, 8) if float(rng.random()) < 0.7 else min(gap, 2)
            out.append((off + s, max(1, du), "all" if k == 0 else pick(rng, COMP_PART), 0.85 if k == 0 else 0.7))
        return out

    on = rhythm(rng, n, COMP_W)
    hits, bars = bar(on, 0), 1
    if float(rng.random()) < 0.6:
        hits, bars = hits + bar(mutate(rng, on, COMP_W) or on, 16), 2
    return {"id": pid, "name": pid, "bars": bars, "mood": [], "hits": hits}


def figures(t) -> dict:
    """Arpeggios and comping rhythms of one track -> {"arp_lo", "arp_hi", "comp_pat", "comp_alt"}."""
    r = rng_for("motif.fig", t.seed, t.index, t.style.key, t.mood.key)
    tag = f"g{t.seed}.{t.index}"
    out = {"arp_lo": arp(r, tag + "al", False), "arp_hi": arp(r, tag + "ah", True), "comp_pat": comp(r, tag + "k")}
    out["comp_alt"] = comp(r, tag + "K", max(2, len([h for h in out["comp_pat"]["hits"] if h[0] < 16])))
    return out


# ----------------------------------------------------------------------------- bass: written bars, newly joined

def bass(rng, pid: str, like: dict, npb: tuple) -> dict:
    """A 2-bar line of the same kind as the written pattern ``like``: ITS first bar, the second bar of
    another written line of its first tag, then at most one small change to that second bar. Every bar
    keeps a hand-written groove; what is new is the pairing. ``npb`` = the notes per bar the line may
    have. Returns ``like`` itself where nothing fits."""
    tag = like["tags"][0]
    one = [n for n in like["notes"] if n[0] < 16]
    pool = [p for p in H.BASS_PATTERNS if p["tags"][0] == tag and p is not like and p["id"] != like["id"]
            and any(n[0] >= 16 for n in p["notes"])]
    if not pool or not one or not any(n[0] >= 16 for n in like["notes"]):
        return like
    tok = {}                                                            # tokens the kind uses off the downbeat
    for p in pool + [like]:
        for s, _ln, ref, _sl, _v in p["notes"]:
            if s % 16 and ref in BASS_SAFE:
                tok[ref] = tok.get(ref, 0) + 1
    for _ in range(12):
        y = pool[int(rng.integers(len(pool)))]
        two = [[s - 16, ln, ref, sl, v] for s, ln, ref, sl, v in y["notes"] if s >= 16]
        r = float(rng.random())
        if r < 0.25 and len(two) > 2:                                   # move one later onset by a step or two
            k = 1 + int(rng.integers(len(two) - 1))
            s = two[k][0] + int(rng.choice([-2, -1, 1, 2]))
            taken = {n[0] for n in two} - {two[k][0]}
            if 0 < s < 16 and s not in (4, 12) and not ({s - 1, s, s + 1} & taken):
                two[k][0] = s
                two.sort()
        elif r < 0.40 and len(two) > 2:                                 # leave one out
            two.pop(1 + int(rng.integers(len(two) - 1)))
        for n in two[1:]:                                               # a new passing or turning note
            if n[2] in BASS_SAFE and n[2] not in ("R", "8") and float(rng.random()) < 0.25:
                n[2] = pick(rng, tok) if tok else n[2]
        if two[-1][0] >= 8 and float(rng.random()) < 0.35:
            two[-1][2] = pick(rng, BASS_TURN)
        for k, n in enumerate(two):                                     # no note runs into the next one
            end = two[k + 1][0] if k + 1 < len(two) else 16
            n[1] = max(1, min(n[1], end - n[0]))
        first = [(s, min(ln, 16 + two[0][0] - s), ref, sl, v) for s, ln, ref, sl, v in one]
        notes = first + [(n[0] + 16, n[1], n[2], n[3], n[4]) for n in two]
        if npb[0] <= len(notes) / 2.0 <= npb[1]:
            return {"id": pid, "name": f"{like['name']}+{y['name']}", "tags": list(like["tags"]), "notes": notes,
                    "like": like["id"]}
    return like


def _phrase_bass(t, line, pid):
    """Rephrase both halves around the opening hit and the two-step's kick.

    The first note determines which drops can sit under this line. The rest
    keep their pitch order but can lean a sixteenth either side of the beat.
    """
    rng = rng_for("bass.pocket", t.seed, t.index, t.style.key, t.mood.key, pid)
    notes = line["notes"]
    made = [notes[0]]
    for i, (s, length, ref, slide, vel) in enumerate(notes[1:], 1):
        end = notes[i + 1][0] if i + 1 < len(notes) else 32
        before = made[-1][0] + made[-1][1]
        # Two-step kick pulses stay put. Passing notes favour the offbeats.
        if s <= 4:
            made.append(notes[i])  # keep a connected first beat for the sub-drop check
            continue
        if s % 16 not in (0, 10) and not slide:
            weights = {k: (3 if k % 4 == 2 else 2 if k % 2 else 1)
                       for k in (s - 1, s, s + 1) if before <= k < end - 1 and k // 16 == s // 16
                       and k % 16 not in (0, 4, 12)}
            if weights:
                s = pick(rng, weights)
        length = min(end - s, max(1, length + pick(rng, {-1: 1, 0: 3, 1: 1})))
        emphasis = 1.0 if s % 16 in (0, 10) else float(rng.uniform(.9, 1.04))
        made.append((s, length, ref, min(slide, length), round(min(1., vel * emphasis), 2)))
    return dict(line, id=pid, like=line.get("like", line["id"]), notes=made)


def bass_lines(t) -> dict:
    """New bass lines for the three slots of a track -> {"bass_light", "bass_main", "bass_alt"}, without
    the slots the track leaves empty. Rephrase the rhythm even where no other second bar fits.
    Two slots on one written line share one new line."""
    r = rng_for("motif.bass", t.seed, t.index, t.style.key, t.mood.key)
    tag = f"g{t.seed}.{t.index}"
    slots = [(name, lv, getattr(t, name)) for name, lv in (("bass_light", 2), ("bass_main", 3), ("bass_alt", 3))
             if getattr(t, name) is not None]
    npb = {}                                         # written id -> notes per bar that suit every slot it sits in
    for _name, lv, like in slots:
        n_like = len(like["notes"]) / 2.0
        lo, hi = H.ENERGY_LAYERS[lv]["bass_npb"]
        lo, hi = min(lo, n_like), max(hi, n_like)    # what the written line does is always allowed
        was = npb.get(like["id"], (lo, hi))
        npb[like["id"]] = (max(was[0], lo), min(was[1], hi))
    out, made = {}, {}
    for name, _lv, like in slots:
        if like["id"] not in made:                   # two slots on one written line stay on one line
            pid = tag + "b" + name[5]
            made[like["id"]] = _phrase_bass(t, bass(r, pid, like, npb[like["id"]]), pid)
        out[name] = made[like["id"]]
    return out


# ----------------------------------------------------------------------------- development over the track

def plan(t) -> dict:
    """{(section index, 8-bar block): (label, scheme id, last slot)} for the main sections of the track in
    which the lead plays: one whose keys are off, or at half level on a track that does not feature its
    hook, has no lead (``parts._lead_plan``) and no plan, and counts like a build or a breakdown: the first
    block the lead plays after it is an "A".
    label: "A" theme as written | "A'" theme, one variation | "B" second theme | "B'" | "R" the lead rests.
    scheme id: a key of ``harmony.PHRASE_SCHEMES``, drawn per 16 bars. last slot: "" | "fill" | "var",
    what the fourth slot of the second 8 bars turns into."""
    rng = rng_for("motif.plan", t.seed, t.index, t.style.key, t.mood.key)
    by = {s["id"]: s for s in H.PHRASE_SCHEMES}
    out, prev, was_main = {}, None, False
    for sec in t.secs:
        on = sec.on["keys"]
        if sec.role not in MAIN or on <= 0.0 or (on < 1.0 and t.feature != "hook"):
            was_main = False
            continue
        allowed = [by[i] for i in (H.ENERGY_LAYERS[sec.level]["phrase"] or ["statement_tail"])]
        sch = None
        for k in range((sec.bars + 7) // 8):
            if prev is None or (k == 0 and not was_main):
                lab = "A"                                  # the theme opens the track and every return of the lead
            else:
                tr = dict(TRANS[prev])
                if k == 0:
                    tr.pop("R", None)                      # a section never opens without its lead
                lab = pick(rng, tr)
            if k % 2 == 0:
                sch = pick(rng, {s["id"]: s["w"] for s in allowed})
            last = "" if k % 2 == 0 else pick(rng, LAST_SLOT)
            out[(sec.index, k)] = (lab, sch, last)
            prev = lab
        was_main = True
    return out


def block(t, sec_index: int, k: int) -> tuple:
    """One 8-bar block -> (label, slots, first hook, later hooks, answer). Slot 1 always states the block's
    theme as written; an A' or B' block plays ONE variation of it in its later hook slots. An "R" block
    comes back with the first theme: the caller decides whether the lead rests."""
    lab, sch, last = t.blocks.get((sec_index, k), ("A", None, ""))
    by = {s["id"]: s["slots"] for s in H.PHRASE_SCHEMES}
    slots = list(by.get(sch) or by["statement_tail"])
    if last == "fill" and slots[3] != "rest":
        slots[3] = "fill"
    elif last == "var" and slots[3] not in ("rest", "fill") and not slots[3].endswith("_var"):
        slots[3] += "_var"
    hook, ans = (t.theme_b["hook"], t.theme_b["answer"]) if lab[0] == "B" and t.theme_b else (t.hook, t.answer or t.hook)
    later = vary(hook, rng_for("motif.vary", t.seed, t.index, sec_index, k)) if lab.endswith("'") else hook
    return lab, tuple(slots), hook, later, ans


# ----------------------------------------------------------------------------- chord loops

_NUMERAL = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")
_DEGREE = ("1", "b2", "2", "b3", "3", "4", "#4", "5", "b6", "6", "b7", "7")
_VAMP = {"dorian": "dorian_vamp", "lydian": "lydian_vamp", "phrygian": "phrygian_vamp", "mixolydian": "mixolydian"}
_BARE = ("5", "sus2", "sus4")          # chords without a third


def _planed(row: dict) -> str:
    """The planing tag of a progression ("" where its chords are not one planed shape)."""
    return next((d for d in row["dev"] if d in PLANED), "")


def _plain(row: dict) -> bool:
    """Is this written progression one the grammar counts and writes over on its own? Not one that hangs on a
    device the counts cannot carry: a line cliche, a pedal or another written bass line, a single held chord (all
    tagged "pedal"), or a chromatic mediant between chords that are not planed."""
    dev = set(row["dev"])
    return not (dev & set(LOOP_KEPT) or "bass" in row or ("chromatic_mediant" in dev and not _planed(row)))


def kind(row: dict) -> str | None:
    """How a loop is written in place of this written progression, or None: it stays the written one.
        "grammar"  by the grammar of its mode, which counts the row as well
        "loose"    by the same grammar, though it does not count the row: one that moves from root to root and has
                   its line cliche as an ornament (not as its first device)
        "pedal"    the grammar's chords over the tonic held in the bass, for as long as the written row holds it
        "cliche"   a line cliche on a minor tonic chord, four stages of one length (``_cliche``)
    What stays written: one held chord, the pedal on the dominant, the lament bass, the two line cliches in major
    that leave the tonic for the subdominant, and the chromatic mediants between chords that are not planed."""
    if _plain(row):
        return "grammar"
    dev, prog, bass = row["dev"], row["prog"], row.get("bass")
    if "chromatic_mediant" in dev or len(prog) < 2:
        return None
    if "line_cliche" in dev:
        if len(prog) == 4 and all(r == 0 and b == prog[0][2] for r, _q, b in prog) and 3 in H.QUALITIES[prog[0][1]]:
            return "cliche"
        return "loose" if dev[0] != "line_cliche" and bass is None else None
    if "pedal" in dev and bass and bass[0] == 0 and all(x in (0, r) for x, (r, _q, _b) in zip(bass, prog)):
        return "pedal"
    return None


def writes(row: dict) -> bool:
    """Does a track that drew this written progression write a loop of its own in its place?"""
    return kind(row) is not None


def _around(seq) -> list:
    """Every chord of a loop with the one after it; the last is followed by the first, because the loop repeats."""
    seq = list(seq)
    return list(zip(seq, seq[1:] + seq[:1]))


def _mediant(prog) -> bool:
    """Two chords of one family, minor or major, in a row and a third apart: in a scale a third changes the family."""
    return any(H.FAMILY[q1] == H.FAMILY[q2] and H.FAMILY[q1] in ("minor", "major") and (r2 - r1) % 12 in (3, 4, 8, 9)
               for (r1, q1, _b1), (r2, q2, _b2) in _around(prog)[:len(prog) if len(prog) > 2 else 1])


def devices(mode: str, prog: list, planed: str = "") -> list:
    """The device tags a loop has earned, each by a property it really has (the tags of ``harmony.PROGRESSIONS``;
    the first one is what a B section must differ in). ``planed``: the planing tag the loop was written for; it
    carries the tag when it is one quality of that tag's family on two roots or more."""
    roots = [r for r, _q, _b in prog]
    fam = [H.FAMILY[q] for _r, q, _b in prog]
    pcs = {(r + x) % 12 for r, q, _b in prog for x in H.QUALITIES[q]}
    dev = [planed] if planed and len({q for _r, q, _b in prog}) == 1 and fam[0] == PLANED[planed] \
        and len(set(roots)) > 1 else []
    if _mediant(prog):
        dev.append("chromatic_mediant")
    if mode in _VAMP and H.MODE_COLOUR[mode]["char"] in pcs:
        dev.append(_VAMP[mode])
    if any(f1 in ("minor", "halfdim") and f2 in ("dominant", "sus") and (b - a) % 12 == 5
           for (a, f1), (b, f2) in _around(zip(roots, fam))):
        dev.append("jazz_ii_V")
    if any((a, b, c) == (8, 10, 0) for (a, b), (_b, c) in _around(_around(roots))):
        dev.append("bVI_bVII_i")
    if len(prog) == 2:
        dev.append("two_chord")
    if "sus" in fam:
        dev.append("sus")
    dev.append("diatonic_loop" if pcs <= set(H.MODES[mode]) else "modal_interchange")
    return dev


def _rn(prog: list, bass=None) -> str:
    """A loop in Roman numerals, as the song book notes its own (lower case for a chord with a minor third; "/1":
    over a bass note that is not its root, here the tonic)."""
    out = []
    for k, (r, q, b) in enumerate(prog):
        small = 3 in H.QUALITIES[q]
        num = _NUMERAL[r % 12].lower() if small else _NUMERAL[r % 12]
        tail = q[1:] if small and q.startswith("m") and not q.startswith("maj") else q
        over = "" if not bass or bass[k] == r else "/" + _DEGREE[bass[k]]
        out.append(num + tail + over + (f" ({b})" if b > 2 else ""))
    return " | ".join(out)


@functools.lru_cache(maxsize=None)
def _moves() -> dict:
    """How far a root moves to the next one, over every written loop: semitones upwards -> share."""
    n = {}
    for p in H.PROGRESSIONS:
        for (a, _q, _b), (b, _q2, _b2) in _around(p["prog"]):
            if a != b:
                n[(b - a) % 12] = n.get((b - a) % 12, 0.0) + 1.0
    tot = sum(n.values())
    return {k: v / tot for k, v in n.items()}


@functools.lru_cache(maxsize=None)
def _rhythms(bars: int) -> dict:
    """How long the chords of the written loops of ``bars`` bars last, one after another: (bars, ...) -> count."""
    n = {}
    for p in H.PROGRESSIONS:
        if p["bars"] == bars and len(p["prog"]) > 1 and _plain(p):
            pat = tuple(b for _r, _q, b in p["prog"])
            n[pat] = n.get(pat, 0.0) + 1.0
    return n


@functools.lru_cache(maxsize=None)
def _grammar(mode: str, hmood: str, flavour: str, planed: str) -> tuple:
    """What the written loops of one kind do, counted -> (first, hop, cols, turn, ends): how often a chord opens a
    loop, a root follows another, a root takes a quality, and a chord follows another; and the roots a loop ends and
    begins on, (last, first). The kind: the loops of ``mode``
    that ``_plain`` passes (not the two written without thirds: their bare chords are no model for a full one),
    or, with a planing tag, every loop that planes that chord, whatever its mode; of those only the roots count.
    A loop of the track's harmonic mood counts ``LOOP_MOOD`` times and one with a device its flavour leans on
    ``harmony.PROG_SAMPLING["device_boost"]`` times, as when a written loop is picked. The qualities
    ``harmony.MODE_COLOUR`` names for the tonic chord count once each."""
    boost = set(H.FLAVOURS[flavour]["device_boost"])
    first, hop, cols, turn, ends = {}, {}, {}, {}, set()
    for p in H.PROGRESSIONS:
        if _planed(p) != planed or (not planed and (p["mode"] != mode or not _plain(p) or
                                                    all(q in _BARE for _r, q, _b in p["prog"]))):
            continue
        w = (LOOP_MOOD if hmood in p["mood"] else 1.0) * (H.PROG_SAMPLING["device_boost"] if boost & set(p["dev"]) else 1.0)
        ch = [(r, "" if planed else q) for r, q, _b in p["prog"]]
        first[ch[0]] = first.get(ch[0], 0.0) + w
        ends.add((ch[-1][0], ch[0][0]))
        for a, b in _around(ch):
            cols.setdefault(a[0], {})
            cols[a[0]][a[1]] = cols[a[0]].get(a[1], 0.0) + w
            hop.setdefault(a[0], {})
            hop[a[0]][b[0]] = hop[a[0]].get(b[0], 0.0) + w
            turn.setdefault(a, {})
            turn[a][b] = turn[a].get(b, 0.0) + w
    if not planed and 0 in cols:
        for q in H.MODE_COLOUR[mode]["tonic_q"]:
            if q not in _BARE:
                cols[0][q] = cols[0].get(q, 0.0) + 1.0
    return first, hop, cols, turn, ends


def _chain(rng, n: int, mode: str, tabs: tuple, planed: str) -> list | None:
    """``n`` chords (root, quality) that go round: the first as the written loops open, each next one as they
    move on from the chord before, the last one only where a written loop leads from it back to the first root,
    because the loop repeats. A chord made of the mode's own notes may go wherever its root goes in any written
    loop, to any chord that stands there (``LOOP_NEW``), and now and then by a move the mode's loops do not make
    (``LOOP_STRAY``, the likelier the more common its interval). A chord with a note from outside the mode is
    there to lead somewhere (a dominant, a borrowed subdominant, a passing diminished chord): it goes only
    where a written loop takes it. None: the chain met a chord with no way on."""
    first, hop, cols, turn, _ends = tabs
    scale, moves = set(H.MODES[mode]), _moves()
    every = [(r, q) for r in cols for q in cols[r]]

    def share(c):
        return cols[c[0]][c[1]] / sum(cols[c[0]].values())

    def free(c):
        return bool(planed) or {(c[0] + x) % 12 for x in H.QUALITIES[c[1]]} <= scale

    def back(c, home):          # the share of a chord's ways on that lead to the root ``home``
        if free(c):
            ways = hop.get(c[0], {})
        else:
            ways = {}
            for (r, _q), x in turn.get(c, {}).items():
                ways[r] = ways.get(r, 0.0) + x
        return ways.get(home, 0.0) / (sum(ways.values()) or 1.0)

    opens = {}
    for (r, _q), x in first.items():
        opens[r] = opens.get(r, 0.0) + x
    out = [pick(rng, {c: first.get(c, 0.0) + LOOP_NEW * opens.get(c[0], 0.0) * share(c) for c in every})]
    for k in range(1, n):
        a = out[-1]
        seen, roots = turn.get(a, {}), hop.get(a[0], {})
        tot = sum(roots.values())
        w = {}
        for c in every:
            x = seen.get(c, 0.0)
            if free(a):
                x += (LOOP_NEW * roots.get(c[0], 0.0) + LOOP_STRAY * tot * moves.get((c[0] - a[0]) % 12, 0.0)) * share(c)
            if k == n - 1:
                x *= back(c, out[0][0])
            if x > 0.0 and c != a:
                w[c] = x
        if not w:
            return None
        out.append(pick(rng, w))
    return out


def _cliche(seed: dict, rng) -> tuple:
    """A line cliche in place of a written one -> (chords, device tags, bass or None): the tonic's chord held
    while one inner voice moves by a semitone from stage to stage, four stages that fill the loop. Drawn: which
    of the written lines it is, chord for chord as that one is spelt (down from the octave with or without the
    ninth, up from the fifth), and whether it runs forwards or backwards, towards the plain chord instead of
    away from it. The bass holds the tonic; the one written loop that takes its line into the bass keeps that
    bass where the new chords are its own (over other chords the pads would have to leap)."""
    rows = [p for p in H.PROGRESSIONS if kind(p) == "cliche"]
    quals = [q for _r, q, _b in rows[int(rng.integers(len(rows)))]["prog"]]
    if float(rng.random()) < 0.5:
        quals.reverse()
    bass = list(seed["bass"]) if "bass" in seed and quals == [q for _r, q, _b in seed["prog"]] else None
    return [(0, q, seed["bars"] // 4) for q in quals], ["line_cliche", "descending_bass" if bass else "pedal"], bass


@functools.lru_cache(maxsize=None)
def _over(key: int, root: int, quality: str, mode: str) -> bool:
    """True if the chord can stand over the tonic held in the sub of a track in ``key``: at every colour level the
    pads and the keys have a voicing of it that keeps the low-interval limits against that sub note (where there
    is none, ``harmony.voicing_candidates`` gives the voicings that break them)."""
    subs = {H.sub_slot(key % 12, low) for low in (None, 26)}
    subs |= {x + 12 for x in subs if x < H.SUB_OCTAVE_CHECK}
    for level in range(6):
        q = H.colour_at(root, quality, mode, level, ())
        for kind in ("pad", "keys"):
            # Voice leading is free to select any of the returned voicings.
            choices = H.voicing_candidates(key, root, q, kind, 0)
            if not choices or any(not H.lil_ok([x] + notes) for notes in choices for x in subs):
                return False
    return True


def chords(t, avoid: tuple = ()) -> tuple | None:
    """A chord loop for the track in place of the written one it drew -> (loop, B section) or None (the track
    keeps what it drew: nothing fit in twelve draws). The written loop stays the measure of the new one: its
    mode, moods and length, and whether its chords are one planed shape (planed chords carry chord-relative
    themes, and the track's instruments were drawn for them) or have no thirds. What is drawn: how long each
    chord lasts, from the written loops of that length (``LOOP_PACE``), and the chords, from the grammar of
    the mode (``_grammar``, ``_chain``). A loop is turned down and drawn again when it is the same thing
    twice (a shorter loop under a longer name) or a chord twice running (the last and the first count: the loop
    repeats), when a chord that only leads on is held for more than two bars, when it never comes to the tonic's
    root (the sub drops and the themes rest there), when no chord sounds the mode's characteristic tone
    (``harmony.MODE_COLOUR``), when chords that are not planed step a chromatic mediant (themes in the key
    would not follow it), or when its roots are ``avoid`` (those of the track before). B section: a written
    loop that ``harmony.b_section_candidates`` finds for the new one, or None. ``loop`` has the keys of a row
    of ``harmony.PROGRESSIONS`` and an id no row has.
    The written loop also says how the new one is made (``kind``). A line cliche is written by ``_cliche``. Over a
    tonic pedal the chords are the grammar's and the bass holds the tonic under them for as many bars as in the
    written loop, then goes with the roots: the new loop has a "bass" list, as a written pedal has, at least one
    chord under the pedal is not the tonic's, none sounds the semitone above the held note (nor the one below
    it, unless the mode has that note), and each has pad and keys voicings that keep the low-interval limits over
    the held sub in the track's key (``_over``)."""
    seed = t.prog
    mode, bars, planed = seed["mode"], int(seed["bars"]), _planed(seed)
    bare = all(q in _BARE for _r, q, _b in seed["prog"])
    how = kind(seed)
    # the kinds that are new each draw from a stream of their own; the grammar's stream is the one it always was
    rng = rng_for("motif.chords", t.seed, t.index, t.style.key, *(() if how == "grammar" else (how,)))

    def done(prog, dev, bass=None):
        loop = {"id": f"g{t.seed}.{t.index}c", "mode": mode, "bars": bars, "prog": prog, "mood": list(seed["mood"]),
                "dev": dev, **({"bass": bass} if bass else {}), "rn": _rn(prog, bass)}
        bc = H.b_section_candidates(loop)
        b = None
        if bc:
            pid, shift = bc[int(rng.integers(len(bc)))]
            b = (next(p for p in H.PROGRESSIONS if p["id"] == pid), int(shift))
        return loop, b

    if how == "cliche":
        return done(*_cliche(seed, rng))
    # bars the written loop holds the tonic in the bass under its chords, from its first bar
    hold = 0
    for x, (_r, _q, b) in zip(seed["bass"] if how == "pedal" else (), seed["prog"]):
        if x != 0:
            break
        hold += b
    tabs = _grammar(mode, t.hmood, t.flavour, planed)
    pace = LOOP_PACE.get(grammar(t.style.key), 1.0)
    pats = {pat: w * (pace if bars / len(pat) <= 2.5 else 1.0) for pat, w in _rhythms(bars).items()}
    if not pats or not tabs[0]:
        return None
    scale = set(H.MODES[mode])
    for _ in range(12):
        durs = pick(rng, pats)
        n = len(durs)
        chain = _chain(rng, n, mode, tabs, planed)
        if chain is None:
            continue
        # where the loop rests: the chords go round, so they may begin with any of them. They begin where the tonic
        # gets a longest chord of the rhythm, as in the written loops; of the ways to do that, where the last
        # chord goes back to the first as a written loop of the kind ends and begins, or at least as one moves on
        # (if none does, the loop is drawn again); then as they were drawn
        hop, ends = tabs[1], tabs[4]
        turns = [k for k in range(n) if chain[k][0] in hop.get(chain[k - 1][0], ()) and
                 (min(durs) == max(durs) or any(chain[(i + k) % n][0] == 0 and b == max(durs) for i, b in enumerate(durs)))]
        if not turns:
            continue
        k = max(turns, key=lambda k: ((chain[k - 1][0], chain[k][0]) in ends, k == 0, tabs[0].get(chain[k], 0.0)))
        chain = chain[k:] + chain[:k]
        roots, quals = [r for r, _q in chain], [q for _r, q in chain]
        if tuple(roots) == tuple(avoid) or len(set(roots)) < 2 or 0 not in roots:
            continue
        if planed:
            quals = [seed["prog"][0][1]] * n
            # the shape moves by the nearest way from root to root (harmony.plane), and the repeat takes it back to
            # where it began in one move: no further than the written loops go there, a fifth
            if abs(sum((b - a + 6) % 12 - 6 for a, b in zip(roots, roots[1:]))) > 7:
                continue
        elif bare:          # a loop without thirds: every chord thinned as the pads thin it for a blend
            level = 0 if all(q == "5" for _r, q, _b in seed["prog"]) else 1
            quals = [H.colour_at(r, q, mode, level) for r, q in zip(roots, quals)]
            if any(q not in _BARE for q in quals):
                continue
        prog = [(r, q, b) for r, q, b in zip(roots, quals, durs)]
        if (n % 2 == 0 and prog[:n // 2] == prog[n // 2:]) or any(a[:2] == b[:2] for a, b in _around(prog)):
            continue
        # the chords and their lengths are drawn apart, so a chord that is there to lead somewhere (a diminished
        # one, or one with a note from outside the mode that is not the tonic's chord) can land on a long bar of
        # the rhythm: no written loop of the kinds written here holds one for more than two bars
        if not planed and any(b > 2 and (H.FAMILY[q] in ("halfdim", "dim") or
                                         (r and not {(r + x) % 12 for x in H.QUALITIES[q]} <= scale))
                              for r, q, b in prog):
            continue
        # ... and a half-diminished chord goes on to a dominant or home, as every written one does
        if any(H.FAMILY[a[1]] == "halfdim" and b[0] and H.FAMILY[b[1]] != "dominant" for a, b in _around(prog)):
            continue
        dev = devices(mode, prog, planed)
        if planed:
            if planed not in dev:
                continue
        elif "chromatic_mediant" in dev or not bare and \
                H.MODE_COLOUR[mode]["char"] not in {(r + x) % 12 for r, q, _b in prog for x in H.QUALITIES[q]}:
            continue
        if not hold:
            return done(prog, dev)
        under = [k for k in range(n) if sum(durs[:k]) < hold]
        # what rubs against a held tonic: the semitone above it, and the one below where the mode has not got it
        # (a dominant's leading tone). No written pedal has either over its bass
        rub = {1} | ({11} - scale)
        if all(roots[k] == 0 for k in under) or any(rub & {(roots[k] + x) % 12 for x in H.QUALITIES[quals[k]]} for k in under) \
                or not all(_over(t.tonic, roots[k], quals[k], mode) for k in under):
            continue
        # (the tag stands where the written loop has it: first, or behind the vamp of its mode)
        at = seed["dev"].index("pedal")
        return done(prog, dev[:at] + ["pedal"] + dev[at:], [0 if k in under else r for k, r in enumerate(roots)])
    return None
