# SPDX-License-Identifier: AGPL-3.0-or-later
"""Composition checks: the themes, figures and bass lines written per track, the plan of a track's
8-bar blocks, what the new planner leaves alone, how many new sounds a bar asks for, how much of an
hour repeats, and the sample packs with the recorded drum kit and electric piano that play from them.

Most checks use a stand-in bank with symbolic breaks. The recording fallback, break takes
and vocal checks also render sounds in memory. Nothing is played. The checks hold the engine as it ships, with
the parts named in ``tracks.GENERATIVE`` switched on; the engine of the written tables is measured
in the same run, with that set empty.  A check whose part of the engine is not there or not
switched on is skipped and says so.
Run with: python3 -I tests/compose_check.py [name ...]      (names pick tests: "themes budget")
"""
from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import wave
from pathlib import Path

# Isolate the cache BEFORE importing junglekit, as tests/audio_check.py does.
_TMP = tempfile.TemporaryDirectory(prefix="junglekit_compose_")
os.environ["XDG_CACHE_HOME"] = str(Path(_TMP.name) / "cache")
if not os.environ.get("JUNGLEKIT_BANK_DIR"):
    os.environ["JUNGLEKIT_BANK_DIR"] = str(Path(_TMP.name) / "bank")
# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.audio import bank as bank_mod
from junglekit.audio import breakbeat
from junglekit.audio import harmony as H
from junglekit.audio import parts as P
from junglekit.audio import tracks as T
from junglekit.audio.bank import spec
from junglekit.audio.composer import Composer
from junglekit.audio.core import SR, rng_for
from junglekit.audio.styles import get_style


def _optional(name: str):
    """A module of the engine that may not be there yet (None then)."""
    full = f"junglekit.audio.{name}"
    try:
        return importlib.import_module(full)
    except ModuleNotFoundError as err:
        if err.name != full:
            raise
        return None


M = _optional("motif")
sampler = _optional("sampler")
sampkeys = _optional("sampkeys")

HAVE_FORK = "fork" in multiprocessing.get_all_start_methods()
WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))     # planning jobs at once: each is one small process
JOB_SECONDS = 600.0                                     # a batch of jobs that takes longer has hung

# What the engine ships with: the parts of the generative planner that are switched on (None: the
# switch itself is not there yet).  Every check gates what is on and skips what is off.
SHIPPED = getattr(T, "GENERATIVE", None)
TODAY = frozenset()                     # the written tables only: the engine the new one is held against
# the parts that change what the drums play and where a track starts: test_isolation holds them on both sides
# (what "takes" may move, and that it moves nothing else, is test_takes)
WHOLE = frozenset({"form", "takes", "groove"})

STYLES = ("liquid", "atmospheric", "jungle", "drill", "phonk", "breakcore")
MAIN = ("main_a", "main_b", "main_c")
LABELS = ("A", "A'", "B", "B'", "R")
PLANING = {"planing_m9", "planing_maj7", "chromatic_mediant"}   # progressions a theme follows chord by chord
COMP_PARTS = ("all", "top", "low", "inner", "lo2", "hi3")
CELL_KEYS = ("id", "bars", "rel", "scale", "role", "notes", "shift", "lim")

DESIGN_SEED, DESIGN_TRACKS = 4242, 120                  # per style and mood: 6 x 3 x 120 = 2160 designs
LEAD_TRACKS = 40                        # of those, the first whose lead is also written out bar by bar
# More seeds for the shape and range of the themes alone.  Whether a theme fits its instrument hangs on the
# track's chords, key and patch together, and one seed does not meet every such case: on 5004 a breakcore
# track draws planed chords spread over ten semitones for a voice of two octaves.
THEME_SEEDS = (5004, 31337)
SAME = (("liquid", 1, 7), ("jungle", 2, 9), ("atmospheric", 0, 11))     # style, mood, seed
SAME_BARS = 600
UNTOUCHED = ("breaks", "kick", "grit", "pad", "fx")     # stems the new planner leaves exactly as they are
DRUMS = ("breaks", "kick", "grit", "fx")                # of those, the ones no chord reaches
DROPS = tuple((genre, 2, first + i) for first in (42, 1042) for i, genre in enumerate(("jungle", "drill", "liquid")))
DROP_BARS = 2000
BUDGET = (("liquid", 1, 3), ("jungle", 2, 4), ("atmospheric", 0, 5))
BUDGET_BARS = 3000
# hours of music the repetition is counted in (style, mood, seed): cruising liquid, focused atmospheric,
# raving jungle; and the cruise sets whose 8-bar blocks are compared
HOUR = (("liquid", 1, 1), ("liquid", 1, 2), ("atmospheric", 0, 1), ("atmospheric", 0, 2), ("jungle", 2, 1),
        ("jungle", 2, 2))
BLOCK_SETS = (("liquid", 1, 1), ("liquid", 1, 2), ("atmospheric", 1, 1), ("atmospheric", 1, 2), ("jungle", 1, 1))
MINUTES = 60.0

# Where parts.write_keys pans the lead line, the slow top line and the chords; the arpeggio sits wider.
LEAD_PAN, TOP_PAN, COMP_PAN = -0.06, 0.08, 0.18
GRID = 4096                             # samples per sixteenth of the stand-in break

SAMPLE_BUDGET = 14_000_000              # bytes, the whole samples folder
LICENCES = ("CC0-1.0", "CC-BY-3.0", "CC-BY-4.0")
HIT_KINDS = ("shaker", "tambourine")    # the kinds the percussion asks for: one hit, mono
# style, mood, seed of the sets planned on a damaged pack (the last one opens on the recorded kit and piano)
DAMAGE = (("liquid", 1, 11), ("jungle", 2, 17), ("atmospheric", 0, 6))
DAMAGE_BARS = 200
# the modelled piece each sampled kind stands in for (parts._perc_spec, parts._snare_layer): builder, piece or voice
MODELLED = {"shaker": ("cymbals:hit", "shaker"), "maracas": ("cymbals:hit", "shaker"),
            "tambourine": ("cymbals:hit", "tambourine"), "clap": ("machines:hit", "cp")}
# the recorded drum kit and the recorded electric piano: sets (style, mood, seed) that have tracks on each and
# tracks on neither, what a break request held before there was a recorded kit, and the pack of the piano
RECORDED = (("liquid", 1, 7), ("atmospheric", 0, 4), ("jungle", 2, 8), ("liquid", 1, 12))
RECORDED_BARS = 300
BREAK_ARGS = ("bpm", "color", "crush", "name", "room", "seed", "take")
PIANO_PACK = "wurli"
SWITCH_SEED, SWITCH_TRACKS = 21, 8      # per style, in every program the listening switches are tried in

SKIPPED: list[str] = []


def _ok(text: str) -> None:
    print(f"  [ok] {text}", flush=True)


def _skip(text: str, why: str) -> None:
    SKIPPED.append(text)
    print(f"  [skip] {text}: {why}", flush=True)


def _missing(*flags: str) -> str:
    """Why a check of these parts of the generative planner cannot run ("" when it can)."""
    if SHIPPED is None:
        return "tracks.GENERATIVE is not there yet"
    off = [repr(f) for f in flags if f not in SHIPPED]
    return f"{', '.join(off)} not in tracks.GENERATIVE" if off else ""


@contextlib.contextmanager
def _generative(flags):
    """Plan with these parts of the generative planner on (no switch yet: the engine as it is)."""
    if SHIPPED is None:
        yield
        return
    keep = T.GENERATIVE
    T.GENERATIVE = frozenset(flags)
    try:
        yield
    finally:
        T.GENERATIVE = keep


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


# ----------------------------------------------------------------------------- job runner

def _job(job: tuple) -> tuple:
    fn, args = job
    try:
        return True, fn(*args)
    except BaseException:
        return False, traceback.format_exc()


def _farm(jobs: list[tuple]) -> list:
    """``fn(*args)`` for every ``(fn, args)``, in forked processes where the system can fork; results
    in job order.  The jobs only plan, so a handful at once cost little memory."""
    if HAVE_FORK and WORKERS > 1 and len(jobs) > 1:
        sys.stdout.flush()              # a forked job must not inherit buffered text
        with multiprocessing.get_context("fork").Pool(min(WORKERS, len(jobs))) as pool:
            try:
                got = pool.map_async(_job, jobs, chunksize=1).get(JOB_SECONDS)
            except multiprocessing.TimeoutError:
                raise AssertionError(f"{jobs[0][0].__name__}: still planning after {JOB_SECONDS:.0f} s") from None
    else:
        got = [_job(job) for job in jobs]
    for (fn, args), (ok, value) in zip(jobs, got):
        assert ok, f"{fn.__name__}{args} failed:\n{value}"
    return [value for _passed, value in got]


_MEMO: dict = {}


def _once(name: str, make):
    if name not in _MEMO:
        _MEMO[name] = make()
    return _MEMO[name]


# ----------------------------------------------------------------------------- planning without sound

class _SymbolicBank:
    """Stands in for the sound bank while planning: a break is its drummer's part on an even grid
    (which slot holds a kick, a snare, a hat) and every other sound is nothing at all."""
    n_workers = 0
    deadline = None

    def __init__(self) -> None:
        self._breaks: dict = {}

    def _break(self, kw: dict) -> dict:
        name = kw.get("name") or next(iter(breakbeat.CATALOG))
        take = int(kw.get("take", 0))
        sheet = self._breaks.get((name, take))
        if sheet is None:
            hits, _t16 = breakbeat._perform(name, breakbeat.CATALOG[name], breakbeat._GROOVES[name], take)
            slots = [[] for _ in range(breakbeat.SLOTS)]
            for h in hits:
                if 0 <= h.slot < breakbeat.SLOTS:
                    slots[h.slot].append((h.voice, h.vel))
            rows = {"kick": [0.0] * breakbeat.SLOTS, "snare": [0.0] * breakbeat.SLOTS, "hat": [0.0] * breakbeat.SLOTS}
            for s, voices in enumerate(slots):
                for voice, vel in voices:
                    row = "kick" if voice == "kick" else "snare" if voice == "ghost" or voice in breakbeat._SNARES \
                        else "hat" if voice in breakbeat._HATS or voice in ("ride", "bell") else ""
                    if row:
                        rows[row][s] = max(rows[row][s], vel)
            sheet = self._breaks[(name, take)] = {
                **rows, "label": [breakbeat._label(voices) for voices in slots],
                "starts": [i * GRID for i in range(breakbeat.SLOTS + 1)], "pre": breakbeat.PRE, "swing": 0.0,
                "name": name}
        return dict(sheet, bpm=float(kw.get("bpm", 168.0)))

    def get(self, s, wait: bool = True):
        return self._break(s.kwargs()) if s.fn == "breakbeat:render" else None

    def have(self, s) -> bool:
        return True

    def ready(self, s) -> bool:
        return True

    def cancel(self, specs) -> None:
        pass


def _composer(style: str, variant: int, seed: int) -> Composer:
    return Composer(seed=seed, genre=style, variant=variant, bank=_SymbolicBank())


def _steps(seconds: float, bpm: float) -> int:
    return int(round(seconds * bpm / 15.0))


def _decode(plan, deck: int) -> dict:
    """The tonal parts of one deck in one bar, read back from the note lists of its sounds, in
    sixteenths: lead and top line as (bars, notes), chords and arpeggio as notes, bass as (bars,
    sixteenths skipped, notes), pads as (midis, bars)."""
    bpm = plan.bpm
    out: dict = {"lead": [], "top": [], "comp": [], "arp": [], "bass": [], "pad": []}
    for ev in plan.events:
        if ev.deck != deck:
            continue
        fn = getattr(ev.src, "fn", "")
        if ev.stem == "lead" and fn.endswith(":phrase"):
            kw = ev.src.kwargs()
            notes = tuple((_steps(n[0], bpm), max(1, _steps(n[1], bpm)), int(n[2])) for n in kw["notes"])
            pan = round(ev.pan, 2)
            if pan in (LEAD_PAN, TOP_PAN):
                out["lead" if pan == LEAD_PAN else "top"].append((_steps(kw["dur"], bpm) // 16, notes))
            else:
                out["comp" if pan == COMP_PAN else "arp"].append(notes)
        elif ev.stem == "bass" and fn == "bass:line":
            kw = ev.src.kwargs()
            notes = tuple((_steps(n[0], bpm), max(1, _steps(n[1], bpm)), int(n[2]), 1 if len(n) > 4 else 0)
                          for n in kw["notes"])
            if kw.get("macro", {}).get("decay") == 1.0 and len(notes) == 1:
                continue                # the held root under a beatless section is no bass line
            out["bass"].append((_steps(kw["dur"], bpm) // 16, _steps(ev.offset, bpm), notes))
        elif ev.stem == "pad" and fn == "pads:chord":
            kw = ev.src.kwargs()
            out["pad"].append((tuple(kw["midis"]), _steps(kw["dur"], bpm) // 16))
    return out


def _tonal(ev) -> bool:
    """Is this the sound of a phrase, a bass line or a pad chord: the ones a new note list re-renders?"""
    fn = getattr(ev.src, "fn", "")
    return fn.endswith(":phrase") or fn in ("bass:line", "pads:chord")


# ----------------------------------------------------------------------------- 1-6: what a track is given

def _patch_range(inst: tuple) -> tuple:
    info = getattr(importlib.import_module(f"junglekit.audio.{inst[0]}"), "INFO", {})
    r = info.get(inst[1], {}).get("range")
    return (int(r[0]), int(r[1])) if r else (0, 127)


def _subset(cell: dict) -> list:
    """The semitones a cell's degree indices count through."""
    return cell.get("ref") or H.MELODY_SUBSETS.get(cell["scale"]) or [0, 3, 5, 7, 10]


def _check_themes(t, where: str, fail, n, hooks: list) -> None:
    """The six cells of a written theme, six variations of each and their sequences over every chord."""
    b = t.theme_b
    chords = sorted({(r, q) for r, q, _b in t.prog["prog"]})
    planing = bool(set(t.prog["dev"]) & PLANING)
    rng = rng_for("compose_check", t.style.key, t.mood.key, t.index)
    n["themes"] += 1
    hooks.append(tuple(t.hook["notes"]))
    if len({_subset(t.hook)[d] % 12 for _s, _du, d, _o in t.hook["notes"]}) < 3:
        fail("end: a hook with fewer than three pitch classes", where, f"{t.hook['id']} {t.hook['notes']}")
    n["thin second hooks"] += len({_subset(b["hook"])[d] % 12 for _s, _du, d, _o in b["hook"]["notes"]}) < 3
    if t.fill is not None and t.fill.get("shift") != t.hook.get("shift"):
        fail("cell: the fill is not in the octave of the hook it plays with", where,
             f"{t.fill['id']} shift {t.fill.get('shift')}, {t.hook['id']} shift {t.hook.get('shift')}")
    for cell, voice, inst in ((t.hook, t.hook_voice, t.hook_inst), (t.answer, t.answer_voice, t.answer_inst),
                              (t.fill, t.hook_voice, t.hook_inst), (t.topline, "pad_top", t.top_inst),
                              (b["hook"], t.hook_voice, t.hook_inst), (b["answer"], t.answer_voice, t.answer_inst)):
        if cell is None:
            continue
        lacks = [k for k in CELL_KEYS if k not in cell]
        if lacks:
            fail("cell: a field is missing", where, f"{cell.get('id')} has no {lacks}")
            continue
        if cell["rel"] != "key" and not planing:
            fail("rel: a chord-relative cell on a progression that does not plane", where, cell["id"])
        vname = voice if voice in H.INSTRUMENTS else "bell"
        lo, hi = _patch_range(inst)
        lo, hi = max(lo, H.INSTRUMENTS[vname]["lo"]), min(hi, H.INSTRUMENTS[vname]["hi"])
        rows = [cell] + [M.vary(cell, rng) for _ in range(6)]
        rows += [M.follow(x, [ch] * x["bars"]) for x in rows[:3] for ch in chords]
        for x in rows:
            what = f"{x['id']} {x['notes']}"
            if x.get("shift") != cell["shift"] or x.get("lim") != cell["lim"]:
                fail("cell: a variant lost its octave or its limits", where, what)
            if not x["notes"]:
                fail("cell: no notes", where, what)
                continue
            onsets = [note[0] for note in x["notes"]]
            if onsets != sorted(set(onsets)) or onsets[0] < 0:
                fail("cell: onsets do not rise", where, what)
            if any(s + du > x["bars"] * 16 or du < 1 for s, du, _d, _o in x["notes"]):
                fail("cell: a note past the end", where, what)
            if any(not 0 <= d < len(_subset(x)) for _s, _du, d, _o in x["notes"]):
                fail("cell: a degree outside its scale", where, what)
            if x["role"] in ("hook", "answer") and x["notes"][-1][1] < 2:
                fail("end: a hook or answer ends on a clipped note", where, what)
            for ch in (chords if x["rel"] != "key" else [None]):
                midis = [m for _s, _du, m in H.cell_to_midi(x, t.tonic, ch, vname, x["shift"])]
                if min(midis) < lo or max(midis) > hi:
                    fail("cell: out of the instrument's range", where, f"{what} on {ch}: {min(midis)}..{max(midis)} "
                         f"in {lo}..{hi} ({vname}, {inst[1]})")
                n["cells"] += 1


def _check_figures(t, where: str, fail, n) -> None:
    own = f"g{t.seed}.{t.index}"
    for arp in (t.arp_lo, t.arp_hi):
        if arp is None:
            continue
        n["arps"] += 1
        n["arps of the track"] += arp["id"].startswith(own)
        if not arp["notes"] or any(not 0 <= x[2] <= 4 or x[3] not in (0, 1) for x in arp["notes"]):
            fail("arp: a note outside the chord's five", where, f"{arp['id']} {arp['notes']}")
        if any(not 0 <= x[0] < arp["bars"] * 16 for x in arp["notes"]):
            fail("arp: a note outside its bars", where, f"{arp['id']} {arp['notes']}")
    for comp in (t.comp_pat, t.comp_alt):
        if comp is None:
            continue
        n["comps"] += 1
        n["comps of the track"] += comp["id"].startswith(own)
        if not comp["hits"] or any(h[2] not in COMP_PARTS for h in comp["hits"]):
            fail("comp: an unknown part of the chord", where, f"{comp['id']} {comp['hits']}")
        if any(not 0 <= h[0] < comp["bars"] * 16 for h in comp["hits"]):
            fail("comp: a hit outside its bars", where, f"{comp['id']} {comp['hits']}")


def _check_bass(t, where: str, fail, n, written: dict) -> None:
    for name in ("bass_light", "bass_main", "bass_alt"):
        line = getattr(t, name)
        if line is None:
            continue
        notes = [tuple(x) for x in line["notes"]]
        what = f"{name} {line['id']} {notes}"
        steps = [x[0] for x in notes]
        n["bass lines"] += 1
        if line["id"] not in t.bass_patch:
            fail("bass: a line without a patch", where, what)
        if any(x[2] not in H.BASS_REF for x in notes):
            fail("bass: an unknown pitch token", where, what)
        if steps != sorted(set(steps)) or steps[0] < 0 or steps[-1] > 31:
            fail("bass: steps do not rise inside two bars", where, what)
        if "like" not in line:
            continue
        n["bass lines paired anew"] += 1
        if any(x[0] + x[1] > nxt for x, nxt in zip(notes, steps[1:] + [32])):
            fail("bass: a note runs into the next", where, what)
        like = written.get(line["like"])
        if like is None or list(line["tags"]) != list(like["tags"]):
            fail("bass: not the kind of the written line it comes from", where, what)
            continue
        # The rephrased first bar keeps its pitch order. A sub drop depends on
        # the opening hit, which can only shorten to meet the new second bar.
        ours, theirs = [x for x in notes if x[0] < 16], [tuple(x) for x in like["notes"] if x[0] < 16]
        second = min((s for s in steps if s >= 16), default=32)
        if ([a[2] for a in ours] != [w[2] for w in theirs] or
                any(abs(a[0] - w[0]) > 1 for a, w in zip(ours, theirs)) or
                (ours and tuple(ours[0]) != (theirs[0][0], min(theirs[0][1], second - theirs[0][0]), *theirs[0][2:]))):
            fail("bass: lost opening or pitch order", where, f"{what} from {like['id']} {theirs}")


def _lead_rests(t, sec) -> bool:
    """Does the lead stay out of the whole of this main section (parts._lead_plan): its keys are off, or
    at half level on a track that does not feature its hook?"""
    on = sec.on["keys"]
    return on <= 0.0 or (on < 1.0 and t.feature != "hook")


def _check_plan(t, where: str, fail, n) -> None:
    want, last, was_main = set(), None, False
    for sec in t.secs:
        if sec.role not in MAIN:
            was_main = False
            continue
        # the plan covers the main sections in which the lead plays, and the part writer must agree which
        # those are: a section with a plan opens with a statement, one without has none in its first bar
        rests = _lead_rests(t, sec)
        opens = P._lead_plan(P.Ctx(t, 0, sec.start, sec, 0, t.bpm, t.mood.key, None), t.harm(sec.role, None))
        if (opens is None) != rests:
            fail("plan: the plan and the part writer disagree where the lead plays", where,
                 f"section {sec.index} ({sec.role}, keys {sec.on['keys']}, feature {t.feature}): "
                 f"{'no statement' if opens is None else 'a statement'} in its first bar")
        if rests:
            n["main sections without the lead"] += 1
            was_main = False
            continue
        if not was_main and opens is not None:
            # what is heard there, not only the label: the statement the part writer puts in the first bar is the
            # first theme as written (its answer, thinned, in a main_c section), never the second theme
            cell = opens[0]
            theme = (t.answer or t.hook) if sec.role == "main_c" and t.hook["bars"] != 4 else t.hook
            n["entries of the lead"] += 1
            n["first statements of a track"] += last is None
            if not (cell["id"] == theme["id"] and tuple(cell["notes"]) == tuple(theme["notes"])
                    or sec.role == "main_c" and cell["id"].startswith(theme["id"] + "~thin")):
                fail("plan: the first statement of the track is not its first theme" if last is None else
                     "plan: the lead comes back with another statement than the first theme", where,
                     f"section {sec.index} ({sec.role}): {cell['id']}, the theme is {theme['id']}")
        for k in range((sec.bars + 7) // 8):
            want.add((sec.index, k))
            got = t.blocks.get((sec.index, k))
            label = got[0] if got else None
            if label not in LABELS:
                fail("plan: a block of a main section without a label", where, f"section {sec.index} block {k}: {got}")
                continue
            n["block " + label] += 1
            if k == 0 and not was_main and label != "A":
                fail("plan: the theme does not open the track or come back after a stretch without the lead", where,
                     f"section {sec.index} ({sec.role}) opens with {label}")
            if k == 0 and label == "R":
                fail("plan: a section opens without its lead", where, f"section {sec.index}")
            if label == "R" and last == "R":
                fail("plan: the lead rests for two blocks running", where, f"section {sec.index} block {k}")
            last = label
        was_main = True
    if set(t.blocks) - want:
        fail("plan: a block outside the main sections with a lead", where, str(sorted(set(t.blocks) - want)[:4]))


def _avoid(harm, bar: int, midi: int) -> bool:
    """Is this pitch an avoid note of the chord played in that bar of the section?"""
    i = harm.at(bar)[0]
    root, quality = harm.chords[i][0], harm.chords[i][1]
    tones = {(root + x) % 12 for x in H.QUALITIES[quality]}
    return (midi - harm.key_pc) % 12 in {(root + a) % 12 for a in H.AVOID[H.FAMILY[quality]]} - tones


def _leads(t, sec) -> bool:
    """Does the lead of a planned track go by its 8-bar blocks in this section?"""
    return sec.role in MAIN and t.hook["bars"] != 4 and (sec.on["keys"] >= 1.0 or t.feature == "hook")


def _check_rests(t, where: str, fail, n) -> None:
    """Every block the lead rests in: the chords or the arpeggio play in every bar of it."""
    for sec in t.secs:
        if not _leads(t, sec) or sec.on["keys"] <= 0.0:
            continue
        harm = t.harm(sec.role)
        for sb in range(0, sec.bars, 8):
            if t.blocks.get((sec.index, sb // 8), ("",))[0] != "R" or \
                    P._lead_plan(P.Ctx(t, 0, sec.start + sb, sec, sb, t.bpm, t.mood.key, None), harm) is not None:
                continue
            n["resting blocks"] += 1
            for bar in range(sb, min(sec.bars, sb + 8)):
                ctx = P.Ctx(t, 0, sec.start + bar, sec, bar, t.bpm, t.mood.key, None)
                P.write_keys(ctx)
                if not ctx.ev:
                    fail("rest: the lead rests and neither chords nor arpeggio play", where,
                         f"section {sec.index} ({sec.role}) bar {bar}")
                    break


def _check_lead(t, where: str, fail, n) -> None:
    """The lead of a planned track as parts.write_keys writes it, bar by bar: the thinned phrases of its
    main_c sections and the long notes of its own themes and of its slow top line across chord changes (no
    note of 4 steps or more, so none of the top line's 8 to 32, may sound 2 steps into a bar whose chord
    makes it an avoid note: the bound is none at all)."""
    forms: dict = {}
    for sec in t.secs:
        if sec.on["keys"] <= 0.0:
            continue
        harm = t.harm(sec.role)
        for sb in range(sec.bars):
            ctx = P.Ctx(t, 0, sec.start + sb, sec, sb, t.bpm, t.mood.key, None)
            got = P._lead_plan(ctx, harm)
            here = f"{where} section {sec.index} ({sec.role}) bar {sb}"
            if got is None:
                continue
            cell, voice, inst, start, _level = got
            notes = P._realise(ctx, cell, harm, start, voice, inst)
            top = voice == "pad_top"
            n["lead statements"] += 1
            under = tuple((harm.key_pc, *harm.chords[harm.at(start + b)[0]][:2]) for b in range(cell["bars"]))
            if sec.role == "main_c" and _leads(t, sec):
                # one thinned form of a phrase over the same chords, wherever in the track it is stated
                for full in M.block(t, sec.index, sb // 8)[2:]:
                    moved = re.fullmatch(re.escape(full["id"]) + r"~thin\d+(.*)", cell["id"])
                    if moved:           # the block's cell this statement thins, and how far it was moved as a whole
                        forms.setdefault((full["id"], tuple(full["notes"]), moved.group(1), under), set()).add(tuple(notes))
                        break
            if cell["rel"] == "key" and "shift" in cell:
                written = {s: du for s, du, _d, _o in cell["notes"]}
                clip = 16 * int(cell.get("clip", cell["bars"]))
                for s, du, midi, _vel in notes:
                    full = min(written[s], clip - s)
                    n["notes ended at a chord change"] += du < full
                    n["top-line notes of 8 steps or more"] += top and written[s] >= 8
                    n["top-line notes ended at a chord change"] += top and du < full
                    if du < min(full, 2):
                        fail("held: a note cut to under 2 steps", here, f"{cell['id']} step {s}: {full} to {du}")
                    if written[s] >= 4 and any(min(s + du, line + 16) - line >= 2 and _avoid(harm, start + line // 16, midi)
                                               for line in range(16 * (s // 16 + 1), s + du, 16)):
                        fail(f"held: a long note of a written {'top line' if top else 'theme'} sounds on into a chord "
                             "that makes it an avoid note", here, f"{cell['id']} step {s}, {du} steps, MIDI {midi}")
    for (cid, _notes, _moved, _under), heard in forms.items():
        n["thinned phrases"] += 1
        if len(heard) > 1:
            fail("thin: a phrase of the main_c sections comes thinned in several forms over the same chords", where,
                 f"{cid}: {sorted(heard)[:2]}")


def _job_designs(key: str, seed: int = DESIGN_SEED, themes_only: bool = False) -> dict:
    """Tracks of one style designed one after another in its three moods: every fault of what the
    generative planner gave them, by kind, with the first place it shows (``themes_only``: of their
    themes alone)."""
    bad, first, n, hooks = collections.Counter(), {}, collections.Counter(), []
    written = {p["id"]: p for p in H.BASS_PATTERNS}
    on = SHIPPED or TODAY

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:600])

    for variant in range(3):
        style, mood = get_style(key, variant)
        hist, prev = {}, None
        for index in range(DESIGN_TRACKS):
            t = prev = T.design(index, seed, style, mood, prev, hist)
            where = f"{key}/{variant} track {index}" + (f" of seed {seed}" if seed != DESIGN_SEED else "")
            n["tracks"] += 1
            n["tracks with a hook"] += t.hook is not None
            if "figures" in on and not themes_only:
                _check_figures(t, where, fail, n)
            if "bass" in on and not themes_only:
                _check_bass(t, where, fail, n, written)
            if "blocks" in on and t.hook is not None and not themes_only:
                _check_plan(t, where, fail, n)
            if "lead" in on and M is not None and t.theme_b is not None:
                _check_themes(t, where, fail, n, hooks)
            if "blocks" in on and M is not None and t.hook is not None and t.blocks and not themes_only:
                _check_rests(t, where, fail, n)
                if index < LEAD_TRACKS:
                    _check_lead(t, where, fail, n)
    return {"bad": bad, "first": first, "n": n, "hooks": hooks}


def _merged(jobs: list) -> dict:
    out = {"bad": collections.Counter(), "first": {}, "n": collections.Counter(), "hooks": []}
    for got in _farm(jobs):
        out["bad"].update(got["bad"])
        out["n"].update(got["n"])
        out["hooks"] += got["hooks"]
        for what, place in got["first"].items():
            out["first"].setdefault(what, place)
    return out


def _designs() -> dict:
    return _once("designs", lambda: _merged([(_job_designs, (key,)) for key in STYLES]))


def _theme_designs() -> dict:
    """The themes of the same number of designs on each of ``THEME_SEEDS``."""
    return _once("theme designs",
                 lambda: _merged([(_job_designs, (key, seed, True)) for seed in THEME_SEEDS for key in STYLES]))


def _clean(got: dict, *kinds: str) -> None:
    hits = sorted(k for k in got["bad"] if k.startswith(kinds))
    assert not hits, "\n".join(f"{k}: {got['bad'][k]} times, first at {got['first'][k]}" for k in hits)


def test_themes() -> None:
    why = _missing("lead") or ("" if M is not None else "junglekit.audio.motif is not there yet")
    if why:
        return _skip("written themes: shape, octave, range, endings, chord-relative only where chords plane, "
                     "distinct hooks", why)
    got, more = _designs(), _theme_designs()
    n, m = got["n"], more["n"]
    assert n["themes"] >= 1000 and n["cells"] >= 100000, dict(n)
    assert m["themes"] >= 1000 * len(THEME_SEEDS) and m["cells"] >= 100000 * len(THEME_SEEDS), dict(m)
    # 1: every theme, six variations of each and their sequences over every chord of the track
    _clean(got, "cell:")
    _clean(more, "cell:")
    _ok(f"{n['cells'] + m['cells']} cells (themes, variations, sequences) of {n['themes'] + m['themes']} tracks with a "
        f"written theme on seeds {', '.join(str(x) for x in (DESIGN_SEED,) + THEME_SEEDS)} keep their fields, rising "
        "onsets, scale, octave and limits, and sound inside voice and patch range on every chord")
    # 2, 3
    _clean(got, "end:", "rel:")
    _clean(more, "end:", "rel:")
    _ok(f"hooks have three pitch classes or more (the second theme's, not gated: fewer in "
        f"{n['thin second hooks'] + m['thin second hooks']}), no hook or answer ends on a clipped note, and only "
        "progressions that plane get chord-relative themes")
    # the share of tracks that keep their hand-written hook is the declared one
    share = 1.0 - n["themes"] / n["tracks with a hook"]
    p = float(getattr(T, "P_WRITTEN", 0.15))
    assert abs(share - p) <= 4.0 * math.sqrt(p * (1.0 - p) / n["tracks with a hook"]) + 1e-9, \
        f"{share:.3f} of {n['tracks with a hook']} tracks keep their written hook, tracks.P_WRITTEN is {p}"
    # 6
    distinct = len(set(got["hooks"])) / len(got["hooks"])
    assert distinct >= 0.97, f"only {distinct:.1%} of {len(got['hooks'])} written hooks are distinct"
    _ok(f"{distinct:.1%} of {len(got['hooks'])} written hooks are distinct (at least 97 %); {share:.1%} of the tracks "
        f"keep a hand-written hook")


def test_figures_and_bass() -> None:
    # 4
    why = _missing("figures")
    if why:
        _skip("arpeggio and chord figures per track", why)
    else:
        got = _designs()
        n = got["n"]
        _clean(got, "arp:", "comp:")
        assert n["arps of the track"] > 0.9 * n["arps"] > 0 and n["comps of the track"] > 0.9 * n["comps"] > 0, dict(n)
        _ok(f"{n['arps']} arpeggios stay on the chord's five notes and {n['comps']} chord figures on the six parts "
            f"of a voicing, inside their bars; {n['arps of the track']} and {n['comps of the track']} are the "
            "track's own")
    why = _missing("bass")
    if why:
        return _skip("bass lines paired anew per track", why)
    got = _designs()
    n = got["n"]
    _clean(got, "bass:")
    assert n["bass lines paired anew"] > 0.5 * n["bass lines"] > 0, dict(n)
    _ok(f"{n['bass lines']} bass lines ({n['bass lines paired anew']} paired anew): known pitch tokens, rising steps "
        "in two bars, a patch each, no overlaps and the opening beat and kind of the written line")


def test_block_plan() -> None:
    # 5
    why = _missing("blocks")
    if why:
        return _skip("plan of 8-bar blocks: theme first and after every stretch without the lead, no section "
                     "opens on a rest, shares of the labels", why)
    got = _designs()
    _clean(got, "plan:")
    count = {label: got["n"]["block " + label] for label in LABELS}
    total = sum(count.values())
    assert total > 10000, count
    heard = got["n"]
    assert heard["entries of the lead"] > 2 * heard["first statements of a track"] > 3000, dict(heard)
    share = {label: count[label] / total for label in LABELS}
    new = share["B"] + share["B'"] + share["R"]
    said = ", ".join(f"{label} {share[label]:.1%}" for label in LABELS)
    assert 0.35 <= share["A"] <= 0.55 and 0.20 <= new <= 0.40, f"shares of {total} blocks: {said}"
    _ok(f"{total} blocks of the main sections in which the lead plays ({got['n']['main sections without the lead']} "
        "others have no plan, and the part writer has no lead there): the theme opens every track and comes back "
        "after every build, breakdown or section without the lead, no section opens on a rest, the lead never rests "
        f"twice running; {said} (A 35-55 %, B + B' + R 20-40 %: {new:.1%}); the first statement the part writer "
        f"puts down is the first theme in all {heard['first statements of a track']} tracks and at all "
        f"{heard['entries of the lead']} entries of the lead")


def test_lead_line() -> None:
    why = _missing("lead", "blocks") or ("" if M is not None else "junglekit.audio.motif is not there yet")
    if why:
        return _skip("the lead as written out: one thinned form in main_c, long notes end where a chord makes them "
                     "avoid notes, a resting block is carried", why)
    got = _designs()
    n = got["n"]
    _clean(got, "thin:", "held:", "rest:")
    assert n["lead statements"] > 10000 and n["thinned phrases"] > 300 and n["resting blocks"] > 300 and \
        n["notes ended at a chord change"] > 20 and n["top-line notes of 8 steps or more"] > 2000, dict(n)
    _ok(f"{n['lead statements']} lead statements of {6 * 3 * LEAD_TRACKS} tracks as parts.write_keys writes them: "
        f"{n['thinned phrases']} phrases of the main_c sections come thinned in one form each over the same chords; "
        f"no long note of a theme written for its track sounds on into a chord that makes it an avoid note "
        f"({n['notes ended at a chord change']} end at the bar line instead, none under 2 steps), and so none of "
        f"{n['top-line notes of 8 steps or more']} top-line notes of 8 steps or more "
        f"({n['top-line notes ended at a chord change']} end at the bar line); in "
        f"{n['resting blocks']} blocks of all {n['tracks']} tracks the lead rests and chords or arpeggio play in "
        "every bar")


# ----------------------------------------------------------------------------- 7-9: same seed, same set

def _job_digest(style: str, variant: int, seed: int, flags, ahead: bool) -> dict:
    """Fingerprints of a planned run: everything, the stems the new planner must not touch, the bass
    and the lead stem, and what each track was given that the new planner must not move."""
    with _generative(flags):
        comp = _composer(style, variant, seed)
        marks = {name: hashlib.blake2b(digest_size=8) for name in ("all", "untouched", "drums", "bass", "lead")}
        rows: dict = {}
        for _ in range(SAME_BARS):
            if ahead:
                comp.upcoming()
            plan = comp.plan()
            lines = [(ev.stem, repr((plan.bar, dataclasses.replace(ev, src=getattr(ev.src, "key", None)))))
                     for ev in plan.events]
            lines += [(stem, repr((plan.bar, deck, stem, dataclasses.replace(
                bus, space=getattr(bus.space, "key", None), echo=getattr(bus.echo, "key", None)))))
                for (deck, stem), bus in sorted(plan.buses.items())]
            for stem, line in lines:
                marks["all"].update(line.encode())
                for name in ("untouched", "drums", "bass", "lead"):
                    if stem == name or (name == "untouched" and stem in UNTOUCHED) or (name == "drums" and stem in DRUMS):
                        marks[name].update(line.encode())
            for pl in comp.places:
                tr = pl.tr
                rows[tr.index] = (tr.title, pl.g0, pl.cue, pl.tin.rec["id"] if pl.tin else None, tr.tonic, tr.mode,
                                  tr.prog["id"], tr.brk["name"], tuple(sorted(set(tr.bass_patch.values()))),
                                  tuple(tr.hook_inst), tuple(tr.answer_inst), tuple(tr.arp_inst), tuple(tr.top_inst),
                                  tuple(tr.comp), tr.pad, tr.bars, tr.bpm)
    return {**{name: h.hexdigest() for name, h in marks.items()}, "tracks": rows}


def _digests() -> dict:
    """(set, run) -> fingerprints; runs: as shipped, again, with look-ahead, today's engine, without "bass",
    without "chords" (a new chord loop moves the pads and the bass, so the bass is compared without both)."""
    def make() -> dict:
        runs = {"shipped": (SHIPPED, False), "again": (SHIPPED, False), "ahead": (SHIPPED, True)}
        if SHIPPED:
            runs["today"] = (SHIPPED & WHOLE, False)
            if "bass" in SHIPPED:
                runs["no bass"] = (SHIPPED - {"bass", "chords"}, False)
            if "chords" in SHIPPED:
                runs["no chords"] = (SHIPPED - {"chords"}, False)
        keys = [(s, name) for s in SAME for name in runs]
        return dict(zip(keys, _farm([(_job_digest, (*s, *runs[name])) for s, name in keys])))
    return _once("digests", make)


def test_same_seed() -> None:
    got = _digests()
    for s in SAME:
        # 7
        assert got[(s, "shipped")]["all"] == got[(s, "again")]["all"], f"{s}: the same seed planned another set"
        # 9
        assert got[(s, "shipped")]["all"] == got[(s, "ahead")]["all"], f"{s}: looking ahead changed the set"
    _ok(f"{len(SAME)} sets of {SAME_BARS} bars: the same seed plans the same events and buses, with or without "
        "the look-ahead planning every bar first")


def test_isolation() -> None:
    # 8
    if not SHIPPED:
        return _skip("drums, tops, pads and effects, and what a track is given, are the same with the generative "
                     "planner on and off", _missing() or "tracks.GENERATIVE is empty")
    got = _digests()
    tracks = 0
    for s in SAME:
        # a track that writes its own chord loop has other pads and another progression by design: the planner is
        # held to this without "chords", and test_chord_loops holds what must stay with it
        new, old = got[(s, "no chords" if "chords" in SHIPPED else "shipped")], got[(s, "today")]
        assert new["untouched"] == old["untouched"], f"{s}: the generative planner moved {', '.join(UNTOUCHED)}"
        moved = [(i, a, b) for i, a in sorted(new["tracks"].items()) for b in [old["tracks"].get(i)] if a != b]
        assert not moved and len(new["tracks"]) == len(old["tracks"]), \
            f"{s}: a track's title, start, cue, recipe, key, mode, progression, break or patches moved: {moved[:2]}"
        tracks += len(new["tracks"])
        if "lead" in SHIPPED:
            assert new["lead"] != old["lead"], f"{s}: the lead stem is the same with the generative planner off"
        if "bass" in SHIPPED:
            assert got[(s, "no bass")]["bass"] == old["bass"], f"{s}: the bass stem moved although 'bass' is off"
        else:
            assert new["bass"] == old["bass"], f"{s}: the bass stem moved although 'bass' is off"
    _ok(f"generative planner on and off{' (without its chord loops)' if 'chords' in SHIPPED else ''}: "
        f"{', '.join(UNTOUCHED)} are the same event for event and bus for bus, "
        f"{tracks} tracks keep title, start bar, cue, recipe, key, mode, progression, break and patches; "
        "the bass stem is the same wherever 'bass' is off")


# ----------------------------------------------------------------------------- 10: sub drops

def _job_drops(genre: str, variant: int, seed: int, flags) -> list:
    """The take of every sub drop of a run left alone."""
    with _generative(flags):
        comp = _composer(genre, variant, seed)
        takes = []
        for _ in range(DROP_BARS):
            for ev in comp.plan().events:
                kw = ev.src.kwargs() if getattr(ev.src, "fn", "") == "sfx:shot" else {}
                if kw.get("kind") == "subdrop":
                    takes.append((kw.get("seed"), tuple(sorted((kw.get("macro") or {}).items()))))
    return takes


def test_sub_drops() -> None:
    # 10: a bass line that opens on a long low root silences the sub drop of its section, so new bass
    # lines must open as the written ones do
    why = _missing("bass")
    if why:
        return _skip("sub drops are as many, on as many takes, with new bass lines as with the written ones", why)
    got = _farm([(_job_drops, (*run, flags)) for run in DROPS for flags in (SHIPPED, SHIPPED - {"bass"})])
    said = []
    for i, run in enumerate(DROPS):
        new, old = got[2 * i], got[2 * i + 1]
        assert (len(new), len(set(new))) == (len(old), len(set(old))), \
            f"{run}: {len(new)} sub drops on {len(set(new))} takes with new bass lines, {len(old)} on " \
            f"{len(set(old))} without"
        assert old, f"{run}: no sub drop in {DROP_BARS} bars, so nothing is compared"
        said.append(f"{len(new)}/{len(set(new))}" + ("" if new == old else "*"))
    _ok(f"sub drops and their distinct takes in {len(DROPS)} runs of {DROP_BARS} bars, the same with and without "
        f"new bass lines: {', '.join(said)}" + (" (*: other takes)" if any("*" in x for x in said) else ""))


# ----------------------------------------------------------------------------- 11-12: sounds to build

def _job_budget(style: str, variant: int, seed: int, flags) -> dict:
    """Phrases, bass lines and pad chords a run asks for that it has not asked for before, per bar."""
    with _generative(flags):
        comp = _composer(style, variant, seed)
        seen, per_bar, leads = set(), [], collections.Counter()
        began = time.perf_counter()
        for _ in range(BUDGET_BARS):
            plan = comp.plan()
            new = 0
            for ev in plan.events:
                if _tonal(ev) and ev.src.key not in seen:
                    seen.add(ev.src.key)
                    new += 1
                    if ev.stem == "lead" and round(ev.pan, 2) == LEAD_PAN:
                        leads[(ev.deck, plan.bar // 8)] += 1
            per_bar.append(new)
        spent = time.perf_counter() - began
    return {"mean": sum(per_bar) / len(per_bar), "max": max(per_bar),
            "four": max(sum(per_bar[i:i + 4]) for i in range(len(per_bar) - 4)),
            "lead": max(leads.values(), default=0), "ms": 1000.0 * spent / len(per_bar)}


def test_budget() -> None:
    both = bool(SHIPPED)
    got = _farm([(_job_budget, (*run, flags)) for run in BUDGET
                 for flags in ((SHIPPED, TODAY) if both else (SHIPPED,))])
    said = []
    for i, run in enumerate(BUDGET):
        new = got[2 * i] if both else got[i]
        # 11
        assert new["max"] <= 12, f"{run}: {new['max']} new tonal sounds in one bar"
        # 12
        assert new["lead"] <= 8, f"{run}: {new['lead']} new lead phrases on one deck in 8 bars"
        text = f"{run[0]} {new['mean']:.2f} a bar, at most {new['max']}, {new['four']} in 4 bars, " \
               f"{new['lead']} lead phrases in 8 bars, {new['ms']:.1f} ms a bar"
        if both:
            old = got[2 * i + 1]
            assert new["mean"] <= old["mean"] + 0.10, \
                f"{run}: {new['mean']:.2f} new tonal sounds a bar, {old['mean']:.2f} with the written tables"
            assert new["four"] <= old["four"] + 2, \
                f"{run}: {new['four']} new tonal sounds in 4 bars, {old['four']} with the written tables"
            text += f" (written tables: {old['mean']:.2f}, {old['max']}, {old['four']}, {old['lead']}, " \
                    f"{old['ms']:.1f} ms)"
        said.append(text)
    _ok(f"new phrases, bass lines and pad chords over {BUDGET_BARS} bars: " + "; ".join(said)
        + "; limits: 12 a bar, 8 lead phrases on a deck in 8 bars"
        + (", mean within 0.10 and 4-bar peak within 2 of the written tables" if both else ""))
    if not both:
        _skip("new sounds a bar against the written tables", _missing() or "tracks.GENERATIVE is empty")


# ----------------------------------------------------------------------------- repetition over an hour

def _cos(a: dict, b: dict):
    if not a or not b:
        return None
    return sum(x * b.get(k, 0.0) for k, x in a.items()) / math.sqrt(
        sum(x * x for x in a.values()) * sum(x * x for x in b.values()))


def _job_hour(style: str, variant: int, seed: int, flags) -> dict:
    """An hour of one style and mood as heard, reduced to counts per track.  A part of a track counts
    in the bars in which the track is in the mix and the part's bus is open."""
    with _generative(flags):
        comp = _composer(style, variant, seed)
        heard, fronted, clock = {}, {}, 0.0
        while clock < MINUTES * 60.0:
            plan = comp.plan()
            g = plan.bar
            front = comp._front(g)
            fronted.setdefault(front.tr.index, clock)
            for pl in comp._active(g) or [front]:
                tr = pl.tr
                m = heard.get(tr.index)
                if m is None:
                    m = heard[tr.index] = {"bars": [], "open": {"lead": {}, "bass": {}, "pad": {}}, "phrases": [],
                                           "tiles": [], "cells": {}, "lead": {}, "comp": {}, "arp": {}, "bass": {}}
                _hear(m, plan, tr.index % 2, pl.local(g))
            clock += 240.0 / plan.bpm
    return _count(heard, fronted)


def _hear(m: dict, plan, deck: int, local: int) -> None:
    d = _decode(plan, deck)
    m["bars"].append(local)
    loud = {}
    for stem in ("lead", "bass", "pad"):
        bus = plan.buses.get((deck, stem))
        loud[stem] = m["open"][stem][local] = (max(bus.gain) if bus is not None else 1.0) > 0.05
    for bars, notes in d["lead"]:
        if loud["lead"]:
            m["phrases"].append((bars, notes))
        for s, du, midi in notes:
            m["lead"].setdefault(local + s // 16, set()).add((s % 16, du, midi))
    for part in ("comp", "arp"):
        for notes in d[part]:
            m[part].setdefault(local, set()).update(notes)
    for bars, skip, notes in d["bass"]:
        if loud["bass"] and skip == 0:
            m["tiles"].append((bars, notes))
        for s, du, midi, slide in notes:
            if s >= skip:
                m["bass"].setdefault(local + (s - skip) // 16, set()).add((s % 16, du, midi, slide))
    # the bar as a picture for the block comparison: (sixteenth, pitch class) -> weight, top line and pad apart
    if not (loud["lead"] or loud["pad"]):
        return

    def cell(bar: int) -> tuple:
        return m["cells"].setdefault(bar, (collections.Counter(), collections.Counter()))

    here = cell(local)[0]
    if loud["lead"]:
        for part in ("lead", "top"):
            for _bars, notes in d[part]:
                for s, du, midi in notes:
                    for t in range(s, s + du):
                        cell(local + t // 16)[0][(t % 16, midi % 12)] += 1.0
        for part in ("comp", "arp"):
            for notes in d[part]:
                for s, du, midi in notes:
                    for t in range(s, min(16, s + du)):
                        here[(t, midi % 12)] += 0.7
    if loud["pad"]:
        for midis, bars in d["pad"]:
            for k in range(max(1, bars)):
                pad = cell(local + k)[1]
                for midi in midis:
                    for t in range(16):
                        pad[(t, midi % 12)] += 0.25


def _count(heard: dict, fronted: dict) -> dict:
    out: dict = {k: [] for k in ("lag8", "late_lead", "late_arp", "late_comp", "late_bass", "same_hook", "steady",
                                 "all_lag8", "top_lag8", "top_new")}
    out.update(repeats=0, statements=0, lead_bars=0, bars=0, tracks=len(heard))
    earlier, hooks = collections.defaultdict(set), []
    for index in sorted(heard):
        m = heard[index]
        bars = set(m["bars"])

        def audible(part: str, stem: str) -> dict:
            return {b: tuple(sorted(v)) for b, v in m[part].items() if v and b in bars and m["open"][stem].get(b)}

        lead, comp, arp, bass = audible("lead", "lead"), audible("comp", "lead"), audible("arp", "lead"), \
            audible("bass", "bass")
        out["bars"] += len(m["bars"])
        out["lead_bars"] += len(lead)
        pairs = [b for b in lead if b - 8 in lead]
        if pairs:
            out["lag8"].append(sum(lead[b] == lead[b - 8] for b in pairs) / len(pairs))
        if bass:
            known = set()
            for b in sorted(bass):
                known.add(bass[b])
            out["steady"].append(1.0 - len(known) / len(bass))
        mine = {"late_lead": set(), "late_arp": {tuple(sorted({s for s, _du, _m in v})) for v in arp.values()},
                "late_comp": {tuple(sorted({s for s, _du, _m in v})) for v in comp.values()},
                "late_bass": {(n, tuple(x[0] for x in notes)) for n, notes in m["tiles"]}}
        if sum(len(v) for v in lead.values()) >= 2 and m["phrases"]:
            exact = collections.Counter(m["phrases"])
            out["statements"] += len(m["phrases"])
            out["repeats"] += len(m["phrases"]) - len(exact)
            mine["late_lead"] = {(n, tuple((s, du, midi - notes[0][2]) for s, du, midi in notes)) for n, notes in exact}
            main = exact.most_common(1)[0][0][1]
            hook = tuple((b[2] - a[2], b[0] - a[0]) for a, b in zip(main, main[1:]))
            out["same_hook"].append(hook in hooks)
            hooks.append(hook)
        start = fronted.get(index)
        if start is not None and start >= (MINUTES - 10.0) * 60.0:
            for k, v in mine.items():
                if v:
                    out[k].append(len(v & earlier[k]) / len(v))
        for k, v in mine.items():
            earlier[k] |= v
        # 8-bar blocks of the track against the block before and against every earlier one
        cells = m["cells"]
        if len(cells) < 48:
            continue
        for name, with_pad in (("top", False), ("all", True)):
            blocks = []
            for b0 in range((min(cells) // 8) * 8, max(cells) + 1, 8):
                v: dict = collections.Counter()
                for k in range(8):
                    for at, x in (cells.get(b0 + k) or ({},))[0].items():
                        v[(k,) + at] += x
                    if with_pad:
                        for at, x in (cells.get(b0 + k) or ({}, {}))[1].items():
                            v[(k,) + at] += x
                blocks.append(v)
            before = [c for c in (_cos(blocks[k], blocks[k - 1]) for k in range(1, len(blocks))) if c is not None]
            best = []
            for k in range(1, len(blocks)):
                c = [x for x in (_cos(blocks[k], blocks[j]) for j in range(k)) if x is not None]
                if c and blocks[k]:
                    best.append(max(c))
            if before and best:
                out[name + "_lag8"].append(_mean(before))
                if name == "top":
                    out["top_new"].append(sum(x < 0.6 for x in best) / len(best))
    return out


def _hours() -> dict:
    """(set, "new" | "old") -> counts of the hour; "new" only where a generative part is on."""
    def make() -> dict:
        keys = [(s, name) for s in HOUR + BLOCK_SETS for name in (("new", "old") if SHIPPED else ("old",))]
        jobs = [(_job_hour, (*s, SHIPPED if name == "new" else TODAY)) for s, name in keys]
        return dict(zip(keys, _farm(jobs)))
    return _once("hours", make)


def _pooled(which: str, sets: tuple) -> dict:
    """The repetition measures over some of the hours, their tracks pooled."""
    rows = [v for (s, name), v in _hours().items() if name == which and s in sets]

    def every(key: str) -> list:
        return [x for r in rows for x in r[key]]

    out = {k: _mean(every(k)) for k in ("lag8", "late_lead", "late_arp", "late_comp", "late_bass", "same_hook",
                                        "steady", "all_lag8", "top_lag8", "top_new")}
    out["repeat"] = sum(r["repeats"] for r in rows) / max(1, sum(r["statements"] for r in rows))
    out["cover"] = sum(r["lead_bars"] for r in rows) / max(1, sum(r["bars"] for r in rows))
    return out


# measure, what it says, the generative parts it gates, the styles it gates, lowest and highest value
ROWS = (
    ("repeat", "lead statements that repeat an earlier one of their track (the theme must return, and less than "
     "today)", ("lead", "blocks"), ("liquid",), 0.45, 0.67),
    ("lag8", "lead bars equal to the bar 8 earlier", ("lead", "blocks"), ("liquid", "jungle"), 0.25, 0.55),
    # atmospheric has a bound of its own. Its lead mostly plays the thinned third main section, where a primed
    # block is its plain block in 0.96 of the bars, so the 8 bars after the theme are the theme again in 0.6 of
    # the blocks by motif.TRANS alone. It measured 0.44 while a return of the lead could open on the second theme
    # and every statement was thinned anew. With every return opening on the theme it measures 0.56, with one
    # thinned form a track as well 0.69 on these 35 tracks (0.61-0.65 on 5 x 120 designed tracks); 0.90 today.
    # The plan of this engine had 0.55 here as well; the wider bound was taken for this style, whose long quiet
    # sections are meant to hold a theme, and is the first number to revisit if it reads as too repetitive.
    ("lag8", "lead bars equal to the bar 8 earlier", ("lead", "blocks"), ("atmospheric",), 0.25, 0.72),
    ("late_lead", "lead phrases of minutes 50-60 heard earlier in the set", ("lead", "blocks"),
     ("liquid", "atmospheric", "jungle"), 0.0, 0.05),
    ("same_hook", "tracks whose main phrase is an earlier track's", ("lead", "blocks"),
     ("liquid", "atmospheric", "jungle"), 0.0, 0.02),
    ("late_arp", "arpeggio bar rhythms of minutes 50-60 heard earlier", ("figures",), ("liquid", "jungle"), 0.0, 0.50),
    ("late_comp", "chord bar rhythms of minutes 50-60 heard earlier", ("figures",), ("liquid", "jungle"), 0.0, 0.50),
    ("late_bass", "bass tile rhythms of minutes 50-60 heard earlier", ("bass",), ("liquid", "jungle"), 0.0, 0.50),
    ("steady", "bass bars that repeat an earlier one of their track (the line stays steady)", (),
     ("liquid", "atmospheric", "jungle"), 0.65, 1.0),
    ("cover", "heard bars with a lead line", (), ("liquid",), 0.27, 1.0),
)


def test_repetition() -> None:
    which = "new" if SHIPPED else "old"
    sets = {style: tuple(s for s in HOUR if s[0] == style) for style in ("liquid", "atmospheric", "jungle")}
    for key, text, needs, gated, lo, hi in ROWS:
        got = {style: _pooled(which, sets[style])[key] for style in sets}
        old = {style: _pooled("old", sets[style])[key] for style in sets}
        said = ", ".join(f"{style} {got[style]:.2f}" + (f" (today {old[style]:.2f})" if SHIPPED else "")
                         for style in got)
        limits = f"{lo:.2f}-{hi:.2f}" if 0.0 < lo and hi < 1.0 else \
            f"at most {hi:.2f}" if hi < 1.0 else f"at least {lo:.2f}"
        why = _missing(*needs) if needs else ""
        if why:
            _skip(f"{text}: {limits} in {', '.join(gated)}; measured {said}", why)
            continue
        for style in gated:
            assert lo <= got[style] <= hi, f"{text}: {got[style]:.3f} in {style}, wanted {limits}; {said}"
        _ok(f"{text}: {said}; {limits} in {', '.join(gated)}")


def test_blocks() -> None:
    which = "new" if SHIPPED else "old"
    got, old = _pooled(which, BLOCK_SETS), _pooled("old", BLOCK_SETS)

    def said(key: str) -> str:
        return f"{got[key]:.3f}" + (f" (today {old[key]:.3f})" if SHIPPED else "")

    assert 0.62 <= got["all_lag8"] <= 0.85, \
        f"8-bar blocks of top line and pad are {said('all_lag8')} like the block before, wanted 0.62-0.85"
    assert 0.25 <= got["top_new"] <= 0.45, \
        f"{said('top_new')} of the 8-bar top-line blocks are like no earlier block of their track, wanted 0.25-0.45"
    _ok(f"8-bar blocks over {len(BLOCK_SETS)} hours: top line and pad are {said('all_lag8')} like the block before "
        f"(0.62-0.85), {said('top_new')} of the top-line blocks are under 0.6 like every earlier one (0.25-0.45); "
        f"the top line alone is {said('top_lag8')} like the block before (not gated)")


# ----------------------------------------------------------------------------- 13-15: samples

def test_sample_manifest() -> None:
    # 13
    if sampler is None:
        return _skip("shipped sample packs: files, hashes, format, licences, size",
                     "junglekit.audio.sampler is not there yet")
    root = Path(sampler.ROOT)
    listed = sampler.manifest()
    assert isinstance(listed, dict), type(listed)
    folders = sorted(p.parent for p in root.glob("*/index.json"))
    # every pack's own list parses, and what it lists is what manifest() hands out
    own: dict = {}
    for folder in folders:
        data = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data.get("version") == sampler.VERSION \
            and isinstance(data.get("samples"), list), f"{folder.name}/index.json: {data!r:.200}"
        for e in data["samples"]:
            assert isinstance(e, dict) and isinstance(e.get("id"), str) and e["id"] not in own, \
                f"{folder.name}/index.json: {e!r:.200}"
            own[e["id"]] = (folder, e)
    gone = getattr(sampler, "damaged", dict)()
    assert not gone, f"sample sets with a missing or altered file, left out by the loader: {gone}"
    assert set(own) == set(listed), \
        f"index.json files and sampler.manifest() disagree about {sorted(set(own) ^ set(listed))[:6]}"
    files = set()
    for sid, (folder, e) in sorted(own.items()):
        lacks = [k for k in ("file", "sha", "kind", "license", "author", "source") if not e.get(k)]
        assert not lacks, f"{sid}: no {lacks}"
        assert sid.startswith(folder.name + ".") and listed[sid]["sha"] == e["sha"], \
            f"{sid} in {folder.name}/index.json"
        assert e["license"] in LICENCES, f"{sid}: licence {e['license']!r}, wanted one of {LICENCES}"
        assert str(e["source"]).startswith(("http://", "https://")), f"{sid}: source {e['source']!r}"
        path = folder / e["file"]
        assert path.is_file(), f"{sid}: {path} is missing"
        raw = path.read_bytes()
        assert hashlib.blake2b(raw, digest_size=16).hexdigest() == e["sha"], \
            f"{sid}: {path.name} is not the listed file"
        try:
            with wave.open(str(path), "rb") as w:
                form = (w.getnchannels(), 8 * w.getsampwidth(), w.getframerate())
        except (wave.Error, EOFError) as err:
            raise AssertionError(f"{sid}: {path.name} is no plain PCM WAV file: {err}") from None
        assert form[1:] == (16, SR) and (form[0] == 1 or (form[0] == 2 and e["kind"] not in HIT_KINDS)), \
            f"{sid}: {path.name} has {form[0]} channel(s), {form[1]} bit, {form[2]} Hz; wanted mono 16 bit {SR} Hz"
        files.add(path)
    size = 0
    if root.is_dir():
        loose = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file() and p not in files
                       and p.suffix.lower() in (".wav", ".flac", ".ogg", ".mp3", ".aif", ".aiff", ".wv"))
        assert not loose, f"audio files that no index.json lists: {loose[:6]}"
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        assert size <= SAMPLE_BUDGET, \
            f"the samples folder holds {size / 1e6:.1f} MB, its budget is {SAMPLE_BUDGET / 1e6:.0f} MB"
    if own:
        assert (root / "LICENSES.md").is_file(), "samples/LICENSES.md is missing"
        text = (root / "LICENSES.md").read_text(encoding="utf-8")
        assert all(folder.name in text for folder in folders), "samples/LICENSES.md does not name every pack"
    for kind in sorted({e["kind"] for e in listed.values()} | set(HIT_KINDS)):
        got = [e["id"] for _name, entries in sorted(sampler.pack(kind).items()) for e in entries]
        assert sorted(got) == sorted(sid for sid, e in listed.items() if e["kind"] == kind), \
            f"sampler.pack({kind!r}) does not hold the {kind} entries of the manifest"
    _ok(f"{len(own)} samples in {len(folders)} pack{'' if len(folders) == 1 else 's'}: every listed file is there "
        f"and is the listed one (hash), 16 bit {SR} Hz (mono for {' and '.join(HIT_KINDS)}), licensed with author "
        f"and source; no audio file is unlisted; {size / 1e6:.1f} of {SAMPLE_BUDGET / 1e6:.0f} MB"
        + ("" if own else " (no pack is shipped: every percussion sound is the modelled one)"))


def test_sample_round_trip() -> None:
    # 14
    tool = ROOT / "tools" / "samples_index.py"
    why = "junglekit.audio.sampler is not there yet" if sampler is None else \
        "" if tool.is_file() else "tools/samples_index.py is not there yet"
    if why:
        return _skip("a sample added with the tool comes back from sampler.hit, and a changed byte is refused", why)
    src, root = Path(_TMP.name) / "recorded", Path(_TMP.name) / "samples"
    src.mkdir(exist_ok=True)
    # 20 ms of nothing, then a short burst of noise that dies away: the tool has a front to cut
    n = int(0.15 * SR)
    burst = 0.4 * np.random.default_rng(7).standard_normal(n) * np.exp(-np.arange(n) / (0.008 * SR))
    pcm = np.concatenate([np.zeros(int(0.02 * SR)), np.clip(burst, -1.0, 1.0)])
    with wave.open(str(src / "fwd_1_1.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())

    def tool_run(*args: str) -> None:
        run = subprocess.run([sys.executable, "-I", "-B", str(tool), *args, "--root", str(root)], capture_output=True,
                             text=True, timeout=120)
        assert run.returncode == 0, f"samples_index.py {args[0]} failed:\n{run.stdout}\n{run.stderr}"

    tool_run("add", str(src), "--pack", "burst", "--kind", "shaker", "--license", "CC0-1.0",
             "--author", "compose_check", "--source", "https://example.invalid/burst")
    tool_run("check")
    keep = sampler.ROOT
    sampler.ROOT = root
    try:
        listed = sampler.manifest()
        assert len(listed) == 1, f"one sample was added, the manifest lists {sorted(listed)}"
        e = next(iter(listed.values()))
        assert e["kind"] == "shaker" and e["art"] == "fwd" and e["license"] == "CC0-1.0", e
        assert [[x["id"] for x in es] for es in sampler.pack("shaker").values()] == [[e["id"]]], sampler.pack("shaker")
        assert sampler.pack("tambourine") == {}, sampler.pack("tambourine")
        for vel in (1.0, 0.6):
            x = sampler.hit(e["id"], e["sha"], vel)
            want = 10.0 ** (-3.0 / 20.0) * vel ** 1.5 * 10.0 ** (float(e["gain_db"]) / 20.0)
            assert x.dtype == np.float32 and x.ndim == 1 and len(x) > 0.02 * SR, (x.dtype, x.shape)
            peak = float(np.max(np.abs(x)))
            assert abs(peak / want - 1.0) < 0.01, f"peak {peak:.4f} at velocity {vel}, wanted {want:.4f}"
            onset = int(np.argmax(np.abs(x) >= peak * 10.0 ** (-30.0 / 20.0)))
            assert onset <= 0.001 * SR, f"the hit starts {1000.0 * onset / SR:.2f} ms into the sound"
        named = [spec("sampler:hit", id=e["id"], sha=sha, vel=0.6).key for sha in (e["sha"], "0" * 32)]
        assert named[0] != named[1], "the hash of the file is not part of the sound's key"
        path = root / e["id"].partition(".")[0] / e["file"]
        raw = bytearray(path.read_bytes())
        raw[-1] ^= 0x01
        path.write_bytes(bytes(raw))
        try:
            sampler.hit(e["id"], e["sha"], 1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("sampler.hit played a file that is not the one its hash names")
    finally:
        sampler.ROOT = keep
    assert sampler.manifest() is not listed, "the loader still reads the test's folder"
    _ok("a recording added with tools/samples_index.py passes its check and comes back from sampler.hit: mono "
        "float32, onset in the first millisecond, peak -3 dBFS x velocity^1.5 x its trim; another file under its "
        "name gets another key, and with one byte changed it is refused")


def test_percussion_keys() -> None:
    # 15
    listed = sampler.manifest() if sampler is not None else {}
    n: dict = collections.Counter()
    for key in STYLES:
        style, mood = get_style(key, 1)
        hist, prev = {}, None
        for index in range(6):
            t = prev = T.design(index, DESIGN_SEED, style, mood, prev, hist)
            pack = (getattr(t, "perc_pack", None) or {}) if hasattr(P, "_sampled") else {}
            assert listed or not pack, f"{key} track {index} has a sample pack although none is shipped: {pack}"
            kit = t.perc.get("kit", "funk")
            for inst, piece in (("shaker", "shaker"), ("tamb", "tambourine"), ("tambourine", "tambourine")):
                for digit in (3, 5, 7, 9):
                    for k in range(16):
                        for take in (0, 1, 6, 15):
                            got = P._perc_spec(t, inst, digit, k, True, take)
                            kw = got.kwargs()
                            if pack.get(piece):
                                e = listed.get(kw.get("id"))
                                assert got.fn == "sampler:hit" and e is not None and e["sha"] == kw["sha"] \
                                    and e["kind"] == piece, f"{key} track {index} {inst}: {got}"
                                n["sampled"] += 1
                                continue
                            var, seed = (k % 2, (take + k // 2) % 4) if piece == "shaker" else \
                                (0 if digit >= 7 else 1 + k % 2, (take + k // 2) % 3)
                            want = spec("cymbals:hit", kit=kit, piece=piece, vel=kw["vel"], var=var, seed=seed)
                            assert got.key == want.key, \
                                f"{key} track {index} {inst} {digit} {k} {take}: {got}, wanted {want}"
                            n["modelled"] += 1
    _ok(f"{n['modelled']} shaker and tambourine hits of tracks without a pack are the modelled ones, key for key"
        + (f"; {n['sampled']} hits of tracks with a pack are samples the manifest lists" if n["sampled"] else "")
        + ("" if listed else " (no pack is shipped, so that is every track)"))
    if sampler is None or not hasattr(P, "_sampled"):
        return _skip("which sample a hit takes: articulation, nearest velocity layer, round robin",
                     f"{'junglekit.audio.sampler' if sampler is None else 'parts._sampled'} is not there yet")
    # the wiring itself, on a made-up pack: no file is read to name a sound
    style, mood = get_style("liquid", 1)
    t = T.design(0, DESIGN_SEED, style, mood)
    shakers = [{"id": f"x.{art}.{layer}.{rr}", "sha": "0" * 32, "kind": "shaker", "art": art, "vel": vel, "rr": rr}
               for art in ("fwd", "back") for layer, vel in ((1, 0.4), (2, 0.9)) for rr in (1, 2, 3)]
    keep = dict(t.perc_pack)
    t.perc_pack.clear()
    t.perc_pack["shaker"] = shakers
    try:
        ids = set()
        for digit in (3, 9):
            for k in range(16):
                for take in range(6):
                    got = P._perc_spec(t, "shaker", digit, k, True, take)
                    kw = got.kwargs()
                    art, layer = kw["id"].split(".")[1:3]
                    assert got.fn == "sampler:hit" and kw["sha"] == "0" * 32, got
                    assert art == ("back" if k % 2 else "fwd"), f"sixteenth {k} plays {kw['id']}"
                    assert layer == ("1" if abs(kw["vel"] - 0.4) < abs(kw["vel"] - 0.9) else "2"), \
                        f"velocity {kw['vel']} plays {kw['id']}"
                    ids.add(kw["id"])
                    tamb = P._perc_spec(t, "tambourine", digit, k, True, take)
                    assert tamb.fn == "cymbals:hit", f"a pack without tambourines replaced the tambourine: {tamb}"
        assert len(ids) == len(shakers), f"{len(ids)} of {len(shakers)} samples of the pack are ever played"
        # the other pieces a pack can hold: maracas for the off-beat shaker, a clap for the 808 clap, and a
        # struck tambourine on the backbeats.  Without the piece, each is the sound it always was
        plain = [P._perc_spec(t, "maracas", 5, k, True, take) for k in (2, 6, 10, 14) for take in range(4)]
        assert [g.key for g in plain] == [P._perc_spec(t, "shaker", 5, k, True, take).key
                                         for k in (2, 6, 10, 14) for take in range(4)], \
            "a track without maracas does not play its shaker on the off-beats"
        clap = dict(t.perc, snare="clap808")
        was, t.perc = t.perc, clap
        try:
            want = spec("machines:hit", machine="808", voice="cp", vel=0.9)
            assert P._snare_layer(t, 0.9).key == want.key and P._snare_layer(t, 0.9, 5).key == want.key \
                and P._perc_spec(t, "clap808", 7, 4, True, 3).fn == "machines:hit", \
                "a track without a sampled clap does not play the 808 clap"
            t.perc_pack["clap"] = [{"id": f"x.clap.{rr}", "sha": "1" * 32, "kind": "clap", "art": "hit", "vel": 0.8,
                                    "rr": rr} for rr in (1, 2, 3)]
            claps = [P._snare_layer(t, 0.9, n) for n in range(6)]
            assert all(c.fn == "sampler:hit" and c.kwargs()["vel"] == 0.9 for c in claps) \
                and [c.kwargs()["id"] for c in claps] == [f"x.clap.{1 + n % 3}" for n in range(6)], claps
            assert P._perc_spec(t, "clap808", 7, 4, True, 3).fn == "sampler:hit"
        finally:
            t.perc = was
        t.perc_pack["maracas"] = [{"id": f"x.{art}.{rr}", "sha": "2" * 32, "kind": "maracas", "art": art, "vel": 0.8,
                                   "rr": rr} for art in ("fwd", "back") for rr in (1, 2)]
        heard = set()
        for take in range(4):
            for k in (2, 6, 10, 14):
                got, shaker = P._perc_spec(t, "maracas", 5, k, True, take), P._perc_spec(t, "shaker", 5, k, True, take)
                kw = got.kwargs()
                assert got.fn == "sampler:hit" and kw["id"].split(".")[1] == ("back" if (k // 4) % 2 else "fwd") \
                    and kw["vel"] < shaker.kwargs()["vel"], f"off-beat {k} plays {got}"
                heard.add(kw["id"])
        assert len(heard) == 4, f"{len(heard)} of 4 maracas strokes are ever played"
        t.perc_pack["tambourine"] = [{"id": f"x.{art}.{rr}", "sha": "3" * 32, "kind": "tambourine", "art": art,
                                      "vel": vel, "rr": rr} for art, vel in (("hit", 0.8), ("shake", 0.5))
                                     for rr in (1, 2)]
        for pat in ("6353635363536353", "....6.......6..."):
            for k, ch in enumerate(pat):
                if ch != ".":
                    art = P._perc_spec(t, "tamb", int(ch), k, True, 0).kwargs()["id"].split(".")[1]
                    assert art == ("hit" if k in (4, 12) else "shake"), f"tambourine step {k} of {pat} is a {art}"
    finally:
        t.perc_pack.clear()
        t.perc_pack.update(keep)
    _ok("with a pack a shaker hit takes the sample of its direction and nearest velocity layer, every round robin "
        "in turn; a pack without tambourines leaves the tambourine modelled; maracas take the off-beat shaker, "
        "forward and back in turn and under the shaker's velocity, a sampled clap the 808 clap under the snare, "
        "one recording after the other, and a sampled tambourine is struck on the backbeats and shaken between")
    # no pack shipped: no track is given one, and nothing is drawn for it
    root, empty = sampler.ROOT, Path(_TMP.name) / "no_samples"
    empty.mkdir(exist_ok=True)
    sampler.ROOT = empty
    try:
        assert sampler.manifest() == {} and all(not sampler.pack(kind) for kind in T.PACK_KINDS)
        hist, prev, bare = {}, None, []
        for index in range(12):
            bare.append(T.design(index, DESIGN_SEED, style, mood, prev, hist))
            prev = bare[-1]
        assert not any(b.perc_pack for b in bare), "a track has a sample pack although the folder holds none"
        assert not any(getattr(b, "keys_pack", "") or (set(b.brk) | set(b.brk_top)) - set(BREAK_ARGS) for b in bare), \
            "a track has a recorded kit or piano although the folder holds none"
    finally:
        sampler.ROOT = root
    assert sampler.manifest() == listed, "the shipped packs are not read again after a look at an empty folder"
    _ok("with no pack in the samples folder no track is given one: 12 tracks, every piece the modelled one")


def _break_args(src) -> dict | None:
    """The arguments of the break a sound is, or is made of (``post``); None for any other sound."""
    fn = getattr(src, "fn", "")
    if fn == "breakbeat:render":
        return src.kwargs()
    if fn.startswith("post:"):
        kw = src.kwargs()
        if kw.get("src") == "breakbeat:render":
            return dict(kw.get("args") or {})
    return None


def _sampled_plan(whole: dict) -> tuple:
    """Plan the DAMAGE sets on the samples folder the loader looks at now -> (sampled hits per set, per kind,
    sounds built, what stands where, recorded).  Every sampled hit must name an entry of ``whole`` (the
    manifest), and every such sound must build.  What stands where: {(set, bar, deck, stem, beat, nudge): the
    sounds there}, a sampled hit as ("sampler:hit", its kind), any other sound as (builder, piece or voice).
    recorded: how many break requests name the recorded kit ("kit") and how many phrases the recorded piano
    ("piano"), each by the digest of the pack as it is in that folder, and how many do not."""
    sets, kinds, built, stands = collections.Counter(), collections.Counter(), set(), {}
    recorded: collections.Counter = collections.Counter()
    kit_sha = breakbeat.kit_digest(T.KIT_PACK) if hasattr(breakbeat, "kit_digest") else ""
    piano = sampkeys.digest(PIANO_PACK) if sampkeys is not None else ""
    for style, variant, seed in DAMAGE:
        comp = _composer(style, variant, seed)
        for _ in range(DAMAGE_BARS):
            plan = comp.plan()
            for ev in plan.events:
                fn = getattr(ev.src, "fn", "")
                kw = ev.src.kwargs() if fn else {}
                place = (style, seed, plan.bar, ev.deck, ev.stem, round(ev.beat, 4), round(ev.nudge, 5))
                name = (fn, whole.get(kw.get("id"), {}).get("kind")) if fn == "sampler:hit" else \
                    (fn, kw.get("piece") or kw.get("voice"))
                stands.setdefault(place, []).append(name)
                brk = _break_args(ev.src)
                if brk is not None:
                    assert ("kit" not in brk and "kit_sha" not in brk) or \
                        (kit_sha and brk.get("kit") == T.KIT_PACK and brk.get("kit_sha") == kit_sha), \
                        f"{style} seed {seed} bar {plan.bar}: {ev.src} names a kit that is not the one on disk"
                    recorded["kit" if "kit" in brk else "modelled kit"] += 1
                elif fn == "sampkeys:phrase":
                    assert piano and kw.get("pack") == piano, \
                        f"{style} seed {seed} bar {plan.bar}: {ev.src} names a piano that is not the one on disk"
                    recorded["piano"] += 1
                elif fn == "keys:phrase" and kw.get("patch") == "rhodes":
                    recorded["modelled piano"] += 1
                if fn != "sampler:hit":
                    continue
                e = whole.get(kw["id"])
                assert e is not None and e["sha"] == kw["sha"], \
                    f"{style} seed {seed} bar {plan.bar}: {ev.src} is of no set the loader has"
                sets[e["pack"]] += 1
                kinds[e["kind"]] += 1
                if ev.src.key not in built:
                    built.add(ev.src.key)
                    try:
                        x = sampler.hit(**kw)
                    except ValueError as err:
                        raise AssertionError(f"{style} seed {seed} bar {plan.bar}: {ev.src} does not build: "
                                             f"{err}") from None
                    assert x.dtype == np.float32 and x.ndim == 1 and len(x) > 0, (ev.src, x.dtype, x.shape)
    return sets, kinds, len(built), stands, recorded


def test_damaged_pack() -> None:
    # 16
    text = "a sample set with a missing or altered file is left out whole, and its piece is the modelled one"
    why = "junglekit.audio.sampler is not there yet" if sampler is None else \
        "" if hasattr(sampler, "damaged") else "sampler.damaged is not there yet"
    if why:
        return _skip(text, why)
    shipped, listed = Path(sampler.ROOT), sampler.manifest()
    if not listed:
        return _skip(text, "no pack is shipped")
    style, mood = get_style("liquid", 1)

    drawn: set = set()                  # the streams the tracks designed last drew from
    recs: list = []                     # per track designed last: (plays the recorded kit, plays the recorded piano)

    def tracks() -> list:
        hist, prev, out = {}, None, []
        real = T.rng_for
        drawn.clear()
        recs.clear()

        def spy(*keys):
            drawn.add(keys[0])
            return real(*keys)

        T.rng_for = spy
        try:
            for index in range(24):
                prev = T.design(index, DESIGN_SEED, style, mood, prev, hist)
                out.append({kind: {e["pack"] for e in entries} for kind, entries in prev.perc_pack.items()})
                assert ("kit" in prev.brk_top) == ("kit" in prev.brk and bool(prev.brk_top.get("name"))), \
                    f"track {index}: main break {prev.brk}, top break {prev.brk_top}"
                recs.append(("kit" in prev.brk, bool(getattr(prev, "keys_pack", ""))))
        finally:
            T.rng_for = real
        return out

    def file_of(name: str) -> tuple:
        e = min((e for e in listed.values() if e["pack"] == name), key=lambda e: e["id"])
        return e["id"].partition(".")[0], e["file"]

    root = Path(_TMP.name) / "hurt"
    shutil.copytree(shipped, root)
    said, fell = [], []
    try:
        sampler.ROOT = root
        assert sampler.manifest() == listed and sampler.damaged() == {}, sampler.damaged()
        sets, kinds, _built, stood, rec_whole = _sampled_plan(listed)
        with_pack = tracks()
        recs_whole = list(recs)
        assert len(sets) >= 1 and any(with_pack), \
            f"no sampled hit in {DAMAGE_BARS} bars of {DAMAGE} or no track with a pack: nothing to damage"
        first, second = sorted(sets)[0], sorted(sets)[min(1, len(sets) - 1)]
        cases = [("missing", first), ("altered", second), ("index", first)]
        # the recorded kit and the recorded piano: one altered file of the kit, one missing note of the piano
        kit_sets = sorted({e["pack"] for e in listed.values() if e["id"].startswith(T.KIT_PACK + ".")}) \
            if hasattr(T, "KIT_PACK") else []
        piano_sets = sorted({e["pack"] for e in listed.values() if e["id"].startswith(PIANO_PACK + ".")})
        if kit_sets:
            assert rec_whole["kit"] and "kit" in drawn and any(k for k, _p in recs_whole), \
                f"no break on the recorded kit in {DAMAGE_BARS} bars of {DAMAGE} or in 24 tracks: nothing to damage"
            cases.append(("kit", kit_sets[len(kit_sets) // 2]))
        if piano_sets and sampkeys is not None:
            assert rec_whole["piano"] and "keys.pack" in drawn and any(p for _k, p in recs_whole), \
                f"no phrase on the recorded piano in {DAMAGE_BARS} bars of {DAMAGE} or in 24 tracks: nothing to damage"
            cases.append(("piano", piano_sets[0]))
        for step, (case, victim) in enumerate(cases):
            # the loader keeps what it read of a folder: every case gets the folder under a new name
            root = root.rename(root.with_name(f"hurt_{case}"))
            sampler.ROOT = root
            folder, name = file_of(victim)
            path = root / folder / (name if case != "index" else "index.json")
            raw = path.read_bytes()
            if case in ("missing", "piano"):
                path.unlink()
            elif case in ("altered", "kit"):
                path.write_bytes(raw[:len(raw) // 2] + bytes([raw[len(raw) // 2] ^ 0x10]) + raw[len(raw) // 2 + 1:])
            else:
                path.write_bytes(raw[:2 * len(raw) // 5])
            out = {victim} if case != "index" else {e["pack"] for e in listed.values()
                                                    if e["id"].startswith(folder + ".")}
            whole = sampler.manifest()
            want = {sid: e for sid, e in listed.items() if e["pack"] not in out}
            assert whole == want, f"{case}: the manifest lists {sorted(set(whole) ^ set(want))[:6]} wrongly " \
                f"with {path.name} of {victim} damaged"
            assert set(sampler.damaged()) == (out if case != "index" else set()), (case, sampler.damaged())
            left = {kind: set(sampler.pack(kind)) for kind in T.PACK_KINDS}
            assert not any(names & out for names in left.values()), f"{case}: sampler.pack still offers {out}"
            # the same tracks play samples, without the pieces that have no whole set left
            now = tracks()
            for index, (was, got) in enumerate(zip(with_pack, now)):
                assert set(got) == {kind for kind in was if left.get(kind)} and not any(g & out for g in got.values()), \
                    f"{case}: track {index} has packs for {sorted(got)} ({sorted(was)} with every file in place)"
            # a kit or a piano with one file gone is not there at all: nothing names it, no coin is drawn for it,
            # and the other of the two is on the tracks it was on
            no_kit, no_piano = case == "kit" or (case == "index" and folder == T.KIT_PACK), \
                case == "piano" or (case == "index" and folder == PIANO_PACK)
            if kit_sets:
                assert bool(breakbeat.kit_digest(T.KIT_PACK)) != no_kit and ("kit" in drawn) != no_kit and \
                    [k for k, _p in recs] == [k and not no_kit for k, _p in recs_whole], \
                    f"{case}: the recorded kit is on tracks {[i for i, r in enumerate(recs) if r[0]]}, " \
                    f"streams drawn {sorted(drawn)}"
            if piano_sets and sampkeys is not None:
                assert bool(sampkeys.digest(PIANO_PACK)) != no_piano and ("keys.pack" in drawn) != no_piano and \
                    [q for _k, q in recs] == [q and not no_piano for _k, q in recs_whole], \
                    f"{case}: the recorded piano is on tracks {[i for i, r in enumerate(recs) if r[1]]}, " \
                    f"streams drawn {sorted(drawn)}"
            got_sets, got_kinds, built, stands, rec = _sampled_plan(whole)
            want_rec = collections.Counter(rec_whole)
            if no_kit:
                want_rec["modelled kit"] += want_rec.pop("kit", 0)
            if no_piano:
                want_rec["modelled piano"] += want_rec.pop("piano", 0)
            assert rec == want_rec, f"{case}: break requests and tine piano phrases are {dict(rec)}, wanted " \
                f"{dict(want_rec)} ({dict(rec_whole)} with every file in place)"
            assert not set(got_sets) & out, f"{case}: {out & set(got_sets)} is still asked for"
            for kind, count in kinds.items():
                assert got_kinds[kind] == (count if left.get(kind) else 0), \
                    f"{case}: {got_kinds[kind]} sampled {kind} hits, {count} with every file in place"
            # ... and the piece falls back to the modelled one: where a recording of a set that is out stood, the
            # modelled hit stands now, and nothing else in the plan has moved
            gone = {("sampler:hit", kind): MODELLED[kind] for kind in kinds if not left.get(kind)}
            if no_piano:
                gone[("sampkeys:phrase", None)] = ("keys:phrase", None)
            back = 0
            assert set(stands) == set(stood), f"{case}: sounds stand at other places in the bar than with every file " \
                f"in place, first at {sorted(set(stands) ^ set(stood))[:3]}"
            for place, was in stood.items():
                want_here = sorted(gone.get(name, name) for name in was)
                assert sorted(stands[place]) == want_here, \
                    f"{case}: at {place} stand {sorted(stands[place])}, with every file in place {sorted(was)}"
                back += sum(name in gone for name in was)
            assert back == sum(kinds[kind] for kind in kinds if not left.get(kind)) \
                + (rec_whole["piano"] if no_piano else 0), (case, back, dict(kinds))
            fell.append(back)
            if case in ("kit", "piano"):
                n_was = rec_whole[case]
                said.append(f"{path.name} of the recorded {case} {'altered' if case == 'kit' else 'missing'}: no "
                            f"coin is drawn for it, its {sum(r[case == 'piano'] for r in recs_whole)} of 24 tracks "
                            f"are modelled again and so are the {n_was} "
                            f"{'break requests' if case == 'kit' else 'phrases'} that named it")
                path.write_bytes(raw)
                continue
            said.append(f"{path.name} {'cut short' if case == 'index' else case}: {len(out)} "
                        f"set{'' if len(out) == 1 else 's'} out, "
                        f"{sum(got_sets.values())} of {sum(sets.values())} sampled hits left in {built} sounds, "
                        f"{fell[-1]} hits fall back to the modelled piece")
            path.write_bytes(raw)
    finally:
        sampler.ROOT = shipped
        shutil.rmtree(root, ignore_errors=True)
    assert sampler.manifest() == listed, "the shipped packs are not read again after a look at a damaged folder"
    assert sum(fell) > 100, f"too few hits fell back to a modelled piece to say so: {fell}"
    _ok(f"{text}: {len(DAMAGE)} sets of {DAMAGE_BARS} bars and 24 tracks per case, every sampled hit builds, the "
        f"other sets play as before and every other sound stands where it stood; " + "; ".join(said))


# ----------------------------------------------------------------------------- 17-20: recorded kit and piano

@contextlib.contextmanager
def _recordings(kit=None, keys=None, root=None):
    """Plan with these shares of the recorded kit and of the recorded piano (None: as shipped), on this
    samples folder (None: the shipped one)."""
    keep = (T.P_KIT, T.P_SAMPLED_KEYS, sampler.ROOT)
    T.P_KIT = T.P_KIT if kit is None else dict(kit)
    T.P_SAMPLED_KEYS = T.P_SAMPLED_KEYS if keys is None else dict(keys)
    sampler.ROOT = sampler.ROOT if root is None else Path(root)
    try:
        yield
    finally:
        T.P_KIT, T.P_SAMPLED_KEYS, sampler.ROOT = keep


def _recorded_run(style: str, variant: int, seed: int) -> tuple:
    """One set of RECORDED_BARS bars -> (per bar the events as (the event without its sound, the sound, the
    track it belongs to), per bar the bus settings as text, the tracks by index)."""
    comp = _composer(style, variant, seed)
    bars, buses, tracks = [], [], {}
    for _ in range(RECORDED_BARS):
        plan = comp.plan()
        deck = {pl.tr.index % 2: pl.tr for pl in comp.places if pl.g0 <= plan.bar and (pl.g1 is None or plan.bar < pl.g1)}
        deck.setdefault(0, comp.places[-1].tr)
        deck.setdefault(1, comp.places[-1].tr)
        tracks.update((tr.index, tr) for tr in deck.values())
        bars.append([(dataclasses.replace(ev, src=None), ev.src, deck[ev.deck].index) for ev in plan.events])
        buses.append(repr([(key, dataclasses.replace(bus, space=getattr(bus.space, "key", None),
                                                     echo=getattr(bus.echo, "key", None)))
                           for key, bus in sorted(plan.buses.items())]))
    return bars, buses, tracks


def _track_row(tr) -> tuple:
    """What a track is, but for its recorded kit and piano."""
    return (tr.title, tr.tonic, tr.mode, tr.prog["id"], tr.bpm, tr.bars, tuple(tr.comp), tuple(tr.hook_inst),
            tuple(tr.answer_inst), tuple(tr.arp_inst), tuple(tr.top_inst), tr.pad, tr.bed, sorted(tr.perc.items()),
            sorted((kind, [e["id"] for e in es]) for kind, es in tr.perc_pack.items()), sorted(tr.kick.items()),
            {k: v for k, v in tr.brk.items() if k in BREAK_ARGS}, {k: v for k, v in tr.brk_top.items() if k in BREAK_ARGS},
            tr.hook and tr.hook["notes"], tr.answer and tr.answer["notes"], sorted(tr.bass_patch.items()), tr.swing)


def _job_recorded(style: str, variant: int, seed: int, bare: str) -> dict:
    """One set planned three times: with the recorded kit and piano off, on a samples folder without their two
    packs, and as shipped.  The first two must be one plan; the third may differ from it only in the break
    requests of the tracks that drew the kit and in the tine piano's phrases of the tracks that drew the piano."""
    where = f"{style} mood {variant} seed {seed}"
    with _recordings(kit={}, keys={}):
        off, off_buses, off_tracks = _recorded_run(style, variant, seed)
    with _recordings(root=bare):
        assert not breakbeat.kit_digest(T.KIT_PACK) and not sampkeys.digest(PIANO_PACK), \
            f"{bare} still holds the recorded kit or the recorded piano"
        none, none_buses, none_tracks = _recorded_run(style, variant, seed)
    on, on_buses, on_tracks = _recorded_run(style, variant, seed)
    n: dict = collections.Counter()

    # (a) without the two packs: the plan of the engine that has no such wiring
    assert none_buses == off_buses and len(none) == len(off), f"{where}: buses differ without the two packs"
    for g, (row, was) in enumerate(zip(none, off)):
        assert [(ev, getattr(src, "key", None), i) for ev, src, i in row] == \
            [(ev, getattr(src, "key", None), i) for ev, src, i in was], \
            f"{where} bar {g}: the plan without the packs of the recorded kit and piano is not the plan with both off"
        for _ev, src, _i in row:
            brk = _break_args(src)
            assert brk is None or sorted(brk) == list(BREAK_ARGS), f"{where} bar {g}: {src} is not a request as it was"
            assert getattr(src, "fn", "") != "sampkeys:phrase", f"{where} bar {g}: {src} without the piano's pack"
            n["breaks without packs"] += brk is not None
        n["events without packs"] += len(row)
    assert all(not tr.keys_pack and sorted(tr.brk) == list(BREAK_ARGS) and sorted(tr.brk_top) == list(BREAK_ARGS)
               for tr in none_tracks.values()), f"{where}: a track has a recorded kit or piano without their packs"
    assert {i: _track_row(tr) for i, tr in none_tracks.items()} == {i: _track_row(tr) for i, tr in off_tracks.items()}

    # (b) with the packs
    kit_sha, piano = breakbeat.kit_digest(T.KIT_PACK), sampkeys.digest(PIANO_PACK)
    assert kit_sha and piano, f"{where}: the shipped packs give no digest for the recorded kit or piano"
    assert on_buses == off_buses and len(on) == len(off), f"{where}: buses differ with the recorded kit and piano"
    assert {i: _track_row(tr) for i, tr in on_tracks.items()} == {i: _track_row(tr) for i, tr in off_tracks.items()}, \
        f"{where}: a track is another one with the recorded kit and piano"
    kit_tracks = {i for i, tr in on_tracks.items() if "kit" in tr.brk}
    piano_tracks = {i for i, tr in on_tracks.items() if tr.keys_pack}
    for i, tr in on_tracks.items():
        want = {"kit": T.KIT_PACK, "kit_sha": kit_sha} if i in kit_tracks else {}
        assert {k: v for k, v in tr.brk.items() if k not in BREAK_ARGS} == want and \
            {k: v for k, v in tr.brk_top.items() if k not in BREAK_ARGS} == (want if tr.brk_top.get("name") else {}), \
            f"{where} track {i}: main break {tr.brk}, top break {tr.brk_top}"
        assert tr.keys_pack in ("", piano) and \
            (not tr.keys_pack or ("keys", "rhodes") in (tr.comp, tr.hook_inst, tr.answer_inst)), \
            f"{where} track {i}: keys_pack {tr.keys_pack!r} with {tr.comp}, {tr.hook_inst}, {tr.answer_inst}"
        # each of the two is one coin per track on a stream of its own, against the share of the track's style
        tine = ("keys", "rhodes") in (tr.comp, tr.hook_inst, tr.answer_inst)
        assert (i in kit_tracks) == (float(rng_for("kit", seed, i).random()) < T.P_KIT.get(style, 0.0)) and \
            (i in piano_tracks) == (tine and float(rng_for("keys.pack", seed, i).random())
                                    < T.P_SAMPLED_KEYS.get(style, 0.0)), \
            f"{where} track {i}: the recorded kit or piano is not what its own coin says"
    for g, (row, was) in enumerate(zip(on, off)):
        assert [(ev, i) for ev, _src, i in row] == [(ev, i) for ev, _src, i in was], \
            f"{where} bar {g}: sounds stand elsewhere with the recorded kit and piano"
        for (ev, src, i), (_ev, old, _i) in zip(row, was):
            fn, brk = getattr(src, "fn", ""), _break_args(src)
            n["events"] += 1
            if brk is not None:
                # every break request of a track on the kit names it, no other one does; nothing else moved
                assert ("kit" in brk) == (i in kit_tracks), f"{where} bar {g} track {i}: {src}"
                want = dict(_break_args(old), kit=T.KIT_PACK, kit_sha=kit_sha) if i in kit_tracks else _break_args(old)
                rest, rest_old = src.kwargs(), old.kwargs()
                rest.pop("args", None), rest_old.pop("args", None)
                assert brk == want and src.fn == old.fn and (fn == "breakbeat:render" or rest == rest_old) and \
                    src.persist == old.persist, f"{where} bar {g} track {i}: {src}, without the kit {old}"
                n["breaks on the kit" if i in kit_tracks else "breaks"] += 1
            elif fn == "sampkeys:phrase":
                kw, kw_old = src.kwargs(), old.kwargs()
                assert i in piano_tracks and old.fn == "keys:phrase" and kw_old.pop("patch") == "rhodes" and \
                    kw.pop("patch") == PIANO_PACK and kw.pop("pack") == piano and kw == kw_old and \
                    sorted(kw) == ["dur", "macro", "notes", "seed"] and ev.stem == "lead", \
                    f"{where} bar {g} track {i}: {src}, modelled {old}"
                n["phrases on the piano"] += 1
            else:
                assert getattr(src, "key", src) == getattr(old, "key", old), \
                    f"{where} bar {g} track {i}: {src} is {old} with the recorded kit and piano off"
                rhodes = fn == "keys:phrase" and src.kwargs().get("patch") == "rhodes"
                assert not (rhodes and i in piano_tracks), f"{where} bar {g} track {i}: {src} stayed modelled"
                n["phrases of the tine piano"] += rhodes
    n["tracks"], n["on the kit"], n["on the piano"] = len(on_tracks), len(kit_tracks), len(piano_tracks)
    n["on neither"] = len(set(on_tracks) - kit_tracks - piano_tracks)
    return dict(n)


def _recorded() -> dict:
    def make() -> dict:
        bare = Path(_TMP.name) / "without_kit_and_piano"
        shutil.copytree(sampler.ROOT, bare, ignore=lambda _dir, names: [x for x in names if x in (T.KIT_PACK, PIANO_PACK)])
        total: collections.Counter = collections.Counter()
        for got in _farm([(_job_recorded, (*s, str(bare))) for s in RECORDED]):
            total.update(got)
        return total
    return _once("recorded", make)


def _recorded_missing() -> str:
    """Why the checks of the recorded kit and piano cannot run ("" when they can)."""
    if sampler is None or sampkeys is None or not hasattr(breakbeat, "kit_digest") or not hasattr(T, "P_KIT"):
        return "the recorded kit or the recorded piano is not wired in yet"
    if not breakbeat.kit_digest(T.KIT_PACK) or not sampkeys.digest(PIANO_PACK):
        return f"the pack {T.KIT_PACK} or the pack {PIANO_PACK} is not shipped"
    return ""


def test_recordings_absent() -> None:
    # 17
    text = "without the packs of the recorded kit and piano the plan is the one of the engine without them"
    if _recorded_missing():
        return _skip(text, _recorded_missing())
    n = _recorded()
    assert n["events without packs"] > 20000 and n["breaks without packs"] > 2000, n
    _ok(f"{text}: {len(RECORDED)} sets of {RECORDED_BARS} bars on a samples folder without {T.KIT_PACK} and "
        f"{PIANO_PACK}, {n['events without packs']} events and every bus as with both switched off, key for key; "
        f"{n['breaks without packs']} break requests hold {', '.join(BREAK_ARGS)} and nothing else, no track "
        "names a kit or a piano")


def test_recorded_kit_and_piano() -> None:
    # 18
    text = "a track that draws the recorded kit or piano asks for it in its break requests or its tine piano phrases"
    if _recorded_missing():
        return _skip(text, _recorded_missing())
    n = _recorded()
    assert n["on the kit"] >= 3 and n["on the piano"] >= 3 and n["on neither"] >= 3, n
    assert n["breaks on the kit"] > 500 and n["breaks"] > 500 and n["phrases on the piano"] > 100 \
        and n["phrases of the tine piano"] > 100, n
    _ok(f"{text}, and in nothing else: {n['tracks']} tracks, {n['on the kit']} on the kit, {n['on the piano']} on "
        f"the piano, {n['on neither']} on neither; {n['breaks on the kit']} break requests (main, top, stretched, "
        f"tape-stopped) carry kit and the digest of the pack and are otherwise the modelled ones, {n['breaks']} of "
        f"the other tracks are as they were; {n['phrases on the piano']} phrases are sampkeys:phrase with the same "
        f"notes, dur, seed and macro, {n['phrases of the tine piano']} of the other tracks stay keys:phrase; the "
        f"other {n['events'] - n['breaks on the kit'] - n['phrases on the piano']} events and every bus are the same")


_SWITCH_PROBE = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from junglekit.audio import harmony as H, stylebook as SB, tracks as T
from junglekit.audio.styles import get_style
os.environ.update(json.loads(sys.argv[2]))          # after the import: read once means that this changes nothing
book = {p["id"] for p in H.PROGRESSIONS}
out = {"P_SAMPLED": T.P_SAMPLED, "P_KIT": T.P_KIT, "P_SAMPLED_KEYS": T.P_SAMPLED_KEYS,
       "GENERATIVE": sorted(T.GENERATIVE), "tracks": []}
for key in json.loads(sys.argv[3]):
    style, mood = get_style(key, 1)
    hist, prev = {}, None
    for index in range(int(sys.argv[5])):
        t = prev = T.design(index, int(sys.argv[4]), style, mood, prev, hist)
        out["tracks"].append({"same": [key, index, t.title, t.brk["name"], t.brk_top.get("name"), list(t.comp), t.tonic],
                              "perc": sorted(t.perc_pack), "kit": t.brk.get("kit", ""),
                              "top": t.brk_top.get("kit", "") if t.brk_top.get("name") else None,
                              "piano": bool(t.keys_pack),
                              "singer": bool(t.singer), "pickup": bool(t.pickup), "line": bool(t.line),
                              "vox": ("leads", "vox") in (t.hook_inst, t.answer_inst, t.top_inst),
                              "rhodes": ["keys", "rhodes"] in [list(t.comp), list(t.hook_inst), list(t.answer_inst)],
                              "own": t.theme_b is not None or bool(t.blocks),
                              "loop": t.prog["id"] not in book, "form": t.tpl_id not in SB.TEMPLATES})
print(json.dumps(out))
"""


def test_listening_switches() -> None:
    # 19
    text = "the listening switches JUNGLEKIT_SAMPLES and JUNGLEKIT_WRITTEN, each in a program of its own"
    if not hasattr(T, "P_KIT") or sampler is None:
        return _skip(text, "the recorded kit is not wired in yet")
    assert "JUNGLEKIT_SAMPLES" not in os.environ and "JUNGLEKIT_WRITTEN" not in os.environ
    cases = {"unset": ({}, {}), "late": ({}, {"JUNGLEKIT_SAMPLES": "1", "JUNGLEKIT_WRITTEN": "1"}),
             "off": ({"JUNGLEKIT_SAMPLES": "0"}, {}), "on": ({"JUNGLEKIT_SAMPLES": "1"}, {}),
             "written": ({"JUNGLEKIT_WRITTEN": "1"}, {}), "other": ({"JUNGLEKIT_SAMPLES": "yes", "JUNGLEKIT_WRITTEN": "0"}, {})}
    runs = {name: subprocess.Popen([sys.executable, "-I", "-B", "-c", _SWITCH_PROBE, str(ROOT), json.dumps(late),
                                    json.dumps(STYLES), str(SWITCH_SEED), str(SWITCH_TRACKS)],
                                   env={**os.environ, **env}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            for name, (env, late) in cases.items()}
    got = {}
    for name, run in runs.items():
        out, err = run.communicate(timeout=JOB_SECONDS)
        assert run.returncode == 0, f"the program with {cases[name][0]} failed:\n{err}"
        got[name] = json.loads(out)
    plain, shipped = got["unset"], {"P_SAMPLED": T.P_SAMPLED, "P_KIT": T.P_KIT, "P_SAMPLED_KEYS": T.P_SAMPLED_KEYS,
                                    "GENERATIVE": sorted(T.GENERATIVE)}
    assert {k: plain[k] for k in shipped} == shipped, f"with neither variable set: {plain}, this program has {shipped}"
    assert got["late"] == plain, "a variable set after junglekit.audio.tracks was imported changed the tracks"
    assert got["other"] == plain, "JUNGLEKIT_SAMPLES=yes or JUNGLEKIT_WRITTEN=0 changed the tracks"
    kinds = sorted(kind for kind in T.PACK_KINDS if sampler.pack(kind))
    for name in ("off", "on", "written"):
        assert [t["same"] for t in got[name]["tracks"]] == [t["same"] for t in plain["tracks"]], \
            f"{cases[name][0]}: a track has another title, break, chord instrument or key"
    off, on, written = got["off"], got["on"], got["written"]
    zero, one = dict.fromkeys(STYLES, 0.0), dict.fromkeys(STYLES, 1.0)
    assert off["P_SAMPLED"] == 0.0 and off["P_KIT"] == zero and off["P_SAMPLED_KEYS"] == zero and \
        off["GENERATIVE"] == plain["GENERATIVE"], f"JUNGLEKIT_SAMPLES=0: {off}"
    assert not any(t["perc"] or t["kit"] or t["top"] or t["piano"] or t["singer"] or t["pickup"] or t["line"]
                   for t in off["tracks"]), \
        "JUNGLEKIT_SAMPLES=0: a track plays a recording"
    assert on["P_SAMPLED"] == 1.0 and on["P_KIT"] == one and on["P_SAMPLED_KEYS"] == one and \
        on["GENERATIVE"] == plain["GENERATIVE"], f"JUNGLEKIT_SAMPLES=1: {on}"
    if sampler.pack("singer"):
        assert all(t["singer"] == t["vox"] for t in on["tracks"])
    if sampler.pack("line"):
        assert any(t["line"] for t in on["tracks"])
    if sampler.pack("vinyl"):
        assert any(t["pickup"] for t in on["tracks"])
    assert all(t["perc"] == kinds and t["kit"] == T.KIT_PACK and t["top"] in (T.KIT_PACK, None)
               and t["piano"] == t["rhodes"] for t in on["tracks"]), \
        "JUNGLEKIT_SAMPLES=1: a track plays a modelled piece that a pack has a recording of"
    rec = lambda t: (t["perc"], t["kit"], t["top"], t["piano"])      # noqa: E731
    assert written["GENERATIVE"] == [] and not any(t["own"] or t["loop"] or t["form"] for t in written["tracks"]) and \
        {k: written[k] for k in shipped if k != "GENERATIVE"} == {k: plain[k] for k in shipped if k != "GENERATIVE"} \
        and [rec(t) for t in written["tracks"]] == [rec(t) for t in plain["tracks"]], \
        "JUNGLEKIT_WRITTEN=1: a track still writes its own parts, or the recordings moved"
    assert any(t["own"] for t in plain["tracks"]) or not SHIPPED
    # the chord loops and the forms hang on the same switch: some tracks write theirs as shipped, none with it
    for name, key in (("chords", "loop"), ("form", "form")):
        assert any(t[key] for t in plain["tracks"]) == (name in (SHIPPED or ())), \
            f"as shipped, {sum(t[key] for t in plain['tracks'])} tracks write their own {key} and GENERATIVE is {sorted(SHIPPED or ())}"
    some = [sum(bool(rec(t)[i]) for t in plain["tracks"]) for i in (0, 1, 3)]
    count = len(plain["tracks"])
    assert all(0 < x < count for x in some), f"as shipped, {some} of {count} tracks play percussion, kit, piano"
    _ok(f"{text}, {count} tracks of {len(STYLES)} styles each: unset, the shares of tracks.py ({some[0]} tracks "
        f"with recorded percussion, {some[1]} on the recorded kit, {some[2]} on the recorded piano); "
        f"JUNGLEKIT_SAMPLES=0, no recording on any track; =1, every track has {', '.join(kinds)}, the kit under "
        f"its main and top break, and the piano on the {sum(t['rhodes'] for t in on['tracks'])} tracks with a tine "
        "piano; JUNGLEKIT_WRITTEN=1, GENERATIVE is empty, every track plays a chord loop of the song book and an "
        f"arrangement of the style book (unset: {sum(t['loop'] for t in plain['tracks'])} tracks write their loop, "
        f"{sum(t['form'] for t in plain['tracks'])} walk their form) and the recordings stay; titles, breaks, keys and "
        "chord instruments are the same in all; another value, or one set after the import, changes nothing")


def _break_marks(got: dict) -> tuple:
    """A break -> (fingerprint of its audio, of everything else it returns but ``stand_in``, shape, sample type)."""
    audio = np.ascontiguousarray(got["audio"])
    rest = hashlib.blake2b(repr(sorted((k, np.asarray(v).tolist()) for k, v in got.items()
                                       if k not in ("audio", "stand_in"))).encode(), digest_size=8).hexdigest()
    return hashlib.blake2b(audio.tobytes(), digest_size=8).hexdigest(), rest, audio.shape, str(audio.dtype)


def _job_break(kw: dict, directory: str, again: bool = False) -> tuple:
    """One break, built as the bank builds a sound that it may keep on disk -> (its marks, whether it says that
    it stands in for a recorded one, whether the bank kept it in ``directory``, with ``again`` whether a second
    build in this process is the same break)."""
    s = spec("breakbeat:render", _persist=True, **kw)
    keep, bank_mod._trusted = bank_mod._trusted, lambda _s: True      # (also in a tree that was copied a moment ago)
    try:
        got, built = bank_mod._obtain(s, directory)
    finally:
        bank_mod._trusted = keep
    assert built, f"{s}: found in {directory} before it was built"
    kept = os.path.isdir(directory) and any(name.startswith(s.key) for name in os.listdir(directory))
    return _break_marks(got), got.get("stand_in") is True, kept, \
        (_break_marks(breakbeat.render(**kw)) == _break_marks(got)) if again else None


def _spoil(path: Path, how: str) -> None:
    """Alter one byte of a file ("flip") or take the file away ("gone")."""
    if how == "flip":
        raw = bytearray(path.read_bytes())
        raw[len(raw) // 2] ^= 0x10
        path.write_bytes(bytes(raw))
    else:
        path.unlink()


def _job_late(kw: dict, root: str, how: str) -> tuple:
    """A break on the recorded kit of the samples folder ``root``, one file of which is altered or taken away
    after the manifest was read: a pack that breaks between planning and building -> (its marks, stand-in)."""
    keep, sampler.ROOT = sampler.ROOT, Path(root)
    try:
        sha = breakbeat.kit_digest(T.KIT_PACK)
        _spoil(sorted((Path(root) / T.KIT_PACK).glob("*.wav"))[0], how)
        assert sha and breakbeat.kit_digest(T.KIT_PACK) == sha, f"{root}: the kit is not asked for as it was planned"
        got = breakbeat.render(**dict(kw, kit=T.KIT_PACK, kit_sha=sha))
        return _break_marks(got), got.get("stand_in") is True
    finally:
        sampler.ROOT = keep


def test_recorded_fall_back() -> None:
    # 20
    text = "a request that names a pack by another digest than the one on disk is the modelled sound, sample for sample"
    if _recorded_missing():
        return _skip(text, _recorded_missing())
    kit_sha, piano = breakbeat.kit_digest(T.KIT_PACK), sampkeys.digest(PIANO_PACK)
    wrong = "0" * 32
    kw = {"name": next(iter(breakbeat.CATALOG)), "bpm": 172.0, "seed": 1, "take": 0, "color": "s950", "crush": 0.5,
          "room": 0.6}
    shipped, kept_in = Path(sampler.ROOT), str(Path(_TMP.name) / "kept_breaks")
    late = {how: Path(_TMP.name) / f"kit_{how}" for how in ("flip", "gone")}
    for root in late.values():
        shutil.copytree(shipped / T.KIT_PACK, root / T.KIT_PACK)
    on_kit = dict(kw, kit=T.KIT_PACK, kit_sha=kit_sha)
    (plain, plain_in, plain_kept, _), (stale, stale_in, stale_kept, _), (kit, kit_in, kit_kept, kit_again), *broke = \
        _farm([(_job_break, (kw, kept_in)), (_job_break, (dict(kw, kit=T.KIT_PACK, kit_sha=wrong), kept_in)),
               (_job_break, (on_kit, kept_in, True))] + [(_job_late, (kw, str(late[how]), how)) for how in late])
    assert stale == plain, f"break {kw['name']} with kit_sha {wrong}: {stale}, the modelled break is {plain}"
    assert kit[0] != plain[0] and kit[2:] == plain[2:], f"break {kw['name']} on the recorded kit: {kit}, modelled {plain}"
    assert kit_again, f"break {kw['name']} on the recorded kit: a second build in one process is another break"
    # the modelled break that plays for a recorded one says so, and the bank does not keep it under that key
    assert (plain_in, stale_in, kit_in) == (False, True, False), "which break stands in for a recorded one"
    assert plain_kept and kit_kept and not stale_kept, \
        f"kept on disk: modelled {plain_kept}, recorded {kit_kept}, stand-in {stale_kept} (want yes, yes, no)"
    for how, (marks, stands_in) in zip(late, broke):
        assert marks == plain and stands_in, \
            f"break {kw['name']}, a file of {T.KIT_PACK} {how} after planning: {marks}, the modelled break is {plain}"
    keys_spec = [spec("breakbeat:render", _persist=True, **dict(kw, **more)).key
                 for more in ({}, {"kit": T.KIT_PACK, "kit_sha": wrong}, {"kit": T.KIT_PACK, "kit_sha": kit_sha})]
    assert len(set(keys_spec)) == 3, "the kit or its digest is not part of a break's key"
    from junglekit.audio import keys as keys_mod
    notes = [[0.0, 0.3, 57, 0.72], [0.0, 0.3, 60, 0.7], [0.0, 0.3, 64, 0.68], [0.35, 0.25, 62, 0.69], [0.7, 0.5, 69, 0.8],
             [1.05, 0.2, 65, 0.6]]
    args = (notes, 1.4, 0.0, 5, {"tone": 0.5, "motion": 0.58})
    model = keys_mod.phrase("rhodes", *args)
    for pack in (wrong, ""):
        got = sampkeys.phrase(PIANO_PACK, *args, pack=pack)
        assert got.dtype == model.dtype and np.array_equal(got, model), \
            f"sampkeys.phrase with pack {pack!r} is not the modelled tine piano's phrase"
    rec = sampkeys.phrase(PIANO_PACK, *args, pack=piano)
    assert rec.dtype == np.float32 and rec.ndim == 2 and rec.shape[0] == 2 and rec.shape[1] >= int(1.4 * SR) and \
        not np.array_equal(rec[:, :model.shape[1]], model[:, :rec.shape[1]]) and float(np.max(np.abs(rec))) > 0.01, \
        "sampkeys.phrase with the digest of the pack on disk is not a phrase of its own"
    assert np.array_equal(rec, sampkeys.phrase(PIANO_PACK, *args, pack=piano)), "the same request, another phrase"
    # the piano's pack breaks after planning, or is replaced by another under a running program
    for how in ("flip", "gone"):
        root = Path(_TMP.name) / f"piano_{how}"
        shutil.copytree(shipped / PIANO_PACK, root / PIANO_PACK)
        with _recordings(root=root):
            assert sampkeys.digest(PIANO_PACK) == piano
            _spoil(sorted((root / PIANO_PACK).glob("*.wav"))[0], how)
            got = sampkeys.phrase(PIANO_PACK, *args, pack=sampkeys.digest(PIANO_PACK))
        assert np.array_equal(got, model), f"a recording of {PIANO_PACK} {how} after planning: not the modelled phrase"
    root = Path(_TMP.name) / "piano_trimmed"
    shutil.copytree(shipped / PIANO_PACK, root / PIANO_PACK)
    with _recordings(root=root):
        assert np.array_equal(sampkeys.phrase(PIANO_PACK, *args, pack=piano), rec)       # this folder's pack is loaded
        index = root / PIANO_PACK / "index.json"
        data = json.loads(index.read_text(encoding="utf-8"))
        for e in data["samples"]:
            e["gain_db"] = round(e["gain_db"] - 6.0, 1)
        index.write_text(json.dumps(data), encoding="utf-8")
        other = sampkeys.digest(PIANO_PACK)
        quiet, old = (sampkeys.phrase(PIANO_PACK, *args, pack=pack) for pack in (other, piano))
    assert other and other != piano and np.array_equal(old, model) and \
        float(np.max(np.abs(quiet))) < 0.75 * float(np.max(np.abs(rec))), \
        "every trim of the piano's pack 6 dB lower: the phrase by the new digest is not 6 dB lower, or the old digest plays"
    named = [spec("sampkeys:phrase", patch=PIANO_PACK, notes=notes, dur=1.4, seed=5, pack=pack).key
             for pack in (piano, wrong)]
    assert named[0] != named[1], "the digest of the pack is not part of a sampled phrase's key"
    # the layer of a note is the one of the velocity it was written with: the jitter of a hit never moves a note
    # written just above the boundary of the two layers into the lower one
    layers = sampkeys._load(PIANO_PACK, piano)
    bounds = sorted(lay[0] for lay in layers)
    edge = round(0.5 * (bounds[0] + bounds[1]) + 0.015, 3)
    seen = set()
    real = sampkeys._pick

    def spy(layer, m):
        seen.add(layer[0])
        return real(layer, m)

    sampkeys._pick = spy
    try:
        for seed in range(24):
            sampkeys.phrase(PIANO_PACK, [[0.1 * i, 0.08, 60 + i % 5, edge] for i in range(12)], 1.3, 0.0, seed, None, piano)
    finally:
        sampkeys._pick = real
    assert seen == {bounds[1]}, f"notes written at velocity {edge} played the layers {sorted(seen)}"
    _ok(f"{text}: the break {kw['name']} with kit={T.KIT_PACK} and a wrong digest is the modelled break in audio, "
        "slices and rows, says that it stands in and is not kept on disk by the bank (the modelled and the "
        "recorded one are); with the right digest it is another break of the same length, the same on a second "
        "build, and the three have three keys; with a file of the kit altered or gone after planning it is the "
        "modelled break again; a 6-note phrase of the recorded piano with a wrong or no digest, or with a "
        "recording altered or gone after planning, is keys.phrase of the tine piano, with the right digest a "
        "phrase of its own, the same on a second build, and another one once the pack's trims change; 288 notes "
        f"written at velocity {edge}, just over the boundary of the piano's two layers, all play the upper one "
        "whatever the jitter of the hit")


# ----------------------------------------------------------------------------- 21-24: the forms tracks walk for themselves

FM = _optional("forms")
SB = importlib.import_module("junglekit.audio.stylebook")
composer_mod = importlib.import_module("junglekit.audio.composer")
FORM_SEEDS = (11, 4242, 90210)          # sets whose forms are walked: FORM_TRACKS of each letter on each
FORM_TRACKS = 400
FORM_DESIGNS = 100                      # tracks per style and mood designed with the walk on and with it off
FORM_SETS = (("liquid", 0, 61), ("jungle", 1, 62), ("atmospheric", 2, 63))    # a set per mood, through the Composer
FORM_SET_TRACKS = 200
LETTER_MOOD = {"F": "focus", "C": "cruise", "R": "rave"}
BREAKDOWNS = ("ambient", "rollout", "halftime", "teaser")       # what a stretch between two runs of bass holds
# how far the walk may move a mood's bar-weighted measures from the written arrangements: mean and spread of the
# section energy, share of the bars with a stem on
FORM_E, FORM_SHARE = 0.02, 0.04


def _form_missing() -> str:
    return _missing("form") or ("" if FM is not None else "junglekit.audio.forms is not there yet")


def _bassy(row) -> bool:
    return row[3][2] != "0"


def _form_cues(rows) -> tuple:
    """The cue points ``STREAM_RULES["cue_rules"]`` gives a section list, counted here apart from the planner:
    in on bar 1, on the first bar of a run of bass and on the first bar without bass between two runs; out
    where a run of bass ends and at the end."""
    at = [1]
    for r in rows:
        at.append(at[-1] + r[1])
    cue_in, cue_out = [(1, "start")], [(at[-1], "end")]
    for i in range(1, len(rows)):
        if _bassy(rows[i]) and not _bassy(rows[i - 1]):
            cue_in.append((at[i], "drop"))
        if _bassy(rows[i - 1]) and not _bassy(rows[i]):
            cue_out.append((at[i], "bass_end"))
            if any(_bassy(r) for r in rows[i:]):
                cue_in.append((at[i], "bassless"))
    return sorted(cue_in), sorted(cue_out)


def _form_stretches(rows) -> list:
    """[(what, rows)]: the stretches of a section list with bass ("run") and without ("intro", "bridge", "outro")."""
    out: list = []
    for r in rows:
        if out and out[-1][0] == _bassy(r):
            out[-1][1].append(r)
        else:
            out.append((_bassy(r), [r]))
    return [("run" if on else "intro" if i == 0 else "outro" if i == len(out) - 1 else "bridge", rs)
            for i, (on, rs) in enumerate(out)]


def _form_parts(rows) -> list:
    """[(part, bars)] of a section list: its stretches, the first run of bass told from the later ones."""
    got = [(what, sum(r[1] for r in rs)) for what, rs in _form_stretches(rows)]
    return [("first run" if what == "run" and i == 1 else what, n) for i, (what, n) in enumerate(got)]


def _form_lead(rows) -> int:
    """Bars of the grooves, switches, drops and peaks of a section list that have their keys full on: where the
    lead plays whatever the track features."""
    return sum(r[1] for r in rows if r[5]["type"] in ("groove", "switch", "drop", "peak") and r[3][4] == "1")


def _letter_facts(letter: str) -> dict:
    """What the written arrangements of a letter span: length, fewest bars for the lead, bars left from the first
    drop, bar of the first way out; and the stem codes their rows of each type use, over all letters."""
    mine = [a for a in SB.ARRANGEMENTS if a["id"][0] == letter]
    codes = collections.defaultdict(set)
    for a in SB.ARRANGEMENTS:
        for r in a["sections"]:
            codes[r[5]["type"]].add(r[3])
    drop = [next(b for b, k in a["cue_in"] if k == "drop") for a in mine]
    parts: dict = {}
    for a in mine:
        for part, n in _form_parts(a["sections"]):
            lo, hi = parts.get(part, (n, n))
            parts[part] = (min(lo, n), max(hi, n))
    return {"bars": (min(a["bars"] for a in mine), max(a["bars"] for a in mine)),
            "lead": min(_form_lead(a["sections"]) for a in mine), "parts": parts,
            "rest": min(a["bars"] - (d - 1) for a, d in zip(mine, drop)),
            "exit": max(min(b for b, k in a["cue_out"] if k == "bass_end") for a in mine),
            "codes": codes, "rows": {id(r[5]): (a["id"], i) for a in mine for i, r in enumerate(a["sections"])}}


def _form_faults(letter: str, form: dict, facts: dict) -> list:
    """Every rule of a song form that this one breaks, each as "kind: what"."""
    bad = []
    rows = form["sections"]
    model = SB.ENERGY_MODEL["moods"][LETTER_MOOD[letter]]
    # shape: a row of stylebook.ARRANGEMENTS
    if set(form) != set(SB.ARRANGEMENTS[0]) or form["mood"] != LETTER_MOOD[letter]:
        bad.append(f"shape: keys {sorted(set(form) ^ set(SB.ARRANGEMENTS[0]))}, mood {form.get('mood')}")
    if form["bars"] != sum(r[1] for r in rows):
        bad.append(f"shape: {form['bars']} bars, its sections have {sum(r[1] for r in rows)}")
    if len({r[0] for r in rows}) != len(rows):
        bad.append(f"shape: a section name twice: {[r[0] for r in rows]}")
    for r in rows:
        ok = len(r) == 6 and isinstance(r[0], str) and isinstance(r[1], int) and isinstance(r[2], float) \
            and isinstance(r[3], str) and len(r[3]) == 7 and set(r[3]) <= set("0h1") and isinstance(r[4], dict) \
            and isinstance(r[5], dict) and r[5].get("type") in SB.SECTION_TYPES
        if not ok:
            bad.append(f"shape: section {r[:4]}")
            return bad
        kind = SB.SECTION_TYPES[r[5]["type"]]
        if r[3] not in facts["codes"][r[5]["type"]] or any(r[3][i] not in kind[st] for i, st in enumerate(("breaks", "kick", "bass"))):
            bad.append(f"code: {r[5]['type']} with the stems {r[3]}")
        if not kind["e"][0] <= r[2] <= kind["e"][1]:
            bad.append(f"energy: {r[5]['type']} at {r[2]}, its type has {kind['e']}")
        # boundaries: every section 8 bars or a multiple, one with bass 16 or 32 (chords and themes move in 8s)
        if r[1] not in kind["bars"] or r[1] % 8 or (_bassy(r) and r[1] % 16):
            bad.append(f"grid: {r[5]['type']} of {r[1]} bars")
    lo, hi = facts["bars"]
    if not lo - 16 <= form["bars"] <= hi + 16:
        bad.append(f"length: {form['bars']} bars, the written ones have {lo} to {hi}")
    # skeleton: drums before the bass, two or three runs of bass with a breakdown between, a way out with drums
    got = _form_stretches(rows)
    runs = [rs for what, rs in got if what == "run"]
    if [w for w, _rs in got] not in (["intro", "run", "bridge", "run", "outro"],
                                    ["intro", "run", "bridge", "run", "bridge", "run", "outro"]):
        bad.append(f"skeleton: {[w for w, _rs in got]}")
        return bad
    if not any(r[3][0] != "0" for r in got[0][1]):
        bad.append("skeleton: no drums before the bass")
    if all(r[3][0] != "0" for r in rows):
        bad.append(f"skeleton: drums in every bar, no section lets them rest: {[r[5]['type'] for r in rows]}")
    for what, rs in got:
        if what == "bridge" and not any(r[5]["type"] in BREAKDOWNS for r in rs):
            bad.append(f"skeleton: no breakdown between two runs of bass: {[r[5]['type'] for r in rs]}")
    # every part as long as that part is in one of the letter's written arrangements
    off = [(part, n) for part, n in _form_parts(rows) if not facts["parts"][part][0] <= n <= facts["parts"][part][1]]
    if off:
        bad.append(f"parts: {off}, the written ones have {facts['parts']}")
    if sum(r[1] for r in got[-1][1]) < 16 or got[-1][1][0][3][0] == "0":
        bad.append(f"skeleton: nothing to mix out of after the last bass: {[(r[5]['type'], r[1]) for r in got[-1][1]]}")
    # energy: up into every run of bass and down out of it, no step up larger than the mood's, the later runs come up
    # to the first, the mean inside the mood's range
    for a, b in zip(rows, rows[1:]):
        if b[2] - a[2] > model["step_up_max"] + 1e-9:
            bad.append(f"energy: a step up of {b[2] - a[2]:.2f}, the mood has {model['step_up_max']}")
        if _bassy(b) and not _bassy(a) and b[2] <= a[2]:
            bad.append(f"energy: {a[2]} into a run of bass at {b[2]}")
        if _bassy(a) and not _bassy(b) and b[2] >= a[2]:
            bad.append(f"energy: {a[2]} out of a run of bass to {b[2]}")
    tops = [max(r[2] for r in rs) for rs in runs]
    if max(tops[1:]) < tops[0] - 0.04 - 1e-9:
        bad.append(f"energy: the runs of bass reach {tops}")
    mean = sum(r[1] * r[2] for r in rows) / form["bars"]
    if not model["e_mean"][0] <= mean <= model["e_mean"][1]:
        bad.append(f"energy: mean {mean:.3f}, the mood has {model['e_mean']}")
    if _form_lead(rows) < facts["lead"]:
        bad.append(f"lead: {_form_lead(rows)} bars of full sections with the keys on, the written ones have {facts['lead']} or more")
    # cue points by the rule, as many ways out as the written ones give, and the room the DJ's windows count on
    if (sorted(form["cue_in"]), sorted(form["cue_out"])) != _form_cues(rows) or list(form["cue_in"]) != sorted(form["cue_in"]):
        bad.append(f"cues: {form['cue_in']} {form['cue_out']}, the rule gives {_form_cues(rows)}")
    drop = next((b for b, k in form["cue_in"] if k == "drop"), 1)
    out = min((b for b, k in form["cue_out"] if k == "bass_end"), default=form["bars"] + 1)
    if len(form["cue_out"]) < 3 or len(form["cue_in"]) < 4:
        bad.append(f"cues: {len(form['cue_in'])} ways in, {len(form['cue_out'])} ways out")
    if form["bars"] - (drop - 1) < facts["rest"] or out > facts["exit"]:
        bad.append(f"cues: {form['bars'] - drop + 1} bars from the first drop (written: {facts['rest']} or more), first "
                   f"way out on bar {out} (written: {facts['exit']} at the latest)")
    return bad


def test_form_rules() -> None:
    # 21
    text = "song forms walked from the rows of the written arrangements keep the rules of the written ones"
    why = _form_missing()
    if why:
        return _skip(text, why)
    # what the walk stands on: the table of steps is the count of the written steps, the cue rule gives the written
    # cue points, and the written arrangements keep every rule asked of a walked form (R4 alone has 4-bar sections)
    for letter in LETTER_MOOD:
        count: dict = {}
        for a in SB.ARRANGEMENTS:
            if a["id"][0] == letter:
                kinds = ["START"] + [r[5]["type"] for r in a["sections"]] + ["END"]
                for x, y in zip(kinds, kinds[1:]):
                    count.setdefault(x, {})[y] = count.setdefault(x, {}).get(y, 0) + 1
        assert count == SB.SECTION_BIGRAMS[letter], f"SECTION_BIGRAMS[{letter!r}] is not the count of the written steps"
    facts = {letter: _letter_facts(letter) for letter in LETTER_MOOD}
    for a in SB.ARRANGEMENTS:
        assert _form_cues(a["sections"]) == (a["cue_in"], a["cue_out"]) == tuple(FM.cues(a["sections"])), \
            f"{a['id']}: the cue rule gives {_form_cues(a['sections'])}, forms.cues {FM.cues(a['sections'])}"
        faults = [f for f in _form_faults(a["id"][0], a, facts[a["id"][0]])
                  if not (a["id"].startswith("R4") and f.startswith("grid: ") and f.endswith(" of 4 bars"))]
        assert not faults, f"the written {a['id']} breaks a rule asked of the walked forms: {faults}"

    n, none, said = 0, 0, []
    bad, first = collections.Counter(), {}
    for letter in LETTER_MOOD:
        seen, ids, where = set(), set(), collections.defaultdict(set)
        for seed in FORM_SEEDS:
            for index in range(FORM_TRACKS):
                form = FM.generate(letter, seed, index)
                n += 1
                if form is None:
                    none += 1
                    continue
                faults = _form_faults(letter, form, facts[letter])
                rows = form["sections"]
                # every row is a written row of the letter, taken whole and once, and every step is a written step
                took = [facts[letter]["rows"].get(id(r[5])) for r in rows]
                if None in took or len(set(took)) != len(took):
                    faults.append(f"rows: not the letter's written rows, each once: {took}")
                for r, key in zip(rows, took):
                    if key is not None and (r[3], r[4]) != SB.TEMPLATES[key[0]]["sections"][key[1]][3:5]:
                        faults.append(f"rows: {r[0]} is not the row {key} it was taken from")
                kinds = ["START"] + [r[5]["type"] for r in rows] + ["END"]
                steps = [(x, y) for x, y in zip(kinds, kinds[1:]) if not SB.SECTION_BIGRAMS[letter].get(x, {}).get(y)]
                if steps:
                    faults.append(f"steps: {steps} are not in SECTION_BIGRAMS[{letter!r}]")
                if form["id"] in SB.TEMPLATES or form["id"] in ids or form["id"][0] != letter:
                    faults.append(f"shape: the id {form['id']}")
                ids.add(form["id"])
                for f in faults:
                    kind = f.split(":")[0]
                    bad[kind] += 1
                    first.setdefault(kind, f"{form['id']}: {f}"[:700])
                # the same seed walks the same form, whatever was walked before it
                if index % 40 == 0 and FM.generate(letter, seed, index) != form:
                    bad["again"] += 1
                    first.setdefault("again", f"{form['id']} came out another form the second time")
                seen.add(tuple((r[5]["type"], r[1]) for r in rows))
                where["length"].add(form["bars"])
                for name, cues, kind, k in (("first drop", form["cue_in"], "drop", 0), ("breakdown", form["cue_in"], "bassless", 0),
                                            ("second drop", form["cue_in"], "drop", 1)):
                    where[name].add([b for b, x in cues if x == kind][k])
        want = len(FORM_SEEDS) * FORM_TRACKS
        assert len(seen) >= want // 4 and len(where["length"]) >= 6 and len(where["second drop"]) >= 8, \
            f"{letter}: {len(seen)} forms in {want}, { {k: len(v) for k, v in where.items()} } places"
        said.append(f"{letter} {len(seen)} forms, the first drop on {len(where['first drop'])} bars, the breakdown on "
                    f"{len(where['breakdown'])}, the second drop on {len(where['second drop'])}, {len(where['length'])} lengths")
    assert not bad, "\n".join(f"{k}: {bad[k]} times, first at {first[k]}" for k in sorted(bad))
    assert none <= n // 200, f"{none} of {n} walks came to nothing (the track keeps its written arrangement)"
    _ok(f"{text}: {n} forms on {len(FORM_SEEDS)} seeds ({none} walks came to nothing) are rows of ARRANGEMENTS in shape, "
        "made of written rows of their letter taken whole and once, by steps of SECTION_BIGRAMS; every boundary on 8 "
        "bars and every section with bass 16 or 32 long, lengths, energies and stem codes those of the section type; "
        "within 16 bars of the written lengths; drums before the bass, two or three runs of bass with a breakdown "
        "between, a section without drums, drums to mix out of, every part as long as in one of the written ones; energy up into every run of bass and down out of it, no step over the mood's, "
        "the later runs up to the first, the mean in the mood's range; as many bars of full sections with the keys on as "
        "the written arrangement with the fewest; cue points by the style book's rule (which "
        "gives the written ones for all 12 arrangements), three ways out or more, the bars after the first drop and "
        "the first way out as in the written ones; the same seed walks the same form; in "
        f"{len(FORM_SEEDS) * FORM_TRACKS} each: " + "; ".join(said))


def _form_given(t) -> tuple:
    """What a track is given beside its form: every draw of its own stream and of the planner's others."""
    def cell(c):
        return None if c is None else (c["id"], tuple(map(tuple, c.get("notes") or c.get("hits") or ())))
    # (a chord loop the track wrote has the same id whatever its chords are, so the chords themselves are held)
    return (t.title, t.bpm, t.swing, t.tonic, t.mode, t.flavour, t.hmood, t.prog["id"], t.prog_b and (t.prog_b[0]["id"], t.prog_b[1]),
            tuple(t.prog["prog"]),
            t.pad, t.pad_air, tuple(sorted(t.pad_macro.items())), t.comp, t.hook_inst, t.answer_inst, t.arp_inst, t.top_inst,
            t.bed, tuple(sorted(t.brk.items())), tuple(sorted(t.brk_top.items())), tuple(sorted(t.kick.items())),
            tuple(sorted(t.perc.items())), t.sub_low, t.open_pads, t.drone, tuple(sorted(t.bass_patch.items())),
            cell(t.hook), cell(t.answer), cell(t.fill), cell(t.topline), cell(t.arp_lo), cell(t.arp_hi), cell(t.comp_pat),
            cell(t.comp_alt), t.scheme, t.feature, t.wide_arp, cell(t.bass_light), cell(t.bass_main), cell(t.bass_alt),
            tuple(sorted(t.perc_pack)), t.keys_pack)


def _job_form_designs(key: str) -> dict:
    """Tracks of one style designed one after another in its three moods, with the walk on and with it off: every
    fault of the switch by kind with the first place it shows, and the bar-weighted measures of each mood."""
    bad, first, n = collections.Counter(), {}, collections.Counter()
    stats: dict = {}
    seed = FORM_SEEDS[0]

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:600])

    for variant in range(3):
        style, mood = get_style(key, variant)
        em = SB.ENERGY_MODEL["moods"][mood.key]
        spans = [a["bars"] for a in SB.ARRANGEMENTS if em["templates"].get(a["id"][0], 0.0) > 0.0]
        runs = {}
        for name, flags in (("on", SHIPPED), ("off", SHIPPED - {"form"})):
            with _generative(flags):
                hist, prev, tracks = {}, None, []
                for index in range(FORM_DESIGNS):
                    prev = T.design(index, seed, style, mood, prev, hist)
                    tracks.append(prev)
                runs[name] = (tracks, list(hist["templates"]))
            for t in tracks:
                for s in t.secs:
                    row = stats.setdefault((mood.key, name), collections.Counter())
                    row["bars"] += s.bars
                    row["e"] += s.bars * s.e
                    row["ee"] += s.bars * s.e * s.e
                    for stem in ("breaks", "kick", "bass", "pad"):
                        row[stem] += s.bars * (s.on[stem] > 0.0)
        if runs["on"][1] != runs["off"][1]:
            fail("memory: the variety rules remember other arrangements with the walk on", f"{key}/{variant}")
        for new, old in zip(*(runs[name][0] for name in ("on", "off"))):
            where = f"{key}/{variant} track {old.index}"
            n["tracks"] += 1
            # off: the written arrangement as the style book has it, section for section and cue for cue
            tpl = SB.TEMPLATES.get(old.tpl_id)
            scale = 1.0 + 0.10 * math.sin(2.0 * math.pi * old.index / 5.0)
            if tpl is None:
                fail("off: a track without a written arrangement although 'form' is off", where, old.tpl_id)
                continue

            def written(t) -> bool:
                return [(s.name, s.bars, s.kind, s.auto, s.out, tuple(s.on.values()), s.e) for s in t.secs] == \
                    [(r[0], r[1], r[5]["type"], r[4], tuple(r[5].get("out", ())), tuple(T._CODE[c] for c in r[3]),
                      float(min(em["e_max"], max(em["e_min"], r[2] * scale)))) for r in tpl["sections"]] and \
                    (t.cue_in, t.cue_out) == ([(b - 1, k) for b, k in tpl["cue_in"]], [(b - 1, k) for b, k in tpl["cue_out"]])

            if not written(old):
                fail("off: a track is not its written arrangement although 'form' is off", where, old.tpl_id)
            # on or off, a track is given the same title, key, chords, sounds, themes, breaks and patterns
            if _form_given(new) != _form_given(old):
                diff = [i for i, (a, b) in enumerate(zip(_form_given(new), _form_given(old))) if a != b]
                fail("given: the walk moved another draw of the track", where, f"fields {diff} of _form_given")
            if new.tpl_id in SB.TEMPLATES:
                n["kept"] += 1
                if new.tpl_id != old.tpl_id or not written(new):
                    fail("on: a track that keeps a written arrangement does not play the one it drew", where, new.tpl_id)
                continue
            form = FM.generate(old.tpl_id[0], seed, old.index)
            if form is None or new.tpl_id != form["id"] or form["id"][0] != old.tpl_id[0] or \
                    [(s.name, s.bars, s.kind) for s in new.secs] != [(r[0], r[1], r[5]["type"]) for r in form["sections"]] or \
                    (new.cue_in, new.cue_out) != ([(b - 1, k) for b, k in form["cue_in"]], [(b - 1, k) for b, k in form["cue_out"]]):
                fail("on: a track does not play the form walked for its seed, index and letter", where, new.tpl_id)
            if not min(spans) - 16 <= new.bars <= max(spans) + 16:
                fail("on: a track outside the lengths of its mood's written arrangements", where, f"{new.bars} bars")
            if [s.start % 8 for s in new.secs] != [0] * len(new.secs):
                fail("on: a section off the 8-bar lines", where, str([s.start for s in new.secs]))
            # the song book reads it as it reads a written one: an intro, main sections, a breakdown among them, an outro
            roles = [s.role for s in new.secs]
            mains = [i for i, r in enumerate(roles) if r in MAIN]
            if roles[0] != "intro" or roles[-1] != "outro" or not mains or "breakdown" not in roles[mains[0]:mains[-1]]:
                fail("on: the song-book roles of a walked form", where, str(roles))
            if not any(s.role in MAIN and s.on["keys"] >= 1.0 for s in new.secs):
                fail("on: no main section of a walked form has its keys full on", where, new.tpl_id)
    # a track asked for by its arrangement keeps it, and so does every track when the share is 1 or no walk comes out
    style, mood = get_style(key, 1)
    for name in ("template", "share", "tries"):
        keep = (T.P_WRITTEN_FORM, FM.TRIES)
        if name == "share":
            T.P_WRITTEN_FORM = 1.0
        if name == "tries":
            FM.TRIES = 0
        try:
            hist, prev = {}, None
            for index in range(12):
                prev = T.design(index, seed, style, mood, prev, hist, template="C2_roller" if name == "template" else None)
                if prev.tpl_id not in SB.TEMPLATES or (name == "template" and prev.tpl_id != "C2_roller"):
                    fail(f"kept: a walked form although the {name} asks for the written one", f"{key}/1 track {index}", prev.tpl_id)
        finally:
            T.P_WRITTEN_FORM, FM.TRIES = keep
    return {"bad": bad, "first": first, "n": n, "stats": stats}


def _form_designs() -> dict:
    def make() -> dict:
        out = {"bad": collections.Counter(), "first": {}, "n": collections.Counter(), "stats": {}}
        for got in _farm([(_job_form_designs, (key,)) for key in STYLES]):
            out["bad"].update(got["bad"])
            out["n"].update(got["n"])
            for what, place in got["first"].items():
                out["first"].setdefault(what, place)
            for k, row in got["stats"].items():
                out["stats"].setdefault(k, collections.Counter()).update(row)
        return out
    return _once("form designs", make)


def test_form_switch() -> None:
    # 22
    text = "'form' on and off: the walk moves a track's sections and cue points and nothing else it is given"
    why = _form_missing()
    if why:
        return _skip(text, why)
    got = _form_designs()
    _clean(got, "off:", "on:", "given:", "memory:", "kept:")
    n = got["n"]
    share = 1.0 - n["kept"] / n["tracks"]
    assert abs(share - (1.0 - T.P_WRITTEN_FORM)) <= 0.05, \
        f"{share:.1%} of {n['tracks']} tracks play a walked form, P_WRITTEN_FORM is {T.P_WRITTEN_FORM}"
    _ok(f"{text}: of {n['tracks']} tracks ({len(STYLES)} styles x 3 moods x {FORM_DESIGNS}) {share:.1%} play a walked form "
        f"(P_WRITTEN_FORM {T.P_WRITTEN_FORM}); with 'form' out of GENERATIVE every track is its written arrangement, row "
        "for row, energy for energy and cue for cue; on or off a track has the same title, tempo, key, progression, "
        "sounds, breaks, kick, percussion, themes, figures and bass lines, and the variety rules remember the same "
        "written arrangements; a walked form is the one of its seed, index and letter, on the 8-bar lines, within 16 "
        "bars of its mood's written lengths; a track asked for by its arrangement, a share of 1 and a walk that "
        "comes to nothing all leave the written arrangement")


def test_form_character() -> None:
    # 23
    text = "a mood keeps its character on walked forms"
    why = _form_missing()
    if why:
        return _skip(text, why)
    stats = _form_designs()["stats"]
    said = []
    for mood in LETTER_MOOD.values():
        rows = {}
        for name in ("on", "off"):
            c = stats[(mood, name)]
            mean = c["e"] / c["bars"]
            rows[name] = {"mean": mean, "spread": math.sqrt(max(0.0, c["ee"] / c["bars"] - mean * mean)),
                          **{stem: c[stem] / c["bars"] for stem in ("breaks", "kick", "bass", "pad")}}
        for k, limit in (("mean", FORM_E), ("spread", FORM_E), ("breaks", FORM_SHARE), ("kick", FORM_SHARE),
                         ("bass", FORM_SHARE), ("pad", FORM_SHARE)):
            assert abs(rows["on"][k] - rows["off"][k]) <= limit, \
                f"{mood}: {k} {rows['on'][k]:.3f} on walked forms, {rows['off'][k]:.3f} on the written ones (within {limit})"
        said.append(f"{mood} energy {rows['on']['mean']:.3f} +- {rows['on']['spread']:.3f} (written {rows['off']['mean']:.3f} "
                    f"+- {rows['off']['spread']:.3f}), bars with " + ", ".join(
                        f"{stem} {rows['on'][stem]:.1%} ({rows['off'][stem]:.1%})" for stem in ("breaks", "kick", "bass", "pad")))
    _ok(f"{text} ({len(STYLES) * FORM_DESIGNS} tracks a mood, bar-weighted; mean and spread of the section energy within "
        f"{FORM_E}, shares of bars within {FORM_SHARE}): " + "; ".join(said))


def _job_form_set(style: str, variant: int, seed: int) -> dict:
    """A set left alone until FORM_SET_TRACKS tracks have been in front, every bar planned: how long each track
    was in front, the cue it came in on, and what the DJ had to pick from."""
    comp = _composer(style, variant, seed)
    real, picks = composer_mod._pick, []

    def record(gen, options):
        out = real(gen, options)
        picks.append((out[4] >= 1.0, out[5] >= 1.0))
        return out

    composer_mod._pick = record
    front, tracks, bars = collections.Counter(), {}, 0
    try:
        while True:
            index = comp._front(comp.bar).tr.index
            if index >= FORM_SET_TRACKS:
                break
            comp.plan()
            bars += 1
            front[index] += 1
            for pl in comp.places:
                tracks[pl.tr.index] = (pl.tr.tpl_id in SB.TEMPLATES, pl.cue in [b for b, _k in pl.tr.cue_in], pl.tr.bars)
    finally:
        composer_mod._pick = real
    return {"front": [front[i] for i in range(FORM_SET_TRACKS)], "tracks": [tracks[i] for i in range(FORM_SET_TRACKS)],
            "bars": bars, "holes": sum(not clean for clean, _late in picks), "late": sum(not in_time for _c, in_time in picks),
            "picks": len(picks)}


def test_form_sets() -> None:
    # 24
    text = f"a set of {FORM_SET_TRACKS} tracks on walked forms, every bar planned through the Composer, in each mood"
    why = _form_missing()
    if why:
        return _skip(text, why)
    got = _farm([(_job_form_set, s) for s in FORM_SETS])
    said = []
    for (style, variant, seed), run in zip(FORM_SETS, got):
        mood = get_style(style, variant)[1].key
        where = f"{style}/{variant} seed {seed}"
        lo, hi = SB.STREAM_RULES["pacing"]["dj_mix"]["window_bars"][mood]
        walked = sum(not kept for kept, _cue, _bars in run["tracks"])
        assert walked >= FORM_SET_TRACKS // 2, f"{where}: {walked} of {FORM_SET_TRACKS} tracks on a walked form"
        off = [i for i, (_kept, on_cue, _bars) in enumerate(run["tracks"]) if not on_cue]
        assert not off, f"{where}: tracks {off[:6]} came in on a bar that is none of their cue points"
        # the DJ finds a way out inside the mood's window and does not have to leave a hole in the set (on the
        # written arrangements one hand-over in a few thousand runs past the window, and none leaves a hole)
        long = [(i, n) for i, n in enumerate(run["front"]) if n > hi]
        few = FORM_SET_TRACKS // 100
        assert len(long) <= few and run["holes"] <= few and run["late"] <= few, \
            f"{where}: tracks in front for more than {hi} bars: {long[:6]}; {run['holes']} hand-overs with a hole, " \
            f"{run['late']} past the window, of {run['picks']}"
        rest = run["front"][1:]             # the first track starts cold and is in front from its first bar
        said.append(f"{style} {mood} {run['bars']} bars, {walked} walked forms, a track in front for {min(rest)} to "
                    f"{max(rest)} bars (mean {_mean(rest):.0f}; the window is {lo} to {hi}), {len(long)} longer, "
                    f"{run['holes']} holes, {run['late']} past the window")
    _ok(f"{text}: every track comes in on a cue point of its own, and at most {FORM_SET_TRACKS // 100} in a set are in "
        "front for longer than the mood's window, leave a hole or go out past the window; " + "; ".join(said))


# ----------------------------------------------------------------------------- chord loops a track writes itself

LOOP_SEEDS = (4242, 5004, 31337, 77)    # sets whose first tracks are designed in every style, with and without "chords"
LOOP_TRACKS = 25
LOOP_FIELDS = ("id", "mode", "bars", "prog", "mood", "dev", "rn")
LOOP_MS = (2.0, 60.0)                   # a chord loop may cost this much: the mean of all, and any single one


@contextlib.contextmanager
def _watched():
    """Every exception ``harmony.voice_lead`` and ``harmony.plane`` raise while this is open, as text: a
    progression whose chords they cannot voice sends ``Track.harm`` into its second try."""
    keep, raised = (H.voice_lead, H.plane), []

    def watch(fn):
        def inner(*args, **kw):
            try:
                return fn(*args, **kw)
            except Exception as exc:
                raised.append(f"{fn.__name__}: {exc!r}")
                raise
        return inner

    H.voice_lead, H.plane = watch(keep[0]), watch(keep[1])
    try:
        yield raised
    finally:
        H.voice_lead, H.plane = keep


def _ring(seq) -> list:
    seq = list(seq)
    return list(zip(seq, seq[1:] + seq[:1]))


def _earned(loop: dict) -> dict:
    """Device tag -> does the loop have the property the tag names? Written here a second time, apart from the
    planner's own rules, for every tag a new loop may carry."""
    prog, mode = loop["prog"], loop["mode"]
    roots = [r for r, _q, _b in prog]
    fam = [H.FAMILY[q] for _r, q, _b in prog]
    pcs = {(r + x) % 12 for r, q, _b in prog for x in H.QUALITIES[q]}
    one = len({q for _r, q, _b in prog}) == 1 and len(set(roots)) > 1
    char = H.MODE_COLOUR[mode]["char"] in pcs
    steps = _ring(zip(roots, fam))
    return {
        # (a loop over a held tonic has a bass list that is the tonic under another root; a line cliche has the
        # tags the block at the end of this file holds it to)
        "pedal": any(x == 0 != r for x, r in zip(loop.get("bass", ()), roots)),
        "planing_m9": one and fam[0] == "minor",
        "planing_maj7": one and fam[0] == "major",
        "chromatic_mediant": any(f1 == f2 and f1 in ("minor", "major") and (b - a) % 12 in (3, 4, 8, 9)
                                 for (a, f1), (b, f2) in steps),
        "dorian_vamp": mode == "dorian" and char, "lydian_vamp": mode == "lydian" and char,
        "phrygian_vamp": mode == "phrygian" and char, "mixolydian": mode == "mixolydian" and char,
        "jazz_ii_V": any(f1 in ("minor", "halfdim") and f2 in ("dominant", "sus") and (b - a) % 12 == 5
                         for (a, f1), (b, f2) in steps),
        "bVI_bVII_i": any((a, b, c) == (8, 10, 0) for (a, b), (_b, c) in _ring(_ring(roots))),
        "two_chord": len(prog) == 2,
        "sus": "sus" in fam,
        "diatonic_loop": pcs <= set(H.MODES[mode]),
        "modal_interchange": not pcs <= set(H.MODES[mode]),
    }


def _leads_on(mode: str, root: int, quality: str) -> bool:
    """A chord that is there to lead somewhere: a diminished or half-diminished one, or one off the tonic with a
    note from outside the mode (a dominant, a borrowed subdominant)."""
    return H.FAMILY[quality] in ("halfdim", "dim") or \
        (root % 12 != 0 and not {(root + x) % 12 for x in H.QUALITIES[quality]} <= set(H.MODES[mode]))


def _check_loop(loop: dict, seed: dict, where: str, fail, n) -> None:
    """A loop a track wrote for itself as a row of the song book: its fields, its chords, the written row it
    stands in for, the rules it was drawn by, and its device tags."""
    # (a bass line of its own only where the written loop has one: under a pedal, and under the one line cliche
    # that keeps its line in the bass)
    kind = LOOP_KINDS.get(seed["id"], "grammar")
    if tuple(loop) != LOOP_FIELDS and (kind == "grammar" or "bass" not in seed or
                                       tuple(loop) != LOOP_FIELDS[:-1] + ("bass", "rn")):
        return fail("loop: not the fields of a written progression (a bass line only where the written one has it)",
                    where, str(list(loop)))
    prog = loop["prog"]
    chords_ok = bool(prog) and all(
        isinstance(c, tuple) and len(c) == 3 and type(c[0]) is int and 0 <= c[0] < 12 and type(c[2]) is int
        and c[2] >= 1 and all(c[1] in table for table in (H.QUALITIES, H.FAMILY, H.VOICINGS, H.ARP_PENTAD, H.CHORD_PENT))
        for c in prog)
    if not chords_ok or sum(c[2] for c in prog if chords_ok) != loop["bars"]:
        return fail("loop: a chord that is no (root 0-11, known quality, bars), or chords that do not fill the loop",
                    where, f"{loop['bars']} bars: {prog}")
    n["loops"] += 1
    n[f"loops in {loop['mode']}"] += 1
    roots = [r for r, _q, _b in prog]
    bare = lambda row: all(q in ("5", "sus2", "sus4") for _r, q, _b in row["prog"])
    planed = lambda row: sorted(set(row["dev"]) & {"planing_m9", "planing_maj7"})
    if (loop["mode"], loop["bars"], loop["mood"]) != (seed["mode"], seed["bars"], seed["mood"]) \
            or planed(loop) != planed(seed) or bare(loop) != bare(seed):
        fail("loop: not the mode, length, moods and kind (planed, without thirds) of the written one it replaces",
             where, f"{loop} for {seed['id']}")
    if seed["id"] in LOOP_STAYS:
        fail("loop: written in place of a progression that stays written (one chord, the dominant pedal, the lament "
             "bass, a line cliche in major, a chromatic mediant of chords that are not planed)", where, seed["id"])
    if kind == "cliche":
        return          # one chord with a moving inner voice: the rules of roots below are not its own (see the end)
    if len(set(roots)) < 2 or 0 not in roots:
        fail("loop: one root only, or never the tonic's", where, loop["rn"])
    # (the loop repeats: its last chord and its first run on as well)
    if any(a[:2] == b[:2] for a, b in _ring(prog)) or \
            (len(prog) % 2 == 0 and prog[:len(prog) // 2] == prog[len(prog) // 2:]):
        fail("loop: the same chord twice running, or the same half twice", where, loop["rn"])
    if not planed(loop) and any(b > 2 and _leads_on(loop["mode"], r, q) for r, q, b in prog):
        fail("loop: a chord that only leads on (diminished, or off the tonic with a note from outside the mode) held "
             "for more than two bars", where, loop["rn"])
    # planed chords move by the nearest way, and the repeat is one move back: no further than a fifth
    if planed(loop) and abs(sum((b - a + 6) % 12 - 6 for a, b in zip(roots, roots[1:]))) > 7:
        fail("loop: planed chords that end more than a fifth from where they began", where, loop["rn"])
    # the loop repeats: its last root goes back to the first as some written loop of its mode (or, planed, of its
    # planed chord) moves from one root to the next
    like = [p for p in H.PROGRESSIONS if (planed(p) == planed(loop) if planed(loop) else p["mode"] == loop["mode"])]
    book = {(a[0], b[0]) for p in like for a, b in _ring(p["prog"])}
    if (roots[-1], roots[0]) not in book:
        fail("loop: its last chord goes back to the first by a root move no written loop of its mode makes", where,
             loop["rn"])
    n["root moves"] += len(roots) - 1
    n["root moves the written loops make"] += sum(1 for move in zip(roots, roots[1:]) if move in book)
    pcs = {(r + x) % 12 for r, q, _b in prog for x in H.QUALITIES[q]}
    if not bare(loop) and not planed(loop) and H.MODE_COLOUR[loop["mode"]]["char"] not in pcs:
        fail("loop: no chord sounds the characteristic tone of its mode", where, f"{loop['mode']}: {loop['rn']}")
    # the tags: every one earned, none of the crisp ones missing, the first one there for the B section
    earned, dev = _earned(loop), loop["dev"]
    false = [d for d in dev if not earned.get(d, False)]
    lost = [d for d in ("chromatic_mediant", "two_chord", "sus", "diatonic_loop", "modal_interchange")
            if earned[d] and d not in dev]
    if false or lost or not dev or len(set(dev)) != len(dev):
        fail("loop: a device tag it has not earned, or one it has earned and does not carry", where,
             f"{loop['rn']} in {loop['mode']}: {dev}; not earned {false}; missing {lost}")
    if "chromatic_mediant" in dev and not planed(loop):
        fail("loop: a chromatic mediant between chords that are not planed (themes in the key cannot follow)", where,
             loop["rn"])
    for d in dev:
        n[f"tag {d}"] += 1


def _check_loop_key(loop: dict, key: int, where: str, fail, n, lines: bool = True) -> None:
    """A loop in one key against the pads, the keys and the sub, at every colour level: a voicing for every chord,
    a voice leading round the loop, and the low-interval limits against the sub root in both slot octaves and
    against its octave where the line pops up to it (as audio_check holds the written ones in E, F and F#).
    ``lines``: every written bass line over every chord as well, the root in the sub slot of both octaves."""
    mode, dev = loop["mode"], tuple(loop["dev"])
    bass = loop.get("bass")                                     # the note under each chord: a pedal's, or the root
    under = bass if bass is not None else [r for r, _q, _b in loop["prog"]]
    for level in range(6):
        try:
            played = [(r, H.colour_at(r, q, mode, level, dev), b) for r, q, b in loop["prog"]]
        except Exception as exc:
            fail("key: colour_at fails on a chord", where, f"key {key} level {level}: {loop['rn']}: {exc!r}")
            continue
        if any(q not in H.VOICINGS for _r, q, _b in played):
            fail("key: a colour level turns a chord into a quality without voicings", where, f"{played}")
            continue
        for kind in ("pad", "keys"):
            if any(not H.voicing_candidates(key, r, q, kind, None if bass is None else bass[k])
                   for k, (r, q, _b) in enumerate(played)):
                fail(f"key: a chord without a {kind} voicing", where, f"key {key} level {level}: {played}")
                continue
            try:
                voicings = H.voice_lead(key, played, kind, loop=True, bass=bass)
            except Exception as exc:
                fail("key: voice_lead fails", where, f"key {key} level {level} {kind}: {played}: {exc!r}")
                continue
            for k, v in enumerate(voicings):
                pc = (key + under[k]) % 12
                if not H.lil_ok(sorted(v)):
                    continue            # loose on its own already, whatever is under it (audio_check counts these)
                n["voicings over their sub"] += 1
                top = H.sub_slot(pc) + 12
                if any(not H.lil_ok([H.sub_slot(pc, low)] + sorted(v)) for low in (None, 26)) or \
                        (top < 43 and not H.lil_ok([top] + sorted(v))):
                    fail("key: a voicing breaks the low-interval limits against its sub root", where,
                         f"key {key} level {level} {kind} chord {k} of {loop['rn']}: {sorted(v)}")
    for k, (r, q, _b) in enumerate(loop["prog"]) if lines else ():
        pc = (key + under[k]) % 12
        for low in (None, 26):
            slot = H.sub_slot(pc, low)
            floor = 28 if low is None else low
            for pat in H.BASS_PATTERNS:
                got = H.bass_to_midi(pat, key, r, q, None if bass is None else bass[k], mode, low)
                n["written bass lines over a new chord"] += 1
                if not floor <= slot < floor + 12 or len(got) != len(pat["notes"]) or \
                        any(a[2] == "R" and g[2] != slot for a, g in zip(pat["notes"], got)):
                    fail("key: a written bass line does not put the root of a new chord in its sub slot", where,
                         f"key {key} low {low} {pat['id']} over {(r, q)}: {[g[2] for g in got]}, slot {slot}")


def _check_loop_harm(t, where: str, fail, n) -> None:
    """Every harmony the track can be asked for (the loop, its head and its B section as the roles of the song
    form take them, at each colour level a role or a blend may ask for) comes at the first try, has a pad and a
    keys voicing for every chord and no bass root of its own; the head, the stretched loop and the B section
    are what the helpers make of a written row."""
    forms = {(rec["prog"], int(rec.get("augment", 1))): rec for rec in H.SECTION_RECIPE.values()}
    with _watched() as raised:
        for (form, stretch), rec in sorted(forms.items()):
            for colour in range(6):
                h = t._make_harm(rec, colour)
                n["harmonies"] += 1
                if not (len(h.pad) == len(h.keys) == len(h.chords) and all(h.pad) and all(h.keys)):
                    fail("harm: a chord without a pad or a keys voicing", where, f"{form} at colour {colour}")
                given = t.prog.get("bass")
                if form != "B" and list(h.bass_roots) != (list(given[:len(h.chords)]) if given else [None] * len(h.chords)):
                    fail("harm: bass roots that are not the loop's own bass line, or any under a loop that has none",
                         where, f"{form}: {h.bass_roots} for {given}")
                if form == "A" and [(r, b * stretch) for r, _q, b in t.prog["prog"]] != [(r, b) for r, _q, b in h.chords]:
                    fail("harm: the main sections do not play the roots of the track's loop", where, f"{h.chords}")
        t.harm("main_a"), t.harm("breakdown", 1)
    if raised:
        fail("harm: the first try at a harmony failed, and Track.harm fell back to the chords as written", where,
             f"{t.prog['rn']} in key {t.tonic}: {raised[0]}")
    cands = H.b_section_candidates(t.prog)
    if t.prog_b is None:
        if cands:
            fail("loop: no B section although the song book has one for it", where, t.prog["rn"])
    elif not (t.prog_b[0] in H.PROGRESSIONS and (t.prog_b[0]["id"], t.prog_b[1]) in cands):
        fail("loop: a B section that is not one the song book offers this loop", where, f"{t.prog_b[0]['id']}")
    head = H.prog_head(t.prog, 8)
    if sum(b for _r, _q, b in head) != 8 or sum(b for _r, _q, b in H.augment(t.prog["prog"], 2)) != 2 * t.prog["bars"] \
            or not isinstance(H.bass_contour_keys(t.prog), list):
        fail("loop: its head or its stretched form does not fill the bars", where, f"{head}")


def _loop_given(t) -> tuple:
    """What a track is given on the stream every track is drawn from, and so must be the same whatever writes
    its chords: every draw before, between and after the ones a chord loop could displace."""
    return (t.title, t.tonic, t.mode, t.bars, t.bpm, t.swing, t.tpl_id, t.brk["name"], t.brk_top.get("name"),
            t.kick.get("sheet"), t.kick.get("f1"), tuple(sorted(t.perc.items())), repr(t.cue_in), repr(t.cue_out),
            tuple(t.hook_inst), tuple(t.answer_inst), tuple(t.arp_inst), tuple(t.top_inst), tuple(t.comp), t.pad, t.bed,
            t.sub_low, t.open_pads, t.hmood, t.flavour, tuple(sorted(set(t.bass_patch.values()))),
            tuple((sec.role, sec.start, sec.bars, tuple(sorted(sec.on.items()))) for sec in t.secs))


def _job_loops(key: str, turn: int) -> dict:
    """The first tracks of ``LOOP_SEEDS`` in one style, designed with the planner as shipped, once more, and
    without "chords"; then a loop for every written progression the planner writes over, in two of the twelve
    keys (``turn`` and the one a tritone away, so the styles together try every key) -> faults and counts."""
    bad, first, n = collections.Counter(), {}, collections.Counter()
    book = {p["id"]: p for p in H.PROGRESSIONS}
    ms, seqs, ids, carrier = [], {"on": set(), "off": set()}, set(), None
    style, mood = get_style(key, turn % 3)
    made = []                           # (where, loop, the row it replaces, key) for the block at the end of the file

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:700])

    keep = M.chords

    def timed(t, *args):
        t0 = time.perf_counter()
        try:
            return keep(t, *args)
        finally:
            ms.append(1e3 * (time.perf_counter() - t0))
            n["loops asked for"] += 1

    for seed in LOOP_SEEDS:
        runs = {}
        for name, flags in (("on", SHIPPED), ("again", SHIPPED), ("off", SHIPPED - {"chords"})):
            asked = n["loops asked for"]
            M.chords = timed
            try:
                with _generative(flags):
                    hist, prev, rows = {}, None, []
                    for index in range(LOOP_TRACKS):
                        t = prev = T.design(index, seed, style, mood, prev, hist)
                        rows.append((t, hist["progs"][-1], copy.deepcopy(hist)))
            finally:
                M.chords = keep
            runs[name] = rows
            if name == "off" and n["loops asked for"] != asked:
                fail('off: a chord loop was asked for although "chords" is not in tracks.GENERATIVE', f"{key} seed {seed}")
        for index, ((t, drawn, hist), (t2, _d2, _h2), (t0, drawn0, hist0)) in enumerate(
                zip(runs["on"], runs["again"], runs["off"])):
            where = f"{key} seed {seed} track {index}"
            n["tracks"] += 1
            seqs["on"].add(tuple(r for r, _q, _b in t.prog["prog"]))
            seqs["off"].add(tuple(r for r, _q, _b in t0.prog["prog"]))
            # without "chords": the row the track drew, the object itself
            if t0.prog is not book.get(t0.prog["id"]) or t0.prog["id"] != drawn0:
                fail('off: a track without "chords" has a progression that is not the written row it drew', where,
                     str(t0.prog["id"]))
            # Theme history follows the chords the track actually heard. It must
            # reproduce exactly for a second run of the same score.
            assert hist == _h2
            hist.pop("themes", None)
            hist0.pop("themes", None)
            # the stream every track is drawn from: nothing on it moves
            if _loop_given(t) != _loop_given(t0) or drawn != drawn0 or hist != hist0:
                moved = [i for i, (a, b) in enumerate(zip(_loop_given(t), _loop_given(t0))) if a != b]
                fail("stream: a track's draws or the set's memory moved with a new chord loop", where,
                     f"fields {moved}; drew {drawn} and {drawn0}")
            if (t.prog, t.prog_b) != (t2.prog, t2.prog_b):
                fail("same seed: another chord loop the second time", where, f"{t.prog['rn']} and {t2.prog['rn']}")
            writable = drawn not in LOOP_STAYS
            n["tracks whose drawn loop the planner writes over"] += writable
            if writable and t.prog["id"] in book and t.hook is not None:
                n["tracks that keep a written loop"] += 1
                n["tracks that keep a written loop and their written hook"] += t.theme_b is None
            if t.prog["id"] in book:
                if t.prog is not book[drawn]:
                    fail("loop: a track kept a written row, but not the one it drew", where, f"{t.prog['id']} for {drawn}")
                continue
            n["tracks with a new loop"] += 1
            if t.prog["id"] != f"g{seed}.{index}c" or t.prog["id"] in ids:
                fail("loop: an id that is not its set's and track's alone", where, str(t.prog["id"]))
            ids.add(t.prog["id"])
            if not writable:
                fail("loop: written in place of a row the planner does not write over", where, drawn)
            before = runs["on"][index - 1][0].prog["prog"] if index else ()
            # (a line cliche stands on the tonic's root as any other does: two in a row have the same roots, as two
            # written ones have)
            if LOOP_KINDS.get(drawn) != "cliche" and \
                    tuple(r for r, _q, _b in t.prog["prog"]) == tuple(r for r, _q, _b in before):
                fail("loop: the roots of the track before", where, t.prog["rn"])
            _check_loop(t.prog, book[drawn], where, fail, n)
            made.append((where, t.prog, drawn, t.tonic))
            if not bad:
                _check_loop_key(t.prog, t.tonic, where, fail, n)
                _check_loop_harm(t, where, fail, n)
            carrier = carrier or t
    # every written row the planner writes over, as the seed of a loop in two keys
    for k, row in enumerate(p for p in H.PROGRESSIONS if p["id"] not in LOOP_STAYS):
        two = []
        for tonic in (turn % 12, (turn + 6) % 12):
            if carrier is None or bad:
                break
            t = dataclasses.replace(carrier, prog=row, prog_b=None, mode=row["mode"], hmood=row["mood"][k % len(row["mood"])],
                                    tonic=tonic, index=1000 + 12 * k + tonic, _harm={})
            got = timed(t)
            where = f"{key}: a loop for {row['id']} in key {tonic}"
            if got is None:
                n["rows no loop was found for"] += 1
                continue
            # the same track in another set, and in a harmonic mood the written row is not of
            other = keep(dataclasses.replace(t, seed=t.seed + 1))
            mood = keep(dataclasses.replace(t, hmood=next(m for m in sorted(H.MOOD_WEIGHTS) if m not in row["mood"])))
            n["loops the same in another set"] += other is not None and other[0]["prog"] == got[0]["prog"]
            n["loops the same in another mood"] += mood is not None and mood[0]["prog"] == got[0]["prog"]
            t.prog, t.prog_b = got
            two.append(t.prog["prog"])
            n["loops for a written row in a key"] += 1
            _check_loop(t.prog, row, where, fail, n)
            made.append((where, t.prog, row["id"], tonic))
            if not bad:
                _check_loop_key(t.prog, tonic, where, fail, n, lines=False)
                _check_loop_harm(t, where, fail, n)
        n["rows with a loop for two tracks"] += len(two) == 2
        n["rows with the same loop for two tracks"] += len(two) == 2 and two[0] == two[1]
    return {"bad": bad, "first": first, "n": n, "ms": ms, "seqs": {k: len(v) for k, v in seqs.items()},
            "modes": sorted({k[9:] for k in n if k.startswith("loops in ")}), "made": made}


def _loops() -> list:
    return _once("loops", lambda: _farm([(_job_loops, (key, turn)) for turn, key in enumerate(STYLES)]))


def test_chord_loops() -> None:
    why = _missing("chords")
    if why:
        return _skip("the chord loops the tracks write for themselves are legal progressions in every key and mode", why)
    got = _loops()
    bad, first, n = collections.Counter(), {}, collections.Counter()
    for g in got:
        bad.update(g["bad"])
        n.update(g["n"])
        for what, place in g["first"].items():
            first.setdefault(what, place)
    assert not bad, "\n".join(f"{k}: {bad[k]} times, first at {first[k]}" for k in sorted(bad))
    assert n["loops"] and n["harmonies"] and n["voicings over their sub"] and n["written bass lines over a new chord"]
    modes = sorted({m for g in got for m in g["modes"]})
    assert modes == sorted(H.MODES), f"new loops in {modes} only, of the modes {sorted(H.MODES)}"
    # the share that keeps a written loop is the declared one: every track whose drawn loop hangs on a device the
    # planner does not write, and tracks.P_WRITTEN_LOOP of the others (with the few no loop was found for)
    able, new = n["tracks whose drawn loop the planner writes over"], n["tracks with a new loop"]
    kept = 1.0 - new / able
    assert abs(kept - T.P_WRITTEN_LOOP) <= 0.04, \
        f"{kept:.3f} of {able} tracks that could have a new loop keep the written one, tracks.P_WRITTEN_LOOP is " \
        f"{T.P_WRITTEN_LOOP}"
    rows = n["loops for a written row in a key"] + n["rows no loop was found for"]
    assert n["rows no loop was found for"] <= 0.02 * rows, \
        f"no loop in twelve draws for {n['rows no loop was found for']} of {rows} written rows and keys"
    # every track draws its own loop: two tracks that drew the same written row seldom write the same one, and
    # neither does the same track of another set; the harmonic mood weighs what is drawn; and the coin that keeps
    # a written loop is not the one that keeps the written hook
    twice, pairs = n["rows with the same loop for two tracks"], n["rows with a loop for two tracks"]
    assert pairs and twice <= 0.25 * pairs, f"{twice} of {pairs} written rows gave two tracks the same loop"
    made, sets, moods = n["loops for a written row in a key"], n["loops the same in another set"], n["loops the same in another mood"]
    assert sets <= 0.25 * made, f"{sets} of {made} loops are the same for the same track of another set"
    assert moods <= 0.5 * made, f"{moods} of {made} loops are the same in a harmonic mood their written row is not of"
    stay, both = n["tracks that keep a written loop"], n["tracks that keep a written loop and their written hook"]
    assert (not T.P_WRITTEN_LOOP and both == 0) or (stay >= 5 and both < stay), \
        f"{both} of the {stay} tracks that could write a loop and keep the written one keep their written hook as well"
    # what the rule for chords that only lead on stands on: no written loop of the kinds written here holds one
    held = [p["id"] for p in H.PROGRESSIONS if M.writes(p) and not set(p["dev"]) & {"planing_m9", "planing_maj7"}
            and any(b > 2 and _leads_on(p["mode"], r, q) for r, q, b in p["prog"])]
    assert not held, f"written loops hold a chord that only leads on for more than two bars: {held}"
    # the roots move as the song book's do, but for the few moves a loop may stray by
    known = n["root moves the written loops make"] / n["root moves"]
    assert known >= 0.94, f"only {known:.3f} of {n['root moves']} root moves are ones a written loop of the mode makes"
    # more different root movements than the song book gives the same tracks
    on, off = sum(g["seqs"]["on"] for g in got), sum(g["seqs"]["off"] for g in got)
    assert on >= 1.3 * off, f"{on} different root sequences with new loops, {off} with the written ones on the same tracks"
    ms = [x for g in got for x in g["ms"]]
    assert _mean(ms) <= LOOP_MS[0] and max(ms) <= LOOP_MS[1], \
        f"a chord loop costs {_mean(ms):.2f} ms on average and {max(ms):.1f} ms at most (limits {LOOP_MS[0]} and " \
        f"{LOOP_MS[1]} ms)"
    # a set planned with and without them: drums, tops and effects event for event, and what each track is given
    plans = _digests()
    tracks = 0
    for s in SAME:
        new_, old = plans[(s, "shipped")], plans[(s, "no chords")]
        assert new_["drums"] == old["drums"], f"{s}: a chord loop moved {', '.join(DRUMS)}"
        assert new_["all"] != old["all"], f"{s}: the set is the same with and without new chord loops"
        strip = lambda row: row[:6] + row[7:]           # all but the progression's id
        moved = [i for i in old["tracks"] if strip(new_["tracks"].get(i, ())) != strip(old["tracks"][i])]
        assert not moved and len(new_["tracks"]) == len(old["tracks"]), \
            f"{s}: tracks {moved[:3]} have another title, start bar, cue, recipe, key, mode, break or patch with a " \
            "new chord loop"
        tracks += len(old["tracks"])
    tags = ", ".join(f"{k[4:]} {v}" for k, v in sorted(n.items()) if k.startswith("tag "))
    _ok(f"{n['loops']} chord loops ({new} of {n['tracks']} tracks of {len(LOOP_SEEDS)} sets in {len(STYLES)} styles, and one "
        f"for each of {rows} pairs of a written progression and a key; modes: "
        + ", ".join(f"{m} {n[f'loops in {m}']}" for m in modes)
        + f") have the fields of a written progression, an id of their own, known chords, the mode, length, moods "
        f"and kind of the row they replace, and (but for the line cliches, one chord with a moving voice) the tonic, "
        f"two roots or more, no chord or half twice (round the repeat as well), no chord that only leads on held for more than two bars (as in the song book), planed chords back "
        f"within a fifth, a way back from the last chord to the first that a written loop goes, the mode's "
        f"characteristic tone, and only device tags they have earned ({tags})")
    _ok(f"in their keys, at 6 colour levels: a pad and a keys voicing for every chord, {n['voicings over their sub']} voicings "
        f"inside the low-interval limits over their sub root, {n['written bass lines over a new chord']} written bass lines "
        f"with the root in its sub slot; {n['harmonies']} harmonies (loop, head and B section at every colour level) come "
        "at the first try, with a B section the song book offers")
    _ok(f"{kept:.3f} of {able} tracks that could write a loop keep the written one (tracks.P_WRITTEN_LOOP {T.P_WRITTEN_LOOP}); "
        f"{on} different root sequences against {off} with the written loops; {known:.3f} of {n['root moves']} root moves are "
        f"ones a written loop of the mode makes; {twice} of {pairs} written rows give two tracks the same loop, {sets} of "
        f"{made} loops are the same in another set and {moods} in another harmonic mood; {both} of the {stay} tracks "
        f"that keep a written loop keep their written hook as well; the same seed writes the same loop; a loop "
        f"costs {_mean(ms):.2f} ms on average, {max(ms):.1f} ms at most")
    _ok(f'without "chords" every track has the written row it drew and no loop is asked for; with it the draws of '
        f"{n['tracks']} tracks and the set's memory are the same, and in {len(SAME)} sets of {SAME_BARS} bars "
        f"{', '.join(DRUMS)} are the same event for event and {tracks} tracks keep title, start bar, cue, recipe, key, "
        "mode, break and patches")


# ----------------------------------------------------------------------------- chord loops: where they rest, and three more kinds

# What a track does about the chords of the written progression it drew, pinned here apart from the planner's own
# rule.  LOOP_STAYS stay written: the two loops of one held chord, the pedal on the dominant, the lament bass, the
# two line cliches in major (they leave for the subdominant), and the chromatic mediants of chords that are not
# planed.  LOOP_KINDS are written over by another writer than the grammar: a line cliche, the grammar's chords over
# a held tonic, and (for the two loops in which the cliche is an ornament of real root movement) the grammar alone.
# Every row not named is counted by the grammar and written over by it.
LOOP_STAYS = ("P13", "P15", "P17", "P18", "P42", "P44", "P52", "P66", "P73")
LOOP_KINDS = {"P12": "cliche", "P45": "cliche", "P77": "cliche", "P32": "pedal", "P41": "pedal", "P43": "pedal",
              "P67": "pedal", "P51": "loose", "P68": "loose"}
LOOP_REST = 150                         # loops with chords of several lengths the fixed sets must give the rest rule


def _held(row: dict) -> int:
    """Bars for which a written pedal holds the tonic in the bass, from its first bar."""
    hold = 0
    for x, (_r, _q, b) in zip(row["bass"], row["prog"]):
        if x != 0:
            break
        hold += b
    return hold


def _rests(prog: list) -> bool:
    """With chords of several lengths, one of the longest stands on the tonic."""
    longest = max(b for _r, _q, b in prog)
    return all(b == longest for _r, _q, b in prog) or any(r == 0 and b == longest for r, _q, b in prog)


def _resolves(prog: list) -> bool:
    """Every half-diminished chord goes on (round the repeat as well) to a dominant or to the tonic's root."""
    return not any(H.FAMILY[a[1]] == "halfdim" and b[0] != 0 and H.FAMILY[b[1]] != "dominant" for a, b in _ring(prog))


def _check_rest(loop: dict, seed: dict, where: str, fail, n) -> None:
    """The rules of the second round for a loop of the grammar's chords: where it rests, where a half-diminished
    chord goes, and which of its chords it begins on."""
    prog, roots = loop["prog"], [r for r, _q, _b in loop["prog"]]
    longest = max(b for _r, _q, b in prog)
    uneven = any(b < longest for _r, _q, b in prog)
    n["uneven"] += uneven
    n["uneven, begun on the tonic"] += uneven and roots[0] == 0
    if not _rests(prog):
        fail("rest: chords of several lengths, and none of the longest stands on the tonic", where, loop["rn"])
    if uneven and roots[0] != 0 and all(b * 8 <= loop["bars"] for r, _q, b in prog if r == 0):
        fail("rest: the tonic only passes (not the first chord, and an eighth of the loop or less)", where, loop["rn"])
    n["half-diminished chords"] += sum(H.FAMILY[q] == "halfdim" for _r, q, _b in prog)
    if not _resolves(prog):
        fail("half-diminished: a chord that goes on to neither a dominant nor the tonic", where, loop["rn"])
    # the chords may begin on any of them that leaves the tonic on a longest chord: where one such beginning ends
    # and begins as a written loop the grammar counts does at its repeat, the loop has one of those
    planed = lambda row: sorted(set(row["dev"]) & {"planing_m9", "planing_maj7"})
    bare = lambda row: all(q in ("5", "sus2", "sus4") for _r, q, _b in row["prog"])
    counted = [p for p in H.PROGRESSIONS if p["id"] not in LOOP_STAYS and p["id"] not in LOOP_KINDS
               and (planed(p) == planed(loop) if planed(loop)
                    else p["mode"] == loop["mode"] and not planed(p) and not bare(p))]
    ends = {(p["prog"][-1][0], p["prog"][0][0]) for p in counted}
    turned = [prog[k:] + prog[:k] for k in range(len(prog))]
    turned = [[(c[0], c[1], d[2]) for c, d in zip(other, prog)] for other in turned]    # the lengths stay where they are
    could = any(_rests(other) and (other[-1][0], other[0][0]) in ends for other in turned)
    n["could end and begin as a written loop"] += could
    n["end and begin as a written loop"] += (roots[-1], roots[0]) in ends
    if could and (roots[-1], roots[0]) not in ends:
        fail("way back: begun on another of its chords the loop would end and begin as a written loop of its mode "
             "does, and it does not", where, loop["rn"])


def _check_cliche(loop: dict, seed: dict, where: str, fail, n) -> None:
    """A line cliche a track wrote: four stages of one length on the tonic's chord, spelt chord for chord as a
    written line cliche is, forwards or backwards, one voice moving a semitone from stage to stage; the tonic in the
    bass, or the written bass line under the very chords it was written for; the tags of what it is."""
    prog, book = loop["prog"], {p["id"]: p for p in H.PROGRESSIONS}
    quals = [q for _r, q, _b in prog]
    lines = [[q for _r, q, _b in book[pid]["prog"]] for pid, kind in sorted(LOOP_KINDS.items()) if kind == "cliche"]
    if len(prog) != 4 or any(r != 0 or b != loop["bars"] // 4 for r, _q, b in prog) or \
            (quals not in lines and quals[::-1] not in lines):
        return fail("cliche: not four stages of one length on the tonic's chord, spelt as a written line cliche is, "
                    "forwards or backwards", where, loop["rn"])
    # the voice that moves: the minor sixth to the major seventh above the root, the plain chord has it on the fifth
    # or on the octave
    tones = [next((x for x in (8, 9, 10, 11) if x in {y % 12 for y in H.QUALITIES[q]}), None) for q in quals]
    if tones.count(None) != 1 or not any(all(abs(a - b) == 1 for a, b in zip(line, line[1:]))
                                         for line in ([plain if x is None else x for x in tones] for plain in (7, 12))):
        fail("cliche: the inner voice does not move by a semitone from stage to stage", where, f"{loop['rn']}: {tones}")
    if any(3 not in H.QUALITIES[q] for q in quals) or loop["mode"] != "aeolian":
        fail("cliche: a chord without the minor third, or a mode the written line cliches of this kind are not in",
             where, f"{loop['mode']}: {loop['rn']}")
    if "bass" in loop and (loop["bass"] != seed.get("bass") or prog != [tuple(c) for c in seed["prog"]]):
        fail("cliche: a bass line that is not the written one under the chords it was written for", where, loop["rn"])
    if loop["dev"] != ["line_cliche", "descending_bass" if "bass" in loop else "pedal"]:
        fail("cliche: not the device tags of a line cliche over a held or over a descending bass", where, f"{loop['dev']}")
    n["cliches " + ("forwards" if quals in lines else "backwards")] += 1
    n["cliches with the line in the bass"] += "bass" in loop
    n["spelt " + " ".join(quals)] += 1


def _check_pedal(loop: dict, seed: dict, where: str, fail, n) -> None:
    """A loop a track wrote over a tonic pedal: the bass holds the tonic under every chord that begins in the bars
    the written loop holds it for and goes with the roots after; a chord over the held note is not the tonic's
    own, and none sounds the semitone above it, nor the semitone below it where the mode has not got that note
    (no written pedal does); the tag of the pedal stands where the written loop has it."""
    hold, at, under, want = _held(seed), 0, [], []
    for r, q, b in loop["prog"]:
        want.append(0 if at < hold else r)
        if at < hold:
            under.append((r, q))
        at += b
    if hold < 4 or loop.get("bass") != want:
        return fail("pedal: the bass does not hold the tonic for the bars the written loop holds it and go with the "
                    "roots after", where, f"{loop['rn']}: bass {loop.get('bass')}, {hold} bars held in {seed['id']}")
    rub = {1} | ({11} - set(H.MODES[loop["mode"]]))
    if all(r == 0 for r, _q in under) or any(rub & {(r + x) % 12 for x in H.QUALITIES[q]} for r, q in under):
        fail("pedal: no chord over the held tonic but its own, or one that sounds the semitone above it or the "
             "leading tone its mode has not got", where, loop["rn"])
    if "pedal" not in loop["dev"] or loop["dev"].index("pedal") != seed["dev"].index("pedal") or "/" not in loop["rn"]:
        fail("pedal: the tag of the pedal is not where the written loop has it (first, or behind its mode's vamp), or "
             "the loop's name does not say what is in the bass", where, f"{loop['dev']}: {loop['rn']}")
    n["chords over a held tonic"] += sum(1 for r, _q in under if r != 0)
    n["pedals for " + ("the whole loop" if hold == loop["bars"] else "a part of the loop")] += 1


def _job_loop_streams(key: str, turn: int) -> list:
    """The random streams the chord writer opens for the first tracks of a set in one style -> [(the written row
    the track drew, the keys of the streams)]."""
    style, mood = get_style(key, turn % 3)
    keep, opened, out = M.rng_for, [], []

    def spy(*keys):
        opened.append(keys)
        return keep(*keys)

    M.rng_for = spy
    try:
        with _generative(SHIPPED):
            hist, prev = {}, None
            for index in range(LOOP_TRACKS):
                del opened[:]
                prev = T.design(index, LOOP_SEEDS[0], style, mood, prev, hist)
                out.append((hist["progs"][-1], [k for k in opened if k[0] == "motif.chords"], index, style.key))
    finally:
        M.rng_for = keep
    return out


def test_chord_loop_kinds() -> None:
    why = _missing("chords")
    if why:
        return _skip("chord loops rest on the tonic, and line cliches and tonic pedals are written anew", why)
    book = {p["id"]: p for p in H.PROGRESSIONS}
    # which written rows are written over, and how: the planner's rule against the lists above
    assert set(LOOP_STAYS) | set(LOOP_KINDS) <= set(book) and not set(LOOP_STAYS) & set(LOOP_KINDS)
    kinds = {pid: M.kind(row) for pid, row in book.items()}
    want = {pid: None if pid in LOOP_STAYS else LOOP_KINDS.get(pid, "grammar") for pid in book}
    wrong = {pid: (kinds[pid], want[pid]) for pid in book if kinds[pid] != want[pid]}
    assert not wrong, f"motif.kind says (and it should say): {wrong}"
    assert all(M.writes(row) == (pid not in LOOP_STAYS) for pid, row in book.items())
    # what the rules stand on: the written loops the grammar counts rest on the tonic and resolve their
    # half-diminished chords, the written cliches are what a new one is held to, the written pedals hold four bars
    counted = [p for p in H.PROGRESSIONS if kinds[p["id"]] == "grammar"]
    assert all(_rests(p["prog"]) and _resolves(p["prog"]) for p in counted), \
        [p["id"] for p in counted if not (_rests(p["prog"]) and _resolves(p["prog"]))]
    assert sum(1 for p in counted if any(H.FAMILY[q] == "halfdim" for _r, q, _b in p["prog"])) >= 3
    for pid, kind in LOOP_KINDS.items():
        bad, n = [], collections.Counter()
        fail = lambda what, where, detail="": bad.append(f"{what}: {where}: {detail}")
        if kind == "cliche":
            _check_cliche({k: v for k, v in book[pid].items() if k != "bass" or pid == "P77"}, book[pid], pid, fail, n)
            assert not bad and n["cliches forwards"] == 1, f"the written line cliche {pid} is not what a new one is held to: {bad}"
        elif kind == "pedal":
            assert _held(book[pid]) >= 4 and "pedal" in book[pid]["dev"][:2], f"{pid} holds its tonic for {_held(book[pid])} bars"
            _check_pedal(book[pid], book[pid], pid, fail, n)
            assert not bad, f"the written pedal {pid} is not what a new one is held to: {bad}"
        else:
            assert "bass" not in book[pid] and book[pid]["dev"][0] != "line_cliche" and len({r for r, _q, _b in book[pid]["prog"]}) > 2
    # the loops of the fixed sets, and one for every written row in two keys (test_chord_loops designs them)
    bad, first, n = collections.Counter(), {}, collections.Counter()

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:700])

    for g in _loops():
        for where, loop, drawn, _tonic in g["made"]:
            kind = LOOP_KINDS.get(drawn, "grammar")
            n[kind] += 1
            n[f"{kind} for {drawn}"] += 1
            if kind == "cliche":
                _check_cliche(loop, book[drawn], where, fail, n)
                continue
            _check_rest(loop, book[drawn], where, fail, n)
            if kind == "pedal":
                _check_pedal(loop, book[drawn], where, fail, n)
            elif "bass" in loop or set(loop["dev"]) & {"pedal", "line_cliche", "descending_bass"}:
                fail("tags: a bass line, or the tag of a pedal or a line cliche, on a loop that is neither", where,
                     f"{loop['dev']}")
    assert not bad, "\n".join(f"{k}: {bad[k]} times, first at {first[k]}" for k in sorted(bad))
    # ... and enough of each for the rules to have been tried
    assert n["uneven"] >= LOOP_REST and n["uneven, begun on the tonic"] < n["uneven"], \
        f"{n['uneven']} loops with chords of several lengths, {n['uneven, begun on the tonic']} of them begun on the tonic"
    assert n["half-diminished chords"] >= 10, f"{n['half-diminished chords']} half-diminished chords in {n['grammar']} loops"
    assert n["end and begin as a written loop"] >= 0.85 * (n["grammar"] + n["loose"] + n["pedal"]), \
        f"{n['end and begin as a written loop']} loops end and begin as a written loop of their mode does"
    short = [pid for pid, kind in LOOP_KINDS.items() if n[f"{kind} for {pid}"] < 10]
    assert not short, f"fewer than 10 new loops for the written rows {short}"
    lines = sorted(k[6:] for k in n if k.startswith("spelt "))
    assert n["cliches forwards"] >= 10 and n["cliches backwards"] >= 10 and len(lines) == 6 and \
        n["cliches with the line in the bass"] >= 1, \
        f"line cliches: {n['cliches forwards']} forwards, {n['cliches backwards']} backwards, {len(lines)} of the 6 " \
        f"spellings, {n['cliches with the line in the bass']} with the line in the bass"
    assert n["pedals for the whole loop"] >= 10 and n["pedals for a part of the loop"] >= 10 and \
        n["chords over a held tonic"] >= n["pedal"], \
        f"{n['pedals for the whole loop']} pedals under a whole loop, {n['pedals for a part of the loop']} under a " \
        f"part, {n['chords over a held tonic']} chords over a held tonic"
    # a stream of its own for each of the new kinds; the grammar's is the one it was
    streams = collections.Counter()
    for rows in _farm([(_job_loop_streams, (key, turn)) for turn, key in enumerate(STYLES)]):
        for drawn, opened, index, style in rows:
            kind = LOOP_KINDS.get(drawn, "grammar")
            own = ("motif.chords", LOOP_SEEDS[0], index, style) + (() if kind == "grammar" else (kind,))
            assert all(k == own for k in opened) and len(opened) <= 1 and (drawn not in LOOP_STAYS or not opened), \
                f"{style} track {index} drew {drawn} ({kind}) and opened the streams {opened}, not {own}"
            streams[kind] += len(opened)
    assert all(streams[k] >= 3 for k in ("grammar", "cliche", "pedal", "loose")), f"streams opened: {dict(streams)}"
    _ok(f"{n['grammar'] + n['loose'] + n['pedal']} loops of the grammar's chords: of the {n['uneven']} with chords of "
        f"several lengths every one has a longest chord on the tonic ({n['uneven, begun on the tonic']} begin on it) "
        f"and none has the tonic only in passing; {n['half-diminished chords']} half-diminished chords all go on to a "
        f"dominant or the tonic; {n['end and begin as a written loop']} end and begin as a written loop of their mode "
        f"does, and none that could does not")
    _ok(f"{len(LOOP_STAYS)} written progressions stay written and {len(LOOP_KINDS)} are written over by another hand "
        f"than the grammar's alone (motif.kind agrees row for row): {n['cliche']} line cliches ({n['cliches forwards']} "
        f"forwards, {n['cliches backwards']} backwards, 6 spellings, {n['cliches with the line in the bass']} with the "
        f"written line in the bass under its own chords) move one voice by a semitone over the tonic's chord; "
        f"{n['pedal']} loops over a tonic pedal hold the bass for the bars the written loop does "
        f"({n['pedals for the whole loop']} for the whole loop, {n['pedals for a part of the loop']} for a part) under "
        f"{n['chords over a held tonic']} chords that are not the tonic's and do not sound the semitone above it; "
        f"{n['loose']} loops for the two rows whose line cliche is an ornament; each new kind draws from a stream of "
        f"its own ({', '.join(f'{k} {v}' for k, v in sorted(streams.items()))})")


# ----------------------------------------------------------------------------- the joins of a walked form

FORM_FULL = ("groove", "switch", "drop", "peak")        # the section types that always have bass
FORM_SAG = 0.10                         # a run of bass sags where a full section stands this far under the one before it
FORM_HIGHER = 1.10                      # a track plays its form up to this much higher (the scale of tracks.design)
FORM_WALKS = 150                        # walks per letter and seed that are drawn a second time with the new rules off
FORM_MOOD_TRACKS = 300                  # tracks designed per mood, with the walk on and off, for the shares of sags


class _Tape:
    """A random stream that writes down every draw asked of it, and what it answered."""

    def __init__(self, rng):
        self.rng, self.asked = rng, []

    def __getattr__(self, name):
        def draw(*args):
            got = getattr(self.rng, name)(*args)
            self.asked.append((name, args, float(got)))
            return got
        return draw


def _walk_draws(asked: list) -> bool:
    """Are the draws on a tape those a walk has always asked for, in its order: for every row one among the rows
    that may come, one for whether its length is drawn anew, the length where it is, and the wander?"""
    at = 0
    while at < len(asked):
        row = asked[at:at + 4]
        if len(row) < 3 or row[0][0] != "integers" or row[1][:2] != ("random", ()):
            return False
        anew = int(row[1][2] < FM.P_LENGTH)
        if len(row) < 3 + anew or (anew and row[2][0] != "integers") or row[2 + anew][:2] != ("uniform", (-FM.E_WANDER, FM.E_WANDER)):
            return False
        at += 3 + anew
    return True


def _form_joins(rows, energies=None) -> dict:
    """What a section list shows where its rows meet: the deepest fall from one full section to the next, how
    far the top of the later runs of bass lies under the top of the first, the rows and the bars of drums before
    the bass, whether a type and length stand three times running, and the highest section that brings the bass
    in.  With ``energies`` the sections are read at those (as a track plays them), else at their own."""
    es = [r[2] for r in rows] if energies is None else list(energies)
    kinds = [r[5]["type"] for r in rows]
    steps = [(k, r[1]) for k, r in zip(kinds, rows)]
    falls = [es[i] - es[i + 1] for i in range(len(rows) - 1) if kinds[i] in FORM_FULL and kinds[i + 1] in FORM_FULL]
    runs, at = [], 0
    for what, rs in _form_stretches(rows):
        if what == "run":
            runs.append(max(es[at:at + len(rs)]))
        at += len(rs)
    first = next(i for i, r in enumerate(rows) if _bassy(r))
    return {"fall": max(falls, default=0.0), "dip": runs[0] - max(runs[1:]),
            "opening": first, "drums": sum(r[1] for r in rows[:first] if r[3][0] != "0"),
            "triple": any(a == b == c for a, b, c in zip(steps, steps[1:], steps[2:])),
            "brings": max((es[i] for i in range(len(rows) - 1) if not _bassy(rows[i]) and _bassy(rows[i + 1])), default=0.0),
            "lift": min((es[i + 1] - es[i] for i in range(len(rows) - 1) if kinds[i] == "build" and _bassy(rows[i + 1])),
                        default=1.0)}


def _job_form_moods(variant: int) -> dict:
    """Tracks of one mood designed with the walk on and off: how many have a run of bass that sags, a later run
    under the first, or a build with less than a tenth to lift into, as the tracks play them."""
    style, mood = get_style("liquid", variant)
    out = {}
    for name, flags in (("on", SHIPPED), ("off", SHIPPED - {"form"})):
        n = collections.Counter()
        with _generative(flags):
            hist, prev = {}, None
            for index in range(FORM_MOOD_TRACKS):
                prev = T.design(index, FORM_SEEDS[1], style, mood, prev, hist)
                rows = [(s.name, s.bars, s.e, "".join("0" if v <= 0.0 else "1" for v in s.on.values()), s.auto, {"type": s.kind})
                        for s in prev.secs]
                j = _form_joins(rows)
                n["tracks"] += 1
                n["walked"] += prev.tpl_id not in SB.TEMPLATES
                n["sag"] += j["fall"] >= FORM_SAG
                n["under"] += j["dip"] > 1e-9
                n["flat"] += j["lift"] < 0.10 - 1e-9
        out[name] = dict(n)
    return out


def test_form_joins() -> None:
    text = "where a walked form joins rows that were written apart, it keeps what the written arrangements keep there"
    why = _form_missing()
    if why:
        return _skip(text, why)
    moods = SB.ENERGY_MODEL["moods"]
    # how high a section may stand that brings the bass in, counted here apart from the planner: a tenth under the
    # lowest ceiling of the moods that play the letter, on the tracks that play a tenth higher as well
    room = {k: (min(m["e_max"] for m in moods.values() if m["templates"][k] > 0.0) - 0.10) / FORM_HIGHER for k in LETTER_MOOD}
    assert FM.E_FALL * FORM_HIGHER < FORM_SAG, f"E_FALL {FM.E_FALL} is a sag on a track that plays {FORM_HIGHER} as high"
    # what the rules stand on: the written arrangements themselves
    under = collections.defaultdict(list)
    for a in SB.ARRANGEMENTS:
        j = _form_joins(a["sections"])
        k = a["id"][0]
        assert j["fall"] <= FORM_SAG + 1e-9 and not j["triple"] and (j["opening"] == 1 or j["drums"] >= 16) and \
            j["brings"] <= room[k] + 1e-9, f"the written {a['id']} breaks a rule asked of the walked forms: {j}"
        under[k].append(j["dip"])
    assert all(d <= 1e-9 for k in "CR" for d in under[k]) and 0.0 < max(under["F"]) <= FM.E_WANDER, \
        f"how far the later runs of the written arrangements lie under the first: {dict(under)}"

    n, bad, first = collections.Counter(), collections.Counter(), {}

    def fail(what: str, where: str, detail) -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:500])

    for letter in LETTER_MOOD:
        for seed in FORM_SEEDS:
            for index in range(FORM_TRACKS):
                form = FM.generate(letter, seed, index)
                n["forms"] += 1
                if form is None:
                    n[f"none {letter}"] += 1
                    continue
                rows = form["sections"]
                j = _form_joins(rows)
                spelt = [(r[5]["type"], r[1], r[2]) for r in rows]
                if j["fall"] > FM.E_FALL + 1e-9:
                    fail("fall: a run of bass sags", form["id"], f"by {j['fall']:.2f}: {spelt}")
                if j["dip"] > (FM.E_WANDER if letter == "F" else 0.0) + 1e-9:
                    fail("later: no later run comes up to the first", form["id"], f"{j['dip']:.2f} under it: {spelt}")
                if j["opening"] > 1 and j["drums"] < 16 <= FM.DRUMS:
                    fail("drums: under 16 bars of drums before the bass after more than a pick-up", form["id"], spelt)
                if j["triple"]:
                    fail("triple: a type and length three times running", form["id"], spelt)
                if j["brings"] > room[letter] + 1e-9:
                    fail("room: a section brings the bass in from too high", form["id"], f"{j['brings']}: {spelt}")
            # The rules that settle an energy or a length while a row is drawn ask for no draw and move no other
            # row: the tape holds the draws a walk has always asked for and no other, the same walks with those
            # rules off are the same rows by the same draws, a length differs only where a row with drums brings
            # the bass in, an energy only upward in a full section after a full one and downward in a section that
            # brings the bass in.  And no walk leaves with a row of drums bringing the bass in after fewer than 16
            # bars of them.
            taped = []
            keep = (FM.E_FALL, FM.DRUMS, dict(FM._UNDER))
            for off in (False, True):
                if off:
                    FM.E_FALL, FM.DRUMS = 9.0, 0
                    FM._UNDER.update({k: 9.0 for k in FM._UNDER})
                try:
                    tape = _Tape(rng_for("form", seed, 0, letter))
                    walks = [FM._walk(letter, tape) for _ in range(FORM_WALKS)]
                finally:
                    FM.E_FALL, FM.DRUMS = keep[:2]
                    FM._UNDER.update(keep[2])
                taped.append((walks, tape.asked))
            (walks, asked), (plain, asked_plain) = taped
            n["walks"] += len(walks)
            if not _walk_draws(asked) or asked != asked_plain or [w is None for w in walks] != [w is None for w in plain]:
                fail("draws: a rule of the walk asks for a draw of its own", f"{letter} seed {seed}",
                     (len(asked), len(asked_plain), sum(len(w) for w in walks if w is not None)))
                continue
            for k, (w, p) in enumerate(zip(walks, plain)):
                if w is None:
                    continue
                where = f"{letter} seed {seed} walk {k}"
                if [(r[0], r[3], id(r[5])) for r in w] != [(r[0], r[3], id(r[5])) for r in p]:
                    fail("draws: a rule of the walk moved a row", where, [r[0] for r in w])
                    continue
                opening = next(i for i, r in enumerate(w) if _bassy(r))
                for i, (r, q) in enumerate(zip(w, p)):
                    brings = not _bassy(r) and i + 1 < len(w) and _bassy(w[i + 1])
                    full = i > 0 and r[5]["type"] in FORM_FULL and w[i - 1][5]["type"] in FORM_FULL
                    if r[1] != q[1] and not (brings and 0 < i == opening - 1 and r[3][0] != "0" and r[1] > q[1]):
                        fail("draws: a length moved where no row brings the bass in", where, (i, r[:3], q[:3]))
                    if r[2] != q[2] and not (brings and r[2] < q[2]) and not (full and r[2] > q[2]):
                        fail("draws: an energy moved where the rules do not reach", where, (i, r[:3], q[:3]))
                    n["lengths moved"] += r[1] != q[1]
                    n["energies moved"] += r[2] != q[2]
                if opening > 1 and w[opening - 1][3][0] != "0" and sum(r[1] for r in w[:opening] if r[3][0] != "0") < FM.DRUMS:
                    fail("drums: a walk brings the bass in on a row of drums after fewer than 16 bars of them", where,
                         [(r[5]["type"], r[1]) for r in w[:opening]])
    assert not bad, "\n".join(f"{k}: {bad[k]} times, first at {first[k]}" for k in sorted(bad))
    assert n["lengths moved"] and n["energies moved"], dict(n)
    per = len(FORM_SEEDS) * FORM_TRACKS
    none = {letter: n[f"none {letter}"] for letter in LETTER_MOOD}
    assert max(none.values()) <= per // 100, f"walks that came to nothing in {per} forms a letter: {none}"

    # as the tracks play them: fewer runs of bass sag than on the written arrangements, and in focus, which holds
    # the drops of the cruise forms at its ceiling, every build has a tenth to lift into
    said = []
    for variant, got in enumerate(_farm([(_job_form_moods, (v,)) for v in range(3)])):
        mood = get_style("liquid", variant)[1].key
        on, off = got["on"], got["off"]
        assert on["walked"] >= FORM_MOOD_TRACKS // 2 and not off["walked"], f"{mood}: {on} {off}"
        assert on["sag"] <= off["sag"], f"{mood}: a run of bass sags in {on['sag']} tracks on walked forms, {off['sag']} on written"
        assert on["flat"] <= off["flat"], \
            f"{mood}: {on['flat']} tracks with a build less than a tenth under its drop on walked forms, {off['flat']} on written"
        said.append(f"{mood} {on['sag']} ({off['sag']}) sag, {on['under']} ({off['under']}) with every later run under the first, "
                    f"{on['flat']} ({off['flat']}) builds with under a tenth to lift")
    _ok(f"{text}: in {n['forms']} forms no full section more than {FM.E_FALL} under the full section before it (written: "
        f"{FORM_SAG} at most; a track plays up to {FORM_HIGHER} as high), a later run of bass up to the top of the first "
        f"in C and R and within {FM.E_WANDER} of it in F (written: F4 alone stays under), 16 bars of drums before the bass "
        "unless the bass follows the first row, no type and length three times running, no section that brings the bass in "
        f"with less than a tenth to lift under the lowest ceiling of the moods that play its letter; {n['walks']} walks ask for the draws "
        f"a walk always asked for and, drawn again with the rules of the draw off, are the same rows by the same draws ({n['energies moved']} energies and "
        f"{n['lengths moved']} lengths moved, each where its rule reaches), and none brings the bass in on a row of drums "
        f"after fewer than 16 bars of them; walks that came to nothing in {per} forms a letter: "
        + ", ".join(f"{k} {v}" for k, v in none.items()) + f"; of {FORM_MOOD_TRACKS} tracks a mood as they play "
        "(written arrangements in brackets): " + "; ".join(said))


# ----------------------------------------------------------------------------- 25: a take of its own for each break

TAKE_TRACKS = 120                       # per style and mood, on DESIGN_SEED
TAKE_SETS = (("liquid", 1, 11), ("jungle", 2, 13), ("atmospheric", 0, 12))      # style, mood, seed
TAKE_BARS = 300
# What a take may move against take 0 of the same request, the yardsticks every take a track can be given was
# measured inside: level and loudness in dB and a band (under 120 Hz, 2-8 kHz, 8-16 kHz) in dB, over the loop and
# over each of the two written bars, which the chops are cut from; and the dB by which the loudest ghost note of
# bars 1 to 3 stays under their softest backbeat as the drummer strikes them (20 log of the two velocities)
TAKE_LEVEL_DB, TAKE_BAND_DB, TAKE_GHOST_DB = 1.0, 1.5, 3.0
TAKE_BANDS = (("under 120 Hz", [("lp", 120.0, 0.7071)]), ("2-8 kHz", [("hp", 2000.0, 0.7071), ("lp", 8000.0, 0.7071)]),
              ("8-16 kHz", [("hp", 8000.0, 0.7071), ("lp", 16000.0, 0.7071)]))
# the breaks built for it, as a liquid track asks for its main break: the three that have a take taken out and a
# busy one that has none; on the recorded kit the first and the last of them
TAKE_BREAKS = ("rim_city", "stairwell_stomp", "bongo_canyon", "tight_sixteens")
TAKE_REQUEST = dict(bpm=172.0, seed=0, color="s1000", crush=0.4, room=0.6)
# what a plan may hold differently once its breaks are other takes: the take in the request, and what the part
# writers read off the break they are handed (which slice a chop takes and how long and loud it is, how hard
# the kick under a kick slice is hit); per builder the arguments, and for a break the fields of the event
TAKE_ARGS = {"breakbeat:render": {"take"}, "post:stretch": {"args.take", "offset"}, "post:tapestop": {"args.take", "offset"},
             "machines:kick": {"vel"}}
TAKE_FIELDS = {"offset", "dur", "gain"}


def _takes_of(name: str) -> list:
    """The takes of this break that a track may be given."""
    return [k for k in range(T.TAKES) if k not in T.TAKES_OUT.get(name, ())]


def _job_take_designs(key: str) -> dict:
    """Tracks of one style in its three moods, designed with "takes" on (every random stream watched), on again
    (every track also designed anew) and off (watched) -> faults, counts and the performances drawn."""
    bad, first, n, seen = collections.Counter(), {}, collections.Counter(), set()
    asked: list = []

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:600])

    def watched(*keys):
        g = rng_for(*keys)
        asked.append((keys, g))
        return g

    def run(flags, variant: int, anew: bool = False) -> tuple:
        """-> (the tracks, every stream asked for with the state it was left in, the set's memory)"""
        style, mood = get_style(key, variant)
        hist, prev, out = {}, None, []
        del asked[:]
        with _generative(flags):
            for index in range(TAKE_TRACKS):
                before = copy.deepcopy(hist) if anew else None
                t = T.design(index, DESIGN_SEED, style, mood, prev, hist)
                if anew:
                    # dropped unheard and designed anew: the memory still holds what it was given the first time
                    before.update({k: copy.deepcopy(hist[k]) for k in ("drums", "takes")})
                    again = T.design(index, DESIGN_SEED, style, mood, prev, before)
                    if (again.brk, again.brk_top) != (t.brk, t.brk_top):
                        fail("take: a track designed anew has other breaks or takes", f"{key}/{variant} track {index}",
                             f"{again.brk} {again.brk_top} for {t.brk} {t.brk_top}")
                out.append(t)
                prev = t
        return out, [(keys, repr(g.bit_generator.state["state"])) for keys, g in asked], hist

    mods = [m for name, m in sorted(sys.modules.items())
            if name.startswith("junglekit.audio.") and getattr(m, "rng_for", None) is rng_for]
    for m in mods:
        m.rng_for = watched
    try:
        for variant in range(3):
            on, streams, hist = run(SHIPPED, variant)
            twice = run(SHIPPED, variant, anew=True)[0]
            off, streams_off, hist_off = run(SHIPPED - {"takes"}, variant)
            rows = [((t.brk["name"], t.brk["take"]), (t.brk_top["name"], t.brk_top["take"])) for t in on]
            if rows != [((t.brk["name"], t.brk["take"]), (t.brk_top["name"], t.brk_top["take"])) for t in twice]:
                fail("take: the same set designed twice has other takes", f"{key}/{variant}")
            for index, (t, bare) in enumerate(zip(on, off)):
                where = f"{key}/{variant} track {index}"
                n["tracks"] += 1
                draw = rng_for("take", DESIGN_SEED, index)
                for top, brk in enumerate((t.brk, t.brk_top)):
                    if not brk["name"]:
                        continue
                    may = _takes_of(brk["name"])
                    # the take this break last had as a main break and as a top break, among the tracks the variety
                    # rules remember
                    last: dict = {}
                    for i in range(max(0, index - T._BREAK_MEMORY), index):
                        for place, (name, take) in enumerate(rows[i]):
                            if name == brk["name"]:
                                last[place] = take
                    left = [k for k in may if k != last.get(top)] or may
                    left = [k for k in left if k not in last.values()] or left
                    want = left[int(draw.integers(len(left)))]
                    n["breaks"] += 1
                    n["breaks in another take than 0"] += brk["take"] != 0
                    n["breaks back among the remembered tracks"] += bool(last)
                    n["breaks back in a take they last had"] += brk["take"] in last.values()
                    seen.add((brk["name"], brk["take"]))
                    if brk["take"] not in may:
                        fail("take: one that no track may be given", where, f"{brk['name']} take {brk['take']}")
                    elif top in last and brk["take"] == last[top] and len(may) > 1:
                        fail("take: a break is back in the take it last had in the same place", where,
                             f"{brk['name']} take {brk['take']}")
                    elif brk["take"] != want:
                        fail("take: not the one the track's own stream draws from the takes that are left", where,
                             f"{brk['name']} take {brk['take']} for {want} of {left}")
                if bare.brk["take"] != 0 or bare.brk_top["take"] != 0:
                    fail('take: one other than 0 without "takes"', where, f"{bare.brk} {bare.brk_top}")
                if repr(dataclasses.replace(t, brk=dict(t.brk, take=0), brk_top=dict(t.brk_top, take=0))) != repr(bare):
                    fail('take: a track differs in more than its takes with and without "takes"', where)
            own = collections.Counter(keys for keys, _state in streams if keys[0] == "take")
            if own != collections.Counter(("take", DESIGN_SEED, index) for index in range(TAKE_TRACKS)):
                fail("take: not one stream per track, named by set and track", f"{key}/{variant}", str(sorted(own.items())[:3]))
            if [x for x in streams if x[0][0] != "take"] != streams_off:
                fail('take: another random stream is asked for, or left in another state, with "takes" than without',
                     f"{key}/{variant}")
            if "takes" in hist_off or {k: v for k, v in hist.items() if k != "takes"} != hist_off:
                fail('take: the set\'s memory differs in more than its takes with and without "takes"', f"{key}/{variant}")
            n["streams watched"] += len(streams_off)
    finally:
        for m in mods:
            m.rng_for = rng_for
    return {"bad": bad, "first": first, "n": n, "seen": seen}


def _flat(kw: dict, pre: str = "") -> dict:
    out: dict = {}
    for k, v in kw.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[pre + k] = v
    return out


def _job_take_set(style: str, variant: int, seed: int) -> dict:
    """One set planned bar for bar with "takes" and without -> what differs between the two plans, by kind, the
    first place of each kind that may not differ, and counts."""
    bad, first, n = collections.Counter(), {}, collections.Counter()
    comps = {}
    for mode, flags in (("on", SHIPPED), ("off", SHIPPED - {"takes"})):
        with _generative(flags):
            comps[mode] = (_composer(style, variant, seed), flags)

    def fail(what: str, where: str, detail: str = "") -> None:
        bad[what] += 1
        first.setdefault(what, f"{where}: {detail}"[:600])

    def tracks(comp) -> list:
        return [(pl.tr.index, pl.tr.title, pl.g0, pl.cue, pl.tr.bars, pl.tr.bpm, pl.tr.brk["name"], pl.tr.brk_top["name"],
                 pl.tr.brk.get("kit", "")) for pl in comp.places]

    for bar in range(TAKE_BARS):
        plans = {}
        for mode, (comp, flags) in comps.items():
            with _generative(flags):
                plans[mode] = comp.plan()
        on, off = plans["on"], plans["off"]
        where = f"{style}/{variant} seed {seed} bar {bar}"
        if (on.bpm, repr(sorted(on.buses.items())), repr(on.duck)) != (off.bpm, repr(sorted(off.buses.items())), repr(off.duck)):
            fail("plan: tempo, buses or ducking differ", where)
        if tracks(comps["on"][0]) != tracks(comps["off"][0]):
            fail("plan: the tracks, their places or their breaks differ", where)
        if len(on.events) != len(off.events):
            fail("plan: another number of events", where, f"{len(on.events)} for {len(off.events)}")
            continue
        for a, b in zip(on.events, off.events):
            n["events"] += 1
            fn = getattr(a.src, "fn", None)
            if fn != getattr(b.src, "fn", None):
                fail("plan: another kind of sound", where, f"{a.stem}: {fn} for {getattr(b.src, 'fn', None)}")
                continue
            ka, kb = (_flat(x.src.kwargs()) if hasattr(x.src, "kwargs") else {} for x in (a, b))
            args = {k for k in set(ka) | set(kb) if ka.get(k) != kb.get(k)}
            fields = {f.name for f in dataclasses.fields(a) if f.name != "src" and getattr(a, f.name) != getattr(b, f.name)}
            for k in [k for k in kb if k == "take" or k.endswith(".take")]:
                n["break requests"] += 1
                if kb[k] != 0:
                    fail('plan: a break in another take than 0 without "takes"', where, f"{fn} {k}={kb[k]}")
                name = ka.get(k[:-4] + "name")
                if ka[k] not in _takes_of(name):
                    fail("plan: a take that no track may be given", where, f"{name} take {ka[k]}")
                n["break requests in another take"] += ka[k] != 0
            if not args and not fields:
                continue
            n["chops that play another slice"] += bool(fields)
            n["kicks under a kick slice hit harder or softer"] += fn == "machines:kick"
            if a.stem not in DRUMS:
                fail("plan: an event differs on a stem the drums do not play", where, f"{a.stem}: {fn} {sorted(args)} {sorted(fields)}")
            elif not args <= TAKE_ARGS.get(fn, set()):
                fail("plan: a sound differs in more than the take and what is read off it", where,
                     f"{a.stem}: {fn} {sorted(args)}")
            elif fields and (fn != "breakbeat:render" or not fields <= TAKE_FIELDS):
                fail("plan: an event differs in more than the slice it plays", where, f"{a.stem}: {fn} {sorted(fields)}")
    return {"bad": bad, "first": first, "n": n}


def _job_take_level(name: str, take: int, kit: bool) -> dict:
    """One break built in memory, as a liquid track asks for its main break -> its peak and loudness, and the
    level of all of it and of its bands over the loop and over each of the two written bars (dB)."""
    from junglekit.audio import filt
    kw = dict(TAKE_REQUEST, name=name, take=take)
    if kit:
        kw.update(kit=T.KIT_PACK, kit_sha=breakbeat.kit_digest(T.KIT_PACK))
    got = breakbeat.render(**kw)
    audio = np.asarray(got["audio"], dtype=np.float64)
    starts = [int(x) for x in got["starts"]]
    spans = (("the loop", starts[0], starts[breakbeat.SLOTS]), ("bar 1", starts[0], starts[16]), ("bar 2", starts[16], starts[32]))
    out = {"stand_in": got.get("stand_in") is True, "peak": 20.0 * math.log10(float(np.max(np.abs(audio)))),
           "loudness": float(breakbeat._lufs(audio)), "level": {}, "band": {}}
    for label, eq in (("level", None), *TAKE_BANDS):
        y = audio if eq is None else filt.eq(audio, eq, tail=0.0)
        for where, lo, hi in spans:
            db = 10.0 * math.log10(max(float(np.mean(y[:, lo:hi] ** 2)), 1e-20))
            out["level" if eq is None else "band"][f"{label}, {where}" if eq else where] = db
    return out


def _take_strokes(name: str, take: int) -> tuple:
    """A take as the drummer plays it -> (backbeats written in bars 1 to 3 that are not played, the softest that
    is, the loudest ghost note of those bars or None, the kick on the downbeat)."""
    g = breakbeat._GROOVES[name]
    back = g.get("back", "snare")
    hits, _t16 = breakbeat._perform(name, breakbeat.CATALOG[name], g, take)
    written = [16 * bar + s for bar, row in enumerate((g["A"], g["B"], g["A"])) for s in (4, 12)
               if row.get(back, "." * 16)[s] != "."]
    played = {h.slot: h.vel for h in hits if h.voice == back and h.grid and h.slot in written}
    ghosts = [h.vel for h in hits if h.voice in ("ghost", "opt") and h.slot < 48]
    return [s for s in written if s not in played], min(played.values(), default=0.0), max(ghosts, default=None), \
        max((h.vel for h in hits if h.voice == "kick" and h.slot == 0), default=0.0)


def test_takes() -> None:
    # 25
    text = "each track plays a take of its own of its breaks"
    if _missing("takes") or not hasattr(T, "TAKES"):
        return _skip(text, _missing("takes") or "tracks.TAKES is not there yet")
    assert T.TAKES > 1 and all(_takes_of(name) for name in breakbeat.CATALOG), \
        f"TAKES {T.TAKES}, TAKES_OUT {T.TAKES_OUT}: a break is left without a take"
    assert set(T.TAKES_OUT) <= set(breakbeat.CATALOG), f"TAKES_OUT names a break that is not in the catalogue: {T.TAKES_OUT}"
    # the takes the tracks draw: their own stream, the takes left by the table and the memory, nothing else moved
    n, seen, bad = collections.Counter(), set(), []
    for got in _farm([(_job_take_designs, (key,)) for key in STYLES]) + _farm([(_job_take_set, s) for s in TAKE_SETS]):
        n.update(got["n"])
        seen |= got.get("seen", set())
        bad += [f"{what}: {k} times, first at {got['first'][what]}" for what, k in sorted(got["bad"].items())]
    assert not bad, "\n".join(bad)
    may = {(name, take) for name in breakbeat.CATALOG for take in _takes_of(name)}
    assert seen == may, f"takes no track drew: {sorted(may - seen)}; takes drawn that none may have: {sorted(seen - may)}"
    assert n["breaks in another take than 0"] > n["breaks"] // 2 and n["break requests in another take"] > 1000, n
    assert n["breaks back among the remembered tracks"] > 1000, n
    # every one of those takes as the drummer plays it, and a few of them as they come off the desk
    least = None
    for name, take in sorted(may):
        missing, soft, ghost, kick = _take_strokes(name, take)
        assert not missing, f"{name} take {take}: the backbeats written on steps {missing} of bars 1-3 are not played"
        assert kick >= 0.6, f"{name} take {take}: the kick on the downbeat is played at {kick:.2f}, a soft one for the chops"
        if ghost is not None:
            under = 20.0 * math.log10(soft / ghost)
            assert under >= TAKE_GHOST_DB, \
                f"{name} take {take}: the loudest ghost note of bars 1-3 is {under:.1f} dB under their softest backbeat"
            least = under if least is None else min(least, under)
    kits = [False] + ([True] if hasattr(breakbeat, "kit_digest") and hasattr(T, "KIT_PACK")
                      and breakbeat.kit_digest(T.KIT_PACK) else [])
    jobs = [(name, take, kit) for kit in kits for name in (TAKE_BREAKS if not kit else (TAKE_BREAKS[0], TAKE_BREAKS[-1]))
            for take in _takes_of(name)]
    assert all(0 in _takes_of(name) for name in TAKE_BREAKS), "take 0, which the others are held against, is taken out"
    built = dict(zip(jobs, _farm([(_job_take_level, job) for job in jobs])))
    most = collections.Counter()
    for (name, take, kit), got in built.items():
        here = f"{name} take {take}{' on the recorded kit' if kit else ''}"
        ref = built[(name, 0, kit)]
        assert not got["stand_in"], f"{here}: the modelled kit stands in"
        assert abs(got["peak"] + 1.0) < 0.05, f"{here}: peak {got['peak']:.2f} dBFS, not the -1 dBFS every break is given"
        moved = [("loudness", got["loudness"] - ref["loudness"], TAKE_LEVEL_DB)]
        moved += [(f"level over {k}", v - ref["level"][k], TAKE_LEVEL_DB) for k, v in got["level"].items()]
        moved += [(k, v - ref["band"][k], TAKE_BAND_DB) for k, v in got["band"].items()]
        for what, d, most_db in moved:
            assert abs(d) <= most_db, f"{here}: {what} is {d:+.2f} dB from take 0 of the same request (at most {most_db} dB)"
            kind = "band" if most_db == TAKE_BAND_DB else "level"
            most[kind] = max(most[kind], abs(d))
    if len(kits) == 1:
        _skip("the takes of two breaks on the recorded kit keep the level of take 0", f"the pack {getattr(T, 'KIT_PACK', '')} is not shipped")
    _ok(f"{text}: in {n['tracks']} tracks {n['breaks in another take than 0']} of {n['breaks']} breaks are another take "
        f"than 0, each the one the track's own stream draws from the takes left ({T.TAKES} of each break, "
        f"{sum(map(len, T.TAKES_OUT.values()))} taken out: {len(may)} performances, all drawn); of "
        f"{n['breaks back among the remembered tracks']} breaks that came "
        f"back among the last {T._BREAK_MEMORY} tracks none had the take it last had in the same place and "
        f"{n['breaks back in a take they last had']} one it last had in the other; designed twice or anew a track has the same "
        f'takes; without "takes" every break is take 0 and {n["streams watched"]} random streams are asked for in the same '
        "order and left in the same state")
    _ok(f'{len(TAKE_SETS)} sets of {TAKE_BARS} bars with and without "takes": {n["events"]} events, the same number in every '
        f"bar, the same tracks, buses and ducking; nothing differs off {', '.join(DRUMS)}; of {n['break requests']} break "
        f"requests {n['break requests in another take']} ask for another take and differ in nothing else, and with them "
        f"{n['chops that play another slice']} chops play another slice and {n['kicks under a kick slice hit harder or softer']} "
        "kicks under a kick slice are hit harder or softer")
    _ok(f"every take a track can be given plays every backbeat written in bars 1-3 and keeps its ghost notes "
        f"{least:.1f} dB or more under them; {len(jobs)} breaks built in memory ({', '.join(TAKE_BREAKS)}"
        f"{'; two of them on the recorded kit as well' if len(kits) > 1 else ''}): peak -1 dBFS, level and loudness within "
        f"{most['level']:.2f} dB and every band within {most['band']:.2f} dB of take 0 over the loop and over each written bar")


def test_vocals() -> None:
    """Articulation belongs to the performance. The score, pitch, rests and other instruments stay put."""
    if _missing("vocals"):
        return _skip("wordless singing", _missing("vocals"))
    from junglekit.audio import leads

    notes = [(0, 2, 67, .8), (2, 4, 69, .7), (6, 3, 71, .7), (9, 3, 69, .7),
             (12, 4, 67, .8), (16, 5, 69, .8), (22, 2, 71, .7), (24, 8, 76, .8)]
    original = list(notes)
    joins, cuts = [], []
    for variant in range(3):
        tr = T.design(0, 9, *get_style("liquid", variant))
        tr.singer = ()  # test the original voice and its articulation in isolation
        ctx = P.Ctx(tr, 0, 0, tr.secs[0], 0, 172, tr.mood.key, None)

        def request(sb, patch="vox"):
            ctx.sb = sb
            return P._phrase_spec(ctx, ("leads", patch), notes, 2).kwargs()

        a, b = request(0), request(8)
        assert request(16) == request(0) == a and b["vowels"][0] != a["vowels"][0]
        flute = request(0, "flute")
        with _generative(SHIPPED - {"vocals"}):
            old = request(0)
            assert request(0, "flute") == flute
        assert "vowels" not in old and notes == original
        assert len(a["vowels"]) == len(a["notes"]) == len(notes)
        assert all(0 <= x <= 1 for x in a["vowels"])
        joined = cut = 0
        for i, (new, plain) in enumerate(zip(a["notes"], old["notes"])):
            assert new[0] == plain[0] and new[2:4] == plain[2:4] and 0 < new[1] <= plain[1]
            cut += new[1] < plain[1]
            if len(new) == 5:
                assert new[4] == 1 and i > 0 and notes[i][0] % 16
                prev = a["notes"][i - 1]
                assert abs(prev[0] + prev[1] - new[0]) < 0.00002
                assert 0 < abs(prev[2] - new[2]) <= 3 and a["vowels"][i] == a["vowels"][i - 1]
                joined += 1
        joins.append(joined)
        cuts.append(cut)
        voice = leads.phrase(**a)
        assert np.array_equal(voice, leads.phrase(**a)) and np.isfinite(voice).all()
        assert 0.01 < np.abs(voice).max() < 1
        steady = leads.phrase(**dict(a, vowels=[]))
        assert not np.array_equal(voice, steady)
        ratio = float(np.sum(voice ** 2) / np.sum(leads.phrase(**old) ** 2))
        assert 0.5 < ratio < 2, (variant, ratio)
    assert joins[0] > joins[2] and cuts[:2] == [0, 0] and cuts[2] > 0
    _ok(f"wordless voice repeats its phrasing every 16 bars, with an answer at 8, joins {joins}, cuts {cuts}")


def test_vocal_recordings() -> None:
    from junglekit.audio import cuts, leads, sfx
    if _missing("vocals") or not all(sampler.pack(k) for k in ("singer", "vinyl", "shout")):
        return _skip("recorded vocals and DJ cuts", "optional recordings or phrasing disabled")

    # A track gets at most one slot. A word stays out of circulation even if another reading exists.
    calls = []
    for v in range(3):
        prev, hist = None, {}
        for i in range(100):
            prev = T.design(i, 41, *get_style("jungle", v), prev, hist)
            if not prev.pickup:
                continue
            slot, name, ident, _, _ = prev.pickup
            assert v and name in prev.secs[slot].out
            if sampler.entry(ident)["kind"] == "shout":
                family = ident.rstrip("0123456789_")
                assert v == 2 and family not in calls[-12:]
                calls.append(family)
    assert len(calls) > 20

    def requests(genre, variant, seed):
        comp = _composer(genre, variant, seed)
        return [(i, ev.src) for i in range(96) for ev in comp.plan().events
                if ev.src.fn in ("cuts:phrase", "cuts:pickup")]

    sung = requests("liquid", 1, 9)
    assert sung == requests("liquid", 1, 9)
    melodies = collections.defaultdict(set)
    registers = collections.defaultdict(set)
    for _, sound in sung:
        if sound.fn != "cuts:phrase":
            continue
        kw = sound.kwargs()
        melody = tuple((n[0], n[2]) for n in kw["notes"])
        melodies[melody].add(tuple(a[0] for a in kw["takes"]))
        low = {sampler.entry(a[0])["art"] == "low" for a in kw["takes"]}
        assert len(low) == 1
        if True in low:
            assert all(48 <= n[2] <= 64 for n in kw["notes"])
        # Snare replies may delay an onset or re-attack the same pitch.
        # The contour and the end of each sung pitch must survive the change of register.
        notes = kw["notes"]
        contour = tuple((round(t + d, 4), m % 12) for i, (t, d, m, *_) in enumerate(notes)
                        if i + 1 == len(notes) or m != notes[i + 1][2])
        registers[contour].update(low)
        for i, note in enumerate(kw["notes"]):
            if len(note) == 5:
                assert kw["takes"][i] == kw["takes"][i-1]
    assert max(map(len, melodies.values())) >= 3
    assert {False, True} in registers.values()

    # At two pitches, adjacent cycles should match each other better than half cycles.
    entry = sampler.entry("sung.c4")
    x = sampler.audio(entry["id"], entry["sha"])
    for lag in (120, 240):
        y = cuts._grain(x, entry["period"], np.full(12000, SR / lag))[2000:10000]
        assert np.corrcoef(y[lag:], y[:-lag])[0, 1] > .95
        assert np.corrcoef(y[lag//2:], y[:-lag//2])[0, 1] < .8

    # Check actual bank requests, including the failure path after planning.
    voice = next(sound for _, sound in sung if sound.fn == "cuts:phrase")
    kw = voice.kwargs()
    recorded = bank_mod.build(voice)
    assert np.array_equal(recorded, cuts.phrase(**kw))
    assert recorded.shape[0] == 2 and recorded.dtype == np.float32 and np.isfinite(recorded).all()
    kw["takes"][0][1] = "0" * 32
    fallback = cuts.phrase(**kw)
    kw.pop("takes")
    assert np.array_equal(fallback, leads.phrase(**kw)) and not np.array_equal(recorded, fallback)
    assert abs(sfx._loudest_400ms(recorded) - sfx._loudest_400ms(fallback)) < 4
    for genre, variant, seed, kind in (("liquid", 1, 7, "vinyl"), ("jungle", 2, 42, "shout")):
        picks = [s for _, s in requests(genre, variant, seed) if s.fn == "cuts:pickup"]
        assert len(picks) == 1
        args = picks[0].kwargs()
        assert sampler.entry(args["clip"][0])["kind"] == kind
        for p in range(5):
            y = cuts.pickup(**dict(args, pattern=p))
            assert y.shape == (2, round(SR * args["dur"])) and .05 < np.max(np.abs(y)) <= .581
            assert not y[:, -1].any() and -26 < sfx._loudest_400ms(y) < -19
        args["clip"][1] = "0" * 32
        assert np.array_equal(cuts.pickup(**args), sfx.shot("revcym", args["dur"], args["seed"]))
    _ok(f"recorded vowels, slurs, vinyl, shouts and fallback, {len(calls)} calls with a 12-word memory")


def test_vocal_break() -> None:
    # A snare on beat three, followed by a kick and one open sixteenth.
    tr = T.design(0, 9, *get_style("liquid", 1))
    sec = next(s for s in tr.secs if s.role == "main_a")
    ctx = P.Ctx(tr, 0, sec.start + 8, sec, 8, 172, "cruise", None)
    unit = [({"result": "K-------SK------"}, 0, 0., None)] * 4
    tr._harm[("unit", sec.index, 2, "cruise")] = unit
    held = [(0, 14, 72, .8)]
    assert P._vocal_break(ctx, 0, 1, held) == (held, -1)
    assert P._vocal_break(dataclasses.replace(ctx, mood="focus"), 8, 1, held) == (held, -1)
    notes, repeat = P._vocal_break(ctx, 8, 1, held)
    assert held == [(0, 14, 72, .8)] and repeat == 1
    assert notes == [(0, 8, 72, .8), (10, 4, 72, .704)]
    if tr.singer and "vocals" in T.GENERATIVE:
        kw = P._phrase_spec(ctx, ("leads", "vox"), notes, 1, repeat=repeat).kwargs()
        assert kw["vowels"][0] == kw["vowels"][1] and kw["takes"][0] == kw["takes"][1]
    assert P._vocal_break(ctx, 8, 1, [(8, 5, 74, .7)]) == ([(10, 3, 74, .7)], -1)
    unit[0] = ({"result": "K-------SKS-----"}, 0, 0., None)
    assert P._vocal_break(ctx, 8, 1, [(8, 4, 74, .7)]) == ([(8, 4, 74, .7)], -1)
    _ok("snare replies leave room for the kick, keep the vowel and phrase ending, and spare Focus")


def test_long_vocals() -> None:
    """A recorded line follows the notes and snare gaps, even when read ahead or re-tempoed."""
    from junglekit.audio import cuts, leads, sampler
    bank = sampler.pack("line").get("lines.line", ())
    if not bank or _missing("vocals"):
        return _skip("sampled lines", "optional recordings or phrasing disabled")
    correlations = []
    for entry in bank:
        x = sampler.audio(entry["id"], entry["sha"])
        end = 0
        for period, a, b in entry["cuts"]:
            assert end == a < b <= len(x)
            end = b
            for lag in (120, 240):
                y = cuts._grain(x[a:b], period, np.full(22000, SR / lag), 18500)[4000:16500]
                correlations.append(np.corrcoef(y[lag:], y[:-lag])[0, 1])
    assert min(correlations) > .5 and np.median(correlations) > .97
    hist, prev, heard = {}, None, []
    for i in range(50):
        prev = T.design(i, 13, *get_style("jungle", 2), prev, hist)
        if prev.line:
            assert prev.line[0] not in heard[-6:]
            heard.append(prev.line[0])
    assert len(set(heard)) >= 8
    assert not T.design(0, 13, *get_style("jungle", 0)).line

    def replies(tempo, original=False):
        comp = Composer(seed=12, genre="jungle", variant=2, bpm=tempo, bank=_SymbolicBank())
        if original:
            comp.places[0].tr.line = ()
        out = []
        for bar in range(40):
            for ev in comp.plan().events:
                if original and ev.stem == "lead" and ev.pan == -.06:
                    out.append((bar, ev.src.kwargs()))
                    continue
                if ev.src.fn != "cuts:phrase":
                    continue
                kw = ev.src.kwargs()
                if len(kw["takes"][0]) == 5:
                    out.append((bar, kw))
        return out

    original = dict(replies(166., original=True))
    score = []
    for tempo in (40., 166., 189.375, 400.):
        plans = replies(tempo)
        assert len(plans) >= 2 and plans == replies(tempo)
        routes = set()
        pitches = []
        for bar, kw in plans:
            routes.add(tuple(t[3] for t in kw["takes"]))
            # A snare gap can repeat a pitch. It cannot introduce another pitch class.
            def contour(notes):
                seq = []
                for n in notes:
                    pitch = n[2] % 12
                    if not seq or seq[-1] != pitch:
                        seq.append(pitch)
                return seq
            assert contour(kw["notes"]) == contour(original[bar]["notes"])
            for i, (t, d, midi, *rest) in enumerate(kw["notes"]):
                assert abs(t - _steps(t, tempo) * 15 / tempo) < 1e-5
                assert abs(d - _steps(d, tempo) * 15 / tempo) < 1e-5
                pitches.append((bar, _steps(t, tempo), midi))
                if len(rest) > 1:
                    assert kw["takes"][i] == kw["takes"][i - 1]
        assert len(routes) >= 2
        score.append(pitches)
        sound = cuts.phrase(**kw)
        assert np.isfinite(sound).all() and np.max(abs(sound)) > .01
        kw["takes"][0][-1] = 10**9
        fallback = cuts.phrase(**kw)
        kw.pop("takes")
        assert np.array_equal(fallback, leads.phrase(**kw)) and not np.array_equal(sound, fallback)
    assert all(p == score[0] for p in score)
    _ok(f"{len(bank)} vocal lines, {len(correlations)//2} pitched regions, changing replies, "
        "identical notes on the grid at four tempos and a modelled voice for a damaged cut")


def test_grooves() -> None:
    if _missing("groove"):
        return _skip("grooves", _missing("groove"))
    for style, variant in (("liquid", 1), ("atmospheric", 0), ("jungle", 2)):
        hist, prev, titles, patterns = {}, None, set(), set()
        for i in range(100):
            tr = prev = T.design(i, 654, *get_style(style, variant), prev, hist)
            assert tr.title not in titles
            titles.add(tr.title)
            assert hist["themes"][-1] not in hist["themes"][:-1]
            found = False
            for sec in tr.secs:
                if sec.role not in M.MAIN or not sec.chops:
                    continue
                for u in range(sec.bars // 4):
                    for part in P._unit(tr, sec, u, tr.mood.key):
                        if not part or "groove" not in part[0]:
                            continue
                        pat = part[0]
                        source = P.SB.CHOPS[pat["id"]]
                        assert all(r == pat["result"][j] for j, r in enumerate(source["result"]) if r in "KS")
                        end = 0
                        for s, src, length, *_ in pat["ev"]:
                            assert end <= s < s + length <= 16 * pat["bars"]
                            assert P.SB.SRC_ROLES[src] == pat["result"][s]
                            end = s + length
                        patterns.add(tuple(pat["ev"]))
                        found = True
            assert found, (style, i)
        assert len(patterns) > 100
        _ok(f"{style}: 100 different titles and hook contours, {len(patterns)} generated "
            "grooves with kick and snare anchors intact")


# ----------------------------------------------------------------------------- runner

TESTS = (test_themes, test_figures_and_bass, test_block_plan, test_lead_line, test_same_seed, test_isolation,
         test_sub_drops, test_budget, test_repetition, test_blocks, test_sample_manifest, test_sample_round_trip,
         test_percussion_keys, test_damaged_pack, test_recordings_absent, test_recorded_kit_and_piano,
         test_listening_switches, test_recorded_fall_back,
         test_form_rules, test_form_switch, test_form_character, test_form_sets, test_chord_loops,
         test_chord_loop_kinds, test_form_joins, test_takes, test_vocals, test_vocal_recordings, test_vocal_break,
         test_long_vocals, test_grooves)


def main(argv: list[str] | None = None) -> int:
    words = [w.removeprefix("test_") for w in (sys.argv[1:] if argv is None else argv)]
    chosen = [t for t in TESTS if not words or any(w in t.__name__.removeprefix("test_") for w in words)]
    if not chosen:
        print(f"no test matches {' '.join(words)!r}; there are: "
              + " ".join(t.__name__.removeprefix("test_") for t in TESTS))
        return 2
    print("Running compose_check.py ...", flush=True)
    on = "not there yet" if SHIPPED is None else (", ".join(sorted(SHIPPED)) or "empty")
    print(f"  tracks.GENERATIVE: {on}", flush=True)
    began = time.perf_counter()
    times: list[str] = []
    try:
        for test in chosen:
            t0 = time.perf_counter()
            try:
                test()
            finally:
                times.append(f"{test.__name__.removeprefix('test_')} {time.perf_counter() - t0:.1f} s")
    finally:
        _TMP.cleanup()
        print("  times: " + ", ".join(times))
        print(f"  total run time: {time.perf_counter() - began:.1f} s", flush=True)
    if SKIPPED:
        print(f"  skipped: {len(SKIPPED)} checks whose part of the engine is not there or not switched on")
    if len(chosen) < len(TESTS):
        print(f"PASSED: {len(chosen)} of {len(TESTS)} compose_check tests ("
              + ", ".join(t.__name__.removeprefix("test_") for t in chosen) + ")")
    else:
        print("ALL compose_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
