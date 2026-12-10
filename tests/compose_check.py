# SPDX-License-Identifier: AGPL-3.0-or-later
"""Composition checks: the themes, figures and bass lines written per track, the plan of a track's
8-bar blocks, what the new planner leaves alone, how many new sounds a bar asks for, how much of an
hour repeats, and the sample packs with the recorded drum kit and electric piano that play from them.

Planning only, but for one check: a stand-in bank hands the part writers a symbolic break and builds
no sound, and the fall-back check builds three breaks and four phrases in memory.  Nothing is
written to a sound cache and nothing is played.  The checks hold the engine as it ships, that is with
the parts named in ``tracks.GENERATIVE`` switched on; the engine of the written tables is measured
in the same run, with that set empty.  A check whose part of the engine is not there or not
switched on is skipped and says so.
Run with: python3 -I tests/compose_check.py [name ...]      (names pick tests: "themes budget")
"""
from __future__ import annotations

import collections
import contextlib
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

# Isolate the cache BEFORE importing junglekit, as tests/audio_check.py does.  No sound is built
# here, so the directories stay empty.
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
RECORDED = (("liquid", 1, 7), ("atmospheric", 0, 4), ("jungle", 2, 8))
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
        # bar 1 is the written line's own (a sub drop depends on how it opens); only a note that would
        # run into the new second bar is cut there
        ours, theirs = [x for x in notes if x[0] < 16], [tuple(x) for x in like["notes"] if x[0] < 16]
        second = min((s for s in steps if s >= 16), default=32)
        if len(ours) != len(theirs) or any(
                (a[0],) + a[2:] != (w[0],) + w[2:] or not (a[1] == w[1] or (a[1] < w[1] and a[0] + a[1] == second))
                for a, w in zip(ours, theirs)):
            fail("bass: bar 1 is not the written line's", where, f"{what} from {like['id']} {theirs}")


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
        "in two bars, a patch each; a new pair never overlaps, keeps the kind and bar 1 of its written line")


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
        marks = {name: hashlib.blake2b(digest_size=8) for name in ("all", "untouched", "bass", "lead")}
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
                for name in ("untouched", "bass", "lead"):
                    if stem == name or (name == "untouched" and stem in UNTOUCHED):
                        marks[name].update(line.encode())
            for pl in comp.places:
                tr = pl.tr
                rows[tr.index] = (tr.title, pl.g0, pl.cue, pl.tin.rec["id"] if pl.tin else None, tr.tonic, tr.mode,
                                  tr.prog["id"], tr.brk["name"], tuple(sorted(set(tr.bass_patch.values()))),
                                  tuple(tr.hook_inst), tuple(tr.answer_inst), tuple(tr.arp_inst), tuple(tr.top_inst),
                                  tuple(tr.comp), tr.pad, tr.bars, tr.bpm)
    return {**{name: h.hexdigest() for name, h in marks.items()}, "tracks": rows}


def _digests() -> dict:
    """(set, run) -> fingerprints; runs: as shipped, again, with look-ahead, today's engine, without "bass"."""
    def make() -> dict:
        runs = {"shipped": (SHIPPED, False), "again": (SHIPPED, False), "ahead": (SHIPPED, True)}
        if SHIPPED:
            runs["today"] = (TODAY, False)
            if "bass" in SHIPPED:
                runs["no bass"] = (SHIPPED - {"bass"}, False)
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
        new, old = got[(s, "shipped")], got[(s, "today")]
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
    _ok(f"generative planner on and off: {', '.join(UNTOUCHED)} are the same event for event and bus for bus, "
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
from junglekit.audio import tracks as T
from junglekit.audio.styles import get_style
os.environ.update(json.loads(sys.argv[2]))          # after the import: read once means that this changes nothing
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
                              "rhodes": ["keys", "rhodes"] in [list(t.comp), list(t.hook_inst), list(t.answer_inst)],
                              "own": t.theme_b is not None or bool(t.blocks)})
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
    assert not any(t["perc"] or t["kit"] or t["top"] or t["piano"] for t in off["tracks"]), \
        "JUNGLEKIT_SAMPLES=0: a track plays a recording"
    assert on["P_SAMPLED"] == 1.0 and on["P_KIT"] == one and on["P_SAMPLED_KEYS"] == one and \
        on["GENERATIVE"] == plain["GENERATIVE"], f"JUNGLEKIT_SAMPLES=1: {on}"
    assert all(t["perc"] == kinds and t["kit"] == T.KIT_PACK and t["top"] in (T.KIT_PACK, None)
               and t["piano"] == t["rhodes"] for t in on["tracks"]), \
        "JUNGLEKIT_SAMPLES=1: a track plays a modelled piece that a pack has a recording of"
    rec = lambda t: (t["perc"], t["kit"], t["top"], t["piano"])      # noqa: E731
    assert written["GENERATIVE"] == [] and not any(t["own"] for t in written["tracks"]) and \
        {k: written[k] for k in shipped if k != "GENERATIVE"} == {k: plain[k] for k in shipped if k != "GENERATIVE"} \
        and [rec(t) for t in written["tracks"]] == [rec(t) for t in plain["tracks"]], \
        "JUNGLEKIT_WRITTEN=1: a track still writes its own parts, or the recordings moved"
    assert any(t["own"] for t in plain["tracks"]) or not SHIPPED
    some = [sum(bool(rec(t)[i]) for t in plain["tracks"]) for i in (0, 1, 3)]
    count = len(plain["tracks"])
    assert all(0 < x < count for x in some), f"as shipped, {some} of {count} tracks play percussion, kit, piano"
    _ok(f"{text}, {count} tracks of {len(STYLES)} styles each: unset, the shares of tracks.py ({some[0]} tracks "
        f"with recorded percussion, {some[1]} on the recorded kit, {some[2]} on the recorded piano); "
        f"JUNGLEKIT_SAMPLES=0, no recording on any track; =1, every track has {', '.join(kinds)}, the kit under "
        f"its main and top break, and the piano on the {sum(t['rhodes'] for t in on['tracks'])} tracks with a tine "
        "piano; JUNGLEKIT_WRITTEN=1, GENERATIVE is empty and the recordings stay; titles, breaks, keys and chord "
        "instruments are the same in all; another value, or one set after the import, changes nothing")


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


# ----------------------------------------------------------------------------- runner

TESTS = (test_themes, test_figures_and_bass, test_block_plan, test_lead_line, test_same_seed, test_isolation,
         test_sub_drops, test_budget, test_repetition, test_blocks, test_sample_manifest, test_sample_round_trip,
         test_percussion_keys, test_damaged_pack, test_recordings_absent, test_recorded_kit_and_piano,
         test_listening_switches, test_recorded_fall_back)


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
