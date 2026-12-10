# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sampled keys: an electric piano played from the recordings of a sample pack, note by note.

``phrase(patch, notes, dur, tune, seed, macro, pack)`` is ``keys.phrase`` with one argument more and
the same contract: a polyphonic phrase as (2, n) float32 at 48 kHz, ``round(dur * SR)`` samples plus
the release tail, the same note list, the same output stage.  ``INFO`` lists range and macros as the
other instrument modules do, so a part can name ``("sampkeys", "wurli")`` where it names
``("keys", "rhodes")``.

It is a module of its own, and ``keys`` does not know it, because the bank's key of a sound covers
the file of its builder: one more patch inside ``keys.py`` would give every phrase of the modelled
keys a new key.  This way nothing that was asked for before has changed.

A sampled patch stands in for a modelled one (``wurli`` for ``rhodes``) and is levelled against it:
the ``gain_db`` of every recording was measured so that a note at the velocity of its layer has the
RMS of the modelled note, and the level follows the velocity as the modelled patch does.  It only
plays where the pack is the one the caller named:

pack   ``digest(patch)`` at the time the phrase was planned: one hash over every recording the
       patch may use (id, file hash, note, layer, trim).  The bank fingerprints code and not data,
       so this is what gives the phrase another key when a file of the pack is replaced.  With
       ``""``, with a digest that is not the one of the pack on disk, with a recording that is
       missing or is not the file its hash names, the phrase is the modelled patch, sample for
       sample ``keys.phrase`` with the same arguments: never silence and never an exception.

wurli  (macros: tone, motion)
-----------------------------
A Wurlitzer 200 series electric piano (pack ``wurli``, kind ``epiano``): recordings of single notes
a major third to a fifth apart in two layers, entries ``art`` = ``n061`` (the MIDI note the
recording sounds at), ``vel`` = the velocity in the middle of its layer.  A note takes the layer
whose ``vel`` is nearest the velocity it was written with (not the one the jitter below gives the
hit: notes written alike near the boundary of two layers all play the same one) and in it the
recording nearest in pitch (of two equally near, the one that lasts longer at the pitch of the
note), which is repitched as a sampler does it, pitch and
length together: the spectrum of as much of the recording as the note needs is cut (up) or
zero-padded (down) to the length that gives the ratio, so nothing folds back when a note is played
higher, and the ratio is met within half a cent (``_sizes``).  With the pack as shipped that is two
semitones at most between MIDI 49 and 87, three for 64, 65, 76 and 82 in the upper layer and for 69,
70, 76 and 82 in the lower one (whose own recording at 71 stops after 0.78 s, inside the notes of
the chords, and is not in the pack).  Level: (v / vel) ^ 1.4 from the level of the layer, as the modelled tine
piano grows between velocity 0.5 and 0.9; brightness: a zero-phase shelf above 1 kHz of 5 dB per
doubling of v / vel (at most 6 dB either way), so a note between two layers leans towards the
next one.  Each hit gets the velocity and level jitter of the modelled keys (``keys._hits``), and a
key is let go by the damper release of the modelled tine piano (``keys._rhodes_rel``,
``keys._mix``).  A recording is as long as the longest notes the parts ask for and then fades;
a longer note dies with it.  ``tone``: the shelf of the modelled piano's treble knob, 12 (tone -
0.5) dB above 1.4 kHz.  ``motion``: the suitcase vibrato of the modelled tine piano, unchanged (the
stereo image of the patch it stands in for); the recordings themselves are mono.  No preamp, no
cabinet, no added key noise: those are in the recordings.  Output stage: ``keys._finish``.
"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from . import keys, sampler
from .core import SR, TAU, cents

VERSION = 1

PATCHES = ("wurli",)

INFO: dict[str, dict] = {
    "wurli": {"range": [33, 96], "poly": True, "sustained": False,
              "macros": {"tone": 0.5, "motion": 0.5},
              "desc": "recorded Wurlitzer electric piano in two layers, reedy and nasal; the modelled tine piano "
                      "where its sample pack is missing"},
}

# patch -> (kind of its entries, their pack, the modelled patch of ``keys`` it stands in for)
_SOURCE = {"wurli": ("epiano", "wurli", "rhodes")}

_ART = re.compile(r"n(\d{1,3})\Z")
_GAIN = 10.0 ** (-12.0 / 20.0)   # a recording at full scale with gain_db 0, at the velocity of its layer
_VEL_EXP = 1.4                   # level against velocity inside a layer
_BRIGHT_DB = 5.0                 # shelf above _BRIGHT_HZ per doubling of the velocity inside a layer ...
_BRIGHT_MAX = 6.0                # ... and the most it does
_BRIGHT_HZ = 1000.0
_MIN_LEN = 2400                  # a recording shorter than 50 ms is not a note
_GUARD = 256                     # samples of a recording past the end of a note: they take the cut's fade
_PITCH_TOL = 2e-4                # error of a repitch ratio that the search for FFT lengths looks for (0.35 cents)

_LOADED: dict = {}               # (samples folder, patch, digest) -> layers; one pack at a time
_SMOOTH: np.ndarray | None = None
_SIZES: dict = {}


# ----------------------------------------------------------------------------- the pack

def _entries(name: str) -> list:
    """The recordings a patch may use, as [(vel, midi, id, sha, gain_db)], sorted; ``[]`` without its pack."""
    kind, pack, _model = _SOURCE[name]
    out = []
    for e in sampler.pack(kind).get(pack, ()):
        m = _ART.match(e["art"])
        if m and 0 <= int(m.group(1)) <= 127:
            out.append((float(e["vel"]), int(m.group(1)), str(e["id"]), str(e["sha"]), float(e["gain_db"])))
    return sorted(out)


def _digest(ent: list) -> str:
    h = hashlib.blake2b(digest_size=16)
    for row in ent:
        h.update(repr(row).encode() + b"\n")
    return h.hexdigest()


def digest(patch: str = "wurli") -> str:
    """What a part passes as ``pack``: one hash over every recording ``patch`` may use, ``""`` when the
    pack is not there (the part then keeps the modelled patch and never asks for this one)."""
    try:
        ent = _entries(patch if patch in _SOURCE else PATCHES[0])
    except Exception:
        return ""
    return _digest(ent) if ent else ""


def _load(name: str, pack) -> list | None:
    """The layers of a patch, [(vel, [(midi, gain, audio), ...]), ...] by rising vel, when ``pack`` names the
    pack on disk and every recording of it is the file its hash names; None for anything else."""
    if not isinstance(pack, str) or not pack:
        return None
    try:
        ent = _entries(name)
        if not ent or _digest(ent) != pack:
            return None
        key = (str(sampler.ROOT), name, pack)
        got = _LOADED.get(key)
        if got is None:
            by: dict = {}
            for vel, midi, ident, sha, gain_db in ent:
                x = sampler.audio(ident, sha)
                if x.ndim == 2:
                    x = 0.5 * (x[0] + x[1])
                if x.shape[0] < _MIN_LEN or not float(np.max(np.abs(x))) > 1e-4:
                    raise ValueError(f"sampkeys: {ident}: not a note")
                by.setdefault(vel, []).append((midi, 10.0 ** (gain_db / 20.0), np.asarray(x, dtype=np.float32)))
            got = [(vel, by[vel]) for vel in sorted(by)]
            _LOADED.clear()
            _LOADED[key] = got
        return got
    except Exception:
        return None


def _layer(layers: list, v: float) -> int:
    """Which of ``layers`` a note written at velocity ``v`` plays: the nearest, of two equally near the lower."""
    return min(range(len(layers)), key=lambda i: (abs(layers[i][0] - v), layers[i][0]))


def _pick(layer: tuple, m: float) -> tuple:
    """-> (vel of the layer, midi of the recording, its gain, its audio) for a note ``m`` in ``layer``."""
    vel, notes = layer
    midi, gain, x = min(notes, key=lambda n: (abs(n[0] - m), -n[2].shape[0] * 2.0 ** ((n[0] - m) / 12.0)))
    return vel, midi, gain, x


# ----------------------------------------------------------------------------- repitching

def _smooth() -> np.ndarray:
    """The FFT lengths the repitching uses, up to 2^21: 2^a 3^b 5^c 7^d, alone or times 11, 13 or 143.  With 7
    as the largest factor no two of them lie a tempered semitone apart, with these there is a pair for any ratio."""
    global _SMOOTH
    if _SMOOTH is None:
        top = 1 << 21
        vals = [1]
        for p in (2, 3, 5, 7):
            vals = [v * p ** k for v in vals for k in range(22) if v * p ** k <= top]
        vals = [v * q for v in vals for q in (1, 11, 13, 143) if v * q <= top]
        _SMOOTH = np.array(sorted(vals), dtype=np.int64)
    return _SMOOTH


def _sizes(n_out: int, ratio: float) -> tuple:
    """FFT lengths (n_in, n_out') that are quick to transform, n_out' >= n_out, with n_in / n_out' = ``ratio``
    within ``_PITCH_TOL``: the shortest such pair of the table, or its nearest pair where it has none that near."""
    key = (n_out, round(ratio, 9))
    hit = _SIZES.get(key)
    if hit is None:
        sm = _smooth()
        cand = sm[int(np.searchsorted(sm, n_out)):][:400]
        if cand.size == 0:
            hit = (max(2, int(round(n_out * ratio))), n_out)        # longer than any phrase: whatever it costs
        else:
            want = cand * ratio
            j = np.clip(np.searchsorted(sm, want), 1, sm.size - 1)
            near = np.where(np.abs(sm[j] - want) < np.abs(sm[j - 1] - want), sm[j], sm[j - 1])
            err = np.abs(near / want - 1.0)
            ok = np.flatnonzero(err <= _PITCH_TOL)
            i = int(ok[0]) if ok.size else int(np.argmin(err))
            hit = (int(near[i]), int(cand[i]))
        if len(_SIZES) > 4096:
            _SIZES.clear()
        _SIZES[key] = hit
    return hit


def _note(x: np.ndarray, ratio: float, need: int, bright: bool) -> tuple:
    """A recording played ``ratio`` times faster -> (the note, its share above the brightness shelf or None),
    each at most ``need`` samples (fewer where the recording ends before)."""
    full = x.shape[0]
    take = min(full, int(math.ceil(need * ratio)) + _GUARD)
    n_in, n_out = _sizes(int(math.ceil(take / ratio)) + 64, ratio)
    n_in = max(n_in, take)
    seg = np.zeros(n_in)
    seg[:take] = x[:take]
    if take < full:             # cut inside the recording: the samples past the end of the note fade
        nf = min(_GUARD, take)
        seg[take - nf:take] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(nf) + 1) / nf)
    spec = np.fft.rfft(seg)
    nb = n_out // 2 + 1
    out = np.zeros(nb, dtype=np.complex128)
    k = min(nb, spec.shape[0])
    out[:k] = spec[:k]
    out *= n_out / n_in
    if n_out < n_in and n_out % 2 == 0:
        out[-1] = 0.0           # played higher: nothing at or above the new Nyquist frequency stays
    n = min(need, int(take / ratio))
    y = np.fft.irfft(out, n_out)[:n]
    if not bright:
        return y, None
    f2 = (np.arange(nb) * (SR / n_out / _BRIGHT_HZ)) ** 2
    out *= f2 / (1.0 + f2)
    return y, np.fft.irfft(out, n_out)[:n]


# ----------------------------------------------------------------------------- the patch

def _render(layers: list, evs: list, n_dur: int, dur_s: float, tune_c: float, seed: int, mac: dict) -> np.ndarray:
    tr = cents(tune_c)
    # the layer is the one of the velocity a note was written with; the jitter of the hit (3 % either way) moves
    # level and brightness inside that layer and never the note into the other one.  A hit's key gets the layer
    hits, need = [], {}
    for (st, gt, key, g, r60, nrel), ev in zip(keys._hits("wurli", evs, seed, keys._rhodes_rel, _VEL_EXP)[0], evs):
        key = (key[0], key[1], _layer(layers, ev[3]))
        hits.append((st, gt, key, g, r60, nrel))
        need[key] = max(need.get(key, 0), gt + nrel)
    groups: dict = {}           # (recording, pitch) -> [recording, its note, vel of its layer, its gain, samples, keys]
    for key, n in need.items():
        vel, midi, gain, x = _pick(layers[key[2]], key[0] / 100.0)
        g = groups.setdefault((id(x), key[0]), [x, midi, vel, gain, 0, []])
        g[4] = max(g[4], n)
        g[5].append(key)
    held: dict = {}
    for (_ident, m100), (x, midi, vel, gain, n, members) in groups.items():
        # one repitch per recording and pitch; the velocity steps that share it differ in level and in how much
        # of the share above the shelf they add or take away
        rels = [math.log2(k[1] / keys._VSTEPS / vel) for k in members]
        shelf = [min(_BRIGHT_MAX, max(-_BRIGHT_MAX, _BRIGHT_DB * r)) for r in rels]
        y, top = _note(x, 2.0 ** ((m100 / 100.0 - midi) / 12.0) * tr, n, any(abs(d) > 0.05 for d in shelf))
        for k, r, d in zip(members, rels, shelf):
            amp = gain * 2.0 ** (_VEL_EXP * r)
            held[k] = amp * y if abs(d) <= 0.05 else amp * (y + (10.0 ** (d / 20.0) - 1.0) * top)
    x = keys._mix(hits, held, n_dur, 1)[0]
    tone = mac["tone"]
    spec = [("hp", 38.0, 0.7)]
    if abs(tone - 0.5) > 1e-6:
        spec.append(("hs", 1400.0, 12.0 * (tone - 0.5)))
    d = 0.9 * mac["motion"]
    if d <= 1e-4:
        return keys._finish(x, None, n_dur, spec, _GAIN)
    # the suitcase vibrato of ``keys._render_rhodes``, as it is there
    rate = keys._locked(4.2 + 1.6 * mac["motion"], dur_s)
    lfo = np.tanh(1.5 * np.sin((TAU * rate / SR) * np.arange(len(x)))) * (1.0 / math.tanh(1.5))
    side = x * lfo
    side *= -0.5 * d / (1.0 - 0.5 * d)
    return keys._finish(x, side, n_dur, spec, _GAIN)


def phrase(patch: str = "wurli", notes: list = (), dur: float = 2.0, tune: float = 0.0, seed: int = 0,
           macro: dict | None = None, pack: str = "") -> np.ndarray:
    """Render a polyphonic phrase of a sampled keys patch -> float32 (2, n), n >= round(dur * SR).

    ``patch``, ``notes``, ``dur``, ``tune``, ``seed``, ``macro``: as ``keys.phrase`` (``INFO`` has the macros;
    an unknown patch plays ``wurli``).  ``pack``: ``digest(patch)`` of the pack the phrase was planned with;
    where that is not the pack on disk, or the pack is damaged, or ``pack`` is ``""``, the result is
    ``keys.phrase`` of the modelled patch that this one stands in for, with the same arguments.
    """
    name = patch if isinstance(patch, str) and patch in _SOURCE else PATCHES[0]
    model = _SOURCE[name][2]
    layers = _load(name, pack)
    if layers is None:
        return keys.phrase(model, notes, dur, tune, seed, macro)
    dur_s = keys._num(dur, 2.0, 0.02, 120.0)
    n_dur = max(1, int(round(dur_s * SR)))
    tune_c = keys._num(tune, 0.0, -2400.0, 2400.0)
    try:
        seed_i = int(seed) & 0x7FFFFFFF
    except (TypeError, ValueError, OverflowError):
        seed_i = 0
    lo, hi = INFO[name]["range"]
    evs = []
    for st, gt, m, v in keys._parse(model, notes, dur_s):       # the sanitised list the modelled patch would play
        while m > hi:
            m -= 12.0
        while m < lo:
            m += 12.0
        evs.append((st, gt, m, v))
    if not evs:
        return np.zeros((2, n_dur), dtype=np.float32)
    mac = dict(INFO[name]["macros"])
    if isinstance(macro, dict):
        for k, val in macro.items():
            if k in mac:
                mac[k] = keys._num(val, mac[k], 0.0, 1.0)
    return _render(layers, evs, n_dur, dur_s, tune_c, seed_i, mac)
