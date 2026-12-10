#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sample packs for JungleKit: bring recordings into the form the sampler reads, and check them.

  samples_index.py add SRC_DIR --pack NAME --kind shaker --license CC0-1.0 --author A --source URL
                               [--set NAME] [--art fwd] [--vel 0.7] [--layer 1] [--map FILE]
                               [--clean] [--root DIR]            (more under "add --help")
  samples_index.py check    [--root DIR] [--budget-mb 14]        every hash, format, licence, size
  samples_index.py list     [--root DIR]                         what is in the packs, measured
  samples_index.py licenses [--root DIR]                         write LICENSES.md again

For the developer's machine only: the program never runs this, and nothing here fetches anything.
``--root`` is the samples folder (default: junglekit/audio/samples of this tree); tests use one of
their own.  A pack is the folder ``<root>/<pack>`` with its ``index.json`` and its WAV files, see
``junglekit/audio/sampler.py``.

``add`` takes each recording of SRC_DIR (WAV as it is; other formats and sample rates through
``ffmpeg``, FLAC also through ``flac``, whichever is on the PATH) and stores it as the sampler
wants it: mono, 16 bit, 48 kHz, the silence before the stroke cut away so that the onset lies
within a millisecond of the first sample, the tail faded to nothing, the peak just under full
scale.  It measures ``gain_db`` (the RMS of the first 50 ms against the modelled piece that the
recording stands in for, at velocity 1), writes the WAV files and the pack's ``index.json`` sorted
by id, and writes ``LICENSES.md`` again.

Without ``--map`` every recording of SRC_DIR goes into one set; a file called ``<art>_<layer>_<rr>``
or ``<art>_<rr>`` names its own articulation, layer and round-robin number, any other name takes
``--art`` and its place in the folder.  A recording that is added again under the same id takes
the place of the old one.  With ``--map FILE`` (JSON) the files are chosen and named one by one
(round-robin numbers in the order of "files", or from "rr"), and the map is the record of how the
pack was made::

    {"pack": "name", "title": "...", "license": "CC0-1.0", "author": "...", "source": "https://...",
     "credits": ["line", ...],
     "groups": [{"set": "eggshaker", "kind": "shaker", "art": "fwd", "vel": 0.7, "layer": 2,
                 "files": ["dir/a.flac", ...], ...any of the options below...}]}

Options of a group (and of the command line, with dashes): ``onset_db`` (-30: the stroke starts where
the recording first comes within this of its peak), ``lead_ms`` (keep at most this much before the
loudest 5 ms: a shaker's swish), ``attack_ms`` (fade-in, 0.5), ``floor_db`` (-60: the tail ends
where the recording has fallen this far), ``max_ms``, ``fade_ms`` (fade-out, 20), ``hp_hz``
(high-pass, for rumble under a high instrument), ``ref`` (the kind whose modelled piece sets the
level, default the group's own), ``gain_db`` (set the trim by hand), ``stereo`` (keep two channels),
``tune_cents`` (play the recording this much higher before anything else: a note of a pitched
instrument that was recorded 5 cents sharp gets -5 and is stored at the pitch its name says).
The fade-in is made shorter where the onset would come later than a millisecond with it, the
fade-out longer (up to two thirds of the recording) where the end would not be quiet without it; a
recording that meets neither rule then is refused, and nothing is written.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from junglekit.audio import sampler  # noqa: E402
from junglekit.audio.core import SR, resample  # noqa: E402

LICENSES = {"CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
            "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
            "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/"}
BUDGET_MB = 14.0                 # the whole samples folder
STORE_PEAK_DB = -0.5             # peak of a stored file
ONSET_DB = -30.0                 # the onset: the first sample within this of the peak ...
ONSET_MS = 1.0                   # ... which lies no later than this in a stored file
TAIL_DB = -55.0                  # the last TAIL_MS of a stored file are below this, relative to its peak
TAIL_MS = 10.0
TRIM_DB = (-18.0, 3.0)           # a measured gain_db is kept inside this: +3 is full scale at velocity 1
AUDIO = (".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3", ".wv")
NAME = re.compile(r"[a-z][a-z0-9_]*\Z")
OPTIONS = {"onset_db": ONSET_DB, "lead_ms": 0.0, "attack_ms": 0.5, "floor_db": -60.0, "max_ms": 0.0,
           "fade_ms": 20.0, "hp_hz": 0.0, "ref": "", "gain_db": None, "stereo": False, "tune_cents": 0.0}


class Refused(Exception):
    """A recording or an index that cannot be used; the text says why."""


def db(x: float) -> float:
    return 20.0 * math.log10(max(float(x), 1e-12))


# ----------------------------------------------------------------------------- reading and writing

def load(path: pathlib.Path) -> np.ndarray:
    """A recording as float64, mono ``(n,)`` or stereo ``(2, n)``, at 48 kHz."""
    path = pathlib.Path(path).resolve()
    if path.suffix.lower() == ".wav":
        try:
            return sampler.decode(path.read_bytes()).astype(np.float64)
        except ValueError:
            pass                                  # another rate or word length: the converter's work
    with tempfile.TemporaryDirectory(prefix="jk-samples-") as tmp:
        out = pathlib.Path(tmp) / "in.wav"
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-map", "0:a:0",
                   "-c:a", "pcm_s24le", "-ar", str(SR), str(out)]
        elif path.suffix.lower() == ".flac" and shutil.which("flac"):
            cmd = ["flac", "-d", "-s", "-f", "-o", str(out), str(path)]
        else:
            raise Refused(f"{path.name}: neither ffmpeg nor flac is on the PATH to convert it")
        done = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if done.returncode != 0 or not out.is_file():
            raise Refused(f"{path.name}: {cmd[0]} could not read it: {done.stderr.strip()[:200]}")
        try:
            return sampler.decode(out.read_bytes()).astype(np.float64)
        except ValueError as err:
            raise Refused(f"{path.name}: {err}") from None


def wav_bytes(x: np.ndarray) -> bytes:
    """Mono ``(n,)`` or stereo ``(2, n)`` in -1 .. 1 as the bytes of a 16-bit 48 kHz WAV file."""
    x = np.asarray(x, dtype=np.float64)
    channels = 1 if x.ndim == 1 else 2
    pcm = np.clip(np.rint((x if channels == 1 else x.T) * 32767.0), -32768, 32767).astype("<i2").tobytes()
    head = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", 36 + len(pcm), b"WAVE", b"fmt ", 16, 1, channels,
                       SR, SR * channels * 2, channels * 2, 16, b"data", len(pcm))
    return head + pcm


def write_text(path: pathlib.Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- measuring

def mono(x: np.ndarray) -> np.ndarray:
    return x if x.ndim == 1 else 0.5 * (x[0] + x[1])


def envelope(x: np.ndarray, ms: float = 5.0) -> np.ndarray:
    """RMS over a window of ``ms`` around every sample."""
    w = max(1, int(ms * SR / 1000.0))
    return np.sqrt(np.convolve(np.square(mono(x)), np.ones(w) / w, mode="same"))


def onset_ms(x: np.ndarray) -> float:
    """Where the first sample within ONSET_DB of the peak lies."""
    a = np.abs(mono(x))
    return float(np.argmax(a >= a.max() * 10.0 ** (ONSET_DB / 20.0))) * 1000.0 / SR


def tail_db(x: np.ndarray) -> float:
    """Level of the last TAIL_MS relative to the peak."""
    m = mono(x)
    n = min(len(m), int(TAIL_MS * SR / 1000.0))
    return db(math.sqrt(float(np.mean(np.square(m[-n:])))) / (float(np.max(np.abs(m))) + 1e-30))


def rms50(x: np.ndarray) -> float:
    m = mono(x)[: int(0.05 * SR)]
    return math.sqrt(float(np.mean(np.square(m)))) if m.size else 0.0


def reference(kind: str, art: str) -> float | None:
    """RMS of the first 50 ms of the modelled piece that a recording of this kind stands in for, at
    velocity 1: the mean over sixteen takes of the same stroke, because one take of a model made of
    noise is 2 dB up or down.  None when no modelled piece answers to ``kind``."""
    from junglekit.audio import cymbals, machines

    def takes(piece: str, variants) -> list:
        return [cymbals.hit(kit="funk", piece=piece, vel=1.0, var=var, seed=seed) for var in variants for seed in range(4)]

    if kind == "shaker":
        got = takes("shaker", (1, 3, 5, 7) if art == "back" else (0, 2, 4, 6))
    elif kind == "tambourine":
        got = takes("tambourine", (1, 2, 4, 5) if art == "shake" else (0, 3, 6, 9))
    elif kind == "clap":
        got = [machines.hit(machine="808", voice="cp", vel=1.0, seed=seed) for seed in range(4)]
    else:
        return None
    return math.sqrt(float(np.mean([rms50(np.asarray(y, dtype=np.float64)) ** 2 for y in got])))


# ----------------------------------------------------------------------------- editing

def high_pass(x: np.ndarray, hz: float) -> np.ndarray:
    """Zero-phase high-pass: nothing below hz / 2, everything above hz."""
    n = x.shape[-1]
    f = np.fft.rfftfreq(n, 1.0 / SR)
    h = 0.5 - 0.5 * np.cos(np.pi * np.clip((f - 0.5 * hz) / (0.5 * hz), 0.0, 1.0))
    return np.fft.irfft(np.fft.rfft(x, axis=-1) * h, n, axis=-1)


def prepare(x: np.ndarray, opt: dict) -> tuple[np.ndarray, dict]:
    """One recording in the stored form, and what was measured on the way."""
    x = np.asarray(x, dtype=np.float64)
    if not opt["stereo"]:
        x = mono(x)
    x = x - np.mean(x, axis=-1, keepdims=True)
    if opt["tune_cents"]:
        x = resample(x, 2.0 ** (float(opt["tune_cents"]) / 1200.0))
    if opt["hp_hz"] > 0.0:
        x = high_pass(x, float(opt["hp_hz"]))
    a = np.abs(mono(x))
    pk = float(a.max()) if a.size else 0.0
    if pk <= 1e-6:
        raise Refused("the recording is silent")
    # the front: of a slow swell only ``lead_ms`` before its loudest 5 ms stay, and the silence goes
    top = int(np.argmax(envelope(x)))
    start = max(0, top - int(float(opt["lead_ms"]) * SR / 1000.0)) if opt["lead_ms"] > 0.0 else 0
    pre = int(0.0005 * SR)
    start += max(0, int(np.argmax(a[start:] >= pk * 10.0 ** (float(opt["onset_db"]) / 20.0))) - pre)
    x = x[..., start:]
    # the tail: to where the recording has fallen to the floor, or to max_ms, and faded over fade_ms
    env = envelope(x)
    above = np.nonzero(env >= env.max() * 10.0 ** (float(opt["floor_db"]) / 20.0))[0]
    fade = max(2, int(float(opt["fade_ms"]) * SR / 1000.0))
    end = min(x.shape[-1], int(above[-1]) + 1 + fade)
    if opt["max_ms"] > 0.0:
        end = min(end, int(float(opt["max_ms"]) * SR / 1000.0))
    body = x[..., :end]
    rise = max(2, int(float(opt["attack_ms"]) * SR / 1000.0))
    # both fades are as long as asked for where the rules for a stored file allow it: the fade-in gets
    # shorter until the onset lies inside ONSET_MS, the fade-out longer until the end is under TAIL_DB
    while True:
        fade, rise = min(fade, end * 2 // 3), min(rise, end // 3)
        x = np.array(body)
        x[..., end - fade:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(fade) + 1) / fade)
        x[..., :rise] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(rise) / rise)
        x *= 10.0 ** (STORE_PEAK_DB / 20.0) / float(np.max(np.abs(x)))
        if onset_ms(x) > ONSET_MS and rise > 2:
            rise = max(2, rise * 3 // 4)
        elif tail_db(x) > TAIL_DB and fade < end * 2 // 3:
            fade = fade * 5 // 4 + 1
        else:
            break
    if onset_ms(x) > ONSET_MS:
        raise Refused(f"the onset lies at {onset_ms(x):.2f} ms: a higher onset_db or a shorter lead_ms brings it in")
    if tail_db(x) > TAIL_DB:
        raise Refused(f"the last {TAIL_MS:.0f} ms are at {tail_db(x):.1f} dB, not under {TAIL_DB:.0f}: "
                      f"the recording stops while it still sounds")
    return x, {"cut_ms": start * 1000.0 / SR, "top_ms": (top - start) * 1000.0 / SR,
               "attack_ms": rise * 1000.0 / SR, "fade_ms": fade * 1000.0 / SR,
               "fade_db": db(float(env[max(0, end - fade)]) / (float(env.max()) + 1e-30))}


def trim_for(x: np.ndarray, kind: str, art: str) -> float:
    """gain_db of a stored recording: what brings its first 50 ms, played at velocity 1, to the level
    of the modelled piece.  0 when no modelled piece answers to the kind."""
    ref = reference(kind, art)
    have = rms50(x) * 10.0 ** (sampler.PEAK_DB / 20.0) / float(np.max(np.abs(x)))
    if ref is None or have <= 0.0:
        return 0.0
    return round(min(TRIM_DB[1], max(TRIM_DB[0], db(ref / have))), 1)


# ----------------------------------------------------------------------------- indexes

def packs(root: pathlib.Path) -> list:
    return sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name) if root.is_dir() else []


def read_index(folder: pathlib.Path) -> dict:
    path = folder / "index.json"
    if not path.is_file():
        return {"version": sampler.VERSION, "pack": folder.name, "samples": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise Refused(f"{path}: {err}") from None
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
        raise Refused(f"{path}: not an index")
    return data


def write_index(folder: pathlib.Path, data: dict) -> None:
    """The index with one entry per line, sorted by id."""
    head = {k: v for k, v in data.items() if k != "samples"}
    lines = [json.dumps(head, ensure_ascii=False, indent=1)[:-2] + ","]
    rows = sorted(data["samples"], key=lambda e: e["id"])
    lines.append(' "samples": [' + ("" if rows else "]"))
    lines += ["  " + json.dumps(e, ensure_ascii=False) + ("," if i + 1 < len(rows) else "") for i, e in enumerate(rows)]
    if rows:
        lines.append(" ]")
    write_text(folder / "index.json", "\n".join(lines) + "\n}\n")


def licenses_text(root: pathlib.Path) -> str:
    out = ["# Sample packs: licences and credits", "",
           "Written by `tools/samples_index.py licenses` from the index of every pack. Do not edit by hand.", ""]
    found = False
    for folder in packs(root):
        data = read_index(folder)
        if not data["samples"]:
            continue
        found = True
        title = data.get("title") or ""
        out += [f"## {folder.name}" + (f": {title}" if title else ""), "",
                "| licence | author | source | files |", "|---|---|---|---|"]
        rows: dict = {}
        for e in data["samples"]:
            key = (str(e.get("license", "")), str(e.get("author", "")), str(e.get("source", "")))
            rows[key] = rows.get(key, 0) + 1
        for (lic, author, source), count in sorted(rows.items()):
            url = LICENSES.get(lic)
            out.append(f"| {f'[{lic}]({url})' if url else lic} | {author} | {source} | {count} |")
        credits = data.get("credits") or []
        if credits:
            out += ["", "From the notes that came with the recordings:", ""] + [f"> {line}".rstrip() for line in credits]
        out += ["", "Changes made for this package: chosen takes only, 16 bit, 48 kHz, mono where the recording is one "
                    "hit, cut to the stroke, faded at both ends, rumble under a high instrument filtered away, the peak "
                    "set just under full scale.", ""]
    if not found:
        out += ["No pack is installed.", ""]
    return "\n".join(out)


def write_licenses(root: pathlib.Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    write_text(root / "LICENSES.md", licenses_text(root))


# ----------------------------------------------------------------------------- add

def _named(stem: str) -> tuple | None:
    """(art, layer, rr) of a file called ``<art>_<layer>_<rr>``, (art, None, rr) of ``<art>_<rr>``."""
    m = re.fullmatch(r"([a-z][a-z0-9]*)[_-](\d+)[_-](\d+)", stem.lower())
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3))
    m = re.fullmatch(r"([a-z][a-z0-9]*)[_-](\d+)", stem.lower())
    return (m.group(1), None, int(m.group(2))) if m else None


def _groups(args) -> tuple[dict, list]:
    """The pack's description and its groups, from the map or from the command line."""
    src = pathlib.Path(args.src)
    flags = {k: getattr(args, k) for k in OPTIONS if getattr(args, k) is not None}
    if args.map:
        try:
            plan = json.loads(pathlib.Path(args.map).read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise Refused(f"{args.map}: {err}") from None
        groups = [dict(g) for g in plan.get("groups", [])]
    else:
        plan = {}
        files = sorted(p.name for p in src.iterdir() if p.suffix.lower() in AUDIO) if src.is_dir() else []
        named = {f: _named(pathlib.Path(f).stem) for f in files}
        layers = max([n[1] for n in named.values() if n and n[1]] or [1])
        by: dict = {}
        for f in files:
            art, layer, rr = named[f] or (args.art, None, None)
            if named[f] and args.art:
                art = args.art
            by.setdefault((art or "hit", layer or args.layer), []).append((rr, f))
        groups = []
        for (art, layer), rows in sorted(by.items()):
            vel = args.vel if args.vel is not None else (layer / layers if layers > 1 else 1.0)
            groups.append({"set": args.set, "kind": args.kind, "art": art, "layer": layer, "vel": vel,
                           "files": [f for _, f in rows], "rr": [rr for rr, _ in rows] if all(r for r, _ in rows) else None})
    head = {"pack": args.pack or plan.get("pack"), "title": args.title or plan.get("title", ""),
            "credits": plan.get("credits", [])}
    if args.credits:
        head["credits"] = pathlib.Path(args.credits).read_text(encoding="utf-8").splitlines()
    for g in groups:
        for key in ("license", "author", "source"):
            g.setdefault(key, getattr(args, key) or plan.get(key) or "")
        g.setdefault("kind", args.kind or "")
        g.setdefault("set", args.set or "")
        g["opt"] = {**OPTIONS, **{k: plan[k] for k in OPTIONS if k in plan}, **flags, **{k: g[k] for k in OPTIONS if k in g}}
    return head, groups


def cmd_add(args) -> int:
    root = pathlib.Path(args.root)
    head, groups = _groups(args)
    name = head["pack"]
    if not (isinstance(name, str) and NAME.match(name)):
        raise Refused("--pack: a name of small letters, digits and underscores is needed")
    if not groups or not any(g.get("files") for g in groups):
        raise Refused("no recordings to add")
    folder = root / name
    data = read_index(folder)
    data = {**data, "version": sampler.VERSION, "pack": name, "samples": [] if args.clean else data["samples"]}
    old = read_index(folder)["samples"] if args.clean else []
    if head["title"]:
        data["title"] = head["title"]
    if head["credits"]:
        data["credits"] = [str(line) for line in head["credits"]]
    have = {e["id"]: e for e in data["samples"]}
    made: list = []                                   # (file name, bytes): written when every recording is in
    for g in groups:
        kind, art, inst = str(g.get("kind", "")), str(g.get("art", "") or "hit"), str(g.get("set", "") or "")
        layer, vel, opt = int(g.get("layer", 1) or 1), float(g.get("vel", 1.0)), g["opt"]
        if not NAME.match(kind) or not NAME.match(art) or (inst and not NAME.match(inst)):
            raise Refused(f"kind {kind!r}, art {art!r}, set {inst!r}: small letters, digits and underscores")
        if g["license"] not in LICENSES:
            raise Refused(f"licence {g['license']!r}: one of {', '.join(LICENSES)}")
        if not g["author"] or not str(g["source"]).startswith(("http://", "https://")):
            raise Refused("an author and a source URL are needed")
        if not 0.0 < vel <= 1.0:
            raise Refused(f"vel {vel}: 0 .. 1")
        numbers = g.get("rr") or range(1, len(g.get("files", [])) + 1)
        for rr, rel in zip(numbers, g.get("files", [])):
            try:
                x, info = prepare(load(pathlib.Path(args.src) / rel), opt)
            except Refused as err:
                raise Refused(f"{rel}: {err}") from None
            gain = float(opt["gain_db"]) if opt["gain_db"] is not None else trim_for(x, str(opt["ref"] or kind), art)
            blob = wav_bytes(x)
            ident = f"{name}.{inst + '.' if inst else ''}{art}.{layer}.{int(rr)}"
            fname = ident.partition(".")[2].replace(".", "_") + ".wav"
            made.append((fname, blob))
            have[ident] = {"id": ident, "file": fname, "sha": sampler.digest(blob),
                           "pack": f"{name}.{inst}" if inst else name, "kind": kind, "art": art,
                           "vel": round(vel, 3), "rr": int(rr), "gain_db": gain, "license": g["license"],
                           "author": g["author"], "source": g["source"], "origin": str(rel)}
            print(f"{ident:34} {x.shape[-1] * 1000.0 / SR:5.0f} ms  gain {gain:+5.1f} dB  cut at {info['cut_ms']:5.1f} ms, "
                  f"fade-in {info['attack_ms']:3.1f} ms, loudest {info['top_ms']:4.1f} ms in, fade-out {info['fade_ms']:3.0f} ms "
                  f"from {info['fade_db']:5.1f} dB  <- {rel}")
    folder.mkdir(parents=True, exist_ok=True)
    for e in old:
        (folder / str(e.get("file", ""))).unlink(missing_ok=True)
    for fname, blob in made:
        (folder / fname).write_bytes(blob)
    data["samples"] = list(have.values())
    write_index(folder, data)
    write_licenses(root)
    print(f"{name}: {len(have)} recordings, {folder_bytes(folder) / 1e6:.2f} MB")
    return 0


# ----------------------------------------------------------------------------- check, list, licenses

def folder_bytes(folder: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def problems(root: pathlib.Path, budget_mb: float = BUDGET_MB) -> list:
    """Everything that is wrong under ``root``; ``[]`` when the packs are as they should be."""
    bad: list = []
    total = 0
    keep, sampler.ROOT = sampler.ROOT, root
    try:
        taken = sampler.indexed()                     # what the loader makes of the indexes, damaged sets too
    finally:
        sampler.ROOT = keep
    for folder in packs(root):
        where = folder.name
        try:
            data = read_index(folder)
        except Refused as err:
            bad.append(str(err))
            continue
        if not (folder / "index.json").is_file():
            bad.append(f"{where}: no index.json")
        if data.get("version") != sampler.VERSION:
            bad.append(f"{where}: version {data.get('version')!r}, want {sampler.VERSION}")
        seen: set = set()
        files: set = set()
        for raw in data["samples"]:
            ident = raw.get("id") if isinstance(raw, dict) else None
            total += 1
            if ident in seen:
                bad.append(f"{ident}: listed twice")
            seen.add(ident)
            e = taken.get(ident) if isinstance(ident, str) else None
            if e is None or not ident.startswith(where + "."):
                bad.append(f"{where}: {ident!r}: not an entry the sampler takes (id, file, sha, kind, pack, vel, rr, gain_db)")
                continue
            files.add(e["file"])
            if e.get("license") not in LICENSES:
                bad.append(f"{ident}: licence {e.get('license')!r} is not one of {', '.join(LICENSES)}")
            if not e.get("author") or not str(e.get("source", "")).startswith(("http://", "https://")):
                bad.append(f"{ident}: author or source URL missing")
            try:
                blob = (folder / e["file"]).read_bytes()
            except OSError as err:
                bad.append(f"{ident}: {err}")
                continue
            if sampler.digest(blob) != e["sha"]:
                bad.append(f"{ident}: {e['file']} is {sampler.digest(blob)}, the index says {e['sha']}")
                continue
            try:
                x = sampler.decode(blob)
                with wave.open(io.BytesIO(blob), "rb") as fh:
                    if fh.getsampwidth() != 2:
                        raise ValueError("not 16 bit")
            except (ValueError, wave.Error, EOFError) as err:
                bad.append(f"{ident}: {err}")
                continue
            if onset_ms(x) > ONSET_MS:
                bad.append(f"{ident}: onset at {onset_ms(x):.2f} ms")
            if tail_db(x) > TAIL_DB:
                bad.append(f"{ident}: the last {TAIL_MS:.0f} ms are at {tail_db(x):.1f} dB")
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in AUDIO and p.name not in files:
                bad.append(f"{where}: {p.name} is in no index")
    if root.is_dir():
        size = folder_bytes(root)
        if size > budget_mb * 1e6:
            bad.append(f"{root}: {size / 1e6:.2f} MB, the budget is {budget_mb:g} MB")
        lic = root / "LICENSES.md"
        try:
            if total and (not lic.is_file() or lic.read_text(encoding="utf-8") != licenses_text(root)):
                bad.append("LICENSES.md is not what the indexes say: run the licenses command")
        except Refused:
            pass
    return bad


def cmd_check(args) -> int:
    root = pathlib.Path(args.root)
    bad = problems(root, args.budget_mb)
    for line in bad:
        print(line)
    if bad:
        print(f"{len(bad)} problem(s)")
        return 1
    count = sum(len(read_index(folder)["samples"]) for folder in packs(root))
    print(f"ok: {count} recordings in {(folder_bytes(root) if root.is_dir() else 0) / 1e6:.2f} MB under {root}")
    return 0


def cmd_list(args) -> int:
    root = pathlib.Path(args.root)
    print(f"{'id':36}{'kind':11}{'art':6}{'vel':>5}{'rr':>3}{'ms':>6}{'peak dB':>8}{'gain_db':>8}{'loudest ms':>11}"
          f"{'tail dB':>8}{'bytes':>7}")
    for folder in packs(root):
        for e in sorted(read_index(folder)["samples"], key=lambda e: e["id"]):
            blob = (folder / e["file"]).read_bytes()
            x = sampler.decode(blob).astype(np.float64)
            print(f"{e['id']:36}{e['kind']:11}{e['art']:6}{e['vel']:5.2f}{e['rr']:3d}{x.shape[-1] * 1000.0 / SR:6.0f}"
                  f"{db(float(np.max(np.abs(x)))):8.2f}{e['gain_db']:+8.1f}{float(np.argmax(envelope(x))) * 1000.0 / SR:11.1f}"
                  f"{tail_db(x):8.1f}{len(blob):7d}")
    return 0


def cmd_licenses(args) -> int:
    write_licenses(pathlib.Path(args.root))
    print(pathlib.Path(args.root) / "LICENSES.md")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    sub = ap.add_subparsers(dest="cmd", required=True)
    root = str(sampler.ROOT)
    a = sub.add_parser("add", help="bring recordings into a pack")
    a.add_argument("src", metavar="SRC_DIR")
    a.add_argument("--pack", help="name of the pack folder (or \"pack\" in the map)")
    a.add_argument("--set", default="", help="the instrument inside the pack, when it holds several")
    a.add_argument("--kind", default="", help="what the parts ask for: shaker, tambourine, clap, ...")
    a.add_argument("--art", default="", help="articulation: fwd, back, hit, shake, ...")
    a.add_argument("--vel", type=float, help="velocity the recordings were played at, 0 .. 1")
    a.add_argument("--layer", type=int, default=1, help="number of that velocity layer")
    a.add_argument("--license", default="", help=" | ".join(LICENSES))
    a.add_argument("--author", default="")
    a.add_argument("--source", default="", help="URL the recordings came from")
    a.add_argument("--title", default="")
    a.add_argument("--credits", help="text file with the notes that came with the recordings")
    a.add_argument("--map", help="JSON file that names and places the recordings one by one")
    a.add_argument("--clean", action="store_true", help="empty the pack first")
    for key, default in OPTIONS.items():
        flag = "--" + key.replace("_", "-")
        if key == "stereo":
            a.add_argument(flag, action="store_const", const=True, default=None)
        elif key == "ref":
            a.add_argument(flag, default=None)
        else:
            a.add_argument(flag, type=float, default=None, help=f"default {default}" if default is not None else None)
    a.add_argument("--root", default=root)
    a.set_defaults(run=cmd_add)
    c = sub.add_parser("check", help="verify every pack")
    c.add_argument("--root", default=root)
    c.add_argument("--budget-mb", type=float, default=BUDGET_MB)
    c.set_defaults(run=cmd_check)
    ls = sub.add_parser("list", help="table of every recording")
    ls.add_argument("--root", default=root)
    ls.set_defaults(run=cmd_list)
    li = sub.add_parser("licenses", help="write LICENSES.md again")
    li.add_argument("--root", default=root)
    li.set_defaults(run=cmd_licenses)
    args = ap.parse_args(argv)
    try:
        return int(args.run(args))
    except Refused as err:
        print(f"samples_index: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
