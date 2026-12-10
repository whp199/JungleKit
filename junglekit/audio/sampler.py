# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sampled sounds: recordings that ship with the package, found through a manifest and read as they are.

The recordings live in packs, one folder each under ``samples/``::

    samples/<pack>/index.json        {"version": 1, "pack": "<pack>", "samples": [entry, ...]}
    samples/<pack>/<file>.wav        mono or stereo PCM, 16 or 24 bit, 48 kHz
    samples/LICENSES.md              written by tools/samples_index.py from every index

A pack is added by adding its folder; no file is shared between packs.  ``manifest()`` merges every
index, the packs in the order of their folder names.  An entry::

    {"id": "<pack>.<set>.<art>.<layer>.<rr>", "file": "<name>.wav", "sha": "<32 hex>",
     "pack": "<pack>.<set>", "kind": "shaker", "art": "fwd", "vel": 0.7, "rr": 1, "gain_db": 0.0,
     "license": "CC0-1.0", "author": "...", "source": "https://..."}

id       starts with the name of the pack folder and a dot, so ids of different packs never meet
pack     the instrument the recording belongs to: the pack folder, or the folder, a dot and a name
         when one folder holds several instruments.  ``pack(kind)`` groups by it
kind     what a part asks for ("shaker", "tambourine", "clap", ...); art = the articulation
vel      the velocity the recording was played at, 0 .. 1 (its layer); rr = its round-robin number
sha      blake2b-16 of the bytes of the file.  It is an argument of every builder here, because the
         bank fingerprints code and not data: another file under the same name gives its sounds new
         keys, and a file that is not the one a key names is refused instead of played
gain_db  trim that puts the recording at the loudness of the modelled piece it stands in for

Whatever else an index or an entry holds (title, credits, the file a recording was made from) is
for tools/samples_index.py and the list of licences; this module hands it through unread.

An index that is missing, unreadable, empty or of another version adds nothing, and so does an
entry that is not of this shape: with no pack at all ``manifest()`` is ``{}`` and nothing here is
ever asked for.  A set (the entries of one ``pack`` value) with a file that is missing or is not
the one its ``sha`` names adds nothing either: ``manifest()`` reads every listed file once and
leaves such a set out whole, so that a part plays the modelled piece instead of a set with holes
(``damaged()`` says which and why).  Nothing in this module plans or draws; builders of other
kinds of sampled sound read their entries and recordings through ``entry`` and ``audio``.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct

import numpy as np

from .core import SR, declick

VERSION = 1

ROOT = pathlib.Path(__file__).parent / "samples"     # tests point this at a folder of their own
PEAK_DB = -3.0                   # peak of a hit at vel 1 and gain_db 0, as the modelled pieces have it
GAIN_DB = (-24.0, 12.0)          # a gain_db outside this is a mistake in an index, not a trim

# (what the index files looked like, the manifest read from them, the sets left out of it, every entry listed)
_SEEN: tuple | None = None
_HEX = frozenset("0123456789abcdef")


# ----------------------------------------------------------------------------- manifest

def _number(x, lo: float, hi: float) -> float | None:
    """``x`` as a float in lo .. hi, None if it is not a number or lies outside."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    val = float(x)
    return val if math.isfinite(val) and lo <= val <= hi else None


def _entry(folder: str, raw) -> dict | None:
    """One entry of the index of ``folder`` with every key a reader relies on, None if it cannot be used."""
    if not isinstance(raw, dict):
        return None
    e = dict(raw)
    ident, name, sha, kind = e.get("id"), e.get("file"), e.get("sha"), e.get("kind")
    if not (isinstance(ident, str) and ident.startswith(folder + ".") and ":" not in ident):
        return None
    if not (isinstance(name, str) and name and name == pathlib.PurePosixPath(name).name
            and "\\" not in name and not name.startswith(".")):
        return None                                   # a bare file name: nothing outside the pack folder
    if not (isinstance(sha, str) and len(sha) == 32 and set(sha) <= _HEX):
        return None
    if not (isinstance(kind, str) and kind):
        return None
    pack_name = e.setdefault("pack", folder)
    if not (isinstance(pack_name, str) and (pack_name == folder or pack_name.startswith(folder + "."))):
        return None
    if not isinstance(e.setdefault("art", ""), str):
        return None
    vel = _number(e.setdefault("vel", 1.0), 0.0, 1.0)
    gain = _number(e.setdefault("gain_db", 0.0), *GAIN_DB)
    rr = e.setdefault("rr", 1)
    if vel is None or vel <= 0.0 or gain is None or isinstance(rr, bool) or not isinstance(rr, int):
        return None
    e["vel"], e["gain_db"] = vel, gain
    return e


def _read_index(path: pathlib.Path) -> list:
    """The usable entries of one index file; ``[]`` whatever is wrong with it."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return []
    if not isinstance(data, dict) or data.get("version") != VERSION or not isinstance(data.get("samples"), list):
        return []
    return [e for e in (_entry(path.parent.name, raw) for raw in data["samples"]) if e is not None]


def _file(root: pathlib.Path, e: dict) -> pathlib.Path:
    """Where the recording of entry ``e`` lies under ``root``."""
    return root / e["id"].partition(".")[0] / e["file"]


def _whole(root: pathlib.Path, found: dict) -> tuple:
    """``found`` without the sets that are not whole, and those sets: pack value -> what is wrong.

    Every listed file is read once and held against its ``sha``.  One file that is missing or
    altered takes its whole set out (every entry with the same ``pack``), not its own entry alone:
    a set with one stroke in eight gone would play with holes, a set that is not there is never
    chosen and the modelled piece plays."""
    bad: dict = {}
    for e in found.values():
        try:
            have = digest(_file(root, e).read_bytes())
        except (OSError, ValueError) as err:          # ValueError: a name no file can have
            bad.setdefault(e["pack"], []).append(f"{e['file']}: {getattr(err, 'strerror', None) or err}")
            continue
        if have != e["sha"]:
            bad.setdefault(e["pack"], []).append(f"{e['file']} is {have}, not {e['sha']}")
    if not bad:
        return found, bad
    return {ident: e for ident, e in found.items() if e["pack"] not in bad}, bad


def manifest() -> dict:
    """id -> entry for every pack under ``ROOT``; ``{}`` when there is none.  Read only: the dict is
    kept and handed out again for as long as the index files stay as they are.

    Only whole sets are in it (see ``_whole``): the files are read and checked when the indexes are,
    once per process and folder, not on every call.  A file that changes after that is caught by
    ``audio``."""
    global _SEEN
    root = ROOT
    try:
        files = sorted(root.glob("*/index.json"), key=lambda p: p.parent.name)
        stats = [p.stat() for p in files]
    except OSError:
        return {}
    look = (str(root), tuple((p.parent.name, st.st_mtime_ns, st.st_size) for p, st in zip(files, stats)))
    if _SEEN is not None and _SEEN[0] == look:
        return _SEEN[1]
    found: dict = {}
    for path in files:
        for e in _read_index(path):
            found.setdefault(e["id"], e)
    whole, bad = _whole(root, found)
    _SEEN = (look, whole, bad, found)
    return whole


def damaged() -> dict:
    """pack value -> what is wrong with its files, for every set ``manifest()`` left out; ``{}`` when
    all are whole."""
    manifest()
    seen = _SEEN
    if seen is None or seen[0][0] != str(ROOT):       # the folder could not be looked at
        return {}
    return {name: list(why) for name, why in seen[2].items()}


def indexed() -> dict:
    """id -> entry as the indexes list them, the sets of ``damaged()`` included: for a tool that
    says what is wrong with a pack.  Nothing that plays reads this."""
    manifest()
    seen = _SEEN
    if seen is None or seen[0][0] != str(ROOT):
        return {}
    return seen[3]


def entry(id: str) -> dict:
    """The entry of one recording.  ValueError if no pack has it."""
    e = manifest().get(id)
    if e is None:
        raise ValueError(f"sampler: no sample {id!r}")
    return e


def pack(kind: str) -> dict:
    """pack name -> the entries of ``kind`` in it, sorted by id; ``{}`` when there are none."""
    out: dict = {}
    for ident, e in sorted(manifest().items()):
        if e["kind"] == kind:
            out.setdefault(e["pack"], []).append(e)
    return out


# ----------------------------------------------------------------------------- recordings

def digest(data: bytes) -> str:
    """The ``sha`` of a file with these bytes."""
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def decode(data: bytes) -> np.ndarray:
    """The bytes of a WAV file -> float32, mono ``(n,)`` or stereo ``(2, n)``, full scale = 1.

    Reads what the packs hold and nothing else: uncompressed PCM, 16 or 24 bit, one or two
    channels, 48 kHz.  ValueError says what is in the way for any other file."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    fmt = pcm = None
    pos = 12
    while pos + 8 <= len(data):
        tag, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = data[pos + 8: pos + 8 + size]          # a size past the end of the file: what is there
        if tag == b"fmt " and fmt is None:
            fmt = body
        elif tag == b"data" and pcm is None:
            pcm = body
        pos += 8 + size + (size & 1)
    if fmt is None or len(fmt) < 16 or pcm is None:
        raise ValueError("no format or no audio in the WAV file")
    code, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if code == 0xFFFE and len(fmt) >= 26:             # the extensible header: the real code is further on
        code = struct.unpack_from("<H", fmt, 24)[0]
    if code != 1:
        raise ValueError(f"WAV format {code} is not uncompressed PCM")
    if channels not in (1, 2) or bits not in (16, 24) or rate != SR or align != channels * bits // 8:
        raise ValueError(f"{channels} channel(s), {bits} bit, {rate} Hz: want mono or stereo, 16 or 24 bit, {SR} Hz")
    frames = len(pcm) // align
    if frames == 0:
        raise ValueError("no audio in the WAV file")
    pcm = pcm[: frames * align]
    if bits == 16:
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    else:
        b = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = (v - ((v & 0x800000) << 1)).astype(np.float32) / 8388608.0
    if channels == 2:
        x = x.reshape(-1, 2).T
    return np.ascontiguousarray(x, dtype=np.float32)


def audio(id: str, sha: str) -> np.ndarray:
    """One recording as it is on disk -> float32, mono ``(n,)`` or stereo ``(2, n)``.

    ValueError if no pack has ``id``, if the file cannot be read, or if its bytes are not the ones
    that ``sha`` names: a key never plays other audio than the one it was made for."""
    e = entry(id)
    try:
        data = _file(ROOT, e).read_bytes()
    except OSError as err:
        raise ValueError(f"sampler: {id}: {err}") from None
    have = digest(data)
    if have != sha:
        raise ValueError(f"sampler: {id}: {e['file']} is {have}, not {sha}")
    try:
        return decode(data)
    except ValueError as err:
        raise ValueError(f"sampler: {id}: {err}") from None


def hit(id: str, sha: str, vel: float = 1.0) -> np.ndarray:
    """One recorded hit -> mono float32, dry, its own decay, onset at sample 0.

    id, sha  the recording (see ``audio``); a stereo file is summed to mono
    vel      0.02 .. 1: peak -3 dBFS + 30 log10(vel) + the entry's gain_db, as ``cymbals.hit`` sets
             its level.  The recording itself is the same at every vel; the parts pick the layer
    The ends get the few samples of fade that a file from another tool may lack."""
    try:
        v = float(vel)
    except (TypeError, ValueError):
        v = 1.0
    v = min(1.0, max(0.02, v)) if math.isfinite(v) else 1.0
    gain_db = entry(id)["gain_db"]
    x = audio(id, sha).astype(np.float64)
    if x.ndim == 2:
        x = 0.5 * (x[0] + x[1])
    x = declick(x)
    pk = float(np.max(np.abs(x))) if x.size else 0.0
    if pk <= 1e-9:
        raise ValueError(f"sampler: {id}: the recording is silent")
    target = 10.0 ** ((PEAK_DB + gain_db) / 20.0) * v ** 1.5
    return np.ascontiguousarray(x * (target / pk), dtype=np.float32)
