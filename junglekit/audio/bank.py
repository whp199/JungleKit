# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sound bank: deterministic renders, cached in memory and on disk, built in worker processes.

Every sound the engine plays (a drum hit, a break, a bass line, a pad chord) is described by a
*spec*: the name of a builder function plus JSON-able keyword arguments.

    s = spec("kit:snare", tune=0.3, vel=0.9, seed=4)      # -> junglekit.audio.kit.snare(**kw)
    snare = bank.get(s)                                   # float32 (n,) or (2, n)

Builders are pure functions of their arguments (all randomness comes from seeds in the arguments),
so a spec's key (a hash of builder, arguments, sample rate and the source code behind the builder)
names its sound for good. That makes three things cheap:

* a memory cache with a byte budget, so repeated phrases are rendered once;
* an optional disk cache under ``$XDG_CACHE_HOME/junglekit/bank`` for expensive, reusable sounds
  (``persist=True``), capped in size (pruned when a bank starts and when it closes), written
  atomically, safe to delete at any time;
* building ahead of time in forked worker processes, off the audio process.

The code behind a builder is the file of its module together with the file of every module of this
package that it imports, directly or through another module. An edit to an instrument therefore
gives its sounds new keys by itself, and a cached sound never comes from other code than the code
that would build it now. The versions of NumPy and Python are part of every key as well.

A builder returns a mono ``(n,)`` or stereo ``(2, n)`` array, or a dict whose values are arrays or
JSON-able metadata (for example a break with its slice points). Floating-point arrays come back as
float32. A builder that raises is logged and yields ``None``; callers skip the sound.

Offline, ``get`` waits for a sound for as long as it takes, so a render is complete and comes out
the same every time. The live engine sets ``deadline`` before every bar: ``get`` then waits no
longer than that, a sound that is not ready is left out of the bar, and it goes to the front of
the queue so that it is there for a later one.

The workers are looked after. One that dies, is stopped for long or does not come back from a job
is replaced, and its job goes to another worker; a sound is given up only when two workers have
died or hung while they were building it. Workers that keep dying as fast as they are replaced
(beyond one loss of the whole pool) are given up, and sounds are then built on demand. A worker
hands the memory of each build back to the system, and one that has built many sounds or holds much
memory all the same makes way for a fresh one, so that a long set does not grow the pool.

The ``Bank`` object is used from one thread only. Workers are forked in ``start()``; call it before
the process starts any threads. (A replacement is forked later, from the thread that uses the
bank; the new process keeps nothing of its parent but its own socket.)
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import re
import select
import signal
import socket
import sys
import threading
import time
import traceback
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .core import SR

BANK_VERSION = 2                 # bump to throw away every cached sound by hand (the keys follow the code by themselves)
BUILD_LIMIT_S = 120.0            # a worker that builds one sound for longer than this is replaced
STOP_LIMIT_S = 5.0               # ... and so is a worker that has been stopped for this long
WORKER_JOBS = 400                # a worker makes way for a fresh one after this many sounds ...
WORKER_MB = 250.0                # ... or once this much memory is its own: what a long run of builds
#                                  leaves behind in a process goes back to the system only when it ends
PRUNE_KEEP_S = 600.0             # cache files written or read this recently stay when the cache is pruned:
#                                  another program (the app beside an export) may be using them
_PKG = __name__.rsplit(".", 1)[0]
# NumPy does not promise the same random numbers or FFT results from one version to the next, nor
# does Python its arithmetic: a cached sound belongs to the versions that built it.
_RUNTIME = f"numpy {np.__version__}|python {sys.version_info[0]}.{sys.version_info[1]}"


# ----------------------------------------------------------------------------- specs

def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Spec):
        return {"$spec": o.key}
    raise TypeError(f"not JSON-able in a sound spec: {type(o).__name__}")


def _module(name: str):
    return importlib.import_module(name if "." in name else f"{_PKG}.{name}")


@dataclass(frozen=True, slots=True)
class Spec:
    """A named, hashable recipe for one sound. Create with ``spec()``."""
    fn: str            # "module:function" (module relative to junglekit.audio)
    args: str          # canonical JSON of the keyword arguments
    key: str           # content hash
    persist: bool      # keep the render in the disk cache
    code: str = field(default="", compare=False)    # fingerprint of the code behind the sound, as in the key

    def kwargs(self) -> dict:
        return json.loads(self.args)

    def __repr__(self) -> str:
        a = self.args if len(self.args) <= 70 else self.args[:67] + "..."
        return f"Spec({self.fn} {a})"


def spec(fn: str, _persist: bool = False, **kw) -> Spec:
    """Recipe for ``junglekit.audio.<module>.<function>(**kw)`` given as ``"module:function"``.

    The key covers the arguments and the code behind the builder. An argument that names another
    builder as ``"module:function"`` (``post`` treats the sound of another builder) brings the code
    of that builder into the key as well."""
    args = json.dumps(kw, sort_keys=True, separators=(",", ":"), default=_jsonable)
    code = _fingerprint(fn.partition(":")[0], kw)
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{BANK_VERSION}|{SR}|{_RUNTIME}|{fn}|{code}|".encode())
    h.update(args.encode())
    return Spec(fn, args, h.hexdigest(), bool(_persist), code)


def _resolve(fn: str):
    mod, _, name = fn.partition(":")
    return getattr(_module(mod), name)


# ----------------------------------------------------------------------------- the code behind a builder

# Modules that plan, mix and schedule never shape a rendered sound, and no instrument imports one but
# this module itself: ``post`` imports it to fetch the sound it treats. An edit to the bank leaves
# every cached sound valid, so it stays out of the fingerprints. Every other module that a builder
# imports, whatever it is for, is part of the code behind its sounds.
_NOT_SOUND = frozenset({"bank"})

# Files that changed after this moment may differ from the code that this process (and the workers
# forked from it) runs: the second of margin covers the modules that were imported just before this one.
_LOADED_NS = time.time_ns() - 1_000_000_000

_SRC: dict[str, tuple | None] = {}       # module -> (file, time stamp, digest, imported names, is a package); None = no source file
_CODE: dict[str, tuple[str, tuple]] = {}    # builder module -> (fingerprint, ((file, time stamp), ...))
_NAMED: dict[str, str | None] = {}       # a string argument -> the builder module it names, None = it names none
_SEEN: dict | None = None                # "parser version:digest of a source file" -> its import statements
_SEEN_MAX = 400                          # file versions remembered there
_PARSER = 2                              # version of the answers of _import_statements; others are not used
_BUILDER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*:[A-Za-z_][A-Za-z0-9_]*\Z")


def _stamp(st: os.stat_result) -> int:
    """When a file last changed. Its change time counts as well as its modification time: a copy that
    keeps the modification time of an older file, or a utime(), can set the one back but not the other."""
    return max(st.st_mtime_ns, st.st_ctime_ns)


def _read(path: str) -> tuple[bytes, int]:
    """A source file and its time stamp."""
    with open(path, "rb") as f:
        return f.read(), _stamp(os.fstat(f.fileno()))


def _statements(hit: Any) -> bool:
    """Is a remembered answer of _import_statements of its shape: ``[[level, module, [name, ...]], ...]``?"""
    return type(hit) is list and all(
        type(st) is list and len(st) == 3 and type(st[0]) is int and st[0] >= 0 and type(st[1]) is str
        and type(st[2]) is list and all(type(name) is str for name in st[2]) for st in hit)


def _import_statements(src: bytes, digest: str) -> list:
    """Every import statement of a source file as ``[level, module, names]``.

    The whole file is parsed and every block of statements is searched: an import can stand in any
    of them, and some builders import an instrument inside a function. That takes ten to thirty
    milliseconds per instrument, so the answer for the exact bytes of a file (``digest``) is kept
    in a small file in the directory of the sound cache, and a program that starts later reads it
    there. An answer of another version of this parser, or one of the wrong shape, is not used."""
    global _SEEN
    tag = f"{_PARSER}:{digest}"
    if _SEEN is None:
        _SEEN = _seen_load()
    hit = _SEEN.get(tag)
    if not _statements(hit):
        _SEEN = {**_seen_load(), **_SEEN}     # another process (the one that forked this worker) may have it by now
        hit = _SEEN.get(tag)
    if _statements(hit):
        return hit
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(src)
    found = []
    todo: list = [tree]
    while todo:
        node = todo.pop()
        for block in ("body", "orelse", "finalbody", "handlers", "cases"):
            for child in getattr(node, block, None) or ():
                if isinstance(child, ast.Import):
                    found.extend([0, a.name, []] for a in child.names)
                elif isinstance(child, ast.ImportFrom):
                    found.append([child.level, child.module or "", [a.name for a in child.names]])
                else:
                    todo.append(child)
    found.sort()
    merged = _seen_load()
    merged.update(_SEEN)
    merged[tag] = found
    _SEEN = dict(list(merged.items())[-_SEEN_MAX:])
    path = _seen_path()
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_SEEN, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return found


def _seen_path() -> str:
    return os.path.join(_ACTIVE_DIR or cache_dir(), "imports.json")


def _seen_load() -> dict:
    try:
        with open(_seen_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _imports(src: bytes, digest: str, pkg: str) -> tuple[str, ...]:
    """Every dotted name that a source file imports, with relative ones resolved against ``pkg``.
    ``from a import b`` gives both ``a`` and ``a.b``, because ``b`` may be a module."""
    here = pkg.split(".") if pkg else []
    names: set[str] = set()
    for level, module, what in _import_statements(src, digest):
        if level > len(here):
            continue
        base = here[: len(here) - level + 1] if level else []
        mod = ".".join(base + ([module] if module else []))
        if mod:
            names.add(mod)
            names.update(f"{mod}.{name}" for name in what if name != "*")
    return tuple(sorted(names))


def _scan(full: str) -> tuple | None:
    """What the source file of a module says, read without importing the module: where it is, its
    time stamp, a digest of its bytes and the names it imports. ``None`` for a module without a
    source file (a module that a program has made up at run time, for one).

    A source file that cannot be read or parsed is said so on stderr and gets the time stamp -1:
    the sounds behind it are then built but never kept on disk nor taken from there."""
    if full in _SRC:
        return _SRC[full]
    info = None
    try:
        found = importlib.util.find_spec(full)
        path = found.origin if found is not None and found.has_location else None
    except Exception:
        found = path = None   # not to be found: there is nothing to fingerprint
    if path and path.endswith(".py"):
        is_pkg = found.submodule_search_locations is not None
        pkg = full if is_pkg else full.rpartition(".")[0]
        src = b""
        try:
            src, stamp = _read(path)
            digest = hashlib.blake2b(src, digest_size=16)
            info = (path, stamp, digest.digest(), _imports(src, digest.hexdigest(), pkg), is_pkg)
        except Exception as exc:
            print(f"bank: the imports of {path} are unknown ({exc!r}): its sounds stay off the disk cache",
                  file=sys.stderr, flush=True)
            info = (path, -1, hashlib.blake2b(src, digest_size=16).digest(), (), is_pkg)
    _SRC[full] = info
    return info


def _code(modname: str) -> tuple[str, tuple]:
    """Fingerprint of the code behind a builder module: the bytes of its file and of every file of
    its package that it imports, directly or through another module. Second value: those files with
    their time stamps. Worked out once per module and process (the code that a process runs does
    not change either). A module without a source file falls back on its ``VERSION`` number."""
    hit = _CODE.get(modname)
    if hit is not None:
        return hit
    full = modname if "." in modname else f"{_PKG}.{modname}"
    root = full.rpartition(".")[0]
    seen: dict[str, tuple] = {}
    todo = [full]
    while todo:
        name = todo.pop()
        info = None if name in seen else _scan(name)
        if info is None:
            continue
        seen[name] = info
        for dep in info[3]:
            parent, _, leaf = dep.rpartition(".")
            if dep in seen or not dep.startswith(root + "."):
                continue
            if parent == root:
                if root == _PKG and leaf in _NOT_SOUND:
                    continue
            elif not (_scan(parent) or (0, 0, 0, 0, False))[4]:
                continue          # "from .fx import plate": a function of a module, not a module
            todo.append(dep)
    if full in seen:
        h = hashlib.blake2b(digest_size=12)
        for name in sorted(seen):
            h.update(name.encode() + b"\0" + seen[name][2])
        out = (h.hexdigest(), tuple((seen[name][0], seen[name][1]) for name in sorted(seen)))
    else:
        ver = int(getattr(_module(modname), "VERSION", 0))
        if getattr(sys, "frozen", False):
            from .. import __version__
            out = (f"frozen-{__version__}-v{ver}", ())
        else:
            out = ("v" + str(ver), ())
    _CODE[modname] = out
    return out


def _named(kw: dict) -> list[str]:
    """The modules of the builders that keyword arguments name as ``"module:function"``."""
    out = []
    for k, v in kw.items():
        if type(v) is str and ":" in v:
            if v not in _NAMED:
                mod = v.partition(":")[0] if _BUILDER_NAME.match(v) else ""
                known = mod and ("." not in mod or mod.partition(".")[0] in sys.modules)
                if len(_NAMED) > 4096:
                    _NAMED.clear()
                _NAMED[v] = mod if known and _scan(mod if "." in mod else f"{_PKG}.{mod}") is not None else None
            if _NAMED[v] is not None:
                out.append((k, _NAMED[v]))
    return [mod for _, mod in sorted(out)]


def _fingerprint(mod: str, kw: dict) -> str:
    """Fingerprint of the code behind a sound: its builder's module and every builder that the
    arguments name."""
    code = _code(mod)[0]
    for other in _named(kw):
        code += "+" + _code(other)[0]
    return code


def _trusted(s: Spec) -> bool:
    """May this process use the disk cache for a sound? Only while this process sees the code that
    the key was made from (a worker forked before the key was made reads the files for itself, and
    may find others), and while the files behind it are the ones it read and are older than the
    code that this process runs. A module that is edited or installed under a running program
    would otherwise leave sounds of one version of the code under the key of another."""
    try:
        kw = s.kwargs()
        mod = s.fn.partition(":")[0]
        if s.code and _fingerprint(mod, kw) != s.code:
            return False
        for name in [mod] + _named(kw):
            for path, stamp in _code(name)[1]:
                if stamp > _LOADED_NS or _stamp(os.stat(path)) != stamp:
                    return False
    except Exception:
        return False
    return True


# ----------------------------------------------------------------------------- values

def _clean(value: Any) -> Any:
    """Normalise a builder's return value (float arrays -> contiguous float32)."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "f":
            value = np.ascontiguousarray(value, dtype=np.float32)
            if not np.all(np.isfinite(value)):
                raise ValueError("builder returned non-finite samples")
        return value
    if isinstance(value, dict):
        return {str(k): (_clean(v) if isinstance(v, np.ndarray) else v) for k, v in value.items()}
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], np.ndarray):
        return _clean(np.asarray(value))
    raise TypeError(f"builder returned {type(value).__name__}, expected an array or a dict")


def nbytes(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(nbytes(v) for v in value.values()) + 256
    return 64


def build(s: Spec) -> Any:
    """Run a spec's builder in this process (no caching)."""
    return _clean(_resolve(s.fn)(**s.kwargs()))


def _obtain(s: Spec, directory: str) -> tuple[Any, bool]:
    """The sound of a spec from the disk cache (persistent specs) or from its builder. Second value:
    whether it was built. A cached file whose samples are not all numbers is deleted and the sound
    is built again."""
    disk = bool(s.persist and directory) and _trusted(s)
    if disk:
        v = _disk_load(directory, s.key)
        if v is not None:
            try:
                return _clean(v), False
            except Exception:
                _disk_drop(directory, s.key)
    v = build(s)
    # (asked again: the builder's module may have been imported only now.)  A sound that says it stands in for
    # the one its key names (``stand_in``: a break of a recorded kit whose files could not be read, played by
    # the modelled kit) is played and not kept: the files may be whole again the next time it is asked for
    if disk and _trusted(s) and not (isinstance(v, dict) and v.get("stand_in")):
        _disk_save(directory, s.key, v)
    return v, True


_ACTIVE = None          # the Bank created in this process (its memory serves ``fetch``)
_ACTIVE_DIR = ""        # disk cache directory in use (set in the main process and in every worker)


def fetch(s: Spec) -> Any:
    """A sound for use *inside another builder* (``post`` treats finished sounds): memory of this
    process's bank first, then the disk cache for persistent specs, else build it here."""
    b = _ACTIVE
    if b is not None and b._pid == os.getpid():
        with b._mem_lock:
            v = b.mem.get(s.key)
        if v is not None:
            return v
    return _obtain(s, _ACTIVE_DIR)[0]


# ----------------------------------------------------------------------------- disk cache

def cache_dir() -> str:
    base = os.environ.get("JUNGLEKIT_BANK_DIR")
    if base:
        return base
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    else:
        root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "junglekit", "bank")


def _disk_load(directory: str, key: str) -> Any:
    path = os.path.join(directory, key)
    try:
        if os.path.exists(path + ".npy"):
            v = np.load(path + ".npy", allow_pickle=False)
            _touch(path + ".npy")
            return v
        if os.path.exists(path + ".npz"):
            out: dict = {}
            with np.load(path + ".npz", allow_pickle=False) as z:
                for name in z.files:
                    if name == "__meta__":
                        out.update(json.loads(str(z[name][()])))
                    else:
                        out[name] = z[name]
            _touch(path + ".npz")
            return out
    except Exception:
        _disk_drop(directory, key)        # truncated or foreign file: away with it, the sound is built again
    return None


def _disk_drop(directory: str, key: str) -> None:
    for ext in (".npy", ".npz"):
        try:
            os.unlink(os.path.join(directory, key + ext))
        except OSError:
            pass


def _touch(path: str) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


def _disk_save(directory: str, key: str, value: Any) -> None:
    tmp = os.path.join(directory, f".{key}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        os.makedirs(directory, exist_ok=True)
        if isinstance(value, np.ndarray):
            final = os.path.join(directory, key + ".npy")
            with open(tmp, "wb") as f:
                np.save(f, value, allow_pickle=False)
        else:
            final = os.path.join(directory, key + ".npz")
            arrays = {k: v for k, v in value.items() if isinstance(v, np.ndarray)}
            meta = {k: v for k, v in value.items() if not isinstance(v, np.ndarray)}
            arrays["__meta__"] = np.array(json.dumps(meta, default=_jsonable))
            with open(tmp, "wb") as f:
                np.savez(f, **arrays)
        os.replace(tmp, final)
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass


def prune(directory: str | None = None, limit_mb: float = 1024.0, keep_s: float = 0.0) -> int:
    """Delete least-recently-used cache files until the directory fits ``limit_mb``, and temporary
    files left behind ten minutes ago or earlier. Files written or read in the last ``keep_s``
    seconds stay whatever the size: another program may be using them. Returns bytes freed."""
    directory = directory or cache_dir()
    try:
        entries = [(e.stat().st_mtime, e.stat().st_size, e.path) for e in os.scandir(directory)
                   if e.is_file() and (e.name.endswith(".npy") or e.name.endswith(".npz") or e.name.endswith(".tmp"))]
    except OSError:
        return 0
    total = sum(e[1] for e in entries)
    freed = 0
    now = time.time()
    for mtime, size, path in sorted(entries):
        if now - mtime < keep_s:
            break                           # this one and every later one are in use
        stale_tmp = path.endswith(".tmp") and now - mtime > 600.0
        if total <= limit_mb * 1e6 and not stale_tmp:
            continue
        try:
            os.unlink(path)
            total -= size
            freed += size
        except OSError:
            pass
    return freed


# ----------------------------------------------------------------------------- workers

# A bank and its workers talk over one socket pair per worker: pickled messages, each behind its
# length in eight bytes. A job is (fn, args, key, persist, code), or None to end the worker; code
# is the fingerprint of the code that the key was made from. The worker answers twice: (key, None,
# None, False, False) as soon as it starts on the job, and then the reply, (key, True, value, was
# it built, last) or (key, False, what went wrong, False, last), where last says that the worker
# ends after this reply and wants a fresh one in its place. The bank reads all of this piece by
# piece without ever blocking, so that a worker which is stopped or dies in the middle of a reply
# holds nobody up. The first answer tells it whose doing a death was: a worker that goes before it
# has started on a sound was not killed by that sound.

_MORE = object()        # a reply is on its way
_GONE = object()        # the worker has closed its end
_GIVE_UP = 6            # workers lost in a row, beyond one loss of the whole pool, before the bank stops replacing them
_FORMER: list = []      # text streams that a worker inherited (see _own_stdio)


def _frame(obj: Any) -> bytes:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    return len(data).to_bytes(8, "big") + data


def _post(sock, frame: bytes, patience: float = 2.0) -> bool:
    """Send a job without blocking for long. An idle worker takes its job at once; a worker that
    has not taken it after ``patience`` seconds is not worth waiting for (False)."""
    view = memoryview(frame)
    end = time.monotonic() + patience
    try:
        while True:
            try:
                view = view[sock.send(view, socket.MSG_DONTWAIT):]
            except (BlockingIOError, InterruptedError):
                pass
            if not view:
                return True
            left = end - time.monotonic()
            if left <= 0.0 or not select.select([], [sock], [], left)[1]:
                return False
    except (OSError, ValueError):
        return False


def _recv_all(sock, n: int) -> bytearray:
    """Exactly ``n`` bytes from a blocking socket; EOFError when the other side is gone."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise EOFError
        got += k
    return buf


def _close_fds(keep: set) -> None:
    """Let go of what a freshly forked worker has inherited and does not use: the parent's pipes (a
    player must see the end of its input when the engine closes it, and the app must see the end of
    the audio process), files and the sockets of the other workers.

    Each of these descriptors is pointed at /dev/null rather than closed. Objects that came along
    with the fork still own the numbers and close them when they go; a number that was free by then
    could have become one of the worker's own files in the meantime."""
    try:
        fds = [int(name) for name in os.listdir("/proc/self/fd")]
    except (OSError, ValueError):
        try:
            top = int(os.sysconf("SC_OPEN_MAX"))
        except (OSError, ValueError):
            top = 1024
        fds = list(range(3, max(3, min(top, 4096))))
    try:
        null = os.open(os.devnull, os.O_RDWR)
    except OSError:
        null = -1
    for fd in fds:
        if fd <= 2 or fd in keep or fd == null:
            continue
        try:
            os.fstat(fd)                            # is it open at all? (the listing saw itself, too)
            if null >= 0:
                os.dup2(null, fd, inheritable=False)
            else:
                os.close(fd)
        except OSError:
            pass
    if null >= 0:
        os.close(null)


def _own_stdio() -> None:
    """Give a freshly forked worker text streams of its own on descriptors 1 and 2. Another thread
    of the parent may have held the lock of ``sys.stdout`` or ``sys.stderr`` at the moment of the
    fork; nobody would ever release it in the worker, and its first warning would hang it. The
    inherited streams are kept as they are: closing one would flush it, which takes the same lock."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        old = getattr(sys, name, None)
        _FORMER.append(old)
        try:
            new = open(fd, "w", buffering=1, closefd=False, encoding=getattr(old, "encoding", None) or "utf-8",
                       errors=getattr(old, "errors", None) or "backslashreplace")
        except (OSError, ValueError):
            continue
        setattr(sys, name, new)


def _trimmer():
    """glibc's malloc_trim, which hands the free memory of the heap back to the system; None where the
    C library has no such function."""
    try:
        import ctypes
        trim = ctypes.CDLL(None).malloc_trim
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        return trim
    except Exception:
        return None


def _own_mb() -> float:
    """Memory that this process holds on its own (not shared with its parent or the other workers), in
    MB; 0.0 where the system does not say."""
    try:
        with open("/proc/self/smaps_rollup", "rb") as f:
            return sum(int(line.split()[1]) for line in f
                       if line.startswith((b"Private_Clean:", b"Private_Dirty:"))) / 1024.0
    except (OSError, ValueError, IndexError):
        return 0.0


def _worker_main(sock, directory: str, ppid: int) -> None:
    global _ACTIVE_DIR
    _ACTIVE_DIR = directory
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        os.nice(4)
    except OSError:
        pass
    # A build leaves its scratch arrays to malloc, which keeps the freed memory for later; over a long
    # set that adds up in every worker. It is handed back after each job (and at the start, for what
    # this process has let go of from its parent), and a worker that holds much all the same, or has
    # built many sounds, makes way for a fresh one.
    trim = _trimmer()
    if trim is not None:
        trim(0)
    jobs, last = 0, False
    began = [(0.0, 0.0)]      # start of the build that runs, and the standstill counted until then
    still = [0.0]             # seconds this process has stood still so far

    def watch() -> None:
        # The parent may die while a build runs, and a build may hang: neither leaves a process
        # spinning. Time during which the whole process stood still (it was stopped, or the machine
        # did not run it) is not the builder's: the sleep below then returns late without the
        # process having used the time, and that much is taken off.
        wall, cpu = time.monotonic(), time.process_time()
        while True:
            time.sleep(1.0)
            now, used = time.monotonic(), time.process_time()
            if now - wall > 2.0:
                still[0] += max(0.0, min(now - wall - 1.0, (now - wall) - (used - cpu)))
            wall, cpu = now, used
            t0, s0 = began[0]
            if os.getppid() != ppid or (t0 > 0.0 and (now - t0) - (still[0] - s0) > BUILD_LIMIT_S):
                os._exit(1)

    threading.Thread(target=watch, daemon=True).start()
    while True:
        try:
            if not select.select([sock], [], [], 1.0)[0]:
                if os.getppid() != ppid:
                    return
                continue
            job = pickle.loads(_recv_all(sock, int.from_bytes(_recv_all(sock, 8), "big")))
        except Exception:
            return
        if job is None:
            return
        fn, args, key, persist, code = job
        try:
            sock.sendall(_frame((key, None, None, False, False)))      # the job is here and begun
        except OSError:
            return
        began[0] = (time.monotonic(), still[0])
        try:
            value, built = _obtain(Spec(fn, args, key, persist, code), directory)
            data = pickle.dumps((key, True, value, built, last), protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            text = f"{fn} {args[:200]}\n{traceback.format_exc()}"
            data = pickle.dumps((key, False, text, False, last), protocol=pickle.HIGHEST_PROTOCOL)
        value = None
        began[0] = (0.0, 0.0)
        try:
            sock.sendall(len(data).to_bytes(8, "big"))
            sock.sendall(data)
        except OSError:
            return
        if last:
            return
        del data
        jobs += 1
        if trim is not None:
            trim(0)
        last = jobs >= WORKER_JOBS or _own_mb() > WORKER_MB


class _Worker:
    """A worker process as the bank sees it."""
    __slots__ = ("pid", "sock", "job", "since", "began", "stopped", "head", "body", "got")

    def __init__(self, pid: int, sock) -> None:
        self.pid = pid
        self.sock = sock
        self.job: Spec | None = None      # the sound it is building
        self.since = 0.0                  # when that job went out
        self.began = False                # the worker has said that it started on the job
        self.stopped = 0.0                # when the process was found stopped (0.0: it runs)
        self.head = bytearray()           # the reply so far: its length ...
        self.body: bytearray | None = None    # ... and its bytes
        self.got = 0

    def __getitem__(self, i: int):
        """The worker as the triple that tools index: (pid, socket, key of the job or None)."""
        return (self.pid, self.sock, self.job.key if self.job is not None else None)[i]


class Bank:
    """Memory + disk cache of rendered sounds with optional background workers (see module doc)."""

    def __init__(self, workers: int = 0, directory: str | None = None, mem_limit_mb: float = 900.0,
                 disk_limit_mb: float = 1024.0, log=None, _threads: bool | None = None):
        self.directory = directory or cache_dir()
        self.n_workers = max(0, int(workers))
        self.mem_limit = int(mem_limit_mb * 1e6)
        self.disk_limit_mb = float(disk_limit_mb)
        self.mem: OrderedDict[str, Any] = OrderedDict()
        self.mem_bytes = 0
        self._mem_lock = threading.RLock()
        self._use_threads = (not hasattr(os, "fork")) if _threads is None else bool(_threads)
        self._t_lock = threading.Lock()
        self._t_cv = threading.Condition(self._t_lock)
        self._t_done: deque[tuple[str, bool, Any, bool]] = deque()
        self._t_threads: list[threading.Thread] = []
        self._t_stop = False
        self.failed: dict[str, str] = {}
        self.errors: list[str] = []
        self.built = 0                       # sounds built (not counting cache hits)
        self.build_seconds = 0.0             # time spent building inline
        self.deadline: float | None = None   # live: ``get`` waits no longer than this (time.monotonic())
        self.waited = 0.0                    # time ``get`` has spent waiting for workers under a deadline
        self.lost = 0                        # workers that died or had to be replaced
        self.retired = 0                     # workers that made way for fresh ones after building their share
        self.in_worker = None                # called in a freshly forked worker: the owner lets go of what
        #                                      the worker has inherited from it and will never use
        self._log = log
        self._workers: list[_Worker] = []
        self._queue: deque[Spec] = deque()   # sounds for the bars that play next, most urgent first
        self._later: deque[Spec] = deque()   # sounds for the bars after those
        self._low: set[str] = set()          # keys of the sounds in ``_later``
        self._pending: dict[str, Spec] = {}  # queued or running in a worker
        self._running: dict[str, _Worker] = {}
        self._deaths: dict[str, int] = {}    # workers that a sound has cost so far
        self._zombies: list[int] = []        # killed workers that are still to be reaped
        self._bad = 0                        # workers lost in a row, with no finished job in between
        self._size = 0                       # workers of the pool as ``start`` forked it
        self._lost_at = 0.0
        self._spawn_at = 0.0                 # no replacement is forked before this time
        self._fresh = 0                      # retired workers whose successors are still to be forked
        self._watched = 0.0                  # last look at the worker processes: time, and CPU time used by then
        self._cpu = 0.0
        self._started = False                # ``start`` has forked workers
        self._pruned = False                 # ``start`` has pruned the disk cache
        self._closed = False
        self._pid = os.getpid()
        global _ACTIVE, _ACTIVE_DIR
        _ACTIVE, _ACTIVE_DIR = self, self.directory

    def _say(self, text: str) -> None:
        if self._log is not None:
            self._log(text)
        else:
            print(text, file=sys.stderr, flush=True)

    # -- lifecycle
    def start(self) -> "Bank":
        """Prune the disk cache and fork the worker processes (call before starting threads). Safe to
        call twice. A program that ends without ``close()`` does not prune; the next one does."""
        if not self._pruned:
            self._pruned = True
            self._prune()
        if self._use_threads:
            if self._t_threads or self.n_workers <= 0:
                return self
            self._closed = False
            self._t_stop = False
            count = max(1, min(4, self.n_workers))
            for i in range(count):
                th = threading.Thread(target=self._thread_worker, name=f"junglekit-bank-{i}", daemon=True)
                th.start()
                self._t_threads.append(th)
            self.n_workers = self._size = len(self._t_threads)
            self._started = bool(self._t_threads)
            return self
        if self._workers or self.n_workers <= 0:
            return self
        self._closed = False
        for _ in range(self.n_workers):
            if not self._spawn():
                break
        self.n_workers = self._size = len(self._workers)
        self._started = bool(self._workers)
        self._watched, self._cpu = time.monotonic(), time.process_time()
        return self

    def _thread_worker(self) -> None:
        while True:
            with self._t_cv:
                while not self._t_stop and not (self._queue or self._later):
                    self._t_cv.wait(0.2)
                if self._t_stop:
                    return
                s = self._next()
                if s is None:
                    continue
                self._running[s.key] = True  # type: ignore[assignment]
            try:
                value, built = _obtain(s, self.directory)
                ok, payload = True, value
            except Exception:
                ok, built, payload = False, False, f"{s.fn} {s.args[:200]}\n{traceback.format_exc()}"
            with self._t_cv:
                self._running.pop(s.key, None)
                self._t_done.append((s.key, ok, payload, built))
                self._t_cv.notify_all()

    def _prune(self) -> None:
        try:
            prune(self.directory, self.disk_limit_mb, PRUNE_KEEP_S)
        except Exception:
            pass

    def _spawn(self) -> bool:
        """Fork one worker; False when the system does not let us.

        Plain ``os.fork`` rather than ``multiprocessing.Process``: the live engine is itself a
        daemonic child process, which may not start ``Process`` children of its own.
        """
        try:
            mine, theirs = socket.socketpair()
        except OSError:
            return False
        ppid = os.getpid()
        try:
            with warnings.catch_warnings():
                # a replacement is forked while the engine's threads run; the new process uses
                # nothing that another thread may have held at that moment
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
        except OSError:
            mine.close()
            theirs.close()
            return False
        if pid == 0:
            code = 0
            try:
                _own_stdio()
                self.mem.clear()                     # the parent's sounds are not this process's to keep alive
                if self.in_worker is not None:
                    try:
                        self.in_worker()
                    except Exception:
                        pass
                mine.close()
                for w in self._workers:              # ends that belong to the parent
                    try:
                        w.sock.close()
                    except Exception:
                        pass
                keep = {theirs.fileno()}
                for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
                    try:
                        keep.add(stream.fileno())
                    except Exception:
                        pass
                _close_fds(keep)
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                _worker_main(theirs, self.directory, ppid)
            except BaseException:
                code = 1
            finally:
                os._exit(code)
        theirs.close()
        self._workers.append(_Worker(pid, mine))
        return True

    def close(self) -> None:
        self._closed = True
        if self._use_threads:
            with self._t_cv:
                self._t_stop = True
                self._t_cv.notify_all()
            threads, self._t_threads = self._t_threads, []
            deadline = time.monotonic() + 0.5
            for th in threads:
                left = max(0.0, deadline - time.monotonic())
                th.join(timeout=left)
            with self._t_cv:
                self._t_done.clear()
                self._forget_requests()
            self._prune()
            return
        workers, self._workers = self._workers, []
        bye = _frame(None)
        for w in workers:
            try:
                w.sock.send(bye, socket.MSG_DONTWAIT)
            except OSError:
                pass
        deadline = time.monotonic() + 0.4
        for w in workers:
            done = False
            while not done:
                try:
                    done = os.waitpid(w.pid, os.WNOHANG)[0] != 0
                except OSError:
                    done = True
                if done or time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            if not done:
                try:
                    os.kill(w.pid, signal.SIGKILL)
                    os.waitpid(w.pid, 0)
                except OSError:
                    pass
            try:
                w.sock.close()
            except Exception:
                pass
        for pid in self._zombies:                   # killed a moment ago at the latest: they are gone at once
            while True:
                try:
                    if os.waitpid(pid, os.WNOHANG)[0] != 0:
                        break
                except OSError:
                    break
                if time.monotonic() > deadline:
                    break
                time.sleep(0.005)
        self._zombies.clear()
        self._forget_requests()
        self._prune()

    def pids(self) -> list[int]:
        """Process ids of the workers that are there now."""
        return [w.pid for w in self._workers]

    def _staffed(self) -> bool:
        """Are there workers to build sounds (or replacements for them on their way)?"""
        if self._use_threads:
            return self._started and not self._closed and bool(self._t_threads)
        return self._started and not self._closed and (bool(self._workers) or self.n_workers > 0)

    # -- cache
    def _store(self, key: str, value: Any) -> None:
        with self._mem_lock:
            if key in self.mem:
                self.mem.move_to_end(key)
                return
            self.mem[key] = value
            self.mem_bytes += nbytes(value)
            self._evict()

    def _evict(self) -> None:
        with self._mem_lock:
            while self.mem_bytes > self.mem_limit and len(self.mem) > 1:
                _, old = self.mem.popitem(last=False)
                self.mem_bytes -= nbytes(old)

    def limit_memory(self, megabytes: float) -> None:
        """Set the budget of the memory cache; the sounds unused for longest go first."""
        with self._mem_lock:
            self.mem_limit = int(megabytes * 1e6)
            self._evict()

    def _hit(self, key: str) -> Any:
        with self._mem_lock:
            v = self.mem.get(key)
            if v is not None:
                self.mem.move_to_end(key)
            return v

    def _fail(self, key: str, text: str) -> None:
        self.failed[key] = text
        self.errors.append(text)
        self._say(f"bank: build failed: {text}")

    def put(self, s: Spec, value: Any) -> None:
        """Insert a ready-made value for a spec (tests, user samples)."""
        self._store(s.key, _clean(value))

    def have(self, s: Spec) -> bool:
        """True if the sound is in memory (or known to have failed) right now."""
        self.pump()
        return s.key in self.mem or s.key in self.failed

    def ready(self, s: Spec) -> bool:
        """True only if the sound is in memory right now (a sound that failed never is)."""
        self.pump()
        return s.key in self.mem

    # -- background building
    def request(self, specs: Iterable[Spec], front: bool = False, soon: bool = False) -> None:
        """Queue sounds for the workers. No-op for cached, failed or already queued sounds, and
        when there are no workers (those are built on demand by ``get``). A sound in memory that
        is asked for again counts as used: the bars to come need it, so it is not the next one
        that the memory budget throws out.

        There are two levels. Sounds asked for with ``soon`` (the bars that play next) are built
        before all others, in the order of asking; asking again with ``soon`` moves a sound up
        from the lower level. ``front`` puts sounds before everything else: a bar is waiting.
        """
        staffed = self._staffed()
        if self._use_threads:
            with self._t_cv:
                first = []
                for s in specs:
                    key = s.key
                    with self._mem_lock:
                        in_mem = key in self.mem
                        if in_mem:
                            self.mem.move_to_end(key)
                    if in_mem:
                        continue
                    if not staffed or key in self.failed or key in self._running:
                        continue
                    mine = self._pending.get(key)
                    if mine is None:
                        mine = self._pending[key] = s
                        if not (front or soon):
                            self._later.append(mine)
                            self._low.add(key)
                            continue
                    elif key in self._low:
                        if not (front or soon):
                            continue
                        self._low.discard(key)
                        self._drop(self._later, mine)
                    elif front:
                        self._drop(self._queue, mine)
                    else:
                        continue
                    first.append(mine)
                if not staffed:
                    return
                if front:
                    self._queue.extendleft(reversed(first))
                else:
                    self._queue.extend(first)
                if self._queue or self._later:
                    self._t_cv.notify_all()
            self.pump()
            return
        first = []
        for s in specs:
            key = s.key
            if key in self.mem:
                self.mem.move_to_end(key)
                continue
            if not staffed or key in self.failed or key in self._running:
                continue
            mine = self._pending.get(key)
            if mine is None:
                mine = self._pending[key] = s
                if not (front or soon):
                    self._later.append(mine)
                    self._low.add(key)
                    continue
            elif key in self._low:
                if not (front or soon):
                    continue
                self._low.discard(key)
                self._drop(self._later, mine)
            elif front:
                self._drop(self._queue, mine)
            else:
                continue
            first.append(mine)
        if not staffed:
            return
        if front:
            self._queue.extendleft(reversed(first))
        else:
            self._queue.extend(first)
        self.pump()

    def cancel(self, specs: Iterable[Spec]) -> None:
        """Take back requests that no worker has started on. Sounds that are ready, being built or
        were never asked for are left alone."""
        if self._use_threads:
            with self._t_lock:
                for s in specs:
                    if s.key in self._pending and s.key not in self._running:
                        self._unqueue(s.key)
            return
        for s in specs:
            if s.key in self._pending and s.key not in self._running:
                self._unqueue(s.key)

    @staticmethod
    def _drop(queue: deque, s: Spec) -> None:
        try:
            queue.remove(s)
        except ValueError:
            pass

    def _unqueue(self, key: str) -> None:
        """Forget a request that is waiting in line."""
        mine = self._pending.pop(key, None)
        if mine is None or key in self._running:
            return
        if key in self._low:
            self._low.discard(key)
            self._drop(self._later, mine)
        else:
            self._drop(self._queue, mine)

    def _forget_requests(self) -> None:
        self._queue.clear()
        self._later.clear()
        self._low.clear()
        self._pending.clear()
        self._running.clear()

    def _next(self) -> Spec | None:
        """The most urgent sound that still has to be built."""
        while self._queue or self._later:
            if self._queue:
                s = self._queue.popleft()
            else:
                s = self._later.popleft()
                self._low.discard(s.key)
            if s.key in self.mem or s.key in self.failed:
                self._pending.pop(s.key, None)
            elif s.key in self._pending:
                return s
        return None

    def pump(self, timeout: float = 0.0) -> None:
        """Collect finished renders, hand queued jobs to idle workers and look after the workers.
        Waits up to ``timeout`` seconds for a render while any is expected."""
        if self._use_threads:
            if not self._staffed():
                return
            done: list[tuple[str, bool, Any, bool]] = []
            with self._t_cv:
                if not self._t_done and timeout > 0.0 and self._pending:
                    self._t_cv.wait(timeout)
                while self._t_done:
                    done.append(self._t_done.popleft())
                for key, _, _, _ in done:
                    self._pending.pop(key, None)
            for key, ok, value, built in done:
                if ok:
                    self.built += 1 if built else 0
                    self._store(key, value)
                else:
                    self._fail(key, value)
            return
        if not self._staffed():
            if self._zombies:
                self._reap()                # workers that were given up
            return
        now = time.monotonic()
        self._refill(now)
        self._hand_out(now)
        if self._workers:
            for w in self._readable(timeout if self._pending else 0.0):
                self._collect(w)
        elif timeout > 0.0 and self._pending:
            time.sleep(min(timeout, 0.05))
        now = time.monotonic()
        if now - self._watched >= 0.5:
            self._watch(now)
        self._refill(now)
        self._hand_out(now)

    def _readable(self, timeout: float) -> list:
        """The workers whose sockets have something to read: (a piece of) a reply, or the end of a
        worker that died."""
        by_fd = {w.sock.fileno(): w for w in self._workers}
        try:
            if hasattr(select, "poll"):
                poll = select.poll()
                for fd in by_fd:
                    poll.register(fd, select.POLLIN)
                hits = [fd for fd, _ in poll.poll(max(0.0, timeout) * 1000.0)]
            else:
                hits = select.select(list(by_fd), [], [], max(0.0, timeout))[0]
        except (OSError, ValueError):
            return []
        return [by_fd[fd] for fd in hits if fd in by_fd]

    def _take(self, w: _Worker) -> Any:
        """Read what a worker has sent so far, without blocking: its reply when that is complete,
        ``_MORE`` while it is on its way, ``_GONE`` when the worker has closed its end."""
        try:
            while True:
                if w.body is None:
                    piece = w.sock.recv(8 - len(w.head), socket.MSG_DONTWAIT)
                    if not piece:
                        return _GONE
                    w.head += piece
                    if len(w.head) < 8:
                        continue
                    size = int.from_bytes(w.head, "big")
                    if size > 1 << 34:
                        return _GONE
                    w.body, w.got = bytearray(size), 0
                if w.got < len(w.body):
                    n = w.sock.recv_into(memoryview(w.body)[w.got:], len(w.body) - w.got, socket.MSG_DONTWAIT)
                    if n == 0:
                        return _GONE
                    w.got += n
                    if w.got < len(w.body):
                        continue
                body, w.body, w.head = w.body, None, bytearray()
                return pickle.loads(body)
        except (BlockingIOError, InterruptedError):
            return _MORE
        except Exception:
            return _GONE          # the socket broke, or what came is not a reply

    def _collect(self, w: _Worker) -> None:
        while True:
            msg = self._take(w)
            if msg is _MORE:
                return
            job = w.job
            if msg is _GONE or job is None or type(msg) is not tuple or len(msg) != 5 or msg[0] != job.key:
                self._lose(w, "died" if msg is _GONE else "answered out of turn")
                return
            key, ok, value, built, last = msg
            if ok is not None:
                break
            w.began = True                  # it has started on the job; the sound itself comes later
        w.job = None
        self._running.pop(key, None)
        self._pending.pop(key, None)
        self._deaths.pop(key, None)
        self._bad = 0
        if ok:
            self.built += 1 if built else 0
            self._store(key, value)
        else:
            self._fail(key, value)
        if last:
            self._retire(w)

    def _retire(self, w: _Worker) -> None:
        """Let a worker go that ends after its reply (it has built its share), and have a fresh one
        forked in its place. Unlike a loss this is no news, and it does not count against the pool."""
        if w not in self._workers:
            return
        self._workers.remove(w)
        try:
            w.sock.close()
        except Exception:
            pass
        self._zombies.append(w.pid)                 # gone in a moment: reaped without waiting
        self._fresh += 1
        self.retired += 1

    def _hand_out(self, now: float) -> None:
        if not (self._queue or self._later):
            return
        for w in list(self._workers):
            if w.job is not None or w.stopped:
                continue
            s = self._next()
            if s is None:
                return
            if _post(w.sock, _frame((s.fn, s.args, s.key, s.persist, s.code))):
                w.job, w.since, w.began = s, now, False
                self._running[s.key] = w
            else:
                self._queue.appendleft(s)
                try:                                # most of the time it is dead and nobody has looked yet
                    dead = os.waitpid(w.pid, os.WNOHANG)[0] == w.pid
                except OSError:
                    dead = True
                self._lose(w, "died" if dead else "does not take a job", reaped=dead)

    def _watch(self, now: float) -> None:
        """Look at the worker processes (about twice a second): reap what has died, and replace
        workers that were stopped for too long or do not come back from a job."""
        cpu = time.process_time()
        still = (now - self._watched) - (cpu - self._cpu) - 1.0 if self._watched > 0.0 else 0.0
        self._watched, self._cpu = now, cpu
        if still > 0.0:
            # this process stood still itself (it was stopped, or the machine did not run it): the
            # clocks of its workers' jobs did not run on in that time
            for w in self._workers:
                w.since += still
                if w.stopped:
                    w.stopped += still
        self._reap()
        flags = os.WNOHANG | getattr(os, "WUNTRACED", 0) | getattr(os, "WCONTINUED", 0)
        for w in list(self._workers):
            try:
                pid, status = os.waitpid(w.pid, flags)
            except OSError:
                self._lose(w, "died", reaped=True)
                continue
            if pid == w.pid:
                if os.WIFSTOPPED(status):
                    w.stopped = w.stopped or now
                elif hasattr(os, "WIFCONTINUED") and os.WIFCONTINUED(status):
                    w.stopped = 0.0
                else:
                    self._lose(w, "died", reaped=True)
                    continue
            if w.stopped:
                if now - w.stopped > STOP_LIMIT_S:
                    self._lose(w, "was stopped", blame=False)
            elif w.job is not None and now - w.since > BUILD_LIMIT_S + 10.0:
                self._lose(w, "did not come back from a job")

    def _reap(self) -> None:
        """Wait for the killed workers that are gone by now, without blocking."""
        for pid in list(self._zombies):
            try:
                if os.waitpid(pid, os.WNOHANG)[0] == 0:
                    continue
            except OSError:
                pass
            self._zombies.remove(pid)

    def _lose(self, w: _Worker, why: str, reaped: bool = False, blame: bool = True) -> None:
        """Take a worker off the books and kill it if it is still there. Its job goes back to the
        front of the queue for another worker, unless the sound has now cost two of them: that one
        is given up. The loss is not held against the sound when the worker had not started on it
        yet, nor with ``blame=False`` (somebody stopped the worker from outside): the sound had
        nothing to do with it then. A replacement is forked by ``_refill``."""
        if w not in self._workers:
            return
        self._workers.remove(w)
        try:
            w.sock.close()
        except Exception:
            pass
        if not reaped:
            try:
                os.kill(w.pid, signal.SIGKILL)
            except OSError:
                pass
            self._zombies.append(w.pid)
        self.lost += 1
        job, w.job = w.job, None
        if job is None:
            self._say(f"bank: worker {w.pid} {why}")
        else:
            self._running.pop(job.key, None)
            n = self._deaths[job.key] = self._deaths.get(job.key, 0) + (1 if blame and w.began else 0)
            if n >= 2:
                self._pending.pop(job.key, None)
                self._deaths.pop(job.key, None)
                self._fail(job.key, f"{job.fn} {job.args[:200]}\nbank worker {why} (the second one with this sound)")
            else:
                self._low.discard(job.key)
                self._queue.appendleft(job)
                doing = "while building" if w.began else "before it started on"
                self._say(f"bank: worker {w.pid} {why} {doing} {job!r}: another worker takes it over")
        self._after_loss(time.monotonic())

    def _after_loss(self, now: float) -> None:
        """Decide when the next replacement may be forked: at once after a single loss, with growing
        pauses when losses follow each other, and not at all after too many in a row. The loss of
        the whole pool at once (the system ran short of memory, or was suspended) is allowed for:
        only the losses beyond as many as the pool had workers count."""
        if now - self._lost_at > 60.0:
            self._bad = 0
        self._lost_at = now
        self._bad += 1
        extra = self._bad - self._size
        if extra < _GIVE_UP:
            self._spawn_at = now + (0.0 if extra <= 1 else min(30.0, 0.25 * 2.0 ** (extra - 2)))
            return
        self._bad = 0
        self.n_workers = len(self._workers)
        if self._workers:
            self._say(f"bank: workers keep dying: carrying on with {self.n_workers}")
        else:
            self._say("bank: workers keep dying: sounds are built on demand from now on")
            self._forget_requests()
            self._reap()                    # the rest are reaped by ``pump``

    def _refill(self, now: float) -> None:
        """Fork replacements for lost workers, and fresh ones for retired workers at once."""
        while len(self._workers) < self.n_workers and (now >= self._spawn_at or self._fresh) and not self._closed:
            if self._spawn():
                if self._fresh:
                    self._fresh -= 1
                else:
                    self._say(f"bank: worker {self._workers[-1].pid} started as a replacement")
            else:
                self._fresh = 0
                self._after_loss(now)
                break

    def pending(self) -> int:
        self.pump()
        return len(self._pending)

    def wait_all(self, progress=None) -> None:
        """Block until every requested sound is built (used before offline renders)."""
        todo = list(self._pending.values())
        total = max(1, len(todo))
        while self._pending and self._staffed():
            self.pump(0.05)
            if progress is not None:
                progress(1.0 - len(self._pending) / total)
        for s in todo:                              # workers gone: build the rest here
            if s.key not in self.mem and s.key not in self.failed:
                self.get(s)

    # -- access
    def get(self, s: Spec, wait: bool = True) -> Any:
        """The sound for a spec, or ``None`` if its builder failed or if the sound is not ready.

        With ``wait=False`` this never waits: a sound that is not there is queued for the workers.
        With ``wait=True`` and no ``deadline`` (offline) it returns the sound however long that
        takes, building it here when no worker has it. With a ``deadline`` (live) it waits for the
        workers until then at most; a sound that is still missing moves to the front of the queue
        and ``None`` is returned. Only a bank without any workers builds here in that case.
        """
        key = s.key
        v = self._hit(key)
        if v is not None:
            return v
        if key in self.failed:
            return None
        if self._staffed():
            if not wait:
                if key in self._pending:
                    self.pump()
                else:
                    self.request([s])
                return self._hit(key)
            if self.deadline is not None:
                self.request([s], front=True)
                t0 = time.monotonic()
                while key in self._pending and self._staffed():
                    limit = self.deadline
                    left = 0.0 if limit is None else limit - time.monotonic()
                    if left <= 0.0:
                        break
                    self.pump(min(0.02, left))
                self.waited += time.monotonic() - t0
                if key in self.mem or key in self.failed or key in self._pending or self._staffed():
                    return self._hit(key)
            elif key in self._pending:
                self.request([s], front=True)           # first in line; an idle worker takes it at once
                while key in self._running and self._staffed():
                    self.pump(0.02)
                if key in self.mem or key in self.failed:
                    return self._hit(key)
        elif self._closed and self.deadline is not None:
            return None                                 # the engine is shutting down
        # no worker has it (offline: every worker is busy with something else): do it here
        if self._use_threads:
            with self._t_lock:
                self._unqueue(key)
        else:
            self._unqueue(key)
        t0 = time.perf_counter()
        try:
            v, built = _obtain(s, self.directory)
            self.built += 1 if built else 0
        except Exception:
            self._fail(key, f"{s.fn} {s.args[:200]}\n{traceback.format_exc()}")
            return None
        finally:
            self.build_seconds += time.perf_counter() - t0
        self._store(key, v)
        return v
