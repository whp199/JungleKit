# SPDX-License-Identifier: AGPL-3.0-or-later
"""Native Windows audio output via winmm.dll (waveOut) using ctypes.

Plays raw 48 kHz stereo signed 16-bit PCM directly through the Windows audio
mixer with zero external DLLs or executables required. Mirrors ``aaudio.py``.
"""

from __future__ import annotations

import ctypes
import sys
import time

from .core import BLOCK, SR

WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
CALLBACK_NULL = 0x00000000
MMSYSERR_NOERROR = 0

WHDR_DONE = 0x00000001
WHDR_PREPARED = 0x00000002

# Ring depth: 6 x 1024 frames (~21.3 ms each) = ~128 ms of smooth audio lead.
NUM_BUFFERS = 6


class WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wFormatTag", ctypes.c_uint16),
        ("nChannels", ctypes.c_uint16),
        ("nSamplesPerSec", ctypes.c_uint32),
        ("nAvgBytesPerSec", ctypes.c_uint32),
        ("nBlockAlign", ctypes.c_uint16),
        ("wBitsPerSample", ctypes.c_uint16),
        ("cbSize", ctypes.c_uint16),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", ctypes.c_uint32),
        ("dwBytesRecorded", ctypes.c_uint32),
        ("dwUser", ctypes.c_void_p),
        ("dwFlags", ctypes.c_uint32),
        ("dwLoops", ctypes.c_uint32),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_void_p),
    ]


def is_windows() -> bool:
    """True when running on native Windows."""
    return sys.platform == "win32"


def _log(msg: str) -> None:
    try:
        sys.stderr.write(msg + "\n")
        sys.stderr.flush()
    except OSError:
        pass


def _err_text(lib, rc: int) -> str:
    fn = getattr(lib, "waveOutGetErrorTextW", None)
    if fn is not None:
        try:
            buf = ctypes.create_unicode_buffer(256)
            if int(fn(rc, buf, 256)) == MMSYSERR_NOERROR and buf.value:
                return f"{buf.value} ({rc})"
        except Exception:
            pass
    return str(rc)


def _bind(lib) -> None:
    c_void_p = ctypes.c_void_p
    c_uint = ctypes.c_uint
    lib.waveOutOpen.argtypes = [
        ctypes.POINTER(c_void_p),
        c_uint,
        ctypes.POINTER(WAVEFORMATEX),
        c_void_p,
        c_void_p,
        ctypes.c_uint32,
    ]
    lib.waveOutOpen.restype = c_uint
    lib.waveOutPrepareHeader.argtypes = [c_void_p, ctypes.POINTER(WAVEHDR), c_uint]
    lib.waveOutPrepareHeader.restype = c_uint
    lib.waveOutWrite.argtypes = [c_void_p, ctypes.POINTER(WAVEHDR), c_uint]
    lib.waveOutWrite.restype = c_uint
    lib.waveOutUnprepareHeader.argtypes = [c_void_p, ctypes.POINTER(WAVEHDR), c_uint]
    lib.waveOutUnprepareHeader.restype = c_uint
    lib.waveOutReset.argtypes = [c_void_p]
    lib.waveOutReset.restype = c_uint
    lib.waveOutClose.argtypes = [c_void_p]
    lib.waveOutClose.restype = c_uint
    err_fn = getattr(lib, "waveOutGetErrorTextW", None)
    if err_fn is not None:
        err_fn.argtypes = [c_uint, ctypes.c_wchar_p, c_uint]
        err_fn.restype = c_uint


def _load_lib():
    if not is_windows():
        return None
    try:
        lib = ctypes.WinDLL("winmm")
        _bind(lib)
        return lib
    except (OSError, AttributeError):
        return None


class _Slot:
    __slots__ = ("buf", "hdr", "in_flight")

    def __init__(self, cap: int):
        self.buf = ctypes.create_string_buffer(cap)
        self.hdr = WAVEHDR()
        self.in_flight = False


class WinMMSink:
    """Output sink backed by an open Windows waveOut device handle."""

    delay = 4

    def __init__(self, lib, handle, channels: int = 2, block: int = BLOCK, n_bufs: int = NUM_BUFFERS):
        self._lib = lib
        self._handle = handle
        self._frame_bytes = channels * 2
        self._cap = max(self._frame_bytes, block * self._frame_bytes)
        self._slots = [_Slot(self._cap) for _ in range(max(2, n_bufs))]
        self._cursor = 0
        self._hdr_size = ctypes.sizeof(WAVEHDR)

    def _reclaim(self) -> None:
        if not self._handle:
            return
        for slot in self._slots:
            if slot.in_flight and (slot.hdr.dwFlags & WHDR_DONE):
                try:
                    self._lib.waveOutUnprepareHeader(
                        self._handle, ctypes.byref(slot.hdr), self._hdr_size
                    )
                except Exception:
                    pass
                slot.in_flight = False

    def write(self, data) -> int:
        """Queue s16le PCM bytes. Returns bytes consumed, 0 if ring is full, or -1 on error."""
        if not self._handle:
            return -1
        self._reclaim()
        n = len(data)
        n = (n // self._frame_bytes) * self._frame_bytes
        if n <= 0:
            return 0
        n = min(n, self._cap)

        slot = None
        count = len(self._slots)
        for i in range(count):
            idx = (self._cursor + i) % count
            cand = self._slots[idx]
            if not cand.in_flight:
                slot = cand
                self._cursor = (idx + 1) % count
                break
        if slot is None:
            return 0

        chunk = data[:n]
        raw = chunk.tobytes() if isinstance(chunk, memoryview) else bytes(chunk)
        ctypes.memmove(slot.buf, raw, n)

        hdr = slot.hdr
        hdr.lpData = ctypes.addressof(slot.buf)
        hdr.dwBufferLength = n
        hdr.dwBytesRecorded = 0
        hdr.dwUser = None
        hdr.dwFlags = 0
        hdr.dwLoops = 0
        hdr.lpNext = None
        hdr.reserved = None

        rc = int(self._lib.waveOutPrepareHeader(self._handle, ctypes.byref(hdr), self._hdr_size))
        if rc != MMSYSERR_NOERROR:
            _log(f"winmm: waveOutPrepareHeader failed: {_err_text(self._lib, rc)}")
            return -1

        rc = int(self._lib.waveOutWrite(self._handle, ctypes.byref(hdr), self._hdr_size))
        if rc != MMSYSERR_NOERROR:
            try:
                self._lib.waveOutUnprepareHeader(self._handle, ctypes.byref(hdr), self._hdr_size)
            except Exception:
                pass
            _log(f"winmm: waveOutWrite failed: {_err_text(self._lib, rc)}")
            return -1

        slot.in_flight = True
        return n

    def wait(self, conn, timeout: float = 0.08) -> None:
        """Wait briefly for a ring slot to finish or a UI message to arrive."""
        dt = min(max(0.0, timeout), 0.008)
        if conn is not None:
            try:
                if conn.poll(dt):
                    return
                return
            except (OSError, ValueError, EOFError):
                pass
        if dt > 0.0:
            time.sleep(dt)

    def close(self) -> None:
        handle = self._handle
        self._handle = None
        if not handle:
            return
        try:
            self._lib.waveOutReset(handle)
        except Exception:
            pass
        for slot in self._slots:
            if slot.in_flight or (slot.hdr.dwFlags & WHDR_PREPARED):
                try:
                    self._lib.waveOutUnprepareHeader(handle, ctypes.byref(slot.hdr), self._hdr_size)
                except Exception:
                    pass
                slot.in_flight = False
        try:
            self._lib.waveOutClose(handle)
        except Exception:
            pass


def open_stream(sr: int = SR, channels: int = 2, block: int = BLOCK, _lib=None):
    """Open a Windows waveOut output stream, or return None if unavailable."""
    lib = _lib if _lib is not None else _load_lib()
    if lib is None:
        return None
    if _lib is not None:
        try:
            _bind(lib)
        except AttributeError:
            pass

    wfx = WAVEFORMATEX()
    wfx.wFormatTag = WAVE_FORMAT_PCM
    wfx.nChannels = channels
    wfx.nSamplesPerSec = sr
    wfx.wBitsPerSample = 16
    wfx.nBlockAlign = channels * (wfx.wBitsPerSample // 8)
    wfx.nAvgBytesPerSec = sr * wfx.nBlockAlign
    wfx.cbSize = 0

    handle = ctypes.c_void_p()
    rc = int(
        lib.waveOutOpen(
            ctypes.byref(handle),
            WAVE_MAPPER,
            ctypes.byref(wfx),
            None,
            None,
            CALLBACK_NULL,
        )
    )
    if rc != MMSYSERR_NOERROR or not handle.value:
        _log(f"winmm: waveOutOpen failed: {_err_text(lib, rc)}")
        return None

    _log(f"winmm: opened {sr} Hz, {channels} ch, 16-bit PCM ({NUM_BUFFERS} buffers)")
    return WinMMSink(lib, handle, channels=channels, block=block)
