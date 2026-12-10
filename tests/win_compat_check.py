#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-platform & Windows compatibility tests (runnable on both Linux and Windows).

Nothing is played.  Sound cache, audio.log, config and state all go to a temporary directory of the
script's own, which is removed at the end: the user's cache and config are neither read nor written.
Run with: python3 -I tests/win_compat_check.py
"""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import wave

# Isolate cache, config and state BEFORE importing junglekit, as tests/audio_check.py and tests/fuzz.py
# do.  The sound cache is always the script's own, whatever JUNGLEKIT_BANK_DIR said; Windows looks at
# APPDATA and LOCALAPPDATA before the XDG variables, so those are pointed at the same places there.
_TMP = tempfile.TemporaryDirectory(prefix="junglekit_wincompat_", ignore_cleanup_errors=True)
_OWN = {"XDG_CONFIG_HOME": "config", "XDG_STATE_HOME": "state", "XDG_CACHE_HOME": "cache",
        "JUNGLEKIT_BANK_DIR": "bank"}
if sys.platform == "win32":
    _OWN.update(APPDATA="config", LOCALAPPDATA="cache")
for _name, _sub in _OWN.items():
    os.environ[_name] = os.path.join(_TMP.name, _sub)
# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


class _FakeWinMM:
    """In-memory mock of winmm.dll waveOut APIs for deterministic sink testing."""

    def __init__(self, fail_write_after: int | None = None):
        self.opened = False
        self.closed = False
        self.reset_calls = 0
        self.prepared: dict[int, ctypes.POINTER] = {}
        self.submitted: list[tuple[int, bytes]] = []
        self.fail_write_after = fail_write_after
        self._writes = 0
        self._active_hdrs: list[ctypes.c_void_p] = []

    def waveOutOpen(self, phwo, dev_id, pwfx, cb, inst, flags):
        assert dev_id == 0xFFFFFFFF
        wfx = pwfx._obj
        assert wfx.wFormatTag == 1
        assert wfx.nChannels == 2
        assert wfx.nSamplesPerSec == 48000
        assert wfx.wBitsPerSample == 16
        assert wfx.nBlockAlign == 4
        assert wfx.nAvgBytesPerSec == 48000 * 4
        phwo._obj.value = 0x12345678
        self.opened = True
        return 0

    def waveOutPrepareHeader(self, hwo, phdr, size):
        from junglekit.audio.winmm import WHDR_PREPARED
        assert hwo.value == 0x12345678
        hdr = phdr._obj
        hdr.dwFlags |= WHDR_PREPARED
        self.prepared[ctypes.addressof(hdr)] = hdr
        return 0

    def waveOutWrite(self, hwo, phdr, size):
        self._writes += 1
        if self.fail_write_after is not None and self._writes > self.fail_write_after:
            return 32  # simulated device disconnect
        hdr = phdr._obj
        raw = ctypes.string_at(hdr.lpData, hdr.dwBufferLength)
        self.submitted.append((hdr.dwBufferLength, raw))
        self._active_hdrs.append(hdr)
        return 0

    def mark_oldest_done(self):
        from junglekit.audio.winmm import WHDR_DONE
        if self._active_hdrs:
            hdr = self._active_hdrs.pop(0)
            hdr.dwFlags |= WHDR_DONE

    def waveOutUnprepareHeader(self, hwo, phdr, size):
        from junglekit.audio.winmm import WHDR_PREPARED
        hdr = phdr._obj
        hdr.dwFlags &= ~WHDR_PREPARED
        self.prepared.pop(ctypes.addressof(hdr), None)
        return 0

    def waveOutReset(self, hwo):
        from junglekit.audio.winmm import WHDR_DONE
        self.reset_calls += 1
        for hdr in self._active_hdrs:
            hdr.dwFlags |= WHDR_DONE
        self._active_hdrs.clear()
        return 0

    def waveOutClose(self, hwo):
        self.closed = True
        return 0

    def waveOutGetErrorTextW(self, rc, buf, n):
        buf.value = f"mock error {rc}"
        return 0


def test_isolation():
    from junglekit import companion, config
    from junglekit.audio import bank, engine

    own = os.path.realpath(_TMP.name)
    places = {"sound cache": bank.cache_dir(), "audio.log": engine._log_path(), "config": config.config_dir(),
              "state": config.state_path(), "companions": companion.user_dir()}
    for what, path in places.items():
        assert os.path.commonpath([own, os.path.realpath(path)]) == own, \
            f"{what} is at {path}, outside the test's own directory {own}"
    print("  [ok] Sound cache, audio.log, config, state & user companions all in the test's temporary directory")


def test_winmm_sink():
    from junglekit.audio import winmm

    assert ctypes.sizeof(winmm.WAVEFORMATEX) == 18, f"expected 18-byte WAVEFORMATEX, got {ctypes.sizeof(winmm.WAVEFORMATEX)}"
    fake = _FakeWinMM()
    sink = winmm.open_stream(sr=48000, channels=2, block=1024, _lib=fake)
    assert sink is not None and fake.opened

    pcm = bytes(range(256)) * 16  # 4096 bytes = 1024 stereo s16 frames (contains NUL bytes!)
    for i in range(winmm.NUM_BUFFERS):
        n = sink.write(memoryview(pcm))
        assert n == 4096, f"slot {i}: expected 4096, got {n}"
        assert fake.submitted[-1][1] == pcm, "PCM payload corrupted (check NUL handling)"

    # Ring is now full: next write must return 0 without failing
    assert sink.write(pcm) == 0

    # Complete one buffer -> next write succeeds immediately
    fake.mark_oldest_done()
    assert sink.write(pcm) == 4096

    # Clean shutdown resets, unprepares all headers, and closes handle
    sink.close()
    assert fake.reset_calls == 1
    assert fake.closed
    assert not fake.prepared, f"leaked prepared headers: {len(fake.prepared)}"

    # Simulated write failure returns -1 cleanly
    fake_err = _FakeWinMM(fail_write_after=1)
    sink_err = winmm.open_stream(sr=48000, channels=2, block=1024, _lib=fake_err)
    assert sink_err.write(pcm) == 4096
    assert sink_err.write(pcm) == -1
    sink_err.close()

    # On real Windows, verify winmm.dll itself loads & binds cleanly
    if sys.platform == "win32":
        real_lib = winmm._load_lib()
        assert real_lib is not None, "winmm.dll failed to load on Windows"
    print("  [ok] winmm WAVEFORMATEX layout, ring buffer, reclaim, error path & close")


def test_windows_key_parser():
    from junglekit.term import parse_win_keys

    seq = ["\xe0", "H", "\xe0", "P", "\xe0", "K", "\xe0", "M",
           "\x00", ";", "\x00", "?", "\xe0", "S",
           "\r", "\x1b", " ", "\t", "\x08", "\x03", "7", "v", "r", "q"]
    got = parse_win_keys(seq)
    want = ["up", "down", "left", "right",
            "f1", "f5", "delete",
            "enter", "esc", "space", "tab", "backspace", "ctrl-c", "7", "v", "r", "q"]
    assert got == want, f"parse_win_keys mismatch: {got!r} != {want!r}"
    print("  [ok] Windows msvcrt key decoding (arrows, F-keys, ctrl, hotkeys)")


def test_threaded_bank():
    from junglekit.audio.bank import Bank, spec

    with tempfile.TemporaryDirectory(prefix="jk_tbank_", dir=_TMP.name) as tmp:
        b = Bank(workers=2, directory=tmp, _threads=True)
        b.start()
        try:
            specs = [
                spec("tr808:hit", _persist=True, voice="bd", vel=0.9, seed=101 + i)
                for i in range(4)
            ] + [
                spec("kit:hit", _persist=True, kit="funk", piece="snare", vel=0.85, seed=201)
            ]
            b.request(specs, soon=True)
            b.wait_all()
            assert not b.errors, f"threaded bank errors: {b.errors}"
            for s in specs:
                val = b.get(s, wait=True)
                assert val is not None, f"missing sound for {s}"
                assert val.ndim in (1, 2) and val.shape[-1] > 0
            # Verify disk persistence reloads cleanly in a second threaded Bank
            b2 = Bank(workers=1, directory=tmp, _threads=True)
            b2.start()
            try:
                v_hit = b2.get(specs[0], wait=True)
                assert v_hit is not None
                assert b2.built == 0, f"expected disk cache hit, got built={b2.built}"
            finally:
                b2.close()
        finally:
            b.close()
    print("  [ok] Threaded Bank worker pool, concurrent builds & disk cache reload")


def test_config_companions_and_scenes():
    from junglekit.canvas import Canvas
    from junglekit.companion import load_all, errors as comp_errors
    from junglekit.config import AUDIO_BACKENDS, clean_config, config_dir
    from junglekit.scenes import SCENES
    from junglekit.telemetry import Telemetry

    assert "winmm" in AUDIO_BACKENDS
    cfg = clean_config({"audio_backend": "winmm"})
    assert cfg["audio_backend"] == "winmm"
    assert config_dir().endswith("junglekit")

    comps = load_all()
    assert not comp_errors, f"companion errors: {comp_errors}"
    for cid in ("gemma", "neon", "claude"):
        assert cid in comps, f"missing companion {cid}"

    assert len(SCENES) == 10
    cv = Canvas(100, 32)
    telem = Telemetry.synthetic(12.0, genre="liquid")
    for cls in SCENES:
        sc = cls(seed=42)
        sc.on_enter()
        sc.ensure_size(100, 32)
        sc.update(1.0 / 30.0, telem)
        for mode in ("ascii", "blocks"):
            sc.render(cv, mode, telem)
        sc.on_exit()
    print("  [ok] Config, companions (gemma/neon/claude), and 10-scene ascii/blocks smoke")


def test_offline_wav_export():
    from junglekit.audio.engine import render_wav

    with tempfile.TemporaryDirectory(prefix="jk_wav_", dir=_TMP.name) as tmp:
        out = os.path.join(tmp, "test.wav")
        render_wav(out, genre="liquid", variant=0, seconds=1.5, seed=42, workers=2)
        assert os.path.exists(out)
        with wave.open(out, "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 48000
            assert wf.getnframes() == int(round(1.5 * 48000))
    print("  [ok] Offline 48 kHz stereo WAV synthesis (render_wav)")


def main():
    print("Running win_compat_check.py ...")
    try:
        test_isolation()
        test_winmm_sink()
        test_windows_key_parser()
        test_threaded_bank()
        test_config_companions_and_scenes()
        test_offline_wav_export()
    finally:
        _TMP.cleanup()
    print("ALL win_compat_check TESTS PASSED")


if __name__ == "__main__":
    main()
