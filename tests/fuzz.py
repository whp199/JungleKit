# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extreme terminal-size scene soak, performance check, and headless App fuzzer.

Runs completely isolated with temp XDG_* directories and a fake clock.
Run with: python3 -I tests/fuzz.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Isolate XDG directories BEFORE importing junglekit!
_TMP_XDG = tempfile.TemporaryDirectory(prefix="junglekit_fuzz_")
os.environ["XDG_CONFIG_HOME"] = str(Path(_TMP_XDG.name) / "config")
os.environ["XDG_STATE_HOME"] = str(Path(_TMP_XDG.name) / "state")
os.environ["XDG_CACHE_HOME"] = str(Path(_TMP_XDG.name) / "cache")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.canvas import AnsiEncoder, Canvas
from junglekit.scenes import SCENES
from junglekit.telemetry import Telemetry


EXPECTED_SCENES = ["rave", "highway", "jets", "breakmatrix", "canopy", "skyline", "reactor"]
SIZES = [(16, 8), (40, 12), (80, 24), (140, 44), (240, 70)]


def _encode(enc: AnsiEncoder, cv: Canvas) -> str:
    out = enc.encode(cv) if hasattr(enc, "encode") else enc.render(cv)
    return out.decode("utf-8") if isinstance(out, bytes) else out


def _extreme_telemetries(genre: str) -> list[Telemetry]:
    t_zero = Telemetry(genre=genre, bpm=170.0)
    t_max = Telemetry(
        genre=genre,
        bpm=220.0,
        cps=220.0 / 240.0,
        cycle=15.99,
        cycle_phase=0.99,
        beat_index=3,
        beat_phase=0.95,
        bar_index=15,
        phrase_phase=0.99,
        kick_env=1.0,
        kick_hits=64,
        snare_env=1.0,
        snare_hits=32,
        hat_env=1.0,
        break_env=1.0,
        break_slice_idx=7,
        break_slice_count=8,
        break_speed=-2.0,
        break_reversed=True,
        sub_env=1.0,
        bass_env=1.0,
        bass_pitch_hz=110.0,
        lead_env=1.0,
        lead_pitch_hz=880.0,
        pad_env=1.0,
        chord_root_midi=60,
        chord_quality="min9",
        fx_env=1.0,
        fft_bands=np.ones(16, dtype=np.float32),
        fft_peaks=np.ones(16, dtype=np.float32),
        waveform=np.linspace(-1.0, 1.0, 64, dtype=np.float32),
        l_rms=0.9,
        r_rms=0.9,
        stereo_width=1.0,
        energy=1.0,
        flux=1.0,
        chaos=1.0,
        is_drop=True,
        is_breakdown=False,
        pattern_text="amen:0*4 [~ amen:3] | chop 16",
        active_spans=((0, 6),),
        active_layers=("breaks", "bass", "lead"),
    )
    t_break = Telemetry.synthetic(12.5, genre=genre)
    t_break.is_breakdown = True
    t_break.is_drop = False
    return [
        Telemetry.synthetic(0.0, genre=genre),
        Telemetry.synthetic(4.37, genre=genre),
        t_zero,
        t_max,
        t_break,
    ]


def test_scene_registry_and_soak():
    keys = [s.key for s in SCENES]
    assert keys == EXPECTED_SCENES, f"SCENES registry order/keys mismatch: {keys} vs {EXPECTED_SCENES}"

    for scene_cls in SCENES:
        scene = scene_cls() if isinstance(scene_cls, type) else scene_cls
        n_variants = max(1, len(getattr(scene, "variants", ()) or ()))
        telems = _extreme_telemetries(scene.default_genre)

        for w, h in SIZES:
            cv = Canvas(w, h)
            enc = AnsiEncoder()
            scene.ensure_size(w, h)
            scene.on_enter()
            for v in range(n_variants):
                scene.set_variant(v)
                for mode in ("ascii", "blocks"):
                    for ti, tm in enumerate(telems):
                        scene.update(1.0 / 30.0, tm)
                        scene.render(cv, mode, tm)
                        assert np.all(np.isfinite(cv.fg)), f"{scene.key} v{v} {mode} {w}x{h}: non-finite fg"
                        assert np.all(np.isfinite(cv.bg)), f"{scene.key} v{v} {mode} {w}x{h}: non-finite bg"
                        assert cv.fg.min() >= -1e-4 and cv.fg.max() <= 1.001, (
                            f"{scene.key} v{v} {mode} {w}x{h}: fg out of [0,1]: {cv.fg.min()}..{cv.fg.max()}"
                        )
                        assert cv.bg.min() >= -1e-4 and cv.bg.max() <= 1.001, (
                            f"{scene.key} v{v} {mode} {w}x{h}: bg out of [0,1]: {cv.bg.min()}..{cv.bg.max()}"
                        )
                        if ti == 1:
                            out = _encode(enc, cv)
                            assert "\x1b[?2026h" in out and "\x1b[?2026l" in out
            kc = scene.keep_clear()
            if kc is not None:
                assert len(kc) == 4 and all(isinstance(x, int) for x in kc), f"{scene.key} bad keep_clear: {kc}"
            scene.on_exit()
        print(f"  [ok] scene {scene.key:12s}: {len(SIZES)} sizes x {n_variants} variants x 2 modes x {len(telems)} telems")


def test_scene_performance():
    w, h = 140, 44
    n_frames = 20
    for scene_cls in SCENES:
        scene = scene_cls() if isinstance(scene_cls, type) else scene_cls
        cv = Canvas(w, h)
        scene.ensure_size(w, h)
        scene.on_enter()
        fps_by_mode = {}
        for mode in ("ascii", "blocks"):
            # Warmup
            tm0 = Telemetry.synthetic(1.0, genre=scene.default_genre)
            scene.update(1.0 / 30.0, tm0)
            scene.render(cv, mode, tm0)

            t0 = time.perf_counter()
            for i in range(n_frames):
                tm = Telemetry.synthetic(1.5 + i / 30.0, genre=scene.default_genre)
                scene.update(1.0 / 30.0, tm)
                scene.render(cv, mode, tm)
            dt = time.perf_counter() - t0
            fps = n_frames / max(dt, 1e-6)
            fps_by_mode[mode] = fps
            assert fps >= 10.0, f"{scene.key} ({mode}) at 140x44 critically slow: {fps:.1f} FPS"
        scene.on_exit()
        flag = " [SLOW <25fps]" if min(fps_by_mode.values()) < 25.0 else ""
        print(
            f"  [perf] {scene.key:12s} @ 140x44: ascii={fps_by_mode['ascii']:5.1f} FPS, "
            f"blocks={fps_by_mode['blocks']:5.1f} FPS{flag}"
        )


class FakeTerminal:
    """In-memory Terminal double for headless App interaction fuzzing."""

    def __init__(self, key_batches: list[list[str]], size=(120, 36)):
        self._batches = list(key_batches)
        self._size = size
        self.frames: list[str] = []
        self.resized = False
        self.entered = False
        self.exited = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.exited = True
        return False

    def size(self) -> tuple[int, int]:
        return self._size

    def set_size(self, w: int, h: int):
        self._size = (w, h)
        self.resized = True

    def consume_resize(self) -> bool:
        r = self.resized
        self.resized = False
        return r

    def read_keys(self, timeout: float = 0.0) -> list[str]:
        if self._batches:
            batch = self._batches.pop(0)
            # Special resize directive in our script
            out = []
            for item in batch:
                if item.startswith("__RESIZE__:"):
                    w_s, h_s = item.split(":")[1].split("x")
                    self.set_size(int(w_s), int(h_s))
                else:
                    out.append(item)
            return out
        return ["q"]

    def write(self, data: str | bytes):
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="replace")
        self.frames.append(data)

    def flush(self):
        pass


def test_headless_app_fuzz():
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.config import load_config, load_state, state_path

    # Build a scripted interaction tour covering boot + every major keybinding & overlay
    scripted_batches = [
        [],                             # boot screen renders
        ["space"],                      # skip boot
        [],                             # initial scene render
        ["right"], ["right"], ["left"], # scene switching
        ["1"], ["2"], ["3"], ["4"], ["5"], ["6"], ["7"],
        ["v"], ["V"],                   # scene variants
        ["l"], ["1"], ["l"],            # genre lock toggle + switch
        ["g"], ["G"],                   # genre cycle
        ["b"], ["B"],                   # genre variant cycle
        ["<"], [">"], [","], ["."],     # BPM nudges
        [" "], ["f"],                   # fills
        ["r"], ["r"],                   # ascii/blocks toggle
        ["["], ["]"],                   # brightness
        ["-"], ["+"], ["M"], ["M"],     # volume & mute
        ["a"], ["a"],                   # auto-cycle toggle
        ["c"], ["C"], ["s"],            # companion talk/switch/pin
        ["i"], ["tab"], ["i"],          # HUD modes
        ["?"], [], ["esc"],             # help overlay open, draw & close
        ["m"], [], ["down"], ["right"], ["left"], ["r"], ["esc"],  # mixer overlay
        # Live Tidal Pattern Editor: open, switch layer, type valid, Enter, type invalid, Enter, backspace, Ctrl-R, Esc
        ["t"],
        [],
        ["tab"],
        ["a", "m", "e", "n", ":", "0", "*", "2"],
        ["enter"],
        [],
        ["[", "[", "["],
        ["enter"],
        [],
        ["backspace"], ["backspace"], ["backspace"],
        ["ctrl-r"],
        ["esc"],
        ["__RESIZE__:40x12"],
        [],
        ["__RESIZE__:16x8"],
        [],
        ["__RESIZE__:140x44"],
        ["ctrl-l"],
        ["q"],
    ]

    fake_clock = [1700000000.0]

    def fake_time() -> float:
        fake_clock[0] += 1.0 / 30.0
        return fake_clock[0]

    def fake_perf() -> float:
        fake_clock[0] += 1.0 / 25.0
        return fake_clock[0]

    orig_time = app_mod.time.time
    orig_perf = app_mod.time.perf_counter
    orig_mono = app_mod.time.monotonic
    try:
        app_mod.time.time = fake_time
        app_mod.time.perf_counter = fake_perf
        app_mod.time.monotonic = fake_perf

        cfg = load_config()
        if isinstance(cfg, tuple):
            cfg = cfg[0]
        state = load_state()
        opts = SimpleNamespace(
            no_audio=True,
            mute=False,
            no_boot=False,
            screensaver=False,
            scene="rave",
            genre=None,
            genre_variant=None,
            bpm=None,
            mode="ascii",
            fps=30,
            companion="gemma",
            show_companion=True,
            osc_out="",
            osc_in=0,
        )
        fake_term = FakeTerminal(scripted_batches, size=(120, 36))
        application = app_mod.App(cfg, state, opts)
        application.run(term=fake_term)
        farewell = application.farewell()
        assert isinstance(farewell, str) and len(farewell) > 0
    finally:
        app_mod.time.time = orig_time
        app_mod.time.perf_counter = orig_perf
        app_mod.time.monotonic = orig_mono

    assert len(fake_term.frames) >= 20, f"App emitted too few frames: {len(fake_term.frames)}"
    assert Path(state_path()).exists(), "App shutdown did not persist state.json in temp XDG dir"
    print(f"  [ok] headless App interaction fuzzing ({len(fake_term.frames)} frames, state persisted, zero crashes)")


def test_cli_smoke():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    py = sys.executable

    for args in (
        [py, "-m", "junglekit", "--version"],
        [py, "-m", "junglekit", "--list"],
        [py, "-m", "junglekit", "--init-config"],
    ):
        res = subprocess.run(args, capture_output=True, text=True, env=env, timeout=20)
        assert res.returncode == 0, f"CLI {' '.join(args)} failed ({res.returncode}): {res.stderr}"

    # Verify bin/junglekit launcher works directly
    launcher = ROOT / "bin" / "junglekit"
    assert launcher.exists(), "bin/junglekit missing"
    res_bin = subprocess.run([str(launcher), "--version"], capture_output=True, text=True, env=env, timeout=20)
    assert res_bin.returncode == 0, f"bin/junglekit --version failed: {res_bin.stderr}"

    # Verify --snapshot and --export-audio into temp dir
    snap_path = Path(_TMP_XDG.name) / "smoke_snap.png"
    res_snap = subprocess.run(
        [
            py, "-m", "junglekit",
            "--snapshot", "rave",
            "--out", str(snap_path),
            "--size", "100x32",
            "--at", "2.0",
            "--mode", "blocks",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert res_snap.returncode == 0 and snap_path.exists(), (
        f"--snapshot failed ({res_snap.returncode}): {res_snap.stderr}"
    )

    wav_path = Path(_TMP_XDG.name) / "smoke_export.wav"
    res_wav = subprocess.run(
        [
            py, "-m", "junglekit",
            "--export-audio", str(wav_path),
            "--genre", "liquid",
            "--minutes", "0.03",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert res_wav.returncode == 0 and wav_path.exists(), (
        f"--export-audio failed ({res_wav.returncode}): {res_wav.stderr}"
    )
    print("  [ok] CLI smoke (--version, --list, --init-config, bin/junglekit, --snapshot, --export-audio)")


def main() -> int:
    print("Running fuzz.py ...")
    try:
        test_scene_registry_and_soak()
        test_scene_performance()
        test_headless_app_fuzz()
        test_cli_smoke()
        print("ALL fuzz TESTS PASSED")
        return 0
    finally:
        _TMP_XDG.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
