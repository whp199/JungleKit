# SPDX-License-Identifier: AGPL-3.0-or-later
"""Synthetic telemetry sweep, extreme terminal-size scene soak, performance check, headless App fuzzer
(with the built-in pulse and with an engine client stand-in), the tempo a session starts with and CLI
smoke test.

Runs completely isolated with temp XDG_* directories and a fake clock, and never starts a sound player.
Run with: python3 -I tests/fuzz.py
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

# Isolate XDG directories BEFORE importing junglekit!
_TMP_XDG = tempfile.TemporaryDirectory(prefix="junglekit_fuzz_")
os.environ["XDG_CONFIG_HOME"] = str(Path(_TMP_XDG.name) / "config")
os.environ["XDG_STATE_HOME"] = str(Path(_TMP_XDG.name) / "state")
os.environ["XDG_CACHE_HOME"] = str(Path(_TMP_XDG.name) / "cache")
# The sound cache follows XDG_CACHE_HOME unless this variable names another directory
os.environ.pop("JUNGLEKIT_BANK_DIR", None)
# The listening switches of junglekit/audio/tracks.py are the caller's business, not a test's
for _switch in ("JUNGLEKIT_SAMPLES", "JUNGLEKIT_WRITTEN"):
    os.environ.pop(_switch, None)

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.canvas import AnsiEncoder, Canvas
from junglekit.scenes import SCENES, SCENE_MAP, get_scene_class
from junglekit.telemetry import GENRE_DEFAULT_BPMS, Telemetry


EXPECTED_SCENES = ["rave", "ark", "campfire", "snowboard", "kart", "whiplash", "christmas", "jetski", "pacman", "band", "canal"]
PROCEDURAL_3D_SCENES = ("rave", "ark", "campfire", "snowboard", "kart", "whiplash", "christmas", "jetski", "pacman", "band", "canal")
STYLE_TITLES = {"atmospheric": "Atmospheric", "liquid": "Liquid", "jungle": "Jungle",
                "breakcore": "Drumfunk", "phonk": "Halftime", "drill": "Techstep"}
MOOD_LABELS = ["Focus", "Cruise", "Rave"]
STEM_LABELS = {"breaks": "Breaks", "kick": "Kick", "bass": "Bass / Sub", "lead": "Keys / Lead", "pad": "Pads",
               "fx": "Atmos / FX", "grit": "Tops / Perc"}
STEM_KEYS = list(STEM_LABELS)
SIZES = [(16, 8), (40, 12), (80, 24), (140, 44), (240, 70)]

# Telemetry fields that are plain floats in 0..1
UNIT_FIELDS = ("cycle_phase", "beat_phase", "phrase_phase", "kick_env", "snare_env", "hat_env", "break_env",
               "sub_env", "bass_env", "lead_env", "pad_env", "fx_env", "l_rms", "r_rms", "stereo_width",
               "energy", "flux", "chaos")
SWEEP_SECONDS = 600.0
SWEEP_STEP = 0.47       # seconds; out of step with the bar, so the samples land all over it

# Where the engine's telemetry sits (the Meter in junglekit/audio/render.py, offline renders of every style and
# mood), in drops and outside them: (focus drop, focus other, cruise drop, cruise other, rave drop, rave other).
# Medians, but the mean for chaos, which holds a mark per bar and so has a median that jumps between two marks.
# The scenes are tuned on the engine and the built-in pulse stands in for it without sound, so the pulse has
# to stay near these.
ENGINE_LEVELS = {
    "energy": (0.67, 0.44, 0.64, 0.32, 0.72, 0.25),
    "kick_env": (0.10, 0.01, 0.07, 0.00, 0.10, 0.00),
    "snare_env": (0.32, 0.17, 0.28, 0.18, 0.32, 0.11),
    "hat_env": (0.37, 0.23, 0.46, 0.24, 0.46, 0.18),
    "break_env": (0.52, 0.30, 0.45, 0.33, 0.51, 0.19),
    "sub_env": (0.85, 0.67, 0.85, 0.03, 0.83, 0.05),
    "bass_env": (0.57, 0.33, 0.62, 0.00, 0.63, 0.00),
    "lead_env": (0.29, 0.00, 0.16, 0.24, 0.29, 0.26),
    "pad_env": (0.41, 0.49, 0.37, 0.48, 0.35, 0.42),
    "fx_env": (0.15, 0.14, 0.15, 0.14, 0.15, 0.10),
    "flux": (0.19, 0.15, 0.20, 0.15, 0.20, 0.13),
    "chaos": (0.30, 0.26, 0.47, 0.33, 0.63, 0.32),
    "l_rms": (0.39, 0.31, 0.39, 0.24, 0.39, 0.23),
    "stereo_width": (0.37, 0.52, 0.34, 0.63, 0.35, 0.62),
}
LEVEL_SLACK = 0.15
FX_FLOOR_SLACK = 0.06   # the atmosphere's floor is steady, a pulse without it would look empty
THROW = 0.65            # an effect throw in a drop: the fx level the scenes wink at

# Now-playing texts far longer than the composer's, and the separator between their parts
LONG_TITLE = "Lanterns Drifting Over A Flooded Car Park Before Sunrise (Dubplate)"
LONG_MIX_TITLE = "Seven Minutes Of Rain Against The Window Of The Last Night Bus Home"
LONG_SECTION = "second breakdown with the long swell"
LONG_KEY = "C# minor leaning to phrygian colours"
SEP = "  ·  "
HEAD = 16               # leading characters of a text that have to show wherever its line is drawn


def _encode(enc: AnsiEncoder, cv: Canvas) -> str:
    out = enc.encode(cv) if hasattr(enc, "encode") else enc.render(cv)
    return out.decode("utf-8") if isinstance(out, bytes) else out


def _colours_ok(cv: Canvas) -> bool:
    """Every colour on the canvas is finite and inside [0,1]."""
    return all(np.all(np.isfinite(a)) and a.min() >= -1e-4 and a.max() <= 1.001 for a in (cv.fg, cv.bg))


def _extreme_telemetries(genre: str) -> list[Telemetry]:
    t_zero = Telemetry(genre=genre, bpm=170.0)
    # Every level at its top, in the last bar of a phrase, with the counters of a set that has played for weeks
    t_max = Telemetry(
        genre=genre,
        genre_variant=2,
        bpm=240.0,
        cps=1.0,
        cycle=999_999.99,
        cycle_phase=0.99,
        beat_index=3,
        beat_phase=0.95,
        bar_index=999_999,
        phrase_phase=0.99,
        kick_env=1.0,
        kick_hits=4_000_000,
        snare_env=1.0,
        snare_hits=2_000_000,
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
        chord_root_midi=61,
        chord_quality="maj9#11",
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
        pattern_text=SEP.join((LONG_TITLE, LONG_SECTION, LONG_KEY, "C#maj9#11", f"mixing into {LONG_MIX_TITLE}")),
        active_layers=tuple(STEM_KEYS),
        track_title=LONG_TITLE,
        track_index=15_624,
        section=LONG_SECTION,
        section_bar=998,
        section_bars=999,
        key_name=LONG_KEY,
    )
    t_mix = dataclasses.replace(t_max, section_bar=98, section_bars=99, mix_title=LONG_MIX_TITLE, mix_in=True)
    t_break = Telemetry.synthetic(12.5, genre=genre)
    t_break.is_breakdown = True
    t_break.is_drop = False
    t_break.section = "breakdown"
    return [
        Telemetry.synthetic(0.0, genre=genre),
        Telemetry.synthetic(4.37, genre=genre),
        t_zero,
        t_max,
        t_mix,
        t_break,
    ]


def test_synthetic_telemetry():
    from junglekit.audio import harmony, styles

    assert list(GENRE_DEFAULT_BPMS) == list(styles.STYLE_ORDER) == list(STYLE_TITLES), (
        f"style tables out of step: {list(GENRE_DEFAULT_BPMS)} vs {list(styles.STYLE_ORDER)}"
    )
    blank = Telemetry()
    field_types = {f.name: type(getattr(blank, f.name)) for f in dataclasses.fields(blank)}
    n_samples = int(SWEEP_SECONDS / SWEEP_STEP) + 1
    levels = {}             # (mood, in a drop): the fields of ENGINE_LEVELS, sample by sample
    drop_chaos = {}         # (style, mood): chaos in its drops

    for genre in STYLE_TITLES:
        style = styles.STYLES[genre]
        for mood in styles.MOODS:
            prev = None
            titles = set()
            for i in range(n_samples):
                tm = Telemetry.synthetic(i * SWEEP_STEP, genre=genre, genre_variant=mood.index)
                at = f"{genre} mood {mood.index} at {i * SWEEP_STEP:.2f} s"
                for name, kind in field_types.items():
                    assert type(getattr(tm, name)) is kind, f"{at}: {name} is a {type(getattr(tm, name)).__name__}"
                for name in UNIT_FIELDS:
                    assert 0.0 <= getattr(tm, name) <= 1.0, f"{at}: {name} out of [0,1]: {getattr(tm, name)}"
                for arr, size in ((tm.fft_bands, 16), (tm.fft_peaks, 16), (tm.waveform, 64)):
                    assert arr.shape == (size,) and arr.dtype == np.float32 and np.all(np.isfinite(arr)), at
                assert tm.fft_bands.min() >= 0.0 and np.all(tm.fft_bands <= tm.fft_peaks), at
                assert tm.fft_peaks.max() <= 1.0 and np.abs(tm.waveform).max() <= 1.0, at

                assert (tm.genre, tm.genre_variant) == (genre, mood.index), at
                assert tm.bpm == style.default_bpm + mood.bpm_offset, f"{at}: {tm.bpm} BPM"
                assert abs(tm.cps - tm.bpm / 240.0) < 1e-9 and tm.bar_index == int(tm.cycle), at
                assert 0 <= tm.beat_index <= 3, at
                assert tm.break_slice_count in (8, 16) and 0 <= tm.break_slice_idx < tm.break_slice_count, at
                assert 0.5 <= abs(tm.break_speed) <= 2.0 and (tm.break_speed < 0.0) == tm.break_reversed, at
                assert 40.0 <= tm.bass_pitch_hz <= 200.0 and tm.lead_pitch_hz > tm.bass_pitch_hz, at
                assert 0 <= tm.chord_root_midi <= 127 and tm.chord_quality in harmony.QUALITIES, at
                assert set(tm.active_layers) <= set(styles.STEM_KEYS), f"{at}: {tm.active_layers}"

                # The section says what the flags say: a drop, a breakdown (the last one is the outro) or a build
                flags = (tm.section.startswith("drop"), tm.section in ("breakdown", "outro"))
                assert (tm.is_drop, tm.is_breakdown) == flags, f"{at}: section {tm.section!r}"
                assert tm.track_title and tm.section and 0 <= tm.section_bar < tm.section_bars, at
                assert tm.key_name.split()[0] in harmony.NOTE_NAMES, f"{at}: key {tm.key_name!r}"
                assert bool(tm.mix_title) == tm.mix_in and tm.mix_title != tm.track_title, at
                for part in (tm.track_title, tm.section, tm.key_name, tm.mix_title):
                    assert part in tm.pattern_text, f"{at}: {part!r} not in {tm.pattern_text!r}"

                if prev is not None:
                    assert tm.cycle > prev.cycle and tm.bar_index >= prev.bar_index, at
                    assert tm.kick_hits >= prev.kick_hits and tm.snare_hits >= prev.snare_hits, f"{at}: a counter fell"
                    assert tm.track_index >= prev.track_index, at
                    if tm.track_index == prev.track_index:
                        assert tm.track_title == prev.track_title and tm.key_name == prev.key_name, at
                    else:
                        assert tm.track_title == prev.mix_title, f"{at}: {prev.mix_title!r} was in the mix"
                    if (tm.track_index, tm.section) == (prev.track_index, prev.section):
                        assert tm.section_bar >= prev.section_bar, at
                    else:
                        assert tm.section_bar == 0, f"{at}: {tm.section!r} starts at bar {tm.section_bar}"
                titles.add(tm.track_title)
                levels.setdefault((mood.index, tm.is_drop), []).append([getattr(tm, f) for f in ENGINE_LEVELS])
                if tm.is_drop:
                    drop_chaos.setdefault((genre, mood.index), []).append(tm.chaos)
                prev = tm
            assert prev.kick_hits > 0 and prev.snare_hits > 0 and len(titles) > 1, f"{genre} mood {mood.index}"

    # On the engine's scale, field by field, per mood, in drops and outside them
    assert sorted(levels) == [(m, d) for m in range(len(styles.MOODS)) for d in (False, True)], sorted(levels)
    for (mood_index, in_drop), rows in sorted(levels.items()):
        rows = np.array(rows)
        for j, name in enumerate(ENGINE_LEVELS):
            got = float(rows[:, j].mean() if name == "chaos" else np.median(rows[:, j]))
            want = ENGINE_LEVELS[name][2 * mood_index + (0 if in_drop else 1)]
            slack = FX_FLOOR_SLACK if name == "fx_env" else LEVEL_SLACK
            assert abs(got - want) <= slack, (f"pulse {name} at {got:.2f} {'in' if in_drop else 'outside'} drops "
                                              f"of mood {mood_index}, the engine's at {want:.2f}")
    # Chaos says how hard the composer edits the breaks: it follows the mood, the style moves it a little at most
    mood_chaos = [float(np.mean([c for (_, m), cs in drop_chaos.items() if m == k for c in cs]))
                  for k in range(len(styles.MOODS))]
    assert all(a + 0.1 < b for a, b in zip(mood_chaos, mood_chaos[1:])), f"chaos in drops by mood: {mood_chaos}"
    for (genre, m), cs in drop_chaos.items():
        assert abs(np.mean(cs) - mood_chaos[m]) <= 0.1, f"{genre} mood {m}: chaos {np.mean(cs):.2f} in its drops"

    # Now and then a drop throws an effect: sampled at the engine's telemetry rate, as the scenes see it
    block = 1024 / 48000
    throws, drop_s = 0, 0.0
    for mood_index in (1, 2):
        was = 0.0
        for i in range(int(90.0 / block)):
            tm = Telemetry.synthetic(i * block, genre="jungle", genre_variant=mood_index)
            if tm.is_drop:
                drop_s += block
                throws += was <= THROW < tm.fx_env
            was = tm.fx_env
    assert 1.0 <= throws / (drop_s / 60.0) <= 6.0, f"{throws} effect throws in {drop_s:.0f} s of drops"

    # A held tempo wins over the home tempo; an unknown style and any mood number fall back like the engine's
    assert Telemetry.synthetic(3.0, genre="liquid", bpm=181.5).bpm == 181.5
    fallback = Telemetry.synthetic(3.0, genre="polka", genre_variant=7)
    assert (fallback.genre, fallback.genre_variant) == ("atmospheric", 1)

    # The module has to work where the audio package cannot be imported
    probe = ("import sys; sys.modules['junglekit.audio'] = None; "
             "from junglekit.telemetry import Telemetry; Telemetry.synthetic(1.0)")
    res = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=20,
                         env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert res.returncode == 0, f"junglekit.telemetry needs junglekit.audio: {res.stderr}"
    print(f"  [ok] synthetic telemetry: {len(STYLE_TITLES)} styles x {len(styles.MOODS)} moods x {n_samples} samples, "
          f"on the engine's scale, {throws} effect throws")


def test_scene_registry_and_soak():
    keys = [s.key for s in SCENES]
    assert keys == EXPECTED_SCENES, f"SCENES registry order/keys mismatch: {keys} vs {EXPECTED_SCENES}"
    assert get_scene_class("0") is SCENES[9] and get_scene_class(0) is SCENES[9], (
        f"key '0' did not resolve to 10th scene ({SCENES[9].key}): got {get_scene_class('0')}"
    )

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
        min_fps = min(fps_by_mode.values())
        flag = " [SLOW <20fps]" if min_fps < 20.0 else (" [WARN <25fps]" if min_fps < 25.0 else "")
        print(
            f"  [perf] {scene.key:12s} @ 140x44: ascii={fps_by_mode['ascii']:5.1f} FPS, "
            f"blocks={fps_by_mode['blocks']:5.1f} FPS{flag}"
        )


def _read_rss_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) from /proc/self/status with getrusage fallback."""
    cur_kb = None
    peak_kb = None
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    cur_kb = float(line.split()[1])
                elif line.startswith("VmHWM:"):
                    peak_kb = float(line.split()[1])
    except OSError:
        pass
    if peak_kb is None:
        ru_max = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak_kb = ru_max / 1024.0 if sys.platform == "darwin" else ru_max
    if cur_kb is None:
        cur_kb = peak_kb
    return cur_kb / 1024.0, peak_kb / 1024.0


def test_memory_budget():
    """Verify per-scene RSS retention after on_exit(), 60-frame leak bound, and total peak RAM."""
    gc.collect()
    base_rss, _ = _read_rss_mb()
    peak_total = 0.0

    for scene_cls in SCENES:
        gc.collect()
        rss_before, _ = _read_rss_mb()
        scene = scene_cls() if isinstance(scene_cls, type) else scene_cls
        key = scene.key
        genre = scene.default_genre

        cv_140 = Canvas(140, 44)
        scene.ensure_size(140, 44)
        scene.on_enter()

        # Warmup both modes so lazy per-mode buffers settle before steady-state leak check
        for i in range(4):
            tm = Telemetry.synthetic(0.5 + i / 30.0, genre=genre)
            scene.update(1.0 / 30.0, tm)
            scene.render(cv_140, "blocks" if i % 2 else "ascii", tm)
        gc.collect()
        rss_warmup, _ = _read_rss_mb()

        # Run 30 frames ascii + 30 frames blocks (60 frames total) at 140x44
        for mode_idx, mode in enumerate(("ascii", "blocks")):
            for i in range(30):
                tm = Telemetry.synthetic(2.0 + (mode_idx * 30 + i) / 30.0, genre=genre)
                scene.update(1.0 / 30.0, tm)
                scene.render(cv_140, mode, tm)
        gc.collect()
        rss_after_60, _ = _read_rss_mb()
        growth_60 = rss_after_60 - rss_warmup
        assert growth_60 < 25.0, (
            f"{key}: 60-frame RSS growth at 140x44 exceeded 25 MB: {growth_60:+.1f} MB "
            f"(warmup={rss_warmup:.1f} MB -> after={rss_after_60:.1f} MB)"
        )

        # Resize to 240x70 and run 5 frames exercising both modes
        del cv_140
        cv_240 = Canvas(240, 70)
        scene.ensure_size(240, 70)
        for i in range(5):
            tm = Telemetry.synthetic(5.0 + i / 30.0, genre=genre)
            scene.update(1.0 / 30.0, tm)
            scene.render(cv_240, "blocks" if i % 2 else "ascii", tm)

        scene.on_exit()
        del scene, cv_240
        gc.collect()
        rss_after, peak_now = _read_rss_mb()
        peak_total = max(peak_total, peak_now)
        delta = rss_after - rss_before
        warn = ""
        if delta > 40.0:
            warn += " [HIGH RETAINED >40MB]"
        if growth_60 > 20.0:
            warn += " [LEAK >20MB]"
        print(
            f"  [mem] {key:12s}: delta={delta:+5.1f} MB, 60f_growth={growth_60:+5.1f} MB, "
            f"rss={rss_after:5.1f} MB, peak={peak_now:5.1f} MB{warn}"
        )

    final_rss, final_peak = _read_rss_mb()
    peak_total = max(peak_total, final_peak)
    assert peak_total < 350.0, f"Total peak RSS exceeded 350 MB budget: {peak_total:.1f} MB"
    print(
        f"  [ok] memory budget: base={base_rss:.1f} MB, final={final_rss:.1f} MB, "
        f"peak={peak_total:.1f} MB (< 350 MB)"
    )


def test_procedural_variety():
    """Verify distant timestamps (t=5s, 45s, 95s) produce genuinely varied frames (non-looped)."""
    w, h = 100, 32
    checkpoints = (5.0, 45.0, 95.0)
    dt = 0.1
    diffs_summary = []
    for key in PROCEDURAL_3D_SCENES:
        cls = SCENE_MAP[key]
        scene = cls(seed=42)
        cv = Canvas(w, h)
        scene.ensure_size(w, h)
        scene.on_enter()
        shots: dict[float, np.ndarray] = {}
        t = 0.0
        for target in checkpoints:
            while t + 1e-6 < target:
                step = min(dt, target - t)
                t += step
                tm = Telemetry.synthetic(t, genre=scene.default_genre)
                scene.update(step, tm)
            tm = Telemetry.synthetic(t, genre=scene.default_genre)
            scene.render(cv, "blocks", tm)
            assert _colours_ok(cv), f"{key} at t={target}s: colours out of [0,1]"
            shots[target] = np.concatenate([cv.fg, cv.bg], axis=-1).copy()
        scene.on_exit()
        pairs = ((5.0, 45.0), (45.0, 95.0), (5.0, 95.0))
        min_diff = min(float(np.abs(shots[a] - shots[b]).mean()) for a, b in pairs)
        assert min_diff > 0.012, (
            f"{key}: distant frames (5s/45s/95s) look nearly identical (min mean RGB diff={min_diff:.4f})"
        )
        diffs_summary.append(f"{key}={min_diff:.3f}")

    # Verify snowboard jumps are genuinely rare and timed to musical transitions (not frequent periodic loops)
    sb = SCENE_MAP["snowboard"](seed=42)
    sb.ensure_size(100, 32)
    sb.on_enter()
    sb_jumps = 0
    was_air = False
    sb_dt = 1.0 / 30.0
    for i in range(int(120.0 / sb_dt)):
        tm = Telemetry.synthetic(i * sb_dt, genre=sb.default_genre)
        sb.update(sb_dt, tm)
        in_air = getattr(sb, "trick_banner_t", 0.0) > 0.0 or getattr(sb, "cam_air_lift", 0.0) > 0.15
        if in_air and not was_air:
            sb_jumps += 1
        was_air = in_air
    sb.on_exit()
    assert 1 <= sb_jumps <= 6, f"snowboard jump rate out of rare music-timed band: {sb_jumps} jumps in 120s"
    print(f"  [ok] procedural variety (t=5s/45s/95s min RGB diff): {', '.join(diffs_summary)}; snowboard {sb_jumps} jumps/120s")


class FakeTerminal:
    """In-memory Terminal double for headless App interaction fuzzing.

    `on_read(n)` is called before key batch `n` is handed out, when the frame of batch `n - 1` is finished."""

    def __init__(self, key_batches: list[list[str]], size=(120, 36), on_read=None):
        self._batches = list(key_batches)
        self._size = size
        self._on_read = on_read
        self.reads = 0
        self.frames: list[str] = []

    def size(self) -> tuple[int, int]:
        return self._size

    def read_keys(self, timeout: float = 0.0) -> list[str]:
        if self._on_read is not None:
            self._on_read(self.reads)
        self.reads += 1
        if self._batches:
            batch = self._batches.pop(0)
            # Special resize directive in our script
            out = []
            for item in batch:
                if item.startswith("__RESIZE__:"):
                    w_s, h_s = item.split(":")[1].split("x")
                    self._size = (int(w_s), int(h_s))
                else:
                    out.append(item)
            return out
        return ["q"]

    def write(self, data: str | bytes):
        if isinstance(data, bytes):
            data = data.decode("utf-8", errors="replace")
        self.frames.append(data)


@contextlib.contextmanager
def _fake_clock():
    """Swap the clocks the App reads for one that moves on at every call, so each key batch gets one frame."""
    clock = [1700000000.0]

    def fake_time() -> float:
        clock[0] += 1.0 / 30.0
        return clock[0]

    def fake_perf() -> float:
        clock[0] += 1.0 / 25.0
        return clock[0]

    real = time.time, time.perf_counter, time.monotonic
    time.time, time.perf_counter, time.monotonic = fake_time, fake_perf, fake_perf
    try:
        yield
    finally:
        time.time, time.perf_counter, time.monotonic = real


@contextlib.contextmanager
def _no_sound_players():
    """Leave nothing but an empty directory on PATH: an engine that got started would find no player to run."""
    empty = Path(_TMP_XDG.name) / "no_players"
    empty.mkdir(exist_ok=True)
    real = os.environ.get("PATH", os.defpath)
    os.environ["PATH"] = str(empty)
    try:
        yield
    finally:
        os.environ["PATH"] = real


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
    ]
    for k in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "0"):
        scripted_batches.extend(([k], [], []))  # allow 0.25s fade-out to complete into each scene
    key_0_done_batch = len(scripted_batches) - 1
    scripted_batches += [
        ["right"], [], [],              # step to 11th scene (canal)
        ["v"], ["V"],                   # scene variants
        ["l"], ["1"], ["l"],            # style lock toggle + switch
        ["g"], ["G"],                   # style cycle
        ["b"], ["B"],                   # mood cycle
        ["<"], [">"], [","], ["."],     # tempo nudges (the tempo is held)
        ["/"],                          # tempo released
        ["space"], ["f"],               # drop & fill
        ["n"],                          # next track
        ["t"], ["left"], ["pgup"], ["<"], ["/"], ["esc"],
        ["r"], ["r"],                   # ascii/blocks toggle
        ["["], ["]"],                   # brightness
        ["-"], ["+"], ["M"], ["M"],     # volume & mute
        ["a"], ["a"],                   # auto-cycle toggle
        ["c"], ["C"], ["s"],            # companion talk/switch/pin
        ["i"], ["tab"], ["i"],          # HUD modes
        ["?"], [], ["esc"],             # help overlay open, draw & close
        ["m"], [], ["down"], ["right"], ["left"], ["0"], ["0"], ["R"], ["esc"],  # mixer overlay
        ["__RESIZE__:40x12"],
        ["m"], ["esc"], ["?"], ["esc"], # both overlays in a small terminal
        ["__RESIZE__:16x8"],
        [],
        ["__RESIZE__:140x44"],
        ["ctrl-l"],
        ["q"],
    ]

    with _fake_clock():
        opts = SimpleNamespace(
            no_audio=True,
            mute=False,
            no_boot=False,
            screensaver=False,
            scene="rave",
            genre=None,
            genre_variant=None,
            bpm=None,
            seed=None,
            mode="ascii",
            fps=30,
            companion="gemma",
            show_companion=True,
        )
        off_colour: list[int] = []
        visited_scenes: set[str] = set()
        scene_at_zero: list[str] = []

        def on_read(n: int):
            if n and not _colours_ok(application.cv):
                off_colour.append(n - 1)
            if application.panel is None and getattr(application, "scene", None) is not None:
                visited_scenes.add(application.scene.key)
            if n == key_0_done_batch + 1 and getattr(application, "scene", None) is not None:
                scene_at_zero.append(application.scene.key)

        fake_term = FakeTerminal(scripted_batches, size=(120, 36), on_read=on_read)
        application = app_mod.App(load_config(), load_state(), opts)
        application.run(term=fake_term)
        farewell = application.farewell()
        assert isinstance(farewell, str) and len(farewell) > 0

    assert fake_term.reads == len(scripted_batches), (
        f"the session read {fake_term.reads} key batches of {len(scripted_batches)}: it did not end at the last q"
    )
    assert not off_colour, f"colours out of [0,1] in the frames of key batches {off_colour}"
    assert set(EXPECTED_SCENES) <= visited_scenes, (
        f"keys 1..9,0 + right did not visit all 11 scenes: missing {sorted(set(EXPECTED_SCENES) - visited_scenes)}"
    )
    assert scene_at_zero == [EXPECTED_SCENES[9]], (
        f"key '0' landed on {scene_at_zero}, expected {[EXPECTED_SCENES[9]]}"
    )
    assert len(fake_term.frames) >= 20, f"App emitted too few frames: {len(fake_term.frames)}"
    assert Path(state_path()).exists(), "App shutdown did not persist state.json in temp XDG dir"
    saved = load_state()
    assert saved.get("scene") in EXPECTED_SCENES and saved.get("genre") in STYLE_TITLES, f"saved state: {saved}"
    print(f"  [ok] headless App interaction fuzzing ({len(fake_term.frames)} frames, state persisted, zero crashes)")


class FakeAudio:
    """Silent stand-in for the engine client, with the constructor and the methods of the real one.

    Every script step has a Telemetry (or None) for the App to poll; calls are logged with the step number.
    At a step that has LOST instead, the client finds its audio process gone, without an error message."""

    LOST = object()

    def __init__(self, genre="jungle", variant=0, bpm=None, volumes=None, master=0.82, muted=False,
                 backend="auto", enabled=True, seed=None):
        self.init = dict(genre=genre, variant=variant, bpm=bpm, volumes=volumes, master=master, muted=muted,
                         backend=backend, enabled=enabled, seed=seed)
        self.backend_name = "fake"
        self.error = None
        self.status = "on"
        self.plan: list[Telemetry | None] = []
        self.step = 0
        self.calls: list[tuple] = []

    def _log(self, *call):
        self.calls.append((self.step, *call))

    def start(self):
        self._log("start")

    def stop(self):
        self._log("stop")

    def poll_telemetry(self):
        telem = self.plan[self.step] if self.step < len(self.plan) else None
        if telem is self.LOST:
            self.status = "stopped"
            return None
        return telem

    def set_genre(self, genre, variant=0):
        self._log("set_genre", genre, variant)

    def set_bpm(self, bpm):
        self._log("set_bpm", bpm)

    def set_layer_volume(self, layer, val):
        self._log("set_layer_volume", layer, val)

    def set_master(self, val):
        self._log("set_master", val)

    def set_muted(self, muted):
        self._log("set_muted", muted)

    def trigger_fill(self, kind="fill"):
        self._log("trigger_fill", kind)

    def send_event(self, event, **kw):
        self._log("send_event", event, kw)


def _now_playing(rows: list[str]) -> str | None:
    """What the HUD's now-playing line shows after its NOW tag (None: the HUD has no such line)."""
    for row in rows[-2:]:
        if " NOW " in row:
            return row.split(" NOW ", 1)[1]
    return None


def test_headless_app_engine_client():
    from types import SimpleNamespace
    from junglekit import app as app_mod, ui
    from junglekit.audio import engine, harmony, styles
    from junglekit.config import load_config, load_state

    steady = Telemetry.synthetic(20.0, genre="liquid", genre_variant=1)

    def playing(bpm: float) -> Telemetry:
        return dataclasses.replace(steady, bpm=bpm, cps=bpm / 240.0)

    def one_fader(calls) -> bool:
        return len(calls) == 1 and calls[0][0] == "set_layer_volume" and calls[0][1] in STEM_KEYS

    # One step per frame: the keys, the Telemetry the engine reports, the engine calls the keys have to cause
    steps: list[tuple] = []

    def step(keys: list[str], telem: Telemetry | None, calls=()) -> int:
        steps.append((keys, telem, calls))
        return len(steps) - 1

    step([], None, [("start",)])                                # nothing to poll yet: the built-in pulse stands in
    waiting = step(["i"], None)                                 # HUD pinned

    # Every size shows every extreme telemetry under the HUD, then the mixer with all meters full
    first, later, t_zero, t_max, t_mix, t_break = _extreme_telemetries("liquid")
    soak = {"first": first, "later": later, "zero": t_zero, "max": t_max, "mix in": t_mix, "breakdown": t_break,
            "mix out": dataclasses.replace(t_mix, mix_in=False),
            "untitled": dataclasses.replace(t_max, track_title="")}
    soaked = {}
    mixers = {}
    for w, h in SIZES:
        resize = [f"__RESIZE__:{w}x{h}"]
        for name, tm in soak.items():
            soaked[step(resize, tm)] = (w, h, name, tm)
            resize = []
        mixers[step(["m"], t_max)] = (w, h)
        step(["esc"], t_max)
    for _ in range(6):
        step([], None)                                          # a stall: the last frame stays, then the pulse returns

    step(["__RESIZE__:120x36"], playing(172.0))
    free = step([], playing(172.0))
    step([">"], playing(172.0), [("set_bpm", 174.0)])           # 2 BPM up from the tempo that is playing, and held
    for _ in range(9):
        step([], playing(172.0))                                # the tag of the key fades
    held = step([], playing(172.0))                             # the mark of the hold stays
    step([], playing(174.0))                                    # the engine has arrived at the held tempo
    step([">"], playing(176.0), [("set_bpm", 176.0)])
    step(["<"], playing(174.0), [("set_bpm", 174.0)])
    step(["/"], playing(172.0), [("set_bpm", None)])            # released: the set follows its own tempo again

    step(["m"], playing(172.0))
    step(["down"], playing(172.0))                              # a row down: a stem's fader, not the master's
    moved = step(["right"], playing(172.0), one_fader)
    step(["esc"], playing(172.0))
    step([">"], playing(174.0), [("set_bpm", 174.0)])
    # A style change sends no tempo of its own and leaves the faders and the held tempo alone; so does a mood
    # change. Only "/" lets go of a tempo.
    restyled = step(["g"], playing(174.0), [("set_genre", "jungle", 1)])
    step([">"], playing(174.0), [("set_bpm", 176.0)])
    step(["b"], playing(176.0), [("set_genre", "jungle", 2)])
    step(["/"], playing(166.0), [("set_bpm", None)])

    step(["space"], playing(166.0), [("trigger_fill", "drop")])
    step(["f"], playing(166.0), [("trigger_fill", "fill")])
    step(["n"], playing(166.0), [("send_event", "next", {})])
    slider = step(["t"], playing(166.0))
    step(["9", "0", ".", "5", "enter"], playing(166.0), [("set_bpm", 90.5)])
    step(["/"], playing(166.0), [("set_bpm", None)])
    step(["M"], playing(166.0), [("set_muted", True)])
    step(["M"], playing(166.0), [("set_muted", False)])
    step(["m"], playing(166.0))
    step(["R"], playing(166.0), [("set_layer_volume", k, styles.STYLES["jungle"].volumes[k]) for k in STEM_KEYS])
    step(["esc"], playing(166.0))

    step([], FakeAudio.LOST)                                    # the audio process goes away without a word
    for _ in range(8):
        step([], None)
    stopped = step(["m"], None)                                 # the HUD and the mixer say that there is no sound
    step(["esc"], None)
    step(["q"], None, [("stop",)])

    shots: dict[int, list[str]] = {}
    seen: dict[int, tuple] = {}

    def on_read(n: int):
        if n:
            shots[n - 1] = ["".join(row) for row in application.cv.ch]
            seen[n - 1] = (_colours_ok(application.cv), application.panel, dict(application.volumes))
        audio.step = n

    with _fake_clock(), _no_sound_players():
        opts = SimpleNamespace(
            no_audio=False,
            mute=False,
            no_boot=True,
            screensaver=False,
            scene="rave",
            genre="liquid",
            genre_variant=1,
            bpm=None,
            seed=7,
            mode="blocks",
            fps=30,
            companion="neon",
            show_companion=True,
        )
        real_client = engine.AudioClient
        engine.AudioClient = FakeAudio
        try:
            application = app_mod.App(load_config(), {}, opts)
        finally:
            engine.AudioClient = real_client
        audio = application.audio
        assert isinstance(audio, FakeAudio), "the App did not build its client from junglekit.audio.engine.AudioClient"
        audio.plan = [telem for _keys, telem, _calls in steps]
        fake_term = FakeTerminal([keys for keys, _telem, _calls in steps], size=(120, 36), on_read=on_read)
        application.run(term=fake_term)

    assert fake_term.reads == len(steps), f"the session read {fake_term.reads} key batches of {len(steps)}"
    assert len(fake_term.frames) >= 20, f"App emitted too few frames: {len(fake_term.frames)}"
    off_colour = [n for n, (ok, _panel, _volumes) in seen.items() if not ok]
    assert not off_colour, f"colours out of [0,1] in the frames of steps {off_colour}"

    # The client gets the style, mood and seed of the command line, no held tempo and a fader for every stem
    init = audio.init
    assert (init["genre"], init["variant"], init["bpm"], init["seed"]) == ("liquid", 1, None, 7), init
    assert sorted(init["volumes"]) == sorted(STEM_KEYS) and not init["muted"], init

    for n, (keys, _telem, want) in enumerate(steps):
        got = [call[1:] for call in audio.calls if call[0] == n]
        ok = want(got) if callable(want) else sorted(got, key=repr) == sorted(want, key=repr)
        assert ok, f"step {n} {keys}: engine calls {got}" + ("" if callable(want) else f", expected {list(want)}")

    # Until the engine reports, the HUD says what it waits for and marks no drop
    assert "building the first track" in _now_playing(shots[waiting]), f"start-up line: {shots[waiting][-2:]}"
    assert "DROP!" not in shots[waiting][0], f"a drop before the first track: {shots[waiting][0]!r}"

    # Now-playing line: track · SECTION bar/bars · key · chord, cut from the right; "outgoing » incoming" in a mix
    for n, (w, h, name, tm) in soaked.items():
        if w < 80 or h < 16:
            continue
        at = f"{w}x{h}, {name} telemetry"
        shown = _now_playing(shots[n])
        assert shown is not None, f"{at}: the HUD has no now-playing line"
        if not tm.track_title:
            assert tm.pattern_text[:HEAD] in shown, f"{at}: no fallback to pattern_text in {shown!r}"
        elif tm.mix_title:
            front, back = (tm.track_title, tm.mix_title) if tm.mix_in else (tm.mix_title, tm.track_title)
            assert front[:HEAD] in shown, f"{at}: {shown!r}"
            if w >= 240:
                assert re.search(re.escape(front[:HEAD]) + ".* » " + re.escape(back[:HEAD]), shown), f"{at}: {shown!r}"
        else:
            assert tm.track_title[:HEAD] in shown, f"{at}: {shown!r}"
            chord = harmony.NOTE_NAMES[tm.chord_root_midi % 12] + tm.chord_quality
            if w >= 240:
                for part in (tm.section.upper(), tm.key_name, chord):
                    assert part in shown, f"{at}: {part!r} not in {shown!r}"
            if w >= 240 and name == "max":
                assert shown.rstrip().endswith("BRK BAS KEY PAD FX"), f"{at}: no layer tags in {shown!r}"
            if w >= 140 and name in ("first", "later"):
                count = f"{tm.section_bar + 1:02d}/{tm.section_bars:02d}"
                line = SEP.join((tm.track_title, f"{tm.section.upper()} {count}", tm.key_name, chord))
                assert line in shown, f"{at}: {line!r} not in {shown!r}"

    # The mixer names every stem
    for n, (w, h) in mixers.items():
        if w >= 140:
            missing = [label for label in STEM_LABELS.values() if not any(label in row for row in shots[n])]
            assert seen[n][1] == "mixer" and not missing, f"{w}x{h}: the mixer does not show {missing}"

    # A held tempo is marked in the HUD: the same telemetry gives other HUD rows than without the hold
    assert [shots[held][y] for y in (0, -2, -1)] != [shots[free][y] for y in (0, -2, -1)], "a held tempo is not marked"
    assert seen[slider][1] == "tempo" and any("TEMPO" in row for row in shots[slider])
    assert seen[moved][2] != seen[moved - 1][2], "the mixer did not move a fader"
    assert seen[restyled][2] == seen[moved][2], "a style change moved the faders"

    # Without its audio process the App goes on with the built-in pulse and names the fault
    assert "♪ err" in shots[stopped][0], f"no error badge in {shots[stopped][0]!r}"
    assert any("no sound: the audio process stopped" in row for row in shots[stopped]), "the mixer names no fault"
    assert steady.track_title[:HEAD] not in _now_playing(shots[stopped]), "the last live track is still shown"
    assert ("Audio output", "the audio process stopped") in ui.boot_lines(application), "the start-up list names no fault"

    saved = load_state()
    assert (saved.get("genre"), saved.get("genre_variant")) == ("jungle", 2), f"saved state: {saved}"
    print(f"  [ok] headless App with an engine client ({len(steps)} frames, {len(soaked)} of them soaking the HUD, "
          f"{len(audio.calls)} engine calls)")


def test_app_restarts_audio():
    """An audio process that dies is started again after a pause, by the same client and so in the same set; one
    that dies again at once waits longer the next time, and the HUD says that the audio restarted once the sound
    is back."""
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.audio import engine
    from junglekit.config import load_config

    steady = Telemetry.synthetic(20.0, genre="liquid", genre_variant=1)

    class Dying(FakeAudio):
        """After each start its audio process plays for the number of frames in ``lives``, then dies without a
        word, as one that the system killed would."""
        lives = (12, 0, 1 << 30)

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.proc, self.left, self.starts, self.deaths = None, 0, [], []

        def start(self):
            super().start()
            self.proc, self.status = object(), "starting"
            self.left = self.lives[min(len(self.starts), len(self.lives) - 1)]
            self.starts.append(time.time())

        def poll_telemetry(self):
            if self.proc is None:
                return None
            if self.left <= 0:
                self.proc, self.status = None, "stopped"
                self.deaths.append(time.time())
                return None
            self.left -= 1
            self.status = "on"
            return steady

    shots: dict[int, list[str]] = {}
    third: list[int] = []

    def on_read(n: int):
        if n:
            shots[n - 1] = ["".join(row) for row in application.cv.ch]
        if len(audio.starts) == 3 and not third:
            third.append(n)
        if third and n >= third[0] + 30:
            application.running = False         # the scene is played out

    with _fake_clock(), _no_sound_players():
        opts = SimpleNamespace(no_audio=False, mute=False, no_boot=True, screensaver=False, scene="rave",
                               genre="liquid", genre_variant=1, bpm=None, seed=11, mode="blocks", fps=30,
                               companion="neon", show_companion=True)
        real_client = engine.AudioClient
        engine.AudioClient = Dying
        try:
            application = app_mod.App(load_config(), {}, opts)
        finally:
            engine.AudioClient = real_client
        audio = application.audio
        fake_term = FakeTerminal([[] for _ in range(600)], size=(120, 36), on_read=on_read)
        application.run(term=fake_term)

    starts, deaths = audio.starts, audio.deaths
    assert len(starts) == 3 and len(deaths) == 2, f"{len(starts)} starts, {len(deaths)} deaths in {fake_term.reads} frames"
    assert [c[1:] for c in audio.calls].count(("start",)) == 3 and audio.init["seed"] == 11, audio.calls
    pauses = [b - a for a, b in zip(deaths, starts[1:])]
    assert 1.8 <= pauses[0] <= 3.0, f"started again {pauses[0]:.2f} s after it died"
    assert 4.8 <= pauses[1] <= 6.0, f"a process that died again at once was started again after {pauses[1]:.2f} s"
    back = [n for n, rows in shots.items() if n >= third[0] and any("AUDIO RESTARTED" in row for row in rows)]
    assert back, "the HUD never says that the audio restarted"
    assert not any("AUDIO RESTARTED" in row for n, rows in shots.items() if n < third[0] for row in rows), \
        "the HUD says that the audio restarted before it has sound"
    print(f"  [ok] app restarts audio (started again {pauses[0]:.1f} s after it died, {pauses[1]:.1f} s after it died "
          f"again at once, the same set, 'AUDIO RESTARTED' when the sound is back; {fake_term.reads} frames)")


def test_tempo_at_start():
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.audio import styles
    from junglekit.config import DEFAULTS, load_state

    low, high = styles.TEMPO_HOLD

    def start(cli=None, config=0.0, state=None):
        opts = SimpleNamespace(no_audio=True, no_boot=True, scene="rave", bpm=cli)
        return app_mod.App({**DEFAULTS, "bpm": config}, state or {}, opts)

    # The command line goes before config.toml, 0 follows the set, and a tempo to hold is brought into
    # the range the engine holds one in
    asked = {(None, 0.0): None, (None, 170.0): 170.0, (150.0, 170.0): 150.0, (0.0, 170.0): None,
             (90.0, 0.0): 90.0, (None, 240.0): 240.0, (float("nan"), 0.0): None,
             (1.0, 0.0): low, (None, 480.0): high, (None, 56.125): 56.125}
    for (cli, config), hold in asked.items():
        application = start(cli, config)
        assert application.tempo_hold == hold, f"--bpm {cli}, config bpm {config}: holds {application.tempo_hold}"
        assert application.telem.bpm == (hold or styles.STYLES["jungle"].default_bpm + styles.MOODS[0].bpm_offset)

    from junglekit import ui
    from junglekit.term import parse_keys
    a = start()
    a.on_key("t", 0)
    for w, h in ((32, 10), (48, 14), (100, 30)):
        a.cv = Canvas(w, h)
        ui.draw_tempo(a.cv, a)
        x, y, width = ui.tempo_rail(a.cv)
        for action, col, target in ((0, x, low), (32, x + width - 1, high)):
            for k in parse_keys(f"\x1b[<{action};{col+1};{y+1}M"):
                a.on_key(k, 0)
            assert a.tempo_hold == target
    for k in ("left", "pgdn", "<"):
        a.on_key(k, 0)
    assert a.tempo_hold == high - 11.1
    for k in ("9", "9", ".", "5", "esc"):
        a.on_key(k, 0)
    assert a.tempo_hold == high - 11.1 and a.panel is None

    # A hold lasts for the session at most: the next start goes by config.toml again
    with _fake_clock():
        application = start(config=170.0)
        application.run(term=FakeTerminal([[">"], ["q"]]))
    assert application.tempo_hold == 172.0, application.tempo_hold
    saved = load_state()
    assert "tempo_hold" not in saved, f"saved state: {saved}"
    assert start(config=170.0, state=saved).tempo_hold == 170.0 and start(state=saved).tempo_hold is None
    print(f"  [ok] tempo at start ({len(asked)} pairs of --bpm and config bpm, a hold is not saved)")


def test_style_and_set_at_start():
    from types import SimpleNamespace
    from junglekit import app as app_mod, ui
    from junglekit.__main__ import build_parser, pick_style
    from junglekit.audio import engine, styles
    from junglekit.config import DEFAULTS, load_state

    def start(state=None, config=None, audio=False, **cli):
        opts = SimpleNamespace(**{**cli, "no_audio": not audio, "no_boot": True})
        return app_mod.App({**DEFAULTS, **(config or {})}, state or {}, opts)

    # A style asked for wins, then a scene asked for brings its own (unless the style is locked); otherwise the
    # set comes back in the style it was left in, and a first start plays Atmospheric
    left = {"scene": "rave", "genre": "atmospheric"}
    cases = [
        ({}, {}, {}, "atmospheric"),
        (left, {}, {}, "atmospheric"),
        (left, {}, {"scene": "kart"}, "breakcore"),
        (left, {"start_scene": "kart"}, {}, "breakcore"),
        ({"scene": "band", "genre": "phonk"}, {}, {}, "phonk"),
        ({"scene": "band", "genre": "phonk", "genre_lock": True}, {}, {}, "phonk"),
        ({**left, "genre_lock": True}, {}, {"scene": "kart"}, "atmospheric"),
        (left, {"start_genre": "liquid"}, {"scene": "kart"}, "liquid"),
        (left, {"start_genre": "liquid"}, {"genre": "drill"}, "drill"),
    ]
    for state, config, cli, want in cases:
        got = start(state, config, **cli).genre
        assert got == want, f"state {state}, config {config}, command line {cli}: starts in {got}, not {want}"

    # A session that changed the style twice comes back in the style it was left in, not in its scene's
    order = list(styles.STYLE_ORDER)
    with _fake_clock():
        application = start({"scene": "band", "genre": "atmospheric"})
        application.run(term=FakeTerminal([["g"], ["g"], ["q"]]))
    want = order[(order.index("atmospheric") + 2) % len(order)]
    assert application.genre == want != SCENES[application.scene_idx].default_genre, application.genre
    assert start(load_state()).genre == want, f"saved state {load_state()}"

    # The set number is the engine's seed: the one given with --seed, or a short one of the app's own. The boot
    # screen and the help page show it, and the farewell gives the command that plays the set again from its
    # first track, in the style, mood and held tempo it began with, whatever the saved state and config.toml say.
    starts = [({}, {"seed": 48213, "genre": "liquid", "genre_variant": 2, "bpm": 170.0}, 48213),
              ({}, {}, None),
              ({"bpm": 170.0}, {"bpm": 0.0}, None)]
    with _no_sound_players():
        real_client = engine.AudioClient
        engine.AudioClient = FakeAudio
        try:
            sets = [(start(audio=True, config=config, **cli), config, asked) for config, cli, asked in starts]
        finally:
            engine.AudioClient = real_client
    for application, config, asked in sets:
        n = application.audio.init["seed"]
        assert type(n) is int and (n == asked if asked is not None else 1 <= n <= 999_999), f"set {n}"
        boot = dict(ui.boot_lines(application))
        assert str(n) in boot.get("Set number", "") and len(boot["Set number"]) <= 47, f"boot screen: {boot}"
        cv = Canvas(120, 36)
        ui.draw_help(cv, application)
        assert any(f"--seed {n}" in "".join(row) for row in cv.ch), f"the help page does not show set {n}"
        began = (application.genre, application.genre_variant, application.tempo_hold)
        assert began[2] == application.audio.init["bpm"], began
        application.cycle_genre(1)
        application.cycle_genre_variant(1)
        text = re.sub(r"\x1b\[[0-9;]*m", "", application.farewell())
        found = re.search(r"\bjunglekit (--seed .*) plays it again", text)
        assert found, f"the farewell does not say how to hear set {n} again: {text!r}"
        args = vars(build_parser().parse_args(found.group(1).split()))
        left_in = {"scene": "christmas", "genre": application.genre, "genre_variant": application.genre_variant}
        again = start(left_in, config, **args)
        assert (again.audio_enabled, args["seed"]) == (False, n), found.group(0)
        assert (again.genre, again.genre_variant, again.tempo_hold) == began, f"{found.group(0)} after {left_in}"
    assert "--seed" not in start().farewell(), "a session without sound names a set"
    print(f"  [ok] style and set at start ({len(cases)} starts, a session's style comes back, "
          f"{len(sets)} sets shown and replayable)")


def test_audio_waits_with_its_set():
    """While the audio process waits for a sound server or deals with a stalled player, the set waits where it
    was, and the HUD keeps naming what it was playing; once the process is gone, the built-in pulse sketches a set
    of its own again."""
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.audio import engine
    from junglekit.config import load_config

    class Waiting(FakeAudio):
        """An audio process that is there and sends nothing: it waits for a player."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.proc = object()

        def poll_telemetry(self):
            return None

    opts = SimpleNamespace(no_audio=False, mute=False, no_boot=True, screensaver=False, scene="rave",
                           genre="liquid", genre_variant=1, bpm=None, seed=3, mode="ascii", fps=30,
                           companion="neon", show_companion=False)
    with _no_sound_players():
        real_client = engine.AudioClient
        engine.AudioClient = Waiting
        try:
            application = app_mod.App(load_config(), {}, opts)
        finally:
            engine.AudioClient = real_client
    audio = application.audio
    live = dataclasses.replace(Telemetry.synthetic(20.0, genre="liquid", genre_variant=1),
                               track_title="Held Over The Gap", key_name="F minor", section="drop 1")
    application._live, application._live_at = live, 100.0
    now = 102.0                             # well past the grace of the last live telemetry
    for word in (engine.WAITING, "paplay is not taking audio", "paplay stopped taking audio - restarting"):
        audio.error, audio.status = word, "error: " + word
        application._update_telemetry(now)
        shown = (application.telem.track_title, application.telem.key_name, application.telem.section)
        assert shown == ("Held Over The Gap", "F minor", "drop 1"), f"while the UI says {word!r}, the HUD shows {shown}"
        now += 1.0
    audio.proc = None                       # the process died: there is no set left to hold
    audio.error = "audio process killed (signal 9, see audio.log)"
    audio.status = "error: " + audio.error
    application._update_telemetry(now)
    assert application.telem.track_title != "Held Over The Gap", "a dead audio process still names its last track"
    print("  [ok] audio waits with its set (the last live track stays named while a process waits for a player)")


def test_restarted_audio_begins_anew():
    """An audio process that the App starts again after a death begins the set anew: while it starts and while it
    waits for a sound server, the HUD names no track of the dead process but says that the first one is being built."""
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.audio import engine
    from junglekit.config import load_config

    class Restarting(FakeAudio):
        """An audio process that sends nothing; a start makes a new one."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.proc = object()

        def start(self):
            super().start()
            self.proc, self.error, self.status = object(), None, "starting"

        def poll_telemetry(self):
            return None

    opts = SimpleNamespace(no_audio=False, mute=False, no_boot=True, screensaver=False, scene="rave",
                           genre="liquid", genre_variant=1, bpm=None, seed=3, mode="ascii", fps=30,
                           companion="neon", show_companion=False)
    with _no_sound_players():
        real_client = engine.AudioClient
        engine.AudioClient = Restarting
        try:
            application = app_mod.App(load_config(), {}, opts)
        finally:
            engine.AudioClient = real_client
    audio = application.audio
    application._audio_restarts, application._audio_due = 0, None                 # as run() sets them
    application._audio_restarted = application._audio_back = None
    live = dataclasses.replace(Telemetry.synthetic(20.0, genre="liquid", genre_variant=1),
                               track_title="Gone With The Process", key_name="F minor", section="drop 1")
    application._live, application._live_at = live, 100.0
    audio.proc, audio.error = None, "audio process killed (signal 9, see audio.log)"
    audio.status = "error: " + audio.error
    now = 101.0
    while not any(call[1:] == ("start",) for call in audio.calls) and now < 200.0:
        application._keep_audio(now)
        now += 0.5
    assert any(call[1:] == ("start",) for call in audio.calls), "the App never started the audio process again"
    for word in (None, engine.WAITING):     # the new process starts, then waits for a sound server
        audio.error = word
        audio.status = "starting" if word is None else "error: " + word
        application._update_telemetry(now)
        shown = (application.telem.track_title, application.telem.pattern_text)
        assert shown == ("", "building the first track"), f"after a restart, while the UI says {word!r}: {shown}"
        now += 1.0
    print("  [ok] restarted audio begins anew (no track of the dead process is named while the new one starts or "
          "waits)")


def test_audio_engine_load_failure():
    """An audio engine that cannot be loaded (a broken module after an update, a missing library) is named in a
    word that fits the boot screen's row and points to audio.log, which holds the traceback."""
    from types import SimpleNamespace
    from junglekit import app as app_mod, ui
    from junglekit.config import DEFAULTS

    logp = Path(os.environ["XDG_CACHE_HOME"]) / "junglekit" / "audio.log"
    before = logp.read_text() if logp.exists() else ""
    name = "junglekit.audio.engine"
    kept = sys.modules.get(name)
    sys.modules[name] = None                # the import fails as that of a broken module would
    try:
        application = app_mod.App(dict(DEFAULTS), {}, SimpleNamespace(no_audio=False, no_boot=True, scene="rave",
                                                                       seed=4))
    finally:
        if kept is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = kept
    word = application.audio_error
    assert application.audio is None and word, f"no word about the audio engine: {word!r}"
    assert len(word) <= 47 and word.endswith("(see audio.log)"), f"{word!r} ({len(word)} characters)"
    assert ("Audio output", word) in ui.boot_lines(application), ui.boot_lines(application)
    log = logp.read_text()[len(before):] if logp.exists() else ""
    stamp = log[:11]
    assert len(stamp) == 11 and stamp[0] == "[" and stamp[3] == stamp[6] == ":" and stamp[9:] == "] ", log
    assert "Traceback" in log and name in log, f"audio.log does not say why the engine failed to load:\n{log}"
    print(f"  [ok] audio engine load failure ({word!r}, {len(word)} characters; the traceback is in audio.log)")


def test_replay_tempo():
    """The farewell's command holds the very tempo the set began with, however many digits it has."""
    from types import SimpleNamespace
    from junglekit import app as app_mod
    from junglekit.__main__ import build_parser
    from junglekit.config import DEFAULTS

    def start(**cli):
        return app_mod.App(dict(DEFAULTS), {}, SimpleNamespace(**{**cli, "no_audio": True, "no_boot": True}))

    for bpm in (150.0, 172.5, 171.33333, 170.0 + 1.0 / 3.0):
        first = start(bpm=bpm, seed=9, scene="rave")
        cmd = first.replay_command()
        again = start(**vars(build_parser().parse_args(cmd.split()[1:])))
        assert again.tempo_hold == first.tempo_hold == bpm, f"{cmd!r} holds {again.tempo_hold!r}, not {bpm!r}"
    print(f"  [ok] replay tempo (the command holds {cmd.rsplit(' ', 1)[1]} BPM again)")


def test_cli_smoke():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    py = sys.executable

    for args in (
        [py, "-m", "junglekit", "--version"],
        [py, "-m", "junglekit", "--init-config"],
    ):
        res = subprocess.run(args, capture_output=True, text=True, env=env, timeout=20)
        assert res.returncode == 0, f"CLI {' '.join(args)} failed ({res.returncode}): {res.stderr}"

    # --list shows every style with its title and home tempo, the three moods and the stems
    res_list = subprocess.run([py, "-m", "junglekit", "--list"], capture_output=True, text=True, env=env, timeout=20)
    assert res_list.returncode == 0, f"CLI --list failed ({res_list.returncode}): {res_list.stderr}"
    rows = [line.split() for line in res_list.stdout.splitlines()]
    for idx, key in enumerate(EXPECTED_SCENES, start=1):
        assert any(len(row) >= 2 and row[0] == f"{idx}." and row[1] == key for row in rows), (
            f"--list missing scene {idx}. {key}:\n{res_list.stdout}"
        )
    for removed in ("breakmatrix", "reactor", "canopy", "skyline", "highway"):
        assert removed not in res_list.stdout, f"--list still references removed scene {removed!r}:\n{res_list.stdout}"
    for key, title in STYLE_TITLES.items():
        assert any(row[:2] == [key, title] and f"{GENRE_DEFAULT_BPMS[key]:.0f}" in row for row in rows), (
            f"--list has no row for the style {key} ({title}, {GENRE_DEFAULT_BPMS[key]:.0f} BPM):\n{res_list.stdout}"
        )
    for label in MOOD_LABELS:
        assert any(label in row for row in rows), f"--list does not show the mood {label}:\n{res_list.stdout}"
    for key, label in STEM_LABELS.items():
        assert [key, *label.split()] in rows, f"--list does not show the stem {key} as {label}:\n{res_list.stdout}"

    res_help = subprocess.run([py, "-m", "junglekit", "--help"], capture_output=True, text=True, env=env, timeout=20)
    assert res_help.returncode == 0 and "--seed" in res_help.stdout, f"CLI --help failed: {res_help.stderr}"

    # Verify bin/junglekit launcher works directly
    launcher = ROOT / "bin" / "junglekit"
    assert launcher.exists(), "bin/junglekit missing"
    res_bin = subprocess.run([str(launcher), "--version"], capture_output=True, text=True, env=env, timeout=20)
    assert res_bin.returncode == 0, f"bin/junglekit --version failed: {res_bin.stderr}"

    # Verify --snapshot (a bare scene, and one under the HUD) and --export-audio into temp dir
    for name, extra in (("smoke_snap.png", ["--mode", "blocks"]), ("smoke_hud.png", ["--hud"])):
        snap_path = Path(_TMP_XDG.name) / name
        res_snap = subprocess.run(
            [
                py, "-m", "junglekit",
                "--snapshot", "rave",
                "--out", str(snap_path),
                "--size", "100x32",
                "--at", "2.0",
                *extra,
            ],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )
        assert res_snap.returncode == 0 and snap_path.exists(), (
            f"--snapshot {' '.join(extra)} failed ({res_snap.returncode}): {res_snap.stderr}"
        )

    # The sound cache of this run is empty, so the export builds its sounds first: a few seconds on
    # several cores, several times that on a single one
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
        timeout=120,
    )
    assert res_wav.returncode == 0 and wav_path.exists(), (
        f"--export-audio failed ({res_wav.returncode}): {res_wav.stderr}"
    )
    with wave.open(str(wav_path), "rb") as wf:
        shape = (wf.getnchannels(), wf.getsampwidth(), wf.getframerate())
        assert shape == (2, 2, 48000) and wf.getnframes() >= 0.03 * 60 * 48000, (
            f"--export-audio wrote {wf.getnframes()} frames of {shape}"
        )
    print("  [ok] CLI smoke (--version, --list, --help, --init-config, bin/junglekit, --snapshot, --export-audio)")


def main() -> int:
    print("Running fuzz.py ...")
    try:
        test_synthetic_telemetry()
        test_scene_registry_and_soak()
        test_scene_performance()
        test_memory_budget()
        test_procedural_variety()
        test_headless_app_fuzz()
        test_headless_app_engine_client()
        test_app_restarts_audio()
        test_tempo_at_start()
        test_style_and_set_at_start()
        test_audio_waits_with_its_set()
        test_restarted_audio_begins_anew()
        test_audio_engine_load_failure()
        test_replay_tempo()
        test_cli_smoke()
        print("ALL fuzz TESTS PASSED")
        return 0
    finally:
        _TMP_XDG.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
