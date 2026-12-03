# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline deterministic DSP, genre preset, WAV export, and engine verification.

Run with: python3 -I tests/audio_check.py
"""
from __future__ import annotations

import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.audio import engine, presets
from junglekit.telemetry import Telemetry


EXPECTED_GENRES = ["liquid", "jungle", "breakcore", "phonk", "atmospheric", "drill"]
EXPECTED_LAYERS = {"breaks", "kick", "bass", "lead", "pad", "fx", "grit"}


def _get_genre_map() -> dict:
    g = presets.GENRES
    if isinstance(g, dict):
        return g
    # Ordered list of preset objects/dicts
    out = {}
    for item in g:
        key = item["key"] if isinstance(item, dict) else getattr(item, "key", None)
        assert key, f"Genre entry missing key: {item!r}"
        out[key] = item
    return out


def _spectral_profile(audio: np.ndarray, sr: int = 48000) -> dict[str, float]:
    mono = 0.5 * (audio[0] + audio[1])
    n = len(mono)
    win = np.hanning(n).astype(np.float32)
    spec = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    power = spec * spec + 1e-18
    total = float(power.sum())
    low = float(power[freqs < 180.0].sum()) / total
    mid = float(power[(freqs >= 180.0) & (freqs < 2500.0)].sum()) / total
    high = float(power[freqs >= 2500.0].sum()) / total
    centroid = float((freqs * spec).sum() / (spec.sum() + 1e-12))

    # Short-window RMS variance (captures rhythmic punch / breakcore bursts)
    hop = sr // 20  # 50ms windows
    trimmed = mono[: (n // hop) * hop].reshape(-1, hop)
    env = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    env_cv = float(env.std() / (env.mean() + 1e-9))
    return {
        "low": low,
        "mid": mid,
        "high": high,
        "centroid": centroid,
        "env_cv": env_cv,
    }


def test_presets_registry():
    gmap = _get_genre_map()
    for key in EXPECTED_GENRES:
        assert key in gmap, f"Missing expected genre {key!r} in presets.GENRES (got {list(gmap)})"
        g = gmap[key]
        title = g["title"] if isinstance(g, dict) else getattr(g, "title", None)
        subtitle = g["subtitle"] if isinstance(g, dict) else getattr(g, "subtitle", None)
        bpm = g["default_bpm"] if isinstance(g, dict) else getattr(g, "default_bpm", None)
        variants = g["variants"] if isinstance(g, dict) else getattr(g, "variants", None)
        assert title and subtitle, f"Genre {key!r} missing title/subtitle"
        assert 90 <= float(bpm) <= 240, f"Genre {key!r} unusual BPM: {bpm}"
        if variants is not None:
            assert len(variants) >= 3, f"Genre {key!r} should have >=3 variants, got {len(variants)}"
    print(f"  [ok] presets registry has all {len(EXPECTED_GENRES)} genres & variants")


def test_render_all_genres_and_variants():
    profiles: dict[str, dict[str, float]] = {}
    bpms: dict[str, float] = {}

    for genre in EXPECTED_GENRES:
        for variant in (0, 1, 2):
            secs = 4.0 if variant == 0 else 2.5
            t0 = time.perf_counter()
            audio, telems = engine.render_audio_array(seconds=secs, genre=genre, variant=variant, seed=42)
            elapsed = time.perf_counter() - t0
            rt_ratio = elapsed / secs

            assert isinstance(audio, np.ndarray), f"{genre}/v{variant}: audio not ndarray"
            assert audio.ndim == 2 and audio.shape[0] == 2, f"{genre}/v{variant}: expected (2, N), got {audio.shape}"
            assert audio.dtype in (np.float32, np.float64), f"{genre}/v{variant}: unexpected dtype {audio.dtype}"
            assert abs(audio.shape[1] - int(secs * 48000)) <= 4096, (
                f"{genre}/v{variant}: unexpected sample count {audio.shape[1]} for {secs}s"
            )
            assert np.all(np.isfinite(audio)), f"{genre}/v{variant}: NaN or Inf detected in audio!"

            rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
            peak = float(np.max(np.abs(audio)))
            dc = float(np.abs(np.mean(audio)))
            clipped_frac = float(np.mean(np.abs(audio) >= 0.999))
            stereo_diff = float(np.sqrt(np.mean((audio[0] - audio[1]) ** 2)))

            assert rms > 0.015, f"{genre}/v{variant}: audio nearly silent (rms={rms:.5f})"
            assert rms < 0.72, f"{genre}/v{variant}: audio over-compressed / square-wave hot (rms={rms:.3f})"
            assert peak <= 1.02, f"{genre}/v{variant}: audio exceeds headroom (peak={peak:.4f})"
            assert clipped_frac < 0.005, (
                f"{genre}/v{variant}: flat digital clipping ({clipped_frac*100:.2f}% samples >= 0.999)"
            )
            assert dc < 0.02, f"{genre}/v{variant}: excessive DC offset ({dc:.4f})"
            assert rt_ratio < 0.5, (
                f"{genre}/v{variant}: too slow ({rt_ratio:.3f}x realtime, limit <0.50x)"
            )

            # Telemetry checks
            assert telems and len(telems) >= 10, f"{genre}/v{variant}: too few telemetry snapshots ({len(telems)})"
            assert all(isinstance(tm, Telemetry) for tm in telems), f"{genre}/v{variant}: non-Telemetry entries"
            cycles = [tm.cycle for tm in telems]
            assert cycles[-1] > cycles[0], f"{genre}/v{variant}: telemetry cycle did not advance"
            for tm in telems:
                assert tm.fft_bands.shape == (16,) and np.all(np.isfinite(tm.fft_bands))
                assert tm.fft_peaks.shape == (16,) and np.all(np.isfinite(tm.fft_peaks))
                assert tm.waveform.shape == (64,) and np.all(np.isfinite(tm.waveform))
                assert -1.05 <= float(tm.waveform.min()) and float(tm.waveform.max()) <= 1.05
                assert 0.0 <= float(tm.fft_bands.min()) and float(tm.fft_bands.max()) <= 1.05
            max_fft = max(float(tm.fft_bands.max()) for tm in telems)
            max_wave = max(float(np.max(np.abs(tm.waveform))) for tm in telems)
            max_energy = max(float(tm.energy) for tm in telems)
            assert max_fft > 0.05, f"{genre}/v{variant}: telemetry fft_bands stayed near zero"
            assert max_wave > 0.05, f"{genre}/v{variant}: telemetry waveform stayed near zero"
            assert max_energy > 0.05, f"{genre}/v{variant}: telemetry energy stayed near zero"

            if variant == 0:
                prof = _spectral_profile(audio)
                profiles[genre] = prof
                bpms[genre] = float(telems[-1].bpm)
                print(
                    f"  [ok] {genre:11s} v0: rms={rms:.3f} peak={peak:.3f} clip={clipped_frac*100:.3f}% "
                    f"stereo={stereo_diff:.3f} rt={rt_ratio:.3f}x bpm={bpms[genre]:.0f} "
                    f"centroid={prof['centroid']:.0f}Hz low/mid/hi={prof['low']:.2f}/{prof['mid']:.2f}/{prof['high']:.2f}"
                )

    # Distinctness across genres: BPMs and spectral profiles must not all collapse
    assert len(set(round(b) for b in bpms.values())) >= 5, f"Genre BPMs not distinct: {bpms}"
    centroids = [p["centroid"] for p in profiles.values()]
    assert max(centroids) - min(centroids) > 120.0, f"Genre spectral centroids too uniform: {centroids}"
    lows = [p["low"] for p in profiles.values()]
    assert max(lows) - min(lows) > 0.05, f"Genre low-end balance too uniform: {lows}"

    # Determinism check
    a1, _ = engine.render_audio_array(seconds=1.5, genre="jungle", variant=0, seed=99)
    a2, _ = engine.render_audio_array(seconds=1.5, genre="jungle", variant=0, seed=99)
    assert np.allclose(a1, a2, atol=1e-6), "render_audio_array is not deterministic for identical seed!"
    print("  [ok] deterministic seeding & distinct genre profiles verified")


def test_render_wav():
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "jungle_test.wav"
        progress_calls: list[float] = []
        engine.render_wav(
            str(wav_path),
            genre="phonk",
            variant=0,
            minutes=0.05,  # 3 seconds
            seed=42,
            progress_cb=lambda p: progress_calls.append(float(p)),
        )
        assert wav_path.exists(), "render_wav did not write output file"
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 2, f"Expected stereo WAV, got {wf.getnchannels()} ch"
            assert wf.getsampwidth() == 2, f"Expected 16-bit PCM WAV, got width={wf.getsampwidth()}"
            assert wf.getframerate() == 48000, f"Expected 48000Hz WAV, got {wf.getframerate()}"
            nframes = wf.getnframes()
            assert abs(nframes - int(0.05 * 60 * 48000)) <= 4096, f"Unexpected WAV frame count {nframes}"
            raw = wf.readframes(nframes)
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(pcm * pcm)))
        assert rms > 0.015, f"Exported WAV is silent (rms={rms:.5f})"
        print(f"  [ok] render_wav valid 48kHz 16-bit stereo PCM (frames={nframes}, rms={rms:.3f})")


def test_live_pattern_and_fill_controls():
    # Test live Mixer/Engine state transitions without requiring live audio hardware
    # Prefer testing via direct engine/mixer object if exposed, and also AudioClient API surface.
    assert hasattr(engine, "AudioClient"), "engine.AudioClient missing"

    # Check if an offline/in-process synth engine class exists for direct block stepping
    # (e.g., JungleMixer / SynthEngine / AudioEngine), and verify set_pattern + trigger_fill
    tested_direct = False
    for cls_name in ("AudioEngine", "JungleEngine", "SynthEngine", "Mixer", "JungleMixer"):
        cls = getattr(engine, cls_name, None)
        if cls is not None and callable(cls):
            try:
                inst = cls(genre="jungle", variant=0, seed=42)
            except TypeError:
                continue
            if hasattr(inst, "render_block") and hasattr(inst, "set_pattern"):
                # Normal block
                blk1 = inst.render_block()
                arr1 = blk1[0] if isinstance(blk1, tuple) else blk1
                assert np.all(np.isfinite(arr1))
                # Valid live pattern update
                inst.set_pattern("breaks", "amen:0*2 [~ amen:3] | fast 2")
                err_ok = getattr(inst, "pattern_error", None)
                assert not err_ok, f"Valid pattern produced error: {err_ok}"
                blk2 = inst.render_block()
                arr2 = blk2[0] if isinstance(blk2, tuple) else blk2
                assert np.all(np.isfinite(arr2))
                # Invalid pattern -> graceful error, zero crash, audio keeps rendering!
                inst.set_pattern("breaks", "[[[unclosed broken (((")
                err_bad = getattr(inst, "pattern_error", None)
                assert err_bad, "Invalid pattern did not report pattern_error"
                blk3 = inst.render_block()
                arr3 = blk3[0] if isinstance(blk3, tuple) else blk3
                assert np.all(np.isfinite(arr3))
                # Recovery on valid pattern
                inst.set_pattern("breaks", "amen:0 amen:2")
                assert not getattr(inst, "pattern_error", None), "pattern_error did not clear on valid pattern"
                # Trigger fills
                if hasattr(inst, "trigger_fill"):
                    for kind in ("fill", "rush", "drop"):
                        inst.trigger_fill(kind)
                        for _ in range(8):
                            b = inst.render_block()
                            a = b[0] if isinstance(b, tuple) else b
                            assert np.all(np.isfinite(a)), f"NaN after trigger_fill({kind!r})"
                tested_direct = True
                print(f"  [ok] live set_pattern, syntax-error recovery & trigger_fill on {cls_name}")
                break

    # Verify AudioClient contract methods exist
    required_methods = [
        "start", "stop", "set_genre", "set_bpm", "set_layer_volume",
        "set_master", "set_muted", "set_pattern", "reset_patterns",
        "trigger_fill", "send_event", "poll_telemetry",
    ]
    for m in required_methods:
        assert hasattr(engine.AudioClient, m), f"AudioClient missing method {m!r}"
    if not tested_direct:
        print("  [note] AudioClient contract methods verified (no direct in-process mixer class tested)")


def main() -> int:
    print("Running audio_check.py ...")
    test_presets_registry()
    test_render_all_genres_and_variants()
    test_render_wav()
    test_live_pattern_and_fill_controls()
    print("ALL audio_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
