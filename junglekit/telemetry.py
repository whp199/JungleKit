# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio-to-visual real-time telemetry contract and deterministic synthetic fallback."""

from dataclasses import dataclass, field
import math

import numpy as np


GENRE_DEFAULT_BPMS = {
    "liquid": 174.0,
    "jungle": 166.0,
    "breakcore": 196.0,
    "phonk": 134.0,
    "atmospheric": 170.0,
    "drill": 182.0,
}

_SYNTH_PATTERNS = {
    "liquid": "twostep:0 ~ [twostep:2 twostep:3] twostep:4 ~ twostep:5 [twostep:6 ~] twostep:7",
    "jungle": "amen:0 amen:1 [amen:2 amen:3] amen:4 [amen:5*2] amen:6 <amen:7 amen:3>",
    "breakcore": "amen:0*2 [amen:4*4] amen:2 [amen:7/2 amen:5*3] ~ [amen:3*4]",
    "phonk": "cb:0 ~ cb:3 cb:0 ~ cb:5 [cb:6 cb:5] cb:3",
    "atmospheric": "apache:0 ~ apache:2 [~ apache:3] apache:4 ~ apache:6 [apache:7 ~]",
    "drill": "think:0 [think:1*3] ~ think:4 [think:5 think:2*2] think:6 [think:7*2]",
}

_SYNTH_CHORDS = {
    "liquid": ((53, "maj9"), (52, "min9"), (50, "min9"), (48, "maj9")),
    "jungle": ((48, "min7"), (48, "min7"), (46, "min7"), (51, "maj7")),
    "breakcore": ((45, "min"), (46, "dim"), (48, "min"), (44, "phryg")),
    "phonk": ((41, "phryg"), (41, "min"), (42, "maj"), (40, "phryg")),
    "atmospheric": ((50, "min11"), (55, "maj9"), (53, "maj9"), (48, "sus2")),
    "drill": ((45, "min9"), (50, "min7"), (47, "dim7"), (48, "maj7")),
}

_SYNTH_BASS_NOTES = {
    "liquid": (41, 41, 40, 38, 36, 38, 40, 43),
    "jungle": (36, 36, 36, 43, 34, 34, 39, 36),
    "breakcore": (33, 45, 34, 33, 36, 32, 33, 40),
    "phonk": (29, 29, 30, 29, 36, 34, 30, 29),
    "atmospheric": (38, 38, 43, 41, 36, 38, 40, 38),
    "drill": (33, 45, 38, 33, 35, 36, 40, 33),
}

_SYNTH_LEAD_NOTES = {
    "liquid": (65, 69, 72, 76, 74, 72, 69, 67),
    "jungle": (60, 63, 67, 70, 67, 63, 65, 62),
    "breakcore": (69, 70, 72, 76, 81, 70, 69, 64),
    "phonk": (72, 72, 75, 72, 77, 78, 77, 75),  # iconic cowbell Phrygian riff
    "atmospheric": (69, 74, 76, 81, 79, 76, 74, 72),
    "drill": (69, 72, 76, 79, 74, 71, 69, 67),
}


def _midi_hz(note):
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def _pulse_env(phase, hits, decay):
    """Exponential envelope from the nearest preceding hit in [0, 1)."""
    best = 99.0
    for h in hits:
        d = (phase - h) % 1.0
        if d < best:
            best = d
    return math.exp(-best / max(1e-4, decay))


def _token_spans(text):
    spans = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            i += 1
        spans.append((start, i))
    return spans


@dataclass
class Telemetry:
    """Real-time audio telemetry streamed from the audio engine to visual scenes."""

    # Timing
    bpm: float = 170.0
    cps: float = 170.0 / 240.0
    cycle: float = 0.0
    cycle_phase: float = 0.0
    beat_index: int = 0
    beat_phase: float = 0.0
    bar_index: int = 0
    phrase_phase: float = 0.0

    # Per-stem envelopes (0..1) and hit counters
    kick_env: float = 0.0
    kick_hits: int = 0
    snare_env: float = 0.0
    snare_hits: int = 0
    hat_env: float = 0.0
    break_env: float = 0.0
    break_slice_idx: int = 0
    break_slice_count: int = 8
    break_speed: float = 1.0
    break_reversed: bool = False
    sub_env: float = 0.0
    bass_env: float = 0.0
    bass_pitch_hz: float = 55.0
    lead_env: float = 0.0
    lead_pitch_hz: float = 540.0
    pad_env: float = 0.0
    chord_root_midi: int = 53
    chord_quality: str = "min9"
    fx_env: float = 0.0

    # Spectral & scope arrays
    fft_bands: np.ndarray = field(default_factory=lambda: np.zeros(16, dtype=np.float32))
    fft_peaks: np.ndarray = field(default_factory=lambda: np.zeros(16, dtype=np.float32))
    waveform: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    l_rms: float = 0.0
    r_rms: float = 0.0
    stereo_width: float = 0.0

    # Dynamics & live pattern state
    energy: float = 0.0
    flux: float = 0.0
    chaos: float = 0.0
    is_drop: bool = False
    is_breakdown: bool = False
    genre: str = "jungle"
    genre_variant: int = 0
    pattern_text: str = ""
    active_spans: tuple[tuple[int, int], ...] = ()
    active_layers: tuple[str, ...] = ()

    # Now playing ("" / 0 = unknown)
    track_title: str = ""
    track_index: int = 0          # tracks since the start of the set (a change = a new track)
    section: str = ""             # "intro", "drop 1", "breakdown" ...
    section_bar: int = 0          # 0-based bar inside the section
    section_bars: int = 0         # length of the section in bars (0 = open-ended)
    key_name: str = ""            # "D minor"
    mix_title: str = ""           # the other track while two are in the mix
    mix_in: bool = False          # True: ``mix_title`` is coming in; False: it is on its way out

    @classmethod
    def synthetic(cls, t: float, genre: str = "jungle", bpm: float | None = None,
                  genre_variant: int = 0) -> "Telemetry":
        """Deterministic reactive telemetry for --no-audio and --snapshot."""
        g = genre if genre in GENRE_DEFAULT_BPMS else "jungle"
        bpm_val = float(bpm) if bpm is not None and bpm > 0 else GENRE_DEFAULT_BPMS[g]
        cps = bpm_val / 240.0
        t = max(0.0, float(t))
        cycle = t * cps
        bar_index = int(math.floor(cycle))
        cycle_phase = cycle - bar_index
        beat_pos = cycle_phase * 4.0
        beat_index = int(math.floor(beat_pos)) % 4
        beat_phase = beat_pos - math.floor(beat_pos)
        phrase_phase = (cycle % 16.0) / 16.0
        phrase_bar = bar_index % 16

        # Bars 0..11 active groove/drop, 12..14 atmospheric breakdown, 15 buildup
        is_breakdown = phrase_bar in (12, 13, 14)
        is_buildup = phrase_bar == 15
        is_drop = (not is_breakdown) and (phrase_bar in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11))

        # Genre-tailored rhythmic hits per 1-bar cycle
        if g == "phonk":
            kick_pos = (0.0, 0.375, 0.75)
            snare_pos = (0.5,)
            hat_pos = (0.0, 0.125, 0.25, 0.333, 0.416, 0.5, 0.625, 0.75, 0.8125, 0.875, 0.9375)
            lead_pos = (0.0, 0.1875, 0.375, 0.5, 0.6875, 0.8125, 0.875)
            slice_count = 8
        elif g == "breakcore":
            kick_pos = (0.0, 0.25, 0.4375, 0.625, 0.75, 0.9375)
            snare_pos = (0.125, 0.3125, 0.5, 0.6875, 0.78125, 0.84375, 0.90625)
            hat_pos = tuple(k / 16.0 for k in range(16))
            lead_pos = (0.0, 0.375, 0.625)
            slice_count = 16
        elif g == "drill":
            kick_pos = (0.0, 0.1875, 0.5625, 0.8125)
            snare_pos = (0.25, 0.4375, 0.6875, 0.875, 0.9375)
            hat_pos = tuple(k / 12.0 for k in range(12))
            lead_pos = (0.0, 0.25, 0.5, 0.75)
            slice_count = 16
        elif g in ("liquid", "atmospheric"):
            kick_pos = (0.0, 0.625)
            snare_pos = (0.25, 0.75)
            hat_pos = tuple(k / 8.0 for k in range(8))
            lead_pos = (0.0, 0.375, 0.75)
            slice_count = 8
        else:  # jungle
            kick_pos = (0.0, 0.125, 0.625)
            snare_pos = (0.25, 0.5625, 0.75, 0.9375)
            hat_pos = tuple(k / 8.0 for k in range(8))
            lead_pos = (0.0, 0.5)
            slice_count = 8

        drum_scale = 0.25 if is_breakdown else (0.75 if is_buildup else 1.0)
        kick_env = _pulse_env(cycle_phase, kick_pos, 0.085) * drum_scale
        snare_env = _pulse_env(cycle_phase, snare_pos, 0.065) * (1.0 if is_buildup else drum_scale)
        if is_buildup:
            snare_env = max(snare_env, _pulse_env(cycle_phase, tuple(k / 16.0 for k in range(16)), 0.03) * 0.9)
        hat_env = _pulse_env(cycle_phase, hat_pos, 0.032) * (0.45 if is_breakdown else 0.92)
        break_env = min(1.0, max(kick_env * 0.85, snare_env * 0.95, hat_env * 0.6))

        kick_hits = bar_index * len(kick_pos) + sum(1 for p in kick_pos if p <= cycle_phase)
        snare_hits = bar_index * len(snare_pos) + sum(1 for p in snare_pos if p <= cycle_phase)

        # Break slicing dynamics
        raw_step = int(cycle_phase * slice_count) % slice_count
        if g == "breakcore":
            break_slice_idx = (raw_step * 5 + bar_index * 3 + genre_variant * 2) % slice_count
            break_reversed = ((bar_index + raw_step) % 5 == 0)
            break_speed = 1.0 + 0.35 * math.sin(cycle * 3.1) + (0.45 if raw_step >= slice_count - 4 else 0.0)
            if break_reversed:
                break_speed = -abs(break_speed)
        elif g == "jungle":
            break_slice_idx = (raw_step + (bar_index % 4) * 2) % slice_count
            break_reversed = (phrase_bar % 4 == 3 and raw_step >= 6)
            break_speed = -1.12 if break_reversed else (1.12 if (raw_step in (4, 5) and bar_index % 2 == 1) else 1.06)
        elif g == "drill":
            break_slice_idx = (raw_step * 3 + bar_index) % slice_count
            break_reversed = (raw_step % 7 == 6)
            break_speed = -1.15 if break_reversed else 1.0 + 0.18 * math.cos(cycle * 2.0)
        else:
            break_slice_idx = raw_step
            break_reversed = False
            break_speed = 1.0

        # Bass, sub, lead, pad, fx
        bass_notes = _SYNTH_BASS_NOTES[g]
        bass_step = int(cycle * 2.0) % len(bass_notes)
        bass_pitch_hz = _midi_hz(bass_notes[bass_step])
        sub_env = (0.38 + 0.58 * _pulse_env(cycle_phase, (0.0, 0.5), 0.24)) * (0.35 if is_breakdown else 1.0)
        bass_env = (0.32 + 0.65 * _pulse_env(cycle_phase, (0.0, 0.25, 0.625), 0.16)) * (0.35 if is_breakdown else 1.0)

        lead_notes = _SYNTH_LEAD_NOTES[g]
        lead_step = int(cycle * 4.0) % len(lead_notes)
        lead_pitch_hz = _midi_hz(lead_notes[lead_step])
        if g == "phonk":
            lead_pitch_hz = 540.0 * (2.0 ** ((lead_notes[lead_step] - 72.0) / 12.0))
        lead_env = _pulse_env(cycle_phase, lead_pos, 0.09 if g == "phonk" else 0.16)
        if g in ("liquid", "atmospheric"):
            lead_env *= 0.85

        chords = _SYNTH_CHORDS[g]
        chord_root_midi, chord_quality = chords[(bar_index // 2) % len(chords)]
        pad_base = 0.78 if g in ("liquid", "atmospheric") else (0.45 if g == "jungle" else 0.30)
        if is_breakdown:
            pad_base = min(1.0, pad_base + 0.35)
        pad_env = pad_base * (0.72 + 0.28 * math.sin(cycle * 0.75 + 0.4))

        # Dub siren / riser FX
        fx_env = 0.0
        if is_buildup:
            fx_env = 0.2 + 0.8 * cycle_phase
        elif g in ("jungle", "breakcore") and (bar_index % 4 == 3):
            fx_env = 0.65 * (0.5 + 0.5 * math.sin(cycle_phase * math.tau * 3.0)) * (1.0 - cycle_phase * 0.5)
        elif g == "atmospheric":
            fx_env = 0.25 * (0.5 + 0.5 * math.sin(t * 0.6))

        # 16-band log-spaced spectrum shaped from active stems
        b_idx = np.arange(16, dtype=np.float32)
        bands = np.zeros(16, dtype=np.float32)
        bands += sub_env * np.exp(-0.5 * ((b_idx - 1.0) / 1.4) ** 2) * 0.95
        bands += kick_env * np.exp(-0.5 * ((b_idx - 2.2) / 1.6) ** 2) * 0.90
        bands += bass_env * np.exp(-0.5 * ((b_idx - 4.0) / 2.0) ** 2) * 0.78
        bands += snare_env * np.exp(-0.5 * ((b_idx - 7.5) / 2.6) ** 2) * 0.88
        bands += lead_env * np.exp(-0.5 * ((b_idx - 9.5) / 1.8) ** 2) * 0.72
        bands += pad_env * np.exp(-0.5 * ((b_idx - 6.5) / 3.4) ** 2) * 0.48
        bands += hat_env * np.exp(-0.5 * ((b_idx - 13.5) / 1.9) ** 2) * 0.82
        bands += fx_env * np.exp(-0.5 * ((b_idx - (6.0 + 6.0 * cycle_phase)) / 1.5) ** 2) * 0.65
        ripple = 0.05 * np.sin(b_idx * 1.7 + t * 11.0)
        bands = np.clip(bands + ripple, 0.02, 1.0).astype(np.float32)
        peaks = np.clip(bands + 0.09 + 0.04 * np.cos(b_idx * 0.9 + t * 4.0), bands, 1.0).astype(np.float32)

        # 64-sample composite audio waveform
        s_t = np.linspace(0.0, 1.0, 64, dtype=np.float32)
        wf = (
            sub_env * 0.48 * np.sin(math.tau * (1.0 * s_t + t * 3.1))
            + bass_env * 0.28 * np.sin(math.tau * (2.5 * s_t + t * 5.7))
            + lead_env * 0.24 * np.sin(math.tau * (6.0 * s_t + t * 13.3))
            + snare_env * 0.22 * np.sin(math.tau * (17.0 * s_t + t * 37.0)) * np.cos(math.tau * 3.0 * s_t)
            + hat_env * 0.12 * np.sin(math.tau * (29.0 * s_t + t * 53.0))
        )
        wf = np.tanh(wf * 1.4).astype(np.float32)

        # Dynamics
        energy = float(np.clip(
            0.28 * kick_env + 0.24 * snare_env + 0.22 * bass_env + 0.14 * lead_env + 0.12 * pad_env + 0.15 * hat_env,
            0.0, 1.0))
        flux = float(np.clip(abs(kick_env - 0.35) * 0.6 + snare_env * 0.7 + hat_env * 0.35, 0.0, 1.0))
        base_chaos = {"liquid": 0.18, "atmospheric": 0.14, "phonk": 0.36, "jungle": 0.54,
                      "drill": 0.76, "breakcore": 0.88}[g]
        chaos = float(np.clip(base_chaos * (0.35 if is_breakdown else 1.0) + 0.16 * snare_env, 0.0, 1.0))

        pan_mod = 0.14 * math.sin(t * 2.3) + (0.22 * math.sin(t * 7.1) if g in ("breakcore", "drill") else 0.0)
        l_rms = float(np.clip(energy * (0.85 - pan_mod), 0.0, 1.0))
        r_rms = float(np.clip(energy * (0.85 + pan_mod), 0.0, 1.0))
        stereo_width = float(np.clip(0.35 + 0.45 * abs(pan_mod) * 3.0 + 0.25 * pad_env, 0.0, 1.0))

        pat = _SYNTH_PATTERNS[g]
        spans = _token_spans(pat)
        active_spans = (spans[int(cycle_phase * len(spans)) % len(spans)],) if spans else ()
        layers = ["breaks", "kick", "bass", "lead", "pad"]
        if fx_env > 0.15:
            layers.append("fx")
        if g == "phonk":
            layers.append("grit")

        return cls(
            bpm=bpm_val,
            cps=cps,
            cycle=cycle,
            cycle_phase=cycle_phase,
            beat_index=beat_index,
            beat_phase=beat_phase,
            bar_index=bar_index,
            phrase_phase=phrase_phase,
            kick_env=float(kick_env),
            kick_hits=int(kick_hits),
            snare_env=float(snare_env),
            snare_hits=int(snare_hits),
            hat_env=float(hat_env),
            break_env=float(break_env),
            break_slice_idx=int(break_slice_idx),
            break_slice_count=int(slice_count),
            break_speed=float(break_speed),
            break_reversed=bool(break_reversed),
            sub_env=float(sub_env),
            bass_env=float(bass_env),
            bass_pitch_hz=float(bass_pitch_hz),
            lead_env=float(lead_env),
            lead_pitch_hz=float(lead_pitch_hz),
            pad_env=float(pad_env),
            chord_root_midi=int(chord_root_midi),
            chord_quality=str(chord_quality),
            fx_env=float(fx_env),
            fft_bands=bands,
            fft_peaks=peaks,
            waveform=wf,
            l_rms=l_rms,
            r_rms=r_rms,
            stereo_width=stereo_width,
            energy=energy,
            flux=flux,
            chaos=chaos,
            is_drop=bool(is_drop),
            is_breakdown=bool(is_breakdown),
            genre=g,
            genre_variant=int(genre_variant),
            pattern_text=pat,
            active_spans=active_spans,
            active_layers=tuple(layers),
        )
