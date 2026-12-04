# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio-to-visual real-time telemetry contract and deterministic synthetic fallback."""

from dataclasses import dataclass, field
import math

import numpy as np


# Home tempo of each style, in step with junglekit.audio.styles.STYLES.
GENRE_DEFAULT_BPMS = {
    "atmospheric": 166.0,
    "liquid": 172.0,
    "jungle": 164.0,
    "breakcore": 170.0,
    "phonk": 160.0,
    "drill": 172.0,
}

# Tempo offset of the three moods (Focus, Cruise, Rave).
_SYNTH_MOOD_BPMS = (-2.0, 0.0, 2.0)

_NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")

# A synthetic track lasts four 16-bar phrases, each with a drop of its own name; the next track is in
# the mix during the last 8 bars.
_SYNTH_TRACK_BARS = 64
_SYNTH_MIX_BARS = 8
_SYNTH_DROP_NAMES = ("drop 1", "drop 1b", "drop 2", "drop 2b")

# Invented track titles per style, each with the pitch class of its minor key (A .. D).
_SYNTH_TRACKS = {
    "atmospheric": (("Glass Lanterns", 9), ("Lilac Estuary", 2), ("Weightless Rooms", 11),
                    ("Pastel Orbit", 0), ("Paper Lagoon", 10), ("Morning Sounding", 1)),
    "liquid": (("Amber Balcony", 0), ("Velvet Quarter", 9), ("Late Sketch", 2),
               ("Loose Avenue", 10), ("Quiet Standard", 11), ("Smoked Corner", 1)),
    "jungle": (("Buried Lagoon", 10), ("Strange Reef", 0), ("Rain Archive", 9),
               ("Hollow Swell", 1), ("Outer Canopy", 2), ("Deep Lantern", 11)),
    "breakcore": (("Buried Cipher", 11), ("Brushed Algebra", 9), ("Second Sketch", 0),
                  ("Crooked Metronome", 10), ("Half Archive", 2), ("Rimshot Atlas", 1)),
    "phonk": (("Half Tunnel", 9), ("Slow Aperture", 0), ("Dub Stairwell", 10),
              ("Molasses Signal", 2), ("Low Sounding", 11), ("Warped Reel", 1)),
    "drill": (("Sodium Overpass", 10), ("Dim Transit", 9), ("Cold Forecourt", 0),
              ("Vacant Escalator", 11), ("Tarmac Halo", 1), ("Last Windows", 2)),
}

# Drum loop per style in 16th steps: length in bars, accented kicks, accented snares, ghost snares, hats.
_SYNTH_DRUMS = {
    # spacious two-step
    "atmospheric": (1, (0, 10), (4, 12), (), (0, 2, 4, 6, 8, 10, 12, 14)),
    # the same two-step kept rolling by ghost notes
    "liquid": (1, (0, 10), (4, 12), (7, 9, 15), (0, 2, 4, 6, 8, 10, 12, 14)),
    # busier chopped break
    "jungle": (1, (0, 2, 10), (4, 9, 12, 15), (7, 13), (0, 2, 4, 6, 8, 10, 12, 14)),
    # two-bar drumfunk edit, the most intricate of the six
    "breakcore": (2, (0, 6, 10, 13, 16, 19, 26, 27), (4, 7, 12, 15, 20, 25, 28, 30, 31), (9, 14, 22, 23, 29),
                  tuple(range(32))),
    # half-time: snare on beat 3, kick pick-ups, rolling 16th hats
    "phonk": (1, (0, 7, 14), (8,), (5, 13), tuple(range(16))),
    # dark, sparse two-step with off-beat hats
    "drill": (1, (0, 10), (4, 12), (), (2, 6, 10, 14)),
}

# Source slice per 16th step of the half-time chop: kick slices on 1 and as pick-ups, the snare slice on 3.
_SYNTH_HALFTIME_SLICES = (0, 0, 6, 6, 8, 8, 6, 2, 4, 4, 4, 4, 6, 6, 2, 2)

# Chord loop per style: bars per chord, then four chords as (semitones above the tonic, quality).
_SYNTH_CHORDS = {
    "atmospheric": (4, ((0, "m9"), (8, "maj9"), (10, "sus2"), (5, "m11"))),
    "liquid": (2, ((0, "m9"), (3, "maj9"), (8, "maj9"), (7, "m7"))),
    "jungle": (2, ((0, "m9"), (0, "m9"), (10, "sus2"), (8, "maj9"))),
    "breakcore": (2, ((0, "m11"), (0, "m11"), (10, "sus2"), (0, "sus4"))),
    "phonk": (2, ((0, "m7"), (0, "m7"), (5, "m9"), (10, "sus2"))),
    "drill": (2, ((0, "m9"), (0, "m11"), (8, "maj9"), (7, "sus4"))),
}

# Bass line per style in semitones above the chord root: two notes per bar over four bars.
_SYNTH_BASS_NOTES = {
    "atmospheric": (0, 0, 0, 0, 0, 0, 7, 0),
    "liquid": (0, 0, 7, 10, 0, 0, 7, 3),
    "jungle": (0, 0, 0, 7, 0, 0, 3, 0),
    "breakcore": (0, 0, 0, 0, 0, 10, 0, 7),
    "phonk": (0, 0, 0, 7, 0, 0, 10, 7),
    "drill": (0, 0, 0, 7, 0, 0, 12, 10),
}

# Lead line per style: onsets in 16th steps of a bar, envelope decay in bars, peak level, and the melody
# in semitones above the tonic of the octave A3 .. G#4 (four notes per bar over two bars).
_SYNTH_LEADS = {
    # bells
    "atmospheric": ((0, 6, 12), 0.16, 0.85, (12, 19, 14, 15, 12, 10, 14, 7)),
    # jazzy keys
    "liquid": ((0, 3, 6, 12), 0.16, 0.85, (15, 14, 12, 10, 12, 15, 19, 17)),
    # pad stabs
    "jungle": ((0, 8), 0.16, 1.0, (12, 15, 12, 10, 12, 15, 17, 15)),
    # a short motif over sparse harmony
    "breakcore": ((0, 6, 10), 0.16, 1.0, (7, 12, 14, 12, 7, 10, 12, 14)),
    # dub stabs and their echoes
    "phonk": ((0, 3, 6, 8, 11, 13, 14), 0.09, 1.0, (12, 12, 15, 12, 10, 10, 14, 12)),
    # cold plucks
    "drill": ((0, 3, 8, 11), 0.16, 1.0, (12, 15, 14, 12, 19, 15, 14, 10)),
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


@dataclass
class Telemetry:
    """Real-time audio telemetry streamed from the audio engine to visual scenes."""

    # Timing
    bpm: float = 166.0
    cps: float = 166.0 / 240.0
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
    break_slice_count: int = 16
    break_speed: float = 1.0
    break_reversed: bool = False
    sub_env: float = 0.0
    bass_env: float = 0.0
    bass_pitch_hz: float = 55.0
    lead_env: float = 0.0
    lead_pitch_hz: float = 440.0
    pad_env: float = 0.0
    chord_root_midi: int = 57
    chord_quality: str = "m9"
    fx_env: float = 0.0

    # Spectral & scope arrays
    fft_bands: np.ndarray = field(default_factory=lambda: np.zeros(16, dtype=np.float32))
    fft_peaks: np.ndarray = field(default_factory=lambda: np.zeros(16, dtype=np.float32))
    waveform: np.ndarray = field(default_factory=lambda: np.zeros(64, dtype=np.float32))
    l_rms: float = 0.0
    r_rms: float = 0.0
    stereo_width: float = 0.0

    # Dynamics & arrangement state
    energy: float = 0.0
    flux: float = 0.0
    chaos: float = 0.0
    is_drop: bool = False
    is_breakdown: bool = False
    genre: str = "atmospheric"
    genre_variant: int = 0
    pattern_text: str = ""        # one-line now-playing text for displays that do not build their own
    active_spans: tuple[tuple[int, int], ...] = ()   # (start, end) character ranges of it to highlight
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
    def synthetic(cls, t: float, genre: str = "atmospheric", bpm: float | None = None,
                  genre_variant: int = 0) -> "Telemetry":
        """Deterministic reactive telemetry for --no-audio and --snapshot.

        A sketch of the set the engine plays: 64-bar tracks with their own title and minor key, made of
        16-bar phrases (a 12-bar drop, a 3-bar breakdown, a 1-bar build), the next title in the mix
        during the last 8 bars.  The style picks the drums, chords, bass and lead, the mood the tempo
        offset and which title comes first.
        """
        g = genre if genre in GENRE_DEFAULT_BPMS else "atmospheric"
        variant = int(genre_variant) % len(_SYNTH_MOOD_BPMS)
        if bpm is not None and bpm > 0:
            bpm_val = float(bpm)
        else:
            bpm_val = GENRE_DEFAULT_BPMS[g] + _SYNTH_MOOD_BPMS[variant]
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

        # Bars 0..11 drop, 12..14 breakdown, 15 build
        is_breakdown = phrase_bar in (12, 13, 14)
        is_buildup = phrase_bar == 15
        is_drop = phrase_bar < 12

        # Track, key and section
        tracks = _SYNTH_TRACKS[g]
        track_index, track_bar = divmod(bar_index, _SYNTH_TRACK_BARS)
        track_slot = (track_index + 2 * variant) % len(tracks)
        track_title, tonic = tracks[track_slot]
        key_name = f"{_NOTE_NAMES[tonic]} minor"
        mix_in = track_bar >= _SYNTH_TRACK_BARS - _SYNTH_MIX_BARS
        mix_title = tracks[(track_slot + 1) % len(tracks)][0] if mix_in else ""
        phrase = track_bar // 16
        if is_drop:
            section, section_bar, section_bars = _SYNTH_DROP_NAMES[phrase], phrase_bar, 12
        elif is_breakdown:
            last_phrase = phrase == len(_SYNTH_DROP_NAMES) - 1
            section, section_bar, section_bars = ("outro" if last_phrase else "breakdown"), phrase_bar - 12, 3
        else:
            section, section_bar, section_bars = "build", 0, 1

        # Style-tailored drum loop; ghost snares stay under the accent thresholds and are not counted
        loop_bars, kick_steps, snare_steps, ghost_steps, hat_steps = _SYNTH_DRUMS[g]
        loop_steps = 16.0 * loop_bars
        loop_phase = ((bar_index % loop_bars) + cycle_phase) / loop_bars
        kick_pos = tuple(s / loop_steps for s in kick_steps)
        snare_pos = tuple(s / loop_steps for s in snare_steps)
        ghost_pos = tuple(s / loop_steps for s in ghost_steps)
        hat_pos = tuple(s / loop_steps for s in hat_steps)

        drum_scale = 0.25 if is_breakdown else (0.75 if is_buildup else 1.0)
        snare_scale = 1.0 if is_buildup else drum_scale
        kick_env = _pulse_env(loop_phase, kick_pos, 0.085 / loop_bars) * drum_scale
        snare_env = _pulse_env(loop_phase, snare_pos, 0.065 / loop_bars) * snare_scale
        if ghost_pos:
            snare_env = max(snare_env, _pulse_env(loop_phase, ghost_pos, 0.065 / loop_bars) * 0.45 * snare_scale)
        if is_buildup:
            snare_env = max(snare_env, _pulse_env(cycle_phase, tuple(k / 16.0 for k in range(16)), 0.03) * 0.9)
        hat_env = _pulse_env(loop_phase, hat_pos, 0.032 / loop_bars) * (0.45 if is_breakdown else 0.92)
        break_env = min(1.0, max(kick_env * 0.85, snare_env * 0.95, hat_env * 0.6))

        loops_done = bar_index // loop_bars
        kick_hits = loops_done * len(kick_pos) + sum(1 for p in kick_pos if p <= loop_phase)
        snare_hits = loops_done * len(snare_pos) + sum(1 for p in snare_pos if p <= loop_phase)

        # Break slicing dynamics (16 slices per bar, the source slice is reported)
        slice_count = 16
        raw_step = int(cycle_phase * slice_count) % slice_count
        if g == "breakcore":
            # every 16th jumps to another slice; one eighth in five plays backwards
            break_slice_idx = (raw_step * 5 + bar_index * 3 + variant * 2) % slice_count
            break_reversed = ((bar_index + raw_step // 2) % 5 == 0)
            break_speed = 1.0 + 0.35 * math.sin(cycle * 3.1) + (0.45 if raw_step >= slice_count - 4 else 0.0)
            if break_reversed:
                break_speed = -abs(break_speed)
        elif g == "jungle":
            # the playhead starts one beat later every bar; the last beat of every fourth bar is reversed
            break_slice_idx = (raw_step + (bar_index % 4) * 4) % slice_count
            break_reversed = (phrase_bar % 4 == 3 and raw_step >= 12)
            break_speed = -1.12 if break_reversed else (1.12 if (8 <= raw_step < 12 and bar_index % 2 == 1) else 1.06)
        elif g == "phonk":
            # half-time chop, every slice pitched down a fourth
            break_slice_idx = _SYNTH_HALFTIME_SLICES[raw_step]
            break_reversed = False
            break_speed = 0.75
        else:
            break_slice_idx = raw_step
            break_reversed = False
            break_speed = 1.0

        # Chords, bass, sub, lead, pad
        chord_bars, chords = _SYNTH_CHORDS[g]
        chord_step, chord_quality = chords[(bar_index // chord_bars) % len(chords)]
        chord_pc = (tonic + chord_step) % 12
        chord_root_midi = 48 + chord_pc
        chord_name = f"{_NOTE_NAMES[chord_pc]}{chord_quality}"

        # The root sits in the sub octave E1 .. Eb2 and the line stays at or below A2
        bass_notes = _SYNTH_BASS_NOTES[g]
        bass_note = 28 + (chord_pc - 4) % 12 + bass_notes[int(cycle * 2.0) % len(bass_notes)]
        if bass_note > 45:
            bass_note -= 12
        bass_pitch_hz = _midi_hz(bass_note)
        sub_env = (0.38 + 0.58 * _pulse_env(cycle_phase, (0.0, 0.5), 0.24)) * (0.35 if is_breakdown else 1.0)
        bass_env = (0.32 + 0.65 * _pulse_env(cycle_phase, (0.0, 0.25, 0.625), 0.16)) * (0.35 if is_breakdown else 1.0)

        lead_steps, lead_decay, lead_level, lead_notes = _SYNTH_LEADS[g]
        lead_note = 57 + (tonic - 9) % 12 + lead_notes[int(cycle * 4.0) % len(lead_notes)]
        lead_pitch_hz = _midi_hz(lead_note)
        lead_env = _pulse_env(cycle_phase, tuple(s / 16.0 for s in lead_steps), lead_decay) * lead_level

        pad_base = {"atmospheric": 0.78, "liquid": 0.78, "jungle": 0.45, "phonk": 0.45, "drill": 0.45,
                    "breakcore": 0.30}[g]
        if is_breakdown:
            pad_base = min(1.0, pad_base + 0.35)
        pad_env = pad_base * (0.72 + 0.28 * math.sin(cycle * 0.75 + 0.4))

        # Riser in the build bar, an echo throw every fourth bar, a slow atmosphere bed
        fx_env = 0.0
        if is_buildup:
            fx_env = 0.2 + 0.8 * cycle_phase
        elif g in ("jungle", "breakcore", "phonk") and (bar_index % 4 == 3):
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

        # Dynamics; chaos follows the edit density of the break
        energy = float(np.clip(
            0.28 * kick_env + 0.24 * snare_env + 0.22 * bass_env + 0.14 * lead_env + 0.12 * pad_env + 0.15 * hat_env,
            0.0, 1.0))
        flux = float(np.clip(abs(kick_env - 0.35) * 0.6 + snare_env * 0.7 + hat_env * 0.35, 0.0, 1.0))
        base_chaos = {"atmospheric": 0.14, "liquid": 0.18, "drill": 0.22, "phonk": 0.36, "jungle": 0.54,
                      "breakcore": 0.88}[g]
        chaos = float(np.clip(base_chaos * (0.35 if is_breakdown else 1.0) + 0.16 * snare_env, 0.0, 1.0))

        # The stereo image wanders slowly; drumfunk edits and the reese bass move it faster
        pan_mod = 0.14 * math.sin(t * 2.3) + (0.22 * math.sin(t * 7.1) if g in ("breakcore", "drill") else 0.0)
        l_rms = float(np.clip(energy * (0.85 - pan_mod), 0.0, 1.0))
        r_rms = float(np.clip(energy * (0.85 + pan_mod), 0.0, 1.0))
        stereo_width = float(np.clip(0.35 + 0.45 * abs(pan_mod) * 3.0 + 0.25 * pad_env, 0.0, 1.0))

        # Stems in the mix: the kick layer and the bass drop out of the breakdown
        layers = ["breaks", "lead", "pad"] if is_breakdown else ["breaks", "kick", "bass", "lead", "pad"]
        if fx_env > 0.15:
            layers.append("fx")
        layers.append("grit")

        # One-line now-playing text
        sep = "  ·  "
        pattern_text = sep.join((track_title, section, key_name, chord_name))
        if mix_title:
            pattern_text += f"{sep}mixing into {mix_title}"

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
            genre_variant=variant,
            pattern_text=pattern_text,
            active_layers=tuple(layers),
            track_title=track_title,
            track_index=int(track_index),
            section=section,
            section_bar=int(section_bar),
            section_bars=int(section_bars),
            key_name=key_name,
            mix_title=mix_title,
            mix_in=bool(mix_in),
        )
