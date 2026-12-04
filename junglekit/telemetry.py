# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audio-to-visual real-time telemetry contract and deterministic synthetic fallback."""

from dataclasses import dataclass, field
import functools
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

# A synthetic track lasts four 16-bar phrases, each with 12 full bars of its own name, a 3-bar breakdown (the
# drums come back in its last bar) and a 1-bar build; the next track is in the mix during the last 8 bars.  In
# Focus every other phrase is a groove rather than a drop: the composer marks fewer of that mood's full
# sections as drops.
_SYNTH_TRACK_BARS = 64
_SYNTH_MIX_BARS = 8
_SYNTH_DROP_NAMES = ("drop 1", "drop 1b", "drop 2", "drop 2b")
_SYNTH_GROOVE_NAMES = ("drop 1", "groove 1", "drop 2", "groove 2")

# What plays in each kind of bar: the break (1 = as loud as in a drop), whether its kicks play, bass, sub, the
# lead (0 resting, 1 a line that rests every fourth bar, 2 held notes, 3 a line), pads and tops.  The
# breakdown loses the drums and the bass, then a drone swells under the pads; the drums return without the bass.
_SYNTH_PARTS = {
    "drop": (1.0, True, 1.0, 1.0, 1, 0.38, 1.0),
    "groove": (0.85, True, 0.85, 0.95, 0, 0.46, 1.0),
    "breakdown": (0.0, False, 0.0, 0.0, 0, 0.58, 0.0),
    "swell": (0.0, False, 0.14, 0.62, 2, 0.66, 0.0),
    "return": (1.0, True, 0.0, 0.04, 2, 0.40, 0.6),
    "build": (1.0, True, 0.0, 0.0, 3, 0.0, 0.8),
}

# Per mood: the composer's intensity of a drop, a groove, a breakdown and a build (Marks.intensity), the level
# of the tops, the chance of an echo throw at the end of a drop's eighth bar, and the chaos marks of the bars
# with breaks as (cumulative share of bars, mark): a plain bar carries 0.12 and a quarter of the mood's edit
# amount, an edited bar more.
_SYNTH_MOODS = (
    ((0.50, 0.45, 0.20, 0.40), 0.30, 0.15, ((0.76, 0.18), (0.875, 0.34), (0.94, 0.62), (1.0, 0.92))),
    ((0.70, 0.60, 0.25, 0.40), 0.44, 0.60, ((0.44, 0.23), (0.70, 0.40), (0.86, 0.70), (1.0, 0.98))),
    ((0.90, 0.75, 0.30, 0.55), 0.48, 0.75, ((0.33, 0.31), (0.44, 0.45), (0.55, 0.51), (0.79, 0.78), (1.0, 1.0))),
)

# The engine's telemetry block (1024 samples at 48 kHz) and, in step with the Meter in junglekit.audio.render,
# how its drum gates open, how long its onset pulses hold and how fast they fall (blocks held, fall per block),
# how its energy and chaos settle per block and what goes into its chaos, so that a scene gets the same shapes
# on the same scale with or without sound.  tests/audio_check.py holds these to the Meter.
_BLOCK_S = 1024 / 48000.0
_DRUM_NOW, _DRUM_FULL, _HIT_GATE = 0.05, 0.5, 0.25
_PULSES = {"kick": (2, 0.80), "snare": (2, 0.80), "hat": (1, 0.62), "lead": (1, 0.80), "fx": (2, 0.86)}
_ENERGY_SETTLE, _CHAOS_SETTLE = 0.72, 0.80
_CHAOS_NO_BREAK, _CHAOS_FLUX = 0.3, 0.14     # chaos keeps this of the mark while no break plays, adds this of the flux
_ENERGY_TAPS = tuple((1.0 - _ENERGY_SETTLE) * _ENERGY_SETTLE ** k for k in range(8))
# Which of a mood's intensities each kind of bar takes (the drums return inside the breakdown)
_SYNTH_INTENSITY_OF = {"drop": 0, "groove": 1, "breakdown": 2, "swell": 2, "return": 2, "build": 3}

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


def _since(phase, hits):
    """Distance (in loops) from the nearest preceding hit in [0, 1) to ``phase``; None without hits."""
    best = None
    for h in hits:
        d = (phase - h) % 1.0
        if best is None or d < best:
            best = d
    return best


def _onset(d, level, hold, fall):
    """The Meter's onset pulse ``d`` seconds after a hit: ``level`` in the hit's block and ``hold`` more, then
    ``fall`` per block."""
    if d is None:
        return 0.0
    n = int(d / _BLOCK_S) - hold
    return level if n <= 0 else level * fall ** n


def _decay(d, tau):
    """A follower ``d`` seconds after a hit, falling with time constant ``tau``."""
    return 0.0 if d is None else math.exp(-d / tau)


def _hash01(n, salt):
    """A fixed value in [0, 1) for bar or phrase ``n``: where the pulse's edits and throws fall."""
    x = (int(n) * 2654435761 + salt * 97531 + 12345) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return x / 4294967296.0


def _synth_kind(bar_index, variant):
    """Kind of a bar of the pulse's set: drop, groove, the three bars of the breakdown (breakdown, swell,
    return) or build."""
    phrase_bar = bar_index % 16
    if phrase_bar < 12:
        return "groove" if variant == 0 and (bar_index // 16) % 2 == 1 else "drop"
    return ("breakdown", "swell", "return", "build")[phrase_bar - 12]


def _drum_gate(level, tops=0.0):
    """The Meter's drum gate for a break playing at ``level`` (and tops at ``tops``): whole from a drop's level,
    smaller below it, shut without drums."""
    floor, peak = max(0.20 * level, 0.5 * tops), max(0.95 * level, tops)
    return min(1.0, floor / _DRUM_NOW) * min(1.0, peak / _DRUM_FULL)


def _energy(brk, kick, bass, lead, pad, intensity):
    """The Meter's energy of one block before it settles: what the break, the kick, the bass, the lead and the pads
    play, scaled by how hard the composer means the section to go (its intensity, 0..1)."""
    return min(1.0, (0.32 * brk + 0.25 * kick + 0.22 * bass + 0.14 * lead + 0.10 * pad) / 0.62
               * (0.88 + 0.22 * intensity))


def _synth_stems(cycle, g, variant, bar_s, tops_level):
    """The pulse's stem followers and drum pulses at ``cycle`` (in bars): break, kick, snare, hat, the drums'
    share of the flux, bass, sub, lead and pad."""
    bar_index = int(math.floor(cycle))
    phase = cycle - bar_index
    kind = _synth_kind(bar_index, variant)
    drums, _, bass_lv, sub_lv, lead_mode, pad_lv, tops = _SYNTH_PARTS[kind]
    if kind == "build" and variant == 0:
        pad_lv = _SYNTH_PARTS["drop"][5]        # the calm mood keeps its pads under the build
    loop_bars, kick_steps, snare_steps, ghost_steps, hat_steps = _SYNTH_DRUMS[g]
    loop_steps = 16.0 * loop_bars
    loop_phase = ((bar_index % loop_bars) + phase) / loop_bars
    loop_s = loop_bars * bar_s

    def hit(steps, need_kicks=False):
        """Seconds since the last of these hits and the level of the drums in the bar it was played in."""
        d = _since(loop_phase, tuple(s / loop_steps for s in steps))
        if d is None:
            return None, 0.0
        back = d * loop_bars - phase
        part = _SYNTH_PARTS[kind if back <= 0.0 else _synth_kind(bar_index - 1 - int(back), variant)]
        if need_kicks and not part[1]:
            return None, 0.0
        return d * loop_s, part[0]

    d_k, l_k = hit(kick_steps, True)
    d_s, l_s = hit(snare_steps)
    d_g, l_g = hit(ghost_steps)
    d_h, l_h = hit(hat_steps)
    d_q, l_q = hit(range(int(loop_steps)))      # the softer hand on the 16ths between
    # the break's follower rides on its hits and never quite falls silent while it plays
    brk = max(l_k * _decay(d_k, 0.22), l_s * _decay(d_s, 0.22), 0.6 * l_g * _decay(d_g, 0.15),
              0.45 * l_h * _decay(d_h, 0.12), 0.20 * drums)
    grit = tops * tops_level
    kick = _onset(d_k, _drum_gate(l_k), *_PULSES["kick"])
    snare = max(0.5 * brk, _onset(d_s, _drum_gate(l_s), *_PULSES["snare"]),
                _onset(d_g, 0.28 * _drum_gate(l_g), *_PULSES["snare"]))
    if kind == "build":
        # a roll of soft strokes, swelling under the accents
        roll = 0.62 * (0.30 + 0.35 * phase) * _drum_gate(drums)
        snare = max(snare, _onset((phase * 16.0 % 1.0) * bar_s / 16.0, roll, *_PULSES["snare"]))
    hat = max(0.3 * brk, _onset(d_h, 0.74 * _drum_gate(l_h, grit), *_PULSES["hat"]),
              _onset(d_q, 0.50 * _drum_gate(l_q, grit), *_PULSES["hat"]), 0.5 * grit)
    onset = max(_decay(d_k, 0.055) * l_k, _decay(d_s, 0.055) * l_s)
    flux = drums * 0.05 + 0.30 * onset + 0.10 * l_h * _decay(d_h, 0.04)

    # two bass notes a bar, each let go a little before the next; the sub follows the same notes
    note_s = 0.5 * bar_s
    d_b = (phase % 0.5) * bar_s
    gap = max(0.0, d_b - 0.83 * note_s)
    bass = bass_lv * (0.56 + 0.26 * math.exp(-d_b / 0.15)) * math.exp(-gap / 0.07)
    sub = sub_lv * (0.84 + 0.09 * math.exp(-d_b / 0.2)) * math.exp(-gap / 0.09)
    if kind in ("breakdown", "swell"):
        bass = bass_lv * (1.0 + 0.3 * math.sin(cycle * 1.7))
        sub = sub_lv * (1.0 + 0.06 * math.sin(cycle * 0.9))

    lead_steps, lead_decay, lead_level, _ = _SYNTH_LEADS[g]
    if lead_mode == 2:
        lead = 0.28 * (1.0 + 0.25 * math.sin(cycle * 2.3))
    elif lead_mode == 3 or (lead_mode == 1 and bar_index % 4 != 3):
        d_l = _since(phase, tuple(s / 16.0 for s in lead_steps))
        d_l = None if d_l is None else d_l * bar_s
        lead = max(0.66 * lead_level * _decay(d_l, lead_decay * bar_s * 1.6),
                   _onset(d_l, 0.95 * lead_level, *_PULSES["lead"]))
    else:
        lead = 0.0
    pad = pad_lv * (1.0 + (0.25 if pad_lv > 0.5 else 0.12) * math.sin(cycle * 0.75 + 0.4))
    return brk, kick, snare, hat, flux, bass, sub, lead, pad


@functools.lru_cache(maxsize=None)
def _synth_hit_table(g, variant):
    """Where the counted accents fall in two phrases of the pulse's set: per bar, the kicks' and the snares'
    places in the bar (none where the drums do not show), and how many came before the bar."""
    loop_bars, kick_steps, snare_steps, _, _ = _SYNTH_DRUMS[g]
    bars, before = [], [(0, 0)]
    for b in range(32):
        drums, kicks_on = _SYNTH_PARTS[_synth_kind(b, variant)][:2]
        shown = _drum_gate(drums) >= _HIT_GATE
        own = b % loop_bars
        kicks = tuple((s % 16) / 16.0 for s in kick_steps if s // 16 == own) if shown and kicks_on else ()
        snares = tuple((s % 16) / 16.0 for s in snare_steps if s // 16 == own) if shown else ()
        bars.append((kicks, snares))
        before.append((before[-1][0] + len(kicks), before[-1][1] + len(snares)))
    return tuple(bars), tuple(before)


def _synth_hits(bar_index, phase, g, variant):
    """Accented kicks and snares counted since the start of the set."""
    bars, before = _synth_hit_table(g, variant)
    pairs, b = divmod(bar_index, 32)
    kicks, snares = bars[b]
    return (pairs * before[32][0] + before[b][0] + sum(1 for p in kicks if p <= phase),
            pairs * before[32][1] + before[b][1] + sum(1 for p in snares if p <= phase))


@dataclass
class Telemetry:
    """Real-time audio telemetry streamed from the audio engine to visual scenes."""

    # Timing; a cycle is one bar of four beats
    bpm: float = 166.0
    cps: float = 166.0 / 240.0    # bars per second (bpm / 240)
    cycle: float = 0.0            # bars since the start of the set, with how far into the current one
    cycle_phase: float = 0.0      # how far into the current bar, 0..1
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
        16-bar phrases (12 full bars, a 3-bar breakdown, a 1-bar build), the next title in the mix during
        the last 8 bars.  The style picks the drums, chords, bass and lead; the mood the tempo offset, which
        title comes first, how hard the sections go and how much the breaks are edited.  The levels are made
        the way the Meter makes them from the engine's stems, on the same scale.
        """
        g = genre if genre in GENRE_DEFAULT_BPMS else "atmospheric"
        variant = int(genre_variant) % len(_SYNTH_MOOD_BPMS)
        if bpm is not None and bpm > 0:
            bpm_val = float(bpm)
        else:
            bpm_val = GENRE_DEFAULT_BPMS[g] + _SYNTH_MOOD_BPMS[variant]
        cps = bpm_val / 240.0
        bar_s = 1.0 / cps
        t = max(0.0, float(t))
        cycle = t * cps
        bar_index = int(math.floor(cycle))
        cycle_phase = cycle - bar_index
        beat_pos = cycle_phase * 4.0
        beat_index = int(math.floor(beat_pos)) % 4
        beat_phase = beat_pos - math.floor(beat_pos)
        phrase_phase = (cycle % 16.0) / 16.0
        phrase_bar = bar_index % 16

        # Bars 0..11 drop (or groove), 12..14 breakdown, 15 build
        kind = _synth_kind(bar_index, variant)
        is_breakdown = kind in ("breakdown", "swell", "return")
        is_drop = kind == "drop"
        intensities, tops_level, throw_chance, chaos_marks = _SYNTH_MOODS[variant]
        salt = 8 * list(GENRE_DEFAULT_BPMS).index(g)        # each style edits and throws in bars of its own

        # Track, key and section
        tracks = _SYNTH_TRACKS[g]
        track_index, track_bar = divmod(bar_index, _SYNTH_TRACK_BARS)
        track_slot = (track_index + 2 * variant) % len(tracks)
        track_title, tonic = tracks[track_slot]
        key_name = f"{_NOTE_NAMES[tonic]} minor"
        mix_in = track_bar >= _SYNTH_TRACK_BARS - _SYNTH_MIX_BARS
        mix_title = tracks[(track_slot + 1) % len(tracks)][0] if mix_in else ""
        phrase = track_bar // 16
        if phrase_bar < 12:
            names = _SYNTH_GROOVE_NAMES if variant == 0 else _SYNTH_DROP_NAMES
            section, section_bar, section_bars = names[phrase], phrase_bar, 12
        elif is_breakdown:
            last_phrase = phrase == len(_SYNTH_DROP_NAMES) - 1
            section, section_bar, section_bars = ("outro" if last_phrase else "breakdown"), phrase_bar - 12, 3
        else:
            section, section_bar, section_bars = "build", 0, 1

        # Stems and drums as the Meter shows them; only the accents of bars whose drums show are counted
        stems = _synth_stems(cycle, g, variant, bar_s, tops_level)
        break_env, kick_env, snare_env, hat_env, drum_flux, bass_env, sub_env, lead_env, pad_env = stems
        kick_hits, snare_hits = _synth_hits(bar_index, cycle_phase, g, variant)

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

        # Chords, bass and lead pitch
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
        lead_notes = _SYNTH_LEADS[g][3]
        lead_note = 57 + (tonic - 9) % 12 + lead_notes[int(cycle * 4.0) % len(lead_notes)]
        lead_pitch_hz = _midi_hz(lead_note)

        # A bed of atmosphere, swelling in the breakdown, a riser through the build and, now and then, an
        # echo throw on the last beat of a drop's eighth bar
        if kind == "build":
            fx_env = 0.12 + 0.28 * cycle_phase * cycle_phase
        elif is_breakdown:
            fx_env = 0.10 + 0.07 * math.sin(t * 0.6 + 1.0)
        else:
            fx_env = 0.145 + 0.025 * math.sin(t * 0.9)
        throw = _hash01(bar_index // 16, 7 + salt) / throw_chance
        if phrase_bar == 7 and is_drop and cycle_phase >= 0.75 and throw < 1.0:
            fx_env = max(fx_env, _onset((cycle_phase - 0.75) * bar_s, 0.68 + 0.30 * throw, *_PULSES["fx"]))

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

        # Energy as the Meter reckons it: what the stems play, scaled by how hard the composer means the
        # section to go (a track's sections go a little harder or softer than the last's), settling over a
        # few blocks
        e_max = (0.6, 0.85, 1.0)[variant]
        swing = 1.0 + 0.10 * math.sin(math.tau * track_index / 5.0)
        energy = weight = 0.0
        for k, w in enumerate(_ENERGY_TAPS):
            c = cycle - k * _BLOCK_S * cps
            if c < 0.0:
                break
            brk, kck, _, _, _, bas, _, led, pad = stems if k == 0 else _synth_stems(c, g, variant, bar_s, tops_level)
            inten = min(e_max, intensities[_SYNTH_INTENSITY_OF[_synth_kind(int(c), variant)]] * swing)
            energy += w * _energy(brk, kck, bas, led, pad, inten)
            weight += w
        energy = float(min(1.0, energy / weight))
        flux = float(min(1.0, 0.07 + drum_flux + 0.05 * lead_env))

        # Chaos: the composer's mark for the bar (how much its break is edited; a third of it while no break
        # plays) and a touch of the flux as it runs on average, settling over a few blocks
        def mark(b):
            drums = _SYNTH_PARTS[_synth_kind(b, variant)][0]
            if drums <= 0.0:
                return 0.12 * _CHAOS_NO_BREAK + _CHAOS_FLUX * 0.07
            u = _hash01(b, variant + 1 + salt)
            return next((m for share, m in chaos_marks if u < share), chaos_marks[-1][1]) + _CHAOS_FLUX * 0.19

        settle = _CHAOS_SETTLE ** (cycle_phase * bar_s / _BLOCK_S)
        chaos = float(min(1.0, mark(bar_index) + (mark(bar_index - 1) - mark(bar_index)) * settle))

        # The stereo image wanders slowly; drumfunk edits and the reese bass move it faster
        pan_mod = 0.14 * math.sin(t * 2.3) + (0.22 * math.sin(t * 7.1) if g in ("breakcore", "drill") else 0.0)
        # The level meters keep a floor from the pads and the room; the image is wide where the pads lead and
        # narrow where the kick, the sub and the break (all in the middle) carry the mix
        level = 0.10 + 0.44 * energy
        l_rms = float(np.clip(level * (1.0 - 0.5 * pan_mod), 0.0, 1.0))
        r_rms = float(np.clip(level * (1.0 + 0.5 * pan_mod), 0.0, 1.0))
        middle = min(1.0, (break_env + sub_env) / 1.2)
        stereo_width = float(np.clip(0.22 + 0.9 * abs(pan_mod) + 0.65 * pad_env * (1.0 - 0.85 * middle), 0.0, 1.0))

        # Stems in the mix
        drums, kicks_on, bass_lv, _, _, _, tops = _SYNTH_PARTS[kind]
        layers = [name for name, on in (("breaks", drums > 0.0), ("kick", kicks_on), ("bass", bass_lv > 0.0),
                                        ("lead", lead_env > 0.0), ("pad", True), ("fx", fx_env > 0.15),
                                        ("grit", tops > 0.0)) if on]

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
