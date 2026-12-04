# SPDX-License-Identifier: AGPL-3.0-or-later
"""Harmony, melody and bass: the composer's song book.

Everything the composer knows about notes lives here as plain data, written for this project from
common-practice devices of mid-90s atmospheric jungle, jazzy liquid drum & bass and late-90s
console-game drum & bass (nothing is transcribed from a recording):

    86 chord progressions (4, 8 and 16 bars; tagged by mode, mood and harmonic device)
    205 voicings for 32 chord qualities (pad and keys registers)
    54 melodic cells (hooks, answers, fills, arp figures, slow pad top lines)
    42 two-bar bass patterns (rolling, dubby, half-time, 808 drops, call and response ...)
    12 arpeggio and 10 comping patterns
    tables for moods, flavours, energy levels, section forms and key moves between tracks

and the helpers that turn them into MIDI notes: voice leading (a Viterbi search over legal
voicings, closed around the loop), parallel "sampled chord" planing, placing a cell in an
instrument's range, moving held notes off avoid notes, bass realisation with register folding,
colour levels (the same progression as bare fifths, sus chords, triads with a ninth, sevenths,
ninths, elevenths), and key distance on the circle of fifths.

Notation
    chord             (root, quality): root = semitones above the track tonic, quality = key of QUALITIES
    progression       [(root, quality, bars), ...] in a dict with id, mode, bars, mood, dev, rn and an
                      optional "bass" list (bass root per chord, for pedals and slash chords)
    voicing           semitone offsets from the chord root (may exceed 12)
    melodic cell note (step16, dur_steps, degree, octave): degree indexes the cell's scale subset
    bass note         (step16, len_steps, pitch_ref, slide_steps, vel): 2-bar patterns of 32 steps;
                      pitch_ref is a token of BASS_REF relative to the chord root ("R", "8", "b3",
                      "5_" = fifth below ...); slide = steps the pitch glides from the previous note
    arp note          (step16, dur_steps, pentad_index, octave, vel)
    comp hit          (step16, dur_steps, part, vel): part picks notes of the keys voicing

Pitch is MIDI (A4 = 69 = 440 Hz); time is 16 steps to the bar. All patterns assume the two-step
drum skeleton: kicks on steps 0 and 10, snares on 4 and 12.
"""
from __future__ import annotations

STEPS_PER_BAR = 16                 # 16th-note grid; every pattern in this file uses step16 indices
A4_MIDI, A4_HZ = 69, 440.0         # middle C = C4 = MIDI 60
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]
DRUM_REF = {"kick": [0, 10], "snare": [4, 12]}   # per bar: the two-step skeleton all patterns were written against

TEMPO = {
    "range": (160, 174), "default": 166,
    "flavour": {"glr_atmospheric": (160, 168), "ps1_y2k": (160, 172), "liquid_jazzy": (168, 174)},
    "max_change_between_tracks_pct": 3.0,    # 3 % = 5 BPM at 166; glide linearly over the blend
}
GRID_MS = {   # bpm: (16th ms, dotted-8th ms, quarter ms, bar s, 8 bars s, 16 bars s)
    160: (93.75, 281.2, 375.0, 1.5000, 12.00, 24.00),
    162: (92.59, 277.8, 370.4, 1.4815, 11.85, 23.70),
    164: (91.46, 274.4, 365.9, 1.4634, 11.71, 23.41),
    166: (90.36, 271.1, 361.4, 1.4458, 11.57, 23.13),
    168: (89.29, 267.9, 357.1, 1.4286, 11.43, 22.86),
    170: (88.24, 264.7, 352.9, 1.4118, 11.29, 22.59),
    172: (87.21, 261.6, 348.8, 1.3953, 11.16, 22.33),
    174: (86.21, 258.6, 344.8, 1.3793, 11.03, 22.07),
}

SUB_ROOT = {  # pitch class -> (MIDI, Hz): the ONE sub-bass slot of a chord root (MIDI 28..39 = 41.2..77.8 Hz)
    0: (36, 65.41), 1: (37, 69.30), 2: (38, 73.42), 3: (39, 77.78), 4: (28, 41.20), 5: (29, 43.65),
    6: (30, 46.25), 7: (31, 49.00), 8: (32, 51.91), 9: (33, 55.00), 10: (34, 58.27), 11: (35, 61.74),
}
TONIC_WEIGHTS = {   # pitch class of the track tonic -> prior; mild preference for sub roots at 55..73 Hz
    9: 0.10, 10: 0.10, 11: 0.10, 0: 0.10, 1: 0.10, 7: 0.09, 2: 0.09, 8: 0.08, 5: 0.07, 4: 0.06, 6: 0.06, 3: 0.05,
}


MODES = {
    "aeolian":    [0, 2, 3, 5, 7, 8, 10],
    "dorian":     [0, 2, 3, 5, 7, 9, 10],
    "phrygian":   [0, 1, 3, 5, 7, 8, 10],
    "ionian":     [0, 2, 4, 5, 7, 9, 11],
    "lydian":     [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}
PARENT_MAJOR_OFFSET = {"ionian": 0, "dorian": 10, "phrygian": 8, "lydian": 7, "mixolydian": 5, "aeolian": 3}   # tonic -> tonic of the major scale with the same 7 notes

MELODY_SUBSETS = {   # key-relative: degree 0 = tonic of the track
    "min_pent":   [0, 3, 5, 7, 10],
    "min9_pent":  [0, 2, 3, 7, 10],
    "min6_pent":  [0, 3, 5, 7, 9],
    "aeolian":    [0, 2, 3, 5, 7, 8, 10],
    "dorian":     [0, 2, 3, 5, 7, 9, 10],
    "phrygian":   [0, 1, 3, 5, 7, 8, 10],
    "maj_pent":   [0, 2, 4, 7, 9],
    "maj7_pent":  [0, 2, 4, 7, 11],
    "ionian":     [0, 2, 4, 5, 7, 9, 11],
    "lydian":     [0, 2, 4, 6, 7, 9, 11],
    "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}
SUBSETS_FOR_MODE = {
    "aeolian":    ["min_pent", "min9_pent", "aeolian"],
    "dorian":     ["min_pent", "min9_pent", "min6_pent", "dorian"],
    "phrygian":   ["min_pent", "phrygian"],
    "ionian":     ["maj_pent", "maj7_pent", "ionian"],
    "lydian":     ["maj_pent", "maj7_pent", "lydian"],
    "mixolydian": ["maj_pent", "mixolydian"],
}


FLAVOUR_WEIGHTS = {"glr_atmospheric": 0.50, "ps1_y2k": 0.35, "liquid_jazzy": 0.15}   # default mix of the three sub-styles for this app
FLAVOURS = {
    "glr_atmospheric": {
        "note": "mid-90s atmospheric / 'intelligent' jungle: one sampled m9 or maj7 chord planed around, dorian and lydian colour, 2-8 bars per chord",
        "tempo": (160, 168), "moods": {"nocturnal": 0.22, "oceanic": 0.20, "dreamy": 0.18, "mysterious": 0.14, "jazzy": 0.14, "melancholic": 0.12},
        "device_boost": ["planing_m9", "dorian_vamp", "two_chord", "static", "pedal", "lydian_vamp"],
        "lead": ["ep", "vibes", "flute", "pad_top"], "bass": ["rolling", "dubby", "minimal", "808-drop"],
        "form": {"brief_80": 0.20, "short_96": 0.25, "medium_128": 0.35, "long_176": 0.20},
    },
    "ps1_y2k": {
        "note": "late-90s console racing / platform-game DnB: bright maj9 and add9 chords, bVI-bVII-I and IV-V-iii-vi motion, FM bells, 1-2 bars per chord",
        "tempo": (160, 172), "moods": {"uplifting": 0.22, "heroic-game": 0.18, "dreamy": 0.18, "jazzy": 0.14, "oceanic": 0.10, "melancholic": 0.10, "nocturnal": 0.08},
        "device_boost": ["royal_road", "bVI_bVII_i", "planing_maj7", "modal_interchange", "chromatic_mediant", "line_cliche", "sus"],
        "lead": ["bell", "pluck", "lead", "ep"], "bass": ["rolling", "jazzy", "call-response", "half-time"],
        "form": {"brief_80": 0.45, "short_96": 0.35, "medium_128": 0.17, "long_176": 0.03},
    },
    "liquid_jazzy": {
        "note": "jazzy liquid: diatonic m9/maj9 loops, ii-V colour, electric piano comping, rolling sub",
        "tempo": (168, 174), "moods": {"jazzy": 0.26, "melancholic": 0.20, "uplifting": 0.18, "dreamy": 0.14, "nocturnal": 0.12, "oceanic": 0.10},
        "device_boost": ["diatonic_loop", "jazz_ii_V", "dorian_vamp", "modal_interchange", "circle_of_fifths"],
        "lead": ["ep", "vibes", "lead"], "bass": ["rolling", "jazzy", "call-response", "dubby"],
        "form": {"brief_80": 0.30, "short_96": 0.35, "medium_128": 0.28, "long_176": 0.07},
    },
}
PROG_SAMPLING = {"device_boost": 2.0, "no_repeat_last_tracks": 8, "same_mood_run_max": 2}

MOOD_WEIGHTS = {"dreamy": 0.174, "jazzy": 0.158, "nocturnal": 0.156, "oceanic": 0.150, "melancholic": 0.125, "uplifting": 0.104, "mysterious": 0.070, "heroic-game": 0.063}   # = sum over flavours
MODE_WEIGHTS = {"aeolian": 0.42, "ionian": 0.25, "dorian": 0.13, "lydian": 0.11, "mixolydian": 0.05, "phrygian": 0.04}   # implied by MOOD_WEIGHTS x MOOD_RECIPES

MODE_COLOUR = {   # char = characteristic tone (semitones above the tonic); sustain / avoid_long are melody notes over the tonic chord
    "aeolian":    {"char": 8, "tonic_q": ["m9", "m11", "madd9"], "cadence": ["bVI bVII i", "iv i", "v i"], "sustain": [2, 7, 5], "avoid_long": [8]},
    "dorian":     {"char": 9, "tonic_q": ["m9", "m69", "m11"], "cadence": ["IV i", "bVII i", "ii i"], "sustain": [2, 7, 9], "avoid_long": []},
    "phrygian":   {"char": 1, "tonic_q": ["m7add11", "m7", "5"], "cadence": ["bII i", "bvii i"], "sustain": [5, 7, 10], "avoid_long": [1]},
    "ionian":     {"char": 11, "tonic_q": ["maj9", "add9", "69"], "cadence": ["IV I", "V9sus4 I", "iv6 I"], "sustain": [4, 7, 11, 2], "avoid_long": [5]},
    "lydian":     {"char": 6, "tonic_q": ["maj7#11", "maj9#11", "maj9"], "cadence": ["II I", "vii I"], "sustain": [6, 11, 4, 9], "avoid_long": []},
    "mixolydian": {"char": 10, "tonic_q": ["9sus4", "add9", "13"], "cadence": ["bVII I", "v I"], "sustain": [2, 7, 9], "avoid_long": [5]},
}

MOOD_RECIPES = {   # modes / devices / lead are counted from the corpus tags; tempo, bass and top are design choices
    "dreamy": {
        "modes": {"ionian": 0.36, "lydian": 0.32, "aeolian": 0.16, "dorian": 0.12, "mixolydian": 0.04},
        "devices": ["lydian_vamp", "modal_interchange", "two_chord", "diatonic_loop", "sus", "chromatic_mediant"],
        "lead": ["bell", "vibes", "flute", "lead"], "tempo": (160, 170), "pad_top_degrees": [2, 11, 6],
        "bass": {"minimal": 0.35, "half-time": 0.30, "dubby": 0.20, "rolling": 0.15},
    },
    "melancholic": {
        "modes": {"aeolian": 0.83, "ionian": 0.13, "phrygian": 0.04},
        "devices": ["diatonic_loop", "jazz_ii_V", "bVI_bVII_i", "modal_interchange", "sus", "line_cliche"],
        "lead": ["lead", "ep", "vibes", "flute"], "tempo": (162, 172), "pad_top_degrees": [2, 7, 10],
        "bass": {"rolling": 0.35, "half-time": 0.25, "dubby": 0.20, "call-response": 0.20},
    },
    "uplifting": {
        "modes": {"ionian": 0.46, "aeolian": 0.19, "dorian": 0.15, "mixolydian": 0.12, "lydian": 0.08},
        "devices": ["diatonic_loop", "jazz_ii_V", "sus", "bVI_bVII_i", "secondary_dominant", "dorian_vamp"],
        "lead": ["bell", "pluck", "ep", "lead"], "tempo": (166, 174), "pad_top_degrees": [2, 4, 7],
        "bass": {"rolling": 0.45, "jazzy": 0.20, "call-response": 0.20, "half-time": 0.15},
    },
    "jazzy": {
        "modes": {"dorian": 0.38, "aeolian": 0.29, "ionian": 0.29, "mixolydian": 0.04},
        "devices": ["jazz_ii_V", "dorian_vamp", "sus", "modal_interchange", "two_chord", "line_cliche"],
        "lead": ["vibes", "ep", "bell"], "tempo": (166, 174), "pad_top_degrees": [2, 9, 10],
        "bass": {"jazzy": 0.40, "rolling": 0.30, "call-response": 0.15, "dubby": 0.15},
    },
    "mysterious": {
        "modes": {"aeolian": 0.69, "phrygian": 0.21, "dorian": 0.05, "ionian": 0.05},
        "devices": ["planing_m9", "pedal", "two_chord", "phrygian_vamp", "chromatic_mediant", "line_cliche"],
        "lead": ["bell", "lead", "vibes", "ep"], "tempo": (160, 168), "pad_top_degrees": [5, 7, 10],
        "bass": {"minimal": 0.30, "808-drop": 0.25, "dubby": 0.25, "call-response": 0.20},
    },
    "oceanic": {
        "modes": {"aeolian": 0.38, "lydian": 0.25, "ionian": 0.21, "mixolydian": 0.08, "dorian": 0.08},
        "devices": ["diatonic_loop", "sus", "two_chord", "lydian_vamp", "pedal", "bVI_bVII_i"],
        "lead": ["bell", "flute", "lead", "vibes"], "tempo": (160, 168), "pad_top_degrees": [2, 7, 9],
        "bass": {"half-time": 0.35, "minimal": 0.25, "dubby": 0.25, "rolling": 0.15},
    },
    "nocturnal": {
        "modes": {"aeolian": 0.68, "dorian": 0.12, "phrygian": 0.12, "ionian": 0.04, "mixolydian": 0.04},
        "devices": ["planing_m9", "two_chord", "line_cliche", "diatonic_loop", "descending_bass", "dorian_vamp"],
        "lead": ["lead", "bell", "ep", "vibes"], "tempo": (162, 170), "pad_top_degrees": [2, 10, 5],
        "bass": {"dubby": 0.30, "rolling": 0.30, "808-drop": 0.20, "minimal": 0.20},
    },
    "heroic-game": {
        "modes": {"ionian": 0.57, "aeolian": 0.25, "mixolydian": 0.12, "lydian": 0.06},
        "devices": ["modal_interchange", "bVI_bVII_i", "line_cliche", "chromatic_mediant", "diatonic_loop", "secondary_dominant"],
        "lead": ["bell", "lead", "pluck", "flute"], "tempo": (166, 174), "pad_top_degrees": [7, 2, 4],
        "bass": {"rolling": 0.45, "call-response": 0.25, "jazzy": 0.15, "half-time": 0.15},
    },
}


QUALITIES = {
    "m7":       [0, 3, 7, 10],
    "m9":       [0, 3, 7, 10, 14],
    "m11":      [0, 3, 7, 10, 14, 17],
    "m7add11":  [0, 3, 7, 10, 17],
    "m6":       [0, 3, 7, 9],
    "m69":      [0, 3, 7, 9, 14],
    "madd9":    [0, 3, 7, 14],
    "mMaj7":    [0, 3, 7, 11],
    "mMaj9":    [0, 3, 7, 11, 14],
    "mb6":      [0, 3, 7, 8],
    "m7b5":     [0, 3, 6, 10],
    "maj7":     [0, 4, 7, 11],
    "maj9":     [0, 4, 7, 11, 14],
    "maj7#11":  [0, 4, 7, 11, 18],
    "maj9#11":  [0, 4, 7, 11, 14, 18],
    "6":        [0, 4, 7, 9],
    "69":       [0, 4, 7, 9, 14],
    "add9":     [0, 4, 7, 14],
    "7":        [0, 4, 7, 10],
    "9":        [0, 4, 7, 10, 14],
    "13":       [0, 4, 7, 10, 14, 21],
    "7b9":      [0, 4, 7, 10, 13],
    "7#9":      [0, 4, 7, 10, 15],
    "7#11":     [0, 4, 7, 10, 18],
    "sus2":     [0, 2, 7],
    "sus4":     [0, 5, 7],
    "7sus4":    [0, 5, 7, 10],
    "9sus4":    [0, 5, 7, 10, 14],
    "13sus4":   [0, 5, 7, 10, 14, 21],
    "5":        [0, 7],
    "dim7":     [0, 3, 6, 9],
    "aug":      [0, 4, 8],
}

FAMILY = {
    "m7": "minor", "m9": "minor", "m11": "minor", "m7add11": "minor", "m6": "minor6", "m69": "minor6",
    "madd9": "minor", "mMaj7": "minmaj", "mMaj9": "minmaj", "mb6": "minor", "m7b5": "halfdim", "maj7": "major",
    "maj9": "major", "maj7#11": "major", "maj9#11": "major", "6": "major", "69": "major", "add9": "major",
    "7": "dominant", "9": "dominant", "13": "dominant", "7b9": "dominant", "7#9": "dominant", "7#11": "dominant",
    "sus2": "sus", "sus4": "sus", "7sus4": "sus", "9sus4": "sus", "13sus4": "sus", "5": "open", "dim7": "dim",
    "aug": "aug",
}


ESSENTIAL = {   # pitch classes above the root that every voicing of the quality must contain
    "m7": [3, 10], "m9": [3, 10, 2], "m11": [3, 10, 5], "m7add11": [3, 10, 5], "m6": [3, 9], "m69": [3, 9, 2],
    "madd9": [3, 2], "mMaj7": [3, 11], "mMaj9": [3, 11, 2], "mb6": [3, 8], "m7b5": [3, 6, 10], "maj7": [4, 11],
    "maj9": [4, 11, 2], "maj7#11": [4, 11, 6], "maj9#11": [4, 11, 6], "6": [4, 9], "69": [4, 9, 2], "add9": [4, 2],
    "7": [4, 10], "9": [4, 10, 2], "13": [4, 10, 9], "7b9": [4, 10, 1], "7#9": [4, 10, 3], "7#11": [4, 10, 6],
    "sus2": [2, 7], "sus4": [5, 7], "7sus4": [5, 10], "9sus4": [5, 10, 2], "13sus4": [5, 10, 9], "5": [7],
    "dim7": [3, 6, 9], "aug": [4, 8],
}

ARP_PENTAD = {  # [root, third-ish, fifth-ish, seventh-ish, colour] - used by arps and chord-relative cells
    "m7": [0, 3, 7, 10, 17], "m9": [0, 3, 7, 10, 14], "m11": [0, 3, 7, 10, 17], "m7add11": [0, 3, 7, 10, 17],
    "m6": [0, 3, 7, 9, 14], "m69": [0, 3, 7, 9, 14], "madd9": [0, 3, 7, 12, 14], "mMaj7": [0, 3, 7, 11, 14],
    "mMaj9": [0, 3, 7, 11, 14], "mb6": [0, 3, 7, 8, 12], "m7b5": [0, 3, 6, 10, 17], "maj7": [0, 4, 7, 11, 14],
    "maj9": [0, 4, 7, 11, 14], "maj7#11": [0, 4, 7, 11, 18], "maj9#11": [0, 4, 7, 11, 18], "6": [0, 4, 7, 9, 14],
    "69": [0, 4, 7, 9, 14], "add9": [0, 4, 7, 12, 14], "7": [0, 4, 7, 10, 14], "9": [0, 4, 7, 10, 14],
    "13": [0, 4, 9, 10, 14], "7b9": [0, 4, 7, 10, 13], "7#9": [0, 4, 7, 10, 15], "7#11": [0, 4, 7, 10, 18],
    "sus2": [0, 2, 7, 12, 14], "sus4": [0, 5, 7, 12, 17], "7sus4": [0, 5, 7, 10, 12], "9sus4": [0, 5, 7, 10, 14],
    "13sus4": [0, 5, 9, 10, 14], "5": [0, 7, 12, 14, 19], "dim7": [0, 3, 6, 9, 12], "aug": [0, 4, 8, 12, 16],
}

CHORD_PENT = {  # safe five-note melodic set per chord quality (chord-relative cells, scale = "chord_pent")
    "m7": [0, 3, 5, 7, 10], "m9": [0, 3, 5, 7, 10], "m11": [0, 3, 5, 7, 10], "m7add11": [0, 3, 5, 7, 10],
    "m6": [0, 3, 5, 7, 9], "m69": [0, 3, 5, 7, 9], "madd9": [0, 2, 3, 7, 10], "mMaj7": [0, 2, 3, 7, 11],
    "mMaj9": [0, 2, 3, 7, 11], "mb6": [0, 3, 5, 7, 8], "m7b5": [0, 3, 5, 6, 10], "maj7": [0, 2, 4, 7, 9],
    "maj9": [0, 2, 4, 7, 9], "maj7#11": [0, 2, 4, 6, 9], "maj9#11": [0, 2, 4, 6, 9], "6": [0, 2, 4, 7, 9],
    "69": [0, 2, 4, 7, 9], "add9": [0, 2, 4, 7, 9], "7": [0, 2, 4, 7, 10], "9": [0, 2, 4, 7, 10],
    "13": [0, 2, 4, 7, 9], "7b9": [0, 1, 4, 7, 10], "7#9": [0, 3, 4, 7, 10], "7#11": [0, 2, 4, 6, 10],
    "sus2": [0, 2, 5, 7, 9], "sus4": [0, 2, 5, 7, 9], "7sus4": [0, 5, 7, 10, 12], "9sus4": [0, 2, 5, 7, 10],
    "13sus4": [0, 2, 5, 7, 9], "5": [0, 2, 5, 7, 10], "dim7": [0, 3, 6, 9, 11], "aug": [0, 2, 4, 8, 10],
}


PROGRESSIONS = [
    {"id": "P01", "mode": "aeolian", "bars": 4, "prog": [(0, "m9", 2), (8, "maj9", 2)],
     "mood": ["melancholic", "oceanic"], "dev": ["two_chord", "diatonic_loop"],
     "rn": "i9 | bVImaj9"},
    {"id": "P02", "mode": "dorian", "bars": 4, "prog": [(0, "m9", 2), (5, "13", 2)],
     "mood": ["jazzy", "nocturnal"], "dev": ["dorian_vamp", "two_chord"],
     "rn": "i9 | IV13"},
    {"id": "P03", "mode": "aeolian", "bars": 4, "prog": [(0, "m9", 2), (10, "m9", 2)],
     "mood": ["nocturnal", "mysterious"], "dev": ["planing_m9", "two_chord", "phrygian_colour"],
     "rn": "i9 | bvii9 (same shape a whole tone down)"},
    {"id": "P04", "mode": "lydian", "bars": 4, "prog": [(0, "maj7#11", 2), (11, "m7", 2)],
     "mood": ["dreamy", "oceanic"], "dev": ["lydian_vamp", "two_chord"],
     "rn": "Imaj7#11 | vii7"},
    {"id": "P05", "mode": "aeolian", "bars": 4, "prog": [(8, "maj7", 1), (10, "add9", 1), (0, "m9", 2)],
     "mood": ["heroic-game", "uplifting"], "dev": ["bVI_bVII_i"],
     "rn": "bVImaj7 bVIIadd9 | i9"},
    {"id": "P06", "mode": "ionian", "bars": 4, "prog": [(0, "maj9", 2), (5, "m69", 2)],
     "mood": ["dreamy", "melancholic"], "dev": ["modal_interchange", "two_chord"],
     "rn": "Imaj9 | iv69 (minor plagal)"},
    {"id": "P07", "mode": "dorian", "bars": 4, "prog": [(0, "m7add11", 2), (2, "m7add11", 2)],
     "mood": ["jazzy", "mysterious"], "dev": ["dorian_vamp", "planing_m9", "two_chord"],
     "rn": "i7(11) | ii7(11) quartal planing"},
    {"id": "P08", "mode": "mixolydian", "bars": 4, "prog": [(0, "9sus4", 2), (10, "maj7", 2)],
     "mood": ["oceanic", "dreamy"], "dev": ["mixolydian", "sus", "two_chord"],
     "rn": "I9sus4 | bVIImaj7"},
    {"id": "P09", "mode": "aeolian", "bars": 4, "prog": [(2, "m7b5", 1), (7, "7b9", 1), (0, "m9", 2)],
     "mood": ["jazzy", "melancholic"], "dev": ["jazz_ii_V"],
     "rn": "ii7b5 V7b9 | i9"},
    {"id": "P10", "mode": "phrygian", "bars": 4, "prog": [(0, "m7add11", 2), (1, "maj7#11", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["phrygian_vamp", "two_chord"],
     "rn": "i7(11) | bIImaj7#11"},
    {"id": "P11", "mode": "ionian", "bars": 4, "prog": [(5, "maj9", 2), (0, "maj9", 2)],
     "mood": ["dreamy", "uplifting"], "dev": ["two_chord", "diatonic_loop"],
     "rn": "IVmaj9 | Imaj9 (plagal float)"},
    {"id": "P12", "mode": "aeolian", "bars": 4, "prog": [(0, "madd9", 1), (0, "mMaj9", 1), (0, "m9", 1), (0, "m69", 1)],
     "mood": ["nocturnal", "mysterious", "jazzy"], "dev": ["line_cliche", "pedal"],
     "rn": "i(add9) i(maj9) i9 i69 - descending inner line 8-7-b7-6"},
    {"id": "P13", "mode": "ionian", "bars": 4, "prog": [(0, "add9", 1), (0, "maj9", 1), (0, "9", 1), (5, "maj9", 1)],
     "mood": ["uplifting", "heroic-game"], "dev": ["line_cliche", "secondary_dominant"],
     "rn": "Iadd9 Imaj9 I9 IVmaj9 - inner line 8-7-b7-6(=3 of IV)"},
    {"id": "P14", "mode": "aeolian", "bars": 4, "prog": [(0, "m9", 2), (8, "m9", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["chromatic_mediant", "planing_m9", "two_chord"],
     "rn": "i9 | bvi9 (minor chords a major third apart)"},
    {"id": "P15", "mode": "ionian", "bars": 4, "prog": [(0, "maj9", 2), (8, "maj7#11", 2)],
     "mood": ["dreamy", "oceanic", "heroic-game"], "dev": ["chromatic_mediant", "modal_interchange", "two_chord"],
     "rn": "Imaj9 | bVImaj7#11"},
    {"id": "P16", "mode": "dorian", "bars": 4, "prog": [(0, "m9", 2), (10, "maj9", 1), (5, "9", 1)],
     "mood": ["jazzy", "uplifting"], "dev": ["dorian_vamp"],
     "rn": "i9 | bVIImaj9 IV9"},
    {"id": "P17", "mode": "lydian", "bars": 4, "prog": [(0, "maj9#11", 4)],
     "mood": ["oceanic", "dreamy"], "dev": ["lydian_vamp", "static", "pedal"],
     "rn": "Imaj9#11 (static)"},
    {"id": "P18", "mode": "aeolian", "bars": 4, "prog": [(0, "m11", 4)],
     "mood": ["nocturnal", "mysterious"], "dev": ["static", "pedal"],
     "rn": "i11 (static)"},
    {"id": "P19", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (8, "maj9", 2), (3, "maj9", 2), (10, "9sus4", 2)],
     "mood": ["uplifting", "melancholic"], "dev": ["diatonic_loop", "sus"],
     "rn": "i9 | bVImaj9 | bIIImaj9 | bVII9sus4"},
    {"id": "P20", "mode": "aeolian", "bars": 8, "prog": [(8, "maj9", 2), (10, "69", 2), (0, "m9", 4)],
     "mood": ["heroic-game", "uplifting"], "dev": ["bVI_bVII_i"],
     "rn": "bVImaj9 | bVII69 | i9 (4)"},
    {"id": "P21", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 4), (8, "maj7#11", 2), (10, "add9", 2)],
     "mood": ["dreamy", "melancholic"], "dev": ["bVI_bVII_i", "lydian_colour"],
     "rn": "i9 (4) | bVImaj7#11 | bVIIadd9"},
    {"id": "P22", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (7, "m7", 2), (8, "maj9", 2), (10, "9sus4", 2)],
     "mood": ["melancholic", "oceanic"], "dev": ["diatonic_loop", "bVI_bVII_i", "sus"],
     "rn": "i9 | v7 | bVImaj9 | bVII9sus4"},
    {"id": "P23", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (5, "m9", 2), (8, "maj9", 2), (7, "m7", 2)],
     "mood": ["melancholic", "nocturnal"], "dev": ["diatonic_loop"],
     "rn": "i9 | iv9 | bVImaj9 | v7"},
    {"id": "P24", "mode": "dorian", "bars": 8, "prog": [(0, "m9", 2), (5, "9", 2), (0, "m9", 2), (3, "maj7", 1), (5, "13", 1)],
     "mood": ["jazzy", "uplifting"], "dev": ["dorian_vamp"],
     "rn": "i9 | IV9 | i9 | bIIImaj7 IV13"},
    {"id": "P25", "mode": "dorian", "bars": 8, "prog": [(0, "m11", 4), (10, "maj9", 2), (7, "m7", 2)],
     "mood": ["dreamy", "jazzy"], "dev": ["dorian_vamp"],
     "rn": "i11 (4) | bVIImaj9 | v7"},
    {"id": "P26", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (3, "m9", 2), (5, "m9", 2), (3, "m9", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["planing_m9", "chromatic_mediant"],
     "rn": "i9 | biii9 | iv9 | biii9 (roots on the minor pentatonic)"},
    {"id": "P27", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (10, "m9", 2), (8, "m9", 2), (10, "m9", 2)],
     "mood": ["nocturnal", "mysterious"], "dev": ["planing_m9"],
     "rn": "i9 | bvii9 | bvi9 | bvii9 (whole-tone planing)"},
    {"id": "P28", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (5, "m9", 2), (10, "m9", 2), (5, "m9", 2)],
     "mood": ["dreamy", "nocturnal"], "dev": ["planing_m9", "phrygian_colour"],
     "rn": "i9 | iv9 | bvii9 | iv9 (planing in fourths)"},
    {"id": "P29", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (10, "maj9", 2), (8, "maj9", 2), (10, "maj9", 2)],
     "mood": ["dreamy", "heroic-game", "oceanic"], "dev": ["planing_maj7", "modal_interchange"],
     "rn": "Imaj9 | bVIImaj9 | bVImaj9 | bVIImaj9"},
    {"id": "P30", "mode": "ionian", "bars": 8, "prog": [(8, "maj9", 2), (10, "maj9", 2), (0, "maj9", 4)],
     "mood": ["heroic-game", "uplifting"], "dev": ["planing_maj7", "bVI_bVII_i", "modal_interchange"],
     "rn": "bVImaj9 | bVIImaj9 | Imaj9 (4)"},
    {"id": "P31", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (3, "maj9", 2), (0, "maj9", 2), (10, "maj9", 2)],
     "mood": ["dreamy", "mysterious"], "dev": ["planing_maj7", "chromatic_mediant", "modal_interchange"],
     "rn": "Imaj9 | bIIImaj9 | Imaj9 | bVIImaj9"},
    {"id": "P32", "mode": "lydian", "bars": 8, "prog": [(0, "maj9#11", 4), (2, "9", 2), (0, "maj9#11", 2)],
     "mood": ["dreamy", "oceanic"], "dev": ["lydian_vamp", "pedal"], "bass": [0, 0, 0],
     "rn": "Imaj9#11 (4) | II9/I | Imaj9#11"},
    {"id": "P33", "mode": "lydian", "bars": 8, "prog": [(0, "maj7#11", 2), (11, "m7", 2), (9, "m9", 2), (11, "m7", 2)],
     "mood": ["oceanic", "dreamy"], "dev": ["lydian_vamp", "stepwise"],
     "rn": "Imaj7#11 | vii7 | vi9 | vii7"},
    {"id": "P34", "mode": "lydian", "bars": 8, "prog": [(0, "maj9", 2), (7, "69", 2), (9, "m9", 2), (4, "m7", 2)],
     "mood": ["uplifting", "dreamy"], "dev": ["lydian_vamp", "diatonic_loop"],
     "rn": "Imaj9 | V69 | vi9 | iii7"},
    {"id": "P35", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (9, "m9", 2), (2, "m9", 2), (7, "13sus4", 2)],
     "mood": ["uplifting", "jazzy"], "dev": ["jazz_ii_V", "sus", "diatonic_loop"],
     "rn": "Imaj9 | vi9 | ii9 | V13sus4"},
    {"id": "P36", "mode": "ionian", "bars": 8, "prog": [(5, "maj9", 2), (7, "13", 2), (4, "m7", 2), (9, "m9", 2)],
     "mood": ["uplifting", "heroic-game", "melancholic"], "dev": ["royal_road", "jazz_ii_V"],
     "rn": "IVmaj9 | V13 | iii7 | vi9 (royal road)"},
    {"id": "P37", "mode": "ionian", "bars": 8, "prog": [(2, "m9", 2), (7, "13", 2), (0, "maj9", 2), (9, "7b9", 2)],
     "mood": ["jazzy", "uplifting"], "dev": ["jazz_ii_V", "secondary_dominant"],
     "rn": "ii9 | V13 | Imaj9 | VI7b9"},
    {"id": "P38", "mode": "aeolian", "bars": 8, "prog": [(5, "m9", 2), (10, "13", 2), (3, "maj9", 2), (8, "maj7#11", 2)],
     "mood": ["jazzy", "melancholic"], "dev": ["jazz_ii_V", "circle_of_fifths"],
     "rn": "iv9 | bVII13 | bIIImaj9 | bVImaj7#11"},
    {"id": "P39", "mode": "ionian", "bars": 8, "prog": [(5, "m9", 2), (10, "13", 2), (0, "maj9", 4)],
     "mood": ["uplifting", "jazzy", "dreamy"], "dev": ["jazz_ii_V", "modal_interchange"],
     "rn": "iv9 | bVII13 | Imaj9 (4) (backdoor)"},
    {"id": "P40", "mode": "ionian", "bars": 8, "prog": [(2, "m9", 2), (1, "7#11", 2), (0, "maj9", 4)],
     "mood": ["jazzy", "nocturnal"], "dev": ["jazz_ii_V", "tritone_sub"],
     "rn": "ii9 | bII7#11 | Imaj9 (4)"},
    {"id": "P41", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (10, "add9", 2), (8, "maj7", 2), (10, "add9", 2)],
     "mood": ["oceanic", "nocturnal"], "dev": ["pedal", "bVI_bVII_i"], "bass": [0, 0, 0, 0],
     "rn": "i9 | bVIIadd9/1 | bVImaj7/1 | bVIIadd9/1 (tonic pedal)"},
    {"id": "P42", "mode": "aeolian", "bars": 8, "prog": [(5, "m9", 2), (8, "maj7", 2), (10, "add9", 2), (7, "7sus4", 2)],
     "mood": ["mysterious", "heroic-game"], "dev": ["pedal", "sus"], "bass": [7, 7, 7, 7],
     "rn": "iv9/5 | bVImaj7/5 | bVIIadd9/5 | V7sus4 (dominant pedal, for builds)"},
    {"id": "P43", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (2, "add9", 2), (10, "maj7", 2), (5, "m6", 2)],
     "mood": ["dreamy", "oceanic"], "dev": ["pedal", "modal_interchange", "lydian_colour"], "bass": [0, 0, 0, 0],
     "rn": "Imaj9 | IIadd9/1 | bVIImaj7/1 | iv6/1 (tonic pedal)"},
    {"id": "P44", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (0, "m7", 2), (8, "maj9", 2), (7, "7sus4", 2)],
     "mood": ["melancholic", "nocturnal"], "dev": ["line_cliche", "descending_bass", "sus"], "bass": [0, 10, 8, 7],
     "rn": "i9 | i7/b7 | bVImaj9 | V7sus4 (lament bass 1-b7-b6-5)"},
    {"id": "P45", "mode": "aeolian", "bars": 8, "prog": [(0, "madd9", 2), (0, "mb6", 2), (0, "m6", 2), (0, "m7", 2)],
     "mood": ["mysterious", "heroic-game"], "dev": ["line_cliche", "pedal"],
     "rn": "i(add9) | i(b6) | i6 | i7 - rising inner line 5-b6-6-b7"},
    {"id": "P46", "mode": "phrygian", "bars": 8, "prog": [(0, "m7add11", 4), (1, "maj7", 2), (10, "m7", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["phrygian_vamp"],
     "rn": "i7(11) (4) | bIImaj7 | bvii7"},
    {"id": "P47", "mode": "mixolydian", "bars": 8, "prog": [(10, "add9", 2), (5, "add9", 2), (0, "add9", 4)],
     "mood": ["heroic-game", "uplifting"], "dev": ["mixolydian", "diatonic_loop"],
     "rn": "bVIIadd9 | IVadd9 | Iadd9 (4)"},
    {"id": "P48", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (3, "maj9", 2), (10, "69", 2), (5, "m9", 2)],
     "mood": ["melancholic", "uplifting"], "dev": ["diatonic_loop"],
     "rn": "i9 | bIIImaj9 | bVII69 | iv9"},
    {"id": "P49", "mode": "aeolian", "bars": 8, "prog": [(8, "maj9", 2), (7, "m7", 2), (0, "m9", 4)],
     "mood": ["melancholic", "oceanic"], "dev": ["diatonic_loop"],
     "rn": "bVImaj9 | v7 | i9 (4)"},
    {"id": "P50", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (5, "9", 2), (8, "maj9", 2), (7, "m7", 2)],
     "mood": ["jazzy", "melancholic"], "dev": ["modal_interchange", "dorian_colour"],
     "rn": "i9 | IV9 | bVImaj9 | v7 (dorian IV borrowed)"},
    {"id": "P51", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (7, "m9", 2), (5, "maj9", 2), (5, "m69", 2)],
     "mood": ["jazzy", "dreamy", "melancholic"], "dev": ["modal_interchange", "line_cliche"],
     "rn": "Imaj9 | v9 | IVmaj9 | iv69"},
    {"id": "P52", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 2), (4, "maj7", 2), (5, "maj9", 2), (5, "m6", 2)],
     "mood": ["heroic-game", "uplifting"], "dev": ["chromatic_mediant", "modal_interchange"],
     "rn": "Imaj9 | IIImaj7 | IVmaj9 | iv6"},
    {"id": "P53", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 4), (1, "maj7#11", 2), (10, "9sus4", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["modal_interchange", "phrygian_colour", "sus"],
     "rn": "i9 (4) | bIImaj7#11 | bVII9sus4"},
    {"id": "P54", "mode": "ionian", "bars": 8, "prog": [(5, "maj9", 2), (4, "m7", 2), (2, "m9", 2), (7, "9sus4", 2)],
     "mood": ["uplifting", "oceanic"], "dev": ["stepwise", "sus", "diatonic_loop"],
     "rn": "IVmaj9 | iii7 | ii9 | V9sus4"},
    {"id": "P55", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (10, "69", 2), (8, "maj9", 2), (10, "69", 2)],
     "mood": ["oceanic", "melancholic"], "dev": ["bVI_bVII_i", "stepwise", "diatonic_loop"],
     "rn": "i9 | bVII69 | bVImaj9 | bVII69"},
    {"id": "P56", "mode": "aeolian", "bars": 8, "prog": [(0, "m11", 4), (8, "maj9#11", 4)],
     "mood": ["oceanic", "dreamy"], "dev": ["two_chord", "lydian_colour", "diatonic_loop"],
     "rn": "i11 (4) | bVImaj9#11 (4)"},
    {"id": "P57", "mode": "dorian", "bars": 8, "prog": [(0, "m9", 4), (5, "13sus4", 4)],
     "mood": ["jazzy", "oceanic"], "dev": ["dorian_vamp", "sus", "two_chord"],
     "rn": "i9 (4) | IV13sus4 (4)"},
    {"id": "P58", "mode": "aeolian", "bars": 8, "prog": [(0, "m9", 2), (10, "69", 2), (0, "m9", 2), (7, "m7add11", 2)],
     "mood": ["nocturnal", "melancholic"], "dev": ["diatonic_loop", "two_chord"],
     "rn": "i9 | bVII69 | i9 | v7(11)"},
    {"id": "P59", "mode": "aeolian", "bars": 16, "prog": [(0, "m9", 4), (8, "maj9", 4), (5, "m9", 4), (10, "9sus4", 2), (7, "m7", 2)],
     "mood": ["melancholic", "oceanic"], "dev": ["diatonic_loop", "sus"],
     "rn": "i9 (4) | bVImaj9 (4) | iv9 (4) | bVII9sus4 v7"},
    {"id": "P60", "mode": "aeolian", "bars": 16, "prog": [(5, "m9", 2), (10, "13", 2), (3, "maj9", 2), (8, "maj7", 2), (2, "m7b5", 2), (7, "7b9", 2), (0, "m9", 4)],
     "mood": ["jazzy", "melancholic"], "dev": ["jazz_ii_V", "circle_of_fifths"],
     "rn": "iv9 | bVII13 | bIIImaj9 | bVImaj7 | ii7b5 | V7b9 | i9 (4)"},
    {"id": "P61", "mode": "dorian", "bars": 16, "prog": [(0, "m9", 4), (5, "13", 4), (0, "m9", 4), (10, "maj9", 2), (5, "9", 2)],
     "mood": ["jazzy", "nocturnal"], "dev": ["dorian_vamp"],
     "rn": "i9 (4) | IV13 (4) | i9 (4) | bVIImaj9 IV9"},
    {"id": "P62", "mode": "aeolian", "bars": 16, "prog": [(0, "m9", 4), (3, "m9", 4), (5, "m9", 4), (10, "m9", 2), (7, "m9", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["planing_m9", "chromatic_mediant"],
     "rn": "i9 (4) | biii9 (4) | iv9 (4) | bvii9 v9 (planing, pentatonic roots)"},
    {"id": "P63", "mode": "ionian", "bars": 16, "prog": [(5, "maj9", 2), (7, "13", 2), (4, "m7", 2), (9, "m9", 2), (2, "m9", 2), (7, "13sus4", 2), (0, "maj9", 4)],
     "mood": ["uplifting", "heroic-game", "jazzy"], "dev": ["royal_road", "jazz_ii_V", "circle_of_fifths"],
     "rn": "IVmaj9 | V13 | iii7 | vi9 | ii9 | V13sus4 | Imaj9 (4)"},
    {"id": "P64", "mode": "lydian", "bars": 16, "prog": [(0, "maj9#11", 4), (11, "m7", 4), (9, "m9", 4), (7, "69", 2), (11, "m7", 2)],
     "mood": ["oceanic", "dreamy"], "dev": ["lydian_vamp", "stepwise"],
     "rn": "Imaj9#11 (4) | vii7 (4) | vi9 (4) | V69 vii7"},
    {"id": "P65", "mode": "aeolian", "bars": 16, "prog": [(0, "m9", 4), (8, "maj9", 2), (10, "69", 2), (3, "maj9", 4), (8, "maj9", 2), (10, "9sus4", 2)],
     "mood": ["uplifting", "melancholic"], "dev": ["bVI_bVII_i", "relative_shift", "diatonic_loop"],
     "rn": "i9 (4) | bVImaj9 bVII69 | bIIImaj9 (4) | bVImaj9 bVII9sus4 (drifts to the relative major)"},
    {"id": "P66", "mode": "ionian", "bars": 16, "prog": [(0, "maj9", 4), (8, "maj7#11", 4), (3, "maj9", 4), (10, "13sus4", 2), (7, "9sus4", 2)],
     "mood": ["heroic-game", "dreamy", "oceanic"], "dev": ["chromatic_mediant", "modal_interchange", "sus"],
     "rn": "Imaj9 (4) | bVImaj7#11 (4) | bIIImaj9 (4) | bVII13sus4 V9sus4"},
    {"id": "P67", "mode": "aeolian", "bars": 16, "prog": [(0, "m11", 4), (8, "maj7", 2), (10, "add9", 2), (5, "m9", 4), (8, "maj9", 2), (10, "9sus4", 2)],
     "mood": ["oceanic", "mysterious"], "dev": ["pedal", "bVI_bVII_i"], "bass": [0, 0, 0, 5, 8, 10],
     "rn": "i11 (4) | bVImaj7/1 bVIIadd9/1 | iv9 (4) | bVImaj9 bVII9sus4"},
    {"id": "P68", "mode": "aeolian", "bars": 16, "prog": [(0, "m9", 4), (5, "9", 2), (5, "m9", 2), (3, "maj9", 4), (8, "maj9", 2), (7, "7#9", 2)],
     "mood": ["jazzy", "nocturnal", "melancholic"], "dev": ["modal_interchange", "line_cliche", "jazz_ii_V"],
     "rn": "i9 (4) | IV9 iv9 | bIIImaj9 (4) | bVImaj9 V7#9"},
    {"id": "P69", "mode": "aeolian", "bars": 16, "prog": [(5, "m9", 2), (10, "13", 2), (3, "maj9", 4), (2, "m7b5", 2), (7, "7b9", 2), (0, "m69", 4)],
     "mood": ["jazzy", "nocturnal"], "dev": ["jazz_ii_V", "relative_shift"],
     "rn": "iv9 | bVII13 | bIIImaj9 (4) | ii7b5 | V7b9 | i69 (4)"},
    {"id": "P70", "mode": "mixolydian", "bars": 16, "prog": [(0, "9sus4", 4), (10, "maj9", 4), (5, "maj9", 4), (10, "maj9", 2), (7, "m7", 2)],
     "mood": ["oceanic", "uplifting"], "dev": ["mixolydian", "sus"],
     "rn": "I9sus4 (4) | bVIImaj9 (4) | IVmaj9 (4) | bVIImaj9 v7"},
    {"id": "P71", "mode": "phrygian", "bars": 16, "prog": [(0, "m7add11", 4), (1, "maj7#11", 4), (10, "m7", 2), (1, "maj7", 2), (0, "m7add11", 4)],
     "mood": ["mysterious", "nocturnal"], "dev": ["phrygian_vamp"],
     "rn": "i7(11) (4) | bIImaj7#11 (4) | bvii7 bIImaj7 | i7(11) (4)"},
    {"id": "P72", "mode": "aeolian", "bars": 16, "prog": [(0, "m9", 4), (10, "69", 4), (8, "maj9", 4), (7, "m7", 2), (7, "7b9", 2)],
     "mood": ["melancholic", "nocturnal"], "dev": ["descending_bass", "secondary_dominant", "bVI_bVII_i"],
     "rn": "i9 (4) | bVII69 (4) | bVImaj9 (4) | v7 V7b9 (descending tetrachord)"},
    {"id": "P73", "mode": "ionian", "bars": 8, "prog": [(0, "add9", 1), (0, "aug", 1), (0, "6", 1), (0, "7", 1), (5, "maj9", 2), (5, "m6", 2)],
     "mood": ["heroic-game", "uplifting"], "dev": ["line_cliche", "modal_interchange", "secondary_dominant"],
     "rn": "Iadd9 I+ I6 I7 | IVmaj9 | iv6 - rising inner line 5-#5-6-b7"},
    {"id": "P74", "mode": "aeolian", "bars": 8, "prog": [(0, "sus2", 4), (8, "sus2", 2), (10, "sus4", 2)],
     "mood": ["oceanic", "dreamy"], "dev": ["sus", "bVI_bVII_i", "diatonic_loop"],
     "rn": "isus2 (4) | bVIsus2 | bVIIsus4 (open, third-less: intros / outros / blends)"},
    {"id": "P75", "mode": "aeolian", "bars": 8, "prog": [(0, "5", 4), (10, "5", 2), (8, "5", 2)],
     "mood": ["mysterious", "nocturnal"], "dev": ["static", "diatonic_loop", "descending_bass"],
     "rn": "i5 (4) | bVII5 | bVI5 (bare fifths: mode-neutral drone bed)"},
    {"id": "P76", "mode": "ionian", "bars": 8, "prog": [(0, "maj9", 3), (1, "dim7", 1), (2, "m9", 2), (7, "13sus4", 2)],
     "mood": ["jazzy", "uplifting"], "dev": ["jazz_ii_V", "secondary_dominant", "stepwise", "sus"],
     "rn": "Imaj9 (3) #Idim7 | ii9 | V13sus4"},
    {"id": "P77", "mode": "aeolian", "bars": 8, "prog": [(0, "madd9", 2), (0, "mMaj7", 2), (0, "m7", 2), (0, "m6", 2)],
     "mood": ["melancholic", "mysterious", "nocturnal"], "dev": ["line_cliche", "descending_bass"], "bass": [0, 11, 10, 9],
     "rn": "i(add9) | i(maj7)/7 | i7/b7 | i6/6 (chromatic line cliche in the bass 1-7-b7-6)"},
    {"id": "P78", "mode": "dorian", "bars": 8, "prog": [(0, "m9", 2), (2, "m7", 2), (3, "maj9", 2), (5, "13", 2)],
     "mood": ["jazzy", "uplifting"], "dev": ["dorian_vamp", "stepwise"],
     "rn": "i9 | ii7 | bIIImaj9 | IV13 (rising stepwise)"},
    {"id": "P79", "mode": "dorian", "bars": 8, "prog": [(0, "m11", 2), (7, "m9", 2), (10, "maj9", 2), (5, "9sus4", 2)],
     "mood": ["oceanic", "nocturnal"], "dev": ["dorian_vamp", "sus"],
     "rn": "i11 | v9 | bVIImaj9 | IV9sus4"},
    {"id": "P80", "mode": "dorian", "bars": 16, "prog": [(0, "m69", 4), (5, "9", 4), (10, "maj9", 4), (7, "m7", 2), (5, "13sus4", 2)],
     "mood": ["jazzy", "dreamy"], "dev": ["dorian_vamp", "sus"],
     "rn": "i69 (4) | IV9 (4) | bVIImaj9 (4) | v7 IV13sus4"},
    {"id": "P81", "mode": "dorian", "bars": 4, "prog": [(0, "m69", 2), (10, "maj9", 2)],
     "mood": ["dreamy", "uplifting"], "dev": ["dorian_vamp", "two_chord"],
     "rn": "i69 | bVIImaj9"},
    {"id": "P82", "mode": "lydian", "bars": 8, "prog": [(0, "maj7#11", 2), (4, "m7", 2), (2, "add9", 2), (11, "m7", 2)],
     "mood": ["uplifting", "heroic-game", "dreamy"], "dev": ["lydian_vamp", "diatonic_loop"],
     "rn": "Imaj7#11 | iii7 | IIadd9 | vii7"},
    {"id": "P83", "mode": "lydian", "bars": 16, "prog": [(0, "maj9#11", 4), (9, "m9", 4), (4, "m7", 4), (2, "9", 2), (11, "m7", 2)],
     "mood": ["dreamy", "oceanic"], "dev": ["lydian_vamp", "diatonic_loop"],
     "rn": "Imaj9#11 (4) | vi9 (4) | iii7 (4) | II9 vii7"},
    {"id": "P84", "mode": "mixolydian", "bars": 8, "prog": [(0, "add9", 2), (7, "m9", 2), (10, "maj9", 2), (5, "69", 2)],
     "mood": ["uplifting", "heroic-game"], "dev": ["mixolydian", "diatonic_loop"],
     "rn": "Iadd9 | v9 | bVIImaj9 | IV69"},
    {"id": "P85", "mode": "mixolydian", "bars": 8, "prog": [(0, "13", 2), (10, "maj9", 2), (7, "m7", 2), (10, "69", 2)],
     "mood": ["jazzy", "nocturnal"], "dev": ["mixolydian", "diatonic_loop"],
     "rn": "I13 | bVIImaj9 | v7 | bVII69"},
    {"id": "P86", "mode": "phrygian", "bars": 8, "prog": [(0, "m7add11", 2), (8, "maj7", 2), (1, "maj7#11", 2), (10, "m7", 2)],
     "mood": ["mysterious", "melancholic"], "dev": ["phrygian_vamp", "diatonic_loop"],
     "rn": "i7(11) | bVImaj7 | bIImaj7#11 | bvii7"},
]


COLOUR_LADDER = {   # per chord family: index = colour level 0 (bare) .. 5 (richest)
    "minor":    ["5", "sus2", "madd9", "m7", "m9", "m11"],
    "minor6":   ["5", "sus2", "madd9", "m6", "m69", "m69"],
    "minmaj":   ["5", "sus2", "madd9", "mMaj7", "mMaj9", "mMaj9"],
    "halfdim":  ["m7b5", "m7b5", "m7b5", "m7b5", "m7b5", "m7b5"],
    "major":    ["5", "sus2", "add9", "maj7", "maj9", "maj9#11"],
    "dominant": ["5", "sus4", "7sus4", "7", "9", "13"],
    "sus":      ["5", "sus4", "sus4", "7sus4", "9sus4", "13sus4"],
    "open":     ["5", "5", "5", "5", "5", "5"],
    "dim":      ["dim7", "dim7", "dim7", "dim7", "dim7", "dim7"],
    "aug":      ["aug", "aug", "aug", "aug", "aug", "aug"],
}
OFF_LADDER_LEVEL = {"m7add11": 4, "mb6": 3, "maj7#11": 4, "6": 3, "69": 4, "7b9": 4, "7#9": 4, "7#11": 4, "sus2": 1}   # colour level of qualities that are not on their family ladder
COLOUR_LOCK_TAGS = ["line_cliche", "planing_m9", "planing_maj7"]   # progressions whose qualities must stay as written

PENT_SUPERIMPOSE = {   # chord family -> [(semitones above the chord root, pentatonic type, degrees it yields)]
    "minor":    [(0, "min", "R b3 4 5 b7"), (7, "min", "5 b7 R 9 11"), (2, "min", "9 11 5 13 R")],
    "minor6":   [(2, "min", "9 11 5 13 R"), (7, "min", "5 b7 R 9 11")],
    "major":    [(0, "maj", "R 9 3 5 6"), (7, "maj", "5 6 7 9 3"), (2, "maj", "9 3 #11 6 7")],
    "dominant": [(0, "maj", "R 9 3 5 13"), (10, "maj", "b7 R 9 11 5")],
    "sus":      [(10, "maj", "b7 R 9 11 5"), (5, "maj", "11 5 13 R 9")],
}
PENT = {"min": [0, 3, 5, 7, 10], "maj": [0, 2, 4, 7, 9]}


# Register limits, low-interval limits, instrument ranges and avoid notes (pure data).

LOW_INTERVAL_LIMIT = {   # interval in semitones -> lowest allowed MIDI note for the LOWER pitch of that interval
    1: 52, 2: 51, 3: 48, 4: 46, 5: 46, 6: 46, 7: 34, 8: 43, 9: 41, 10: 41, 11: 41,
    13: 40, 14: 39, 15: 36, 16: 34}
REGISTER = {             # MIDI limits per layer: (lowest, highest, target centroid)
    # E1 41.2 Hz .. D#2 77.8 Hz : every chord root has exactly one slot here. It starts at E1 so that E, F and F#
    # roots fill the octave under 47 Hz, the floor of a full mix; the other roots sit between G1 and D#2
    "sub_root": (28, 39, None),
    "sub_any":  (29, 45, None),   # F1 43.7 Hz .. A2 110 Hz : passing notes fold into this window (above an E1 root)
    "pad":      (43, 86, 64),
    "keys":     (50, 81, 63),
}
INSTRUMENTS = {          # melodic layers: sweet range and centre used to place cells
    "bell":    {"lo": 67, "hi": 100, "centre": 82},
    "vibes":   {"lo": 55, "hi": 89,  "centre": 73},
    "ep":      {"lo": 53, "hi": 86,  "centre": 69},
    "flute":   {"lo": 67, "hi": 93,  "centre": 79},
    "lead":    {"lo": 60, "hi": 91,  "centre": 74},
    "pluck":   {"lo": 55, "hi": 93,  "centre": 72},
    "pad_top": {"lo": 64, "hi": 86,  "centre": 74},
}
ARP_REGISTER = (55, 96)  # arpeggio layer: chord root placed in 55..66, notes above 96 drop an octave

AVOID = {  # semitones above the chord root that must not be SUSTAINED (>= 4 steps) over that chord family
    "minor": [1, 4, 8, 11], "minor6": [1, 4, 8, 10], "minmaj": [1, 4, 8, 10], "halfdim": [1, 4, 7, 11],
    "major": [1, 3, 5, 8, 10], "dominant": [1, 5, 11], "sus": [1, 4, 11], "open": [1, 6],
    "dim": [1, 4, 7, 10], "aug": [5, 7, 11]}


VOICINGS = {   # semitone offsets from the chord root
    "m7":       {"pad":  [[0, 7, 10, 15], [0, 10, 15, 19], [0, 7, 15, 22], [3, 10, 12, 19]],
                 "keys": [[3, 7, 10, 12], [10, 12, 15, 19], [7, 10, 12, 15]]},
    "m9":       {"pad":  [[0, 7, 15, 22, 26], [0, 10, 15, 19, 26], [0, 7, 14, 15, 22], [3, 10, 14, 19, 24]],
                 "keys": [[3, 7, 10, 14], [10, 14, 15, 19], [7, 10, 14, 15], [3, 10, 14]]},
    "m11":      {"pad":  [[0, 7, 14, 15, 22, 29], [0, 7, 15, 17, 22, 26], [0, 5, 10, 15, 19, 26]],
                 "keys": [[3, 5, 10, 14], [10, 14, 15, 17], [5, 10, 15, 19]]},
    "m7add11":  {"pad":  [[0, 5, 10, 15, 19], [0, 7, 15, 17, 22], [0, 10, 15, 17, 24]],
                 "keys": [[3, 5, 7, 10], [10, 15, 17], [5, 10, 15], [10, 12, 15, 17]]},
    "m6":       {"pad":  [[0, 7, 15, 21], [0, 9, 15, 19], [0, 7, 9, 15]],
                 "keys": [[3, 7, 9, 12], [9, 12, 15, 19], [7, 9, 12, 15]]},
    "m69":      {"pad":  [[0, 7, 15, 21, 26], [0, 9, 14, 15, 19], [0, 7, 14, 15, 21]],
                 "keys": [[3, 7, 9, 14], [9, 14, 15, 19], [7, 9, 14, 15]]},
    "madd9":    {"pad":  [[0, 7, 14, 15], [0, 7, 15, 26], [0, 7, 15, 19, 26], [0, 7, 14, 15, 19]],
                 "keys": [[7, 12, 14, 15], [3, 7, 14], [2, 3, 7]]},
    "mMaj7":    {"pad":  [[0, 7, 11, 15], [0, 7, 15, 23], [0, 11, 15, 19]],
                 "keys": [[3, 7, 11, 12], [7, 11, 12, 15], [11, 15, 19]]},
    "mMaj9":    {"pad":  [[0, 7, 15, 23, 26], [0, 11, 15, 19, 26], [0, 7, 14, 15, 23]],
                 "keys": [[3, 7, 11, 14], [11, 14, 15, 19], [7, 11, 14, 15]]},
    "mb6":      {"pad":  [[0, 8, 15, 19], [0, 7, 8, 15], [0, 8, 12, 15, 19]],
                 "keys": [[3, 7, 8, 12], [7, 8, 12, 15], [8, 12, 15, 19]]},
    "m7b5":     {"pad":  [[0, 6, 10, 15], [0, 10, 15, 18], [0, 6, 15, 22]],
                 "keys": [[3, 6, 10, 12], [10, 12, 15, 18], [6, 10, 12, 15]]},
    "maj7":     {"pad":  [[0, 7, 11, 16], [0, 7, 16, 23], [0, 11, 16, 19], [4, 11, 12, 19]],
                 "keys": [[4, 7, 11, 12], [7, 11, 12, 16], [11, 12, 16, 19], [4, 7, 11]]},
    "maj9":     {"pad":  [[0, 7, 16, 23, 26], [0, 7, 14, 16, 23], [0, 11, 16, 19, 26], [4, 11, 14, 19, 23]],
                 "keys": [[4, 7, 11, 14], [11, 14, 16, 19], [7, 11, 14, 16], [4, 11, 14]]},
    "maj7#11":  {"pad":  [[0, 7, 16, 23, 30], [0, 7, 11, 16, 18], [0, 11, 16, 18, 23]],
                 "keys": [[4, 6, 7, 11], [11, 16, 18], [6, 11, 16], [4, 6, 11]]},
    "maj9#11":  {"pad":  [[0, 7, 14, 16, 23, 30], [0, 7, 16, 18, 23, 26], [0, 11, 16, 18, 26]],
                 "keys": [[4, 6, 11, 14], [11, 14, 16, 18], [6, 11, 14, 16]]},
    "6":        {"pad":  [[0, 7, 16, 21], [0, 9, 16, 19], [0, 7, 9, 16]],
                 "keys": [[4, 7, 9, 12], [9, 12, 16, 19], [7, 9, 12, 16]]},
    "69":       {"pad":  [[0, 7, 14, 16, 21], [0, 9, 14, 19, 28], [0, 7, 16, 21, 26]],
                 "keys": [[4, 9, 14, 19], [9, 14, 16, 19], [7, 9, 14, 16]]},
    "add9":     {"pad":  [[0, 7, 14, 16], [0, 7, 16, 26], [0, 7, 16, 19, 26], [0, 7, 14, 16, 19]],
                 "keys": [[7, 12, 14, 16], [4, 7, 14], [2, 4, 7]]},
    "7":        {"pad":  [[0, 10, 16, 19], [0, 7, 10, 16], [0, 7, 16, 22]],
                 "keys": [[4, 7, 10, 12], [10, 12, 16, 19], [10, 16, 19], [4, 10, 12]]},
    "9":        {"pad":  [[0, 10, 16, 19, 26], [0, 7, 16, 22, 26], [0, 10, 14, 16, 19]],
                 "keys": [[4, 7, 10, 14], [10, 14, 16, 19], [4, 10, 14]]},
    "13":       {"pad":  [[0, 10, 16, 21, 26], [0, 10, 14, 16, 21], [0, 7, 10, 16, 21]],
                 "keys": [[10, 14, 16, 21], [4, 9, 10, 14], [10, 16, 21]]},
    "7b9":      {"pad":  [[0, 10, 16, 19, 25], [0, 7, 16, 22, 25], [0, 10, 13, 16, 19]],
                 "keys": [[4, 7, 10, 13], [10, 13, 16, 19], [4, 10, 13]]},
    "7#9":      {"pad":  [[0, 10, 16, 27], [0, 7, 16, 22, 27], [0, 10, 16, 19, 27]],
                 "keys": [[4, 10, 15], [4, 7, 10, 15], [10, 15, 16, 19]]},
    "7#11":     {"pad":  [[0, 10, 16, 18], [0, 7, 10, 16, 18], [0, 7, 16, 18, 22]],
                 "keys": [[4, 6, 10], [10, 16, 18], [4, 6, 7, 10]]},
    "sus2":     {"pad":  [[0, 7, 14, 19], [0, 7, 12, 14, 19], [0, 7, 14, 19, 24]],
                 "keys": [[7, 12, 14], [2, 7, 12], [0, 7, 14]]},
    "sus4":     {"pad":  [[0, 7, 12, 17], [0, 5, 12, 19], [0, 7, 17, 24]],
                 "keys": [[5, 7, 12], [7, 12, 17], [0, 5, 7]]},
    "7sus4":    {"pad":  [[0, 7, 10, 17], [0, 10, 17, 19], [0, 5, 10, 19]],
                 "keys": [[5, 7, 10, 12], [10, 12, 17, 19], [7, 10, 12, 17]]},
    "9sus4":    {"pad":  [[0, 10, 14, 17], [0, 7, 10, 14, 17], [0, 10, 17, 19, 26]],
                 "keys": [[5, 10, 14], [10, 14, 17], [5, 7, 10, 14], [10, 14, 17, 19]]},
    "13sus4":   {"pad":  [[0, 10, 14, 17, 21], [0, 7, 10, 17, 21, 26], [0, 10, 17, 21, 26]],
                 "keys": [[10, 14, 17, 21], [5, 9, 10, 14], [9, 10, 14, 17]]},
    "5":        {"pad":  [[0, 7, 12, 19], [0, 12, 19, 24], [0, 7, 19, 24]],
                 "keys": [[7, 12, 19], [0, 7, 12], [12, 19, 24]]},
    "dim7":     {"pad":  [[0, 6, 9, 15], [0, 9, 15, 18], [0, 6, 15, 21]],
                 "keys": [[3, 6, 9, 12], [6, 9, 12, 15], [9, 12, 15, 18]]},
    "aug":      {"pad":  [[0, 8, 16, 24], [0, 8, 12, 16], [0, 8, 16, 20]],
                 "keys": [[4, 8, 12], [8, 12, 16], [0, 4, 8]]},
}


MELODIC_CELLS = [
    {"id": "M01", "name": "ninth_rise", "bars": 2, "rel": "key", "scale": "min9_pent", "role": "hook",
     "mood": ["dreamy", "oceanic"], "modes": ["aeolian", "dorian"], "inst": ["bell", "vibes"],
     "notes": [(0, 3, 3, 0), (3, 3, 4, 0), (6, 10, 1, 1), (16, 3, 2, 1), (19, 3, 1, 1), (22, 10, 3, 0)]},
    {"id": "M02", "name": "ninth_fall", "bars": 2, "rel": "key", "scale": "min9_pent", "role": "answer",
     "mood": ["dreamy", "melancholic"], "modes": ["aeolian", "dorian"], "inst": ["bell", "vibes"],
     "notes": [(2, 2, 4, 0), (4, 2, 3, 0), (6, 4, 2, 0), (10, 2, 1, 0), (12, 16, 0, 0)]},
    {"id": "M03", "name": "tresillo_bells", "bars": 1, "rel": "key", "scale": "min_pent", "role": "hook",
     "mood": ["dreamy", "uplifting"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "pluck"],
     "notes": [(0, 3, 3, 0), (3, 3, 0, 1), (6, 2, 4, 0), (8, 3, 3, 0), (11, 3, 2, 0), (14, 2, 3, 0)]},
    {"id": "M04", "name": "glass_fifths", "bars": 2, "rel": "key", "scale": "min_pent", "role": "hook",
     "mood": ["mysterious", "nocturnal"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "vibes"],
     "notes": [(0, 6, 0, 0), (6, 10, 3, 0), (16, 6, 2, 0), (22, 4, 1, 0), (26, 6, 0, 0)]},
    {"id": "M05", "name": "sixth_sigh", "bars": 2, "rel": "key", "scale": "aeolian", "role": "hook",
     "mood": ["melancholic", "nocturnal"], "modes": ["aeolian"], "inst": ["ep", "lead"],
     "notes": [(0, 4, 5, 0), (4, 8, 4, 0), (12, 2, 2, 0), (14, 2, 3, 0), (16, 6, 4, 0), (22, 10, 1, 0)]},
    {"id": "M06", "name": "dorian_lift", "bars": 2, "rel": "key", "scale": "dorian", "role": "hook",
     "mood": ["jazzy", "uplifting"], "modes": ["dorian"], "inst": ["ep", "vibes"],
     "notes": [(0, 2, 4, 0), (2, 2, 5, 0), (4, 6, 6, 0), (10, 2, 5, 0), (12, 4, 4, 0), (16, 6, 2, 0),
               (22, 2, 3, 0), (24, 8, 4, 0)]},
    {"id": "M07", "name": "tide_arc", "bars": 4, "rel": "key", "scale": "aeolian", "role": "hook",
     "mood": ["oceanic", "dreamy"], "modes": ["aeolian"], "inst": ["flute", "lead"],
     "notes": [(0, 12, 4, 0), (12, 4, 6, 0), (16, 10, 0, 1), (26, 2, 6, 0), (28, 4, 4, 0), (32, 8, 3, 0),
               (40, 4, 2, 0), (44, 4, 3, 0), (48, 14, 1, 0)]},
    {"id": "M08", "name": "tide_reply", "bars": 4, "rel": "key", "scale": "aeolian", "role": "answer",
     "mood": ["oceanic", "melancholic"], "modes": ["aeolian"], "inst": ["flute", "lead"],
     "notes": [(8, 4, 2, 0), (12, 4, 3, 0), (16, 12, 4, 0), (28, 2, 3, 0), (30, 2, 2, 0), (32, 12, 0, 0),
               (44, 4, 6, -1), (48, 12, 0, 0)]},
    {"id": "M09", "name": "pent_run_up", "bars": 1, "rel": "key", "scale": "min_pent", "role": "fill",
     "mood": ["jazzy", "uplifting"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["vibes", "ep"],
     "notes": [(8, 1, 0, 0), (9, 1, 1, 0), (10, 1, 2, 0), (11, 1, 3, 0), (12, 1, 4, 0), (13, 1, 0, 1),
               (14, 1, 1, 1), (15, 1, 2, 1)]},
    {"id": "M10", "name": "dotted_cascade", "bars": 1, "rel": "key", "scale": "min9_pent", "role": "fill",
     "mood": ["dreamy", "oceanic"], "modes": ["aeolian", "dorian"], "inst": ["bell", "pluck"],
     "notes": [(0, 3, 1, 1), (3, 3, 4, 0), (6, 3, 3, 0), (9, 3, 2, 0), (12, 4, 1, 0)]},
    {"id": "M11", "name": "pickup_three", "bars": 1, "rel": "key", "scale": "min_pent", "role": "fill",
     "mood": ["uplifting", "heroic-game"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "lead"],
     "notes": [(13, 1, 3, 0), (14, 1, 4, 0), (15, 1, 0, 1)]},
    {"id": "M12", "name": "seventh_push", "bars": 1, "rel": "key", "scale": "min_pent", "role": "hook",
     "mood": ["nocturnal", "mysterious"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "lead"],
     "notes": [(6, 2, 4, 0), (8, 8, 0, 1)]},
    {"id": "M13", "name": "fourth_hang", "bars": 1, "rel": "key", "scale": "min_pent", "role": "answer",
     "mood": ["mysterious", "nocturnal"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "lead"],
     "notes": [(6, 2, 3, 0), (8, 8, 2, 0)]},
    {"id": "M14", "name": "octave_echo", "bars": 2, "rel": "key", "scale": "min9_pent", "role": "hook",
     "mood": ["dreamy", "nocturnal"], "modes": ["aeolian", "dorian"], "inst": ["bell", "pluck"],
     "notes": [(0, 2, 1, 1), (2, 6, 2, 1), (8, 8, 4, 0), (16, 2, 1, 0), (18, 6, 2, 0), (24, 8, 4, -1)]},
    {"id": "M15", "name": "soul_lick", "bars": 2, "rel": "key", "scale": "dorian", "role": "hook",
     "mood": ["jazzy", "nocturnal"], "modes": ["dorian"], "inst": ["ep", "vibes"],
     "notes": [(0, 3, 2, 0), (3, 3, 3, 0), (6, 2, 4, 0), (8, 6, 6, 0), (14, 2, 4, 0), (16, 3, 5, 0), (19, 3, 4, 0),
               (22, 2, 3, 0), (24, 8, 4, 0)]},
    {"id": "M16", "name": "lament_line", "bars": 4, "rel": "key", "scale": "aeolian", "role": "hook",
     "mood": ["melancholic", "nocturnal"], "modes": ["aeolian"], "inst": ["lead", "flute"],
     "notes": [(0, 6, 0, 1), (6, 10, 6, 0), (16, 6, 5, 0), (22, 10, 4, 0), (32, 6, 3, 0), (38, 6, 2, 0),
               (44, 4, 1, 0), (48, 14, 2, 0)]},
    {"id": "M17", "name": "pedal_fifth", "bars": 4, "rel": "key", "scale": "min_pent", "role": "pad-top-line",
     "mood": ["oceanic", "dreamy"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["pad_top"],
     "notes": [(0, 48, 3, 0), (48, 16, 4, 0)]},
    {"id": "M18", "name": "slow_descent", "bars": 4, "rel": "key", "scale": "min9_pent", "role": "pad-top-line",
     "mood": ["melancholic", "nocturnal"], "modes": ["aeolian", "dorian"], "inst": ["pad_top"],
     "notes": [(0, 16, 2, 1), (16, 16, 1, 1), (32, 16, 0, 1), (48, 16, 4, 0)]},
    {"id": "M19", "name": "slow_rise", "bars": 4, "rel": "key", "scale": "min_pent", "role": "pad-top-line",
     "mood": ["uplifting", "heroic-game"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["pad_top"],
     "notes": [(0, 32, 3, 0), (32, 16, 4, 0), (48, 16, 0, 1)]},
    {"id": "M20", "name": "sus_resolve", "bars": 2, "rel": "key", "scale": "min_pent", "role": "pad-top-line",
     "mood": ["melancholic", "mysterious"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["pad_top"],
     "notes": [(0, 24, 2, 0), (24, 8, 1, 0)]},
    {"id": "M21", "name": "ninth_pedal", "bars": 4, "rel": "key", "scale": "min9_pent", "role": "pad-top-line",
     "mood": ["dreamy", "oceanic"], "modes": ["aeolian", "dorian"], "inst": ["pad_top"],
     "notes": [(0, 32, 1, 1), (32, 8, 2, 1), (40, 24, 1, 1)]},
    {"id": "M22", "name": "dorian_bell", "bars": 1, "rel": "key", "scale": "min6_pent", "role": "hook",
     "mood": ["jazzy", "nocturnal"], "modes": ["dorian"], "inst": ["bell", "vibes"],
     "notes": [(0, 3, 4, 0), (3, 3, 3, 0), (6, 2, 1, 0), (8, 8, 2, 0)]},
    {"id": "M23", "name": "ep_turn", "bars": 1, "rel": "key", "scale": "dorian", "role": "fill",
     "mood": ["jazzy", "uplifting"], "modes": ["dorian"], "inst": ["ep", "vibes"],
     "notes": [(10, 1, 4, 0), (11, 1, 5, 0), (12, 1, 6, 0), (13, 1, 5, 0), (14, 2, 4, 0)]},
    {"id": "M24", "name": "phrygian_shadow", "bars": 2, "rel": "key", "scale": "phrygian", "role": "hook",
     "mood": ["mysterious", "nocturnal"], "modes": ["phrygian"], "inst": ["lead", "flute"],
     "notes": [(0, 6, 0, 1), (6, 10, 1, 1), (16, 4, 0, 1), (20, 4, 6, 0), (24, 8, 4, 0)]},
    {"id": "M25", "name": "anticipated_hold", "bars": 2, "rel": "key", "scale": "min_pent", "role": "answer",
     "mood": ["dreamy", "oceanic"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["bell", "lead"],
     "notes": [(14, 2, 4, 0), (16, 14, 0, 1)]},
    {"id": "M26", "name": "question_mark", "bars": 2, "rel": "key", "scale": "min9_pent", "role": "hook",
     "mood": ["mysterious", "jazzy"], "modes": ["aeolian", "dorian"], "inst": ["vibes", "ep"],
     "notes": [(0, 2, 0, 0), (2, 2, 1, 0), (4, 4, 2, 0), (8, 3, 3, 0), (11, 5, 4, 0), (16, 12, 1, 1)]},
    {"id": "M27", "name": "full_stop", "bars": 2, "rel": "key", "scale": "min9_pent", "role": "answer",
     "mood": ["melancholic", "nocturnal"], "modes": ["aeolian", "dorian"], "inst": ["vibes", "ep"],
     "notes": [(0, 3, 2, 1), (3, 3, 1, 1), (6, 4, 4, 0), (10, 6, 3, 0), (16, 2, 2, 0), (18, 2, 1, 0),
               (20, 12, 0, 0)]},
    {"id": "M28", "name": "rolling_thirds", "bars": 2, "rel": "key", "scale": "aeolian", "role": "hook",
     "mood": ["uplifting", "oceanic"], "modes": ["aeolian"], "inst": ["bell", "pluck"],
     "notes": [(0, 3, 2, 0), (3, 3, 4, 0), (6, 2, 3, 0), (8, 3, 5, 0), (11, 3, 4, 0), (14, 2, 6, 0), (16, 6, 4, 0),
               (22, 2, 2, 0), (24, 8, 3, 0)]},
    {"id": "M29", "name": "night_call", "bars": 2, "rel": "key", "scale": "min_pent", "role": "hook",
     "mood": ["nocturnal", "melancholic"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["lead", "ep"],
     "notes": [(0, 8, 0, 0), (8, 2, 1, 0), (10, 6, 2, 0), (16, 10, 3, 0), (26, 2, 2, 0), (28, 4, 1, 0)]},
    {"id": "M30", "name": "night_answer", "bars": 2, "rel": "key", "scale": "min_pent", "role": "answer",
     "mood": ["nocturnal", "melancholic"], "modes": ["aeolian", "dorian", "phrygian"], "inst": ["lead", "ep"],
     "notes": [(4, 4, 4, 0), (8, 4, 3, 0), (12, 4, 2, 0), (16, 4, 1, 0), (20, 12, 0, 0)]},
    {"id": "J01", "name": "y2k_bells", "bars": 2, "rel": "key", "scale": "maj7_pent", "role": "hook",
     "mood": ["uplifting", "heroic-game"], "modes": ["ionian", "lydian"], "inst": ["bell", "pluck"],
     "notes": [(0, 3, 2, 0), (3, 3, 3, 0), (6, 2, 4, 0), (8, 6, 1, 1), (14, 2, 4, 0), (16, 3, 3, 0), (19, 3, 2, 0),
               (22, 10, 1, 0)]},
    {"id": "J02", "name": "lydian_glint", "bars": 2, "rel": "key", "scale": "lydian", "role": "hook",
     "mood": ["dreamy", "oceanic"], "modes": ["lydian"], "inst": ["bell", "vibes"],
     "notes": [(0, 4, 2, 0), (4, 2, 3, 0), (6, 10, 4, 0), (16, 6, 6, 0), (22, 4, 5, 0), (26, 6, 3, 0)]},
    {"id": "J03", "name": "sunrise_pent", "bars": 2, "rel": "key", "scale": "maj_pent", "role": "hook",
     "mood": ["uplifting", "dreamy"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["ep", "bell"],
     "notes": [(0, 2, 3, 0), (2, 4, 4, 0), (6, 2, 2, 0), (8, 8, 3, 0), (16, 2, 1, 0), (18, 4, 2, 0),
               (22, 10, 0, 0)]},
    {"id": "J04", "name": "sunrise_reply", "bars": 2, "rel": "key", "scale": "maj_pent", "role": "answer",
     "mood": ["uplifting", "dreamy"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["ep", "bell"],
     "notes": [(4, 2, 2, 0), (6, 2, 3, 0), (8, 4, 4, 0), (12, 4, 3, 0), (16, 6, 2, 0), (22, 2, 1, 0),
               (24, 8, 0, 0)]},
    {"id": "J05", "name": "seventh_float", "bars": 4, "rel": "key", "scale": "maj7_pent", "role": "pad-top-line",
     "mood": ["dreamy", "oceanic"], "modes": ["ionian", "lydian"], "inst": ["pad_top"],
     "notes": [(0, 32, 4, 0), (32, 16, 1, 1), (48, 16, 3, 0)]},
    {"id": "J06", "name": "save_point", "bars": 2, "rel": "key", "scale": "maj_pent", "role": "hook",
     "mood": ["heroic-game", "uplifting"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["bell", "lead"],
     "notes": [(0, 2, 3, 0), (2, 2, 0, 1), (4, 4, 1, 1), (8, 6, 2, 1), (14, 2, 1, 1), (16, 4, 0, 1), (20, 4, 3, 0),
               (24, 8, 4, 0)]},
    {"id": "J07", "name": "lydian_fall", "bars": 2, "rel": "key", "scale": "lydian", "role": "answer",
     "mood": ["dreamy", "oceanic"], "modes": ["lydian"], "inst": ["flute", "vibes"],
     "notes": [(2, 2, 6, 0), (4, 2, 5, 0), (6, 2, 4, 0), (8, 8, 3, 0), (16, 8, 2, 0), (24, 4, 1, 0), (28, 4, 2, 0)]},
    {"id": "J08", "name": "sparkle_up", "bars": 1, "rel": "key", "scale": "maj7_pent", "role": "fill",
     "mood": ["uplifting", "heroic-game"], "modes": ["ionian", "lydian"], "inst": ["bell", "pluck"],
     "notes": [(12, 1, 4, 0), (13, 1, 1, 1), (14, 1, 2, 1), (15, 1, 3, 1)]},
    {"id": "J09", "name": "sixth_sway", "bars": 1, "rel": "key", "scale": "maj_pent", "role": "hook",
     "mood": ["dreamy", "jazzy"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["ep", "vibes"],
     "notes": [(0, 3, 4, 0), (3, 3, 3, 0), (6, 2, 2, 0), (8, 8, 3, 0)]},
    {"id": "J10", "name": "mixolydian_wave", "bars": 2, "rel": "key", "scale": "mixolydian", "role": "hook",
     "mood": ["oceanic", "heroic-game"], "modes": ["mixolydian"], "inst": ["lead", "flute"],
     "notes": [(0, 6, 4, 0), (6, 2, 6, 0), (8, 8, 5, 0), (16, 4, 4, 0), (20, 4, 2, 0), (24, 8, 1, 0)]},
    {"id": "J11", "name": "third_pedal", "bars": 4, "rel": "key", "scale": "maj_pent", "role": "pad-top-line",
     "mood": ["uplifting", "dreamy"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["pad_top"],
     "notes": [(0, 32, 2, 0), (32, 16, 1, 0), (48, 16, 2, 0)]},
    {"id": "J12", "name": "ionian_arc", "bars": 4, "rel": "key", "scale": "ionian", "role": "hook",
     "mood": ["uplifting", "melancholic"], "modes": ["ionian"], "inst": ["flute", "lead"],
     "notes": [(0, 8, 4, 0), (8, 4, 5, 0), (12, 4, 6, 0), (16, 12, 0, 1), (28, 4, 6, 0), (32, 8, 5, 0),
               (40, 4, 4, 0), (44, 4, 2, 0), (48, 12, 1, 0)]},
    {"id": "J13", "name": "ionian_reply", "bars": 4, "rel": "key", "scale": "ionian", "role": "answer",
     "mood": ["uplifting", "dreamy"], "modes": ["ionian"], "inst": ["flute", "lead"],
     "notes": [(8, 4, 2, 0), (12, 4, 3, 0), (16, 12, 4, 0), (28, 4, 2, 0), (32, 10, 1, 0), (42, 6, 6, -1),
               (48, 12, 0, 0)]},
    {"id": "J14", "name": "pent_tumble", "bars": 1, "rel": "key", "scale": "maj_pent", "role": "fill",
     "mood": ["dreamy", "jazzy"], "modes": ["ionian", "lydian", "mixolydian"], "inst": ["vibes", "ep"],
     "notes": [(8, 1, 2, 1), (9, 1, 1, 1), (10, 1, 0, 1), (11, 1, 4, 0), (12, 1, 3, 0), (13, 1, 2, 0),
               (14, 2, 1, 0)]},
    {"id": "J15", "name": "mixo_turn", "bars": 1, "rel": "key", "scale": "mixolydian", "role": "fill",
     "mood": ["oceanic", "heroic-game"], "modes": ["mixolydian"], "inst": ["lead", "flute"],
     "notes": [(10, 2, 1, 0), (12, 1, 2, 0), (13, 1, 4, 0), (14, 1, 5, 0), (15, 1, 6, 0)]},
    {"id": "X01", "name": "pentad_climb", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["dreamy", "uplifting"], "modes": ["any"], "inst": ["pluck", "bell"],
     "notes": [(0, 3, 0, 0), (3, 3, 1, 0), (6, 3, 2, 0), (9, 3, 3, 0), (12, 4, 4, 0)]},
    {"id": "X02", "name": "pentad_wave", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["oceanic", "dreamy"], "modes": ["any"], "inst": ["pluck", "ep"],
     "notes": [(0, 2, 0, 0), (2, 2, 2, 0), (4, 2, 3, 0), (6, 2, 4, 0), (8, 2, 3, 0), (10, 2, 2, 0), (12, 2, 1, 0),
               (14, 2, 2, 0)]},
    {"id": "X03", "name": "ninth_drip", "bars": 2, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["dreamy", "nocturnal"], "modes": ["any"], "inst": ["bell", "vibes"],
     "notes": [(0, 6, 4, 0), (6, 6, 3, 0), (12, 4, 2, 0), (16, 6, 4, 0), (22, 6, 2, 0), (28, 4, 1, 0)]},
    {"id": "X04", "name": "tresillo_broken", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["uplifting", "jazzy"], "modes": ["any"], "inst": ["pluck", "vibes"],
     "notes": [(0, 3, 0, 0), (3, 3, 2, 0), (6, 2, 4, 0), (8, 3, 3, 0), (11, 3, 2, 0), (14, 2, 1, 0)]},
    {"id": "X05", "name": "shimmer_16", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["dreamy", "heroic-game"], "modes": ["any"], "inst": ["pluck", "bell"],
     "notes": [(0, 1, 4, 0), (1, 1, 3, 0), (2, 1, 2, 0), (4, 1, 4, 0), (5, 1, 3, 0), (7, 1, 2, 0), (8, 1, 4, 0),
               (10, 1, 3, 0), (11, 1, 2, 0), (13, 1, 4, 0), (14, 1, 3, 0), (15, 1, 2, 0)]},
    {"id": "X06", "name": "planing_hook", "bars": 1, "rel": "chord", "scale": "chord_pent", "role": "hook",
     "mood": ["nocturnal", "mysterious"], "modes": ["any"], "inst": ["bell", "ep"],
     "notes": [(0, 3, 3, 0), (3, 3, 4, 0), (6, 6, 0, 1), (12, 4, 4, 0)]},
    {"id": "X07", "name": "guide_answer", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "answer",
     "mood": ["jazzy", "melancholic"], "modes": ["any"], "inst": ["ep", "vibes"],
     "notes": [(4, 2, 3, 0), (6, 2, 4, 0), (8, 8, 1, 1)]},
    {"id": "X08", "name": "fifth_ping", "bars": 2, "rel": "chord", "scale": "chord_pentad", "role": "arp",
     "mood": ["mysterious", "oceanic"], "modes": ["any"], "inst": ["bell", "pluck"],
     "notes": [(0, 8, 2, 1), (11, 5, 4, 0), (16, 8, 2, 1), (27, 5, 3, 0)]},
    {"id": "X09", "name": "pentad_pickup", "bars": 1, "rel": "chord", "scale": "chord_pentad", "role": "fill",
     "mood": ["nocturnal", "mysterious"], "modes": ["any"], "inst": ["bell", "pluck"],
     "notes": [(10, 2, 2, 0), (12, 1, 3, 0), (13, 1, 4, 0), (14, 2, 2, 1)]},
]


BASS_REF = {"R": 0, "8": 12, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5, "b5": 6, "5": 7, "b6": 8, "6": 9, "b7": 10, "7": 11, "7_": -1, "b7_": -2, "6_": -3, "b6_": -4, "5_": -5, "b5_": -6, "4_": -7}
BASS_REF_ADAPT = {   # per chord family: replace pitch_ref tokens so one pattern fits any chord
    "minor":     {},
    "minor6":    {"b7": "6", "b7_": "6_"},
    "minmaj":    {"b7": "7", "b7_": "7_"},
    "halfdim":   {"5": "b5", "5_": "b5_"},
    "major":     {"b3": "3", "b7": "6", "b7_": "6_", "b5": "5", "b2": "2"},
    "dominant":  {"b3": "3"},
    "sus":       {"b3": "4"},
    "open":      {"b3": "4"},
    "dim":       {"5": "b5", "5_": "b5_", "b7": "6", "b7_": "6_"},
    "aug":       {"b3": "3", "5": "b6", "5_": "b6_"},
}

BASS_PATTERNS = [   # notes = (step16, len_steps, pitch_ref, slide_steps, vel)
    {"id": "B01", "name": "roller_33442", "tags": ["rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "R", 0, 0.8), (6, 2, "8", 0, 0.7), (10, 4, "R", 0, 1.0),
               (14, 2, "b7_", 0, 0.8), (16, 3, "R", 0, 1.0), (19, 3, "R", 0, 0.8), (22, 2, "5", 0, 0.7),
               (26, 4, "b3", 0, 0.9), (30, 2, "2", 1, 0.8)]},
    {"id": "B02", "name": "roller_latekick", "tags": ["rolling"],
     "notes": [(0, 2, "R", 0, 1.0), (3, 2, "R", 0, 0.75), (6, 2, "R", 0, 0.85), (8, 2, "b7_", 0, 0.7),
               (11, 3, "R", 0, 0.9), (14, 2, "5_", 0, 0.8), (16, 2, "R", 0, 1.0), (19, 2, "R", 0, 0.75),
               (22, 2, "R", 0, 0.85), (24, 2, "b3", 0, 0.7), (27, 3, "2", 0, 0.85), (30, 2, "b7_", 0, 0.8)]},
    {"id": "B03", "name": "roller_8ths_snaregap", "tags": ["rolling"],
     "notes": [(0, 2, "R", 0, 1.0), (2, 2, "R", 0, 0.7), (6, 2, "R", 0, 0.85), (8, 2, "R", 0, 0.7),
               (10, 2, "8", 0, 0.9), (14, 2, "R", 0, 0.8), (16, 2, "R", 0, 1.0), (18, 2, "R", 0, 0.7),
               (22, 2, "b7_", 0, 0.85), (24, 2, "R", 0, 0.7), (26, 2, "5", 0, 0.9), (30, 2, "b7_", 0, 0.8)]},
    {"id": "B04", "name": "roller_octave_bounce", "tags": ["rolling"],
     "notes": [(0, 2, "R", 0, 1.0), (2, 1, "8", 0, 0.65), (3, 3, "R", 0, 0.85), (6, 2, "8", 0, 0.7),
               (10, 3, "R", 0, 1.0), (13, 1, "8", 0, 0.6), (14, 2, "R", 0, 0.85), (16, 2, "R", 0, 1.0),
               (18, 1, "8", 0, 0.65), (19, 3, "R", 0, 0.85), (22, 2, "8", 0, 0.7), (26, 3, "b7", 0, 0.9),
               (29, 3, "5", 0, 0.8)]},
    {"id": "B05", "name": "roller_dotted_chain", "tags": ["rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "R", 0, 0.8), (6, 3, "b3", 0, 0.85), (9, 3, "R", 0, 0.8),
               (12, 4, "b7_", 0, 0.7), (16, 3, "R", 0, 1.0), (19, 3, "R", 0, 0.8), (22, 3, "4", 0, 0.85),
               (25, 3, "b3", 0, 0.8), (28, 4, "2", 0, 0.7)]},
    {"id": "B06", "name": "roller_push_tie", "tags": ["rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 2, "R", 0, 0.75), (6, 4, "5_", 0, 0.85), (10, 3, "R", 0, 0.95),
               (15, 4, "R", 0, 0.9), (19, 3, "b3", 0, 0.8), (22, 4, "4", 0, 0.85), (26, 3, "b3", 0, 0.9),
               (29, 2, "2", 0, 0.8), (31, 1, "R", 0, 0.85)]},
    {"id": "B07", "name": "roller_walkup", "tags": ["rolling", "jazzy"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "R", 0, 0.8), (6, 4, "R", 0, 0.85), (10, 3, "b7_", 0, 0.95),
               (13, 3, "R", 0, 0.8), (16, 3, "R", 0, 1.0), (19, 3, "R", 0, 0.8), (22, 2, "5_", 0, 0.85),
               (26, 2, "6_", 0, 0.9), (28, 2, "b7_", 0, 0.85), (30, 2, "7_", 0, 0.85)]},
    {"id": "B08", "name": "roller_ghosts", "tags": ["rolling"],
     "notes": [(0, 2, "R", 0, 1.0), (2, 1, "R", 0, 0.5), (3, 3, "R", 0, 0.85), (7, 1, "R", 0, 0.5),
               (8, 2, "b7_", 0, 0.8), (10, 3, "R", 0, 1.0), (14, 1, "5_", 0, 0.6), (15, 1, "b7_", 0, 0.6),
               (16, 2, "R", 0, 1.0), (18, 1, "R", 0, 0.5), (19, 3, "R", 0, 0.85), (23, 1, "R", 0, 0.5),
               (24, 2, "b3", 0, 0.8), (26, 3, "R", 0, 1.0), (30, 1, "b7_", 0, 0.6), (31, 1, "7_", 0, 0.65)]},
    {"id": "B09", "name": "half_whole", "tags": ["half-time"],
     "notes": [(0, 14, "R", 0, 1.0), (14, 2, "b7_", 0, 0.7), (16, 12, "R", 0, 1.0), (28, 4, "5_", 1, 0.8)]},
    {"id": "B10", "name": "half_kicksync", "tags": ["half-time", "minimal"],
     "notes": [(0, 7, "R", 0, 1.0), (10, 6, "R", 0, 0.9), (16, 7, "R", 0, 1.0), (26, 6, "b7_", 0, 0.9)]},
    {"id": "B11", "name": "half_drop_fifth", "tags": ["half-time"],
     "notes": [(0, 10, "R", 0, 1.0), (10, 6, "5_", 0, 0.85), (16, 10, "R", 0, 1.0), (26, 4, "b3", 0, 0.85),
               (30, 2, "2", 0, 0.75)]},
    {"id": "B12", "name": "half_swell", "tags": ["half-time", "dubby"],
     "notes": [(0, 16, "R", 0, 0.95), (16, 8, "b7_", 0, 0.85), (24, 8, "5_", 2, 0.85)]},
    {"id": "B13", "name": "half_late", "tags": ["half-time"],
     "notes": [(2, 8, "R", 0, 1.0), (10, 6, "R", 0, 0.85), (18, 8, "R", 0, 1.0), (26, 6, "b3", 0, 0.85)]},
    {"id": "B14", "name": "half_octave_fall", "tags": ["half-time", "808-drop"],
     "notes": [(0, 4, "8", 0, 0.9), (4, 10, "R", 2, 1.0), (16, 4, "8", 0, 0.85), (20, 8, "R", 2, 1.0),
               (28, 4, "b7_", 0, 0.8)]},
    {"id": "B15", "name": "min_long", "tags": ["minimal", "half-time"],
     "notes": [(0, 24, "R", 0, 1.0)]},
    {"id": "B16", "name": "min_kick_stabs", "tags": ["minimal"],
     "notes": [(0, 4, "R", 0, 1.0), (10, 4, "R", 0, 0.9), (16, 4, "R", 0, 1.0), (26, 4, "R", 0, 0.9)]},
    {"id": "B17", "name": "min_second_kick", "tags": ["minimal", "call-response"],
     "notes": [(10, 6, "R", 0, 1.0), (26, 6, "R", 0, 1.0)]},
    {"id": "B18", "name": "min_tail", "tags": ["minimal"],
     "notes": [(0, 6, "R", 0, 1.0), (22, 2, "b7_", 0, 0.75), (24, 8, "R", 0, 0.95)]},
    {"id": "B19", "name": "min_drone", "tags": ["minimal"],
     "notes": [(0, 32, "R", 0, 0.85)]},
    {"id": "B20", "name": "min_two_tone", "tags": ["minimal", "half-time"],
     "notes": [(0, 12, "R", 0, 1.0), (16, 12, "5_", 0, 0.9)]},
    {"id": "B21", "name": "dub_skip", "tags": ["dubby"],
     "notes": [(0, 4, "R", 0, 1.0), (6, 2, "R", 0, 0.8), (8, 4, "b7_", 0, 0.85), (14, 2, "R", 0, 0.8),
               (16, 4, "R", 0, 1.0), (22, 2, "b3", 0, 0.8), (24, 4, "R", 0, 0.85), (30, 2, "5_", 0, 0.8)]},
    {"id": "B22", "name": "dub_slide_up", "tags": ["dubby"],
     "notes": [(0, 6, "R", 0, 1.0), (6, 2, "b7_", 0, 0.8), (8, 6, "R", 2, 0.9), (16, 6, "R", 0, 1.0),
               (22, 2, "5_", 0, 0.8), (24, 8, "R", 3, 0.9)]},
    {"id": "B23", "name": "dub_missing_one", "tags": ["dubby", "call-response"],
     "notes": [(3, 3, "R", 0, 1.0), (6, 4, "R", 0, 0.85), (11, 3, "5_", 0, 0.85), (14, 2, "b7_", 0, 0.8),
               (19, 3, "R", 0, 1.0), (22, 4, "R", 0, 0.85), (27, 3, "b3", 0, 0.85), (30, 2, "2", 0, 0.8)]},
    {"id": "B24", "name": "dub_fifths", "tags": ["dubby", "minimal"],
     "notes": [(0, 6, "R", 0, 1.0), (8, 6, "5_", 0, 0.9), (16, 6, "R", 0, 1.0), (24, 4, "b7_", 0, 0.9),
               (28, 4, "5_", 0, 0.85)]},
    {"id": "B25", "name": "dub_332", "tags": ["dubby", "rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "5_", 0, 0.8), (6, 2, "b7_", 0, 0.85), (8, 6, "R", 1, 0.9),
               (16, 3, "R", 0, 1.0), (19, 3, "5_", 0, 0.8), (22, 2, "b7_", 0, 0.85), (24, 6, "R", 1, 0.9)]},
    {"id": "B26", "name": "jazz_walk", "tags": ["jazzy"],
     "notes": [(0, 4, "R", 0, 1.0), (4, 4, "b3", 0, 0.8), (8, 4, "4", 0, 0.85), (12, 4, "5", 0, 0.8),
               (16, 4, "b7", 0, 0.95), (20, 4, "5", 0, 0.8), (24, 4, "4", 0, 0.85), (28, 4, "2", 0, 0.8)]},
    {"id": "B27", "name": "jazz_two_feel", "tags": ["jazzy", "half-time"],
     "notes": [(0, 6, "R", 0, 1.0), (6, 2, "5_", 0, 0.75), (8, 6, "R", 0, 0.9), (14, 2, "7_", 0, 0.75),
               (16, 6, "R", 0, 1.0), (22, 2, "5_", 0, 0.75), (24, 4, "b3", 0, 0.9), (28, 2, "2", 0, 0.8),
               (30, 2, "b2", 0, 0.8)]},
    {"id": "B28", "name": "jazz_synco", "tags": ["jazzy"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "b3", 0, 0.8), (6, 4, "4", 0, 0.85), (10, 2, "b5", 0, 0.75),
               (12, 4, "5", 0, 0.9), (16, 3, "b7", 0, 1.0), (19, 3, "5", 0, 0.8), (22, 4, "b3", 0, 0.85),
               (26, 3, "R", 0, 0.9), (29, 3, "7_", 0, 0.75)]},
    {"id": "B29", "name": "jazz_dorian", "tags": ["jazzy"],
     "notes": [(0, 4, "R", 0, 1.0), (6, 2, "2", 0, 0.75), (8, 4, "b3", 0, 0.85), (12, 2, "5", 0, 0.8),
               (14, 2, "6", 0, 0.8), (16, 4, "8", 0, 0.95), (20, 2, "b7", 0, 0.8), (22, 4, "5", 0, 0.85),
               (26, 2, "b3", 0, 0.8), (28, 2, "2", 0, 0.75), (30, 2, "R", 0, 0.8)]},
    {"id": "B30", "name": "jazz_pedal_pop", "tags": ["jazzy", "rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "8", 0, 0.7), (6, 2, "5", 0, 0.8), (8, 4, "R", 0, 0.9),
               (14, 2, "5_", 0, 0.75), (16, 3, "R", 0, 1.0), (19, 3, "8", 0, 0.7), (22, 2, "b7", 0, 0.8),
               (24, 4, "5", 0, 0.85), (28, 2, "4", 0, 0.8), (30, 2, "b3", 0, 0.8)]},
    {"id": "B31", "name": "808_dive", "tags": ["808-drop"],
     "notes": [(0, 2, "8", 0, 1.0), (2, 10, "R", 2, 1.0), (16, 10, "R", 0, 1.0), (26, 6, "b7_", 3, 0.85)]},
    {"id": "B32", "name": "808_long_decay", "tags": ["808-drop", "half-time"],
     "notes": [(0, 12, "R", 0, 1.0), (12, 4, "b3", 1, 0.8), (16, 8, "R", 0, 1.0), (24, 8, "5_", 3, 0.85)]},
    {"id": "B33", "name": "808_stutter", "tags": ["808-drop"],
     "notes": [(0, 1, "R", 0, 1.0), (1, 1, "R", 0, 0.7), (2, 8, "R", 0, 1.0), (10, 6, "5_", 2, 0.9),
               (16, 1, "R", 0, 1.0), (17, 1, "R", 0, 0.7), (18, 8, "R", 0, 1.0), (26, 6, "b7_", 2, 0.9)]},
    {"id": "B34", "name": "808_rise", "tags": ["808-drop", "dubby"],
     "notes": [(0, 8, "R", 0, 1.0), (8, 8, "b7_", 0, 0.9), (16, 6, "5_", 0, 0.9), (22, 10, "R", 4, 1.0)]},
    {"id": "B35", "name": "808_fall_octave", "tags": ["808-drop", "minimal"],
     "notes": [(0, 6, "R", 0, 1.0), (10, 6, "8", 0, 0.9), (16, 16, "R", 4, 1.0)]},
    {"id": "B36", "name": "808_question", "tags": ["808-drop", "call-response"],
     "notes": [(0, 10, "R", 0, 1.0), (10, 6, "b3", 1, 0.85), (16, 10, "4", 1, 0.9), (26, 6, "R", 3, 0.95)]},
    {"id": "B37", "name": "cr_statement_rest", "tags": ["call-response", "rolling"],
     "notes": [(0, 3, "R", 0, 1.0), (3, 3, "R", 0, 0.8), (6, 2, "b7_", 0, 0.8), (10, 4, "R", 0, 0.95),
               (26, 2, "5_", 0, 0.8), (28, 4, "b7_", 0, 0.85)]},
    {"id": "B38", "name": "cr_low_high", "tags": ["call-response"],
     "notes": [(0, 6, "R", 0, 1.0), (10, 4, "R", 0, 0.9), (16, 2, "8", 0, 0.85), (19, 2, "b7", 0, 0.8),
               (22, 2, "5", 0, 0.8), (26, 4, "b3", 0, 0.85)]},
    {"id": "B39", "name": "cr_after_snare", "tags": ["call-response", "minimal"],
     "notes": [(5, 3, "R", 0, 1.0), (13, 3, "b7_", 0, 0.85), (21, 3, "R", 0, 1.0), (29, 3, "5_", 0, 0.85)]},
    {"id": "B40", "name": "cr_question_answer", "tags": ["call-response", "half-time"],
     "notes": [(0, 4, "R", 0, 1.0), (6, 2, "b3", 0, 0.8), (8, 6, "2", 0, 0.85), (16, 4, "R", 0, 1.0),
               (22, 2, "b7_", 0, 0.8), (24, 8, "R", 0, 0.9)]},
    {"id": "B41", "name": "cr_long_then_roll", "tags": ["call-response", "rolling"],
     "notes": [(0, 14, "R", 0, 1.0), (16, 2, "R", 0, 0.95), (18, 2, "R", 0, 0.7), (22, 2, "b3", 0, 0.85),
               (24, 2, "R", 0, 0.7), (26, 2, "5_", 0, 0.9), (30, 2, "b7_", 0, 0.8)]},
    {"id": "B42", "name": "cr_mirror", "tags": ["call-response", "dubby"],
     "notes": [(0, 3, "R", 0, 1.0), (6, 4, "5_", 0, 0.85), (10, 4, "R", 0, 0.95), (18, 3, "R", 0, 0.95),
               (24, 2, "b7_", 0, 0.8), (26, 4, "R", 0, 0.9), (30, 2, "2", 0, 0.75)]},
]


ARP_PATTERNS = [   # notes = (step16, dur_steps, pentad_index, octave, vel); pentad = ARP_PENTAD[quality]
    {"id": "A01", "name": "up_dotted", "bars": 1, "mood": ["dreamy", "uplifting"],
     "notes": [(0, 3, 0, 0, 0.9), (3, 3, 1, 0, 0.75), (6, 3, 2, 0, 0.8), (9, 3, 3, 0, 0.75), (12, 4, 4, 0, 0.85)]},
    {"id": "A02", "name": "down_dotted", "bars": 1, "mood": ["melancholic", "oceanic"],
     "notes": [(0, 3, 4, 0, 0.9), (3, 3, 3, 0, 0.75), (6, 3, 2, 0, 0.8), (9, 3, 1, 0, 0.75), (12, 4, 0, 0, 0.85)]},
    {"id": "A03", "name": "wave_8ths", "bars": 1, "mood": ["oceanic", "dreamy"],
     "notes": [(0, 2, 0, 0, 0.9), (2, 2, 2, 0, 0.7), (4, 2, 3, 0, 0.8), (6, 2, 4, 0, 0.85), (8, 2, 3, 0, 0.75),
               (10, 2, 2, 0, 0.7), (12, 2, 1, 0, 0.75), (14, 2, 2, 0, 0.7)]},
    {"id": "A04", "name": "tresillo_x2", "bars": 1, "mood": ["uplifting", "jazzy"],
     "notes": [(0, 3, 0, 0, 0.9), (3, 3, 2, 0, 0.75), (6, 2, 4, 0, 0.85), (8, 3, 3, 0, 0.8), (11, 3, 2, 0, 0.75),
               (14, 2, 1, 0, 0.7)]},
    {"id": "A05", "name": "shimmer_16", "bars": 1, "mood": ["dreamy", "heroic-game"],
     "notes": [(0, 1, 4, 0, 0.85), (1, 1, 3, 0, 0.6), (2, 1, 2, 0, 0.7), (4, 1, 4, 0, 0.8), (5, 1, 3, 0, 0.6),
               (7, 1, 2, 0, 0.7), (8, 1, 4, 0, 0.85), (10, 1, 3, 0, 0.6), (11, 1, 2, 0, 0.7), (13, 1, 4, 0, 0.8),
               (14, 1, 3, 0, 0.6), (15, 1, 2, 0, 0.7)]},
    {"id": "A06", "name": "octave_ping", "bars": 2, "mood": ["mysterious", "nocturnal"],
     "notes": [(0, 4, 0, 0, 0.85), (6, 4, 4, 0, 0.75), (12, 4, 0, 1, 0.8), (19, 3, 3, 0, 0.7), (22, 4, 2, 0, 0.75),
               (28, 4, 4, 0, 0.8)]},
    {"id": "A07", "name": "two_bar_climb", "bars": 2, "mood": ["uplifting", "heroic-game"],
     "notes": [(0, 3, 0, 0, 0.9), (3, 3, 1, 0, 0.7), (6, 3, 2, 0, 0.75), (9, 3, 3, 0, 0.7), (12, 3, 4, 0, 0.8),
               (15, 3, 0, 1, 0.85), (18, 3, 1, 1, 0.7), (21, 3, 2, 1, 0.75), (24, 3, 3, 1, 0.7),
               (27, 5, 4, 1, 0.85)]},
    {"id": "A08", "name": "broken_tenths", "bars": 1, "mood": ["dreamy", "jazzy"],
     "notes": [(0, 2, 0, 0, 0.9), (2, 2, 1, 1, 0.75), (4, 2, 2, 0, 0.7), (6, 2, 3, 1, 0.8), (8, 2, 2, 0, 0.7),
               (10, 2, 1, 1, 0.75), (12, 2, 0, 0, 0.8), (14, 2, 4, 0, 0.75)]},
    {"id": "A09", "name": "raindrops", "bars": 2, "mood": ["oceanic", "nocturnal"],
     "notes": [(0, 3, 4, 1, 0.8), (5, 2, 2, 1, 0.6), (7, 3, 3, 0, 0.7), (12, 4, 1, 1, 0.75), (18, 3, 4, 0, 0.7),
               (21, 3, 3, 1, 0.65), (26, 3, 2, 0, 0.7), (29, 3, 0, 1, 0.8)]},
    {"id": "A10", "name": "hemiola_cycle", "bars": 1, "mood": ["jazzy", "mysterious"],
     "notes": [(0, 2, 4, 0, 0.85), (2, 2, 2, 0, 0.7), (4, 2, 3, 0, 0.75), (6, 2, 4, 0, 0.85), (8, 2, 2, 0, 0.7),
               (10, 2, 3, 0, 0.75), (12, 2, 4, 0, 0.85), (14, 2, 2, 0, 0.7)]},
    {"id": "A11", "name": "offbeat_pluck", "bars": 1, "mood": ["nocturnal", "jazzy"],
     "notes": [(2, 2, 2, 0, 0.75), (6, 2, 3, 0, 0.8), (10, 2, 4, 0, 0.85), (14, 2, 3, 0, 0.75)]},
    {"id": "A12", "name": "pedal_top", "bars": 1, "mood": ["heroic-game", "uplifting"],
     "notes": [(0, 2, 4, 0, 0.85), (2, 2, 0, 0, 0.65), (4, 2, 4, 0, 0.8), (6, 2, 1, 0, 0.65), (8, 2, 4, 0, 0.85),
               (10, 2, 2, 0, 0.65), (12, 2, 4, 0, 0.8), (14, 2, 3, 0, 0.7)]},
]

COMP_PATTERNS = [  # hits = (step16, dur_steps, part, vel); part selects notes of the current keys voicing
    {"id": "K01", "name": "whole_push", "bars": 1, "mood": ["dreamy", "oceanic"],
     "hits": [(0, 12, "all", 0.8), (14, 2, "all", 0.6)]},
    {"id": "K02", "name": "tresillo_stab", "bars": 1, "mood": ["uplifting", "jazzy"],
     "hits": [(0, 2, "all", 0.9), (3, 2, "hi3", 0.7), (6, 4, "all", 0.8)]},
    {"id": "K03", "name": "charleston", "bars": 1, "mood": ["jazzy", "nocturnal"],
     "hits": [(0, 5, "all", 0.85), (6, 6, "all", 0.75)]},
    {"id": "K04", "name": "skank_offbeats", "bars": 1, "mood": ["mysterious", "nocturnal"],
     "hits": [(2, 1, "hi3", 0.7), (6, 1, "hi3", 0.75), (10, 1, "hi3", 0.7), (14, 1, "hi3", 0.75)]},
    {"id": "K05", "name": "split_hands", "bars": 1, "mood": ["jazzy", "melancholic"],
     "hits": [(0, 8, "lo2", 0.8), (3, 3, "hi3", 0.7), (6, 6, "hi3", 0.75), (12, 4, "top", 0.6)]},
    {"id": "K06", "name": "late_answer", "bars": 1, "mood": ["nocturnal", "melancholic"],
     "hits": [(6, 4, "all", 0.8), (11, 3, "all", 0.7)]},
    {"id": "K07", "name": "breath_2bar", "bars": 2, "mood": ["dreamy", "melancholic"],
     "hits": [(0, 14, "all", 0.8), (22, 2, "hi3", 0.65), (24, 6, "all", 0.75)]},
    {"id": "K08", "name": "strum_roll", "bars": 1, "mood": ["oceanic", "dreamy"],
     "hits": [(0, 16, "low", 0.75), (1, 15, "inner", 0.7), (2, 14, "top", 0.8)]},
    {"id": "K09", "name": "dotted_pulse", "bars": 1, "mood": ["uplifting", "heroic-game"],
     "hits": [(0, 3, "all", 0.85), (3, 3, "hi3", 0.6), (6, 3, "all", 0.75), (9, 3, "hi3", 0.6), (12, 4, "all", 0.7)]},
    {"id": "K10", "name": "two_bar_sparse", "bars": 2, "mood": ["mysterious", "oceanic"],
     "hits": [(0, 6, "all", 0.8), (14, 2, "hi3", 0.6), (16, 10, "all", 0.75)]},
]


ENERGY_LAYERS = {   # energy level -> what the tonal layers do; npb = note onsets per bar of the chosen pattern / cell
    0: {"name": "air", "bass": [], "bass_npb": (0.0, 0.0),
        "keys": False, "arp_npb": (0, 4), "lead_roles": ["pad-top-line"], "lead_npb": (0.0, 1.0),
        "phrase": [], "tonal_onsets_per_bar_max": 4},
    1: {"name": "float", "bass": ["minimal"], "bass_npb": (0.5, 2.0),
        "keys": False, "arp_npb": (3, 5), "lead_roles": ["pad-top-line", "arp", "hook"], "lead_npb": (0.5, 2.25),
        "phrase": ["statement_tail"], "tonal_onsets_per_bar_max": 5},
    2: {"name": "cruise", "bass": ["half-time", "minimal", "dubby"], "bass_npb": (1.0, 3.5),
        "keys": True, "arp_npb": (0, 5), "lead_roles": ["hook", "answer"], "lead_npb": (2.0, 3.5),
        "phrase": ["statement_tail", "sparse"], "tonal_onsets_per_bar_max": 6},
    3: {"name": "roll", "bass": ["rolling", "dubby", "call-response", "808-drop"], "bass_npb": (2.0, 6.0),
        "keys": True, "arp_npb": (4, 8), "lead_roles": ["hook", "answer", "fill"], "lead_npb": (2.5, 4.0),
        "phrase": ["call_response", "aaba", "sparse", "riff"], "tonal_onsets_per_bar_max": 8},
    4: {"name": "peak", "bass": ["rolling", "jazzy", "call-response"], "bass_npb": (3.0, 8.0),
        "keys": True, "arp_npb": (5, 12), "lead_roles": ["hook", "answer", "fill"], "lead_npb": (3.0, 6.0),
        "phrase": ["call_response", "aaba", "riff"], "tonal_onsets_per_bar_max": 12},
}

SECTION_FORMS = {   # (section, bars, energy); all boundaries are multiples of 16 bars
    "brief_80":   [("intro", 16, 1), ("main_a", 32, 3), ("main_b", 16, 4), ("outro", 16, 1)],
    "short_96":   [("intro", 16, 1), ("main_a", 32, 3), ("breakdown", 16, 1), ("main_b", 16, 4), ("outro", 16, 1)],
    "medium_128": [("intro", 16, 1), ("build", 16, 2), ("main_a", 32, 3), ("breakdown", 16, 0), ("main_b", 32, 4), ("outro", 16, 1)],
    "long_176":   [("intro", 32, 1), ("build", 16, 2), ("main_a", 32, 3), ("breakdown", 16, 0), ("build_b", 16, 2), ("main_b", 32, 4), ("main_c", 16, 3), ("outro", 16, 1)],
}
FORM_WEIGHTS = {"brief_80": 0.303, "short_96": 0.300, "medium_128": 0.276, "long_176": 0.121}

OPEN_PAD_RULES = {   # third-less pads: in this music more than half of the bass-rooted sonorities show no strong third
    "intro_outro_colour_1_p": 0.50,   # per track: intro and outro pads at colour 1 (sus2 / sus4) instead of colour 2
    "third_less_track_p": 0.05,       # per track: every section at colour <= 1 (about one track in twenty)
}
# Bridge to an arrangement engine that uses a scalar section energy e in 0..1 and its own section types:
ENERGY_SCALAR_STEPS = (0.18, 0.45, 0.62, 0.82)   # e below the first value -> level 0, ... at or above the last -> level 4
ARRANGEMENT_SECTION_MAP = {   # section type -> SECTION_RECIPE key (before the first section with bass, after it)
    "ambient": ("intro", "breakdown"), "teaser": ("intro", "breakdown"), "drums": ("intro", "build_b"), "halftime": ("build", "breakdown"),
    "rollout": ("build", "breakdown"), "build": ("build", "build_b"), "groove": ("main_a", "main_c"), "drop": ("main_a", "main_b"),
    "switch": ("main_a", "main_b"), "peak": ("main_a", "main_b"), "tail": ("outro", "outro"), "outro": ("outro", "outro"),
}

SECTION_RECIPE = {   # prog: "A" = the track progression; "A_head" = prog_head(A, 8); "B" = a b_section_candidates(A) progression or augment(A)
    # augment = factor for augment(); colour = pad colour level (capped by BLEND_RULES while two tracks overlap); roles = lead roles the
    # section may use (intersect with ENERGY_LAYERS[energy]["lead_roles"])
    "intro":     {"prog": "A_head", "augment": 2, "colour": 2, "roles": ["pad-top-line", "arp"], "hook": "none", "bass": "none for 8 bars, then a minimal pattern through root_lock()"},
    "build":     {"prog": "A", "augment": 1, "colour": 3, "roles": ["hook"], "hook": "only the first bar of the hook, every 4 bars", "bass": "half-time or minimal"},
    "main_a":    {"prog": "A", "augment": 1, "colour": 4, "roles": ["hook", "answer", "fill"], "hook": "full phrase scheme", "bass": "main pattern; a second pattern may take over from bar 17"},
    "breakdown": {"prog": "B", "augment": 1, "colour": 5, "roles": ["pad-top-line", "hook"], "hook": "none, or a slow hook (<= 2.25 notes per bar) on flute or lead", "bass": "none, or a root drone at -6 dB"},
    "build_b":   {"prog": "A", "augment": 1, "colour": 3, "roles": ["hook"], "hook": "only the first bar of the hook, every 2 bars", "bass": "half-time"},
    "main_b":    {"prog": "A", "augment": 1, "colour": 5, "roles": ["hook", "answer", "fill"], "hook": "varied: octave_displace, or a second instrument plays the answers", "bass": "the densest pattern of the track"},
    "main_c":    {"prog": "A", "augment": 1, "colour": 4, "roles": ["hook", "answer", "fill"], "hook": "thin_out variation of the hook, answers unchanged", "bass": "main pattern"},
    "outro":     {"prog": "A_head", "augment": 2, "colour": 2, "roles": [], "hook": "none", "bass": "minimal for 8 bars, then none"},
}

PHRASE_SCHEMES = [   # one 8-bar phrase = four 2-bar slots; a 16-bar period = the phrase twice, 2nd time with the last slot varied
    {"id": "call_response", "slots": ["hook", "answer", "hook", "answer_var"], "w": 0.30},
    {"id": "aaba", "slots": ["hook", "hook", "answer", "hook_var"], "w": 0.20},
    {"id": "sparse", "slots": ["hook", "rest", "hook", "fill"], "w": 0.20},
    {"id": "statement_tail", "slots": ["hook", "rest", "answer", "rest"], "w": 0.15},
    {"id": "riff", "slots": ["hook", "hook_var", "hook", "fill"], "w": 0.15},
]
VARIATION_OPS = [   # applied to "_var" slots and to every 2nd statement of a period; p sums to 1
    {"op": "exact", "p": 0.40, "rule": "repeat unchanged"},
    {"op": "end_note", "p": 0.20, "rule": "move the last note by +1 or -1 index in the cell's scale subset, preferring a chord tone of the current chord"},
    {"op": "octave_displace", "p": 0.10, "rule": "shift the whole cell, or only its second half, by +12 or -12 inside the instrument range"},
    {"op": "rhythm_displace", "p": 0.10, "rule": "delay every onset by 2 steps; drop notes that would cross the end of the cell"},
    {"op": "sequence", "p": 0.10, "rule": "add -1 or +1 to every degree index (diatonic sequence inside the subset)"},
    {"op": "thin_out", "p": 0.10, "rule": "delete notes shorter than 3 steps that are neither first nor last and extend the note before them"},
]
RHYTHM_CELLS = [   # one-bar onset templates for NEW motifs (duration = gap to the next onset, max 8 steps); w sums to 1
    {"id": "R01", "name": "tresillo", "onsets": [0, 3, 6], "w": 0.16},
    {"id": "R02", "name": "half_time", "onsets": [0, 8], "w": 0.12},
    {"id": "R03", "name": "double_tresillo", "onsets": [0, 3, 6, 8, 11, 14], "w": 0.10},
    {"id": "R04", "name": "long_short", "onsets": [0, 6], "w": 0.10},
    {"id": "R05", "name": "dotted_chain", "onsets": [0, 3, 6, 9, 12], "w": 0.08},
    {"id": "R06", "name": "push_hold", "onsets": [6, 8], "w": 0.08},
    {"id": "R07", "name": "anticipation", "onsets": [0, 6, 14], "w": 0.07},
    {"id": "R08", "name": "quarters_3", "onsets": [0, 4, 8], "w": 0.06},
    {"id": "R09", "name": "late_three", "onsets": [4, 8, 12], "w": 0.06},
    {"id": "R10", "name": "pickup_8ths", "onsets": [0, 2, 4, 12, 14], "w": 0.06},
    {"id": "R11", "name": "whole", "onsets": [0], "w": 0.06},
    {"id": "R12", "name": "offbeat_8ths", "onsets": [2, 6, 10, 14], "w": 0.05},
]
BASS_RULES = {
    "root_lock_p_by_energy": {1: 0.60, 2: 0.50, 3: 0.35, 4: 0.20},   # per 8-bar phrase: play only the rhythm, every note on R
    "patterns_per_track_max": 3, "swap_on_bar_multiple": 16, "turnaround_p": 0.25,
    "retrigger_on_chord_change": True, "sub_overlap_bars_between_tracks": 0,
    "slide_steps_max": {"rolling": 1, "half-time": 2, "dubby": 3, "808-drop": 4},
}
CELL_PAIRS = [   # designed (hook, answer) pairs; any answer with the same bar length and an overlapping mode list also works
    ("M01", "M02"), ("M07", "M08"), ("M12", "M13"), ("M26", "M27"), ("M29", "M30"), ("M04", "M25"), ("M05", "M30"), ("M06", "M27"),
    ("M14", "M02"), ("M15", "M27"), ("M16", "M08"), ("M22", "M13"), ("M24", "M25"), ("M28", "M02"), ("M03", "M13"), ("J01", "J04"),
    ("J02", "J07"), ("J03", "J04"), ("J06", "J04"), ("J09", "X07"), ("J10", "J04"), ("J12", "J13"), ("X06", "X07"),
]


KEY_DIST_WEIGHTS = {0: 0.40, 1: 0.35, 2: 0.12, 3: 0.05, 4: 0.05, 5: 0.03, 6: 0.00}   # P(key_distance to the next track)
BLEND_RULES = {   # by key_distance between the outgoing and the incoming track; overlap_bars = allowed range of PITCHED overlap
    0: {"common_pcs": 7, "overlap_bars": (8, 32), "pad_colour_max": 4, "two_pads": True, "lead": "any"},
    1: {"common_pcs": 6, "overlap_bars": (8, 16), "pad_colour_max": 2, "two_pads": True, "lead": "common_pcs"},
    2: {"common_pcs": 5, "overlap_bars": (4, 8), "pad_colour_max": 1, "two_pads": True, "lead": "common_pcs"},
    3: {"common_pcs": 4, "overlap_bars": (2, 4), "pad_colour_max": 1, "two_pads": False, "lead": "none"},
    4: {"common_pcs": 3, "overlap_bars": (0, 2), "pad_colour_max": 0, "two_pads": False, "lead": "none"},
    5: {"common_pcs": 2, "overlap_bars": (0, 2), "pad_colour_max": 0, "two_pads": False, "lead": "none"},
    6: {"common_pcs": 2, "overlap_bars": (0, 0), "pad_colour_max": 0, "two_pads": False, "lead": "none"},
}
KEY_RULES = {"identical_key_weight": 0.35, "identical_key_run_max": 2, "jump_distance": 3, "tracks_between_jumps_min": 3,
             "sub_overlap_bars": 0, "tempo_step_max_pct": 3.0, "varispeed_cents_max": 15}


# Realisation helpers (pure Python 3, no imports).  They assume every corpus block above is in scope.
# All of them were run against every item of the corpus, in all 12 keys.

def midi_hz(m):
    return A4_HZ * 2.0 ** ((m - A4_MIDI) / 12.0)

def step_ms(bpm):
    return 15000.0 / bpm

def lil_ok(notes):
    """True if no pair of notes violates the low-interval limits."""
    ns = sorted(notes)
    for i in range(len(ns)):
        for j in range(i + 1, len(ns)):
            lim = LOW_INTERVAL_LIMIT.get(ns[j] - ns[i])
            if lim is not None and ns[i] < lim:
                return False
    return True

def sub_slot(pc, low=None):
    """MIDI note of the sub-bass slot of a pitch class (28..39, see SUB_ROOT).  low = lowest note of the slot octave
    of a track whose sub sits deeper (26: D1 36.7 Hz .. C#2 69.3 Hz)."""
    lo = REGISTER["sub_root"][0] if low is None else int(low)
    return lo + (pc - lo) % 12

def voicing_candidates(key_pc, root, quality, kind, bass=None, top_max=None):
    """All legal realisations (sorted MIDI lists) of a chord for kind in {"pad", "keys"}.
    bass = bass root in semitones above the tonic when it differs from the chord root (pedal / slash chords).
    The sub note takes part in the low-interval check, so within a tenth above the sub only its octave (and, from
    Bb1 up, its fifth) can sound; if that leaves nothing, the check falls back to the voicing alone.
    top_max = highest allowed top note (MIDI), used to keep the chord below a lead; ignored if nothing fits."""
    lo, hi, _ = REGISTER[kind]
    pc = (key_pc + root) % 12
    sub = sub_slot((key_pc + (root if bass is None else bass)) % 12)
    out, loose = [], []
    for offs in VOICINGS[quality][kind]:
        for base in (pc + 36, pc + 48, pc + 60):
            notes = sorted(base + o for o in offs)
            if notes[0] >= lo and notes[-1] <= hi and lil_ok(notes):
                loose.append(notes)
                if lil_ok([sub] + notes):
                    out.append(notes)
    out = out or loose
    if top_max is not None:
        return [n for n in out if n[-1] <= top_max] or out
    return out

def vl_cost(prev, cur, kind):
    """Voice-leading cost between two realised voicings (smaller = smoother)."""
    move = sum(min(abs(n - p) for p in prev) for n in cur) + sum(min(abs(n - p) for n in cur) for p in prev)
    top = abs(cur[-1] - prev[-1])
    centre = REGISTER[kind][2]
    drift = abs(sum(cur) / len(cur) - centre)
    common = len(set(prev) & set(cur))
    leap = 36.0 if top > 5 else 6.0 if top > 4 else 0.0
    return move + 2.0 * top + leap + 0.5 * drift + (4.0 if common == 0 else 0.0)

def voice_lead(key_pc, chords, kind="pad", loop=True, bass=None, top_pref=(), top_bonus=4.0, top_max=None):
    """Viterbi search: one voicing per chord minimising total voice-leading cost (optionally closed loop).
    chords = [(root, quality, bars), ...] -> list of sorted MIDI note lists.  bass = the progression's "bass" list.
    top_pref = chord degrees (semitones above the chord root, e.g. MOOD_RECIPES[mood]["pad_top_degrees"]); a voicing
    whose top note is one of them costs top_bonus less.  top_max = ceiling for the top note (see voicing_candidates)."""
    cands = [voicing_candidates(key_pc, r, q, kind, None if bass is None else bass[i], top_max) for i, (r, q, _) in enumerate(chords)]
    centre = REGISTER[kind][2]
    def node(k, c):
        return -top_bonus if (c[-1] - key_pc - chords[k][0]) % 12 in top_pref else 0.0
    best_total, best_path = None, None
    starts = range(len(cands[0])) if loop else [None]
    for s in starts:
        cost = [0.5 * abs(sum(c) / len(c) - centre) + node(0, c) if (s is None or i == s) else 1e9 for i, c in enumerate(cands[0])]
        back = []
        for k in range(1, len(cands)):
            new, bk = [], []
            for c in cands[k]:
                j = min(range(len(cands[k - 1])), key=lambda j: cost[j] + vl_cost(cands[k - 1][j], c, kind))
                new.append(cost[j] + vl_cost(cands[k - 1][j], c, kind) + node(k, c)); bk.append(j)
            cost = new; back.append(bk)
        if loop and len(cands) > 1:
            cost = [c + vl_cost(cands[-1][i], cands[0][s], kind) for i, c in enumerate(cost)]
        i = min(range(len(cost)), key=cost.__getitem__)
        total = cost[i]
        path = [i]
        for bk in reversed(back):
            i = bk[i]; path.append(i)
        path.reverse()
        if best_total is None or total < best_total:
            best_total, best_path = total, path
    return [cands[k][i] for k, i in enumerate(best_path)]

def plane(key_pc, chords, kind="pad", shape=None):
    """'Sampled chord' realisation: one fixed shape transposed in parallel (no voice leading).
    Each root moves by the smallest signed interval (-6 .. +5) from the previous root.  The octave is chosen once so
    that the whole loop stays inside the register and the low-interval limits.  shape = index into
    VOICINGS[quality][kind]; None takes the first shape for which one octave fits the whole loop.  Only when a forced
    shape fits in no octave are single chords moved by an octave."""
    lo, hi, centre = REGISTER[kind]
    shapes = VOICINGS[chords[0][1]][kind]            # planing progressions use ONE quality throughout
    rel, d, prev = [], 0, chords[0][0]
    for r, q, _ in chords:
        d += (r - prev + 6) % 12 - 6; prev = r
        rel.append(d)
    pc0 = (key_pc + chords[0][0]) % 12
    for offs in (shapes if shape is None else [shapes[shape]]):
        mid = sum(rel) / float(len(rel)) + sum(offs) / float(len(offs))
        fits = [b for b in (pc0 + 24, pc0 + 36, pc0 + 48, pc0 + 60)
                if b + min(rel) + min(offs) >= lo and b + max(rel) + max(offs) <= hi
                and all(lil_ok([b + x + o for o in offs]) for x in rel)]
        if fits:
            base = min(fits, key=lambda b: abs(b + mid - centre))
            return [[base + x + o for o in offs] for x in rel]
    offs = shapes[0 if shape is None else shape]
    base = min((pc0 + 36, pc0 + 48, pc0 + 60), key=lambda b: abs(b + sum(offs) / float(len(offs)) - centre))
    out = []
    for x in rel:
        b = base + x
        while b + max(offs) > hi: b -= 12
        while b + min(offs) < lo: b += 12
        out.append([b + o for o in offs])
    return out

def cell_anchor(key_pc, inst, chord=None):
    """MIDI pitch of a cell's reference pitch class: the tonic placed inside centre-6 .. centre+5 of the instrument;
    for chord-relative cells the chord root at the smallest signed interval (-6 .. +5) from that tonic, so a motif
    moves in parallel with planed chords."""
    c6 = INSTRUMENTS[inst]["centre"] - 6
    a = c6 + (key_pc - c6) % 12
    return a if chord is None else a + (chord[0] + 6) % 12 - 6

def cell_to_midi(cell, key_pc, chord=None, inst="bell", shift=None):
    """Realise a melodic cell -> [(step16, dur_steps, midi)].  chord = (root, quality) for chord-relative cells.
    shift = octave shift of the whole phrase (see phrase_shift); None = choose it so this cell alone fits the
    instrument range."""
    spec = INSTRUMENTS[inst]
    if cell["rel"] == "key":
        anchor, subset = cell_anchor(key_pc, inst), MELODY_SUBSETS[cell["scale"]]
    else:
        anchor = cell_anchor(key_pc, inst, chord)
        subset = (ARP_PENTAD if cell["scale"] == "chord_pentad" else CHORD_PENT)[chord[1]]
    rel = [subset[d] + 12 * o for _, _, d, o in cell["notes"]]
    if shift is None:
        mid = anchor + (min(rel) + max(rel)) / 2.0
        shift = round((spec["centre"] - mid) / 12.0)
        while anchor + 12 * shift + max(rel) > spec["hi"]: shift -= 1
        while anchor + 12 * shift + min(rel) < spec["lo"]: shift += 1
    return [(s, d, anchor + 12 * shift + p) for (s, d, _, _), p in zip(cell["notes"], rel)]

def phrase_shift(cells, key_pc, inst, chords=()):
    """ONE octave shift for a group of cells (hook + answer + fills of a track) so that they keep their written
    relative registers.  chords = [(root, quality), ...] that the chord-relative cells of the group will meet.
    Returns the shift that keeps every note inside the instrument range with the group centred nearest the
    instrument centre, or None when no single shift fits (then let cell_to_midi choose per cell)."""
    spec = INSTRUMENTS[inst]
    pitches = []
    for c in cells:
        if c["rel"] == "key":
            a = cell_anchor(key_pc, inst)
            pitches += [a + MELODY_SUBSETS[c["scale"]][d] + 12 * o for _, _, d, o in c["notes"]]
        else:
            for ch in chords:
                a = cell_anchor(key_pc, inst, ch)
                sub = (ARP_PENTAD if c["scale"] == "chord_pentad" else CHORD_PENT)[ch[1]]
                pitches += [a + sub[d] + 12 * o for _, _, d, o in c["notes"]]
    lo, hi = min(pitches), max(pitches)
    fits = [s for s in range(-4, 5) if lo + 12 * s >= spec["lo"] and hi + 12 * s <= spec["hi"]]
    if not fits:
        return None
    return min(fits, key=lambda s: abs((lo + hi) / 2.0 + 12 * s - spec["centre"]))

def fit_note(midi, key_pc, mode, chord, strict=False):
    """Move a sustained note off an avoid note to the nearest chord/scale tone (prefers stepping down).
    strict=True also moves a note that is in neither the mode nor the chord (used for long bass notes)."""
    root, quality = chord
    chord_pcs = {(root + x) % 12 for x in QUALITIES[quality]}               # relative to the tonic
    bad = {(root + a) % 12 for a in AVOID[FAMILY[quality]]} - chord_pcs
    ok = (set(MODES[mode]) | chord_pcs) - bad
    rel = (midi - key_pc) % 12
    if rel not in bad and not (strict and rel not in ok):
        return midi
    for d in (-1, -2, 1, 2, -3, 3):
        if (rel + d) % 12 in ok:
            return midi + d
    return midi

def bass_to_midi(pattern, key_pc, chord_root, quality, bass_root=None, mode=None, low=None):
    """Realise a bass pattern for one chord -> [(step16, len_steps, midi, slide_steps, vel)].
    low = lowest note of the track's sub slot octave (see sub_slot); a slot deeper than the default one takes the
    folding window down with it, to two semitones under its lowest root (C1 under a D1 slot).
    bass_root overrides the chord root (pedal points / slash chords): then only root, fifth and octave are used.
    mode = tonic mode of the track: notes of 4 steps or more other than R and 8 are then passed through
    fit_note(strict=True), so long bass notes stay inside mode + chord and off the chord's avoid notes; shorter
    notes may stay chromatic (approach tones)."""
    lo, hi, _ = REGISTER["sub_any"]
    if low is not None and int(low) < REGISTER["sub_root"][0]:
        d = lo - (int(low) - 2)
        lo, hi = lo - d, hi - d
    root = sub_slot((key_pc + (chord_root if bass_root is None else bass_root)) % 12, low)   # 28..39 = 41.2 .. 77.8 Hz
    if bass_root is None:
        adapt = BASS_REF_ADAPT[FAMILY[quality]]
    else:
        adapt = {"b2": "R", "2": "R", "b3": "R", "3": "R", "4": "5", "b5": "5", "b6": "5", "6": "5", "b7": "5",
                 "7": "8", "7_": "R", "b7_": "5_", "6_": "5_", "b6_": "5_", "b5_": "5_", "4_": "5_"}
    out, up, down, prev, prev_folded = [], 0, 0, root, False
    for step, ln, ref, slide, vel in pattern["notes"]:
        ref = adapt.get(ref, ref)
        off = BASS_REF[ref]
        folded = False
        if ref == "R":
            p, up, down = root, 0, 0                     # the root resets any register folding
        elif ref == "8":
            p = root + 12                                # deliberate octave pop (82.4 .. 155.6 Hz), never folded
        elif off > 0:
            p = root + off + up
            if p > hi: up -= 12; p -= 12                 # the rest of an upward run follows an octave lower
            if p < lo: up += 12; p += 12
            folded = up != 0
        else:
            p = root + off + down
            if p < lo: down += 12; p += 12               # the rest of a downward run follows an octave higher
            if p > hi: down -= 12; p -= 12
            folded = down != 0
        if mode is not None and bass_root is None and ln >= 4 and ref not in ("R", "8"):
            p2 = fit_note(p, key_pc, mode, (chord_root, quality), True)
            if not lo <= p2 <= hi:
                # the corrected note fell out of the register: the nearest note inside it that fits as well,
                # and only failing that the same pitch class an octave away
                near = [p + d for d in (1, 2, -1, -2, 3, -3) if lo <= p + d <= hi
                        and fit_note(p + d, key_pc, mode, (chord_root, quality), True) == p + d]
                p2 = near[0] if near else p2 + (12 if p2 < lo else -12)
            p = p2
        if slide and (folded or prev_folded) and abs(p - prev) > 7:
            slide = 0                                    # never glide across a register fold
        out.append((step, ln, p, slide, vel))
        prev, prev_folded = p, folded
    return out

def collection(tonic_pc, mode):
    return frozenset((tonic_pc + s) % 12 for s in MODES[mode])

def key_distance(t1, m1, t2, m2):
    """Steps on the circle of fifths between the parent major scales (0 = same 7 notes, 1 = 6 shared, ...)."""
    a = (t1 + PARENT_MAJOR_OFFSET[m1]) % 12
    b = (t2 + PARENT_MAJOR_OFFSET[m2]) % 12
    d = ((b - a) * 7) % 12                     # position difference on the circle of fifths
    return min(d, 12 - d)

def blend_pcs(t1, m1, t2, m2):
    """Pitch classes that are safe for BOTH tracks during a crossfade."""
    return sorted(collection(t1, m1) & collection(t2, m2))

def root_lock(pattern):
    """Same rhythm, every note on the root ("8" octave pops are kept, slides removed): the most common real-world bass."""
    return {"id": pattern["id"] + "r", "name": pattern["name"] + "_rootlock", "tags": pattern["tags"],
            "notes": [(s, ln, ref if ref in ("R", "8") else "R", 0, v) for s, ln, ref, sl, v in pattern["notes"]]}

def bass_for_progression(pattern, key_pc, prog):
    """Tile a 2-bar bass pattern over a whole progression dict -> [(abs_step16, len_steps, midi, slide_steps, vel)].
    The pattern restarts on every chord; odd bar counts use bar 1 of the pattern; notes are cut at the chord end."""
    out, bar = [], 0
    for i, (r, q, bars) in enumerate(prog["prog"]):
        notes = bass_to_midi(pattern, key_pc, r, q, prog["bass"][i] if "bass" in prog else None, prog["mode"])
        for b in range(0, bars, 2):
            span = 16 * min(2, bars - b)
            for s, ln, p, sl, v in notes:
                if s < span:
                    out.append((16 * (bar + b) + s, min(ln, span - s), p, sl, v))
        bar += bars
    return out

def arp_to_midi(pattern, key_pc, chord):
    """Realise an ARP_PATTERN over chord = (root, quality) -> [(step16, dur_steps, midi, vel)]."""
    lo, hi = ARP_REGISTER
    base = lo + ((key_pc + chord[0]) % 12 - lo) % 12
    pent = ARP_PENTAD[chord[1]]
    out = []
    for s, d, i, o, v in pattern["notes"]:
        n = base + pent[i] + 12 * o
        out.append((s, d, n - 12 if n > hi else n, v))
    return out

def comp_to_midi(pattern, voicing):
    """Realise a COMP_PATTERN on a realised keys voicing (MIDI list) -> [(step16, dur_steps, [midi, ...], vel)]."""
    v = sorted(voicing)
    parts = {"all": v, "top": v[-1:], "low": v[:1], "inner": v[1:-1] or v, "lo2": v[:2], "hi3": v[-3:]}
    return [(s, d, parts[part], vel) for s, d, part, vel in pattern["hits"]]

def colour_at(root, quality, mode, level, dev=()):
    """Quality to PLAY for a written chord at colour level 0..5 (see COLOUR_LADDER).  Never adds a pitch class that is
    neither in the mode nor in the written chord.  Progressions carrying a COLOUR_LOCK_TAGS tag are only thinned to
    level <= 1 (blend zones) and never enriched."""
    lad = COLOUR_LADDER[FAMILY[quality]]
    own = lad.index(quality) if quality in lad else OFF_LADDER_LEVEL[quality]
    locked = bool(set(dev) & set(COLOUR_LOCK_TAGS))
    if level == own or len(set(lad)) == 1 or (locked and level > 1):
        return quality
    allowed = set(MODES[mode]) | {(root + x) % 12 for x in QUALITIES[quality]}
    def ok(q):
        return {(root + x) % 12 for x in QUALITIES[q]} <= allowed
    if level < own:
        for i in range(level, -1, -1):
            if ok(lad[i]):
                return lad[i]
        return quality
    best = quality
    for i in range(own + 1, level + 1):
        if not ok(lad[i]):
            break
        best = lad[i]
    return best

def augment(chords, k=2):
    """Harmonic augmentation: every chord lasts k times longer."""
    return [(r, q, b * k) for r, q, b in chords]

def prog_head(prog, bars=8):
    """'A_head': the first two chords of a progression stretched over `bars` bars (intro / outro bed)."""
    ch = prog["prog"][:2]
    if len(ch) == 1:
        return [(ch[0][0], ch[0][1], bars)]
    return [(ch[0][0], ch[0][1], bars // 2), (ch[1][0], ch[1][1], bars - bars // 2)]

def b_section_candidates(prog):
    """Contrasting progressions for a breakdown / B section -> [(id, tonic_shift_semitones)].
    Same 7-note collection (shift 0 = same mode; otherwise the tonic moves to the relative mode), at least one common
    mood, a different first device tag, 8 or 16 bars long."""
    out = []
    for c in PROGRESSIONS:
        if c["id"] == prog["id"] or c["bars"] < 8 or c["dev"][0] == prog["dev"][0]:
            continue
        if set(c["mood"]) & set(prog["mood"]):
            out.append((c["id"], (PARENT_MAJOR_OFFSET[prog["mode"]] - PARENT_MAJOR_OFFSET[c["mode"]]) % 12))
    return out

def bass_contour_keys(prog):
    """Tonic pitch classes for which the sub roots of a progression follow the written bass line without a register
    fold (every root moves by its smallest signed interval).  Matters for progressions tagged "descending_bass"."""
    line = prog["bass"] if "bass" in prog else [r for r, _, _ in prog["prog"]]
    out = []
    for t in range(12):
        slots = [sub_slot((t + b) % 12) for b in line]
        if all(s2 - s1 == (b2 - b1 + 6) % 12 - 6 for s1, s2, b1, b2 in zip(slots, slots[1:], line, line[1:])):
            out.append(t)
    return out

def mood_candidates(flavour, mode):
    """[(weight, mood)] for a track of a given flavour whose mode is already fixed: P(mood | flavour) x P(mode | mood),
    normalised, best first."""
    w = [(FLAVOURS[flavour]["moods"][m] * MOOD_RECIPES[m]["modes"].get(mode, 0.0), m) for m in FLAVOURS[flavour]["moods"]]
    tot = sum(x for x, _ in w)
    return sorted(((x / tot, m) for x, m in w if x > 0), reverse=True)

def progression_candidates(mood, mode=None, flavour=None, tonic_pc=None):
    """[(weight, id)] of progressions tagged with a mood (optionally in one mode); a flavour boosts its devices.
    With tonic_pc, "descending_bass" progressions whose bass line would fold in that key are left out."""
    boost = set(FLAVOURS[flavour]["device_boost"]) if flavour else set()
    return [(PROG_SAMPLING["device_boost"] if boost & set(p["dev"]) else 1.0, p["id"])
            for p in PROGRESSIONS if mood in p["mood"] and (mode is None or p["mode"] == mode)
            and (tonic_pc is None or "descending_bass" not in p["dev"] or tonic_pc in bass_contour_keys(p))]

def energy_level(e):
    """ENERGY_LAYERS level (0..4) for a scalar section energy e in 0..1 (see ENERGY_SCALAR_STEPS)."""
    return sum(1 for t in ENERGY_SCALAR_STEPS if e >= t)

def recipe_for(section_type, bass_seen, bass_ahead=True):
    """SECTION_RECIPE key for a section type of ARRANGEMENT_SECTION_MAP.  bass_seen = a section with bass has already
    started in this track (the first bass section itself passes False); bass_ahead = this section has bass or one
    with bass is still to come (after the last one every section is an outro)."""
    if not bass_ahead:
        return "outro"
    return ARRANGEMENT_SECTION_MAP[section_type][1 if bass_seen else 0]

def bass_candidates(energy, mood=None):
    """Ids of bass patterns that fit an energy level (tag + notes-per-bar window) and, if possible, the mood."""
    lv = ENERGY_LAYERS[energy]
    lo, hi = lv["bass_npb"]
    tags = set(lv["bass"])
    if mood is not None and tags & set(MOOD_RECIPES[mood]["bass"]):
        tags &= set(MOOD_RECIPES[mood]["bass"])
    return [b["id"] for b in BASS_PATTERNS if tags & set(b["tags"]) and lo <= len(b["notes"]) / 2.0 <= hi]

def lead_candidates(energy, mode, role, mood=None):
    """Ids of melodic cells of one role that fit an energy level and a mode; a mood narrows the list when it can.
    Density windows: hooks and pad top lines lead_npb; answers only its upper bound (they are sparser than hooks);
    arp cells arp_npb; fills the onset budget of the level."""
    lv = ENERGY_LAYERS[energy]
    if role not in lv["lead_roles"]:
        return []
    lo, hi = lv["lead_npb"]
    if role == "answer": lo = 0.0
    if role == "arp": lo, hi = lv["arp_npb"]
    if role == "fill": lo, hi = 0.0, lv["tonal_onsets_per_bar_max"]
    out = [c for c in MELODIC_CELLS if c["role"] == role and lo <= len(c["notes"]) / float(c["bars"]) <= hi
           and ("any" in c["modes"] or mode in c["modes"])]
    if mood is not None and any(mood in c["mood"] for c in out):
        out = [c for c in out if mood in c["mood"]]
    return [c["id"] for c in out]

def answers_for(hook):
    """Ids of answer cells usable after a hook: designed pairs first, then any answer of equal length and shared mode."""
    first = [b for a, b in CELL_PAIRS if a == hook["id"]]
    rest = [c["id"] for c in MELODIC_CELLS
            if c["role"] == "answer" and c["bars"] == hook["bars"] and c["id"] not in first
            and ("any" in c["modes"] or "any" in hook["modes"] or set(c["modes"]) & set(hook["modes"]))]
    return first + rest

def next_key_candidates(tonic_pc, mode):
    """Every possible next key -> [(weight, tonic_pc, mode, key_distance, n_common_pcs)], best first; weights sum to 1.
    P(distance) = KEY_DIST_WEIGHTS; inside one distance class keys are weighted by TONIC_WEIGHTS x MODE_WEIGHTS."""
    same = KEY_RULES["identical_key_weight"]
    cands = [(TONIC_WEIGHTS[t] * MODE_WEIGHTS[m] * (same if (t, m) == (tonic_pc, mode) else 1.0), t, m,
              key_distance(tonic_pc, mode, t, m)) for t in range(12) for m in MODES]
    tot = {}
    for w, t, m, d in cands:
        tot[d] = tot.get(d, 0.0) + w
    out = [(KEY_DIST_WEIGHTS[d] * w / tot[d], t, m, d, len(blend_pcs(tonic_pc, mode, t, m))) for w, t, m, d in cands]
    return sorted(out, reverse=True)

def restrict_to_blend(notes, t1, m1, t2, m2):
    """Drop every MIDI note whose pitch class is not shared by both keys (used on pads / leads during a crossfade)."""
    ok = set(blend_pcs(t1, m1, t2, m2))
    return [n for n in notes if n % 12 in ok]

def camelot(tonic_pc, mode):
    """DJ-wheel code of the 7-note collection ('8A' = A minor, '8B' = C major); minor-third modes get A, major-third B."""
    n = ((tonic_pc + PARENT_MAJOR_OFFSET[mode]) * 7) % 12 + 8
    return str(n - 12 if n > 12 else n) + ("A" if mode in ("aeolian", "dorian", "phrygian") else "B")
