# SPDX-License-Identifier: AGPL-3.0-or-later
"""Genre presets, musical variants, and TidalCycles pattern definitions for JungleKit.

Defines the canonical 6 genres (liquid, jungle, breakcore, phonk, atmospheric,
drill), each with 3 distinct musical variants, default stem mix balances,
FX send settings, and live-editable TidalCycles mini-notation strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Mapping, Tuple

from . import tidal as T

LAYER_KEYS: Tuple[str, ...] = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
EDITABLE_LAYERS: Tuple[str, ...] = ("breaks", "bass", "lead", "pad", "fx")
GENRE_ORDER: Tuple[str, ...] = ("liquid", "jungle", "breakcore", "phonk", "atmospheric", "drill")


@dataclass(frozen=True)
class FXProfile:
    """Genre-tuned master & send FX characteristics."""
    delay_div: float = 0.375       # Delay time in cycles (0.375 = dotted 8th!)
    delay_fb: float = 0.45
    delay_send: float = 0.32
    delay_ping_pong: float = 0.65
    reverb_rt60: float = 2.2
    reverb_damp: float = 4800.0
    reverb_send: float = 0.28
    sidechain_depth: float = 0.42
    sidechain_rel_ms: float = 135.0
    master_drive: float = 1.15
    grit_intensity: float = 0.35
    # Instrument routing hints per genre/variant
    bass_synth: str = "reese"      # 'reese' | 'sub808' | 'acid' | 'phonk808'
    lead_synth: str = "rhodes"     # 'rhodes' | 'cowbell' | 'skank' | 'acid'
    bass_cutoff: float = 520.0
    bass_res: float = 2.0
    bass_shape: float = 0.25
    break_crush: float = 0.0
    break_coarse: int = 1
    break_s950: bool = False


@dataclass(frozen=True)
class GenreVariant:
    """One musical variation within a genre (0, 1, or 2)."""
    index: int
    key: str
    label: str
    bpm_offset: float
    # Editable Tidal mini-notation strings for the live pattern editor
    patterns: Dict[str, str]
    # Extra layer pattern (sub-kick / reinforcement drums)
    kick_pattern: str
    volumes: Dict[str, float]
    fx: FXProfile
    # Default chord root & quality for telemetry before first chord fires
    root_midi: int = 53
    chord_quality: str = "min9"


@dataclass(frozen=True)
class GenrePreset:
    """Canonical genre specification with 3 musical variants."""
    key: str
    title: str
    subtitle: str
    default_bpm: float
    variants: Tuple[GenreVariant, GenreVariant, GenreVariant]

    @property
    def variant_labels(self) -> Tuple[str, ...]:
        return tuple(v.label for v in self.variants)

    @property
    def layers(self) -> Dict[str, float]:
        return dict(self.variants[0].volumes)

    @property
    def default_volumes(self) -> Dict[str, float]:
        return dict(self.variants[0].volumes)

    @property
    def patterns(self) -> Dict[str, str]:
        return dict(self.variants[0].patterns)

    def variant(self, idx: int = 0) -> GenreVariant:
        return self.variants[int(idx) % len(self.variants)]

    # Dict-style access compatibility for UI/tests expecting mapping keys
    def _as_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "title": self.title,
            "subtitle": self.subtitle,
            "default_bpm": self.default_bpm,
            "variants": self.variants,
            "variant_labels": self.variant_labels,
            "layers": self.layers,
            "patterns": self.patterns,
        }

    def __getitem__(self, item: str) -> Any:
        return self._as_dict()[item]

    def get(self, item: str, default: Any = None) -> Any:
        return self._as_dict().get(item, default)

    def __contains__(self, item: object) -> bool:
        return item in self._as_dict()

    def keys(self):
        return self._as_dict().keys()


# ---------------------------------------------------------------------------
# 1. LIQUID D&B (174 BPM)
# ---------------------------------------------------------------------------

_LIQUID = GenrePreset(
    key="liquid",
    title="Liquid D&B",
    subtitle="Silky two-step breaks, jazzy Rhodes 9ths & warm Reese rollers",
    default_bpm=174.0,
    variants=(
        GenreVariant(
            index=0,
            key="velvet_roller",
            label="Velvet Roller",
            bpm_offset=0.0,
            patterns={
                "breaks": 'twostep:0 | splice 8 "0 1 2 3 4 5 6 7" | every 4 (jux rev)',
                "bass": "<f1 [f1 ~ f1 db1] db1 [bb0 ~ c1 ~]>",
                "lead": "<[Fm9 ~ ~ Fm9] [Dbmaj9 ~ ~ Dbmaj9] [Bbm9 ~ ~ Bbm9] [C7#9 ~ C7#9 ~]>",
                "pad": "<F3m9 Db3maj9 Bb2m9 C3dom7>",
                "fx": "~ ~ ~ <~ ~ ~ skank:0>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.84, "kick": 0.52, "bass": 0.82, "lead": 0.78, "pad": 0.64, "fx": 0.34, "grit": 0.16},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.42, delay_send=0.28, reverb_rt60=2.8,
                reverb_damp=5600.0, reverb_send=0.36, sidechain_depth=0.44,
                master_drive=1.12, grit_intensity=0.20, bass_synth="reese",
                lead_synth="rhodes", bass_cutoff=520.0, bass_res=1.9, bass_shape=0.20,
            ),
            root_midi=53, chord_quality="min9",
        ),
        GenreVariant(
            index=1,
            key="sunset_jazz",
            label="Sunset Jazz",
            bpm_offset=-2.0,
            patterns={
                "breaks": '<twostep:0 twostep:0 twostep:0 apache:0> | splice 8 "0 1 2 3 4 5 [6 7] 7"',
                "bass": "<[d1 ~ ~ a1] [bb0 ~ ~ f1] [g1 ~ ~ d1] [a0 ~ e1 a1]>",
                "lead": "<[Dm9 ~ Dm9 ~] [Bbmaj9 ~ ~ Bbmaj9] [Gm11 ~ Gm11 ~] [A7#9 ~ ~ A7#9]>",
                "pad": "<D3m9 Bb2maj9 G2m11 A2dom7>",
                "fx": "~ ~ <~ skank:0> ~",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.80, "kick": 0.48, "bass": 0.80, "lead": 0.86, "pad": 0.68, "fx": 0.38, "grit": 0.22},
            fx=FXProfile(
                delay_div=0.25, delay_fb=0.46, delay_send=0.32, reverb_rt60=3.1,
                reverb_damp=6200.0, reverb_send=0.40, sidechain_depth=0.38,
                master_drive=1.10, grit_intensity=0.26, bass_synth="reese",
                lead_synth="rhodes", bass_cutoff=460.0, bass_res=1.7, bass_shape=0.18,
            ),
            root_midi=50, chord_quality="min9",
        ),
        GenreVariant(
            index=2,
            key="midnight_soul",
            label="Midnight Soul",
            bpm_offset=2.0,
            patterns={
                "breaks": 'twostep:1 | splice 8 "0 1 2 3 4 5 6 [7 3]" | every 4 (fast 2)',
                "bass": "<eb1 [eb1 gb1] b0 [ab0 bb0]>",
                "lead": "<[Ebm9 ~ ~ Ebm9] [Bmaj9 ~ Ebm9 ~] [Abm9 ~ ~ Abm9] [Bb7#9 ~ ~ ~]>",
                "pad": "<Eb3m9 B2maj9 Ab2m9 Bb2dom7>",
                "fx": "~ <~ skank:0> ~ <~ siren:0>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.86, "kick": 0.56, "bass": 0.88, "lead": 0.74, "pad": 0.62, "fx": 0.40, "grit": 0.18},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.52, delay_send=0.34, reverb_rt60=2.6,
                reverb_damp=5000.0, reverb_send=0.34, sidechain_depth=0.48,
                master_drive=1.18, grit_intensity=0.22, bass_synth="reese",
                lead_synth="rhodes", bass_cutoff=620.0, bass_res=2.4, bass_shape=0.28,
            ),
            root_midi=51, chord_quality="min9",
        ),
    ),
)

# ---------------------------------------------------------------------------
# 2. JUNGLE (166 BPM)
# ---------------------------------------------------------------------------

_JUNGLE = GenrePreset(
    key="jungle",
    title="Jungle",
    subtitle="Gritty 12-bit chopped Amens, heavy 808 sub & dub sirens",
    default_bpm=166.0,
    variants=(
        GenreVariant(
            index=0,
            key="amen_chop",
            label="Amen Chop",
            bpm_offset=0.0,
            patterns={
                "breaks": 'amen:2 | splice 8 "0 1 2 3 [5 2] 5 6 <7 2*2>" | every 4 (hurry 2)',
                "bass": "<[c1 ~ c1 ~] [c1 ~ g1 eb1] [bb0 ~ bb0 ~] [eb1 ~ g1 c1]>",
                "lead": "~ skank:0 ~ [~ skank:0]",
                "pad": "<C3m7 C3m7 Bb2m7 Eb3maj7>",
                "fx": "<siren:0 ~ ~ ~ ~ ~ siren:0 ~>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.92, "kick": 0.48, "bass": 0.92, "lead": 0.56, "pad": 0.40, "fx": 0.62, "grit": 0.34},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.62, delay_send=0.56, delay_ping_pong=0.78,
                reverb_rt60=1.9, reverb_damp=4400.0, reverb_send=0.28,
                sidechain_depth=0.42, master_drive=1.24, grit_intensity=0.42,
                bass_synth="sub808", lead_synth="skank", bass_cutoff=440.0,
                bass_res=1.2, bass_shape=0.26, break_s950=True,
            ),
            root_midi=48, chord_quality="min7",
        ),
        GenreVariant(
            index=1,
            key="think_dub",
            label="Ragga Dub Think",
            bpm_offset=-2.0,
            patterns={
                "breaks": '<think:1 think:1 think:1 amen:1> | splice 8 "0 1 2 [3 4] 5 2 6 <7 [6 2]>" | sometimes (stut 3 0.72 0.0625)',
                "bass": "<[f1 ~ ab1 f1] [~ eb1 c1 ~] [bb0 ~ c1 eb1] [f1 ~ c1 ~]>",
                "lead": "[~ skank:0] ~ [~ skank:0] ~",
                "pad": "<F3m7 Eb3maj7 Bb2m7 F3m7>",
                "fx": "<~ ~ siren:0 ~ ~ ~ ~ siren:0>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ bd ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.90, "kick": 0.50, "bass": 0.94, "lead": 0.62, "pad": 0.44, "fx": 0.68, "grit": 0.38},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.68, delay_send=0.62, delay_ping_pong=0.82,
                reverb_rt60=2.3, reverb_damp=4200.0, reverb_send=0.32,
                sidechain_depth=0.45, master_drive=1.22, grit_intensity=0.45,
                bass_synth="sub808", lead_synth="skank", bass_cutoff=400.0,
                bass_res=1.1, bass_shape=0.28, break_s950=True,
            ),
            root_midi=53, chord_quality="min7",
        ),
        GenreVariant(
            index=2,
            key="tribal_apache",
            label="Tribal Apache",
            bpm_offset=4.0,
            patterns={
                "breaks": '<apache:1 amen:0 apache:1 amen:2> | splice 8 "0 1 2 3 4 5 6 7" | iter 4',
                "bass": "<[d1 ~ d1 a1] [g1 ~ f1 e1] [d1 ~ a0 c1] [d1 ~ f1 a1]>",
                "lead": "<[Dm7 ~ ~ Dm7] [Gm7 ~ Dm7 ~]>",
                "pad": "<D3m7 G3m7 F3maj7 A2dom7>",
                "fx": "<~ siren:0 ~ ~>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.92, "kick": 0.50, "bass": 0.90, "lead": 0.58, "pad": 0.48, "fx": 0.54, "grit": 0.32},
            fx=FXProfile(
                delay_div=0.25, delay_fb=0.58, delay_send=0.50, delay_ping_pong=0.72,
                reverb_rt60=2.1, reverb_damp=4600.0, reverb_send=0.30,
                sidechain_depth=0.40, master_drive=1.24, grit_intensity=0.38,
                bass_synth="sub808", lead_synth="rhodes", bass_cutoff=460.0,
                bass_res=1.3, bass_shape=0.30, break_s950=True,
            ),
            root_midi=50, chord_quality="min7",
        ),
    ),
)

# ---------------------------------------------------------------------------
# 3. BREAKCORE (196 BPM)
# ---------------------------------------------------------------------------

_BREAKCORE = GenrePreset(
    key="breakcore",
    title="Breakcore",
    subtitle="Micro-sliced snare rushes, gabber kicks, acid 303 & bitcrush",
    default_bpm=196.0,
    variants=(
        GenreVariant(
            index=0,
            key="snare_rush",
            label="Snare Rush",
            bpm_offset=0.0,
            patterns={
                "breaks": 'amen:2 | splice 16 "0 1 [4*4] 5 8 [12*3] 10 [12*6]" | every 2 (jux rev) | every 4 (linger 0.25)',
                "bass": "[a1 a2] [bb1 a1] [c2 ~] [a1 e2] [a1 g1] [bb1 a1] [e2 d2] [c2 bb1]",
                "lead": "<Am ~ [Am ~] ~>",
                "pad": "<A3m Bb3maj C4m E3phryg>",
                "fx": "<~ ~ ~ [siren:0 ~]>",
            },
            kick_pattern="gabber ~ ~ ~ gabber ~ gabber ~ ~ ~ gabber ~ gabber ~ ~ [gabber*2]",
            volumes={"breaks": 0.94, "kick": 0.86, "bass": 0.78, "lead": 0.44, "pad": 0.34, "fx": 0.42, "grit": 0.24},
            fx=FXProfile(
                delay_div=0.1875, delay_fb=0.50, delay_send=0.28, delay_ping_pong=0.88,
                reverb_rt60=1.4, reverb_damp=5200.0, reverb_send=0.18,
                sidechain_depth=0.62, sidechain_rel_ms=95.0, master_drive=1.36,
                grit_intensity=0.30, bass_synth="acid", lead_synth="rhodes",
                bass_cutoff=480.0, bass_res=9.5, bass_shape=0.35,
                break_crush=7.5, break_coarse=2, break_s950=True,
            ),
            root_midi=45, chord_quality="min",
        ),
        GenreVariant(
            index=1,
            key="gabber_overload",
            label="Gabber Overload",
            bpm_offset=12.0,
            patterns={
                "breaks": '<amen:2 think:1> | chop 16 | every 2 (fast 2) | every 3 (jux rev)',
                "bass": "e1 [e1 e2] f1 [e1 g1] [e1 ~] [bb1 a1] g1 [f1 e1]",
                "lead": "~ ~ <E4phryg ~>",
                "pad": "<E3phryg F3maj G3m E3phryg>",
                "fx": "<~ ~ siren:0 ~>",
            },
            kick_pattern="gabber ~ gabber ~ gabber ~ gabber [gabber gabber]",
            volumes={"breaks": 0.90, "kick": 0.94, "bass": 0.82, "lead": 0.36, "pad": 0.28, "fx": 0.45, "grit": 0.28},
            fx=FXProfile(
                delay_div=0.125, delay_fb=0.45, delay_send=0.24, delay_ping_pong=0.90,
                reverb_rt60=1.2, reverb_damp=4600.0, reverb_send=0.16,
                sidechain_depth=0.70, sidechain_rel_ms=85.0, master_drive=1.42,
                grit_intensity=0.34, bass_synth="reese", lead_synth="skank",
                bass_cutoff=760.0, bass_res=4.2, bass_shape=0.65,
                break_crush=6.0, break_coarse=2, break_s950=True,
            ),
            root_midi=40, chord_quality="phryg",
        ),
        GenreVariant(
            index=2,
            key="glass_shatter",
            label="Glass Shatter",
            bpm_offset=-6.0,
            patterns={
                "breaks": 'amen:1 | splice 16 "0 ~ 4 [4*4] ~ 10 [12*4] [15 12]" | every 4 (degrade 0.35) | jux rev',
                "bass": "<[c#1 ~ c#2 ~] [a0 ~ e1 ~] [b0 ~ f#1 ~] [g#0 ~ d#1 ~]>",
                "lead": "<[C#m9 ~ ~ C#m9] [Amaj9 ~ ~ ~] [B6 ~ ~ B6] [G#m7 ~ ~ ~]>",
                "pad": "<C#3m9 A2maj9 B2sus2 G#2m7>",
                "fx": "<~ ~ ~ riser>",
            },
            kick_pattern="gabber ~ ~ ~ ~ ~ ~ ~ gabber ~ ~ ~ ~ ~ [gabber*2] ~",
            volumes={"breaks": 0.92, "kick": 0.78, "bass": 0.80, "lead": 0.72, "pad": 0.62, "fx": 0.40, "grit": 0.24},
            fx=FXProfile(
                delay_div=0.25, delay_fb=0.56, delay_send=0.38, delay_ping_pong=0.85,
                reverb_rt60=3.0, reverb_damp=6400.0, reverb_send=0.36,
                sidechain_depth=0.58, sidechain_rel_ms=105.0, master_drive=1.30,
                grit_intensity=0.28, bass_synth="reese", lead_synth="rhodes",
                bass_cutoff=640.0, bass_res=3.2, bass_shape=0.40,
                break_crush=8.0, break_coarse=1, break_s950=True,
            ),
            root_midi=49, chord_quality="min9",
        ),
    ),
)

# ---------------------------------------------------------------------------
# 4. PHONK / DRIFT PHONK (134 BPM)
# ---------------------------------------------------------------------------

_PHONK = GenrePreset(
    key="phonk",
    title="Drift Phonk",
    subtitle="TR-808 cowbell Phrygian riffs, clipped 808 slides & Memphis grit",
    default_bpm=134.0,
    variants=(
        GenreVariant(
            index=0,
            key="wangan_drift",
            label="Wangan Drift",
            bpm_offset=0.0,
            patterns={
                "breaks": 'phonk:0 | splice 8 "0 1 2 3 4 5 6 7" | every 4 (slice 8 "0 1 2 3 4 5 [6 6] 7")',
                "bass": "<[f1 ~ f1 c2] [f1 ~ gb1 e1] [f1 ~ ab1 f1] [db1 ~ c1 ~]>",
                "lead": "<[f4 ~ f4 ab4 g4 c5 ~ ab4] [f4 ~ f4 ab4 db5 c5 ab4 g4]>",
                "pad": "<F3phryg F3m Gb3maj E3phryg>",
                "fx": "~ ~ ~ <~ ~ skank:0 ~>",
            },
            kick_pattern="pkick hh hh pkick hh [hh*3] oh hh [cp,hh] hh pkick hh hh [hh*3] [hh*6] oh",
            volumes={"breaks": 0.86, "kick": 0.78, "bass": 0.92, "lead": 0.90, "pad": 0.36, "fx": 0.28, "grit": 0.62},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.34, delay_send=0.24, delay_ping_pong=0.55,
                reverb_rt60=1.6, reverb_damp=3200.0, reverb_send=0.24,
                sidechain_depth=0.68, sidechain_rel_ms=145.0, master_drive=1.34,
                grit_intensity=0.72, bass_synth="phonk808", lead_synth="cowbell",
                bass_cutoff=560.0, bass_res=1.2, bass_shape=0.78,
            ),
            root_midi=41, chord_quality="phryg",
        ),
        GenreVariant(
            index=1,
            key="memphis_tape",
            label="Memphis Lo-Fi",
            bpm_offset=-8.0,
            patterns={
                "breaks": 'phonk:0 | splice 8 "0 1 2 3 4 5 6 7"',
                "bass": "<[c#1 ~ c#1 g#1] [c#1 ~ d1 c#1] [a0 ~ g#0 ~] [c#1 ~ e1 g#1]>",
                "lead": "<[c#4 ~ e4 d#4 c#4 ~ g#4 ~] [c#4 e4 g#4 a4 g#4 e4 d#4 ~]>",
                "pad": "<C#3phryg C#3m D3maj G#2m>",
                "fx": "~ ~ <~ skank:0> ~",
            },
            kick_pattern="pkick hh [hh*2] pkick hh [hh*3] hh oh [sd,cp] hh pkick hh hh [hh*4] [hh*6] hh",
            volumes={"breaks": 0.82, "kick": 0.74, "bass": 0.92, "lead": 0.84, "pad": 0.46, "fx": 0.32, "grit": 0.84},
            fx=FXProfile(
                delay_div=0.5, delay_fb=0.42, delay_send=0.28, delay_ping_pong=0.50,
                reverb_rt60=2.2, reverb_damp=2600.0, reverb_send=0.32,
                sidechain_depth=0.64, sidechain_rel_ms=160.0, master_drive=1.30,
                grit_intensity=0.95, bass_synth="phonk808", lead_synth="cowbell",
                bass_cutoff=480.0, bass_res=1.1, bass_shape=0.72,
            ),
            root_midi=37, chord_quality="phryg",
        ),
        GenreVariant(
            index=2,
            key="turbo_drift",
            label="Turbo Drift",
            bpm_offset=10.0,
            patterns={
                "breaks": 'phonk:1 | splice 8 "0 1 2 3 4 5 6 7" | every 4 (fast 2)',
                "bass": "<[g1 g2 g1 bb1] [g1 ab1 g1 f1] [eb1 ~ d1 ~] [g1 bb1 c2 d2]>",
                "lead": "<[g4 g4 bb4 a4 d5 eb5 d5 bb4] [g4 bb4 d5 f5 eb5 d5 bb4 a4]>",
                "pad": "<G3phryg Ab3maj Eb3maj D3phryg>",
                "fx": "~ ~ ~ <~ siren:0>",
            },
            kick_pattern="pkick ~ ~ ~ [pkick,cp] ~ ~ ~ pkick ~ ~ ~ [pkick,cp] ~ [hh*6] ~",
            volumes={"breaks": 0.88, "kick": 0.86, "bass": 0.96, "lead": 0.94, "pad": 0.34, "fx": 0.30, "grit": 0.54},
            fx=FXProfile(
                delay_div=0.25, delay_fb=0.36, delay_send=0.22, delay_ping_pong=0.62,
                reverb_rt60=1.4, reverb_damp=3400.0, reverb_send=0.20,
                sidechain_depth=0.74, sidechain_rel_ms=125.0, master_drive=1.40,
                grit_intensity=0.60, bass_synth="phonk808", lead_synth="cowbell",
                bass_cutoff=640.0, bass_res=1.3, bass_shape=0.88,
            ),
            root_midi=43, chord_quality="phryg",
        ),
    ),
)

# ---------------------------------------------------------------------------
# 5. ATMOSPHERIC / INTELLIGENT D&B (170 BPM)
# ---------------------------------------------------------------------------

_ATMOSPHERIC = GenrePreset(
    key="atmospheric",
    title="Atmospheric D&B",
    subtitle="LTJ Bukem airy pads, rolling tribal breaks & deep sky sub",
    default_bpm=170.0,
    variants=(
        GenreVariant(
            index=0,
            key="horizon_clouds",
            label="Horizon Clouds",
            bpm_offset=0.0,
            patterns={
                "breaks": '<apache:0 twostep:0> | splice 8 "0 1 2 3 4 5 6 7" | every 4 (jux rev)',
                "bass": "<d1 ~ g1 ~ f1 ~ c1 ~>",
                "lead": "<[Dm11 ~ ~ ~] [Gmaj9 ~ ~ Gmaj9] [Fmaj9 ~ ~ ~] [Csus2 ~ ~ Csus2]>",
                "pad": "<D3m11 G3maj9 F3maj9 C3sus2>",
                "fx": "~ ~ ~ <~ ~ ~ riser>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.78, "kick": 0.42, "bass": 0.82, "lead": 0.74, "pad": 0.84, "fx": 0.38, "grit": 0.14},
            fx=FXProfile(
                delay_div=0.5, delay_fb=0.56, delay_send=0.44, delay_ping_pong=0.74,
                reverb_rt60=4.2, reverb_damp=6400.0, reverb_send=0.52,
                sidechain_depth=0.34, sidechain_rel_ms=160.0, master_drive=1.08,
                grit_intensity=0.18, bass_synth="sub808", lead_synth="rhodes",
                bass_cutoff=360.0, bass_res=1.1, bass_shape=0.16,
            ),
            root_midi=50, chord_quality="min11",
        ),
        GenreVariant(
            index=1,
            key="celestial_pad",
            label="Celestial Pad",
            bpm_offset=-2.0,
            patterns={
                "breaks": 'twostep:0 | splice 8 "0 1 2 3 4 5 6 7" | every 4 (iter 4)',
                "bass": "<a0 ~ f1 ~ d1 ~ e1 ~>",
                "lead": "<[Am9 ~ ~ Am9] [Fmaj9 ~ ~ ~] [Dm9 ~ ~ Dm9] [Em7 ~ ~ ~]>",
                "pad": "<A2m9 F3maj9 D3m9 E3m7>",
                "fx": "~ <~ skank:0> ~ ~",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.74, "kick": 0.38, "bass": 0.80, "lead": 0.72, "pad": 0.90, "fx": 0.42, "grit": 0.16},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.60, delay_send=0.48, delay_ping_pong=0.80,
                reverb_rt60=4.8, reverb_damp=7000.0, reverb_send=0.58,
                sidechain_depth=0.30, sidechain_rel_ms=170.0, master_drive=1.06,
                grit_intensity=0.20, bass_synth="sub808", lead_synth="rhodes",
                bass_cutoff=340.0, bass_res=1.0, bass_shape=0.14,
            ),
            root_midi=45, chord_quality="min9",
        ),
        GenreVariant(
            index=2,
            key="stratosphere",
            label="Stratosphere",
            bpm_offset=4.0,
            patterns={
                "breaks": '<think:0 twostep:1> | splice 8 "0 1 2 3 4 [5 6] 6 7" | every 4 (jux rev)',
                "bass": "<[e1 ~ b1 ~] [c1 ~ g1 ~] [a0 ~ e1 ~] [b0 ~ f#1 ~]>",
                "lead": "<[Em9 ~ ~ Em9] [Cmaj9 ~ ~ ~] [Am11 ~ ~ Am11] [Bm7 ~ ~ ~]>",
                "pad": "<E3m9 C3maj9 A2m11 B2m7>",
                "fx": "~ ~ ~ <~ ~ ~ riser>",
            },
            kick_pattern="bd ~ ~ ~ ~ ~ ~ ~ ~ ~ bd ~ ~ ~ ~ ~",
            volumes={"breaks": 0.82, "kick": 0.46, "bass": 0.84, "lead": 0.76, "pad": 0.80, "fx": 0.36, "grit": 0.14},
            fx=FXProfile(
                delay_div=0.375, delay_fb=0.52, delay_send=0.40, delay_ping_pong=0.75,
                reverb_rt60=3.6, reverb_damp=6000.0, reverb_send=0.46,
                sidechain_depth=0.38, sidechain_rel_ms=145.0, master_drive=1.12,
                grit_intensity=0.16, bass_synth="reese", lead_synth="rhodes",
                bass_cutoff=480.0, bass_res=1.8, bass_shape=0.20,
            ),
            root_midi=52, chord_quality="min9",
        ),
    ),
)

# ---------------------------------------------------------------------------
# 6. DRILL 'N' BASS / IDM (182 BPM)
# ---------------------------------------------------------------------------

_DRILL = GenrePreset(
    key="drill",
    title="Drill 'n' Bass",
    subtitle="Euclidean polymetric breaks, squelchy 303 acid & IDM glitches",
    default_bpm=182.0,
    variants=(
        GenreVariant(
            index=0,
            key="euclid_acid",
            label="Euclid Acid",
            bpm_offset=0.0,
            patterns={
                "breaks": 'think:0 | splice 16 "0 [1*3] 4 6 [8 9] 12 [14*2] 15" | every 3 (jux rev) | every 4 (chunk 4 rev)',
                "bass": "[a1 ~ a2 c2] [e2 ~ a1 g1] [d2 ~ c2 a1] [g1 e1 a1 c2]",
                "lead": "<[Am9 ~ e4 ~] [Dm7 ~ a4 ~] [Bdim7 ~ f4 ~] [Cmaj7 ~ g4 ~]>",
                "pad": "<A3m9 D3m7 B2dim7 C3maj7>",
                "fx": "<~ ~ ~ skank:0>",
            },
            kick_pattern="bd(5,16) ~ ~ sd ~ ~ ~ [hh*4]",
            volumes={"breaks": 0.90, "kick": 0.62, "bass": 0.86, "lead": 0.64, "pad": 0.42, "fx": 0.36, "grit": 0.22},
            fx=FXProfile(
                delay_div=0.1875, delay_fb=0.52, delay_send=0.36, delay_ping_pong=0.86,
                reverb_rt60=1.8, reverb_damp=5400.0, reverb_send=0.24,
                sidechain_depth=0.46, sidechain_rel_ms=105.0, master_drive=1.22,
                grit_intensity=0.26, bass_synth="acid", lead_synth="rhodes",
                bass_cutoff=390.0, bass_res=8.8, bass_shape=0.15,
                break_crush=11.0, break_coarse=1,
            ),
            root_midi=45, chord_quality="min9",
        ),
        GenreVariant(
            index=1,
            key="striate_lab",
            label="Striate Lab",
            bpm_offset=6.0,
            patterns={
                "breaks": '<amen:0 think:0> | striate 8 | every 2 (jux rev) | every 4 (hurry 2)',
                "bass": "[f1 f2 ~ ab1] [c2 ~ bb1 f1] [db2 c2 ab1 g1] [f1 ~ eb1 c1]",
                "lead": "<[Fm9 ~ c5 ~] [Dbmaj9 ~ ab4 ~] [Bbm9 ~ f4 ~] [C7#9 ~ g4 ~]>",
                "pad": "<F3m9 Db3maj9 Bb2m9 C3dom7>",
                "fx": "<~ siren:0 ~ ~>",
            },
            kick_pattern="bd(5,16,2) ~ ~ ~",
            volumes={"breaks": 0.92, "kick": 0.64, "bass": 0.88, "lead": 0.60, "pad": 0.44, "fx": 0.40, "grit": 0.24},
            fx=FXProfile(
                delay_div=0.25, delay_fb=0.55, delay_send=0.38, delay_ping_pong=0.88,
                reverb_rt60=2.0, reverb_damp=5800.0, reverb_send=0.26,
                sidechain_depth=0.50, sidechain_rel_ms=100.0, master_drive=1.26,
                grit_intensity=0.28, bass_synth="acid", lead_synth="rhodes",
                bass_cutoff=460.0, bass_res=10.2, bass_shape=0.45,
                break_crush=9.5, break_coarse=1,
            ),
            root_midi=53, chord_quality="min9",
        ),
        GenreVariant(
            index=2,
            key="polyrhythm_rush",
            label="Polyrhythm Rush",
            bpm_offset=-4.0,
            patterns={
                "breaks": 'apache:0 | splice 16 "{0 4 8 12, 2 5 7 10 14}%8" | every 3 (stut 4 0.72 0.03125)',
                "bass": "[d1 d2 ~ f1] [a1 ~ g1 d1] [bb1 a1 g1 f1] [e1 ~ a1 d2]",
                "lead": "<[Dm9 ~ a4 ~] [Gm11 ~ d5 ~] [Bbmaj9 ~ f4 ~] [A7#9 ~ e4 ~]>",
                "pad": "<D3m9 G3m11 Bb2maj9 A2dom7>",
                "fx": "<~ ~ skank:0 ~>",
            },
            kick_pattern="bd(7,16) ~ ~ ~",
            volumes={"breaks": 0.90, "kick": 0.60, "bass": 0.84, "lead": 0.68, "pad": 0.48, "fx": 0.36, "grit": 0.20},
            fx=FXProfile(
                delay_div=0.3125, delay_fb=0.50, delay_send=0.34, delay_ping_pong=0.84,
                reverb_rt60=2.2, reverb_damp=5600.0, reverb_send=0.28,
                sidechain_depth=0.44, sidechain_rel_ms=110.0, master_drive=1.20,
                grit_intensity=0.22, bass_synth="acid", lead_synth="rhodes",
                bass_cutoff=420.0, bass_res=8.2, bass_shape=0.25,
            ),
            root_midi=50, chord_quality="min9",
        ),
    ),
)

# Canonical ordered GENRES registry
GENRES: Dict[str, GenrePreset] = {
    "liquid": _LIQUID,
    "jungle": _JUNGLE,
    "breakcore": _BREAKCORE,
    "phonk": _PHONK,
    "atmospheric": _ATMOSPHERIC,
    "drill": _DRILL,
}


def get_genre(genre_key: str, variant: int = 0) -> Tuple[GenrePreset, GenreVariant]:
    """Resolve a genre key and variant index cleanly (falls back to 'jungle')."""
    preset = GENRES.get(str(genre_key).lower(), _JUNGLE)
    return preset, preset.variant(variant)


def compile_layer_pattern(layer: str, mini_str: str) -> T.Pattern:
    """Compile an editable Tidal mini-notation string for a musical layer safely."""
    text = (mini_str or "").strip()
    if not text:
        return T.silence
    if layer == "breaks":
        return T.eval_pattern_line(text, default_param="s")
    if layer == "kick":
        return T.eval_pattern_line(text, default_param="s")
    if layer == "bass":
        return T.eval_pattern_line(text, default_param="note")
    if layer == "lead":
        # Lead supports chords (Fm9), notes (f4 for cowbell), OR sound names (skank:0)
        return _compile_melodic_or_sound(text)
    if layer == "pad":
        return T.eval_pattern_line(text, default_param="chord")
    if layer == "fx":
        return T.eval_pattern_line(text, default_param="s")
    return T.eval_pattern_line(text, default_param="s")


def _compile_melodic_or_sound(text: str) -> T.Pattern:
    """Parse lead mini-notation supporting notes (f4), chords (Fm9), or sounds (skank:0)."""
    # Try sound/chord/note classification per event cleanly via raw parse + smart mapper
    raw_pat = T.eval_pattern_line(text, default_param="raw")

    def _classify(val: Any) -> Dict[str, Any]:
        if isinstance(val, dict):
            return dict(val)
        tok = str(val).strip()
        if ":" in tok or tok.lower() in ("skank", "siren", "riser", "stab", "cb", "cowbell"):
            name, idx = T.split_sample_token(tok)
            out: Dict[str, Any] = {"s": name}
            if idx is not None:
                out["n"] = idx
            return out
        # Try pure note first (e.g. f4, c#5, ab4, 72)
        try:
            m = T.note_to_midi(tok)
            return {"note": m}
        except T.PatternParseError:
            pass
        # Otherwise parse as rooted chord (Fm9, Dbmaj9, C7#9, Am)
        return T.parse_chord_token(tok)

    return raw_pat.fmap(_classify)


def build_fill_pattern(genre_key: str, kind: str = "fill") -> T.Pattern:
    """Build an exciting 1-bar live fill / snare-rush / drop-turnaround pattern."""
    g = genre_key.lower()
    if kind == "rush" or g == "breakcore":
        # Pitch-ramped 32nd-note snare rush!
        base = T.s("amen:2").slice(8, "2")
        return base.stut_with(8, T.Fraction(1, 32), lambda p: p.mul_param("speed", 1.08)).fast(2)
    if g == "phonk":
        # Rapid rolling trap hi-hat + double cowbell turnaround
        return T.s("phonk:0").splice(8, "0 1 2 4 [4 4] [4*4] 6 7")
    if g == "jungle":
        # Classic hurried Amen chop turnaround
        return T.s("amen:1").splice(8, "0 1 2 [2 5] [2*3] 5 [6*2] 7").hurry(1)
    if g == "drill":
        return T.s("think:0").splice(16, "0 [4*3] 8 [12*4] [2 6 10 14]").jux(lambda p: p.rev())
    # Liquid / Atmospheric silky snare-roll turnaround
    return T.s("twostep:0").splice(8, "0 1 2 3 4 [6 6] [6*3] 7")
