# SPDX-License-Identifier: AGPL-3.0-or-later
"""Track design: everything that is decided once per track.

A track is an arrangement (sections with an energy value and a seven-stem on/off code: a template of
the style book, or a form of its own walked from the rows of the templates, ``forms``), a key, a
chord progression from the song book with its B section, a sound for every role (pad, keys, bells,
lead, bass, break, layer kick, percussion, atmosphere), one hook with its answer, and a handful of
patterns. ``design`` draws all of that from a seed, and the track then writes the parts named in
``GENERATIVE`` for itself (its chord loop, its themes, their plan, its figures, its bass lines:
``motif``); the ``Track`` then answers questions like "which section is bar 57 in" and "which chord,
voiced how, sounds there". Nothing here makes sound and nothing depends on the clock, so the composer
can ask the same question twice and get the same answer.
"""
from __future__ import annotations

import importlib
import math
import os
from dataclasses import dataclass, field

from . import forms as FM
from . import harmony as H
from . import motif as M
from . import sampler
from . import stylebook as SB
from .core import rng_for
from .styles import STYLE_ORDER, Mood, Style

# corpus stems, in the order of the 7-character section code
CODE_STEMS = ("breaks", "kick", "bass", "pad", "keys", "perc", "atmos")
_CODE = {"0": 0.0, "h": 0.5, "1": 1.0}

# What a track writes for itself instead of drawing it from the song book's tables (``_generate``):
#   "lead"     hook, answer, fill and slow top line, plus a second theme
#   "blocks"   the plan that develops the themes in 8-bar blocks (theme, variation, second theme, lead rests)
#   "figures"  the rhythms and shapes of the arpeggio and of the chords
#   "bass"     written bass bars, paired anew
#   "chords"   the chord loop, drawn from what the song book's loops of its mode do; a line cliche on a minor
#              chord and the chords over a tonic pedal are written anew as well (``motif.kind`` names the nine
#              loops that stay written: one held chord, other bass lines, chromatic mediants)
#   "form"     the arrangement: an order of sections of its own, walked from the rows of the written ones (``forms``)
#   "takes"    which performance of its breaks the drummer plays: one of TAKES for the main break and one for the
#              top break, not one that break had the last time it came round (without the name every break is take 0)
#   "vocals"   syllables, phrasing and sampled replies
#   "groove"   new break slices around each track's kick and snare
# Take a name out and that part is the table's again; frozenset() is the engine as it was, on the same seed.
GENERATIVE = frozenset({"lead", "blocks", "figures", "bass", "chords", "form", "takes", "vocals", "groove"})
# Keep a starting loop or form only when its device needs a special voicing
# or the constrained walk cannot reach a valid ending.
P_WRITTEN = P_WRITTEN_LOOP = P_WRITTEN_FORM = 0.
P_SAMPLED = 0.5       # share of tracks that play sampled percussion where a pack has the piece
# How many performances of a break the tracks draw from (``breakbeat.render(take=...)``). A take is the same two
# written bars played again: another variation in bar 3, another fill in bar 4, other ghost notes, other timing and
# strengths, the same kit, tuning, room and level. Each take a track asks for is one more break to build.
TAKES = 4
# Takes no track is given: measured against take 0 of the same break they leave its level by more than 1.5 dB in
# a band in the two written bars, which the chops are cut from. Two end on a crash pushed ahead of the bar line
# that rings on under the downbeat (2 dB more above 2 kHz in bar 1); two are takes of the cross-stick break that
# come out 2 to 5 dB brighter above 8 kHz, the written bars included. Measure a take before letting it in.
TAKES_OUT = {"bongo_canyon": (3,), "stairwell_stomp": (1,), "rim_city": (1, 2)}
PACK_KINDS = ("shaker", "tambourine", "clap", "maracas")     # the pieces parts.py asks a pack for (new ones last)
# the recorded drum kit the break drummer can play instead of the modelled one (breakbeat.render(kit=...)), and the
# share of a style's tracks whose breaks, main and top, are played on it (a style that is not named: none)
KIT_PACK = "vkit"
P_KIT = {"atmospheric": 0.3, "liquid": 0.3, "jungle": 0.15}
# share of the tracks with a tine piano that play it from the recorded electric piano, where its pack is there
P_SAMPLED_KEYS = {"atmospheric": 0.35, "liquid": 0.5, "jungle": 0.4, "breakcore": 0.4, "phonk": 0.3, "drill": 0.2}
# Shares by mood (Focus, Cruise, Rave). Focus leaves words out.
P_SINGER = (.50, .80, .70)
P_LINES = (0., .55, .80)
P_PICKUP = (0., .45, .80)

# Two switches for listening, read from the environment once, here.  JUNGLEKIT_SAMPLES=0: no recording anywhere
# =1: a recording wherever the mood and parts allow one; anything else: the shares
# above.  JUNGLEKIT_WRITTEN=1: the hand-written tables instead of the parts a track writes for itself, and take 0
# of every break.
_SAMPLES = os.environ.get("JUNGLEKIT_SAMPLES", "").strip()
if _SAMPLES in ("0", "1"):
    P_SAMPLED = float(_SAMPLES)
    P_KIT = dict.fromkeys(STYLE_ORDER, P_SAMPLED)
    P_SAMPLED_KEYS = dict.fromkeys(STYLE_ORDER, P_SAMPLED)
    P_SINGER = (P_SAMPLED,) * 3
    P_LINES = P_PICKUP = (0., P_SAMPLED, P_SAMPLED)
if os.environ.get("JUNGLEKIT_WRITTEN", "").strip() == "1":
    GENERATIVE = frozenset()

def level_of(e: float) -> int:
    """Section energy 0..1 -> level 0..4 of ``harmony.ENERGY_LAYERS`` (air, float, cruise, roll, peak)."""
    return int(H.energy_level(float(e)))


def wchoice(rng, items, weights=None):
    """Weighted choice that tolerates empty weights and zero sums."""
    items = list(items)
    if not items:
        return None
    if weights is None:
        return items[int(rng.integers(len(items)))]
    w = [max(0.0, float(x)) for x in weights]
    tot = sum(w)
    if tot <= 0.0:
        return items[int(rng.integers(len(items)))]
    r = float(rng.random()) * tot
    acc = 0.0
    for it, x in zip(items, w):
        acc += x
        if r < acc:
            return it
    return items[-1]


def _info(module: str) -> dict:
    """Patch table of an instrument module ({} while a module is missing)."""
    try:
        m = importlib.import_module(f"{__package__}.{module}")
    except Exception:
        return {}
    info = getattr(m, "INFO", None)
    return dict(info) if isinstance(info, dict) else {}


def pick_patch(rng, module: str, wanted, weights=None, default: str = "") -> str:
    """First choice among ``wanted`` patches that the module really has."""
    have = _info(module)
    if have:
        pairs = [(p, (weights[i] if weights else 1.0)) for i, p in enumerate(wanted) if p in have]
        if not pairs:
            return default if default in have else next(iter(have))
        return wchoice(rng, [p for p, _ in pairs], [w for _, w in pairs])
    return wchoice(rng, list(wanted), weights) or default


# ----------------------------------------------------------------------------- sections

@dataclass(slots=True)
class Sec:
    index: int
    name: str
    start: int          # local bar, 0-based
    bars: int
    e: float            # energy after the track's scaling, 0..1
    level: int          # 0..4
    kind: str           # style-book section type
    on: dict            # corpus stem -> 0.0 / 0.5 / 1.0
    auto: dict          # break_lp / break_hp / bass_lp / pad_lp: Hz or (start, end)
    chops: tuple
    out: tuple          # transition devices fired at the end of the section
    role: str           # song-book recipe: intro / build / main_a / breakdown / build_b / main_b / main_c / outro
    run: int            # which bass run of the track this belongs to (0 = before the first)
    text: str = ""

    @property
    def end(self) -> int:
        return self.start + self.bars


def _section_roles(sections) -> list[tuple[str, int]]:
    """Song-book role (a key of ``harmony.SECTION_RECIPE``) and bass-run number for every
    style-book section."""
    has = [sec[3][2] != "0" for sec in sections]
    out = []
    run, prev_bass, seen = 0, False, False
    for i, (_name, _bars, _e, _code, _auto, meta) in enumerate(sections):
        kind = meta["type"]
        if has[i] and not prev_bass:
            run += 1
        prev_bass = has[i]
        if kind in H.ARRANGEMENT_SECTION_MAP:
            role = H.recipe_for(kind, seen, any(has[i:]))
        else:
            role = "main_a" if has[i] else "breakdown"
        seen = seen or has[i]
        out.append((role, run))
    return out


# ----------------------------------------------------------------------------- harmony of a section

@dataclass(slots=True)
class Harm:
    key_pc: int
    mode: str
    chords: list            # [(root, quality as played, bars)]
    written: list           # [(root, quality as written)]
    bass_roots: list        # per chord: root override or None
    pad: list               # MIDI notes per chord
    keys: list
    starts: list            # first bar of each chord inside the cycle
    bars: int               # cycle length
    dev: tuple
    planing: bool
    chord_rel: bool         # melodies should follow the chords, not the key

    def at(self, bar: int) -> tuple[int, int, int]:
        """(chord index, bar inside the chord, bars of the chord) for a bar counted from the
        section start."""
        p = bar % self.bars
        i = 0
        for j, s in enumerate(self.starts):
            if s <= p:
                i = j
        return i, p - self.starts[i], self.chords[i][2]


# ----------------------------------------------------------------------------- the track

_TITLE_A = {
    "dreamy": ("Glass", "Pastel", "Slow", "Paper", "Soft", "Weightless", "Lilac", "Morning"),
    "jazzy": ("Late", "Blue", "Smoked", "Velvet", "Second", "Quiet", "Amber", "Loose"),
    "nocturnal": ("Night", "Sodium", "Midnight", "Empty", "Last", "Neon", "Dim", "After"),
    "oceanic": ("Shoal", "Deep", "Salt", "Coral", "Drift", "Blue", "Harbour", "Low"),
    "melancholic": ("Faded", "Grey", "Lost", "Winter", "Distant", "Rain", "Old", "Hollow"),
    "uplifting": ("Bright", "First", "Open", "High", "Clear", "Summer", "New", "Golden"),
    "mysterious": ("Hidden", "Strange", "Cold", "Silent", "Outer", "Buried", "Half", "Under"),
    "heroic-game": ("Final", "Turbo", "Crystal", "Polygon", "Hyper", "Sky", "Chrome", "Sector"),
}
_TITLE_B = {
    "dreamy": ("Garden", "Rooms", "Halo", "Lanterns", "Window", "Clouds", "Orbit", "Lullaby"),
    "jazzy": ("Session", "Avenue", "Sketch", "Corner", "Standard", "Balcony", "Chorus", "Quarter"),
    "nocturnal": ("Drive", "Arcade", "Platform", "Signals", "Overpass", "Windows", "Transit", "Shift"),
    "oceanic": ("Current", "Lagoon", "Shelf", "Swell", "Estuary", "Reef", "Tide", "Sounding"),
    "melancholic": ("Letters", "Photographs", "Stations", "Fields", "Echoes", "Rooms", "Seasons", "Leaving"),
    "uplifting": ("Light", "Horizon", "Roads", "Rise", "Skyline", "Days", "Coast", "Signal"),
    "mysterious": ("Temple", "Cipher", "Vault", "Lantern", "Monolith", "Tunnel", "Archive", "Fog"),
    "heroic-game": ("Circuit", "Zone", "Stage", "Runner", "Garage", "Drift", "Loop", "Select"),
}

# which flavour of the song book each style leans on
_FLAVOUR_BY_STYLE = {
    "atmospheric": {"glr_atmospheric": 0.62, "ps1_y2k": 0.28, "liquid_jazzy": 0.10},
    "liquid": {"glr_atmospheric": 0.15, "ps1_y2k": 0.25, "liquid_jazzy": 0.60},
    "jungle": {"glr_atmospheric": 0.65, "ps1_y2k": 0.20, "liquid_jazzy": 0.15},
    "breakcore": {"glr_atmospheric": 0.50, "ps1_y2k": 0.20, "liquid_jazzy": 0.30},
    "phonk": {"glr_atmospheric": 0.72, "ps1_y2k": 0.18, "liquid_jazzy": 0.10},
    "drill": {"glr_atmospheric": 0.60, "ps1_y2k": 0.25, "liquid_jazzy": 0.15},
}
_DARK_MOODS = ("nocturnal", "mysterious", "melancholic")
_MINOR_MODES = ("aeolian", "dorian", "phrygian")

_PAD_BY_FLAVOUR = {
    "glr_atmospheric": {"strings": 1.0, "warm": 1.0, "choir": 0.7, "tape": 0.9, "halo": 0.5, "sweep": 0.4},
    "ps1_y2k": {"glass": 1.0, "halo": 0.8, "strings": 0.7, "sweep": 0.6, "warm": 0.4, "choir": 0.4},
    "liquid_jazzy": {"warm": 1.0, "strings": 0.8, "tape": 0.8, "glass": 0.3, "halo": 0.3},
}
_PAD_BY_MOOD = {
    "oceanic": ("sweep", "halo", "choir"), "nocturnal": ("warm", "tape", "strings"),
    "dreamy": ("glass", "halo", "choir"), "mysterious": ("choir", "sweep", "tape"),
    "jazzy": ("warm", "tape"), "melancholic": ("strings", "warm"),
    "uplifting": ("glass", "strings"), "heroic-game": ("glass", "strings", "sweep"),
}
_BED_BY_MOOD = {
    "oceanic": ("surf", "underwater", "wind"), "nocturnal": ("night", "city", "rain"),
    "dreamy": ("space", "wind", "forest"), "mysterious": ("space", "underwater", "night"),
    "jazzy": ("city", "rain", "vinyl"), "melancholic": ("rain", "wind", "vinyl"),
    "uplifting": ("forest", "surf", "wind"), "heroic-game": ("space", "wind", "city"),
}
# song-book instrument family -> (module, patches by preference)
VOICES = {
    "bell": ("mallets", ("bell", "crystal", "musicbox")),
    "vibes": ("mallets", ("vibes", "marimba", "kalimba")),
    "pluck": ("mallets", ("pluck", "kalimba", "marimba")),
    "ep": ("keys", ("rhodes", "dx_ep", "piano")),
    "flute": ("leads", ("flute", "pan", "ocarina")),
    "lead": ("leads", ("glide", "vox", "koto", "harp")),
    "pad_top": ("leads", ("vox", "pan", "flute")),
}
# share of a style's tracks whose sub sits a tone deeper (D1 36.7 Hz .. C sharp 2 69.3 Hz)
_DEEP_SUB = {"atmospheric": 0.18, "liquid": 0.12, "jungle": 0.20, "breakcore": 0.12, "phonk": 0.35, "drill": 0.30}
_BASS_PATCH_BY_TAG = {
    "808-drop": ("sub808", "sub"), "rolling": ("sub", "deep", "sub808"), "dubby": ("deep", "sub"),
    "jazzy": ("upright", "fm", "deep"), "call-response": ("deep", "fm", "sub"),
    "half-time": ("sub808", "sub", "deep"), "minimal": ("sub", "sub808"),
}
_SAMPLER_BY_STYLE = {
    "atmospheric": ("s950", "s950", "mpc60"), "liquid": ("s1000", "mpc60", "s950"),
    "jungle": ("s950", "sp1200", "s950"), "breakcore": ("mpc60", "s950", "sp1200"),
    "phonk": ("sp1200", "s950lo", "s950"), "drill": ("s950", "mpc60", "s1000"),
}
KICK_SHEETS = {
    "glide_fast": dict(f0=315.0, f1=70.0, tc=0.006, t20=0.16, click=-6.0),
    "glide_slow": dict(f0=256.0, f1=57.0, tc=0.027, t20=0.13, click=-7.0),
    "twostep": dict(f0=190.0, f1=62.0, tc=0.010, t20=0.125, click=-13.0, click_hz=4000.0, warm=1.0),
}


@dataclass(slots=True)
class Track:
    index: int
    seed: int
    style: Style
    mood: Mood
    tpl_id: str
    secs: list
    bars: int
    cue_in: list            # [(local bar 0-based, kind)]
    cue_out: list
    bpm: float
    tonic: int
    mode: str
    flavour: str
    hmood: str
    prog: dict
    prog_b: tuple | None    # (progression, tonic shift)
    title: str = ""
    swing: float = 52.0
    # sounds
    pad: str = "warm"
    pad_air: str = ""
    pad_macro: dict = field(default_factory=dict)
    comp: tuple = ("keys", "rhodes")
    hook_voice: str = "bell"
    hook_inst: tuple = ("mallets", "bell")
    answer_voice: str = "vibes"
    answer_inst: tuple = ("mallets", "vibes")
    arp_voice: str = "pluck"
    arp_inst: tuple = ("mallets", "pluck")
    top_inst: tuple = ("leads", "vox")
    bass_patch: dict = field(default_factory=dict)     # pattern id -> patch
    sub_low: int = H.REGISTER["sub_root"][0]           # lowest note of the sub's slot octave (26 = a deep track)
    bed: str = "rain"
    brk: dict = field(default_factory=dict)            # kwargs of breakbeat.render
    brk_top: dict = field(default_factory=dict)
    kick: dict = field(default_factory=dict)           # kwargs of machines.kick
    perc: dict = field(default_factory=dict)           # palette
    # material
    hook: dict | None = None
    answer: dict | None = None
    fill: dict | None = None
    topline: dict | None = None
    arp_lo: dict | None = None
    arp_hi: dict | None = None
    comp_pat: dict | None = None
    comp_alt: dict | None = None
    scheme: tuple = ()
    bass_light: dict | None = None
    bass_main: dict | None = None
    bass_alt: dict | None = None
    feature: str = "hook"
    wide_arp: float = 0.35
    brk_pending: dict | None = None      # break re-rendered for a new tempo, used once it is ready
    top_pending: dict | None = None      # the same for the top break
    open_pads: int = 0                   # 1: intro and outro without thirds, 2: the whole track
    drone: float = 1.0                   # level of the soft sub that holds the root under beatless sections
    theme_b: dict | None = None          # the second theme of a track that wrote its own: {"hook": cell, "answer": cell}
    blocks: dict = field(default_factory=dict)       # motif.plan: (section, 8-bar block) -> (label, scheme, last slot)
    perc_pack: dict = field(default_factory=dict)    # sampled percussion: kind -> entries of one pack ({}: modelled)
    keys_pack: str = ""                  # sampkeys.digest of the recorded electric piano that plays the tine piano ("": modelled)
    singer: tuple = field(default=(), repr=False)   # (id, hash, pitch period, vowel colour)
    line: tuple = field(default=(), repr=False)     # one long take and its syllable boundaries
    recent_lines: tuple = field(default=(), repr=False)
    pickup: tuple = ()                  # one DJ cut per track at most
    recent_calls: tuple = ()            # words used by the last few tracks with calls
    _harm: dict = field(default_factory=dict)
    _ext: Sec | None = None
    _lead: Sec | None = None

    # -- sections
    def sec_at(self, local: int) -> tuple[Sec, int]:
        """Section and bar inside it for a local bar (past the end: a bass-less run-out; before
        bar 0: an eight-bar beatless lead-in, used when a set starts cold)."""
        if local < 0:
            if self._lead is None:
                drums = self.secs[0].on["breaks"] > 0.0
                self._lead = Sec(-1, "lead_in", -8, 8, 0.16, level_of(0.16), "ambient",
                                 {"breaks": 0.0, "kick": 0.0, "bass": 0.0, "pad": 1.0, "keys": 0.5, "perc": 0.0,
                                  "atmos": 1.0}, {"pad_lp": (1300, 5200)}, (), ("rev_cym_1",) if drums else (),
                                 "intro", 0)
            return self._lead, max(0, local + 8)
        if local >= self.bars:
            if self._ext is None:
                last = self.secs[-1]
                # the run-out carries on as the track ended: a beatless ending stays beatless
                drums = float(last.on.get("breaks", 0.0))
                self._ext = Sec(len(self.secs), "run_out", self.bars, 1 << 20, 0.36, level_of(0.36), "outro",
                                {"breaks": drums, "kick": 0.0, "bass": 0.0, "pad": 0.5 if drums > 0.0 else 1.0,
                                 "keys": 0.0, "perc": min(drums, float(last.on.get("perc", 0.0))), "atmos": 1.0},
                                {"break_hp": 220}, ("basic",), (), "outro", last.run)
            return self._ext, max(0, local - self.bars)
        lo, hi = 0, len(self.secs) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.secs[mid].start <= local:
                lo = mid
            else:
                hi = mid - 1
        s = self.secs[lo]
        return s, local - s.start

    def next_sec(self, sec: Sec) -> Sec | None:
        i = sec.index + 1
        return self.secs[i] if 0 <= i < len(self.secs) else None

    def prev_sec(self, sec: Sec) -> Sec | None:
        i = sec.index - 1
        return self.secs[i] if 0 <= i < len(self.secs) else None

    @property
    def key_name(self) -> str:
        label = {"aeolian": "minor", "ionian": "major"}.get(self.mode, self.mode)
        return f"{H.NOTE_NAMES[self.tonic % 12]} {label}"

    # -- harmony
    def harm(self, role: str, cap: int | None = None) -> Harm:
        rec = H.SECTION_RECIPE.get(role) or H.SECTION_RECIPE["main_a"]
        colour = int(rec["colour"]) if cap is None else min(int(rec["colour"]), int(cap))
        if self.open_pads >= 2 or (self.open_pads == 1 and role in ("intro", "outro")):
            colour = min(colour, 1)              # open fifths and sus chords: no third
        k = (role, colour)
        h = self._harm.get(k)
        if h is None:
            h = self._harm[k] = self._make_harm(rec, colour)
        return h

    def _make_harm(self, rec: dict, colour: int) -> Harm:
        prog, key, mode = self.prog, self.tonic, self.mode
        which = rec["prog"]
        bass = list(prog["bass"]) if "bass" in prog else None
        if which == "B" and self.prog_b is not None:
            prog, shift = self.prog_b
            key = (self.tonic + shift) % 12
            mode = prog["mode"]
            chords = list(prog["prog"])
            bass = list(prog["bass"]) if "bass" in prog else None
        elif which == "B":
            chords = H.augment(prog["prog"], 2)
        elif which == "A_head":
            chords = H.prog_head(prog, 8)
            bass = bass[:len(chords)] if bass else None
        else:
            chords = list(prog["prog"])
        k = int(rec.get("augment", 1))
        if k > 1:
            chords = H.augment(chords, k)
        dev = tuple(prog["dev"])
        planing = bool(set(dev) & {"planing_m9", "planing_maj7"})
        played = [(r, H.colour_at(r, q, mode, colour, dev), b) for r, q, b in chords]
        top = tuple(H.MOOD_RECIPES.get(self.hmood, {}).get("pad_top_degrees", ()))
        try:
            if planing and len({q for _, q, _ in played}) == 1:
                pad = H.plane(key, played, "pad")
                keys = H.plane(key, played, "keys")
            else:
                pad = H.voice_lead(key, played, "pad", loop=True, bass=bass, top_pref=top)
                keys = H.voice_lead(key, played, "keys", loop=True, bass=bass)
        except Exception:
            played = [(r, q, b) for r, q, b in chords]
            pad = H.voice_lead(key, played, "pad", loop=True, bass=bass)
            keys = H.voice_lead(key, played, "keys", loop=True, bass=bass)
        starts, acc = [], 0
        for _, _, b in played:
            starts.append(acc)
            acc += b
        rel = bool(set(dev) & {"planing_m9", "planing_maj7", "chromatic_mediant", "modal_interchange",
                               "tritone_sub", "secondary_dominant"})
        return Harm(key, mode, played, [(r, q) for r, q, _ in chords], bass or [None] * len(played),
                    [sorted(int(n) for n in v) for v in pad], [sorted(int(n) for n in v) for v in keys],
                    starts, acc, dev, planing, rel)


# ----------------------------------------------------------------------------- design

def _pick_template(rng, mood_key: str, recent: list) -> dict:
    w = SB.ENERGY_MODEL["moods"][mood_key]["templates"]
    pool = [a for a in SB.ARRANGEMENTS if w.get(a["id"][0], 0.0) > 0.0]
    gap = int(SB.STREAM_RULES["variety"]["template_repeat_gap"])
    fresh = [a for a in pool if a["id"] not in recent[-gap:]] or pool
    per_letter = {}
    for a in fresh:
        per_letter[a["id"][0]] = per_letter.get(a["id"][0], 0) + 1
    return wchoice(rng, fresh, [w[a["id"][0]] / per_letter[a["id"][0]] for a in fresh])


# a progression heard this few tracks ago is not taken up again while the mood has another in a mode the key walk
# can reach: where a mood and mode have only one or two, walking back through the used ones would bring the one from
# two tracks ago straight back
_PROG_CLOSE = 4


def _pick_key(rng, style: Style, hmood: str, flavour: str, prev: "Track | None", hist: dict):
    """(tonic, mode, progression) for the next track: the mood's modes, the style's lean to minor,
    and - after the first track - the DJ's key walk around the circle of fifths."""
    recipe = H.MOOD_RECIPES[hmood]["modes"]
    used = list(hist.get("progs", []))[-int(H.PROG_SAMPLING["no_repeat_last_tracks"]):]

    def progs(mode, close):
        # where the mood and mode have no progression the last tracks left unused, the ones they used longest ago
        # come back first, but none of the last ``close`` and never the one just played: the next track would
        # sound like a second half of it
        c = H.progression_candidates(hmood, mode, flavour)
        for k in range(len(used), min(len(used), close) - 1, -1):
            fresh = [(w, pid) for w, pid in c if pid not in used[-k:]]
            if fresh:
                return fresh
        return c if not used else []

    def lean(mode):
        return style.minor if mode in _MINOR_MODES else (1.0 - style.minor)

    for close in (_PROG_CLOSE, 1):      # ... and only where no mode has such a one, back to the last but one
        options = []
        if prev is None:
            for mode, mw in recipe.items():
                if not progs(mode, close):
                    continue
                for t, tw in H.TONIC_WEIGHTS.items():
                    options.append((tw * mw * lean(mode), t, mode, 0))
        else:
            since_jump = int(hist.get("since_jump", 99))
            same_run = int(hist.get("same_key_run", 1))
            for w, t, mode, dist, _n in H.next_key_candidates(prev.tonic, prev.mode):
                if not progs(mode, close):
                    continue
                if dist >= H.KEY_RULES["jump_distance"] and since_jump < H.KEY_RULES["tracks_between_jumps_min"]:
                    continue
                if (t, mode) == (prev.tonic, prev.mode) and same_run >= H.KEY_RULES["identical_key_run_max"]:
                    continue
                options.append((w * (recipe.get(mode, 0.0) + 0.03) * lean(mode), t, mode, dist))
        if options:
            break
    if not options:
        mode = next(iter(recipe))
        options = [(1.0, 5, mode, 0)]
    _w, tonic, mode, dist = wchoice(rng, options, [o[0] for o in options])
    # a written descending bass line is only offered in the keys where it does not fold
    fits = {pid for _w2, pid in H.progression_candidates(hmood, mode, flavour, int(tonic))}
    cands = [c for c in progs(mode, close) if c[1] in fits] or progs(mode, close) or \
        [(1.0, p["id"]) for p in H.PROGRESSIONS if p["mode"] == mode and p["id"] not in used[-_PROG_CLOSE:]] or \
        [(1.0, p["id"]) for p in H.PROGRESSIONS if p["mode"] == mode and p["id"] not in used[-1:]]
    pid = wchoice(rng, [c[1] for c in cands], [c[0] for c in cands])
    prog = next(p for p in H.PROGRESSIONS if p["id"] == pid)
    return int(tonic), mode, prog, int(dist)


def _cells(role: str, mode: str, hmood: str, rel: str, voice: str | None = None, bars=None) -> list[tuple[float, dict]]:
    out = []
    for c in H.MELODIC_CELLS:
        if c["role"] != role or c["rel"] != rel:
            continue
        if "any" not in c["modes"] and mode not in c["modes"]:
            continue
        if bars is not None and c["bars"] not in bars:
            continue
        w = 1.0
        if hmood in c["mood"]:
            w *= 3.0
        if voice and voice in c["inst"]:
            w *= 2.0
        out.append((w, c))
    return out


def _bass_pick(rng, level: int, hmood: str, flavour: str, style: Style, avoid=()) -> dict | None:
    ids = H.bass_candidates(level, hmood) or H.bass_candidates(level, None)
    fl = set(H.FLAVOURS[flavour]["bass"])
    pool = [b for b in H.BASS_PATTERNS if b["id"] in ids and b["id"] not in avoid]
    if not pool:
        return None
    w = []
    for b in pool:
        x = 2.0 if fl & set(b["tags"]) else 1.0
        if "jazzy" in b["tags"]:
            x *= 0.4 + 1.6 * style.jazz
        if "half-time" in b["tags"]:
            x *= 1.0 + 1.5 * style.halftime
        if "808-drop" in b["tags"]:
            x *= 0.6 + 1.2 * style.reese
        w.append(x)
    return wchoice(rng, pool, w)


def _bass_patch(rng, pat: dict, style: Style, flavour: str, level: int) -> str:
    tag = pat["tags"][0]
    wanted = list(_BASS_PATCH_BY_TAG.get(tag, ("sub", "deep")))
    if tag == "jazzy" and flavour != "liquid_jazzy" and style.jazz < 0.6:
        wanted = ["deep", "fm", "sub"]
    if style.reese >= 0.7 and level >= 3 and tag != "jazzy":
        # a reese style (Techstep) plays its grooves and drops on the reese, whatever the line; the light line
        # of its intros, builds and breakdowns stays a sub, and a walking line keeps its round bass
        return pick_patch(rng, "bass", ["reese"], None, "sub")
    if level >= 3 and tag in ("rolling", "call-response", "dubby") and float(rng.random()) < style.reese * 0.6:
        wanted = ["reese"] + wanted
    w = [1.0 / (1 + i) for i in range(len(wanted))]
    if wanted[0] == "reese":
        w[0] = 3.0
    return pick_patch(rng, "bass", wanted, w, "sub")


def _bass_anew(t: "Track", prev: "Track", rng, hmood: str, flavour: str, style: Style, rave: bool) -> None:
    """Draw again the lines of ``t`` that the track before it played (light, main or alternative), each from the
    others that fit; one stays only where nothing else does. Left to the draw, one track in twelve takes up the
    main riff of the one it follows, sometimes all three lines, and in the overlap of a hand-over that is heard
    as the old track going on. ``rng`` is the line's own dice: the track's later draws (breaks, kick, percussion)
    do not move with it. A line the track before paired anew (``_generate``) counts as the written line it was
    made from, whose first bar it plays."""
    heard = {p.get("like", p["id"]) for p in (prev.bass_light, prev.bass_main, prev.bass_alt) if p is not None}
    old = (t.bass_light, t.bass_main, t.bass_alt)
    if not heard & {p["id"] for p in old if p is not None}:
        return
    light, main, alt = old
    # as in design: the main line falls back on the light one and the alternative on the main one
    if light is not None and light["id"] in heard:
        light = _bass_pick(rng, 2, hmood, flavour, style, heard) or \
            _bass_pick(rng, 1, hmood, flavour, style, heard) or light
    if main is not None and main["id"] in heard:
        main = _bass_pick(rng, 3, hmood, flavour, style, heard) or (light if main is old[0] else main)
    if alt is not None and (alt["id"] in heard or (main is not None and alt["id"] == main["id"])):
        avoid = heard | ({main["id"]} if main is not None else set())
        alt = _bass_pick(rng, 4 if rave else 3, hmood, flavour, style, avoid) or (main if alt is old[1] else alt)
    patch = {}
    for pat, was, lv in ((light, old[0], 2), (main, old[1], 3), (alt, old[2], 4)):
        if pat is not None and pat["id"] not in patch:
            patch[pat["id"]] = t.bass_patch[pat["id"]] if pat is was else _bass_patch(rng, pat, style, flavour, lv)
    t.bass_light, t.bass_main, t.bass_alt = light, main, alt
    t.bass_patch.clear()
    t.bass_patch.update(patch)


def _catalog() -> dict:
    try:
        m = importlib.import_module(f"{__package__}.breakbeat")
        cat = getattr(m, "CATALOG", {})
        return dict(cat) if isinstance(cat, dict) else {}
    except Exception:
        return {}


def _kit_digest(pack: str) -> str:
    """What a break request names the recorded kit ``pack`` by ("": no such pack, or one with a damaged file)."""
    try:
        return str(importlib.import_module(f"{__package__}.breakbeat").kit_digest(pack))
    except Exception:
        return ""


# The style's taste picks the main break, and a set would play the few breaks it likes best over and over while
# others wait for hours. A break that no track of the last _BREAK_MEMORY had for its main one weighs
# _BREAK_UNHEARD times as much: in two hours a set plays all of them, and the style still leans the same way
# (on average its breaks are as busy and as bright as before, within 0.025). The top layer of a track is not
# one of the main breaks of the last two tracks, nor one of their tops (_TOP_GAP).
_BREAK_MEMORY = 32
_BREAK_UNHEARD = 4.0
_TOP_GAP = 2


def _pick_break(rng, style: Style, mood: Mood, bpm: float, recent: list, top: bool = False, avoid=(),
                unheard=()) -> dict:
    """A break for a track: ``recent`` are the main breaks of the tracks before, the last few of which are not
    used again; none of ``avoid`` is used, and a main break in ``unheard`` is the more likely."""
    cat = _catalog()
    names = [n for n in cat if n not in avoid]
    if not names:
        return {"name": "", "bpm": float(round(bpm)), "seed": int(rng.integers(3)), "take": 0, "color": "s950",
                "crush": 0.5, "room": 0.5}
    fresh = [n for n in names if n not in recent[-int(SB.STREAM_RULES["variety"]["break_pairing_repeat_gap"]):]] or names
    busy_t = 0.25 + 0.5 * style.amen + 0.2 * (mood.edits - 0.4)
    w = []
    for n in fresh:
        c = cat[n] if isinstance(cat[n], dict) else {}
        busy = float(c.get("busy", 0.5))
        bright = float(c.get("bright", 0.5))
        x = math.exp(-((busy - busy_t) / 0.3) ** 2) * math.exp(-((bright - style.brightness) / 0.45) ** 2)
        if top:
            x = (0.3 + bright) * (0.5 + float(c.get("ride", 0.0)) * 0.3 + float(c.get("tamb", 0.0)) * 0.5 + busy * 0.5)
        feel = str(c.get("feel", ""))
        if style.halftime > 0.5 and ("half" in feel or "slow" in feel or "heavy" in feel):
            x *= 1.6
        if style.two_step > 0.5 and ("straight" in feel or "two" in feel or "tight" in feel):
            x *= 1.5
        w.append((x + 0.02) * (_BREAK_UNHEARD if not top and n in unheard else 1.0))
    name = wchoice(rng, fresh, w)
    colors = _SAMPLER_BY_STYLE.get(style.key, ("s950",))
    color = colors[int(rng.integers(len(colors)))] if not top else "s1000"
    crush = round(0.3 + 0.1 * int(rng.integers(4)) + (0.1 if style.key in ("jungle", "phonk") else 0.0), 1)
    room = round(0.6 + 0.1 * int(rng.integers(3)) + 0.2 * (style.space - 0.6), 1)
    return {"name": name, "bpm": float(round(bpm)), "seed": int(rng.integers(3)), "take": 0, "color": color,
            "crush": float(min(1.0, max(0.0, crush))), "room": float(min(1.0, max(0.0, room)))}


def _kick_for(rng, style: Style, tonic: int) -> dict:
    if style.two_step >= 0.5:
        name = "twostep"
    elif style.halftime >= 0.5:
        name = "glide_slow"
    else:
        name = wchoice(rng, ["glide_fast", "twostep", "glide_slow"], [0.3 + style.amen, 0.6 - 0.4 * style.amen + 0.3, 0.25])
    kw = dict(KICK_SHEETS[name])
    # land the tail on the key note or its fifth, whichever is nearest the sheet's own tail inside F1..B1 (43.7 to
    # 61.7 Hz: every key has one of the two there). A tail of 63-74 Hz rings just under the body of the break's own
    # kick (95-135 Hz) and adds to it where the master's glue listens (from 100 Hz up), which makes the glue pull
    # harder on every kick; lower down the layer is the weight under the break's kick, as it is meant to be.
    # Only the tail moves: the sweep starts where the sheet starts it, since a sweep moved down with the tail
    # (a fourth or a fifth for many keys) loses the 160 Hz-1 kHz punch that carries the kick on small speakers.
    best, best_d = kw["f1"], 99.0
    for pc in (tonic % 12, (tonic + 7) % 12):
        for m in range(24, 48):
            if m % 12 != pc:
                continue
            hz = H.midi_hz(m)
            if 43.5 <= hz <= 63.0:
                st = abs(12.0 * math.log2(hz / kw["f1"]))
                if st < best_d:
                    best, best_d = hz, st
    kw["f1"] = round(best, 2)
    kw["sheet"] = name
    return kw


def _perc_palette(rng, style: Style, mood: Mood, hmood: str) -> dict:
    """Which percussion a track owns (the composer brings the pieces in and out by energy)."""
    machine = style.key in ("drill",) or (mood.key == "rave" and float(rng.random()) < 0.5)
    hat = wchoice(rng, ["shaker", "hat909", "hat808", "tamb"],
                  [1.2 - 0.6 * style.two_step, 0.9 if machine else 0.3, 0.5 if machine else 0.25, 0.25 + 0.5 * style.amen])
    hands = wchoice(rng, ["conga", "conga808", "bongo", "tamb", "none"],
                    [0.9, 0.7, 0.5, 0.5, 0.5 + 0.6 * style.two_step])
    rim = wchoice(rng, ["rim808", "clave808", "sidestick"], [1.0, 0.7, 0.35])
    rim_fig = wchoice(rng, ["rim_dub_a", "rim_dub_b", "rim_answer", "clave_son_32", "clave_son_23", "clave_rumba_32",
                            "rim_offbeats"], [1.0, 0.8, 0.6, 0.35, 0.3, 0.3, 0.4])
    if rim != "clave808" and rim_fig.startswith("clave"):
        rim_fig = "rim_dub_a"
    ride = wchoice(rng, ["ride", "ride909"], [1.0, 0.6 if machine else 0.15])
    kit = wchoice(rng, ["funk", "soul", "jazz", "rock70"], [1.0, 0.8, 0.5 + style.jazz, 0.4])
    return {"hat": hat, "hands": hands, "rim": rim, "rim_fig": rim_fig, "ride": ride, "kit": kit,
            "snare": wchoice(rng, ["sd909", "sd808", "clap808", "rim"], [1.0, 0.6, 0.5, 0.4]),
            "side": 1 if float(rng.random()) < 0.5 else -1}


def _patch_range(inst: tuple) -> tuple:
    """MIDI range of an instrument's patch (everything where the patch names none)."""
    r = _info(inst[0]).get(inst[1], {}).get("range")
    return (int(r[0]), int(r[1])) if r else (0, 127)


def _generate(t: Track, prev: Track | None, themes: list) -> None:
    """What the track writes for itself, after every draw of ``design``: the table picks stay as drawn (they give
    the bass its kind and sound), and each part named in
    ``GENERATIVE`` replaces its pick. All of it comes from streams of its own, so the track's other draws, the
    drums and the hand-overs are the same with any part switched off. The chord loop comes first: the themes and
    the bass are written over it. ``prev``: the track before, whose roots the new loop does not take up."""
    if "chords" in GENERATIVE and M.writes(t.prog) and \
            float(rng_for("motif.written", t.seed, t.index, "chords").random()) >= P_WRITTEN_LOOP:
        got = M.chords(t, tuple(r for r, _q, _b in prev.prog["prog"]) if prev is not None else ())
        if got is not None:
            t.prog, t.prog_b = got
    if "lead" in GENERATIVE and t.hook is not None and \
            float(rng_for("motif.written", t.seed, t.index).random()) >= P_WRITTEN:
        ranges = {"hook": _patch_range(t.hook_inst), "answer": _patch_range(t.answer_inst),
                  "top": _patch_range(t.top_inst)}
        for attempt in range(16):
            got = M.compose(t, ranges, attempt)
            shape = M.hook_shape(got["hook"])
            if shape not in themes:
                break
        themes.append(shape)
        del themes[:-512]
        t.theme_b = got.pop("theme_b")
        t.hook, t.answer, t.fill, t.topline = got["hook"], got["answer"], got["fill"], got["topline"]
    if "blocks" in GENERATIVE and t.hook is not None:
        t.blocks = M.plan(t)
    if "figures" in GENERATIVE:
        for name, pat in M.figures(t).items():
            setattr(t, name, pat)
    if "bass" in GENERATIVE:
        for name, new in M.bass_lines(t).items():
            old = getattr(t, name)
            if new is not old:
                t.bass_patch[new["id"]] = t.bass_patch.get(old["id"], "sub")
                setattr(t, name, new)
    # sampled percussion: one coin per track, then one pack per piece.  With no pack shipped nothing is drawn
    # and every hit is the modelled one, under the key it always had
    packs = {kind: sampler.pack(kind) for kind in PACK_KINDS}
    if any(packs.values()):
        r = rng_for("pack", t.seed, t.index)
        if float(r.random()) < P_SAMPLED:
            for kind, by_name in packs.items():
                if by_name:
                    names = sorted(by_name)
                    t.perc_pack[kind] = by_name[names[int(r.integers(len(names)))]]
    # the recorded electric piano: one coin per track that has the tine piano.  With no pack shipped nothing is
    # drawn and every phrase is the modelled one, under the key it always had
    if ("keys", "rhodes") in (t.comp, t.hook_inst, t.answer_inst):
        try:
            pack = str(importlib.import_module(f"{__package__}.sampkeys").digest("wurli"))
        except Exception:
            pack = ""
        if pack and float(rng_for("keys.pack", t.seed, t.index).random()) < P_SAMPLED_KEYS.get(t.style.key, 0.0):
            t.keys_pack = pack
    _vocal_packs(t, prev)


def _vocal_packs(t: Track, prev: Track | None) -> None:
    """Draw the singer and the DJ's record independently of the score and each other."""
    mood = t.mood.index
    if ("leads", "vox") in (t.hook_inst, t.answer_inst, t.top_inst) and P_SINGER[mood] and \
            rng_for("singer", t.seed, t.index).random() < P_SINGER[mood]:
        bank = sampler.pack("singer").get("sung.singer", ())
        if bank and all(isinstance(e.get("period"), int) and 48 <= e["period"] <= 512 for e in bank):
            t.singer = tuple((e["id"], e["sha"], e["period"], e["art"]) for e in bank)
    t.recent_lines = prev.recent_lines if prev else ()
    if "vocals" in GENERATIVE and P_LINES[mood]:
        rng = rng_for("line", t.seed, t.index)
        if rng.random() < P_LINES[mood]:
            pool = sampler.pack("line").get("lines.line", ())
            if pool:
                entry = wchoice(rng, [e for e in pool if e["id"] not in t.recent_lines] or pool)
                cuts = entry.get("cuts")
                if isinstance(cuts, list) and len(cuts) >= 3 and all(
                        isinstance(c, list) and len(c) == 3 and all(isinstance(n, int) for n in c)
                        and 48 <= c[0] <= 512 and 0 <= c[1] < c[2] for c in cuts):
                    t.line = entry["id"], entry["sha"], tuple(map(tuple, cuts))
                    t.recent_lines = (*t.recent_lines[-5:], entry["id"])
    t.recent_calls = prev.recent_calls if prev is not None else ()
    if not P_PICKUP[mood]:
        return
    rng = rng_for("pickup", t.seed, t.index)
    if rng.random() >= P_PICKUP[mood]:
        return
    # Only the track's own builds. DJ hand-overs and manual fills keep their cues.
    slots = [(s.index, name) for s in t.secs for name in s.out if name in ("rev_cym_1", "rev_cym_2")]
    if not slots:
        return
    slot = wchoice(rng, slots)
    shout = mood == 2 and rng.random() < .68
    if shout:
        calls = sampler.pack("shout").get("dubcuts.shout", ())
        # Two readings of the same word share one place in the memory.
        def family(e):
            return e["id"].rstrip("0123456789_")

        entry = wchoice(rng, [e for e in calls if family(e) not in t.recent_calls])
        if entry:
            t.recent_calls = (*t.recent_calls[-11:], family(entry))
    else:
        vinyl = sampler.pack("vinyl").get("dubcuts.vinyl", ())
        last = prev.pickup[2] if prev and prev.pickup else None
        entry = wchoice(rng, [e for e in vinyl if e["id"] != last])
    if entry:
        t.pickup = (*slot, entry["id"], entry["sha"], int(rng.integers(5)))


def design(index: int, seed: int, style: Style, mood: Mood, prev: Track | None = None,
           hist: dict | None = None, bpm: float | None = None, template: str | None = None) -> Track:
    """Draw a complete track. ``hist`` carries what recent tracks used (for the variety rules) and
    is updated in place; ``bpm`` is a tempo the listener holds: the breaks are cut for it, the track
    keeps a tempo of its own for the moment the hold is released."""
    hist = hist if hist is not None else {}
    rng = rng_for("track", int(seed), int(index))
    mk = mood.key

    # arrangement
    tpl = SB.TEMPLATES.get(template or "") or _pick_template(rng, mk, list(hist.get("templates", [])))
    # The written arrangement is drawn as it always was, and it is the one the variety rules remember. Most
    # tracks then play a form of their own in its place, walked from the rows of its letter on a stream of its
    # own; a track that was asked for by its arrangement keeps it, and so does one for which no walk came out.
    form = tpl
    if "form" in GENERATIVE and (template or "") not in SB.TEMPLATES and \
            float(rng_for("form.written", seed, index).random()) >= P_WRITTEN_FORM:
        form = FM.generate(tpl["id"][0], seed, index) or tpl
    em = SB.ENERGY_MODEL["moods"][mk]
    scale = 1.0 + 0.10 * math.sin(2.0 * math.pi * index / 5.0)
    roles = _section_roles(form["sections"])
    secs, at = [], 0
    for i, (name, bars, e, code, auto, meta) in enumerate(form["sections"]):
        ee = float(min(em["e_max"], max(em["e_min"], e * scale)))
        on = {st: _CODE.get(ch, 0.0) for st, ch in zip(CODE_STEMS, code)}
        chops = tuple(meta.get("chops", ()))
        # a half-time style plays that share of its drum sections in half time; the rest, and the last bars of
        # some half-time drops (parts._unit), double up for the lift
        if style.halftime >= 0.5 and chops and float(rng_for("ht", seed, index, i).random()) < style.halftime:
            chops = ("half-time",) + tuple(c for c in chops if c in ("intro-light", "switch"))
        secs.append(Sec(i, name, at, int(bars), ee, level_of(ee), meta["type"], on, dict(auto), chops,
                        tuple(meta.get("out", ())), roles[i][0], roles[i][1], str(meta.get("txt", ""))))
        at += int(bars)

    # tempo: the style's home tempo, nudged per track, never far from the previous track of the same
    # style; a track of another style starts inside its own range, at the end nearest the old tempo
    lo, hi = style.bpm_range
    tempo = style.default_bpm + mood.bpm_offset + float(rng.integers(-1, 2))
    tempo = min(hi, max(lo, tempo))
    if prev is not None:
        step = tempo - prev.bpm
        if prev.style.key == style.key:
            lim = float(SB.STREAM_RULES["tempo"]["step_max_bpm"])
            tempo = prev.bpm + max(-lim, min(lim, step))
        else:
            lim = float(SB.STREAM_RULES["tempo"]["beatless_jump_max_bpm"])
            tempo = min(hi, max(lo, prev.bpm + max(-lim, min(lim, step))))
    tempo = float(round(tempo))
    play = float(bpm) if bpm is not None else tempo          # the tempo the breaks are rendered for

    # flavour, mood of the harmony, key and progression
    fw = _FLAVOUR_BY_STYLE.get(style.key, H.FLAVOUR_WEIGHTS)
    flavour = wchoice(rng, list(fw), list(fw.values()))
    mw = dict(H.FLAVOURS[flavour]["moods"])
    for m in mw:
        if m in _DARK_MOODS:
            mw[m] *= 0.6 + 0.9 * style.minor
        else:
            mw[m] *= 1.4 - 0.7 * style.minor + 0.5 * style.brightness
    run = list(hist.get("hmoods", []))[-int(H.PROG_SAMPLING["same_mood_run_max"]):]
    if len(run) >= H.PROG_SAMPLING["same_mood_run_max"] and len(set(run)) == 1:
        mw.pop(run[0], None)
    hmood = wchoice(rng, list(mw), list(mw.values()))
    tonic, mode, prog, dist = _pick_key(rng, style, hmood, flavour, prev, hist)
    bc = [(pid, sh) for pid, sh in H.b_section_candidates(prog)]
    prog_b = None
    if bc:
        pid, sh = bc[int(rng.integers(len(bc)))]
        prog_b = (next(p for p in H.PROGRESSIONS if p["id"] == pid), int(sh))

    t = Track(index=index, seed=int(seed), style=style, mood=mood, tpl_id=form["id"], secs=secs, bars=at,
              cue_in=[(int(b) - 1, k) for b, k in form["cue_in"]], cue_out=[(int(b) - 1, k) for b, k in form["cue_out"]],
              bpm=tempo, tonic=tonic, mode=mode, flavour=flavour, hmood=hmood, prog=prog, prog_b=prog_b)

    r_open = float(rng_for("open", seed, index).random())
    if r_open < float(H.OPEN_PAD_RULES["third_less_track_p"]):
        t.open_pads = 2
    elif r_open < float(H.OPEN_PAD_RULES["third_less_track_p"]) + float(H.OPEN_PAD_RULES["intro_outro_colour_1_p"]):
        t.open_pads = 1
    t.drone = round(10.0 ** (float(rng_for("drone", seed, index).uniform(-4.0, 2.0)) / 20.0), 3)

    # history for the variety rules
    hist.setdefault("templates", []).append(tpl["id"])
    hist.setdefault("progs", []).append(prog["id"])
    hist.setdefault("hmoods", []).append(hmood)
    if prev is not None:
        hist["since_jump"] = 0 if dist >= H.KEY_RULES["jump_distance"] else int(hist.get("since_jump", 99)) + 1
        hist["same_key_run"] = int(hist.get("same_key_run", 1)) + 1 if (tonic, mode) == (prev.tonic, prev.mode) else 1
    for k in ("templates", "progs", "hmoods", "breaks"):
        if k in hist:
            del hist[k][:-12]

    # sounds
    pw = dict(_PAD_BY_FLAVOUR[flavour])
    for p in _PAD_BY_MOOD.get(hmood, ()):
        pw[p] = pw.get(p, 0.3) * 2.2
    if style.brightness < 0.42:
        pw["glass"] = pw.get("glass", 0.0) * 0.4
    t.pad = pick_patch(rng, "pads", list(pw), list(pw.values()), "warm")
    air = [p for p in ("choir", "halo", "glass") if p != t.pad]
    t.pad_air = pick_patch(rng, "pads", air, None, "") if float(rng.random()) < 0.3 + 0.5 * style.space else ""
    t.pad_macro = {"tone": round(0.35 + 0.4 * style.brightness + 0.1 * float(rng.random()), 2),
                   "motion": round(0.3 + 0.4 * float(rng.random()), 2),
                   "age": round(0.2 + 0.5 * (1.0 - style.brightness) * float(rng.random()), 2)}
    planing = bool(set(prog["dev"]) & {"planing_m9", "planing_maj7"})
    comp_w = {"rhodes": 0.6 + style.jazz, "dx_ep": 0.5 + 0.6 * style.brightness, "piano": 0.25 + 0.5 * style.jazz,
              "organ": 0.12, "stab": 1.4 if planing else (0.5 if mk == "rave" else 0.15)}
    t.comp = ("keys", pick_patch(rng, "keys", list(comp_w), list(comp_w.values()), "rhodes"))

    leads = [v for v in H.MOOD_RECIPES[hmood]["lead"] if v in VOICES]
    fl_leads = set(H.FLAVOURS[flavour]["lead"])
    lw = [(2.0 if v in fl_leads else 1.0) / (1.0 + 0.5 * i) for i, v in enumerate(leads)]
    t.hook_voice = wchoice(rng, leads, lw) or "bell"
    rest = [v for v in leads if v != t.hook_voice] or [t.hook_voice]
    t.answer_voice = t.hook_voice if float(rng.random()) < 0.55 else wchoice(rng, rest)
    t.arp_voice = wchoice(rng, ["bell", "pluck", "vibes"],
                          [1.0 + style.brightness, 1.0, 0.8 + style.jazz]) if t.hook_voice not in ("bell", "pluck") \
        else wchoice(rng, ["pluck", "vibes", "bell"], [1.0, 0.8, 0.4])

    def inst(voice):
        mod, patches = VOICES[voice]
        return (mod, pick_patch(rng, mod, patches, [1.0, 0.6, 0.4, 0.3][:len(patches)], patches[0]))

    t.hook_inst = inst(t.hook_voice)
    t.answer_inst = t.hook_inst if t.answer_voice == t.hook_voice else inst(t.answer_voice)
    t.arp_inst = inst(t.arp_voice)
    t.top_inst = inst("pad_top")
    beds = _BED_BY_MOOD.get(hmood, ("rain", "wind"))
    t.bed = wchoice(rng, list(beds), [1.0, 0.7, 0.5][:len(beds)])

    # melody: one hook and one answer per track
    rel = "chord" if bool(set(prog["dev"]) & {"planing_m9", "planing_maj7", "chromatic_mediant"}) else "key"
    hooks = _cells("hook", mode, hmood, rel, t.hook_voice) or _cells("hook", mode, hmood, "chord", t.hook_voice) \
        or _cells("hook", mode, hmood, "key", t.hook_voice)
    recent_hooks = list(hist.get("hooks", []))[-6:]
    fresh = [(w, c) for w, c in hooks if c["id"] not in recent_hooks] or hooks
    if fresh:
        t.hook = wchoice(rng, [c for _, c in fresh], [w for w, _ in fresh])
        hist.setdefault("hooks", []).append(t.hook["id"])
        del hist["hooks"][:-12]
        by_id = {c["id"]: c for c in H.MELODIC_CELLS}
        ans = [by_id[a] for a in H.answers_for(t.hook) if a in by_id]
        ans = [a for a in ans if "any" in a["modes"] or mode in a["modes"]] or ans
        if ans:
            t.answer = ans[0] if float(rng.random()) < 0.7 else ans[int(rng.integers(len(ans)))]
    fills = _cells("fill", mode, hmood, "key")
    if fills:
        t.fill = wchoice(rng, [c for _, c in fills], [w for w, _ in fills])
    tops = _cells("pad-top-line", mode, hmood, "key")
    if tops:
        t.topline = wchoice(rng, [c for _, c in tops], [w for w, _ in tops])
    arps = [(3.0 if hmood in a["mood"] else 1.0, a) for a in H.ARP_PATTERNS]
    lo = [(w, a) for w, a in arps if len(a["notes"]) / a["bars"] <= 5.0]
    hi = [(w, a) for w, a in arps if len(a["notes"]) / a["bars"] >= 6.0]
    t.arp_lo = wchoice(rng, [a for _, a in lo], [w for w, _ in lo]) if lo else None
    t.arp_hi = wchoice(rng, [a for _, a in hi], [w for w, _ in hi]) if hi else t.arp_lo
    comps = [(3.0 if hmood in k["mood"] else 1.0, k) for k in H.COMP_PATTERNS]
    t.comp_pat = wchoice(rng, [k for _, k in comps], [w for w, _ in comps])
    alt = [(w, k) for w, k in comps if k["id"] != t.comp_pat["id"]]
    t.comp_alt = wchoice(rng, [k for _, k in alt], [w for w, _ in alt]) if alt else t.comp_pat
    order = list(H.PHRASE_SCHEMES)
    sch = []
    while order:
        s = wchoice(rng, order, [x["w"] for x in order])
        sch.append(s["id"])
        order.remove(s)
    t.scheme = tuple(sch)
    t.feature = wchoice(rng, ["hook", "arp", "comp"],
                        [1.0, 0.7 + 0.5 * style.brightness + (0.4 if flavour == "ps1_y2k" else 0.0), 0.4 + style.jazz])
    t.wide_arp = 0.35 if float(rng.random()) < 0.5 else -0.35

    # bass: at most three patterns per track
    t.bass_light = _bass_pick(rng, 2, hmood, flavour, style) or _bass_pick(rng, 1, hmood, flavour, style)
    t.bass_main = _bass_pick(rng, 3, hmood, flavour, style) or t.bass_light
    avoid = (t.bass_main["id"],) if t.bass_main else ()
    t.bass_alt = _bass_pick(rng, 4 if mk == "rave" else 3, hmood, flavour, style, avoid) or t.bass_main
    for pat, lv in ((t.bass_light, 2), (t.bass_main, 3), (t.bass_alt, 4)):
        if pat is not None and pat["id"] not in t.bass_patch:
            t.bass_patch[pat["id"]] = _bass_patch(rng, pat, style, flavour, lv)
    if prev is not None:
        _bass_anew(t, prev, rng_for("bass_anew", seed, index), hmood, flavour, style, mk == "rave")
    if t.bass_main is not None and t.bass_alt is not None and "reese" not in t.bass_patch.values():
        # one bass sound per track unless the alternative is the mid-range layer
        t.bass_patch[t.bass_alt["id"]] = t.bass_patch[t.bass_main["id"]]
    # a deep track: the sub's octave starts at D1 (36.7 Hz) instead of E1 (41.2 Hz), so D and D sharp roots land
    # below 40 Hz as well (an upright bass has no such notes)
    if "upright" not in t.bass_patch.values() and \
            float(rng_for("deep", seed, index).random()) < _DEEP_SUB.get(style.key, 0.15):
        t.sub_low = 26

    # drums
    recent_breaks = list(hist.get("breaks", []))
    # the breaks of the tracks before, by track: one designed anew, after the one before it was dropped unheard,
    # takes that one's place
    drums = {i: v for i, v in hist.get("drums", {}).items() if index - _BREAK_MEMORY <= i < index}
    heard = {m for m, _top in drums.values()}
    tops = [top for _i, (_m, top) in sorted(drums.items())][-_TOP_GAP:]
    t.brk = _pick_break(rng, style, mood, play, recent_breaks, unheard=[n for n in _catalog() if n not in heard])
    t.brk_top = _pick_break(rng, style, mood, play, recent_breaks, top=True, avoid=[t.brk["name"], *tops])
    # the recorded kit: one coin per track, on a stream of its own, and the main and the top break share the kit.
    # With no pack shipped, or one with a damaged file, nothing is drawn and both requests are the ones they
    # always were, under the keys they always had
    p_kit = P_KIT.get(style.key, 0.0)
    if p_kit > 0.0:
        sha = _kit_digest(KIT_PACK)
        if sha and float(rng_for("kit", seed, index).random()) < p_kit:
            t.brk.update(kit=KIT_PACK, kit_sha=sha)
            if t.brk_top.get("name"):
                t.brk_top.update(kit=KIT_PACK, kit_sha=sha)
    hist.setdefault("breaks", []).append(t.brk["name"])
    drums[index] = (t.brk["name"], t.brk_top["name"])
    hist["drums"] = drums
    # the take: left alone, every break is take 0, one performance that comes back note for note each time the
    # break comes round. Here the main and the top break each draw one of TAKES on a stream of their own: never
    # the take that break last had in the same place, and not the one it last had in the other place either while
    # a third is left, among the tracks the variety rules still remember. A break that returns is played again,
    # not replayed. Kept by track, as the breaks are.
    if "takes" in GENERATIVE and TAKES > 1:
        played = {i: v for i, v in hist.get("takes", {}).items() if index - _BREAK_MEMORY <= i < index}
        r_take = rng_for("take", seed, index)
        for top, brk in enumerate((t.brk, t.brk_top)):
            if brk["name"]:
                last = {place: take for _i, v in sorted(played.items()) for place, (name, take) in enumerate(v)
                        if name == brk["name"]}
                takes = [k for k in range(TAKES) if k not in TAKES_OUT.get(brk["name"], ())]
                takes = [k for k in takes if k != last.get(top)] or takes
                takes = [k for k in takes if k not in last.values()] or takes
                brk["take"] = takes[int(r_take.integers(len(takes)))]
        played[index] = ((t.brk["name"], t.brk["take"]), (t.brk_top["name"], t.brk_top["take"]))
        hist["takes"] = played
    t.kick = _kick_for(rng, style, tonic)
    t.perc = _perc_palette(rng, style, mood, hmood)
    t.swing = float(51.0 + 3.0 * float(rng.random()))
    if prev is not None:
        d = float(SB.STREAM_RULES["variety"]["swing_step_max_pct"])
        t.swing = min(prev.swing + d, max(prev.swing - d, t.swing))

    a = _TITLE_A.get(hmood, _TITLE_A["dreamy"])
    b = _TITLE_B.get(hmood, _TITLE_B["dreamy"])
    # Labels stay distinct even after a mood exhausts its word pairs.
    recent = hist.setdefault("titles", [])
    words = set(" ".join(recent[-1:]).split())
    picks = [(a[int(rng.integers(len(a)))], b[int(rng.integers(len(b)))]) for _ in range(12)]
    new = [x for x in picks if f"{x[0]} {x[1]}" not in recent]
    t.title = "%s %s" % next((x for x in new if not set(x) & words), (new or picks)[0])
    if t.title in recent:
        t.title += f" {index + 1}"
    recent.append(t.title)
    _generate(t, prev, hist.setdefault("themes", []))
    return t
