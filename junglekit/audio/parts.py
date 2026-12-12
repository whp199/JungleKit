# SPDX-License-Identifier: AGPL-3.0-or-later
"""Part writers: what one track plays in one bar.

The composer hands every writer a ``Ctx`` (track, section, bar, tempo, the devices that are active
around the next section boundary) and gets sound events back. The writers interpret the two data
books - ``stylebook`` for drums, percussion and devices, ``harmony`` for chords, bass and melody -
and they are pure: the same context always gives the same bar, which is what lets the composer
plan a few bars ahead to warm the sound bank and then plan the bar again for real.

    write_drums   chopped break (4-bar units: home, home', variant, fill), layer kick, snare layer
    write_tops    16th hats / shaker, ride, crashes, rim through the echo, hand percussion, top break
    write_bass    2-bar bass tiles that restart on every chord (and run on under one chord per bar)
    write_pads    one sustained chord per chord of the progression (plus an airy upper layer)
    write_keys    hook / answer phrases, arpeggios, comping, slow top lines
    write_fx      atmosphere bed, risers, reverse cymbals, impacts, sub drops, small nature sounds
    track_buses   filter moves, mutes and send returns of the track's seven buses for this bar
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import harmony as H
from . import motif as M
from . import stylebook as SB
from . import tracks as T
from .bank import Bank, Spec, spec
from .core import SR, rng_for
from .render import Bus, Ev, Marks
from .tracks import Sec, Track, wchoice
from . import keys as _keys

EM = SB.ENERGY_MODEL

# linear levels of the layers (events carry the mix; faders and the desk only trim it)
G = {
    "break": 0.41, "top": 0.14, "kick": 0.50, "snare": 0.24, "hat": 0.12, "ride": 0.29, "crash": 0.21,
    "rim": 0.17, "hands": 0.13, "bass": 0.78, "pad": 0.50, "air": 0.20, "comp": 0.48, "arp": 0.28,
    # the impact lands with the kick and the break of a drop's downbeat: any hotter and the master's limiter takes
    # that beat down with it
    "hook": 0.58, "topline": 0.36, "bed": 0.24, "riser": 0.42, "revcym": 0.30, "impact": 0.44,
    "subdrop": 0.15, "shot": 0.30, "drone": 0.42, "floor": 0.56, "surface": 0.30,
}


def db(x: float) -> float:
    return 10.0 ** (x / 20.0)


def vel_of(digit: int) -> float:
    """Velocity for a pattern digit 1..9 (-2.5 dB per digit below 9; instruments fall 28 dB per decade)."""
    return 10.0 ** (SB.VELOCITY_DB[int(digit)] / 28.0)


def _q(x: float, step: float = 0.05) -> float:
    return round(round(x / step) * step, 4)


# ----------------------------------------------------------------------------- context

@dataclass(slots=True)
class Ctx:
    tr: Track
    deck: int
    local: int               # bar of the track, 0-based
    sec: Sec
    sb: int                  # bar inside the section
    bpm: float
    mood: str                # focus | cruise | rave: the mood this track was written in
    bank: Bank
    wait: bool = True        # False while planning ahead: never block on a sound that is not ready
    live: bool = False       # True while playing live: optional sounds are used only if they are ready
    entry: bool = False      # first bar in which the track is heard (sustained sounds start mid-way)
    devs: dict = field(default_factory=dict)     # device -> bars left to the boundary (1 = last bar)
    land: frozenset = frozenset()                # devices landing on this bar's downbeat
    cap: int | None = None   # pad colour limit while two tracks blend
    quiet: bool = False      # outgoing track after the swap: no boundary devices of its own
    fill: str = ""           # performer's request for this bar: "fill" | "drop" | "build"
    cut: bool = False        # the drum and low buses were muted up to this bar line, which ended all they held
    ev: list = field(default_factory=list)
    duck: list = field(default_factory=list)
    marks: Marks | None = None
    need: list = field(default_factory=list)     # sounds that were not ready (planning ahead)
    chaos: float = 0.0

    @property
    def spb(self) -> float:
        return 60.0 / self.bpm

    @property
    def bar_s(self) -> float:
        return 240.0 / self.bpm

    @property
    def step_s(self) -> float:
        return 15.0 / self.bpm

    @property
    def e(self) -> float:
        return self.sec.e

    def rng(self, *keys):
        return rng_for("part", self.tr.seed, self.tr.index, *keys)

    def get(self, sp: Spec):
        v = self.bank.get(sp, wait=self.wait)
        if v is None:
            self.need.append(sp)
        return v

    def opt(self, sp: Spec):
        """An optional sound: never waited for while the music is live (an offline render waits, so
        that it comes out the same every time)."""
        if self.bank.have(sp):
            return self.bank.get(sp, wait=False)
        if self.wait and (not self.live or self.bank.n_workers <= 0):
            return self.bank.get(sp)
        self.need.append(sp)
        return None

    def add(self, stem: str, beat: float, src, gain: float, **kw) -> Ev:
        e = Ev(stem, float(beat), src, float(gain), deck=self.deck, **kw)
        self.ev.append(e)
        return e


def _memo(tr: Track, key, make):
    m = tr._harm                     # the track's cache dict doubles as a memo for derived material
    v = m.get(key)
    if v is None:
        v = m[key] = make()
    return v


def _trim(stem: str, e: float) -> float:
    return db(SB.curve(EM["stem_trim_db"][stem], e))


# ----------------------------------------------------------------------------- sounds

# Loudness trim of the melodic patches (dB), so that a hook is as loud on a plucked string as on pan
# pipes: every patch is calibrated to the same peak, and short notes then carry much less than held
# ones.  Measured as the composer plays them (K-weighted, loudest 100 ms and 400 ms of each phrase).
_PATCH_DB = {
    "bell": 4.5, "crystal": -2.5, "kalimba": 3.0, "marimba": 3.5, "musicbox": -0.5, "pluck": 6.0, "vibes": -1.0,
    "flute": -2.0, "glide": -2.0, "harp": -0.5, "koto": 1.5, "pan": -1.5, "vox": -2.5,
    "dx_ep": -1.5, "piano": 1.0, "rhodes": 1.0, "stab": 9.0,
}


def _ptrim(inst: tuple) -> float:
    return db(_PATCH_DB.get(inst[1], 0.0))


# The dry peaks of the lead bus are held under this (dBFS, at the composer's level; render._PeakGuard).  Levelled by
# loudness as above, a sampled-chord stab or a bell over a comp hits 3-4 dB harder at its onsets than a held line
# does: -9 dBFS beside breaks at -7.5, and those onsets landed on the master's limiter, which took the whole mix down
# with them.  Held here, only such onsets come down (the lead's loudness by 0.1-0.5 dB, its sends ring on as they
# were); a lead that stays under it passes untouched.
_LEAD_PEAK_DB = -13.0


def break_spec(kw: dict) -> Spec:
    return spec("breakbeat:render", _persist=True, **kw)


def tempo_fit(info: BreakInfo, bpm: float) -> float:
    """Match the *rendered* speed. The drummer limits its own range at extreme tempos."""
    return bpm / info.bpm if info.bpm > 0 else 1.0


def ir_specs(tr: Track, bpm: float) -> dict:
    """Impulse responses of the track's sends (all cached on disk)."""
    d = 60.0 / max(60.0, float(round(bpm))) * 0.75           # dotted eighth
    sp = tr.style.space
    return {
        "room": spec("fx:reverb_ir", _persist=True, t60=0.55, predelay=0.004, bright=0.6, er_span=0.03,
                     er_level_db=0.0, build=0.01, seed=11),
        "plate": spec("fx:reverb_ir", _persist=True, t60=round(1.2 + 0.5 * sp, 1), predelay=0.0, bright=0.8,
                      er_count=0, build=0.004, seed=12),
        "hall": spec("fx:reverb_ir", _persist=True, t60=round(1.5 + 0.5 * sp, 1), predelay=0.02, bright=0.5, seed=13),
        "long": spec("fx:reverb_ir", _persist=True, t60=round(2.6 + 1.0 * sp, 1), predelay=0.03, bright=0.45, seed=14),
        "freeze": spec("fx:reverb_ir", _persist=True, t60=7.0, predelay=0.0, bright=0.4, lo_cut=300.0,
                       hi_cut=6000.0, seed=15),
        "echo": spec("fx:echo_ir", _persist=True, delay=round(d, 5), feedback=0.42, lo=320.0, hi=3800.0),
        "throw": spec("fx:echo_ir", _persist=True, delay=round(d, 5), feedback=0.62, lo=400.0, hi=4500.0),
        "wash": spec("fx:echo_ir", _persist=True, delay=round(d, 5), feedback=0.74, lo=400.0, hi=5000.0),
    }


@dataclass(slots=True)
class BreakInfo:
    roles: str
    starts: list
    pre: float               # seconds from a slice start to its hit
    kick: list
    snare: list
    hat: list
    swing: float
    bpm: float


_BRK: dict[str, BreakInfo] = {}


def break_info(sp: Spec, b: dict) -> BreakInfo:
    info = _BRK.get(sp.key)
    if info is not None:
        return info
    lab = [str(x) for x in list(b["label"])]
    kv = [float(x) for x in list(b["kick"])]
    sv = [float(x) for x in list(b["snare"])]
    hv = [float(x) for x in list(b["hat"])]
    roles = []
    for i in range(64):
        c = lab[i] if i < len(lab) else "-"
        if "K" in c:
            roles.append("K" if kv[i] >= 0.6 else "k")
        elif "S" in c:
            roles.append("S" if sv[i] >= 0.7 else "s")
        elif "T" in c:
            roles.append("s")
        elif "G" in c:
            roles.append("g")
        elif "O" in c or "C" in c:
            roles.append("O")
        elif "H" in c or "R" in c or "P" in c:
            roles.append("H")
        else:
            roles.append("-")
    starts = [int(x) for x in list(b["starts"])]
    bpm = float(b.get("bpm", 166.0))
    # the break reports its swing as the delay of an off-16th in seconds; the MPC figure is the
    # position of that 16th inside its 8th note
    sw = 50.0 + 50.0 * float(b.get("swing", 0.0) or 0.0) * bpm / 15.0
    info = BreakInfo("".join(roles), starts, float(b.get("pre", 96)) / SR, kv, sv, hv,
                     min(60.0, max(50.0, sw)), bpm)
    if len(_BRK) > 64:
        _BRK.clear()
    _BRK[sp.key] = info
    return info


# ----------------------------------------------------------------------------- drums: what to play

def _class_w(e: float, mood: str) -> dict:
    w = {}
    for row in EM["chop_class_weights"]:
        if row["e"][0] <= e < row["e"][1]:
            w = dict(row["w"])
    sc = EM["chop_class_mood_scale"][mood]
    return {k: v * sc.get(k, 1.0) for k, v in w.items()}


_TWO_STEP = ("b04", "b05", "b11", "b14", "s01", "s02", "s09")


def _half_bar(c: dict, pbar: int) -> bool:
    """Bar ``pbar`` of a chop has its full snare on beat 3 and none on beat 2: a half-time bar."""
    r = c.get("result", "")[16 * pbar:16 * pbar + 16]
    return r[8:9] == "S" and r[4:5] != "S"


def _on_skeleton(c: dict) -> bool:
    """Every bar of a chop plays its main kicks on 1 and the '&' of 3 and its full snares on 2 and 4, and nothing
    else of either: the two-step the song book's patterns were written against (``harmony.DRUM_REF``)."""
    r = c.get("result", "")
    for b in range(int(c["bars"])):
        bar = r[16 * b:16 * b + 16]
        if [i for i, x in enumerate(bar) if x == "K"] != H.DRUM_REF["kick"] or \
                [i for i, x in enumerate(bar) if x == "S"] != H.DRUM_REF["snare"]:
            return False
    return True


def _plays_to_beat4(c: dict) -> bool:
    """A one-bar fill that plays the break as it is up to beat 4: its last beat can follow any other bar."""
    return c["bars"] == 1 and all(d == s and p == 0 and not r and rt == 1
                                  for d, s, ln, p, r, g, rt in c["ev"] if d < 12)


def _two_step_variant(c: dict) -> bool:
    """A one-bar chop that keeps the two-step's kicks and snares and adds at most a kick pushing into beat 3."""
    r = c.get("result", "")[:16]
    k = {i for i, x in enumerate(r) if x == "K"}
    return c["bars"] == 1 and [i for i, x in enumerate(r) if x == "S"] == H.DRUM_REF["snare"] and \
        set(H.DRUM_REF["kick"]) <= k <= set(H.DRUM_REF["kick"]) | {6, 7}


_HALF = frozenset(c["id"] for c in SB.CHOP_PATTERNS if all(_half_bar(c, b) for b in range(int(c["bars"]))))
_SKELETON = frozenset(c["id"] for c in SB.CHOP_PATTERNS if _on_skeleton(c))
_TWO_STEP_VARIANTS = frozenset(c["id"] for c in SB.CHOP_PATTERNS if _two_step_variant(c))
_BEAT4 = frozenset(c["id"] for c in SB.CHOP_PATTERNS if "intro-light" not in c["tags"] and _plays_to_beat4(c))
# sections that play the full break on the two-step; a switch section is left to its own chops, which is what
# makes it a switch
_TWO_STEP_KINDS = ("drums", "groove", "drop", "peak", "outro")


def _halftime(tr: Track, sec: Sec) -> bool:
    """A half-time section of a half-time style (Halftime): it stays in half time, bar 3 and fills included."""
    return tr.style.halftime >= 0.5 and "half-time" in sec.chops


def _strict_two_step(tr: Track, sec: Sec) -> bool:
    """A full-break section of the most two-step style (Techstep): its bars keep the kick and snare on the
    skeleton (bar 3 may push a kick into beat 3), and the edits are left to the fills."""
    return tr.style.two_step >= 0.7 and sec.kind in _TWO_STEP_KINDS and not _halftime(tr, sec)


def _skeleton_cands(sec: Sec, mood: str, tr: Track, slots) -> list:
    """Two-step chops for a Techstep bar, whatever the section's chop tags say."""
    c = _candidates(sec, mood, tr, slots, extra=("basic", "shuffle"))
    return [(w, x) for w, x in c if x["id"] in _SKELETON]


def _half_fill(h: dict, hb: int, f: dict) -> dict:
    """A fill in half time: bar ``hb`` of the half-time chop ``h`` up to beat 4, then the last beat of the fill
    ``f`` (one that plays the plain break up to there), so the snare stays on beat 3."""
    o = 16 * hb
    head = [(d - o, s, min(ln, 12 - (d - o)), p, r, g, rt) for d, s, ln, p, r, g, rt in h["ev"] if o <= d < o + 12]
    tail = [e for e in f["ev"] if e[0] >= 12]
    tags = list(h["tags"]) + [t for t in f["tags"] if t not in h["tags"]]
    return {"id": f"{h['id']}.{hb}+{f['id']}", "bars": 1, "tags": tags, "slots": list(f["slots"]),
            "energy": f["energy"], "src_bars": 1, "ev": head + tail,
            "result": h["result"][o:o + 12] + f["result"][12:16], "desc": f"{h['id']} with the last beat of {f['id']}"}


def _pat_weight(c: dict, sec: Sec, cw: dict, mood: str, tr: Track, extra=()) -> float:
    tags = set(c["tags"]) & (set(sec.chops) | set(extra))
    if not tags:
        return 0.0
    sc = EM["chop_class_mood_scale"][mood]
    w = 0.0
    for t in tags:
        x = cw.get(t, 0.08)
        if sec.chops and t == sec.chops[0]:
            x *= 1.5
        w += x
    for t in c["tags"]:
        w *= sc.get(t, 1.0)
    if c["id"][:3] in _TWO_STEP:
        w *= 1.0 + 1.5 * tr.style.two_step
    if "rinse" in c["tags"]:
        w *= 0.5 + tr.style.amen
    return w


def _in_energy(c: dict, e: float, slack: float = 0.0) -> bool:
    return c["energy"][0] - slack <= e <= c["energy"][1] + slack


def _candidates(sec: Sec, mood: str, tr: Track, slots, extra=(), exclude=(), light_ok=None) -> list:
    cw = _class_w(sec.e, mood)
    light = {"intro-light", "half-time"} & set(sec.chops) if light_ok is None else light_ok
    for slack in (0.0, 0.12, 0.3, 2.0):
        out = []
        for c in SB.CHOP_PATTERNS:
            if c["id"] in exclude or not (set(c["slots"]) & set(slots)):
                continue
            if "any" in c["slots"] and not (set(c["slots"]) & (set(slots) - {"any"})) and not (set(c["tags"]) & light):
                continue
            if not _in_energy(c, sec.e, slack):
                continue
            w = _pat_weight(c, sec, cw, mood, tr, extra)
            if w > 0.0:
                out.append((w, c))
        if out:
            return out
    return []


def _home(tr: Track, sec: Sec, phrase: int, mood: str) -> dict | None:
    """Home groove of a 16-bar phrase of a section (changes only at 16-bar lines)."""
    phrase = min(phrase, 7)

    def make():
        prev = _home(tr, sec, phrase - 1, mood) if phrase > 0 else None
        rng = rng_for("home", tr.seed, tr.index, sec.index, phrase)
        p_new = {"focus": 0.3, "cruise": 0.5, "rave": 0.65}[mood]
        if prev is not None and float(rng.random()) >= p_new:
            return prev
        slots = ["body", "pair"]
        if {"intro-light", "half-time"} & set(sec.chops):
            slots.append("any")
        cands = _candidates(sec, mood, tr, slots)
        if _strict_two_step(tr, sec):
            # the home of a Techstep groove is the two-step itself, whatever the section's tags lean to
            cands = [(w, c) for w, c in cands if c["id"] in _SKELETON] or _skeleton_cands(sec, mood, tr, slots) or cands
        elif _halftime(tr, sec):
            # a half-time home stays in half time in every bar (the gear change h06 is a visit, not a home)
            cands = [(w, c) for w, c in cands if c["id"] in _HALF] or cands
        # rinse patterns are short visits (see _unit), never the home of a whole phrase
        calm = [(w, c) for w, c in cands if "rinse" not in c["tags"]] or cands
        if prev is not None:
            calm = [(w, c) for w, c in calm if c["id"] != prev["id"]] or calm
        if not calm:
            return SB.CHOPS["b01_straight8"]
        return wchoice(rng, [c for _, c in calm], [w for w, _ in calm])

    return _memo(tr, ("home", sec.index, phrase, mood), make)


_FALLING = ("f04_snare_rush_down", "f06_dropout_beat4", "f08_reverse_snare_into_one", "f09_reverse_half_bar",
            "f13_soft_hat_fill")
_SOFT = ("f13_soft_hat_fill", "f06_dropout_beat4", "r07_hat_32_tick")


def _fill_slot(sec: Sec, bar_no: int) -> str:
    """Fill slot for the 1-based bar number of a section (the last bar is the strongest)."""
    if bar_no == sec.bars:
        return "end16" if sec.bars % 16 == 0 else ("end8" if sec.bars % 8 == 0 else "end4")
    return SB.PHRASE_RULES["fill_slot_by_bar"].get(((bar_no - 1) % 32) + 1, "end4")


def _groove(tr: Track, sec: Sec, source: dict, cycle: int) -> dict:
    """Turn the kick and snare skeleton into a new performance for this track.

    A Euclidean pulse spaces the softer hits around the backbeat. Rotate it
    until most pulses fall between the anchors. Reuse its phase across the
    track, then change the ghost strokes and dynamics every sixteen bars.
    """
    rng = rng_for("pulse", tr.seed, tr.index, tr.style.key, tr.mood.key)
    density = int(rng.integers(5, 8)) + tr.mood.index
    phase = int(rng.integers(16))
    feel = rng_for("touch", tr.seed, tr.index, sec.index, cycle, source["id"])
    result, events = [], []
    for b in range(source["bars"]):
        roles = source["result"][16*b:16*b+16]
        anchors = {s: role for s, role in enumerate(roles) if role in "KS"}
        if not anchors:
            return source
        pulses = [(phase + i * 16 // density) % 16 for i in range(density)]
        shift = min(range(16), key=lambda k: sum((i + k) % 16 in anchors for i in pulses))
        hits = dict(anchors)
        for i in pulses:
            s = (i + shift) % 16
            if s not in anchors:
                # Offbeat ghosts lead into a snare. Hats carry the remaining accents.
                ghost = .72 if anchors.get(s + 1) == "S" else (.36 if s % 2 else .12)
                hits[s] = "g" if feel.random() < ghost else "H"
        positions = sorted(hits)
        for s, end in zip(positions, positions[1:] + [16]):
            role = hits[s]
            strong = role in "KS"
            length = 2 if strong and end > s + 1 else 1
            choices = [j for j, r in enumerate(SB.SRC_ROLES) if r == role
                       and (length == 1 or SB.SRC_ROLES[j+1:j+2] == "-")]
            src = wchoice(feel, choices)
            gain = 1. if strong else round(float(feel.uniform(.72, .98)), 2)
            pitch = 0 if strong else int(feel.integers(-1, 2))
            events.append((16*b + s, src, length, pitch, 0, gain, 1))
        result.extend(hits.get(i, "-") for i in range(16))
    return dict(source, ev=events, result="".join(result), groove=(sec.index, cycle))


def _unit(tr: Track, sec: Sec, u: int, mood: str) -> list:
    """The four bars of unit ``u`` of a section -> [(pattern, bar of pattern, edit weight, swap seed)]."""

    def make():
        rng = rng_for("unit", tr.seed, tr.index, sec.index, u)
        home = _home(tr, sec, (u * 4) // 16, mood)
        if home is None:
            return [None] * 4
        nxt = tr.next_sec(sec)
        last_unit = (u + 1) * 4 >= sec.bars
        mi = {"focus": 0, "cruise": 1, "rave": 2}[mood]
        half = _halftime(tr, sec)
        strict = _strict_two_step(tr, sec)
        # bars 5-8 of an 8-bar unit may move one class up or down; a half-time section moves to another half-time
        # figure, except that the last bars of a drop may double up into full time, and a Techstep groove moves
        # to another two-step
        h = home
        rinse_bars = 0
        move = u % 2 == 1 and float(rng.random()) < (0.3, 0.5, 0.6)[mi]
        if move and half and not (last_unit and sec.kind in ("drop", "peak")):
            c = [(w, x) for w, x in _candidates(sec, mood, tr, ["body", "pair", "any"])
                 if "half-time" in x["tags"] and x["id"] != home["id"]]
            if c:
                h = wchoice(rng, [x for _, x in c], [w for w, _ in c])
        elif move and strict and home["id"] in _SKELETON:
            c = [(w, x) for w, x in _skeleton_cands(sec, mood, tr, ["body", "pair"]) if x["id"] != home["id"]]
            if c:
                h = wchoice(rng, [x for _, x in c], [w for w, _ in c])
        elif move:
            alt_tags = []
            cw = _class_w(sec.e, mood)
            for t in ("basic", "shuffle", "rinse"):
                if t not in home["tags"] and cw.get(t, 0.0) > 0.0:
                    alt_tags.append(t)
            if alt_tags:
                t = alt_tags[int(rng.integers(len(alt_tags)))]
                c = [(w, x) for w, x in _candidates(sec, mood, tr, ["body", "pair"], extra=(t,))
                     if t in x["tags"] and x["id"] != home["id"]]
                if c:
                    h = wchoice(rng, [x for _, x in c], [w for w, _ in c])
                    if "rinse" in h["tags"]:
                        rinse_bars = int(SB.PHRASE_RULES["rinse_run_max_bars"][mood])
                        if rinse_bars <= 0:
                            h = home
        two = h["bars"] == 2
        bars = [(h, 0, 0.0, None), (h, 1 if two else 0, 0.0, None), (h, 0, 0.0, None), (h, 1 if two else 0, 0.0, None)]
        if h is not home:
            for i in range(4):
                keep = rinse_bars == 0 or i < rinse_bars
                bars[i] = (bars[i][0] if keep else home, bars[i][1] if keep else (i % 2 if home["bars"] == 2 else 0),
                           0.7 if ("rinse" in h["tags"] and keep) else 0.25, None)
        # H': one same-role slice swapped
        if not two and float(rng.random()) < (0.5, 0.7, 0.8)[mi]:
            bars[1] = (bars[1][0], bars[1][1], max(bars[1][2], 0.2), int(rng.integers(1 << 16)))
        # B: bar-3 variant (in half time another half-time figure, in a Techstep groove another two-step)
        did_b = False
        if float(rng.random()) < SB.PHRASE_RULES["p_bar3"][mood]:
            edit = 0.6
            if half and h["id"] in _HALF:
                c = [(w, x) for w, x in _candidates(sec, mood, tr, ["body", "any"])
                     if x["id"] in _HALF and x["bars"] == 1 and x["id"] != h["id"]]
            elif strict and h["id"] in _SKELETON:
                c = [(w, x) for w, x in _candidates(sec, mood, tr, ["body"], extra=("basic", "shuffle"))
                     if x["id"] in _TWO_STEP_VARIANTS and x["id"] != h["id"]]
            else:
                extra = () if mood == "focus" else ("switch",)
                c = _candidates(sec, mood, tr, ["bar3", "body_late"], extra=extra, light_ok=set())
                c = [(w, x) for w, x in c if x["bars"] == 1]
            if c:
                b3 = wchoice(rng, [x for _, x in c], [w for w, _ in c])
                bars[2] = (b3, 0, 0.25 if strict and b3["id"] in _SKELETON else edit, None)
                did_b = True
        # F: fill, by position in the phrase
        bar_no = u * 4 + 4
        slot = _fill_slot(sec, bar_no)
        falling = nxt is not None and last_unit and (nxt.kind == "ambient" or nxt.e <= sec.e - 0.15)
        forced = last_unit and ("fill" in sec.out or "soft_fill" in sec.out)
        p = EM["fill_prob"][mood][slot] * SB.curve(EM["fill_prob"]["energy_scale"], sec.e)
        if last_unit and not forced and nxt is not None and nxt.kind == "ambient":
            p = 0.0
        # a fill over a half-time bar keeps the bar up to beat 4 and plays only the fill's last beat
        half_fill = half and _half_bar(bars[3][0], bars[3][1])
        if last_unit and "snare_build" in sec.out:
            f14 = SB.CHOPS["f14_snare_build_two_bar"]
            if not half_fill:
                bars[2] = (f14, 0, 0.5, None)
            bars[3] = (f14, 1, 1.0, None)
        elif forced or float(rng.random()) < p:
            if last_unit and "soft_fill" in sec.out and "fill" not in sec.out:
                c = [(1.0, SB.CHOPS[i]) for i in _SOFT]
            else:
                c = _candidates(sec, mood, tr, [slot], extra=("fill", "roll", "stutter", "switch"),
                                exclude=("f14_snare_build_two_bar",), light_ok=set())
                c = [(w, x) for w, x in c if x["bars"] == 1 and ("intro-light" not in x["tags"] or "intro-light" in sec.chops)]
                if falling:
                    c = [(w, x) for w, x in c if x["id"] in _FALLING] or [(1.0, SB.CHOPS[i]) for i in _FALLING[:2]]
            if half_fill:
                beat4 = [(w, x) for w, x in c if x["id"] in _BEAT4]
                if beat4:
                    f = wchoice(rng, [x for _, x in beat4], [w for w, _ in beat4])
                    bars[3] = (_half_fill(bars[3][0], bars[3][1], f), 0, 1.0, None)
                    if did_b and int(SB.PHRASE_RULES["max_consecutive_edit_bars"][mood]) < 2:
                        bars[2] = (h, 0, 0.0, None)
                    return bars
                # no fill of the kind fits: a whole-bar (or two-bar) fill is better than none where one is due
            pair = None
            if slot in ("end8", "end16") and not falling and float(rng.random()) < (0.1, 0.22, 0.3)[mi]:
                pc = _candidates(sec, mood, tr, ["end_pair8" if slot == "end8" else "end_pair16"],
                                 extra=("switch", "fill"), exclude=("f14_snare_build_two_bar",), light_ok=set())
                pc = [(w, x) for w, x in pc if x["bars"] == 2 and ("intro-light" not in x["tags"] or "intro-light" in sec.chops)]
                if pc:
                    pair = wchoice(rng, [x for _, x in pc], [w for w, _ in pc])
            if pair is not None:
                bars[2] = (pair, 0, 0.6, None)
                bars[3] = (pair, 1, 1.0, None)
            elif c:
                bars[3] = (wchoice(rng, [x for _, x in c], [w for w, _ in c]), 0, 1.0, None)
                if did_b and int(SB.PHRASE_RULES["max_consecutive_edit_bars"][mood]) < 2:
                    bars[2] = (h, 0, 0.0, None)          # focus: one edited bar at a time
        if "groove" in T.GENERATIVE and sec.role in M.MAIN:
            for i, (pat, off, edit, swap) in enumerate(bars):
                if edit <= .25 and not pat.get("fx") and not any(e[4] or e[6] > 1 for e in pat["ev"]):
                    key = ("groove", sec.index, u // 4, pat["id"])
                    pattern = _memo(tr, key, lambda: _groove(tr, sec, pat, u // 4))
                    bars[i] = (pattern, off, edit, swap)
        return bars

    return _memo(tr, ("unit", sec.index, u, mood), make)


def _swap_one(ev: list, seed: int) -> list:
    """Home': exactly one slice swapped for another of the same role family (never the downbeat)."""
    rng = rng_for("swap", seed)
    idx = [i for i, e in enumerate(ev) if e[0] % 16 != 0 and e[2] <= 2 and not e[4]]
    if not idx:
        return ev
    i = idx[int(rng.integers(len(idx)))]
    st, src, ln, pitch, rev, gain, rt = ev[i]
    fam = SB.ROLE_FAMILY[SB.SRC_ROLES[src % 32]]
    alts = [s for s in range(0, 32 - ln + 1) if s != src and s % 2 == src % 2
            and SB.ROLE_FAMILY[SB.SRC_ROLES[s]] == fam]
    if fam == "h":
        alts += [s for s in range(0, 32 - ln + 1) if s % 2 == src % 2 and SB.SRC_ROLES[s] == "g"]
    if not alts:
        return ev
    out = list(ev)
    out[i] = (st, alts[int(rng.integers(len(alts)))], ln, pitch, rev, gain, rt)
    return out


def _bar_set(tr: Track, sec: Sec, sb: int, mood: str) -> int:
    """0 = the break's first two bars, 32 = its second two (switched at 16-bar lines)."""
    if sec.kind == "switch":
        return 32
    ph = min(sb // 16, 7)
    if ph == 0:
        return 0
    p = {"focus": 0.25, "cruise": 0.5, "rave": 0.7}[mood]
    return 32 if float(rng_for("barset", tr.seed, tr.index, sec.index, ph).random()) < p else 0


def chop_bar(ctx: Ctx):
    """(pattern, bar of the pattern, edit weight, swap seed) for this bar, with the performer's
    and the section's devices applied."""
    tr, sec = ctx.tr, ctx.sec
    u, k = ctx.sb // 4, ctx.sb % 4
    pat, pbar, edit, swap = _unit(tr, sec, u, ctx.mood)[k] or (None, 0, 0.0, None)
    if pat is None:
        return None
    if ctx.fill in ("fill", "drop", "build"):
        rng = ctx.rng("userfill", ctx.local)
        if ctx.fill == "fill":
            c = _candidates(sec, ctx.mood if ctx.mood != "focus" else "cruise", tr, ["end8", "end16"],
                            extra=("fill", "roll", "stutter", "switch"), exclude=("f14_snare_build_two_bar",),
                            light_ok=set())
            c = [(w, x) for w, x in c if x["bars"] == 1]
            half = _halftime(tr, sec) and _half_bar(pat, pbar)
            if half:
                c = [(w, x) for w, x in c if x["id"] in _BEAT4]
            if c:
                f = wchoice(rng, [x for _, x in c], [w for w, _ in c])
                pat, pbar, edit, swap = (_half_fill(pat, pbar, f) if half else f), 0, 1.0, None
        else:
            pat, pbar, edit, swap = SB.CHOPS["f14_snare_build_two_bar"], 1, 1.0, None
    return pat, pbar, edit, swap


# ----------------------------------------------------------------------------- drums: events

def _mark_hit(m: Marks | None, role: str, beat: float, vel: float) -> None:
    if m is None or beat >= 4.0:
        return
    if role == "K":
        m.kicks.append((beat, min(1.0, 0.6 + 0.4 * vel)))
    elif role == "k":
        m.kicks.append((beat, 0.45))
    elif role == "S":
        m.snares.append((beat, min(1.0, 0.6 + 0.4 * vel)))
    elif role == "s":
        m.snares.append((beat, 0.55))
    elif role == "g":
        m.hats.append((beat, 0.3))
    elif role in "HO":
        m.hats.append((beat, 0.6 if role == "H" else 0.8))


def write_drums(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    on = sec.on["breaks"]
    if on <= 0.0 or not sec.chops:
        return
    bsp = break_spec(tr.brk)
    b = ctx.get(bsp)
    if b is None:
        return
    info = break_info(bsp, b)
    cb = chop_bar(ctx)
    if cb is None:
        return
    pat, pbar, edit, swap = cb
    ctx.chaos = max(ctx.chaos, edit)
    base = _bar_set(tr, sec, ctx.sb, ctx.mood)
    roles = info.roles[base:base + 32]
    ev_all = list(pat["ev"])
    if swap is not None:
        ev_all = _swap_one(ev_all, swap)
    mapped = _memo(tr, ("map", pat["id"], pat.get("groove"), bsp.key, base, swap),
                   lambda: SB.retarget(ev_all, roles, taken={}))
    step_s = ctx.step_s
    e = sec.e
    mi = {"focus": 0, "cruise": 1, "rave": 2}[ctx.mood]
    sec_pitch = 0
    if sec.role == "main_b" and float(rng_for("retune", tr.seed, tr.index, sec.index).random()) < (0.2, 0.4, 0.6)[mi]:
        sec_pitch = 1
    level = G["break"] * (1.0 if on >= 1.0 else 0.8) * _trim("breaks", e)
    send = db(SB.curve(EM["reverb"]["drum_send_db"], e)) * (0.5 + 0.8 * tr.style.space)
    swing = (0.5 * (tr.swing + info.swing) - 50.0) / 100.0 * 2.0 * step_s
    breathe = (0.8, 0.9, 1.0, 0.9)[(ctx.sb // 4) % 4]
    ghost_p = (0.25, 0.18, 0.10)[mi]
    rng = ctx.rng("drums", ctx.local)
    kick_on = sec.on["kick"]
    # a section that holds the layer kick back ("h") takes 2 dB off it, as "h" does to the break: the bass under it
    # plays on at full, and 6 dB down the layer would sit 12-16 dB under the bass in 30-90 Hz, where it is the weight
    kick_lv = G["kick"] * (1.0 if kick_on >= 1.0 else db(-2.0)) * _trim("kick", e)
    snare_on = e >= 0.5 and on >= 1.0
    backbeat = (8,) if _half_bar(pat, pbar) else (4, 12)     # where this bar's full snare lands: beat 3 in half time
    build = ctx.devs.get("snare_build", 0)
    tape = ctx.devs.get("tape_stop", 0) == 1
    stretch = {(f["step"], f["src"]): f for f in pat.get("fx", ()) if f.get("type") == "timestretch"}
    last_kick = -9
    m = ctx.marks
    fit = tempo_fit(info, ctx.bpm)
    hat_slot = next((i for i in range(32) if roles[i] == "H"), None)
    # a Techstep two-step plays the skeleton's kicks and snares and no others: a slice that would bring one of the
    # break's other main kicks or full snares in its tail stops just before it
    tight = _strict_two_step(tr, sec) and pat["id"] in _SKELETON
    for (st, t, ln, pitch, rev, gain, rt), (_s0, src0, *_r) in zip(mapped, ev_all):
        if not (pbar * 16 <= st < pbar * 16 + 16):
            continue
        step = st - pbar * 16
        if tape and step >= 12:
            continue
        role0 = roles[t]
        if role0 == "g" and ln == 1 and hat_slot is not None and float(rng.random()) < ghost_p:
            t, role0 = hat_slot, "H"                       # ghost drop-out: the plain hat instead
        if tight and not rev and int(rt) <= 1:
            ln = next((j for j in range(1, min(ln, len(roles) - t))
                       if (roles[t + j] == "K" and step + j not in H.DRUM_REF["kick"])
                       or (roles[t + j] == "S" and step + j not in H.DRUM_REF["snare"])), ln)
        slot = base + t
        rate = 2.0 ** ((pitch + sec_pitch) / 12.0)
        src_s = (info.starts[min(64, slot + ln)] - info.starts[slot]) / SR
        g = level * gain * (breathe if role0 in "gs" and ln == 1 else 1.0)
        fx = stretch.get((st, src0))
        if fx is not None:
            n_src = max(1, int(round(fx["len"] / max(1.0, fx["factor"]))))
            seg = (info.starts[min(64, slot + n_src)] - info.starts[slot]) / SR
            sp = spec("post:stretch", src="breakbeat:render", args=tr.brk, persist=True, factor=float(fx["factor"]),
                      cycle=round(fx.get("grain_ms", 18.0) / 1000.0, 4), offset=round(info.starts[slot] / SR, 5),
                      dur=round(seg, 5))
            ctx.add("breaks", step / 4.0, sp, g, dur=ln * step_s, choke=1, space=send, fade_out=0.004)
            _mark_hit(m, role0, step / 4.0, 1.0)
            if m is not None:
                m.slices.append((step / 4.0, t % 16, 0.5, False))
            continue
        n_rt = max(1, int(rt))
        sub = ln * step_s / n_rt
        dur = min(sub, src_s / (rate * fit))
        for r in range(n_rt):
            beat = (step + r * ln / n_rt) / 4.0
            odd = (n_rt == 1 and step % 2 == 1 and not rev)
            ctx.add("breaks", beat, bsp, g, offset=info.starts[slot] / SR, dur=dur, speed=rate * fit, reverse=bool(rev),
                    choke=1, space=send, nudge=swing if odd else 0.0, fade_out=0.004,
                    fade_in=0.008 if rev else 0.0)
            if m is not None:
                m.slices.append((beat, t % 16, rate, bool(rev)))
                if rev:
                    m.hats.append((beat, 0.5))
                else:
                    covered = roles[t:t + ln] if n_rt == 1 else roles[t]
                    for j, role in enumerate(covered):
                        if role == "-" or j / rate >= ln / n_rt:
                            continue
                        vv = info.kick[slot + j] if role in "Kk" else (info.snare[slot + j] if role in "Ss" else 0.6)
                        _mark_hit(m, role, beat + j / 4.0 / rate, vv)
            # layers under the main hits
            if r == 0 and not rev:
                nud = info.pre + (swing if odd else 0.0)
                if role0 == "K" and kick_on > 0.0 and gain >= 0.85 and step - last_kick >= 2 and abs(pitch) <= 2:
                    kw = {k: v for k, v in tr.kick.items() if k != "sheet"}
                    kw["vel"] = _q(min(1.0, 0.78 + 0.22 * info.kick[slot]), 0.1)
                    ctx.add("kick", beat, spec("machines:kick", **kw), kick_lv, nudge=nud)
                    ctx.duck.append((beat, 1.0))
                    last_kick = step
                elif role0 == "S" and (build or (snare_on and step in backbeat)):
                    lv = G["snare"] * _trim("breaks", e)
                    if build:
                        lo, hi = SB.TRANSITIONS["snare_build"]["auto"]["snare_layer_db"][f"-{build}"]
                        lv = G["snare"] * db(lo + (hi - lo) * step / 16.0 + 8.0)
                    throw = (ctx.sb % 4 == 3 and step == backbeat[-1] and float(rng.random()) < (0.4, 0.4, 0.3)[mi])
                    ctx.add("breaks", beat, _snare_layer(tr, 0.9, 2 * ctx.local + step // 8), lv, nudge=nud,
                            space=min(0.9, send * (4.5 if throw else 2.0)))
    if tape:
        slot = base + next((t for (st, t, *_x) in mapped if st - pbar * 16 == 12), 12)
        sp = spec("post:tapestop", src="breakbeat:render", args=tr.brk, persist=True, hold=0.0,
                  fall=round(ctx.spb * 0.94, 4), semis=-24.0, lp_end=900.0, offset=round(info.starts[slot] / SR, 5))
        ctx.add("breaks", 3.0, sp, level, dur=ctx.spb * 0.97, choke=1, fade_out=0.01)
        if m is not None:
            m.fx.append((3.0, 0.9))


def _snare_layer(tr: Track, vel: float, n: int = 0) -> Spec:
    """The hit a track lays under the snares of its break. ``n`` counts the backbeats: a sampled clap is another
    recording from one to the next."""
    kind = tr.perc.get("snare", "sd909")
    if kind == "sd808":
        return spec("machines:hit", machine="808", voice="sd", vel=_q(vel, 0.1), tone=0.6, snappy=0.6)
    if kind == "clap808":
        if tr.perc_pack.get("clap"):
            return _sampled(tr.perc_pack["clap"], "hit", _q(vel, 0.1), n)
        return spec("machines:hit", machine="808", voice="cp", vel=_q(vel, 0.1))
    if kind == "rim":
        return spec("machines:hit", machine="808", voice="rs", vel=_q(vel, 0.1))
    return spec("machines:hit", machine="909", voice="sd", vel=_q(vel, 0.1), tone=0.55, snappy=0.5, tune=0.0)


# ----------------------------------------------------------------------------- tops and percussion

_GARNISH = {g["id"]: g for g in SB.GARNISH}
_RIDE_WASH = "5.4.5.4.5.4.5.4."      # soft ride eighths, no bell: more wash than stick
_RIDE_CUT = 0.25                     # s a ride stroke sounds under the bass: its stick and ping, then away
_RIDE_SPAN = 0.6                     # ... and at most this share of the time to the next stroke of its figure


_MARACAS_VEL = 0.8       # a maracas stroke is two to three times as long as the shaker's: 3 dB down, the lane is as loud


def _sampled(entries: list, art: str, v: float, n: int) -> Spec:
    """One recording of a pack (``Track.perc_pack``) for a hit: of the articulation ``art`` where the pack has
    it, of the velocity layer nearest ``v``, and the ``n``-th of that layer's round robin."""
    pool = [e for e in entries if e.get("art") == art] or entries
    layer = min({e["vel"] for e in pool}, key=lambda x: abs(x - v))
    pool = [e for e in pool if e["vel"] == layer]
    e = pool[n % len(pool)]
    return spec("sampler:hit", id=e["id"], sha=e["sha"], vel=v)


def _perc_spec(tr: Track, inst: str, digit: int, k: int = 0, hi: bool = True, take: int = 0) -> Spec | None:
    """One percussion hit. ``k`` = sixteenth in the bar (which hand, which way the shaker moves), ``take`` = a
    counter that changes from bar to bar, so that no line is the same few recordings over and over. A track
    with a sample pack (``Track.perc_pack``) plays its recordings for the pieces the pack has; every other
    piece, and every piece of a track without one, is the modelled one."""
    v = _q(vel_of(digit), 0.04)
    kit = tr.perc.get("kit", "funk")
    var = 2 * ((k + take) % 3)                    # three takes of the right hand
    seed = take % 2
    if inst == "maracas":
        # the off-beat shaker of a track with sampled maracas (write_tops), forward and back in turn
        if tr.perc_pack.get("maracas"):
            return _sampled(tr.perc_pack["maracas"], "back" if (k // 4) % 2 else "fwd", _q(_MARACAS_VEL * v, 0.04),
                            take + k // 4)
        inst = "shaker"
    if inst == "shaker":
        # forward on the eighths, back on the sixteenths between them
        if tr.perc_pack.get("shaker"):
            return _sampled(tr.perc_pack["shaker"], "back" if k % 2 else "fwd", v, take + k // 2)
        return spec("cymbals:hit", kit=kit, piece="shaker", vel=v, var=k % 2, seed=(take + k // 2) % 4)
    if inst in ("tamb", "tambourine"):
        # accents are struck, the notes between them shaken down and up
        if tr.perc_pack.get("tambourine"):
            # (the patterns in use have no accent above 6: of a sampled tambourine the backbeats are struck)
            struck = digit >= 7 or (digit >= 6 and k % 8 == 4)
            return _sampled(tr.perc_pack["tambourine"], "hit" if struck else "shake", v, take + k // 2)
        return spec("cymbals:hit", kit=kit, piece="tambourine", vel=v, var=0 if digit >= 7 else 1 + k % 2,
                    seed=(take + k // 2) % 3)
    if inst == "hat909":
        return spec("machines:hit", machine="909", voice="ch", vel=v, decay=0.2)
    if inst == "hat808":
        return spec("machines:hit", machine="808", voice="ch", vel=v)
    if inst == "open_hat909":
        return spec("machines:hit", machine="909", voice="oh", vel=v, decay=0.4)
    if inst == "ride":
        # bow strokes only: the bell rings at one pitch whatever the key, and eighths of it add up to a drone
        return spec("cymbals:hit", kit=kit, piece="ride", vel=v, var=var, seed=seed)
    if inst == "ride909":
        return spec("machines:hit", machine="909", voice="rd", vel=v, decay=0.45)
    if inst == "rim808":
        return spec("machines:hit", machine="808", voice="rs", vel=v)
    if inst == "clave808":
        return spec("machines:hit", machine="808", voice="cl", vel=v)
    if inst == "sidestick":
        return spec("kit:hit", kit=kit, piece="sidestick", vel=v, var=var, seed=seed)
    if inst == "conga":
        # hands alternate; the loud notes are slaps (kit: var % 3 == 2), the others open tones
        cv = (2, 5)[k % 2] if digit >= 8 else (0, 1, 4, 3)[(k + 2 * (take % 2)) % 4]
        return spec("kit:hit", kit=kit, piece="conga_hi" if hi else "conga_lo", vel=v, var=cv, seed=seed)
    if inst == "conga808":
        return spec("machines:hit", machine="808", voice="hc" if hi else "lc", vel=v)
    if inst == "bongo":
        return spec("kit:hit", kit=kit, piece="conga_hi", vel=v, var=(0, 1, 4, 3)[(k + take) % 4], seed=seed,
                    tune=7.0 if hi else 3.0, damp=0.6)
    if inst == "clap808":
        if tr.perc_pack.get("clap"):
            return _sampled(tr.perc_pack["clap"], "hit", v, take + k // 2)
        return spec("machines:hit", machine="808", voice="cp", vel=v)
    if inst == "fingersnap":
        return spec("machines:hit", machine="808", voice="rs", vel=v, tune=-3.0)
    if inst == "crash":
        return spec("cymbals:hit", kit=kit, piece="crash", vel=v, var=2 * (take % 4), seed=(take // 4) % 2)
    if inst == "crash909":
        return spec("machines:hit", machine="909", voice="cr", vel=v)
    return None


def _release(ring: float) -> dict:
    """Event arguments that let a sound go after ``ring`` seconds, the last 60 % of them a fade, as a sampler's
    release does (0: it sounds to its end)."""
    return {"dur": ring, "fade_out": 0.6 * ring} if ring > 0.0 else {}


def _pattern(ctx: Ctx, inst: str, pat: str, bar: int, gain: float, pan: float, *, human: bool, swing: float = 0.0,
             space: float = 0.0, echo: float = 0.0, hi: bool = True, keep=None, tag: str = "",
             ring: float = 0.0) -> int:
    """Lay one bar of a digit pattern ('.' = rest) on the tops bus; returns the number of hits.  ``ring``: seconds
    each hit sounds before it is let go (see ``_release``), and never more than _RIDE_SPAN of the time to the next
    hit of the pattern: a hit struck again before ``ring`` is up would sound right up to the next one, and a figure
    of eighths would fill the top end between the hits as if nothing let it go."""
    n = len(pat)
    off = (bar * 16) % n if n > 16 else 0
    rng = ctx.rng("perc", tag or inst, ctx.local, hi)
    count = 0
    plays = [pat[(off + s) % n] != "." and (keep is None or keep(s % 16)) for s in range(32)]
    for s in range(16):
        ch = pat[(off + s) % n]
        if ch == "." or (keep is not None and not keep(s)):
            continue
        if ring > 0.0:
            gap = next((k for k in range(1, 17) if plays[s + k]), 16)
            hit_ring = min(ring, _RIDE_SPAN * gap * ctx.step_s)
        else:
            hit_ring = 0.0
        d = int(ch)
        sp = _perc_spec(ctx.tr, inst, d, s, hi, ctx.local)
        if sp is None:
            continue
        nud = swing if s % 2 == 1 else 0.0
        g = gain
        if human:
            nud += float(rng.normal(0.0, 0.0025))
            g *= db(float(rng.normal(0.0, 1.2)))
        if s == 0:
            nud = max(0.0, nud)
        ctx.add("grit", s / 4.0, sp, g, pan=pan, nudge=nud, space=space, echo=echo, **_release(hit_ring))
        if ctx.marks is not None and inst in ("shaker", "maracas", "tamb", "hat909", "hat808", "ride", "ride909",
                                              "open_hat909"):
            ctx.marks.hats.append((s / 4.0, 0.25 + 0.05 * d))
        count += 1
    return count


def garnish_set(tr: Track, sec: Sec, sb: int, mood: str) -> list:
    """Names of the percussion layers that play in this 8-bar unit (one comes or goes per unit)."""
    on = sec.on["perc"]
    if on <= 0.0:
        return []
    n = int(SB.step_curve(EM["garnish_layers"], sec.e))
    if on < 1.0:
        n = max(1, n - 1)
    order = _memo(tr, ("garnish_order",), lambda: [str(x) for x in rng_for("garnish", tr.seed, tr.index).permutation(
        ["rim", "hands", "tamb", "offshake"])])
    order = [o for o in order if not (o == "hands" and tr.perc.get("hands") in ("none", "tamb"))
             and not (o == "tamb" and tr.perc.get("hat") == "tamb")
             and not (o == "offshake" and tr.perc.get("hat") == "shaker")]
    if not order:
        return []
    mi = {"focus": 0, "cruise": 1, "rave": 2}[mood]
    shift = 0
    for line in range(1, min(sb // 8, 16) + 1):
        if float(rng_for("v18", tr.seed, tr.index, sec.index, line).random()) < (0.5, 0.7, 0.8)[mi]:
            shift += 1
    if sec.kind in ("ambient",) or sec.e < 0.3:
        first = "rim"
        order = [first] + [o for o in order if o != first]
        shift = 0
    return [order[(k + shift) % len(order)] for k in range(min(n, len(order)))]


def write_tops(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    on = sec.on["perc"]
    e = sec.e
    drums = sec.on["breaks"] > 0.0 and bool(sec.chops)
    side = float(tr.perc.get("side", 1))
    mi = {"focus": 0, "cruise": 1, "rave": 2}[ctx.mood]
    lvl = (1.0 if on >= 1.0 else 0.5) * _trim("perc", e)
    step_s = ctx.step_s
    sp_send = db(-17.0) * (0.6 + 0.8 * tr.style.space)
    muted = 0
    if ctx.devs.get("dropout_1bar", 0) == 1:
        return
    if on > 0.0:
        # 16th hats / shaker, thinned by energy
        d = SB.curve(EM["hat16_density"], e) * (1.0 if on >= 1.0 else 0.6)
        hat = tr.perc.get("hat", "shaker")
        turn_ride = False
        if d >= 0.2 and (drums or e < 0.3):
            pat = {"shaker": "5363536353635363", "tamb": "6353635363536353", "hat909": "6353735363537353",
                   "hat808": "6353735363537353"}.get(hat, "5363536353635363")
            if d >= 0.95:
                keep = None
            elif d >= 0.7:
                keep = lambda s: s % 4 != 1
            elif d >= 0.45:
                keep = lambda s: s % 2 == 0
            else:
                keep = lambda s: s % 4 == 2
            sw = (0.5 * (tr.swing + 54.0) - 50.0) / 100.0 * 2.0 * step_s
            _pattern(ctx, hat, pat, ctx.sb, G["hat"] * lvl, 0.4 * side, human=hat in ("shaker", "tamb"), swing=sw,
                     space=sp_send, keep=keep)
            if ctx.sb % 4 == 3 and d >= 0.5 and float(ctx.rng("ohturn", ctx.local).random()) < (0.3, 0.5, 0.6)[mi]:
                sp = _perc_spec(tr, "open_hat909" if hat.startswith("hat") else "ride", 7, 14, take=ctx.local)
                turn_ride = not hat.startswith("hat")
                ring = min(_RIDE_CUT, 2 * _RIDE_SPAN * step_s) if turn_ride and sec.on["bass"] > 0.0 else 0.0
                ctx.add("grit", 3.5, sp, G["hat"] * lvl * 1.3, pan=0.4 * side, space=sp_send * 2.0, **_release(ring))
        # ride: a soft wash under every full-level break (it is what keeps the top end from closing between the
        # hits), and the drop's own figure where the energy is there.  Under the bass the strokes are let go after
        # _RIDE_CUT, sooner where the figure strikes again before that (see _pattern), as a sampler's release cuts
        # a ride: a ride rings for seconds and every stroke of a figure would pile onto the ring of the ones before,
        # a wash that fills the top end between the hits of the break
        if drums and sec.on["breaks"] >= 1.0 and e >= 0.3:
            ride = tr.perc.get("ride", "ride")
            if sec.kind in ("drop", "peak", "switch", "groove") and e >= EM["ride_on_energy"][ctx.mood]:
                fig = "ride_16_drive" if e >= 0.86 else ("ride_8_accent" if on >= 1.0 and e >= 0.65 else "ride_quarters")
                pat, soft = _GARNISH[fig]["pat"], (0.8 if fig == "ride_16_drive" else 1.0)     # twice the strokes of the 8ths
            else:
                pat, soft = _RIDE_WASH, 0.7
            # A shaker's turnaround adds a ride on the last eighth even over a quarter-note wash.
            ring = min(_RIDE_CUT, 2 * _RIDE_SPAN * step_s) if turn_ride else _RIDE_CUT
            _pattern(ctx, ride, pat, ctx.sb, G["ride"] * lvl * soft, -0.4 * side, human=ride == "ride",
                     space=db(-18.0) * (0.6 + 0.8 * tr.style.space), ring=ring if sec.on["bass"] > 0.0 else 0.0)
        # garnish
        for name in garnish_set(tr, sec, ctx.sb, ctx.mood):
            if name == "rim":
                fig = tr.perc.get("rim_fig", "rim_dub_a")
                if e < 0.3 or not drums:
                    fig = "clave_lonely" if tr.perc.get("rim") == "clave808" else "rim_answer"
                elif (ctx.sb // 8) % 2 == 1 and fig in ("rim_dub_a", "rim_dub_b"):
                    fig = "rim_dub_b" if fig == "rim_dub_a" else "rim_dub_a"
                g = _GARNISH[fig]
                wet = db(SB.curve(EM["delay"]["perc_wet_db"], e)) * (0.7 + 0.6 * tr.style.space)
                _pattern(ctx, tr.perc.get("rim", "rim808"), g["pat"], ctx.sb, G["rim"] * lvl, 0.4 * side, human=False,
                         space=db(-15.0), echo=wet, tag="rim")
            elif name == "hands":
                hands = tr.perc.get("hands", "conga")
                if hands in ("conga", "conga808", "bongo"):
                    fig = _GARNISH["bongo_16" if hands == "bongo" else
                                   ("conga_turnaround" if ctx.sb % 4 == 3 else "conga_tumbao")]
                    hum = hands != "conga808"
                    _pattern(ctx, hands, fig["pat_hi"], ctx.sb, G["hands"] * lvl, -0.45 * side, human=hum,
                             space=db(-16.0), hi=True)
                    _pattern(ctx, hands, fig["pat_lo"], ctx.sb, G["hands"] * lvl, -0.3 * side, human=hum,
                             space=db(-16.0), hi=False)
            elif name == "tamb" and drums:
                _pattern(ctx, "tamb", _GARNISH["tamb_backbeat"]["pat"], ctx.sb, G["hands"] * lvl * 0.9, 0.5 * side,
                         human=True, space=db(-16.0))
            elif name == "offshake":
                # (sampled maracas play here and only here: their strokes are too long for sixteenths)
                _pattern(ctx, "maracas" if tr.perc_pack.get("maracas") else "shaker", _GARNISH["shaker_8_off"]["pat"],
                         ctx.sb, G["hat"] * lvl * 1.2, -0.5 * side, human=True, space=sp_send, tag="shaker")
    # crashes: where the section says so, and on 16-bar lines by energy
    crash = 0.0
    if "crash" in ctx.land and drums:
        crash = 1.0
    elif drums and ctx.sb > 0 and ctx.sb % 16 == 0 and e >= 0.4:
        if float(ctx.rng("crash16", ctx.local).random()) < SB.curve(EM["crash_prob_16"], e):
            crash = 0.8
    elif drums and ctx.sb % 8 == 0 and ctx.sb % 16 != 0 and e >= 0.5:
        if float(ctx.rng("crash8", ctx.local).random()) < (0.1, 0.3, 0.5)[mi] * 0.6:
            crash = 0.45
    if crash > 0.0:
        inst = "crash909" if tr.perc.get("ride") == "ride909" and e > 0.8 else "crash"
        sp = _perc_spec(tr, inst, 9 if crash >= 0.8 else 7, 0, take=ctx.local // 8)
        pan = 0.3 * (1 if (ctx.local // 16) % 2 == 0 else -1)
        ctx.add("grit", 0.0, sp, G["crash"] * crash, pan=pan, space=db(-14.0) * (0.6 + 0.8 * tr.style.space))
        if ctx.marks is not None:
            ctx.marks.fx.append((0.0, 0.5 + 0.4 * crash))
    # second break, un-chopped and thin, for air on the high-energy sections
    if drums and on >= 1.0 and e >= EM["top_break_on_energy"][ctx.mood] and tr.brk_top.get("name") and muted == 0:
        tsp = break_spec(tr.brk_top)
        tb = ctx.opt(tsp)
        if isinstance(tb, dict):
            ti = break_info(tsp, tb)
            bar = ctx.sb % 4
            half = 2.0 * ctx.spb
            fit = tempo_fit(ti, ctx.bpm)
            for hbeat, st in ((0.0, bar * 16), (2.0, bar * 16 + 8)):
                ctx.add("grit", hbeat, tsp, G["top"] * lvl, offset=ti.starts[st] / SR, speed=fit,
                        dur=min(half, (ti.starts[st + 8] - ti.starts[st]) / SR / fit), choke=2, fade_out=0.004)


# ----------------------------------------------------------------------------- bass

def _light_section(sec: Sec) -> bool:
    """A section that plays the light line in any mood: half a bass, an intro, outro, breakdown or build, or a
    half-time bridge. (Elsewhere the line follows the section's energy.)"""
    return sec.on["bass"] < 1.0 or sec.role in ("intro", "outro", "breakdown", "build", "build_b") \
        or sec.kind == "halftime"


def bass_pattern(tr: Track, sec: Sec, sb: int) -> dict | None:
    if sec.on["bass"] <= 0.0:
        return None
    light, main, alt = tr.bass_light, tr.bass_main, tr.bass_alt
    if sec.level <= 2 or _light_section(sec):
        return light or main
    if sec.kind == "switch":
        return alt or main
    odd = (sb // 16) % 2 == 1
    if sec.role == "main_b":
        return (main if odd else alt) or main
    if sec.role == "main_a":
        return (alt if odd else main) or main
    return main or light


def _line_patch(tr: Track, sec: Sec, pat: dict) -> str:
    """The patch a bass line plays on in this section (the bass bus opens its low-pass for the same one)."""
    patch = tr.bass_patch.get(pat["id"], "sub")
    if tr.style.reese >= 0.7 and patch != "reese" and "reese" in tr.bass_patch.values() and \
            tr.bass_light is not None and pat["id"] == tr.bass_light["id"] and pat["tags"][0] != "jazzy" and \
            not _light_section(sec):
        # a reese style is its reese: where a calm mood plays the light line in a groove or a drop, it plays it
        # on the track's reese too, and only its intros, builds and breakdowns keep the sub (a walking line
        # keeps its round bass, as everywhere)
        patch = "reese"
    return patch


def _bass_tile(ctx: Ctx, harm, start_sb: int):
    """Notes of the bass tile that starts at section bar ``start_sb`` -> (notes, bars, patch, pattern).
    A tile restarts the 2-bar pattern on a chord of two bars or more. Under one chord per bar the pattern runs on
    across the chords instead, each bar on its own chord: restarted on every chord, its second bar would never
    sound and the line would play one bar over and over."""
    return _tile_of(ctx.tr, ctx.sec, ctx.cap, harm, start_sb)


def _tile_of(tr: Track, sec: Sec, cap, harm, start_sb: int):
    """_bass_tile for a section and harmony cap."""

    def make():
        pat = bass_pattern(tr, sec, start_sb)
        if pat is None:
            return None
        i, bic, cb = harm.at(start_sb)
        nb = max(1, min(2 - (bic % 2), cb - bic, sec.bars - start_sb))
        pbar = bic % 2                                   # which bar of the pattern this tile begins with
        if cb == 1 and any(n[0] >= 16 for n in pat["notes"]):
            pbar = start_sb % 2                          # (a pattern whose notes all start in its first bar keeps it)
        lv = max(1, min(4, sec.level))
        p_lock = H.BASS_RULES["root_lock_p_by_energy"][lv]
        if sec.role in ("intro", "outro", "breakdown"):
            p_lock = 1.0
        locked = float(rng_for("lock", tr.seed, tr.index, sec.index, start_sb // 8).random()) < p_lock
        if locked and start_sb % 8 >= 6 and \
                float(rng_for("turn", tr.seed, tr.index, sec.index, start_sb // 8).random()) < H.BASS_RULES["turnaround_p"]:
            locked = False
        use = H.root_lock(pat) if locked else pat
        root, quality = harm.written[i]
        notes = H.bass_to_midi(use, harm.key_pc, root, quality, harm.bass_roots[i], harm.mode, tr.sub_low)
        first = pbar * 16
        out = []
        for st, ln, midi, slide, vel in notes:
            if not (first <= st < first + nb * 16):
                continue
            s0 = st - first
            ln = min(ln, nb * 16 - s0)
            out.append((s0, ln, int(midi), int(slide), float(vel)))
        return out, nb, _line_patch(tr, sec, pat), pat

    return _memo(tr, ("bass", sec.index, start_sb, cap), make)


_RESUME_S = 0.01     # fade-in of a held sound that goes on after a cut at the bar line: no click on a low note
_DEEP_ROOT = 31      # G1, 49 Hz: a root at or below it is heard through its 2nd and 3rd harmonics on small speakers


# A line that dwells on its lowest notes gathers its weight at 40 Hz, where a mix holds little: a track whose bass line
# spends more of its time at F1 and under than the first share here has the fundamental under A1 give way further
# (bass.py, macro "low"), all of it from the second share on. A line that only passes through there (a fifth under a
# higher root) keeps its weight, which such a set is short of already.
_LOW_SHARE = (0.21, 0.35)


def _low_weight(tr: Track) -> float:
    """0..1: how far the track's bass line dwells at F1 and under, from the share of its note time there."""

    def make():
        low = total = 0.0
        for sec in tr.secs:
            if sec.on["bass"] <= 0.0:
                continue
            harm = tr.harm(sec.role, None)
            for sb in range(sec.bars):
                tile = _tile_of(tr, sec, None, harm, sb) if harm.at(sb)[1] % 2 == 0 else None
                for _s0, ln, midi, _sl, _v in (tile[0] if tile else ()):
                    total += ln
                    low += ln if midi <= _DEEP_ROOT - 2 else 0.0
        a, b = _LOW_SHARE
        return round(min(1.0, max(0.0, (low / total - a) / (b - a))), 2) if total > 0.0 else 0.0

    return _memo(tr, ("bass_low",), make)


def _line_seed(tr: Track) -> int:
    """Seed of the track's bass sounds. The set's seed alone gives two tracks that play the same notes on the same
    patch the very same sound; with the track's index in it no two of 97 tracks in a row share one."""
    return (tr.seed + tr.index) % 97


def _bass_root(harm, i: int) -> int:
    """Pitch class of the bass under chord ``i``."""
    r = harm.bass_roots[i]
    return (harm.key_pc + (harm.written[i][0] if r is None else r)) % 12


def _drone_midi(ctx: Ctx, sb: int) -> int:
    """MIDI note of the drone under bar ``sb`` of the section (one long note per chord)."""
    harm = ctx.tr.harm(ctx.sec.role, ctx.cap)
    return H.sub_slot(_bass_root(harm, harm.at(sb)[0]), ctx.tr.sub_low)


def _breath(ctx: Ctx) -> float:
    """Level of the pad and the drone in a beatless section.  A Focus set has no loud drops: its grooves are
    brought up to the set's loudness as they are, so its breaths have to step down by themselves."""
    return db(-2.0) if ctx.mood == "focus" and ctx.sec.on["breaks"] <= 0.0 else 1.0


def _drone(ctx: Ctx) -> None:
    """A soft sub that holds the root under a beatless section, one long note per chord."""
    tr, sec = ctx.tr, ctx.sec
    if sec.on["breaks"] > 0.0 or sec.on["pad"] <= 0.0:
        return
    harm = tr.harm(sec.role, ctx.cap)
    _, bic, cb = harm.at(ctx.sb)
    # after a cut at the bar line the chord's note goes on from where the cut left it
    resume = bic != 0 and ctx.cut and not ctx.entry
    if bic != 0 and not (ctx.entry or resume):
        return
    bars = min(cb - bic, sec.bars - ctx.sb) if not resume else min(cb, sec.bars - ctx.sb + bic)
    if bars <= 0:
        return
    dur = bars * ctx.bar_s
    midi = _drone_midi(ctx, ctx.sb)
    # as in the bass line, the lowest roots need their harmonics to be heard, and a note held alone for bars
    # more so: its 2nd and 3rd about 17.5 dB under the root carry its pitch on speakers that drop the root
    low = {"tone": 0.95, "warmth": 0.5} if midi <= _DEEP_ROOT else {"tone": 0.4}
    sp = spec("bass:line", patch="sub", notes=[[0.0, round(dur, 4), midi, 0.6]], dur=round(dur, 4),
              seed=_line_seed(tr), macro={**low, "decay": 1.0, "glide": 0.3})
    lvl = G["drone"] * tr.drone * (1.0 if sec.on["pad"] >= 1.0 else 0.6) * _breath(ctx)
    if resume:
        ctx.add("bass", 0.0, sp, lvl, offset=bic * ctx.bar_s, fade_in=_RESUME_S)
    else:
        ctx.add("bass", 0.0, sp, lvl, fade_in=min(0.4 * dur, 1.8 if not ctx.entry else 3.0))


# Trim of the bass patches (dB).  All of them are calibrated to the same level for one held note; a line that
# holds its notes, as a reese line does, then carries about 2 dB more than one whose notes die away, and
# takes that much room from the drums.
_BASS_DB = {"reese": -2.0}
# The light line that a reese style plays on its reese (_line_patch) was written for the sub. It keeps the sub's
# level (no reese trim), so that its sine carries the weight the sub did, and its saws stand this far under the
# reese's own (body 0.6, 4.4 dB): at full body they pile 125-400 Hz onto the body of the breaks in a calm groove.
# Under A1 its sine gives way note by note as the sub's fundamental does (the octave macro, write_bass).
_LIGHT_REESE_BODY = 0.6


def write_bass(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    on = sec.on["bass"]
    if on <= 0.0:
        _drone(ctx)
        return
    harm = tr.harm(sec.role, ctx.cap)
    i, bic, cb = harm.at(ctx.sb)
    start = ctx.sb - (bic % 2)
    is_start = bic % 2 == 0
    if not is_start and ctx.entry:
        start, is_start = ctx.sb, True           # entering mid-tile: play the second bar on its own
    tile = _bass_tile(ctx, harm, start)
    if tile is None:
        return
    notes, nb, patch, pat = tile
    step_s = ctx.step_s
    if ctx.marks is not None:
        off = (ctx.sb - start) * 16
        for s0, ln, midi, slide, vel in notes:
            if off <= s0 < off + 16:
                ctx.marks.bass.append(((s0 - off) / 4.0, H.midi_hz(midi), vel))
    # a tile cut off with the bar before at the bar line goes on here as it was written
    resume = not is_start and ctx.cut
    if not (is_start or resume) or not notes:
        return
    tag = pat["tags"][0]
    glide = {"808-drop": 0.62, "dubby": 0.55, "half-time": 0.5, "rolling": 0.38}.get(tag, 0.45)
    seq = []
    for s0, ln, midi, slide, vel in notes:
        row = [round(s0 * step_s, 5), round(max(0.03, ln * step_s * (0.985 if patch != "upright" else 0.9)), 5),
               midi, round(min(1.0, vel * 0.8), 3)]
        if slide:
            row.append(1)
        seq.append(row)
    macro = {"glide": glide}
    trim = _BASS_DB.get(patch, 0.0)
    lowest = min(n[2] for n in notes)
    if patch == "reese" and tr.bass_patch.get(pat["id"], "sub") != "reese":
        trim, macro["body"] = 0.0, _LIGHT_REESE_BODY     # the light line (_LIGHT_REESE_BODY): the sub's level
    if patch in ("sub", "deep") and lowest <= _DEEP_ROOT:
        macro["tone"] = 0.75                     # the lowest roots need their harmonics to be heard
    if patch in ("sub", "sub808", "deep", "fm", "reese") and lowest <= _DEEP_ROOT + 1:
        # ... and under A1 the octave above them, which the patch brings in note by note while the fundamental
        # gives way to it: E1 to F#1 then carry on small speakers like the roots above them. The reese has its
        # octave in its saws and only lowers its sine, note by note, so the same pitch weighs the same in
        # every tile of a line
        macro["octave"] = 1.0
        w = _low_weight(tr)
        if w > 0.0:
            macro["low"] = w                     # ... and more so on a track that dwells down there (_LOW_SHARE)
    sp = spec("bass:line", patch=patch, notes=seq, dur=round(nb * ctx.bar_s, 5), seed=_line_seed(tr), macro=macro)
    lvl = G["bass"] * db(trim) * (1.0 if on >= 1.0 else 0.7) * _trim("bass", sec.e)
    if sec.role == "breakdown":
        lvl *= 0.5
    if resume:
        ctx.add("bass", 0.0, sp, lvl, offset=(ctx.sb - start) * ctx.bar_s, fade_in=_RESUME_S)
    else:
        ctx.add("bass", 0.0, sp, lvl)


# ----------------------------------------------------------------------------- pads

_PAD_VOICES = (4, 5, 5, 6, 6)        # most notes of a pad chord per energy level
_PAD_WIDTH_ALONE = (0.30, 0.20, 0.12)  # stereo width of a pad with no bass line under it: beatless, with a break
#                                      filtered far down, beside the drums (the patches' own is 0.5, which is side as
#                                      loud as mid; 0.30 is about 6 dB under, 0.20 about 9, 0.12 about 13)
_PAD_BREAK_LP = 1500.0               # Hz: a break low-passed under this is a far-off thump, not drums a pad sits beside
_PAD_WIDTH_FULL = 0.42               # ... and under drums and bass in the calmer sections, where the pad is loud
#                                      (side 1.5 dB down): the centre stays the drums'. Such a section is meant to be
#                                      about as wide as a beatless one (side 6 to 9 dB under the mid)


def _pad_floor(patch: str) -> int:
    from .tracks import _info
    return int(_info("pads").get(patch, {}).get("range", (36, 96))[0])


def _pad_ceiling(patch: str) -> int:
    from .tracks import _info
    return int(_info("pads").get(patch, {}).get("range", (36, 91))[1])


def _thin(v: list, n: int) -> list:
    v = sorted(v)
    while len(v) > max(3, n):
        v.pop(len(v) // 2 if len(v) > 3 else 1)
    return v


def write_pads(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    on = sec.on["pad"]
    harm = tr.harm(sec.role, ctx.cap)
    i, bic, cb = harm.at(ctx.sb)
    if ctx.marks is not None:
        root, quality, _b = harm.chords[i]
        ctx.marks.chord_root = 48 + (harm.key_pc + root) % 12
        ctx.marks.chord_quality = str(quality)
    if on <= 0.0:
        return
    if bic != 0 and not ctx.entry:
        return
    bars = min(cb - bic, sec.bars - ctx.sb)
    if bars <= 0:
        return
    notes = _thin(harm.pad[i], _PAD_VOICES[sec.level])
    low = None
    if sec.on["bass"] <= 0.0:
        # no bass line under this section: the pad plays its own root, an octave above the sub's slot, and not under
        # the pads' register (G2): an E2..F#2 root would double the harmonics of the drone under it, which carry
        # the drone's root, and under drums alone be the lowest note of the music
        low = H.sub_slot(_bass_root(harm, i)) + 12
        if low < max(H.REGISTER["pad"][0], _pad_floor(tr.pad)):
            low += 12
        upper = [n for n in notes if n > low]
        while len(upper) > 3 and not H.lil_ok([low] + upper):
            upper.pop(0)
        if H.lil_ok([low] + upper):
            notes = [low] + upper
    dur = bars * ctx.bar_s
    slow = sec.level <= 1 or sec.role in ("intro", "breakdown", "outro")
    attack = min(0.45 * dur, (1.6 if slow else 0.5) if not ctx.entry else 2.5)
    release = 2.6 if slow else 1.6
    e = sec.e
    lvl = G["pad"] * (1.0 if on >= 1.0 else 0.55) * _trim("pad", e) * _breath(ctx)
    send = (0.22 + 0.2 * tr.style.space) * db(SB.curve(EM["reverb"]["pad_keys_send_db"], e) + 8.0)
    macro = dict(tr.pad_macro)
    alone = sec.on["bass"] <= 0.0
    # the break with its top open in this bar is drums the pad sits beside, at half and high-passed too (a layer
    # coming in, a groove rolling out); one filtered far down is a thump in the distance
    lp = _ramp(sec.auto.get("break_lp", SB.curve(EM["break_lp_hz"], e)), min(ctx.sb, sec.bars - 1), sec.bars)
    beside = sec.on["breaks"] > 0.0 and min(lp) >= _PAD_BREAK_LP
    if alone:
        # the pad is most of the mix here: keep its image in front and the drums' centre clear.  Beside the drums,
        # with nothing under them, its width and its hall are what is left at the sides: they come in further
        macro["width"] = _PAD_WIDTH_ALONE[2 if beside else int(sec.on["breaks"] > 0.0)]
        if sec.on["breaks"] > 0.0:
            send *= 0.35 if beside else 0.6
    elif sec.on["breaks"] > 0.0 and sec.e < 0.62 and "width" not in macro:
        macro["width"] = _PAD_WIDTH_FULL
    sp = spec("pads:chord", patch=tr.pad, midis=notes, dur=round(dur, 4), seed=(tr.seed + i) % 89, macro=macro,
              attack=round(attack, 3), release=release, vel=0.8)
    ctx.add("pad", 0.0, sp, lvl, space=min(0.9, send))
    if low is not None and sec.on["breaks"] <= 0.0:
        # beatless: the left hand, root and fifth, dark and nearly mono, between the sub and the chord
        # (the octave where the chord has no perfect fifth over this bass note: diminished, augmented, slash)
        floor = dict(macro, tone=round(0.6 * macro.get("tone", 0.5), 2), width=0.15)
        fifth = low + 7 if (low + 7) % 12 in {m % 12 for m in harm.pad[i]} else low + 12
        hand = [low, fifth] if all(abs(fifth - n) != 1 for n in notes) else [low]
        sp1 = spec("pads:chord", patch=tr.pad, midis=hand, dur=round(dur, 4),
                   seed=(tr.seed + i) % 79, macro=floor, attack=round(attack, 3), release=release, vel=0.8)
        ctx.add("pad", 0.0, sp1, G["floor"] * tr.drone * (1.0 if on >= 1.0 else 0.55) * _trim("pad", e) * _breath(ctx),
                space=min(0.9, 0.5 * send))
    if tr.pad_air and (sec.level <= 1 or sec.role in ("breakdown", "intro")) and len(notes) >= 3:
        hi = min(91, _pad_ceiling(tr.pad_air))            # above its range a patch turns into a thin whistle
        top = sorted({n + 12 if n + 12 <= hi else n for n in notes[-3:] if n <= hi})
        if len(top) >= 2 and any(n not in notes for n in top):
            sp2 = spec("pads:chord", patch=tr.pad_air, midis=top, dur=round(dur, 4), seed=(tr.seed + i) % 83,
                       macro={"tone": 0.45, "motion": 0.6, "width": (0.2 if beside else 0.3) if alone else 0.5},
                       attack=round(min(0.5 * dur, 3.0), 3), release=3.2, vel=0.6)
            ctx.add("pad", 0.0, sp2, G["air"] * (1.0 if on >= 1.0 else 0.6), space=min(0.9, send * 1.4))


# ----------------------------------------------------------------------------- keys, arps, hooks

def _fit_range(midi: int, mod: str, patch: str) -> int:
    from .tracks import _info
    r = _info(mod).get(patch, {}).get("range")
    if r:
        while midi > r[1]:
            midi -= 12
        while midi < r[0]:
            midi += 12
    return midi


def _vary(cell: dict, op: str, rng) -> dict:
    """One of the song book's variation operators applied to a melodic cell."""
    notes = [tuple(n) for n in cell["notes"]]
    size = len(H.MELODY_SUBSETS.get(cell["scale"], range(5)))
    total = cell["bars"] * 16

    def shift(n, d):
        s, du, deg, o = n
        deg += d
        while deg >= size:
            deg -= size
            o += 1
        while deg < 0:
            deg += size
            o -= 1
        return (s, du, deg, o)

    if op == "end_note" and notes:
        notes[-1] = shift(notes[-1], 1 if float(rng.random()) < 0.5 else -1)
    elif op == "sequence":
        d = 1 if float(rng.random()) < 0.5 else -1
        notes = [shift(n, d) for n in notes]
    elif op == "rhythm_displace":
        notes = [(s + 2, du, deg, o) for s, du, deg, o in notes if s + 2 + du <= total]
    elif op == "thin_out" and len(notes) > 2:
        out = [notes[0]]
        for n in notes[1:-1]:
            if n[1] < 3:
                ps, pdu, pdeg, po = out[-1]
                out[-1] = (ps, pdu + n[1], pdeg, po)
            else:
                out.append(n)
        out.append(notes[-1])
        notes = out
    elif op == "octave_displace":
        half = total // 2
        d = 1 if float(rng.random()) < 0.5 else -1
        notes = [(s, du, deg, o + (d if s >= half else 0)) for s, du, deg, o in notes]
    c = dict(cell)
    c["notes"] = notes
    return c


def _pick_op(rng, hook: bool) -> str:
    ops = [(o["op"], o["p"]) for o in H.VARIATION_OPS if o["op"] != "exact" and not (hook and o["op"] == "sequence")]
    return wchoice(rng, [o for o, _ in ops], [p for _, p in ops])


def _held(harm, start_sb: int, s: int, du: int, midi: int) -> int:
    """How long a sustained note of a phrase begun at section bar ``start_sb`` sounds: it ends at the first
    bar line behind which it is an avoid note of the chord playing there (one that ``harmony.fit_note`` would
    move), and is never left shorter than 2 steps."""
    for line in range(16 * (s // 16 + 1), s + du, 16):
        i, _b, _c = harm.at(start_sb + line // 16)
        if H.fit_note(midi, harm.key_pc, harm.mode, (harm.chords[i][0], harm.chords[i][1])) != midi:
            return max(2, line - s)
    return du


def _realise(ctx: Ctx, cell: dict, harm, start_sb: int, voice: str, inst: tuple) -> list:
    """Cell -> [(step, dur_steps, midi, vel)] placed at section bar ``start_sb``. A cell the track wrote for
    itself names the octave of its voice (``shift``), one for the whole track; a written cell finds its own.
    A sustained note is fitted to the chord at its onset; in a cell the track wrote for itself it also ends
    where a later chord would make it an avoid note (``_held``)."""
    tr = ctx.tr
    out = []
    vname = voice if voice in H.INSTRUMENTS else "bell"
    if cell["rel"] == "key":
        own = "shift" in cell
        for s, du, midi in H.cell_to_midi(cell, tr.tonic, None, vname, cell.get("shift")):
            if du >= 4:
                i, _b, _c = harm.at(start_sb + s // 16)
                fit = H.fit_note(midi, harm.key_pc, harm.mode, (harm.chords[i][0], harm.chords[i][1]))
                if own:
                    # a note at the edge of the patch stays where the track wrote it rather than being moved
                    # out of range and folded an octave away from its phrase
                    if _fit_range(int(fit), inst[0], inst[1]) == int(fit):
                        midi = fit
                    du = _held(harm, start_sb, s, du, midi)
                else:
                    midi = fit
            out.append((s, du, midi))
    else:
        shift = cell.get("shift")
        for bar in range(cell["bars"]):
            part = [n for n in cell["notes"] if bar * 16 <= n[0] < bar * 16 + 16]
            if not part:
                continue
            i, _b, _c = harm.at(start_sb + bar)
            ch = (harm.chords[i][0], harm.chords[i][1])
            sub = dict(cell)
            sub["notes"] = part
            got = H.cell_to_midi(sub, harm.key_pc, ch, vname, shift)
            if shift is None and got:
                # keep the octave of the first bar for the rest of the phrase
                spec_i = H.INSTRUMENTS[vname]
                ref_pc = (harm.key_pc + ch[0]) % 12
                anchor = spec_i["centre"] - 6 + (ref_pc - (spec_i["centre"] - 6)) % 12
                subset = (H.ARP_PENTAD if cell["scale"] == "chord_pentad" else H.CHORD_PENT)[ch[1]]
                d0, o0 = part[0][2], part[0][3]
                shift = round((got[0][2] - anchor - subset[d0] - 12 * o0) / 12.0)
            out.extend(got)
    res = []
    clip = int(cell.get("clip", 0)) * 16
    if clip:
        out = [(s, min(du, clip - s), midi) for s, du, midi in out if s < clip]
    # with the themes written per track a statement has the same velocities wherever it stands, so that one
    # played again at another bar is the same sound; the engine of the written tables keeps its small drift
    # from note to note and bar to bar
    even = "lead" in T.GENERATIVE
    for k, (s, du, midi) in enumerate(sorted(out)):
        if even:
            vel = (0.80 if s % 16 == 0 else (0.75 if s % 4 == 0 else 0.69)) + (0.05 if du >= 6 else 0.0)
        else:
            vel = (0.82 if s % 16 == 0 else (0.74 if s % 4 == 0 else 0.66)) + (0.05 if du >= 6 else 0.0)
            vel += 0.03 * math.sin(1.7 * k + 0.9 * start_sb)
        res.append((s, du, _fit_range(int(midi), inst[0], inst[1]), round(min(1.0, vel), 3)))
    return res


# the chords a stab sample can hold (keys._STAB_VOICINGS: the phrase seed modulo their number picks one)
_STAB_MEMORY = tuple(tuple(v) for v in _keys._STAB_VOICINGS)


def _stab_key(tr: Track, harm, i: int) -> tuple | None:
    """How a sampled-chord stab plays chord ``i``: -> (which stored chord, MIDI key), or False.

    One key of that patch sounds a whole chord, transposed with the key. The stored chord and the key are
    chosen so that every note it sounds is a tone of the chord or a tension the key allows (a minor seventh
    chord on the third of a major seventh chord is its upper structure, on the sixth of a major triad its
    relative minor); the track's own favourite chord wins where it fits, and a chord nothing fits is left out.
    """
    def find():
        root, quality = harm.chords[i][0], harm.chords[i][1]
        rpc = (harm.key_pc + root) % 12
        tones = {(rpc + iv) % 12 for iv in H.QUALITIES.get(quality, (0, 7))}
        scale = set(H.collection(harm.key_pc, harm.mode))
        fav = tr.seed % len(_STAB_MEMORY)
        best = None
        for k, mem in enumerate(_STAB_MEMORY):
            for t in range(12):
                pcs = {(t + iv) % 12 for iv in mem}
                extra = pcs - tones
                if harm.planing and t == rpc and H.FAMILY.get(quality) == "minor" and 3 in mem:
                    score = 20.0                       # parallel minor chords are the idiom: take them whole
                elif any(pc not in scale or (pc - 1) % 12 in tones or (pc + 1) % 12 in tones for pc in extra):
                    continue
                else:
                    score = 3.0 * len(pcs & tones) - 2.0 * len(extra) + (2.0 if t == rpc else 0.0)
                score += 1.5 if k == fav else 0.0
                if best is None or score > best[0]:
                    best = (score, k, t)
        if best is None or best[0] < 7.0:              # fewer than three chord tones: not this chord
            return False
        _sc, k, t = best
        return k, 55 + (t - 55 % 12 + 6) % 12 - 6      # the key nearest the sample's own pitch (G3)

    return _memo(tr, ("stab", harm.key_pc, harm.mode, harm.chords[i][0], harm.chords[i][1], harm.planing), find)


def _sing(ctx: Ctx, notes: list, seq: list) -> list:
    """Give a melody syllables. Only the fresh performance in seconds (seq) is articulated.
    Repeating a rhythm brings back its sounds, with an answering reading in alternate eight-bar blocks.
    Transposing it, or asking for it ahead of playback, leaves the singer's phrasing intact.
    """
    mood = ctx.tr.mood.index
    turn = (ctx.sb // 8) % 2
    rng = ctx.rng("syllables", tuple((s, d) for s, d, _, _ in notes), turn)
    # A rounded and an open vowel for this track. Emphasise the difference at higher energies.
    voice = ctx.rng("vowels")
    closed = round(float(voice.uniform(0.08, 0.32)), 2)
    opened = round(float(voice.uniform(0.68, 0.84)) + 0.07 * mood, 2)
    vowels = []
    joined = 0
    for i, (s, du, pitch, _) in enumerate(notes):
        tie, change = rng.random(2)
        if i:
            prev, length, last, _ = notes[i - 1]
            # Sing a stepwise turn in a single breath. Leave space at rests and accented downbeats.
            if (prev + length == s and 0 < abs(pitch - last) <= 3 and s % 16 and joined < 2
                    and tie < (0.85, 0.55, 0.18)[mood]):
                seq[i].append(1)
                vowels.append(vowels[-1])
                joined += 1
                continue
        joined = 0
        accent = s % 4 == 0 or du >= 6
        if not i:
            vowel = opened if accent != bool(turn) else closed
        elif change < (0.70 if accent else 0.45):
            vowel = closed if vowels[-1] == opened else opened
        else:
            vowel = vowels[-1]
        vowels.append(vowel)
    # In Rave, clip a few short syllables before the next attack. Never cut a held note or a slur.
    if mood == 2:
        for i, (s, du, _, _) in enumerate(notes[:-1]):
            if 3 <= du <= 6 and notes[i + 1][0] == s + du and len(seq[i + 1]) == 4 and s % 4:
                seq[i][1] = round((du - 1) * ctx.step_s, 5)
    return vowels


def _vocal_break(ctx: Ctx, start: int, bars: int, notes: list) -> tuple:
    """Leave one snare exposed, then answer it with the same syllable.

    Read the written break, including its fills and half-time bars, before any
    live overrides. A phrase is prepared as a whole, sometimes four bars ahead.
    Return the index of any re-attack so the instrument can keep its vowel.
    """
    sec = ctx.sec
    if ctx.mood == "focus" or sec.role not in M.MAIN or not sec.chops or not sec.on["breaks"]:
        return notes, -1
    # Cruise has one chance every four bars in alternating blocks. Rave
    # can answer every two, but returns to the uncut rhythm every 32 bars.
    spacing, cycle = (4, 2) if ctx.mood == "cruise" else (2, 4)
    if start % spacing or start // 8 % cycle == 0:
        return notes, -1
    options = []
    for b in range(min(bars, sec.bars - start)):
        unit, bar = divmod(start + b, 4)
        part = _unit(ctx.tr, sec, unit, ctx.mood)[bar]
        if not part:
            continue
        pattern, offset, _, _ = part
        drums = pattern["result"][offset * 16:offset * 16 + 16]
        for step, role in enumerate(drums):
            if role != "S":
                continue
            hit = 16 * b + step
            for i, (s, d, _, _) in enumerate(notes):
                # Preserve the downbeat and any short note crossing the snare.
                if hit < s + 2 and not (s == hit and s % 16):
                    continue
                for gap in (1, 2):
                    if hit + gap + 2 <= s + d and step + gap < len(drums) and drums[step + gap] in "-gHO":
                        options.append((i, hit, hit + gap))
    if not options:
        return notes, -1
    rng = ctx.rng("voice.break", sec.index, start)
    i, hit, back = wchoice(rng, options)
    s, d, pitch, vel = notes[i]
    if s == hit:
        # A syllable that starts on the snare comes in late and ends on time.
        return notes[:i] + [(back, s + d - back, pitch, vel)] + notes[i + 1:], -1
    pair = [(s, hit - s, pitch, vel), (back, s + d - back, pitch, round(vel * .88, 3))]
    return notes[:i] + pair + notes[i + 1:], i + 1


def _vocal_takes(ctx: Ctx, seq: list, vowels: list, low: bool, repeat: int) -> list:
    """Keep a single vowel through a slur and rotate nearby
    takes on a return. No mutable round-robin counter, so look-ahead hears the same cut.
    """
    out = []
    # Five turns walk out of phase with the two readings of the written melody.
    turn = (ctx.local // 8 + ctx.sec.index) % 5
    singer = [t for t in ctx.tr.singer if (t[3] == "low") == low] or ctx.tr.singer
    rng = ctx.rng("vocal.takes", tuple(round(n[0] / ctx.step_s) for n in seq))
    for note, vowel in zip(seq, vowels):
        if out and (len(out) == repeat or (len(note) == 5 and note[4])):
            out.append(out[-1])
            continue
        colour = "round" if vowel < .5 else "bright"
        wanted = SR / H.midi_hz(note[2])

        def distance(take):
            return abs(12 * math.log2(take[2] / wanted)) + (0 if take[3] == colour else 2.5)

        ranked = sorted(singer, key=distance)
        limit = distance(ranked[0]) + 3.5
        pool = [t[:3] for t in ranked[:5] if distance(t) <= limit]
        if out and out[-1] in pool and len(pool) > 1:
            pool.remove(out[-1])
        out.append(pool[(int(rng.integers(len(pool))) + turn) % len(pool)])
    return out


def _line_takes(ctx: Ctx, seq: list, repeat: int) -> list:
    """Cut one record to the actual attacks of a reply, keeping small runs of words together."""
    name, sha, cuts = ctx.tr.line
    rng = ctx.rng("line.cuts", ctx.sec.index, ctx.sb)
    cue = (ctx.local // 8 + ctx.sec.index) % len(cuts)
    out = []
    pos = -1
    for i, note in enumerate(seq):
        if i and (i == repeat or (len(note) == 5 and note[4])):
            out.append(out[-1])
            continue
        # Prefer the next word, but jump on a fresh breath or to fit a long note.
        # Rotate the entry point on each return, even for an identical melody.
        gap = note[0] - sum(seq[i-1][:2]) if i else 0.
        weights = []
        for j, (period, a, b) in enumerate(cuts):
            distance = abs(math.log2(period * H.midi_hz(note[2]) / SR))
            stretch = abs(math.log2((b - a) / (SR * max(.05, note[1]))))
            w = 2 ** (-2.0 * distance - .75 * stretch)
            if i == 0 and j == cue:
                w *= 5
            elif i and j == (pos + 1) % len(cuts) and gap < .15:
                w *= 9
            weights.append(w if j != pos else 0.)
        pos = wchoice(rng, list(range(len(cuts))), weights)
        out.append((name, sha, *cuts[pos]))
    return out


def _phrase_spec(ctx: Ctx, inst: tuple, notes: list, bars: int, gate: float = 1.0, strum: float = 0.0,
                 seed: int | None = None, width: float = 0.65, low: bool = False, repeat: int = -1,
                 line: bool = False) -> Spec | None:
    """``width``: stereo image of the instrument (0.5 = its own, nearly mono). The drums keep their punch in the
    middle and bring the room of the low mids; above that the width of a mix is its chords, its arpeggios and,
    a little less, its melodies."""
    if not notes:
        return None
    step_s = ctx.step_s
    seq = []
    for s, du, midi, vel in notes:
        if isinstance(midi, (list, tuple)):
            for j, mm in enumerate(midi):
                seq.append([round(s * step_s + j * strum, 5), round(du * step_s * gate, 5), int(mm),
                            round(vel * (1.0 - 0.03 * (len(midi) - 1 - j)), 3)])
        else:
            seq.append([round(s * step_s, 5), round(du * step_s * gate, 5), int(midi), vel])
    tr = ctx.tr
    macro = {"tone": round(0.3 + 0.45 * tr.style.brightness, 2), "width": width}
    if inst[0] == "keys" and inst[1] == "rhodes":
        # the tine piano has no width of its own: its stereo is the suitcase vibrato, one channel swelling as the
        # other fades, so a wider image is a deeper vibrato.  Half the width over its own goes into the depth: the
        # chords swing 7.6 dB between the channels instead of 5.2, a melody 6.2, and the pulse stays a gentle one
        macro["motion"] = round(0.5 + 0.5 * (width - 0.5), 2)
        if tr.keys_pack:
            # this track plays its tine piano from the recorded electric piano: the same phrase, levelled against
            # the modelled one, which it still is where the pack has gone since (sampkeys.phrase)
            return spec("sampkeys:phrase", patch="wurli", notes=seq, dur=round(bars * ctx.bar_s, 5),
                        seed=tr.seed % 71 if seed is None else int(seed), macro=macro, pack=tr.keys_pack)
    extra = {}
    builder = inst[0]
    if inst == ("leads", "vox") and "vocals" in T.GENERATIVE:
        extra["vowels"] = _sing(ctx, notes, seq)
        if line or tr.singer:
            if repeat > 0:
                extra["vowels"][repeat] = extra["vowels"][repeat - 1]
            extra["takes"] = (_line_takes(ctx, seq, repeat) if line else
                              _vocal_takes(ctx, seq, extra["vowels"], low, repeat))
            builder = "cuts"
    return spec(f"{builder}:phrase", patch=inst[1], notes=seq, dur=round(bars * ctx.bar_s, 5),
                seed=tr.seed % 71 if seed is None else int(seed), macro=macro, **extra)


def _scheme(tr: Track, sec: Sec) -> list:
    allowed = H.ENERGY_LAYERS[sec.level]["phrase"] or ["statement_tail"]
    by = {s["id"]: s["slots"] for s in H.PHRASE_SCHEMES}
    for sid in tr.scheme:
        if sid in allowed:
            return by[sid]
    return by["statement_tail"]


def _backing(tr: Track, sec: Sec, sb: int, harm, used: float, lead: bool) -> tuple:
    """What the chords and the arpeggio play in section bar ``sb`` beside a lead of ``used`` onsets a bar
    (``lead``: is there one) -> (chord hits, their phrase seed or None, arpeggio notes), each list empty
    where that part does not play: switched off by the section, over the bar's budget of tonal onsets, or a
    sampled chord that cannot voice this one. The one place that decides it, for the writer (``write_keys``)
    and for the lead that asks whether it may rest (``_others_carry``)."""
    role = sec.role
    on = sec.on["keys"]
    lay = H.ENERGY_LAYERS[sec.level]
    budget = lay["tonal_onsets_per_bar_max"]
    main = role in ("main_a", "main_b", "main_c")
    hits, pseed, notes = [], None, []

    # comping
    comp_on = lay["keys"] and (main or role == "build_b") and \
        (on >= 1.0 or tr.feature == "comp") and (tr.feature == "comp" or tr.style.jazz >= 0.5 or sec.level >= 4)
    if comp_on:
        pat = tr.comp_alt if (sb // 8) % 2 == 1 and tr.comp_alt is not None else tr.comp_pat
        if pat is not None and used + len(pat["hits"]) / pat["bars"] <= budget:
            pbar = sb % pat["bars"]
            i, _bic, _cb = harm.at(sb)
            voicing = harm.keys[i]
            hits = [(s - pbar * 16, du, list(n), vel) for s, du, n, vel in H.comp_to_midi(pat, voicing)
                    if pbar * 16 <= s < pbar * 16 + 16]
            hits = [(s, min(du, 16 - s), [_fit_range(x, *tr.comp) for x in n], round(vel * 0.9, 3)) for s, du, n, vel in hits]
            if tr.comp[1] == "stab":
                # one key is a whole chord here: play the pattern's rhythm on the one key that gives this chord
                sk = _stab_key(tr, harm, i)
                hits = [(s, du, [sk[1]], vel) for s, du, _n, vel in hits] if sk else []
                pseed = (tr.seed % 11) * len(_STAB_MEMORY) + sk[0] if sk else None
            used += len(hits)

    # arpeggio
    lo_n, hi_n = lay["arp_npb"]
    arp_ok = role in ("intro", "build", "build_b") or main or \
        (role == "breakdown" and tr.feature == "arp") or (role == "outro" and sb < 8)
    if role == "intro" and tr.feature != "arp" and tr.topline is not None:
        arp_ok = sb >= 8
    if main and tr.feature != "arp" and sec.level < 4:
        arp_ok = False
    if on < 1.0 and tr.feature != "arp" and role not in ("intro", "outro"):
        arp_ok = False
    if tr.feature == "comp" and not comp_on and not lead and main:
        arp_ok = True                 # too quiet a section for the chords: their track keeps its low arpeggio
    if arp_ok and hi_n > 0:
        pat = tr.arp_hi if (sec.level >= 3 and lo_n >= 4 and not lead) else tr.arp_lo
        if pat is not None and used + len(pat["notes"]) / pat["bars"] <= budget + 2:
            pbar = sb % pat["bars"]
            i, _bic, _cb = harm.at(sb)
            ch = (harm.chords[i][0], harm.chords[i][1])
            up = 12 if tr.arp_voice == "bell" else 0
            notes = [(s - pbar * 16, du, _fit_range(n + up, *tr.arp_inst), round(vel * 0.92, 3))
                     for s, du, n, vel in H.arp_to_midi(pat, harm.key_pc, ch) if pbar * 16 <= s < pbar * 16 + 16]
    return hits, pseed, notes


def _others_carry(ctx: Ctx, harm, k: int) -> bool:
    """Do the chords or the arpeggio carry 8-bar block ``k`` of this section while the lead rests? They do
    when one of them sounds in every bar of it, as ``write_keys`` will write them then (``_backing``)."""
    tr, sec = ctx.tr, ctx.sec

    def find():
        for sb in range(8 * k, min(sec.bars, 8 * k + 8)):
            hits, _seed, notes = _backing(tr, sec, sb, harm, 0.0, False)
            if not (hits or notes):
                return False
        return True

    return _memo(tr, ("carry", sec.index, k, ctx.cap), find)


def _lead_plan(ctx: Ctx, harm):
    """What the lead plays in the 2-bar slot that contains this bar -> (cell, voice, inst, start_sb, level)
    or None. A 1-bar cell sits in the first bar of its slot; fills sit in the second.

    A track with a plan (``Track.blocks``) develops its themes in 8-bar blocks through its main sections: the
    first slot of a block states the block's theme as written, a primed block plays one variation of it in its
    later slots, a statement over other chords than the theme's own moves as a whole by a scale step or two
    where that suits them better, and in a block marked "R" the lead rests if the chords or the arpeggio
    carry the block. Tracks without a plan, and written 4-bar hooks, take the phrase scheme below."""
    tr, sec = ctx.tr, ctx.sec
    role = sec.role
    on = sec.on["keys"]
    if tr.hook is None or on <= 0.0:
        return None
    sb = ctx.sb
    hook, answer = tr.hook, tr.answer or tr.hook
    slot_start = sb - sb % 2
    rng = rng_for("lead", tr.seed, tr.index, sec.index, slot_start)
    if role == "outro":
        return None
    if role == "intro":
        top = tr.topline
        if top is None or tr.feature == "arp":
            return None
        if sb % max(8, top["bars"] * 2) == (4 if sec.bars >= 16 else 0):
            return top, "pad_top", tr.top_inst, sb, 0.7
        return None
    if role in ("build", "build_b"):
        every = 4 if role == "build" else 2
        if sb % every != 0:
            return None
        teaser = dict(hook)
        teaser["clip"] = 1                       # the whole hook is realised, its first bar is played
        return teaser, tr.hook_voice, tr.hook_inst, sb, 0.7
    if role == "breakdown":
        if hook["bars"] == 4 and sb % 8 == 0 and tr.hook_voice in ("flute", "lead"):
            return hook, tr.hook_voice, tr.hook_inst, sb, 0.75
        if tr.topline is not None and sb % max(4, tr.topline["bars"] * (2 if tr.topline["bars"] < 4 else 1)) == 0:
            return tr.topline, "pad_top", tr.top_inst, sb, 0.8
        return None
    if tr.blocks and hook["bars"] != 4:
        # main sections of a planned track: the block's own scheme (8 bars = four 2-bar slots)
        if on < 1.0 and tr.feature != "hook":
            return None
        k = sb // 8
        lab, slots, hook, later, answer = _memo(tr, ("block", sec.index, k), lambda: M.block(tr, sec.index, k))
        if lab == "R" and _others_carry(ctx, harm, k):
            return None
        if on < 1.0:
            slots = ("hook", "rest", "answer", "rest")
        if role == "main_c":
            slots = tuple("answer" if s == "hook" else s for s in slots)
        slot = (sb % 8) // 2
        kind = slots[slot]
        if kind == "rest":
            return None
        first = sb % 2 == 0
        if kind == "fill":
            return None if first or tr.fill is None else (tr.fill, tr.hook_voice, tr.hook_inst, sb, 0.85)
        is_answer = kind.startswith("answer")
        cell = answer if is_answer else (hook if slot == 0 else later)
        voice, inst = (tr.answer_voice, tr.answer_inst) if is_answer else (tr.hook_voice, tr.hook_inst)
        if role == "main_c":
            # the thinned form of a phrase is one for the whole track: it comes back as it was
            full = cell
            cell = _memo(tr, ("thin", full["id"], tuple(full["notes"])), lambda: M.vary(
                full, rng_for("motif.vary", tr.seed, tr.index, "thin", full["id"]), "thin"))
        elif kind.endswith("_var"):
            cell = M.vary(cell, rng_for("motif.vary", tr.seed, tr.index, sec.index, k, slot))
        if slot:
            w = harm.written
            cell = M.follow(cell, [w[harm.at(min(sec.bars - 1, slot_start + b))[0]] for b in range(cell["bars"])],
                            [w[harm.at(b)[0]] for b in range(cell["bars"])])
        if cell["bars"] == 2:
            return (cell, voice, inst, sb, 1.0) if first else None
        # 1-bar cell: first bar always; repeated in the second bar of busy sections
        if first or (sec.level >= 3 and float(rng.random()) < 0.5):
            return cell, voice, inst, sb, 1.0 if first else 0.85
        return None
    # main sections: the phrase scheme (8 bars = four 2-bar slots)
    slots = _scheme(tr, sec)
    if on < 1.0 and tr.feature != "hook":
        return None
    if on < 1.0:
        slots = ["hook", "rest", "answer", "rest"]
    if role == "main_c":
        slots = ["answer" if s == "hook" else s for s in slots]
    if hook["bars"] == 4:
        k = (sb % 8) // 4
        if sb % 4 != 0:
            return None
        if k == 0:
            cell, voice, inst = hook, tr.hook_voice, tr.hook_inst
        else:
            if slots[2] == "rest" or (tr.answer is None):
                return None
            cell, voice, inst = answer, tr.answer_voice, tr.answer_inst
            if cell["bars"] != 4:
                return None
        return cell, voice, inst, sb, 1.0
    kind = slots[(sb % 8) // 2]
    if kind == "rest":
        return None
    first = sb % 2 == 0
    if kind == "fill":
        if first or tr.fill is None:
            return None
        return tr.fill, tr.hook_voice, tr.hook_inst, sb, 0.85
    is_answer = kind.startswith("answer")
    cell = answer if is_answer else hook
    voice, inst = (tr.answer_voice, tr.answer_inst) if is_answer else (tr.hook_voice, tr.hook_inst)
    var = kind.endswith("_var") or (role == "main_b" and not is_answer and (sb % 8) >= 4) or role == "main_c"
    if var:
        op = "thin_out" if role == "main_c" else _pick_op(rng, hook=not is_answer)
        cell = _vary(cell, op, rng)
    if cell["bars"] == 2:
        if not first:
            return None
        return cell, voice, inst, sb, 1.0
    # 1-bar cell: first bar always; repeated in the second bar of busy sections
    if first or (sec.level >= 3 and float(rng.random()) < 0.5):
        return cell, voice, inst, sb, 1.0 if first else 0.85
    return None


def write_keys(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    on = sec.on["keys"]
    if on <= 0.0:
        return
    harm = tr.harm(sec.role, ctx.cap)
    e = sec.e
    sb = ctx.sb
    half = 1.0 if on >= 1.0 else 0.55
    trim = _trim("keys", e) * half
    send = (0.10 + 0.14 * tr.style.space) * db(SB.curve(EM["reverb"]["pad_keys_send_db"], e) + 8.0)
    lp = _ramp(sec.auto.get("break_lp", SB.curve(EM["break_lp_hz"], e)), min(sb, sec.bars - 1), sec.bars)
    if sec.on["bass"] <= 0.0 and sec.on["breaks"] > 0.0 and min(lp) >= _PAD_BREAK_LP:
        send *= 0.5          # drums with nothing under them: the keys' rooms stay behind the drums, not beside them
    used = 0.0
    m = ctx.marks
    step_s = ctx.step_s

    # lead: hook / answer / fill / top line
    plan = None
    for back in range(0, 4):
        if sb - back < 0:
            break
        sub = Ctx(tr, ctx.deck, ctx.local - back, sec, sb - back, ctx.bpm, ctx.mood, ctx.bank, cap=ctx.cap)
        p = _lead_plan(sub, harm)
        if p is not None and back < int(p[0].get("clip", p[0]["bars"])):
            plan = (p, back)
            break
    if plan is not None:
        (cell, voice, inst, start, lv), back = plan
        n_bars = int(cell.get("clip", cell["bars"]))
        notes = _memo(tr, ("lead", sec.index, start, ctx.cap, cell["id"], n_bars, tuple(cell["notes"])),
                      lambda: _realise(ctx, cell, harm, start, voice, inst))
        # The backing follows the written density, even if the singer cuts a note in two.
        used = len(notes) / max(1, n_bars)
        low = False
        repeat = -1
        # Trade one melodic reply for a cut-up line. The first statement belongs to
        # the original instrument. All pitches and gates have already met the chords.
        line = (bool(tr.line) and ctx.mood != "focus" and sec.role in M.MAIN and sec.on["breaks"] > 0
                and start % (8 if ctx.mood == "rave" else 16) == 4 and len(notes) >= 2)
        if line:
            voice, inst = "vox", ("leads", "vox")
            centre = sum(n[2] for n in notes) / len(notes)
            shift = 12 * round((62 - centre) / 12)
            notes = [(s, d, pitch + shift, v) for s, d, pitch, v in notes]
            notes, repeat = _vocal_break(ctx, start, n_bars, notes)
        elif notes and tr.singer and inst == ("leads", "vox") and "vocals" in T.GENERATIVE:
            # Every other eight bars, pass the entire reply to the lower singer if it fits.
            if cell.get("role") == "answer" and start // 8 % 2:
                for down in (12, 24):
                    if all(48 <= pitch - down <= 64 for _, _, pitch, _ in notes):
                        notes = [(s, d, pitch - down, v) for s, d, pitch, v in notes]
                        low = True
                        break
            notes, repeat = _vocal_break(ctx, start, n_bars, notes)
        if m is not None:
            for s, du, midi, vel in notes:
                if back * 16 <= s < back * 16 + 16:
                    m.lead.append(((s - back * 16) / 4.0, H.midi_hz(midi), vel))
        if back == 0:
            top = voice == "pad_top"
            gate = 1.0 if inst[0] != "mallets" else 1.0
            sp = _phrase_spec(ctx, inst, notes, n_bars, gate, low=low, repeat=repeat, line=line)
            if sp is not None:
                g = (G["topline"] if top else G["hook"]) * trim * lv * _ptrim(inst)
                ctx.add("lead", 0.0, sp, g, pan=0.08 if top else -0.06, space=min(0.9, send * (2.2 if top else 1.3)),
                        echo=0.0 if top else (0.16 + 0.2 * tr.style.space) * (1.0 if inst[0] == "mallets" else 0.6))

    # comping and arpeggio
    hits, pseed, notes = _backing(tr, sec, sb, harm, used, plan is not None)
    # Two decks in a blend have room for one backing part per deck.
    if ctx.cap is not None and hits and notes and "groove" in T.GENERATIVE:
        if tr.feature == "arp":
            hits = []
        else:
            notes = []
    if hits:
        strum = 0.006 if tr.comp[1] in ("rhodes", "piano", "dx_ep") else 0.0
        sp = _phrase_spec(ctx, tr.comp, hits, 1, 0.96, strum, pseed, width=0.8)
        ctx.add("lead", 0.0, sp, G["comp"] * trim * _ptrim(tr.comp) * (0.8 if plan is not None else 1.0), pan=0.18,
                space=min(0.9, send), echo=0.05)
        if m is not None and plan is None:
            for s, du, n, vel in hits:
                m.lead.append((s / 4.0, H.midi_hz(n[-1]), vel * 0.7))
    if notes:
        sp = _phrase_spec(ctx, tr.arp_inst, notes, 1, 0.9, width=0.8)
        quiet = 0.7 if plan is not None else 1.0
        ctx.add("lead", 0.0, sp, G["arp"] * trim * _ptrim(tr.arp_inst) * quiet, pan=tr.wide_arp, space=min(0.9, send * 1.2),
                echo=0.32 + 0.3 * tr.style.space)
        if m is not None and plan is None:
            for s, du, n, vel in notes:
                m.lead.append((s / 4.0, H.midi_hz(n), vel * 0.8))


# ----------------------------------------------------------------------------- atmosphere and effects

_NATURE = {
    "forest": ("birds", "chimes"), "rain": ("drops", "thunder"), "underwater": ("sonar", "drops"),
    "space": ("sonar", "chimes"), "night": ("chimes", "birds"), "surf": ("whoosh", "chimes"),
    "city": ("whoosh", "sonar"), "wind": ("whoosh", "chimes"), "vinyl": ("chimes",), "hiss": ("chimes",),
}


# beds whose top end is steady, and the gain that puts their 5-10 kHz band at the same level.  G["surface"] keeps
# that level well under the hits of the break: the top end rests on it between the hits, and the gaps between them
# stay open, as they are on a record
_SURFACE = {"rain": 0.25, "surf": 0.33, "vinyl": 0.35, "hiss": 0.13}

# A track steps through four takes at its landings. Generated forms sometimes skip a
# landing for several tracks, so give impacts six banks to rotate through.
# Keep the old three for build effects and for replay of the written arrangements.
_SHOT_TAKES = 4
_SHOT_SETS = 6


def _long_low_note(ctx: Ctx) -> bool:
    """Does the bass line open this bar with a long low note? (A sub drop on top of it would swell the
    first beat and beat against the note where the glide crosses its pitch.)"""
    harm = ctx.tr.harm(ctx.sec.role, ctx.cap)
    if harm.at(ctx.sb)[1] % 2 and not ctx.entry:
        # the second bar of the tile begun in the bar before, with what it holds over the bar line
        tile = _bass_tile(ctx, harm, ctx.sb - 1)
        notes = [(max(0, s0 - 16), s0 + ln - max(s0, 16), m) for s0, ln, m, *_ in (tile[0] if tile else ())
                 if s0 + ln > 16]
    else:
        tile = _bass_tile(ctx, harm, ctx.sb)
        notes = [n[:3] for n in tile[0]] if tile else []
    if not notes:
        return False
    s0, end, midi = notes[0]
    if s0 != 0 or H.midi_hz(midi) >= 100.0:
        return False
    for st, ln, m in notes[1:]:
        if m != midi or st > end:
            break
        end = st + ln                # the same low note struck again without a gap
    return end >= 4


def write_fx(ctx: Ctx) -> None:
    tr, sec = ctx.tr, ctx.sec
    e = sec.e
    bar_s = ctx.bar_s
    m = ctx.marks
    on = sec.on["atmos"]
    sp_long = 0.35 + 0.3 * tr.style.space
    # bed: overlapping eight-bar pieces of a 16 s loop.  Under a full-level break a steady bed never falls
    # below the level of a record's own surface: it is what the top end rests on between the hits.
    if ctx.sb % 8 == 0 or ctx.entry:
        bars = min(8 - ctx.sb % 8, sec.bars - ctx.sb)
        beds = {}
        if on > 0.0:
            beds[tr.bed] = G["bed"] * (1.0 if on >= 1.0 else 0.55) * _trim("atmos", e) * (0.45 + 0.9 * tr.style.nature)
        if sec.on["breaks"] >= 1.0 and sec.chops:
            kind = tr.bed if tr.bed in _SURFACE else "vinyl"
            beds[kind] = max(beds.get(kind, 0.0), G["surface"] * _SURFACE[kind])
        fade = 2.5
        dur = min(15.8, bars * bar_s + fade)
        # the five takes one after another, each time from another point of the loop, and every track of the set
        # (they share its seed) between the points of the one before: no pop of the surface comes back on the
        # same beat, in this track or in the next
        take = (tr.seed + 2 * tr.index + ctx.local // 8) % 5
        off = (16.0 - dur) * ((0.618 * (ctx.local // 40) + 0.045 * tr.index) % 1.0)
        for kind, lvl in beds.items():
            if bars <= 0:
                break
            sp = spec("atmos:bed", _persist=True, kind=kind, dur=16.0, seed=take)
            ctx.add("fx", 0.0, sp, lvl, dur=dur, fade_in=min(fade, 0.4 * dur), fade_out=fade, offset=round(off, 4))
        # small sounds of the place, in the quiet sections
    if on > 0.0 and sec.level <= 1 and ctx.sb % 4 == 2:
        r = ctx.rng("nature", ctx.local)
        if float(r.random()) < 0.5 * tr.style.nature + 0.1:
            kinds = _NATURE.get(tr.bed, ("chimes",))
            kind = kinds[int(r.integers(len(kinds)))]
            dur = {"thunder": 5.0, "birds": 3.5, "drops": 3.0, "chimes": 4.0, "sonar": 3.5, "whoosh": 2.5}.get(kind, 3.0)
            sp = spec("sfx:shot", kind=kind, dur=dur, seed=int(r.integers(6)), tune=float((tr.tonic % 12) * 100))
            ctx.add("fx", float(r.integers(0, 3)), sp, G["shot"] * (0.5 + 0.6 * tr.style.nature),
                    pan=float(r.uniform(-0.5, 0.5)), space=sp_long, echo=0.25 if kind in ("chimes", "sonar", "drops") else 0.0)
            if m is not None:
                m.fx.append((0.0, 0.3))
    if ctx.quiet:
        return
    d = ctx.devs
    tune = float((tr.tonic % 12) * 100)

    def sub_drop_places() -> tuple:
        """Bars on which the track's own sections drop the sub: the first bar of a section with bass after one
        that ends with a sub drop, unless the bass line opens that bar with a long low note."""
        return tuple(s.start for p, s in zip(tr.secs, tr.secs[1:])
                     if "sub_drop" in p.out and s.on["bass"] > 0.0
                     and not _long_low_note(Ctx(tr, ctx.deck, s.start, s, 0, ctx.bpm, ctx.mood, ctx.bank)))

    def impact_places() -> tuple:
        """Bars on which the track's own sections land an impact: the first bar of a section with bass after one
        that ends with an impact."""
        return tuple(s.start for p, s in zip(tr.secs, tr.secs[1:]) if "impact" in p.out and s.on["bass"] > 0.0)

    def take(kind: str, land: int) -> int:
        """The take of a shot that lands on bar ``land`` of the track: in this track's set, the one after the
        take of the place before it where such a shot can land (the plan is drawn bar by bar from the track
        alone, so it counts these places, not the shots heard)."""
        groups = _SHOT_SETS if kind == "impact" and "form" in T.GENERATIVE else 3
        cycle, group = divmod(tr.index, groups)
        offset = 0
        if kind == "impact":
            # Counted where they sound, as the sub drops are: every drop cue counted as a place put two impacts
            # heard one after the other on the same take whenever the cues the track did not come in on lay
            # between them. The impacts of the sections are counted; one that lands anywhere else (the
            # hand-over's, on the cue the track comes in on or 16 bars after it, or one asked for) takes the one
            # three after the place before it: not that place's take, nor the next two places', so the first
            # three impacts heard from a track that comes in on one are three takes.
            at = _memo(tr, ("impacts",), impact_places)
            if land not in at:
                offset = 2
        elif kind == "sub_drop":
            # A track comes in on one of its cues only, and a section's sub drop sounds only where it is not left
            # out, so counting every cue and every section end would put two sub drops heard one after the other
            # on the same take whenever three such places lie unused between them. The sub drops of the sections
            # are counted where they sound; one that lands anywhere else (the hand-over's, on the cue the track
            # comes in on, or one asked for) takes the one two after the place before it, which is neither the
            # take before it nor the one after it.
            at = _memo(tr, ("sub_drops",), sub_drop_places)
            if land not in at:
                offset = 1
        else:
            drops = {c for c, k in tr.cue_in if k == "drop"}
            at = {s.end for s in tr.secs if {"riser_4", "riser_8"} & set(s.out)} | {c for c, _k in tr.cue_out} | drops
        n = sum(1 for b in at if b < land)
        return _SHOT_TAKES * group + (tr.seed + cycle + n + offset) % _SHOT_TAKES

    for name, n_bars in (("riser_4", 4), ("riser_8", 8)):
        r = d.get(name, 0)
        if r and (r == n_bars or (ctx.sb == 0 and r < n_bars) or (ctx.entry and r < n_bars)):
            dur = r * bar_s
            kind = "tone_riser" if (tr.index + sec.index) % 3 == 0 else "riser"
            sp = spec("sfx:shot", kind=kind, dur=round(dur, 3), seed=take("riser", ctx.local + r), tune=tune)
            ctx.add("fx", 0.0, sp, G["riser"] * (1.0 if name == "riser_8" else 0.85), space=sp_long * 0.5)
            if m is not None:
                m.fx.append((0.0, 0.5))
    for name, n_bars in (("rev_cym_1", 1), ("rev_cym_2", 2)):
        if d.get(name, 0) == n_bars or (d.get(name, 0) and ctx.entry and d.get(name, 0) < n_bars):
            r = d[name]
            dur = r * bar_s - ctx.step_s
            seed = (tr.seed + sec.index) % 4
            if tr.pickup[:2] == (sec.index, name) and sec.bars - ctx.sb == n_bars:
                sp = spec("cuts:pickup", dur=round(dur, 3), seed=seed, clip=tr.pickup[2:4],
                          steps=16 * r - 1, pattern=tr.pickup[4])
            else:
                sp = spec("sfx:shot", kind="revcym", dur=round(dur, 3), seed=seed)
            ctx.add("fx", 0.0, sp, G["revcym"], pan=0.0, space=db(-12.0))
            if m is not None:
                m.fx.append((0.0, 0.4))
    if d.get("delay_throw", 0) == 1:
        bsp = break_spec(tr.brk)
        b = ctx.opt(bsp)
        if isinstance(b, dict):
            info = break_info(bsp, b)
            t = next((i for i in range(16) if info.roles[i] == "S"), 4)
            ctx.add("fx", 3.0, bsp, G["break"] * 0.5, offset=info.starts[t] / SR,
                    dur=min(2 * ctx.step_s, (info.starts[t + 2] - info.starts[t]) / SR), echo=1.0, space=0.2)
    if "impact" in ctx.land and EM["moods"][ctx.mood]["impacts"]:
        sp = spec("sfx:shot", kind="impact", dur=2.0, seed=take("impact", ctx.local), tune=tune)
        ctx.add("fx", 0.0, sp, G["impact"], space=0.25)
        if m is not None:
            m.fx.append((0.0, 1.0))
    if "sub_drop" in ctx.land and sec.on["bass"] > 0.0 and not _long_low_note(ctx):
        # a sine has nothing else to vary: the takes of a sub drop start higher or lower (18 to 25 semitones
        # above the note they land on, 93 to 138 Hz in C) and are driven a little harder or softer
        k = take("sub_drop", ctx.local)
        # A long bass note can keep the sub drop out for several tracks. Walk the
        # same range of pitch and drive in 32 steps, jumping 13 (coprime to 32)
        # each track so neighbours are well apart, even after a few skipped drops.
        group, stroke = divmod(k, _SHOT_TAKES)
        position = (13 * tr.index % 32) / 31 if "form" in T.GENERATIVE else group / 2
        mc = {"motion": round(0.32 + 0.1 * stroke + 0.06 * position, 3),
              "drive": round(0.4 + 0.2 * position, 2)}
        sp = spec("sfx:shot", kind="subdrop", dur=round(min(2.5, bar_s), 3), seed=0, tune=tune, macro=mc)
        ctx.add("fx", 0.0, sp, G["subdrop"])
        if m is not None:
            m.fx.append((0.0, 0.8))
    if ctx.fill == "drop":
        sp = spec("sfx:shot", kind="revcym", dur=round(bar_s - ctx.step_s, 3), seed=tr.seed % 4)
        ctx.add("fx", 0.0, sp, G["revcym"] * 1.1, space=db(-12.0))


# ----------------------------------------------------------------------------- buses

_BASS_OPEN = {"upright": 5.0, "fm": 3.0, "reese": 4.0}
# The light line on the reese (_LIGHT_REESE_BODY) opens it three times, not four: in a calm groove its saws at
# 250-400 Hz sit on the body of the breaks and the pads. Never under 300 Hz, where the saws would be filtered away and
# the line would play as the sub it stands in for.
_LIGHT_REESE_OPEN = (3.0, 300.0)
# The kick's energy trim (stylebook) lifts the layer kick by up to 1.6 dB in the calmer grooves over this curve, where
# it would otherwise sit about 10 dB under a held bass at 30-90 Hz. A sheet that reaches its tail at once and holds it
# (glide_fast: 4.5 dB more at 30-90 Hz over its first 120 ms than the other sheets) stands within about 3 dB of the
# bass there already, and its bus gives the lift back.
_KICK_UNLIFTED_DB = [(0.45, -3.0), (0.7, -1.0), (0.85, 0.0), (1.0, 0.0)]
_KICK_LEADS = ("glide_fast",)


def _ramp(val, k: int, n: int) -> tuple[float, float]:
    """A section automation value (static or (start, end) over ``n`` bars) for bar ``k``."""
    if isinstance(val, (tuple, list)):
        a, b = float(val[0]), float(val[1])
        f0, f1 = k / n, (k + 1) / n
        return a * (b / a) ** f0, a * (b / a) ** f1
    return float(val), float(val)


def _dev_ramp(name: str, key: str, r: int):
    row = SB.TRANSITIONS[name]["auto"].get(key, {})
    v = row.get(f"-{r}") if isinstance(row, dict) else None
    return (float(v[0]), float(v[1])) if v else None


def _kick_steer(tr: Track, e: float) -> float:
    """Gain of the kick bus: 1, or for a kick that leads its bass already, what takes the energy lift back."""
    if tr.kick.get("sheet") not in _KICK_LEADS:
        return 1.0
    return db(min(0.0, SB.curve(_KICK_UNLIFTED_DB, e) - SB.curve(EM["stem_trim_db"]["kick"], e)))


def _own_low(hz: float) -> float:
    """High-pass of a break that plays without the kick layer.  Its own kick is all the low end there
    is, so the song book's filter moves reach a third as deep and rest at 45 Hz."""
    return 45.0 + 0.3 * max(0.0, hz - 100.0)


def track_buses(ctx: Ctx, irs: dict) -> dict:
    """Bus settings of this track's seven stems for this bar -> {stem: Bus}."""
    tr, sec = ctx.tr, ctx.sec
    e = sec.e
    d = ctx.devs
    n = min(sec.bars, 1 << 12)
    k = min(ctx.sb, n - 1)
    out = {}

    # drums
    hp = _ramp(sec.auto["break_hp"], k, n) if "break_hp" in sec.auto else None
    if hp is None:
        v = SB.curve(EM["break_hp_hz"], e)
        hp = (v, v)
    if sec.on["kick"] > 0.0:
        hp = (max(hp[0], 70.0), max(hp[1], 70.0))
    else:
        hp = (_own_low(hp[0]), _own_low(hp[1]))
    lp = _ramp(sec.auto["break_lp"], k, n) if "break_lp" in sec.auto else None
    if lp is None:
        v = SB.curve(EM["break_lp_hz"], e)
        lp = (v, v)
    q = 0.8
    for name, key in (("lp_open_8", "break_lp_hz"), ("lp_close_4", "break_lp_hz")):
        r = d.get(name, 0)
        if r and "break_lp" not in sec.auto:
            v = _dev_ramp(name, key, r)
            if not v:
                continue
            if name == "lp_close_4":
                # a filter that closes never opens first: it takes over once it is below the section's own
                if v[1] < lp[1]:
                    q = 1.2
                lp = (min(lp[0], v[0]), min(lp[1], v[1]))
            else:
                lp, q = v, 1.2
    for name in ("snare_build", "hp_rise_8"):
        r = d.get(name, 0)
        if r:
            v = _dev_ramp(name, "drums_hp_hz", r)
            if v:
                hp = (max(hp[0], v[0]), max(hp[1], v[1]))
    mute = ()
    gain = (1.0, 1.0)
    if d.get("dropout_1beat", 0) == 1 or ctx.fill == "drop":
        mute = ((3.0, 4.0),)
    if d.get("dropout_half", 0) == 1:
        mute = ((2.0, 4.0),)
    if d.get("dropout_1bar", 0) == 1:
        gain = (0.0, 0.0)
    out["breaks"] = Bus(gain=gain, lp=lp if min(lp) < 17500.0 else None, hp=hp, q=q, space=irs["room"], mute=mute)
    top_hp = 300.0 * 2.0 ** (0.33 * math.sin(0.785 * (ctx.local // 8) + tr.seed % 7))
    top_hp = max(250.0, min(900.0, top_hp)) if sec.on["breaks"] > 0.0 else 180.0
    out["grit"] = Bus(gain=gain, lp=lp if min(lp) < 9000.0 else None, hp=(max(top_hp, hp[0]), max(top_hp, hp[1])),
                      q=0.8, space=irs["plate"], echo=irs["echo"], mute=mute)

    # low end
    lmute, lgain = mute, gain
    if d.get("bass_out_1bar", 0) == 1:
        lgain = (0.0, 0.0)
    ks = _kick_steer(tr, e)
    out["kick"] = Bus(gain=(lgain[0] * ks, lgain[1] * ks), mute=lmute)
    pat = bass_pattern(tr, sec, ctx.sb)
    patch = _line_patch(tr, sec, pat) if pat else "sub"
    blp = _ramp(sec.auto["bass_lp"], k, n) if "bass_lp" in sec.auto else None
    if blp is None:
        v = SB.curve(EM["bass"]["lp_hz"], e)
        blp = (v, v)
    mult, floor = _BASS_OPEN.get(patch, 1.0), 110.0
    if pat and patch == "reese" and tr.bass_patch.get(pat["id"], "sub") != "reese":
        mult, floor = _LIGHT_REESE_OPEN
    blp = (max(blp[0] * mult, floor), max(blp[1] * mult, floor))
    if sec.on["bass"] <= 0.0 and "bass_lp" not in sec.auto:
        # the bus holds the drone alone. Under a root at or below G1 it lets the 2nd and 3rd harmonics through, which
        # carry that root on small speakers; a higher root is heard itself and keeps the floor, which holds its
        # harmonics down. Where the next chord changes that, the filter moves over the chord's first bar, under
        # the new note's fade-in, rather than at the bar line.
        deep = [_drone_midi(ctx, b) <= _DEEP_ROOT for b in (max(0, ctx.sb - 1), ctx.sb)]
        blp = tuple(max(f, 300.0) if d else f for f, d in zip(blp, deep))
    out["bass"] = Bus(gain=lgain, lp=blp if min(blp) < 6000.0 else None, q=0.7, duck=0.25, mute=lmute)

    # music
    plp = _ramp(sec.auto["pad_lp"], k, n) if "pad_lp" in sec.auto else None
    if plp is None:
        v = SB.curve(EM["pad_lp_hz"], e)
        drift = [2.0 ** (0.26 * math.sin(0.3927 * (ctx.local + x) + 0.37 * (tr.seed % 17))) for x in (0, 1)]
        plp = (v * drift[0], v * drift[1])
    pg = (1.0, 1.0)
    r = d.get("pad_swell", 0)
    if r:
        v = SB.TRANSITIONS["pad_swell"]["auto"]["pad_db"].get(f"-{r}")
        if v:
            pg = (db(v[0]), db(v[1]))
    elif "pad_swell" in ctx.land:
        pg = (db(4.0), 1.0)
    out["pad"] = Bus(gain=pg, lp=plp if min(plp) < 15000.0 else None, q=0.75, space=irs["hall"])
    out["lead"] = Bus(space=irs["hall"], echo=irs["echo"], peak=_LEAD_PEAK_DB)
    out["fx"] = Bus(space=irs["long"], echo=irs["throw"])
    return out
