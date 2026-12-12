# SPDX-License-Identifier: AGPL-3.0-or-later
"""The composer: an endless DJ set, planned one bar at a time.

The set is a line of tracks on two decks. Each track is designed once (``tracks.design``) and
then asked, bar by bar, what it plays (``parts``); the composer's own job is the DJ's:

  * decide where the playing track will be left (one of its cue-out bars, picked so that the
    track gets the play time its mood asks for) and design the next one in a key that mixes;
  * pick a mixing recipe from the style book that suits the key distance, the tempo step and the
    mood, and line the two tracks up on it: the outgoing track's bass ends on the recipe's swap
    bar, the incoming track's cue lands on the recipe's entry bar, with its lead-in playing
    underneath;
  * turn the recipe's per-bar fader and filter curves into bus settings for both decks, feed the
    outgoing deck into the long echo or the big reverb where the recipe says so, and keep the
    tempo moving between the two tracks' tempi;
  * answer the performer: a new style or mood mixes a fresh track in within a few bars, a tempo
    change is walked to like a pitch fader, a fill or a drop is played on the next bar.

Planning is a pure function of the timeline, so the composer plans a few bars ahead without side
effects (``upcoming`` - the sound bank's workers render what those bars need) and then plans each
bar again for real when the renderer asks for it (``plan``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import harmony as H
from . import parts as P
from . import stylebook as SB
from .bank import Bank, Spec
from .core import rng_for
from .render import BarPlan, Bus, Marks, STEMS
from .styles import get_style, hold_tempo, style_key
from .tracks import Track, design, wchoice

_GROUP = {"breaks": "drums", "grit": "drums", "bass": "low", "kick": "low", "pad": "music", "lead": "music",
          "fx": "atmos"}
_SEND_STEMS = ("breaks", "grit", "pad", "lead")
# recipes whose tempo may jump at the entry bar (nothing with a beat plays across it)
_JUMP = ("echo_out_16", "cut_on_one_8", "ambient_wash_16", "reverb_freeze_cut_8")
# devices the style book describes in words for each recipe: (first bar, device, who)
_DJ_FX = {
    "blend32_bass_swap": ((16, "dropout_1beat", "AB"), (17, "crash", "B")),
    "blend16_quick": ((9, "crash", "B"),),
    "bass_tease_32": ((9, "crash", "B"), (17, "crash", "A"), (25, "crash", "B"), (25, "impact", "B")),
    "echo_out_16": ((9, "crash", "B"), (9, "sub_drop", "B")),
    "cut_on_one_8": ((5, "riser_4", "A"), (8, "rev_cym_1", "A"), (8, "dropout_1beat", "A"), (9, "crash", "B"),
                     (9, "impact", "B"), (9, "sub_drop", "B")),
    "double_drop_32": ((16, "bass_out_1bar", "AB"), (16, "dropout_1beat", "AB"), (17, "crash", "B"),
                       (17, "impact", "B"), (33, "crash", "B")),
    "breakdown_swap_16": ((13, "riser_4", "B"), (17, "crash", "B"), (17, "sub_drop", "B")),
}
# shots that build into a bar line, by the take they draw on: a deck plays one of a kind into a bar line
_BUILD_SHOTS = {"riser_4": "riser", "riser_8": "riser", "rev_cym_1": "revcym", "rev_cym_2": "revcym"}
_SOON = {"blend16_quick": 1.0, "hp_filter_out_16": 1.0, "echo_out_16": 0.8, "cut_on_one_8": 0.5,
         "reverb_freeze_cut_8": 0.25, "ambient_wash_16": 0.4}
_MIX_MEMORY = 24      # hand-overs of a mood over which its recipes keep the shares its weights give them
_MIX_PULL = 1.5       # ... and how hard: a recipe one hand-over behind its share weighs e^1.5 = 4.5 times as much


_SOLO_DRUMS_DB = 3.0
_FRESH_BARS = 8       # bars of a new track's first full section alone that the ride reads afresh (Marks.fresh)


def _heard(side: dict, i: int, on: dict) -> bool:
    """Is anything but the bed of a track up in bar ``i`` of a recipe? ``side`` = the recipe's curves for
    that track, ``on`` = what the track's own section plays there."""
    def lv(grp: str) -> float:
        row = side.get(grp) or ()
        return float(row[min(i, len(row) - 1)]) if len(row) else -99.0
    return (lv("drums") > -20.0 and on["breaks"] > 0.0) \
        or (lv("low") > -20.0 and (on["bass"] > 0.0 or on["kick"] > 0.0)) \
        or (lv("music") > -14.0 and (on["pad"] > 0.0 or on["keys"] > 0.0))


def _lin(db: float) -> float:
    return 0.0 if db <= -90.0 else 10.0 ** (db / 20.0)


def _crash(ev) -> bool:
    """A crash cymbal, struck or from a drum machine."""
    if ev.stem != "grit" or getattr(ev.src, "fn", "") not in ("cymbals:hit", "machines:hit"):
        return False
    kw = ev.src.kwargs()
    return kw.get("piece") == "crash" if ev.src.fn == "cymbals:hit" else kw.get("voice") == "cr"


def _beatless(rec: dict) -> bool:
    """A hand-over without a beat: the new track comes in under the old one with its drums and bass shut, while the
    old track's drums and bass are gone by the swap bar. Nothing but the two tracks' music is left up in it."""
    if int(rec["b_start"]) > int(rec.get("a_len", rec["bars"])):
        return False                       # the new track only comes in after the old one has gone
    swap = int(rec["swap_bar"]) - 1
    return all(max(rec["B"].get(grp) or [0.0]) <= -90.0 and max((rec["A"].get(grp) or [0.0])[swap:] or [0.0]) <= -90.0
               for grp in ("drums", "low"))


def _bare_pads(rec: dict) -> bool:
    """Does the recipe bring both tracks' music up in a bar in which it has shut both tracks' drums? Two pads in
    keys a note or more apart rub there wherever their chords differ, with nothing to cover it."""
    def at(side: str, grp: str, i: int) -> float:
        row = rec[side].get(grp) or [0.0]
        return float(row[min(i, len(row) - 1)])
    return any(at("A", "music", i) > -90.0 and at("B", "music", i) > -90.0
               and at("A", "drums", i) <= -90.0 and at("B", "drums", i) <= -90.0
               for i in range(int(rec.get("a_len", rec["bars"]))))


def _pads_change(rec: dict) -> int:
    """0-based bar over which the pads change hands when they may not share the air: the bar before the new track's
    music overtakes the old one's, and at the latest the bar before the swap."""
    a, b = rec["A"].get("music") or [], rec["B"].get("music") or []
    swap = int(rec["swap_bar"]) - 1
    over = next((k for k in range(1, min(len(a), len(b))) if b[k] > -90.0 and b[k] >= a[k]), swap)
    return min(swap, over) - 1


def _pick(rng, options: list) -> tuple:
    """The DJ's choice among (weight, recipe, out bar, cue, penalty factor, late factor) options: first the recipe,
    then where it happens. Each recipe enters with the best of its options, so that a recipe that accepts many cues is
    not picked more often than its mood weight says, while one whose options all come at a bad time stays unlikely.
    An option that leaves a hole in the set (penalty factor under 1) is the last resort, and within the recipe picked
    so is one past the mood's window (late factor under 1): the recipe's draw would otherwise let a late out bar win
    against the few in time more often than a draw over all options does."""
    options = [o for o in options if o[4] >= 1.0] or options
    best: dict[str, float] = {}
    for o in options:
        best[o[1]["id"]] = max(best.get(o[1]["id"], 0.0), o[0])
    rid = wchoice(rng, list(best), list(best.values()))
    mine = [o for o in options if o[1]["id"] == rid]
    mine = [o for o in mine if o[5] >= 1.0] or mine
    return wchoice(rng, mine, [o[0] for o in mine])


@dataclass(slots=True)
class Trans:
    rec: dict
    g0: int                  # global bar of the recipe's bar 1
    bars: int
    swap: int                # 0-based bar of the bass swap
    bstart: int              # 0-based bar at which the incoming track's cue lands
    a_len: int
    dist: int                # key distance between the two tracks
    bpm_a: float
    bpm_b: float


@dataclass(slots=True)
class Place:
    tr: Track
    g0: int                  # global bar at which local bar ``l0`` plays
    l0: int
    cue: int                 # local bar of the cue the track was mixed in on
    g1: int | None = None    # first global bar after the track has left the mix
    tin: Trans | None = None
    tout: Trans | None = None

    def local(self, g: int) -> int:
        return self.l0 + (g - self.g0)

    def glob(self, local: int) -> int:
        return self.g0 + (local - self.l0)

    def front_from(self) -> int:
        """Global bar from which this track is the one the listener follows."""
        return self.g0 if self.tin is None else self.tin.g0 + self.tin.swap


class Composer:
    LOOKAHEAD = 4

    def __init__(self, seed: int = 42, genre: str = "atmospheric", variant: int = 1, bpm: float | None = None,
                 start: str | int | None = None, bank: Bank | None = None):
        self.seed = int(seed)
        self.bank = bank if bank is not None else Bank(workers=0)
        self.genre = style_key(genre)
        self.variant = int(variant) % 3
        self.style, self.mood = get_style(self.genre, self.variant)
        self.bpm_user = hold_tempo(bpm)
        self.live = False                 # set by the live engine: optional sounds are never waited for
        self.missed: list[Spec] = []      # sounds the bar planned last had to do without: they were not ready
        self.bar = 0                      # next bar to be planned for real
        self.places: list[Place] = []
        self.hist: dict = {}
        self._ver = 0
        self._ahead: dict[int, tuple] = {}
        self._fills: dict[int, str] = {}
        self._retarget = ""               # "next": mix the next track in soon; "style": design it anew first
        self._bpm_at = -9                 # bar of the last change of the held tempo
        self._manual_step = 0.0
        self._warm: list[Spec] = []
        tr = design(0, self.seed, self.style, self.mood, None, self.hist, bpm=self.bpm_user)
        cue = 0
        if start == "drop":
            cue = next((b for b, k in tr.cue_in if k == "drop"), 0)
            l0 = cue
        elif isinstance(start, (int, float)) and not isinstance(start, bool):
            l0 = cue = max(0, min(tr.bars - 16, int(start)))
        else:
            l0 = -8 if tr.secs[0].on["breaks"] > 0.0 else 0     # a cold start never has to wait for a break
        self.places.append(Place(tr, 0, l0, cue))
        self._bpm_cur = self._nominal(0)
        self._warm_track(tr)

    # ------------------------------------------------------------------ controls
    def set_genre(self, genre: str, variant: int = 0) -> None:
        g, v = style_key(genre), int(variant) % 3
        if g == self.genre and v == self.variant:
            return
        self.genre, self.variant = g, v
        self.style, self.mood = get_style(g, v)
        self._retarget = "style"
        self._bump()

    def set_bpm(self, bpm: float | None) -> None:
        b = hold_tempo(bpm)
        if b == self.bpm_user:
            return
        self.bpm_user = b
        self._bpm_at = self.bar
        # Reach even a large slider move in four bars. Use the same increment
        # for look-ahead and playback, including when the hold is released.
        self._manual_step = math.ceil(abs(self._nominal(self.bar) - self._bpm_cur) * 250) / 1000
        # Until a break cut for the new tempo is ready, the one in use is played at the speed that
        # fits (parts.tempo_fit).  Renders asked for under the tempo before this one are dropped.
        old = [P.break_spec(d) for pl in self.places for d in (pl.tr.brk_pending, pl.tr.top_pending) if d]
        for pl in self.places:
            target = b if b is not None else pl.tr.bpm
            have = float(pl.tr.brk.get("bpm", target))
            pl.tr.brk_pending = None
            if abs(target - have) / max(1.0, have) > 0.035:
                pl.tr.brk_pending = dict(pl.tr.brk, bpm=float(round(target)))
            top = pl.tr.brk_top
            pl.tr.top_pending = None
            if top.get("name"):
                have = float(top.get("bpm", target))
                if abs(target - have) / max(1.0, have) > 0.035:
                    pl.tr.top_pending = dict(top, bpm=float(round(target)))
        new = {P.break_spec(d).key for pl in self.places for d in (pl.tr.brk_pending, pl.tr.top_pending) if d}
        self._cancel([sp for sp in old if sp.key not in new])
        self._bump()

    def fill(self, kind: str = "fill") -> None:
        g = self.bar
        if kind == "drop":
            self._fills[g] = "drop"
            self._fills[g + 1] = "land"
        elif kind == "build":
            self._fills[g] = "build"
        else:
            self._fills[g] = "fill"
        self._bump()

    def event(self, name: str, **kw) -> None:
        n = str(name or "").lower()
        if n in ("next", "next_track", "skip", "mix"):
            self._retarget = self._retarget or "next"
            self._bump()
        elif n in ("fill", "drop", "build"):
            self.fill(n)

    def _bump(self) -> None:
        self._ver += 1
        self._ahead.clear()

    def _cancel(self, specs: list) -> None:
        """Tell the bank that nobody waits for these sounds any more (a bank may not know how)."""
        drop = getattr(self.bank, "cancel", None)
        if specs and drop is not None:
            drop(specs)

    def _ready(self, sp: Spec) -> bool:
        """True if the sound can be played now (a sound that failed to build is not ready)."""
        ready = getattr(self.bank, "ready", None)
        return bool(ready(sp)) if ready is not None else bool(self.bank.have(sp))

    # ------------------------------------------------------------------ timeline
    def _warm_track(self, tr: Track) -> None:
        self._warm.append(P.break_spec(tr.brk))
        if tr.brk_top.get("name"):
            self._warm.append(P.break_spec(tr.brk_top))
        self._warm.extend(P.ir_specs(tr, tr.bpm if self.bpm_user is None else self.bpm_user).values())
        del self._warm[:-40]

    def _active(self, g: int) -> list[Place]:
        return [p for p in self.places if p.g0 <= g and (p.g1 is None or g < p.g1)]

    def _front(self, g: int) -> Place:
        best = self.places[0]
        for p in self.places:
            if p.front_from() <= g and (p.g1 is None or g < p.g1 or p is self.places[-1]):
                best = p
        return best

    def _trans_at(self, g: int) -> Trans | None:
        for p in self.places:
            t = p.tin
            if t is not None and t.g0 <= g < t.g0 + t.bars:
                return t
        return None

    def _nominal(self, g: int) -> float:
        if self.bpm_user is not None:
            return self.bpm_user
        t = self._trans_at(g)
        if t is not None:
            d = t.bpm_b - t.bpm_a
            i = g - t.g0
            cap = float(SB.STREAM_RULES["tempo"]["ramp_max_bpm_per_bar"]) * t.bars
            if abs(d) <= cap + 1e-9 and t.rec["id"] not in _JUMP:
                return t.bpm_a + d * (i + 1) / t.bars
            # a track that comes in on bar 1 (under the old one) takes the tempo over at the swap,
            # when the old track's drums have gone
            at = t.bstart or t.swap
            if abs(d) <= cap + 1e-9 and at > 0:
                return t.bpm_a + d * min(1.0, (i + 1) / at)
            return t.bpm_b if i >= at else t.bpm_a
        return self._front(g).tr.bpm

    def _bpm(self, g: int) -> float:
        """Follow track changes at 2 BPM per bar, with a faster ramp for listener moves."""
        cur = self._bpm_cur
        step = float(SB.STREAM_RULES["tempo"]["step_max_bpm"])
        for gg in range(self.bar, g + 1):
            want = self._nominal(gg)
            # the cut and the freeze bring the new track in on the bar after the recipe
            t = self._trans_at(gg) or self._trans_at(gg - 1)
            if self.bpm_user is None and t is not None and gg - t.g0 == (t.bstart or t.swap) \
                    and t.rec["id"] in _JUMP:
                cur = want
            else:
                limit = max(step, self._manual_step) if gg - self._bpm_at < 4 else step
                cur += max(-limit, min(limit, want - cur))
        return round(cur, 3)

    # -- choosing the next track and how to mix it in
    @staticmethod
    def _recipe_ok(rec: dict, dist: int, dbpm: float, b: Track, cue: int) -> bool:
        req = rec["requires"]
        if dbpm > float(req.get("bpm_delta_max", 99.0)) + 1e-6:
            return False
        rel = set(req.get("key_rel", ("any",)))
        maxd = 6 if "any" in rel else (2 if {"+2", "-2"} & rel else (1 if {"+7", "-7"} & rel else 0))
        if dist > maxd:
            return False
        kinds = req.get("b_first_type")
        if kinds and b.sec_at(cue)[0].kind not in kinds:
            return False
        # a recipe that cuts the old track while the new one plays on wants the new one's beat to go on past the
        # cut: a drop that ends there with it leaves the two breaks to stop together and the new drop unheard alone
        run = int(req.get("b_beat_bars", 0))
        if run and any(b.sec_at(min(b.bars - 1, cue + i))[0].on["breaks"] <= 0.0 for i in range(run)):
            return False
        return True

    def _schedule(self, a: Place, g: int, soon: bool = False) -> None:
        A = a.tr
        idx = A.index + 1
        B = design(idx, self.seed, self.style, self.mood, A, self.hist, bpm=self.bpm_user)
        rng = rng_for("dj", self.seed, idx, int(soon), g if soon else 0)
        mk = self.mood.key
        dist = H.key_distance(A.tonic, A.mode, B.tonic, B.mode)
        dbpm = abs(B.bpm - A.bpm) if self.bpm_user is None else 0.0     # a held tempo: both play at it
        # a mix that was asked for starts as soon as the new track's break can be there
        lead = 6
        if soon and (not self.live or self.bank.n_workers <= 0 or self._ready(P.break_spec(B.brk))):
            lead = 3
        g_min = max(g + lead, a.tin.g0 + a.tin.bars if a.tin is not None else a.g0 + 8)
        min_w = int(SB.STREAM_RULES["cue_rules"]["min_window_bars"])
        lo, hi = SB.STREAM_RULES["pacing"]["dj_mix"]["window_bars"][mk]
        want = int(rng.integers(lo, hi + 1))
        cue_w = {"start": 0.6, "bassless": 0.15, "drop": 0.3}
        options = []                                       # (weight, recipe, local out bar, B cue, penalty, late)
        front0 = a.local(a.front_from())                   # from here on the listener follows this track
        # The mood's weights share the set's hand-overs out between the recipes. Most recipes need keys or tempi
        # that agree, or a certain opening of the new track, and sit out where these do not fit, while the few
        # that fit any two tracks are always there and would take the others' share. So a recipe weighs the more
        # the further it fell behind its share over the last hand-overs of this mood, and the less the further it
        # ran ahead. Kept by track, so that a track designed anew replaces the hand-over of the one it stands in for.
        mixes = self.hist.setdefault("mixes", {})
        past = [r for i, (m, r) in sorted(mixes.items()) if i < idx and m == mk][-_MIX_MEMORY:]
        tw = sum(float(r["moods"].get(mk, 0.0)) for r in SB.DJ_TRANSITIONS) or 1.0
        due = {r["id"]: math.exp(_MIX_PULL * (len(past) * float(r["moods"].get(mk, 0.0)) / tw - past.count(r["id"])))
               for r in SB.DJ_TRANSITIONS}

        def b_cues(rec):
            cs = [(c, k) for c, k in B.cue_in if k in rec["b_cue"]]
            return [x for x in cs if B.bars - x[0] >= lo + 24] or [x for x in cs if B.bars - x[0] >= 64] or cs[:1]

        def empty_run(rec, l_out, c):
            """Longest run of bars of this mix in which neither track has drums, bass or music up."""
            swap, bstart = int(rec["swap_bar"]) - 1, int(rec["b_start"]) - 1
            pre = min(int(rec.get("b_preroll_bars", 0) or 0), c, bstart)
            a_len = int(rec.get("a_len", rec["bars"]))
            run = best = 0
            for i in range(int(rec["bars"])):
                up = i < a_len and _heard(rec["A"], i, A.sec_at(l_out - swap + i)[0].on)
                if not up and i >= bstart - pre:
                    up = _heard(rec["B"], i, B.sec_at(c - bstart + i)[0].on)
                run = 0 if up else run + 1
                best = max(best, run)
            return best

        def add(rec, l_out, w, late=1.0):
            g0 = a.glob(l_out) - (int(rec["swap_bar"]) - 1)
            if g0 < g_min or w <= 0.0:
                return
            # recipes that bring the new track in only after the old one has gone
            gap = int(rec["b_start"]) > int(rec.get("a_len", rec["bars"]))
            swap = int(rec["swap_bar"]) - 1
            beatless = _beatless(rec)                      # the two tracks meet with no beat under them
            first = A.sec_at(max(0, l_out - swap))[0]                        # where the old track is as the mix begins
            fading = A.sec_at(max(0, min(A.bars, l_out) - 1))[0].on["breaks"] < 1.0
            cues = [(c, k) for c, k in b_cues(rec) if self._recipe_ok(rec, dist, dbpm, B, c)]
            # The cue weights rank the places a recipe can take the new track from; they say nothing about the
            # recipe itself, so its best cue counts in full. Weighed as they stand, every recipe that can start the
            # new track from its first bar would come in at twice the weight of one that only drops it in.
            top = max((cue_w.get(k, 0.3) for _c, k in cues), default=1.0)
            for c, k in cues:
                # a late cue leaves the new track little time before it has to be mixed out again
                room = min(1.0, (B.bars - c) / (lo + 32.0)) ** 2
                # a fading tail handed to a beatless opening leaves a hole in the set
                hole = 0.08 if gap and fading and B.sec_at(c)[0].on["breaks"] <= 0.0 else 1.0
                # ... and so do bars in which the recipe has shut everything that either track plays
                if empty_run(rec, l_out, c) >= 3:
                    hole *= 0.02
                # ... and a beatless hand-over that does not start in a groove with its pads up: the old
                # track's drums dissolve into its own chords, which then give way to the new ones. Out of a
                # tail that is drums only, or has thinned out already, it is one long lull
                if beatless and (fading or first.on["breaks"] < 1.0 or first.on["pad"] <= 0.0):
                    hole *= 0.02
                options.append((w * cue_w.get(k, 0.3) / top * room * hole, rec, l_out, c, hole, late))

        for strict in (True, False):
            if options:
                break
            for rec in SB.DJ_TRANSITIONS:
                w = float(rec["moods"].get(mk, 0.0))
                if not strict:
                    w = 1.0 if rec["id"] in SB.STREAM_RULES["key"]["clash_fallback"] else 0.0
                elif not soon:
                    w *= due[rec["id"]]
                if soon:
                    w = _SOON.get(rec["id"], 0.0) * (0.3 + w)
                    s = int(rec["swap_bar"]) - 1
                    l_first = a.local(g_min + s)
                    sec, sb = A.sec_at(l_first)
                    l_out = l_first + (-sb) % 4
                    add(rec, l_out, w)
                elif rec.get("a_cue") == "drop_start_plus_16":
                    for sec in A.secs:
                        if sec.kind in ("drop", "peak") and sec.bars >= 32 and sec.start - a.cue >= 32:
                            l_out = sec.start + 16
                            add(rec, l_out, w * math.exp(-((l_out - front0 - want) / 40.0) ** 2),
                                0.3 if l_out - front0 > hi else 1.0)
                else:
                    # at the end of a track it is the old track's part of the recipe that ends there,
                    # not the swap: nothing of the track is left to play after its last bar
                    tail = int(rec.get("a_len", rec["bars"])) - (int(rec["swap_bar"]) - 1)
                    outs = [(l - tail if k == "end" else l, k) for l, k in A.cue_out]
                    # moved back like this, the end can land on another cue: each out bar is offered once
                    outs = list({o[0]: o for o in outs}.values())
                    outs = [o for o in outs if o[0] - front0 >= lo] or [o for o in outs if o[0] - front0 >= min_w] \
                        or [outs[-1]]
                    for l_out, _k in outs:
                        late = 0.3 if l_out - front0 > hi else 1.0          # past the mood's window
                        add(rec, l_out, w * late * (0.05 + math.exp(-((l_out - front0 - want) / 36.0) ** 2)), late)
        if not options:
            # nothing fits (a very late request): echo the old track out at the first phrase line
            rec = SB.DJ["echo_out_16"]
            s = int(rec["swap_bar"]) - 1
            l_first = a.local(g_min + s)
            sec, sb = A.sec_at(l_first)
            options.append((1.0, rec, l_first + (-sb) % (4 if soon else 8), B.cue_in[0][0], 1.0, 1.0))
        _w, rec, l_out, cue, _hole, _late = _pick(rng, options)
        mixes[idx] = (mk, rec["id"])
        for i in [i for i in mixes if i < idx - 4 * _MIX_MEMORY]:
            del mixes[i]
        swap = int(rec["swap_bar"]) - 1
        bstart = int(rec["b_start"]) - 1
        g0 = a.glob(l_out) - swap
        t = Trans(rec, g0, int(rec["bars"]), swap, bstart, int(rec.get("a_len", rec["bars"])), dist, A.bpm, B.bpm)
        pre = min(int(rec.get("b_preroll_bars", 0) or 0), cue, bstart)
        b = Place(B, g0 + bstart - pre, cue - pre, cue, None, t, None)
        a.tout = t
        a.g1 = g0 + t.a_len
        self.places.append(b)
        self._warm_track(B)

    def _housekeeping(self, g: int) -> None:
        for pl in self._active(g):
            tr = pl.tr
            if tr.brk_pending is not None and (not self.live or self.bank.n_workers <= 0
                                               or self._ready(P.break_spec(tr.brk_pending))):
                tr.brk, tr.brk_pending = tr.brk_pending, None     # live: the old break plays until the new one is ready
            if tr.top_pending is not None and (not self.live or self.bank.n_workers <= 0
                                               or self._ready(P.break_spec(tr.top_pending))):
                tr.brk_top, tr.top_pending = tr.top_pending, None
        last = self.places[-1]
        if self._retarget:
            t = self._trans_at(g)
            # A track whose hand-over begins with the next bar or has begun is being prepared or heard: it is never
            # thrown away, and the request waits for the track after it.
            begun = last.tin is not None and last.tin.g0 <= g + 1
            if self._retarget == "next":
                # The next track is on its way in, or will be sooner than a new mix could start (counted to the
                # hand-over: a long blend that starts soon may still hand over late). From the swap bar on, the
                # track a hand-over brings in is the one on screen, and "next" asks for the one after it.
                due = last.tin is not None and last.tin.g0 > g \
                    and (last.tin.g0 <= g + 2 or last.tin.g0 + last.tin.swap <= g + 21)
                if due or (t is not None and g < t.g0 + t.swap):
                    self._retarget = ""
            if self._retarget and not begun:
                self._retarget = ""
                if last.tin is not None and len(self.places) >= 2:
                    # the next track was designed for the old style, or is the one to skip, and has not been heard
                    gone = self.places.pop().tr
                    drop = [P.break_spec(d) for d in (gone.brk, gone.brk_top, gone.brk_pending, gone.top_pending)
                            if d and d.get("name")]
                    keys = {sp.key for sp in drop}
                    self._warm = [sp for sp in self._warm if sp.key not in keys]
                    self._cancel(drop)
                    prev = self.places[-1]
                    prev.tout, prev.g1 = None, None
                    last = prev
                    for k in ("templates", "progs", "hmoods", "breaks", "hooks", "titles", "themes"):
                        if self.hist.get(k):
                            self.hist[k].pop()
                if last.tout is None:
                    self._schedule(last, g, soon=True)
                    self._bump()
        last = self.places[-1]
        if last.tout is None and g >= last.g0:
            self._schedule(last, g)
            self._bump()
        while len(self.places) > 2 and self.places[0].g1 is not None and self.places[0].g1 + 24 < g:
            self.places.pop(0)

    # ------------------------------------------------------------------ one deck, one bar
    def _devices(self, pl: Place, g: int, sec, sb: int, quiet: bool) -> tuple[dict, set]:
        tr = pl.tr
        devs: dict = {}
        land: set = set()
        mk = tr.mood.key
        if not quiet:
            r = sec.bars - sb
            for name in sec.out:
                d = SB.TRANSITIONS.get(name)
                if d is None:
                    continue
                n = int(d["len_bars"])
                if n <= 0 or r > n:
                    continue
                need = d.get("needs", "")
                if need == "breaks" and sec.on["breaks"] <= 0.0:
                    continue
                if need == "bass" and sec.on["bass"] <= 0.0:
                    continue
                if name == "tape_stop" and mk != "rave":
                    continue
                devs[name] = r
            if sb == 0:
                prev = tr.prev_sec(sec)
                if prev is not None:
                    for name in prev.out:
                        d = SB.TRANSITIONS.get(name)
                        if d is None or not d.get("plus1"):
                            continue
                        need = d.get("needs", "")
                        if need == "next:breaks" and sec.on["breaks"] <= 0.0:
                            continue
                        if need == "next:bass" and sec.on["bass"] <= 0.0:
                            continue
                        land.add(name)
        own = dict(devs)                                  # what the deck's own section plays into its next bar line
        for t, who in ((pl.tin, "B"), (pl.tout, "A")):
            # a recipe's shots may land on the bar line that ends it: the cut and the breakdown swap drop the new
            # track in on the bar after their last one
            if t is None or not (t.g0 <= g <= t.g0 + t.bars):
                continue
            i = g - t.g0 + 1                              # 1-based bar of the recipe
            for first, name, whom in _DJ_FX.get(t.rec["id"], ()):
                if who not in whom:
                    continue
                d = SB.TRANSITIONS[name]
                n = int(d["len_bars"])
                if n <= 0:
                    if i == first:
                        land.add(name)
                elif first <= i < first + n:
                    # where the section already builds into the same bar line with a riser or a reverse cymbal of
                    # its own, the recipe's would play the same take of it a few bars late on top
                    kind = _BUILD_SHOTS.get(name)
                    if kind and any(_BUILD_SHOTS.get(k) == kind and r == first + n - i for k, r in own.items()):
                        continue
                    devs[name] = first + n - i
        return devs, land

    def _builds(self, pl: Place, g0: int, g1: int) -> set:
        """Bar lines that a deck builds into with a riser or a reverse cymbal from any of the bars ``g0`` .. ``g1`` - 1
        it plays (none once its track is past its swap: it plays no shots any more)."""
        out = set()
        for g in range(max(g0, pl.g0), g1 if pl.g1 is None else min(g1, pl.g1)):
            if pl.tout is not None and g >= pl.tout.g0 + pl.tout.swap:
                break
            sec, sb = pl.tr.sec_at(pl.local(g))
            out |= {g + r for name, r in self._devices(pl, g, sec, sb, False)[0].items() if name in _BUILD_SHOTS}
        return out

    def _build_rank(self, pl: Place, line: int) -> tuple:
        """Which deck's builds a bar line keeps: the deck whose hand-over builds into it (the recipe's build), then
        the deck the listener follows from that line on, then the newer track."""
        mine = False
        for t, who in ((pl.tin, "B"), (pl.tout, "A")):
            if t is not None:
                mine = mine or any(who in whom and name in _BUILD_SHOTS
                                   and t.g0 + first - 1 + int(SB.TRANSITIONS[name]["len_bars"]) == line
                                   for first, name, whom in _DJ_FX.get(t.rec["id"], ()))
        return mine, self._front(line) is pl, pl.tr.index

    def _one_build(self, pl: Place, g: int, devs: dict) -> dict:
        """Two decks that build into the same bar line, each with its own riser or reverse cymbal, sweep up in two
        keys at once: a bar line keeps the builds of one deck. The other deck's build may start before this one or
        after it, so all its bars up to the line count."""
        mine = {g + r for name, r in devs.items() if name in _BUILD_SHOTS}
        if not mine:
            return devs
        lose = set()
        for other in self.places:
            if other is not pl:
                lose |= {x for x in mine & self._builds(other, g, max(mine))
                         if self._build_rank(other, x) > self._build_rank(pl, x)}
        return {name: r for name, r in devs.items() if name not in _BUILD_SHOTS or g + r not in lose} if lose else devs

    def _ctx(self, pl: Place, g: int, bpm: float, real: bool, front: bool) -> P.Ctx:
        tr = pl.tr
        local = pl.local(g)
        sec, sb = tr.sec_at(local)
        tin, tout = pl.tin, pl.tout
        quiet = tout is not None and g >= tout.g0 + tout.swap
        cap = None
        for t in (tin, tout):
            if t is not None and t.g0 <= g < t.g0 + t.bars:
                c = int(H.BLEND_RULES[min(6, t.dist)]["pad_colour_max"])
                cap = c if cap is None else min(cap, c)
        devs, land = self._devices(pl, g, sec, sb, quiet)
        devs = self._one_build(pl, g, devs)
        fill = ""
        f = self._fills.get(g, "")
        if front and f:
            if f == "land":
                land |= {"crash", "sub_drop", "impact"}
            else:
                fill = f
        # the drop shuts the last beat of its bar on the drum and low buses of the deck in front, up to the bar line
        cut = self._fills.get(g - 1) == "drop" and self._front(g - 1) is pl
        ctx = P.Ctx(tr, tr.index % 2, local, sec, sb, bpm, tr.mood.key, self.bank, wait=real, live=self.live,
                    entry=(g == pl.g0), devs=devs, land=frozenset(land), cap=cap, quiet=quiet, fill=fill, cut=cut)
        return ctx

    def _overlay(self, pl: Place, g: int, buses: dict, events: list | None, irs: dict) -> None:
        """Lay the mixing recipe's curves over a deck's bus settings (and raise its sends)."""
        for t, role in ((pl.tin, "B"), (pl.tout, "A")):
            if t is None or not (t.g0 <= g < t.g0 + t.bars):
                continue
            rec, i, n = t.rec, g - t.g0, t.bars
            cur = rec[role]
            steps = set(rec.get("step", ()))
            q = float(rec.get("fx", {}).get(f"{role}.hp_q", 0.0) or 0.0)

            def bare(k):
                if k <= 0 or k >= n:
                    return 0.0
                rows = [r for r in (rec["A"].get("drums"), rec["B"].get("drums")) if r]
                return 1.0 - min(1.0, max((_lin(r[min(k, len(r) - 1)]) for r in rows), default=0.0))

            def pads_up(p: Place | None, amount: float) -> tuple[float, float]:
                # A recipe that shuts the drums and the bass of both tracks leaves their pads to carry the set. A pad
                # that was arranged to sit under a groove comes up there, to about the level it has in a breakdown
                # of its own, and goes back under the drums as they return. A track that has not come in yet counts
                # with the section it comes in on.
                sec = p.tr.sec_at(p.local(max(g, p.g0)))[0] if p is not None else None
                if sec is None or amount <= 0.0 or sec.on["breaks"] <= 0.0:
                    return 1.0, 1.0
                tab = SB.ENERGY_MODEL["stem_trim_db"]["pad"]
                up = amount * (SB.curve(tab, 0.25) - SB.curve(tab, sec.e) + 2.7
                               - (2.0 if p.tr.mood.key == "focus" else 0.0))
                if up <= 0.0:
                    return 1.0, 1.0
                return _lin(min(7.0, up) * bare(i)), _lin(min(7.0, up) * bare(i + 1))

            def pair(side, name, lin=False, end=None):
                arr = rec[side].get(name)
                if not arr:
                    return None
                v0 = arr[min(i, len(arr) - 1)]
                if f"{side}.{name}" in steps:
                    v1 = v0
                elif i + 1 < len(arr):
                    v1 = arr[i + 1]
                else:
                    v1 = v0 if end is None else end
                nxt = arr[i + 1] if i + 1 < len(arr) else None
                return (_lin(v0), _lin(v1), nxt) if lin else (float(v0), float(v1), nxt)

            def group_gains(side) -> dict:
                out = {}
                for grp in ("drums", "low", "music", "atmos"):
                    p = pair(side, grp, lin=True)
                    if p is None:
                        out[grp] = (1.0, 1.0, False)
                        continue
                    v0, v1, nxt = p
                    # the last bar brings the new track's groups up to full, except where the recipe is
                    # a cut: there a group that was shut stays shut until the bar line
                    if side == "B" and i + 1 >= n and f"B.{grp}" not in steps and (v0 > 0.0 or t.bstart < n):
                        v1 = 1.0
                    cut = f"{side}.{grp}" in steps and v0 > 0.0 and nxt is not None and nxt <= -90.0
                    out[grp] = (v0, v1, cut)
                return out

            # Two pitched parts share the air only for as long as their keys allow; past that they change hands over
            # the bar before the swap. Where the recipe has shut both tracks' drums under their music, keys a note
            # apart already rub: there the pads, and the leads with them, change hands in one bar, the bar before the
            # new track's music overtakes the old one's. The pad that plays carries the power of both pads as the
            # recipe has them, so the hand-over keeps the level the two would have had together, and the new track's
            # pad, left to carry the set alone, comes up as the recipe's pads would where it holds out the drums.
            rule = H.BLEND_RULES[min(6, t.dist)]
            alone = t.dist > 0 and _bare_pads(rec)

            def lift(side: str) -> float:
                return max(float(rec.get("pads_up") or 0.0), 1.0 if alone and side == "B" else 0.0)

            gains = group_gains(role)
            up0, up1 = pads_up(pl, lift(role))
            hp = pair(role, "hp_hz")
            lp = pair(role, "lp_hz", end=18000.0 if role == "B" else None)
            llp = pair(role, "low_lp_hz")
            lhp = pair(role, "low_hp_hz")
            es = cur.get("echo_send")
            rs = cur.get("reverb_send")
            echo_on = bool(es) and any(v > -90.0 for v in es[:i + 1])
            verb_on = bool(rs) and any(v > -90.0 for v in rs[:i + 1])
            if alone:
                other = next((p for p in self.places if (p.tout if role == "B" else p.tin) is t), None)
                m0, m1, _cut = gains["music"]
                o_side = "A" if role == "B" else "B"
                o0, o1, _cut = group_gains(o_side)["music"]
                ou0, ou1 = pads_up(other, lift(o_side))
                both = (math.hypot(m0 * up0, o0 * ou0), math.hypot(m1 * up1, o1 * ou1))
                change = float(_pads_change(rec))
                # A new track whose lead-in is cut short can come in only at that bar or after it. The old pad and
                # lead then hold on through the new track's first bar, in which the new pad swells in under its shut
                # bus, and hand over in the bar after it, so that they never fade into a bar without the new ones.
                inc = pl if role == "B" else other
                if inc is not None:
                    change = max(change, min(n - 1.0, float(inc.g0 - t.g0 + 1)))
            for stem, bus in buses.items():
                grp = _GROUP[stem]
                v0, v1, cut = gains[grp]
                if stem in ("lead", "pad"):
                    if alone:
                        lo_x, hi_x = change, change + 1.0
                    elif rule["lead"] == "any" if stem == "lead" else rule["two_pads"]:
                        half = 0.5 * float(rule["overlap_bars"][1])
                        lo_x, hi_x = t.swap - half, t.swap + half
                    else:
                        lo_x, hi_x = t.swap - 1.0, float(t.swap)
                    if stem == "pad":
                        v0, v1 = both if alone else (v0 * up0, v1 * up1)
                    if role == "B":
                        v0 *= min(1.0, max(0.0, i - lo_x))
                        v1 *= min(1.0, max(0.0, i + 1 - lo_x))
                    else:
                        v0 *= min(1.0, max(0.0, hi_x - i))
                        v1 *= min(1.0, max(0.0, hi_x - i - 1))
                bus.gain = (bus.gain[0] * v0, bus.gain[1] * v1)
                if stem == "pad":
                    # a pad that comes up for two is held to 2.0, the most a plan's bus may carry
                    bus.gain = (min(2.0, bus.gain[0]), min(2.0, bus.gain[1]))
                if cut:
                    bus.mute = tuple(bus.mute) + ((3.9, 4.0),)
                if grp == "low":
                    if llp is not None and min(llp[0], llp[1]) < 17000.0:
                        old = bus.lp or (20000.0, 20000.0)
                        bus.lp = (min(old[0], llp[0]), min(old[1], llp[1]))
                    if lhp is not None and max(lhp[0], lhp[1]) > 35.0:
                        old = bus.hp or (10.0, 10.0)
                        bus.hp = (max(old[0], lhp[0]), max(old[1], lhp[1]))
                    continue
                if hp is not None and max(hp[0], hp[1]) > 35.0:
                    old = bus.hp or (10.0, 10.0)
                    bus.hp = (max(old[0], hp[0]), max(old[1], hp[1]))
                    if q > 0.0:
                        bus.q = q
                if lp is not None and min(lp[0], lp[1]) < 17000.0:
                    old = bus.lp or (20000.0, 20000.0)
                    bus.lp = (min(old[0], lp[0]), min(old[1], lp[1]))
                if stem in _SEND_STEMS:
                    if echo_on:
                        bus.echo = irs["wash"]
                    if verb_on:
                        bus.space = irs["freeze"] if rec["id"] == "reverb_freeze_cut_8" else irs["long"]
            rest = (rec.get("rest") or {}).get(f"{role}.drums")
            if events is not None and rest and i + 1 == int(rest[0]):
                # the track's drums rest on the first beats of this bar and come back in on the next hit after them:
                # the other track's drop lands on the one alone, with its crash and impact over one break, not two
                events[:] = [ev for ev in events if _GROUP.get(ev.stem) != "drums" or ev.beat >= float(rest[1]) - 1e-6]
            if events is not None:
                e_send = _lin(es[min(i, len(es) - 1)]) if es else 0.0
                r_send = _lin(rs[min(i, len(rs) - 1)]) if rs else 0.0
                if e_send > 0.0 or r_send > 0.0:
                    for ev in events:
                        if ev.stem in _SEND_STEMS:
                            if e_send > 0.0:
                                ev.echo = max(ev.echo, e_send)
                            if r_send > 0.0:
                                ev.space = max(ev.space, r_send)

    def _deck(self, pl: Place, g: int, bpm: float, real: bool, front: bool, marks: Marks | None):
        ctx = self._ctx(pl, g, bpm, real, front)
        ctx.marks = marks
        P.write_drums(ctx)
        P.write_tops(ctx)
        P.write_bass(ctx)
        P.write_pads(ctx)
        P.write_keys(ctx)
        P.write_fx(ctx)
        irs = P.ir_specs(pl.tr, pl.tr.bpm if self.bpm_user is None else self.bpm_user)
        buses = P.track_buses(ctx, irs)
        self._overlay(pl, g, buses, ctx.ev, irs)
        if ctx.sec.on["breaks"] > 0.0 and ctx.sec.on["bass"] <= 0.0:
            # drums on their own play hotter than drums under a bass line, as they do on a
            # mastered record; the lift stays out of the way while two tracks are in the mix
            a, b = _lin(_SOLO_DRUMS_DB * self._alone(pl, g)), _lin(_SOLO_DRUMS_DB * self._alone(pl, g + 1))
            for stem in ("breaks", "kick", "grit"):
                bus = buses[stem]
                bus.gain = (bus.gain[0] * a, bus.gain[1] * b)
        return ctx, buses

    @staticmethod
    def _alone_full(pl: Place) -> int | None:
        """Local bar from which a track that a hand-over brought in first plays one of its fullest sections with the
        old track gone: the first bar after the hand-over that lies in one (None: it has none left)."""
        lv = SB.ENERGY_MODEL["section_level_lu"]
        top = SB.curve(lv, max((s.e for s in pl.tr.secs if s.on["breaks"] > 0.0 and s.on["bass"] > 0.0), default=0.0))
        after = pl.local(pl.tin.g0 + pl.tin.bars)
        for s in pl.tr.secs:
            if s.start + s.bars > after and s.on["breaks"] > 0.0 and s.on["bass"] > 0.0 \
                    and top - SB.curve(lv, s.e) <= 0.31:
                return max(after, s.start)
        return None

    @staticmethod
    def _alone(pl: Place, x: int) -> float:
        """0 while a mixing recipe involves this deck, rising to 1 over the two bars around it."""
        f = 1.0
        if pl.tin is not None:
            f = min(f, max(0.0, (x - (pl.tin.g0 + pl.tin.bars)) / 2.0))
        if pl.tout is not None:
            f = min(f, max(0.0, (pl.tout.g0 - x) / 2.0))
        return f

    def _closed(self, deck: int, g: int, bpm: float) -> dict:
        """Settings for a deck nobody plays: shut, but with the last track's returns left as they
        were while its echoes and reverb ring out."""
        last = None
        for p in self.places:
            if p.tr.index % 2 == deck and p.g1 is not None and p.g1 <= g:
                if last is None or p.g1 > last.g1:
                    last = p
        out = {}
        if last is not None and g - last.g1 < 12:
            gl = last.g1 - 1
            ctx = self._ctx(last, gl, bpm, False, False)
            irs = P.ir_specs(last.tr, last.tr.bpm if self.bpm_user is None else self.bpm_user)
            buses = P.track_buses(ctx, irs)
            self._overlay(last, gl, buses, None, irs)
            for stem, b in buses.items():
                out[stem] = Bus(gain=(0.0, 0.0), lp=(b.lp[1], b.lp[1]) if b.lp else None,
                                hp=(b.hp[1], b.hp[1]) if b.hp else None, q=b.q, space=b.space, echo=b.echo)
        else:
            for stem in STEMS:
                out[stem] = Bus(gain=(0.0, 0.0))
        return out

    # ------------------------------------------------------------------ one bar
    def _make(self, g: int, bpm: float, real: bool):
        active = self._active(g)
        front = self._front(g)
        if front not in active:
            active = active + [front] if not active else active
            front = active[-1] if front not in active else front
        tr = front.tr
        sec, sb = tr.sec_at(front.local(g))
        # a track without a drop section has its drop where its fullest groove plays
        full = [s.e for s in tr.secs if s.on["breaks"] > 0.0 and s.on["bass"] > 0.0]
        top = sec.on["breaks"] > 0.0 and sec.on["bass"] > 0.0 and sec.kind in ("groove", "halftime") \
            and sec.e >= min(0.55, max(full, default=1.0) - 0.04)
        m = Marks(slice_count=16, section=sec.name.replace("_", " "), section_bar=sb,
                  section_bars=sec.bars if sec.bars <= 999 else 0, phrase_bar=sb % 16,
                  is_drop=sec.kind in ("drop", "peak", "switch") or top,
                  is_breakdown=sec.kind in ("ambient", "rollout") or sec.role == "breakdown",
                  intensity=float(sec.e), title=tr.title, key_name=tr.key_name, track_index=tr.index,
                  genre=self.genre, variant=self.variant)
        events: list = []
        duck: list = []
        buses: dict = {}
        need: list = []
        used = set()
        chaos = 0.0
        drums: list = []                                   # (place, its drum marks, its buses)
        decks: list = []                                   # (place, its context, its buses)
        for pl in active:
            dm = m if pl is front else Marks()
            ctx, bs = self._deck(pl, g, bpm, real, pl is front, dm)
            deck = pl.tr.index % 2
            used.add(deck)
            events.extend(ctx.ev)
            duck.extend(ctx.duck)
            need.extend(ctx.need)
            for stem, b in bs.items():
                buses[(deck, stem)] = b
            drums.append((pl, dm, bs))
            decks.append((pl, ctx, bs))
            if pl is front:
                chaos = ctx.chaos
        events = self._one_crash(decks, events)
        self._heard_drums(m, front, drums)
        for deck in (0, 1):
            if deck not in used:
                for stem, b in self._closed(deck, g, bpm).items():
                    buses[(deck, stem)] = b
        m.chaos = float(min(1.0, 0.12 + 0.75 * chaos + 0.25 * tr.mood.edits * (1.0 if sec.on["breaks"] else 0.0)))
        on = sec.on
        fdeck = tr.index % 2
        m.layers = tuple(s for s, k in (("breaks", "breaks"), ("kick", "kick"), ("bass", "bass"), ("lead", "keys"),
                                        ("pad", "pad"), ("fx", "atmos"), ("grit", "perc"))
                         if on.get(k, 0.0) > 0.0 and ((fdeck, s) not in buses or max(buses[(fdeck, s)].gain) > 0.02))
        # The master's loudness ride listens only where the track is at its fullest. Lighter grooves, half-time
        # bridges, builds and rolls are meant to sit a little under those sections; as arranged, the sections
        # with drums come out about twice as far under as intended, some much further, a few not at all. The
        # master is told where each is meant to sit and how much make-up it may give to get it there.
        lv = SB.ENERGY_MODEL["section_level_lu"]
        under = SB.curve(lv, max(full, default=sec.e)) - SB.curve(lv, sec.e)
        m.full = under <= 0.31 and "breaks" in m.layers and "bass" in m.layers
        # A new track comes in under the ride's reading of the old one (or of the two together). The first bars of its
        # fullest sections that it plays alone are marked, and the ride reads the track afresh there and catches up
        if m.full and front.tin is not None:
            alone = self._alone_full(front)
            m.fresh = alone is not None and 0 <= front.local(g) - alone < _FRESH_BARS
        # A breakdown without a beat that is still meant to carry the track gets a little make-up too: without its
        # drums the ride, set by the drops, leaves it further under than it is meant to sit. It gives it back on its
        # last bar when a beat comes in after it: given back over the drop's first beat, it took the limiter half a
        # dB further into that beat
        beat = sec.on["breaks"] > 0.0
        carries = sec.e >= 0.3 and (sb < sec.bars - 1 or tr.sec_at(front.local(g) + 1)[0].on["breaks"] <= 0.0)
        if under > 0.31 and (beat or carries):
            m.under = float(under)
            m.lift = float(min(2.0 if beat else 1.0, 1.5 * under))
        # No drop is shown while the drums of the front deck are shut, nor while a mixing recipe holds their buses 12 dB
        # or more down: such a bar of a mix reads as a breakdown made of both tracks. A mixed bar in which the other
        # track's drums play is no breakdown, even where the front track is in a breakdown of its own: the mix is a
        # groove there, or a build into the new track.
        mixing = any(x is not None and x.g0 <= g < x.g0 + x.bars for x in (front.tin, front.tout))

        def held(deck: int) -> bool:
            return max(buses[(deck, "breaks")].gain + buses[(deck, "kick")].gain) < 0.25

        def other_drums() -> bool:
            other = next((p for p in active if p.tr.index % 2 != fdeck), None)
            o_on = other.tr.sec_at(other.local(g))[0].on if other is not None else None
            return o_on is not None and not held(1 - fdeck) and (o_on["breaks"] > 0.0 or o_on["kick"] > 0.0)

        if m.is_drop and ((mixing and held(fdeck)) or ("breaks" not in m.layers and "kick" not in m.layers)):
            m.is_drop = False
            m.is_breakdown = m.is_breakdown or mixing
        if m.is_breakdown and mixing and other_drums():
            m.is_breakdown = False
        if mixing and held(fdeck) and sec.on["breaks"] > 0.0 and "bass" not in m.layers:
            # A recipe that holds the drums and the bass of a section with a beat shut leaves only its music: the bar
            # goes as hard as what plays, not as the drop or groove it strips. That is the track's own breakdown (or
            # its calmest section), or, where the other track's drums come in under it, the section they come from.
            calm = [s.e for s in tr.secs if s.on["breaks"] <= 0.0 and s.on["bass"] <= 0.0]
            e = max(calm, default=min(s.e for s in tr.secs))
            other = next((p for p in active if p.tr.index % 2 != fdeck), None)
            if other is not None and other_drums():
                e = max(e, other.tr.sec_at(other.local(g))[0].e)
            m.intensity = float(min(sec.e, e))
        text = f"{tr.title}  ·  {tr.key_name}  ·  {bpm:.0f} BPM  ·  {m.section}"
        t = self._trans_at(g)
        if t is not None:
            other = next((p for p in active if p is not front), None)
            if other is None and g < t.g0 + t.swap:
                # an echo or a freeze into the new track's first bar sends the old track out before the new one has
                # begun: the new one is on its way in from the hand-over's first bar all the same
                other = next((p for p in self.places if p.tin is t), None)
            if other is not None:
                m.mix_title = other.tr.title
                m.mix_in = other.tr.index > tr.index
                text += f"  ·  mixing {'into' if m.mix_in else 'out of'} {other.tr.title}"
        m.text = text
        return BarPlan(g, float(bpm), events, m, buses, duck), need

    @staticmethod
    def _one_crash(decks: list, events: list) -> list:
        """Two decks that crash on the same downbeat flam and ring twice as loud. The bar keeps one crash: that of
        the deck whose drums are heard, then of the one that lands a crash there (the hand-over's or its own
        section's), then of the one coming in."""
        hit = [x for x in decks if any(_crash(ev) for ev in x[1].ev)]
        if len(hit) < 2:
            return events
        keep = max(hit, key=lambda x: (x[2]["grit"].gain[0] >= 0.1, "crash" in x[1].land, x[0].tr.index))
        drop = {id(ev) for _pl, ctx, _bs in hit if ctx is not keep[1] for ev in ctx.ev if _crash(ev)}
        return [ev for ev in events if id(ev) not in drop]

    @staticmethod
    def _heard_drums(m: Marks, front: Place, drums: list) -> None:
        """Keep the drum marks to what is heard: none from a deck whose drum buses are shut (the
        other deck's instead, if that one plays), none inside a muted span."""
        def is_open(bs):
            return max(bs["breaks"].gain + bs["kick"].gain) > 0.03

        src = next(((dm, bs) for pl, dm, bs in drums if pl is front), None)
        if src is None or not is_open(src[1]):
            src = next(((dm, bs) for pl, dm, bs in drums if pl is not front and is_open(bs)), None)
            if src is None:
                m.kicks, m.snares, m.hats, m.slices = [], [], [], []
                return
            m.kicks, m.snares, m.hats, m.slices = src[0].kicks, src[0].snares, src[0].hats, src[0].slices
        spans = tuple(src[1]["breaks"].mute)
        if spans:
            def heard(x):
                return not any(b0 - 1e-6 <= x[0] < b1 for b0, b1 in spans)
            m.kicks = [x for x in m.kicks if heard(x)]
            m.snares = [x for x in m.snares if heard(x)]
            m.hats = [x for x in m.hats if heard(x)]
            m.slices = [x for x in m.slices if heard(x)]

    def plan(self) -> BarPlan:
        """The next bar, for real (may wait for sounds that are not ready yet). A sound that is still
        not there when the bar is planned (live, a part does not wait for it past the bank's deadline,
        and never for an optional one) is left out of the bar together with its notes; such sounds
        are kept in ``missed`` until the next bar is planned."""
        g = self.bar
        self._housekeeping(g)
        bpm = self._bpm(g)
        plan, need = self._make(g, bpm, True)
        self.missed = list({sp.key: sp for sp in need if isinstance(sp, Spec)}.values())
        self._bpm_cur = bpm
        self.bar = g + 1
        self._fills.pop(g - 1, None)
        self._ahead.pop(g, None)
        return plan

    def upcoming(self, bars: int | None = None) -> list[Spec]:
        """Sounds the next few bars will need, nearest first (nothing here blocks or changes state).

        With ``bars``, only the sounds of the next ``bars`` bars as the look-ahead already has them: nothing is
        planned for it, so a bar that has not been looked at yet adds nothing."""
        out: list[Spec] = []
        seen: set[str] = set()

        def add(sp):
            if isinstance(sp, Spec) and sp.key not in seen:
                seen.add(sp.key)
                out.append(sp)

        if bars is not None:
            for g in range(self.bar, self.bar + max(0, int(bars))):
                c = self._ahead.get(g)
                if c is not None and c[0] == self._ver:
                    for sp in c[1]:
                        add(sp)
            return out
        for k in range(self.LOOKAHEAD):
            g = self.bar + k
            c = self._ahead.get(g)
            if c is None or c[0] != self._ver or not c[2]:
                try:
                    plan, need = self._make(g, self._bpm(g), False)
                except Exception:
                    if k == 0:
                        raise
                    continue
                specs = [ev.src for ev in plan.events]
                for b in plan.buses.values():
                    specs.append(b.space)
                    specs.append(b.echo)
                specs.extend(need)
                c = (self._ver, specs, not need)
                self._ahead[g] = c
            for sp in c[1]:
                add(sp)
        for sp in self._warm:
            add(sp)
        if self.bar - self._bpm_at >= 1:
            # breaks cut for a tempo that was held or released: asked for once the tempo has stood
            # for a bar, so a sweep of the tempo keys does not queue a render for every step
            for pl in self.places:
                for d in (pl.tr.brk_pending, pl.tr.top_pending):
                    if d:
                        add(P.break_spec(d))
        for g in [x for x in self._ahead if x < self.bar]:
            del self._ahead[g]
        return out

    def opening(self) -> list[Spec]:
        """What the next bars need most to sound like the music, most urgent first: the atmosphere beds
        they play on, and last the break of the track in front, which its drums need and which takes
        the longest to build. The engine asks for these first when the set starts, so that a start with
        nothing built yet does not leave the break till last. Like ``upcoming(bars=...)`` it plans
        nothing: the beds are those of the bars already looked at."""
        out = [sp for sp in self.upcoming(bars=2) if sp.fn == "atmos:bed"]
        out.append(P.break_spec(self._front(self.bar).tr.brk))
        return out

    # ------------------------------------------------------------------ introspection (tests, tools)
    def describe(self) -> dict:
        g = self.bar
        f = self._front(g)
        sec, sb = f.tr.sec_at(f.local(g))
        return {"bar": g, "track": f.tr.index, "title": f.tr.title, "key": f.tr.key_name, "bpm": self._bpm_cur,
                "template": f.tr.tpl_id, "section": sec.name, "section_bar": sb, "energy": sec.e,
                "next": [(p.tr.index, p.tr.title, p.g0, p.tin.rec["id"] if p.tin else "") for p in self.places
                         if p.g0 > g]}
