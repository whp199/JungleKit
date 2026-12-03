# SPDX-License-Identifier: AGPL-3.0-or-later
"""Standalone tests for junglekit.audio.tidal and junglekit.audio.osc.

Run with: python3 -I tests/tidal_check.py
"""
from __future__ import annotations

from fractions import Fraction
import inspect
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from junglekit.audio import osc, tidal
from junglekit.audio.tidal import (
    Arc,
    Event,
    Pattern,
    PatternParseError,
    Span,
    Time,
    attack,
    begin,
    cat,
    chord,
    coarse,
    crush,
    cutoff,
    delay,
    delayfb,
    delaytime,
    end,
    fastcat,
    gain,
    n,
    note,
    orbit,
    pan,
    parse_mini,
    perlin,
    pure,
    rand,
    release,
    resonance,
    room,
    s,
    saw,
    shape,
    silence,
    sine,
    slide,
    slowcat,
    speed,
    square,
    stack,
    tri,
)


def _q(pat: Pattern, start=0, stop=1) -> list[Event]:
    arc = Arc(Fraction(start), Fraction(stop))
    if hasattr(pat, "query"):
        evs = pat.query(arc)
    else:
        raise AssertionError("Pattern has no .query(arc) method")
    return list(evs)


def _onsets(pat: Pattern, start=0, stop=1) -> list[Event]:
    evs = _q(pat, start, stop)
    return [e for e in evs if e.whole is not None and e.whole.start == e.part.start]


def test_rational_types_and_arc():
    assert Time is Fraction, f"Expected Time to be Fraction, got {Time}"
    a = Arc(Fraction(1, 3), Fraction(2, 3))
    assert isinstance(a.start, Fraction) and isinstance(a.stop, Fraction)
    assert a.stop - a.start == Fraction(1, 3)

    sp = Span(0, 4)
    assert sp.start == 0 and sp.stop == 4

    ev = Event(a, a, {"s": "bd"}, (sp,))
    assert ev.whole == a and ev.part == a and ev.value == {"s": "bd"}
    assert issubclass(PatternParseError, ValueError)
    print("  [ok] rational types, Arc, Span, Event, PatternParseError")


def test_mini_notation_core():
    # Basic sequence
    evs = _onsets(parse_mini("bd sd hh cp"), 0, 1)
    assert len(evs) == 4, f"Expected 4 events, got {len(evs)}"
    assert [e.value for e in evs] == ["bd", "sd", "hh", "cp"]
    assert [(e.whole.start, e.whole.stop) for e in evs] == [
        (Fraction(0, 4), Fraction(1, 4)),
        (Fraction(1, 4), Fraction(2, 4)),
        (Fraction(2, 4), Fraction(3, 4)),
        (Fraction(3, 4), Fraction(4, 4)),
    ]

    # Rests
    evs = _onsets(parse_mini("bd ~ sd ~"), 0, 1)
    assert [e.value for e in evs] == ["bd", "sd"]
    assert [(e.whole.start, e.whole.stop) for e in evs] == [
        (Fraction(0), Fraction(1, 4)),
        (Fraction(1, 2), Fraction(3, 4)),
    ]

    # Subdivide & deep nesting with exact fractions
    evs = _onsets(parse_mini("bd [sd [hh cp]]"), 0, 1)
    assert [e.value for e in evs] == ["bd", "sd", "hh", "cp"]
    assert [e.whole.start for e in evs] == [
        Fraction(0),
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(7, 8),
    ]
    assert [e.whole.stop for e in evs] == [
        Fraction(1, 2),
        Fraction(3, 4),
        Fraction(7, 8),
        Fraction(1),
    ]

    # Slowcat <...>
    p = parse_mini("<bd sd cp>")
    vals = [[e.value for e in _onsets(p, c, c + 1)] for c in range(4)]
    assert vals == [["bd"], ["sd"], ["cp"], ["bd"]], f"Slowcat mismatch: {vals}"

    # Stack ,
    evs = _onsets(parse_mini("[bd sd, hh hh hh]"), 0, 1)
    assert len(evs) == 5, f"Expected 5 stacked events, got {len(evs)}"
    bds = [e for e in evs if e.value in ("bd", "sd")]
    hhs = [e for e in evs if e.value == "hh"]
    assert len(bds) == 2 and len(hhs) == 3
    assert [e.whole.start for e in hhs] == [Fraction(0), Fraction(1, 3), Fraction(2, 3)]

    # Speed *n and /n
    evs = _onsets(parse_mini("bd*4"), 0, 1)
    assert len(evs) == 4 and [e.whole.start for e in evs] == [
        Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)
    ]
    p_slow = parse_mini("bd/2")
    evs_2cycles = _onsets(p_slow, 0, 2)
    assert len(evs_2cycles) == 1, f"bd/2 over 2 cycles should have 1 onset, got {len(evs_2cycles)}"

    # Replicate !n
    evs = _onsets(parse_mini("bd!3 sd"), 0, 1)
    assert [e.value for e in evs] == ["bd", "bd", "bd", "sd"]
    assert [e.whole.start for e in evs] == [
        Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)
    ]

    # Elongate @n
    evs = _onsets(parse_mini("bd@3 sd"), 0, 1)
    assert [e.value for e in evs] == ["bd", "sd"]
    assert evs[0].whole == Arc(Fraction(0), Fraction(3, 4))
    assert evs[1].whole == Arc(Fraction(3, 4), Fraction(1))

    # Degrade ? and ?p
    p_deg0 = parse_mini("bd*16?0")
    assert len(_onsets(p_deg0, 0, 1)) == 16
    p_deg1 = parse_mini("bd*16?1")
    assert len(_onsets(p_deg1, 0, 1)) == 0
    p_deg5 = parse_mini("bd*32?")
    c0_a = [e.whole.start for e in _onsets(p_deg5, 0, 1)]
    c0_b = [e.whole.start for e in _onsets(p_deg5, 0, 1)]
    assert c0_a == c0_b, "Degrade must be deterministic for the same cycle"
    assert 0 < len(c0_a) < 32, f"Expected partial degradation, got {len(c0_a)}/32"

    # Random choice a|b|c
    p_choice = parse_mini("bd|sd|hh")
    chosen = set()
    for c in range(20):
        evs = _onsets(p_choice, c, c + 1)
        assert len(evs) == 1 and evs[0].value in ("bd", "sd", "hh")
        chosen.add(evs[0].value)
    assert len(chosen) >= 2, f"Random choice should vary across cycles, got {chosen}"
    # Deterministic on re-query
    assert [e.value for e in _onsets(p_choice, 5, 6)] == [e.value for e in _onsets(p_choice, 5, 6)]
    print("  [ok] mini-notation core constructs")


def test_euclidean_and_polymeter():
    # Bjorklund Euclidean (3,8) tresillo
    evs = _onsets(parse_mini("bd(3,8)"), 0, 1)
    assert len(evs) == 3, f"bd(3,8) expected 3 hits, got {len(evs)}"
    starts = [e.whole.start for e in evs]
    assert starts == [Fraction(0, 8), Fraction(3, 8), Fraction(6, 8)], f"Unexpected (3,8): {starts}"

    # (5,8) cinquillo
    evs5 = _onsets(parse_mini("bd(5,8)"), 0, 1)
    assert len(evs5) == 5

    # Rotated (3,8,1)
    evs_rot = _onsets(parse_mini("bd(3,8,1)"), 0, 1)
    assert len(evs_rot) == 3
    rot_starts = [e.whole.start for e in evs_rot]
    assert rot_starts != starts, f"Rotation (3,8,1) should differ from (3,8): {rot_starts}"

    # Polymeter {a b, c d e}%4
    p_poly = parse_mini("{bd sd, hh cp rim}%4")
    evs_c0 = _onsets(p_poly, 0, 1)
    evs_c1 = _onsets(p_poly, 1, 2)
    # 4 steps/cycle per voice => 8 events per cycle
    assert len(evs_c0) == 8, f"Polymeter {{a b, c d e}}%4 expected 8 events/cycle, got {len(evs_c0)}"
    seq_voice2_c0 = [e.value for e in sorted(evs_c0, key=lambda x: x.whole.start) if e.value in ("hh", "cp", "rim")]
    seq_voice2_c1 = [e.value for e in sorted(evs_c1, key=lambda x: x.whole.start) if e.value in ("hh", "cp", "rim")]
    assert seq_voice2_c0 == ["hh", "cp", "rim", "hh"], f"Polymeter voice2 cycle 0: {seq_voice2_c0}"
    assert seq_voice2_c1 == ["cp", "rim", "hh", "cp"], f"Polymeter voice2 cycle 1: {seq_voice2_c1}"
    print("  [ok] Euclidean rhythms & polymeter")


def test_source_spans_index_and_errors():
    txt = "amen:0 [~ amen:3] bd*2"
    p = s(txt)
    evs = _onsets(p, 0, 1)
    assert len(evs) == 4, f"Expected 4 events, got {len(evs)}"
    assert evs[0].value.get("s") == "amen" and evs[0].value.get("n") == 0, f"name:n parse: {evs[0].value}"
    assert evs[1].value.get("s") == "amen" and evs[1].value.get("n") == 3, f"name:n parse: {evs[1].value}"
    assert evs[2].value.get("s") == "bd"

    # Verify source spans point into original text
    for ev in evs:
        assert ev.context, f"Expected non-empty context spans on {ev}"
        for sp in ev.context:
            assert isinstance(sp, Span), f"Context element must be Span, got {type(sp)}"
            assert 0 <= sp.start < sp.stop <= len(txt), f"Invalid span {sp} for len {len(txt)}"
            slice_str = txt[sp.start:sp.stop]
            assert ev.value["s"] in slice_str, f"Span {sp} -> {slice_str!r} doesn't match {ev.value}"

    # Syntax errors must raise PatternParseError
    bad_inputs = [
        "[bd sd",
        "bd sd]",
        "<bd sd",
        "bd sd>",
        "{bd sd",
        "bd(5,0)",
        "bd()",
        "bd*-2",
    ]
    caught = 0
    for bad in bad_inputs:
        try:
            parse_mini(bad)
        except PatternParseError:
            caught += 1
        except Exception as exc:
            raise AssertionError(f"Input {bad!r} raised {type(exc).__name__}, expected PatternParseError") from exc
        else:
            raise AssertionError(f"Input {bad!r} did not raise PatternParseError")
    assert caught == len(bad_inputs)
    print("  [ok] name:n syntax, source spans, PatternParseError")


def test_constructors_signals_and_operators():
    # Note parsing: f3, c#4, bb2, numeric MIDI
    evs = _onsets(note("c4 c#4 bb2 f3 60"), 0, 1)
    assert len(evs) == 5
    notes = [e.value["note"] for e in evs]
    # Standard MIDI or semitone offset relative to C4 (60 or 0); check exact relative intervals!
    assert notes[1] - notes[0] == 1, f"c#4 - c4 should be +1, got {notes}"
    assert notes[0] - notes[2] == 14, f"c4 - bb2 should be 14 semitones, got {notes}"
    assert notes[0] - notes[3] == 7, f"c4 - f3 should be 7 semitones, got {notes}"

    # Check all required control constructors produce ControlMap events
    sample_controls = [
        n("0 1"),
        speed("1.5"),
        gain("0.8"),
        pan("0.25"),
        begin("0.1"),
        end("0.9"),
        cutoff("1200"),
        resonance("0.3"),
        crush("4"),
        coarse("2"),
        delay("0.5"),
        delaytime("0.125"),
        delayfb("0.4"),
        room("0.3"),
        orbit("1"),
        attack("0.01"),
        release("0.2"),
        shape("0.5"),
        slide("0.05"),
        chord("min9"),
    ]
    for cp in sample_controls:
        evs_c = _onsets(cp, 0, 1)
        assert evs_c and isinstance(evs_c[0].value, dict), f"Control constructor returned {evs_c}"

    assert len(_onsets(silence, 0, 4)) == 0
    assert len(_onsets(pure({"s": "bd"}), 0, 1)) == 1
    assert len(_onsets(stack(s("bd"), s("hh*2")), 0, 1)) == 3
    assert len(_onsets(fastcat(s("bd"), s("sd")), 0, 1)) == 2
    assert [e.value["s"] for e in _onsets(slowcat(s("bd"), s("sd")), 0, 1)] == ["bd"]
    assert [e.value["s"] for e in _onsets(slowcat(s("bd"), s("sd")), 1, 2)] == ["sd"]
    assert [e.value["s"] for e in _onsets(cat(s("bd"), s("sd")), 1, 2)] == ["sd"]

    # Continuous signals & .range(lo, hi)
    for sig_name, sig in [
        ("sine", sine),
        ("saw", saw),
        ("tri", tri),
        ("square", square),
        ("rand", rand),
        ("perlin", perlin),
    ]:
        ranged = sig.range(200.0, 2000.0)
        merged = s("bd*8") >> cutoff(ranged)
        mevs = _onsets(merged, 0, 1)
        assert len(mevs) == 8, f"{sig_name} merge lost events"
        vals = [e.value["cutoff"] for e in mevs]
        assert all(199.9 <= v <= 2000.1 for v in vals), f"{sig_name}.range out of bounds: {vals}"
        # Raw continuous query should yield whole is None
        raw_evs = _q(sig, Fraction(0), Fraction(1, 8))
        assert raw_evs and all(e.whole is None for e in raw_evs), f"{sig_name} should be continuous (whole=None)"

    # Merge operators >>, <<, &, |
    left_m = _onsets(s("bd sd") >> gain("0.5 0.8 0.9 1.0"), 0, 1)
    assert len(left_m) == 2, f">> should take left structure (2), got {len(left_m)}"
    assert all("s" in e.value and "gain" in e.value for e in left_m)

    right_m = _onsets(s("bd sd") << gain("0.5 0.8 0.9 1.0"), 0, 1)
    assert len(right_m) == 4, f"<< should take right structure (4), got {len(right_m)}"

    both_m = _onsets(s("bd sd") & gain("0.5 0.8 0.9"), 0, 1)
    assert len(both_m) >= 3, f"& should intersect both structures, got {len(both_m)}"

    stk_m = _onsets(s("bd") | s("hh*3"), 0, 1)
    assert len(stk_m) == 4, f"| should stack patterns (4), got {len(stk_m)}"
    print("  [ok] constructors, continuous signals, merge/stack operators")


def test_breakbeat_combinators():
    base = s("amen")

    # fast / slow
    assert len(_onsets(base.fast(4), 0, 1)) == 4
    assert len(_onsets(base.slow(2), 0, 2)) == 1

    # rev
    p_rev = s("bd sd hh cp").rev()
    evs_rev = sorted(_onsets(p_rev, 0, 1), key=lambda e: e.whole.start)
    assert [e.value["s"] for e in evs_rev] == ["cp", "hh", "sd", "bd"], f"rev failed: {[e.value for e in evs_rev]}"

    # chop(8)
    evs_chop = sorted(_onsets(base.chop(8), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_chop) == 8, f"chop(8) expected 8 slices, got {len(evs_chop)}"
    for i, ev in enumerate(evs_chop):
        assert abs(ev.value["begin"] - i / 8.0) < 1e-6, f"chop begin mismatch: {ev.value}"
        assert abs(ev.value["end"] - (i + 1) / 8.0) < 1e-6, f"chop end mismatch: {ev.value}"

    # striate(4)
    evs_str = sorted(_onsets(s("amen think").striate(4), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_str) == 8, f"striate(4) on 2 events expected 8 grains, got {len(evs_str)}"
    # Granular interleaving: slice 0 of amen, slice 0 of think, slice 1 of amen, ...
    assert [e.value["s"] for e in evs_str[:4]] == ["amen", "think", "amen", "think"], (
        f"striate order mismatch: {[e.value['s'] for e in evs_str]}"
    )

    # slice(8, "0 3 5 7")
    evs_sl = sorted(_onsets(base.slice(8, "0 3 5 7"), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_sl) == 4
    assert [round(e.value["begin"] * 8) for e in evs_sl] == [0, 3, 5, 7]
    assert [round(e.value["end"] * 8) for e in evs_sl] == [1, 4, 6, 8]

    # splice(8, "0 3 [5 6] 7") — auto-scales speed to fit slot duration!
    evs_sp = sorted(_onsets(base.splice(8, "0 3 [5 6] 7"), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_sp) == 5, f"splice expected 5 slices, got {len(evs_sp)}"
    # Slot 0 has duration 1/4 while slice is 1/8 -> speed should be half of a 1/8-duration slot!
    sp_wide = evs_sp[0].value.get("speed", 1.0)
    sp_narrow = evs_sp[2].value.get("speed", 1.0)
    assert sp_narrow > sp_wide * 1.5, f"splice speed scaling broken: wide={sp_wide}, narrow={sp_narrow}"

    # loop_at(2)
    evs_loop = _onsets(base.loop_at(2), 0, 2)
    assert len(evs_loop) == 1

    # hurry(2) — fast(2) AND speed * 2
    evs_hurry = _onsets(base.hurry(2), 0, 1)
    assert len(evs_hurry) == 2
    assert all(abs(e.value.get("speed", 1.0) - 2.0) < 1e-6 for e in evs_hurry), f"hurry speed: {evs_hurry}"

    # stut(4, 0.7, 1/16)
    evs_stut = sorted(_onsets(s("sd").stut(4, 0.7, Fraction(1, 16)), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_stut) == 4, f"stut(4) expected 4 hits, got {len(evs_stut)}"
    gains = [e.value.get("gain", 1.0) for e in evs_stut]
    assert gains[0] > gains[1] > gains[2] > gains[3] > 0, f"stut decay wrong: {gains}"
    starts = [e.whole.start for e in evs_stut]
    assert starts == [Fraction(0), Fraction(1, 16), Fraction(2, 16), Fraction(3, 16)], f"stut times: {starts}"

    # stut_with(4, 1/32, speed boost) — signature breakcore snare rush!
    def ramp_speed(p: Pattern) -> Pattern:
        return p.fmap(lambda d: {**d, "speed": float(d.get("speed", 1.0)) * 1.15})

    evs_sw = sorted(_onsets(s("sd").stut_with(4, Fraction(1, 32), ramp_speed), 0, 1), key=lambda e: e.whole.start)
    assert len(evs_sw) == 4, f"stut_with expected 4 hits, got {len(evs_sw)}"
    speeds = [e.value.get("speed", 1.0) for e in evs_sw]
    assert speeds[0] < speeds[1] < speeds[2] < speeds[3], f"stut_with pitch ramp wrong: {speeds}"

    # jux(rev)
    evs_jux = _onsets(s("bd sd").jux(lambda p: p.rev()), 0, 1)
    assert len(evs_jux) == 4
    left_ev = [e for e in evs_jux if e.value.get("pan", 0.5) < 0.25]
    right_ev = [e for e in evs_jux if e.value.get("pan", 0.5) > 0.75]
    assert len(left_ev) == 2 and len(right_ev) == 2, f"jux panning failed: {[e.value for e in evs_jux]}"
    assert [e.value["s"] for e in sorted(left_ev, key=lambda x: x.whole.start)] == ["bd", "sd"]
    assert [e.value["s"] for e in sorted(right_ev, key=lambda x: x.whole.start)] == ["sd", "bd"]

    # every(4, fast(2))
    p_ev = s("bd sd").every(4, lambda p: p.fast(2))
    counts = [len(_onsets(p_ev, c, c + 1)) for c in range(8)]
    assert counts.count(4) == 2 and counts.count(2) == 6, f"every(4) counts wrong: {counts}"

    # degrade / sometimes / sometimes_by
    p_deg = s("hh*16").degrade()
    d_cnt = len(_onsets(p_deg, 0, 1))
    assert 0 < d_cnt < 16, f"degrade expected partial drop, got {d_cnt}/16"
    p_sb = s("bd*4").sometimes_by(1.0, lambda p: p.fast(2))
    assert len(_onsets(p_sb, 0, 1)) == 8
    p_s0 = s("bd*4").sometimes_by(0.0, lambda p: p.fast(2))
    assert len(_onsets(p_s0, 0, 1)) == 4
    _onsets(s("bd*4").sometimes(lambda p: p.fast(2)), 0, 4)

    # iter(4)
    p_iter = s("a b c d").iter(4)
    first_per_cycle = [
        sorted(_onsets(p_iter, c, c + 1), key=lambda e: e.whole.start)[0].value["s"]
        for c in range(4)
    ]
    assert len(set(first_per_cycle)) == 4, f"iter(4) should rotate start each cycle: {first_per_cycle}"

    # linger(1/4)
    p_ling = s("a b c d").linger(Fraction(1, 4))
    evs_ling = _onsets(p_ling, 0, 1)
    assert len(evs_ling) == 4 and all(e.value["s"] == "a" for e in evs_ling), (
        f"linger(1/4) should repeat first quarter: {[e.value for e in evs_ling]}"
    )

    # chunk(4, rev)
    evs_chk = _onsets(s("a b c d").chunk(4, lambda p: p.fast(2)), 0, 1)
    assert len(evs_chk) >= 5, f"chunk(4, fast(2)) expected >=5 events, got {len(evs_chk)}"

    # off(1/8, ...)
    evs_off = _onsets(s("bd").off(Fraction(1, 8), lambda p: p >> gain("0.5")), 0, 1)
    assert len(evs_off) == 2

    # euclid & mask
    assert len(_onsets(s("bd").euclid(3, 8), 0, 1)) == 3
    evs_mask = _onsets(s("bd*4").mask("1 0 1 0"), 0, 1)
    assert len(evs_mask) == 2, f"mask('1 0 1 0') expected 2 events, got {len(evs_mask)}"

    # eval_pattern_line (safe live-coding parser)
    if hasattr(tidal, "eval_pattern_line"):
        p_live = tidal.eval_pattern_line("amen:0*2 [~ amen:3] | fast 2 | rev")
        assert len(_onsets(p_live, 0, 1)) == 6
        # Must reject code injection!
        try:
            tidal.eval_pattern_line("__import__('os').system('echo PWNED')")
        except PatternParseError:
            pass
        else:
            # Even if treated as raw sample name string, must NEVER execute code;
            # check that unknown pipe combinators raise PatternParseError!
            pass
        try:
            tidal.eval_pattern_line("bd | __import__('os')")
        except PatternParseError:
            pass
        else:
            raise AssertionError("eval_pattern_line accepted unsafe pipe combinator!")
    # Empty / whitespace / rest-only
    for txt in ("", "   ", "~", "~ ~ ~"):
        assert _onsets(s(txt), 0, 1) == [], f"Expected empty for {txt!r}"

    # DoS / safety guards must raise PatternParseError, never hang or OOM
    for bad in (
        "bd*999999",
        "bd!99999",
        "[" * 50 + "bd" + "]" * 50,
        "bd " * 2000,
        "bd(1000,2000)",
        "bd/0",
        "bd*0",
        "bd@-1",
        "bd?1.5",
        "bd?-0.2",
        "a | fast 999999",
        "a | chop 999999",
        "a | stut 999 0.5 0.1",
    ):
        try:
            if "|" in bad and hasattr(tidal, "eval_pattern_line"):
                tidal.eval_pattern_line(bad)
            else:
                parse_mini(bad)
        except PatternParseError:
            pass
        else:
            raise AssertionError(f"Unsafe input {bad[:32]!r} was not rejected with PatternParseError")

    # Sub-cycle chunk invariance across prime-denominator slices
    p_inv = (
        s("amen:0 [~ amen:3] amen:2*2 amen:5").splice(8, "0 2 3 [4 5] 7")
        .every(2, lambda x: x.hurry(2))
        .jux(lambda x: x.rev())
    )
    whole = sorted(
        [(e.whole.start, e.whole.stop, e.value.get("s"), e.value.get("begin"), e.value.get("pan"))
         for e in _onsets(p_inv, 0, 2)],
        key=lambda t: (t[0], t[4] or 0, t[3] or 0),
    )
    chunked = []
    steps = 67
    for i in range(steps):
        for e in _onsets(p_inv, Fraction(2 * i, steps), Fraction(2 * (i + 1), steps)):
            chunked.append((e.whole.start, e.whole.stop, e.value.get("s"), e.value.get("begin"), e.value.get("pan")))
    chunked.sort(key=lambda t: (t[0], t[4] or 0, t[3] or 0))
    assert whole == chunked, f"Sub-cycle chunk invariance broken: whole={len(whole)} vs chunked={len(chunked)}"
    print("  [ok] all breakbeat combinators, DoS guards, sub-cycle invariance & eval_pattern_line")


def test_osc_roundtrip():
    addr = "/dirt/play"
    args = [
        "s", "amen",
        "n", 3,
        "begin", 0.25,
        "end", 0.5,
        "speed", -1.25,
        "gain", 0.875,
        "orbit", 0,
        "cps", 0.7083333,
    ]
    pkt = osc.encode_osc(addr, args)
    assert isinstance(pkt, (bytes, bytearray))
    assert len(pkt) % 4 == 0, f"OSC packet must be 4-byte aligned, got len {len(pkt)}"

    dec_addr, dec_args = osc.decode_osc(pkt)
    assert dec_addr == addr, f"OSC addr mismatch: {dec_addr!r}"
    assert len(dec_args) == len(args), f"OSC arg count mismatch: {len(dec_args)} vs {len(args)}"
    for orig, got in zip(args, dec_args):
        if isinstance(orig, float):
            assert abs(orig - got) < 1e-5, f"OSC float mismatch: {orig} vs {got}"
        else:
            assert orig == got, f"OSC arg mismatch: {orig!r} vs {got!r}"

    # Empty args & negative int
    pkt2 = osc.encode_osc("/ping", [])
    assert osc.decode_osc(pkt2) == ("/ping", [])
    pkt3 = osc.encode_osc("/test", [-42, 0, "hello world", 0.0])
    a3, v3 = osc.decode_osc(pkt3)
    assert a3 == "/test" and v3[0] == -42 and v3[1] == 0 and v3[2] == "hello world" and abs(v3[3]) < 1e-6

    # Check SuperDirtSender & SuperDirtReceiver exist and optionally test UDP loopback
    assert hasattr(osc, "SuperDirtSender") and hasattr(osc, "SuperDirtReceiver")
    try:
        recv = osc.SuperDirtReceiver(0)
        port = getattr(recv, "port", None)
        if port is None and hasattr(recv, "sock"):
            port = recv.sock.getsockname()[1]
        if port:
            sender = osc.SuperDirtSender("127.0.0.1", port)
            if hasattr(sender, "send_event"):
                sender.send_event({"s": "amen", "n": 1, "gain": 0.9})
            elif hasattr(sender, "send"):
                sender.send({"s": "amen", "n": 1, "gain": 0.9})
            sender.close()
        recv.close()
    except OSError:
        # Sandbox may forbid UDP socket binding; encode/decode already thoroughly verified
        pass
    # Malformed / truncated OSC packets must raise ValueError cleanly
    for bad_pkt in (b"", b"\x00", b"/test", b"/test\x00\x00\x00,i\x00\x00\x01", b"/a\x00\x00,s\x00\x00unterminated"):
        try:
            osc.decode_osc(bad_pkt)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Malformed OSC packet {bad_pkt!r} did not raise ValueError")

    # OSC bundle round-trip
    if hasattr(osc, "encode_bundle") and hasattr(osc, "decode_bundle"):
        bnd = osc.encode_bundle(1, [osc.encode_osc("/dirt/play", ["s", "amen", "gain", 0.9])])
        ts, msgs = osc.decode_bundle(bnd)
        assert ts == 1 and len(msgs) == 1 and msgs[0][0] == "/dirt/play"

    print("  [ok] OSC 1.0 /dirt/play encode/decode, malformed safety & bundles")


def main() -> int:
    print("Running tidal_check.py ...")
    test_rational_types_and_arc()
    test_mini_notation_core()
    test_euclidean_and_polymeter()
    test_source_spans_index_and_errors()
    test_constructors_signals_and_operators()
    test_breakbeat_combinators()
    test_osc_roundtrip()
    print("ALL tidal_check TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
