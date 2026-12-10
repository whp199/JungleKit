# SPDX-License-Identifier: AGPL-3.0-or-later
"""Breakbeats: a funk drummer, a studio, a record and a sampler.

``render`` plays one of the breaks in ``CATALOG`` for four bars at its native tempo, records it
the way a late-60s / early-70s session was recorded, presses it on a record, samples the record
and pitches it up by variable clock to the requested tempo, then runs the producer's EQ /
compressor / clipper.  Every drum sound comes from ``kit.hit``; nothing here is a sample, unless the
request names a recorded kit (``kit``, ``kit_sha``; see "A recorded kit" below).

The drummer
    Each break is a two-bar groove (bars ``A`` and ``B``) written as 16-step rows per limb
    (digits 1-9 = stroke strength, ``_V`` maps them to velocity 0.13 .. 0.96).  A performance is
    ``[A, B, vary(A), fill(B)]``: bar 3 applies one or two rule-based displacements to bar 1
    (push a kick a 16th early, pull one late, pick-up kick before the bar line, drop the weakest
    kick, answer the backbeat with a medium snare, open a hat, double a kick, move a ghost note,
    ride hand to the bell), bar 4 ends in a fill or turnaround (delayed or anticipated backbeat,
    ghost-led snare run, tom run, kick / snare conversation, open-hat bark, cymbal stop with a
    ghost crescendo, flams, press roll, syncopated snare figure, pushed crash, hand-drum fill).
    Optional ghost notes are rolled per bar with probability 0.25 + 0.6 * busy.  ``take`` seeds
    all of this, so every take is another performance of the same break.  The patterns are
    original: against the famous breaks of the genre every two-bar kick + snare skeleton differs
    in at least 4 slots, and no ostinato row is shared.

    Timing (seconds at native tempo): strike time = 16th grid + tempo drift + swing + limb
    offset.  Drift is three slow sinusoids (1, 2 and 4 cycles per 4 bars, 1.5-4.5 / 0.5-1.5 /
    0.15-0.5 ms) that return to zero at the loop point: at most 0.85 % of tempo, typically 0.3 %.
    Swing delays the off-16ths by (swing - 0.5) * 2 sixteenths (32nd positions get half).
    Limbs: the cymbal hand is a steady Ornstein-Uhlenbeck walk (sigma 2.1 ms hats, 2.3 ms ride,
    correlation 0.7 from 16th to 16th); where it lands together with a drum stroke it follows
    that stroke (0.85 of its offset + 0.45 of its own walk).  Kicks: +-2.0 ms on the beats, on
    the off-beat 8ths early by 0.35 * ``push``, on the odd 16ths early by 0.6-1.15 * ``push``
    (2-6 ms) with 2.4-2.6 ms of scatter.  Snare: the backbeat on 2 is late by 0.75-1.15 *
    ``lay`` (0.6-1.6 % of a beat), the one on 4 by -0.25 .. +0.45 of it, other accents by
    0.1-0.6, all +-2.2 ms.  These four scatters are multiplied by the groove's ``loose`` (1.7,
    up to 2.8 where a percussionist covers the drummer): the strong strokes of a record sit
    3.5-6 ms (1.48 * MAD) around their grid.  Ghost notes are 4.5 +- 2.6 ms late; fills rush
    by up to 4 ms and
    bar 4 is played 3 % harder; a percussionist (tambourine, shaker, hand drums) has his own
    clock (sigma 3 ms).  Velocity: +-1.2 dB on accents, +-2.2 dB on ghosts (3.3 at most),
    +-1.5 dB on cymbals, the first stroke of a kick double 12 % lighter, the hat stroke before
    an accent 6 %, the left hand of two-handed 16ths 8 % lighter and 1.2 ms late.  Hands: the
    left hand plays the snare under a cymbal pattern, runs and two-handed grooves alternate; the
    tambourine is struck on its accents and shaken down / up between them, the shaker goes
    forward / back, hand drums slap their off-beat accents.  ``var`` carries this to the kit
    (parity = hand, residue mod 3 = stroke type) and is unique per stroke: no two hits are the
    same sound.
    Ornaments: flam (grace 24-36 ms before the stroke at 0.27-0.36 of its velocity, from the
    other hand; it belongs to the slot of its stroke, the slice is cut in front of it), drag
    (two 32nd ghosts), ruff (three graces 19-27 ms apart), buzz (2-3 stick bounces at
    26-34 Hz, each 16 % softer, none later than 60 ms before the next 16th).  Open hats ring
    until the next hat stroke or until the foot closes them an 8th later (20 ms fade).

    Kit arguments per break: kicks are tuned +2 .. +4 semitones where the break is pitched up
    least (-4 for the small bop kick) so that every kick body lands at 100-108 Hz at 168 BPM,
    snares 0 .. -7 semitones so that the head's fundamental lands at 225-300 Hz after the
    pitch-up and rings (damp 0.0-0.5: little or no tape on the head); kicks are damped
    (0.75-0.95, a blanket in the drum), toms lightly (0.5 / 0.6).  The cymbals ring as they
    are: open hats, barks and the crash are not damped, the ride of the two ride-led breaks
    carries a strip of tape (0.7-0.8).  ``foot`` is the drummer's foot on the hi-hat pedal:
    below 0.34 every closed stroke is tight (cymbal damp 0.5 - 0.6 * foot), from 0.34 the
    accented strokes (velocity 0.66 and more) and from 0.67 all of them are played on slightly
    open, sizzling hats (``hat_half``, damp 1 - 1.5 * (foot - 0.5)); that sizzle, the ride and
    the room are the wash between the hits.  ``seed`` is the session: +-0.1 semitone of tuning
    per piece, microphone distances +-6 %, another room, another copy of the record.

The studio
    Eight dry sources (kick, snare, hats, two toms, ride, crash, percussion; ``_LEVEL``: snare
    +3.7 dB, hats -5.5 .. -4.5 dB, ride -9 dB, crash -6.5 dB re the kick) are heard by four
    microphone signals: a kick mic and a snare mic (centre, with bleed 13-20 dB down and
    1-3 ms late), a near-coincident overhead pair 1.1 m above the snare (level differences
    only, pans within +-0.36, arrival 2.1-5.4 ms after the close mics, a floor reflection at
    +4.1 ms / -7 dB, the ceiling at +6.4 ms / -9 dB and four wall reflections at 8-23 ms /
    -11 .. -16 dB, low-passed at 6.5 kHz) and a room pair (``fx.reverb_ir``: RT60 0.24-0.46 s
    times 0.7 + 0.6 * room, 90 Hz - 11 kHz, bright, width 0.6, its side 4 dB down above 3 kHz,
    -13 .. -7 dB at ``room`` = 0.5 and proportional to ``room``: a small live room that is heard
    between the hits).  The pair's left and right are independent noise.  Above 3 kHz, where the
    room makes nearly all of a break's side, that noise would spread the hiss and sizzle between
    the hits out to the sides (``_ROOM_TOP``); at the kick's and the snare's body it leans 1-3 dB
    to one side in some draws and not in others, on every hit of the break.
    The break is recorded with the session's draw or with one of six versions of it whose side
    lags its mid by 1-6 ms (``_shifted``): they have the room's width and colour, but their side
    meets the side of the direct sound another way, which moves where a single hit leans and,
    in the low mids, how wide the break is.  It takes the one whose kick, snare and loop come
    out nearest the middle after the master desk, by an estimate from up to three hits of each
    drum played at 168 BPM (``_room_draw``), the session's own unless another one is better by
    ``_DRAW_KEEP``, and never one whose side the estimate puts more than 1 dB from the own
    version's in a third octave from 100 to 250 Hz or 0.3 dB between 100 Hz and 10 kHz (the
    estimate follows the measured change to 0.2-0.5 dB rms per third octave and 0.14 dB rms
    between 100 Hz and 10 kHz, so a version let through can measure about that much further
    out).  The estimate reads the dry buses as a build at 168 BPM lays them out, so the tempo
    the break is played at does not change the choice.  The styles play at 156-174 BPM; held
    far from 168 a break keeps less of what the choice gains.  Mic voicings: kick mic +2.5 dB
    at 75 Hz, -4.5 dB at 380 Hz, low-pass 9 kHz; snare mic high-pass 95 Hz, +2 dB at 200 Hz,
    +2.5 dB at 700 Hz, +1.5 dB at 5.2 kHz; overheads high-pass 110 Hz and a shelf of -3 .. +2 dB
    above 8 kHz (``bright``).
    The long bright tail of a break snare is the kit's own: its wires and its ringing head,
    pitched up.  Here the wires only buzz sympathetically (band-limited noise 1.2-7.5 kHz,
    strongest at 3.8 kHz) under kick and tom hits: they follow the 60-250 Hz band of those
    drums, 10 ms attack, T60 0.15 s, ``buzz`` 0.05 (0.22 for the loose second-line snare).
    The whole linear stage is wrapped around the loop point (what still rings at the end of
    bar 4 is under bar 1), so the break loops like a loop cut from the middle of a record.

The record
    Tape: ``fx.saturate(kind="tape")`` driven 6 dB hot with the peaks at 0.7 (the top 10 dB of
    every kick and snare are squeezed into about 5), head bump +1.8 dB at 68 Hz with a dip of
    2.5 dB at 30 Hz, -1.5 dB shelf at 10 kHz.  Vinyl: high-pass 34 Hz, low-pass at
    (14.5 + 4 * bright) kHz * native_bpm / 168 (15.9-17.3 kHz once the break runs at 168 BPM),
    +-0.25 dB/octave of tilt, surface noise from ``fx.vinyl_noise`` (dust 60 dB below the
    peaks, rumble -58 dB, 2-3 ticks per second at -40 dB).  No wow: it would smear the slice
    grid and drums tolerate 0.5 % anyway.

The sampler and the producer
    ``fx.sampler_color`` (``color``: s950, s950lo, sp1200, mpc60, s1000, ps1) at native pitch,
    then ``core.resample`` by speed = bpm / native_bpm (every resonance and every decay scales
    with it).  Desk EQ scaled by ``crush`` (c): high-pass 50 + 20 c Hz, +1.5 + 3 c dB at 105 Hz,
    -1 - 2.5 c dB at 480 Hz, +1 + 2.5 c dB at 3.6 kHz, +0.5 + 3 c dB shelf at 11 kHz.  Compressor
    4:1, peak detector, 6 + 6 c dB of gain reduction on the loudest hit, attack 1.5 ms (the
    first 1-2 ms of every crack pass), release 95 - 50 c ms, no look-ahead: it holds the hits
    down and lets the room, the wires and the cymbals come up behind them, which is what a
    sampled break sounds like between its hits.  Then a soft-then-hard clip of the top T dB
    (start 3 + 4 c, servo 1.5 .. 9 dB, three passes at most) until the loudness with the peak at
    -1 dBFS is within 0.5 LU of -13.6 + 1.6 c LUFS (the sparsest break stays 0.7 LU under it),
    ``fx.air_sat`` (the band above 4 kHz soft-clipped at 1.3
    times its own RMS, the last stage that shapes the sound: dense, steady top end), the
    sampler's output filter (12 dB/octave at 13.5 kHz, Q 0.9: the saturator's own harmonics
    would otherwise put the hits 3 dB too bright at 16 kHz) with the producer's last touches: a
    3.5 dB dip at 2.45 kHz (the snare wires, which a pitched-up snare piles up there) and
    ``air`` at 10 kHz (-1.5 .. +1 dB per break: the breaks that are pitched up most are the
    brightest), mono below 67 Hz (the overheads and the room come in over the octave up to
    134 Hz, as on a record that was cut with a mono sub and nothing else narrowed).  Above that
    the low mids are as wide as the break and its room make them: in the full sections of a set
    the side sits 14-30 dB under the mid at 100 Hz and about 7-20 dB under it at 160 Hz, from one
    track to the next.  At 166 BPM and c = 0.5 this gives -13.5 .. -12.4 LUFS and a crest factor
    of 13.8-15.4 dB; between the hits the 6-15 kHz band sits 8-13 dB (median) and 16-26 dB
    (10th percentile) below the snare's own peak in that band, except in pocket_change
    (tight hats in a dead room: 19 / 32 dB); crescent_street has no cymbals at all, its top end
    between the hits is wire buzz and room.

A recorded kit
    ``render(kit="vkit", kit_sha=kit_digest("vkit"))`` lets the same drummer play the recordings of a sample pack
    (``sampler``: the pack folder ``kit``) for the pieces the pack has; the other pieces, and everything after
    the kit (studio, record, sampler, producer), are as above.  Without ``kit`` nothing of this runs.  Per stroke:
    the entries of the pack whose ``kind`` is the piece (``kick``, ``snare``, ``sidestick``, ``hat_closed``,
    ``hat_half``, ``hat_open``, ``hat_pedal``, ``ride``, ``ride_bell``, ``crash``, ``tom_hi``, ``tom_lo``), of
    those the velocity layer (``vel``) nearest the stroke, of that layer the next recording in turn (``rr``
    order, counted per piece and layer through the performance, starting at ``take``).  Level as ``kit.hit``
    sets it: peak -3 dBFS + 30 log10(vel) + the entry's ``gain_db``.  Tuning: an entry whose ``art`` is ``f``
    and a number (the fundamental of the recorded drum in Hz, ``f084``) is resampled so that this fundamental
    lands where the modelled drum of the break's kit has its own (its f0 with the groove's ``tune`` and the
    session's detune; at most an octave either way).  Damping: where the modelled piece follows ``damp``
    (``_REC_DECAY``: kick, toms, closed and sizzling hats) and the recording rings longer than the modelled
    piece does at that ``damp`` and velocity, it gets the missing decay as an exponential from its peak on.
    What a recording cannot follow: the hand (``var``), the stroke's own redraw, a snare's damping, the
    session's detune of the cymbals.  ``kit_sha`` is a digest over the pack's entries (ids, file hashes,
    layers, trims): the bank fingerprints code and not data, so other files under the same names are other
    sounds, and a request whose digest is not the one of the files on disk, or whose pack is missing or cannot
    be read, is played by the modelled kit.  Such a break carries ``"stand_in": True`` (no other break has the
    field), and the bank does not keep it on disk: the next process that asks finds the files or builds anew.

Geometry
    The audio is 4 bars at ``bpm`` (round(960 / bpm * 48000) samples) plus 0.25 s of ring-out
    that fades to zero.  The first hit is at sample ``pre`` (96).  ``starts[k]`` is ``pre``
    samples before the first recorded arrival of the strokes of slot k (after the speed
    change); slots without a new hit are cut on the straight grid, or in front of a grace note
    or stick bounce that began up to 4 ms before it.  ``dev`` is the cut against the straight
    16th grid.  ``bpm`` is clamped to 0.5 .. 2.5 times the native tempo.

CPU
    A break costs 1.3-2.3 s on one core (2-9 ms per hi-hat stroke, 13-26 ms per open hat, 35-50 ms
    per ride or crash stroke, 2-12 ms per drum stroke, about 1.2 s for the recording chain, of
    which about 0.12 s goes to choosing the room pair's version and, at any tempo but 168 BPM,
    0.01-0.08 s to laying out the dry buses a second time for it, 0.3 s per pass of the mastering
    servo, at most three passes).  At such a tempo the strokes' audio is kept for that second
    layout until the version is chosen: up to about 30 MB more for a ride break.
    Should the cymbals of a break ever cost more than ``_METAL_MS`` the softest-to-loudest
    neighbours share renders (``_pool``); with the present kit that never happens.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from . import core, filt, fx
from .core import SR

VERSION = 6
BARS = 4
SLOTS = 16 * BARS
PRE = 96                      # samples between a slice point and its hit (the renderer's choke crossfade)
_DRAWS = 7                    # versions of the room pair a break chooses from: its own and six with a later side
_SHIFT = 0.001                # s by which the side of each further version lags its mid more than the one before
# dB by which another version has to sit closer to the middle than the session's own: the estimate in _room_draw
# follows the measured lean of a drum after the desk to about 0.15 dB rms for the kick and 0.18 dB for the snare
# (which it puts about 0.1 dB to the left, though no further from the middle), and the score of a version, the
# largest of three such terms, to about 0.16 dB rms (0.6 at most), so a version that promises less than 0.2 dB
# is about as likely to sit further out as nearer in
_DRAW_KEEP = 0.2
# dB by which the side of a version may differ from the session's own after the desk, by the estimate in _room_draw,
# per third octave from 100 to 250 Hz and between 100 Hz and 10 kHz: the side of the direct sound and the later side
# of the room add differently in each version, so a version can make a break wider or narrower than its room.  The
# estimate comes from the excerpts around the kicks and snares and follows the change of the whole loop to 0.2-0.5 dB
# rms per third octave and 0.14 dB rms between 100 Hz and 10 kHz (reading it about 0.07 dB low), so a version let
# through can measure about that much further from the own room's side than these bounds.  A tighter bound between
# 100 Hz and 10 kHz turns away versions that measure within a few tenths of a dB of the own room's side, and with
# them, often, the version that would sit nearest the middle
_WIDE_LOW = 1.0
_WIDE_ALL = 0.3
_REF_BPM = 168.0              # the tempo at which the versions are judged, whatever the break is played at
_TAU = 2.0 * math.pi

# ----------------------------------------------------------------------------------------------
# catalog
# ----------------------------------------------------------------------------------------------

CATALOG: dict[str, dict] = {
    "sunday_ride": {
        "title": "Sunday Ride", "native_bpm": 134.0, "kit": "funk", "swing": 0.52, "busy": 0.55, "bright": 0.55,
        "ride": True, "tamb": False,
        "feel": "two-bar syncopated soul break: ride-led, pushed kick, ghost-note snare, delayed backbeat turnaround"},
    "tight_sixteens": {
        "title": "Tight Sixteens", "native_bpm": 102.0, "kit": "funk", "swing": 0.54, "busy": 0.7, "bright": 0.6,
        "ride": False, "tamb": False,
        "feel": "one-handed 16th hi-hat funk with open-hat accents and a busy ghosted snare"},
    "sister_shake": {
        "title": "Sister Shake", "native_bpm": 116.0, "kit": "soul", "swing": 0.53, "busy": 0.6, "bright": 0.7,
        "ride": False, "tamb": True,
        "feel": "tambourine-driven up-tempo soul break with answering snare hits"},
    "bongo_canyon": {
        "title": "Bongo Canyon", "native_bpm": 118.0, "kit": "rock70", "swing": 0.51, "busy": 0.65, "bright": 0.45,
        "ride": False, "tamb": False,
        "feel": "bongo / conga rock break: hand-drum ostinato over a heavy two-and-four"},
    "blue_note_ride": {
        "title": "Blue Note Ride", "native_bpm": 128.0, "kit": "jazz", "swing": 0.56, "busy": 0.75, "bright": 0.5,
        "ride": True, "tamb": False,
        "feel": "ride-led jazz-funk break with skip notes, comping ghosts and a foot hi-hat on two and four"},
    "crescent_street": {
        "title": "Crescent Street", "native_bpm": 100.0, "kit": "jazz", "swing": 0.60, "busy": 0.8, "bright": 0.4,
        "ride": False, "tamb": False,
        "feel": "loose New Orleans second-line: rolling snare accents and buzzes over a big-four bass drum"},
    "stairwell_stomp": {
        "title": "Stairwell Stomp", "native_bpm": 96.0, "kit": "rock70", "swing": 0.50, "busy": 0.25, "bright": 0.35,
        "ride": False, "tamb": False,
        "feel": "half-open hi-hat stomp in a live room: slow, heavy, few notes"},
    "double_dutch": {
        "title": "Double Dutch", "native_bpm": 128.0, "kit": "funk", "swing": 0.51, "busy": 0.6, "bright": 0.6,
        "ride": False, "tamb": False,
        "feel": "fast double-kick funk break: 16th kick pairs under straight 8th hats"},
    "pocket_change": {
        "title": "Pocket Change", "native_bpm": 110.0, "kit": "funk", "swing": 0.50, "busy": 0.5, "bright": 0.65,
        "ride": False, "tamb": False,
        "feel": "dry two-handed 16th hats with barks, kicks pushed ahead of the beat"},
    "cold_shoulder": {
        "title": "Cold Shoulder", "native_bpm": 112.0, "kit": "soul", "swing": 0.52, "busy": 0.45, "bright": 0.5,
        "ride": False, "tamb": False,
        "feel": "displaced-backbeat funk: the second snare comes a 16th early, open-hat bark on four-and"},
    "rim_city": {
        "title": "Rim City", "native_bpm": 106.0, "kit": "soul", "swing": 0.53, "busy": 0.4, "bright": 0.6,
        "ride": False, "tamb": False,
        "feel": "cross-stick and shaker soul-jazz break, the snare proper only in the fill"},
    "drag_strip": {
        "title": "Drag Strip", "native_bpm": 108.0, "kit": "funk", "swing": 0.55, "busy": 0.85, "bright": 0.55,
        "ride": False, "tamb": False,
        "feel": "rolling snare funk with drags into the backbeats and a press-roll turnaround"},
}

_HAT8 = "8.6.8.6.8.6.8.6."
_RIDE8 = "8.6.8.6.8.6.8.6."

# Rows: kick snare ghost opt(ional ghost) stick rim hat open half pedal ride bell crash tom_hi tom_lo
# tamb shaker conga_hi conga_lo, plus "orn" (f flam, d drag, r ruff, z buzz on the snare stroke of that step).
# Performance: lay = lateness of the backbeat on two (fraction of a beat), push = kick anticipation (s),
# loose = scatter of the strong strokes (x the base sigmas), foot = hi-hat pedal (0 tight .. 1 sizzling),
# hands = 2 for two-handed hats, back = row that carries the backbeat, room = (RT60 s, room level dB),
# tape = tape drive (dB), tune / damp = per-piece kit.hit arguments, trim = per-bus level trims (dB),
# buzz = sympathetic snare-wire level, air = the producer's last touch at 10 kHz (dB).
_GROOVES: dict[str, dict] = {
    "sunday_ride": {
        "A": {"kick": "9..7......8.....", "snare": "....9.......9...", "ghost": ".......3.3......",
              "opt": "...........3...4", "ride": _RIDE8, "pedal": "....5.......5..."},
        "B": {"kick": "9.6......7.8....", "snare": "....9.......9.6.", "ghost": ".......3.......4",
              "opt": ".........3......", "ride": _RIDE8, "pedal": "....5.......5..."},
        "vary": ["push", "pickup", "answer", "ghost", "drop"], "fills": ["delay", "kicktalk", "run", "antic"],
        "lay": 0.013, "push": 0.004, "room": (0.34, -9.0), "damp": {"kick": 0.9, "snare": 0.25, "ride": 0.7},
        "tune": {"kick": 3.0, "snare": -4.0}, "trim": {"snare": 0.5, "ride": -6.0}, "air": 1.0, "loose": 2.0},
    "tight_sixteens": {
        "A": {"kick": "9..6..7....8....", "snare": "....9.......9...", "ghost": ".......3.4....3.",
              "opt": "...........4...3", "hat": "8586858685.68586", "open": "..........7....."},
        "B": {"kick": "9.....7..7.8....", "snare": "....9..6....9...", "ghost": ".........3....4.",
              "opt": "...3...........3", "hat": "85868586858685.6", "open": "..............7."},
        "vary": ["double", "push", "open", "answer", "pickup"], "fills": ["bark", "kicktalk", "delay", "six"],
        "lay": 0.012, "push": 0.005, "room": (0.30, -10.0), "tune": {"snare": -4.5},
        "damp": {"kick": 0.9, "snare": 0.1}, "trim": {"snare": 0.6}, "foot": 0.7, "air": -1.5},
    "sister_shake": {
        "A": {"kick": "9......7..8.....", "snare": "....9....6..9...", "ghost": "...............3",
              "opt": "......3.........", "hat": "7.5.7.5.7.5.7.5.", "tamb": "6374637463746374"},
        "B": {"kick": "9..8.....7......", "snare": "....9.......9..6", "ghost": ".......3........",
              "opt": "..............3.", "hat": "7.5.7.5.7.5.7.5.", "tamb": "6374637463747374"},
        "vary": ["pickup", "answer", "push", "drop"], "fills": ["six", "delay", "kicktalk", "run"],
        "lay": 0.010, "push": 0.004, "perc_lay": 0.003, "room": (0.36, -8.5), "damp": {"kick": 0.95, "snare": 0.3},
        "tune": {"kick": 3.0}, "foot": 0.7, "loose": 2.7},
    "bongo_canyon": {
        "A": {"kick": "9.......8.7.....", "snare": "....9.......9...", "opt": "...............3",
              "hat": "7.6.7.6.7.6.7.6.", "conga_hi": "7.57.57.7.57.5..", "conga_lo": ".......6......78"},
        "B": {"kick": "9.......8.7...7.", "snare": "....9.......9...", "opt": ".......3........",
              "hat": "7.6.7.6.7.6.7.6.", "conga_hi": "7.57.57.7.57....", "conga_lo": ".......6....7.78"},
        "vary": ["pickup", "push", "double", "open"], "fills": ["toms", "congas", "kicktalk", "pushcrash"],
        "lay": 0.011, "push": 0.003, "perc_lay": 0.002, "room": (0.40, -9.5), "trim": {"snare": 1.0},
        "tune": {"kick": 4.0, "snare": -2.0, "conga_hi": 7.0, "conga_lo": 5.0},
        "damp": {"conga_hi": 0.2, "conga_lo": 0.2, "snare": 0.5}, "foot": 1.0},
    "blue_note_ride": {
        "A": {"kick": "9.....6...7.....", "snare": "....8.......8...", "ghost": ".......3.3...3..",
              "opt": "..3............3", "ride": "8.6.8.6.8.668.66", "pedal": "....6.......6..."},
        "B": {"kick": "9..6....7....6..", "snare": "....8.....6.8...", "ghost": ".......3.......3",
              "opt": ".3............3.", "ride": "8.668.6.8.6.8.6.", "pedal": "....6.......6..."},
        "vary": ["answer", "ghost", "push", "pickup", "bell"], "fills": ["run", "press", "kicktalk", "delay"],
        "lay": 0.012, "push": 0.004, "room": (0.38, -9.5), "tune": {"snare": -3.0},
        "damp": {"kick": 0.9, "ride": 0.8, "ride_bell": 0.8, "snare": 0.2}, "trim": {"ride": -6.0}},
    "crescent_street": {
        "A": {"kick": "9.....6.8...9...", "snare": "...7..7...7.8...", "ghost": "3.3..3..33...343",
              "opt": ".3.....3...3....", "orn": "..............z.", "pedal": "....6.......6..."},
        "B": {"kick": "9.....6.8.....9.", "snare": "...7..7....7.7..", "ghost": "3.3..3..33..3.3.",
              "opt": ".3.....3.......3", "pedal": "....6.......6..."},
        "vary": ["ghost", "answer", "push", "pickup"], "fills": ["press", "delay", "flams", "toms"],
        "lay": 0.006, "push": 0.003, "hands": 2, "room": (0.44, -7.0), "tune": {"kick": -4.0, "snare": -7.0},
        "damp": {"kick": 0.85, "snare": 0.0}, "trim": {"snare": 2.0}, "buzz": 0.22, "loose": 2.1, "air": -0.8},
    "stairwell_stomp": {
        "A": {"kick": "9.....8..8......", "snare": "....9.......9...", "opt": "...............3",
              "half": "8.6.8.6.8.6.8.6."},
        "B": {"kick": "9.8......8.7....", "snare": "....9.......9...", "opt": ".......3........",
              "half": "8.6.8.6.8.6.8.6."},
        "vary": ["pickup", "double", "drop", "push"], "fills": ["toms", "kicktalk", "pushcrash", "flams"],
        "lay": 0.016, "push": 0.002, "room": (0.46, -7.0), "damp": {"kick": 0.75, "snare": 0.35, "hat_half": 0.15},
        "tune": {"snare": -1.0}, "trim": {"snare": -1.0}, "air": -1.5},
    "double_dutch": {
        "A": {"kick": "9.78.....78.....", "snare": "....9.......9...", "ghost": ".......3.......4",
              "opt": ".....3.......3..", "hat": "8.6.8.6.8.6.8...", "open": "..............7."},
        "B": {"kick": "98.....7..78....", "snare": "....9.......9.7.", "ghost": "......3........3",
              "opt": ".........3......", "hat": _HAT8},
        "vary": ["double", "drop", "open", "push", "answer"], "fills": ["kicktalk", "bark", "delay", "toms"],
        "lay": 0.011, "push": 0.004, "room": (0.32, -9.0), "damp": {"kick": 0.9, "snare": 0.1},
        "tune": {"kick": 3.0, "snare": -5.0}, "trim": {"snare": 1.2}, "foot": 0.9},
    "pocket_change": {
        "A": {"kick": "9......7.7......", "snare": "....9.......9...", "ghost": "...............4",
              "opt": "...........3....", "hat": "8576.5.68576.576", "open": "......7........."},
        "B": {"kick": "9..7.....7....6.", "snare": "....9.......9...", "ghost": ".......3........",
              "opt": "...........4....", "hat": "8576.5768576.576"},
        "vary": ["push", "open", "double", "pickup", "answer"], "fills": ["bark", "delay", "kicktalk", "stop"],
        "lay": 0.008, "push": 0.006, "hands": 2, "room": (0.24, -13.0), "damp": {"kick": 0.9, "snare": 0.5},
        "tune": {"snare": -3.0}, "trim": {"snare": -0.7}, "foot": 0.3, "air": -0.8},
    "cold_shoulder": {
        "A": {"kick": "9......7.8....7.", "snare": "....9......9....", "ghost": ".............3..",
              "opt": "......3.........", "hat": _HAT8},
        "B": {"kick": "9.7.......8.....", "snare": "....9..6....9...", "ghost": ".........3......",
              "opt": "..............3.", "hat": "8.6.8.6.8.6.8...", "open": "..............7."},
        "vary": ["pull", "answer", "open", "pickup", "drop"], "fills": ["antic", "bark", "six", "kicktalk"],
        "lay": 0.014, "push": 0.004, "room": (0.34, -9.0), "damp": {"kick": 0.95, "snare": 0.3}, "tune": {"kick": 3.0},
        "foot": 0.95, "air": 1.0},
    "rim_city": {
        "A": {"kick": "9.....7.8.....6.", "stick": "....8..6....8...", "hat": "6.4.6.4.6.4.6.4.",
              "shaker": "4575457545754575"},
        "B": {"kick": "9.....7.8..6....", "stick": "....8.....6.8.6.", "hat": "6.4.6.4.6.4.6.4.",
              "shaker": "4575457545754575"},
        "vary": ["pickup", "answer", "push", "drop"], "fills": ["run", "delay", "toms", "kicktalk"],
        "lay": 0.010, "push": 0.003, "back": "stick", "perc_lay": 0.003, "room": (0.36, -9.0),
        "damp": {"kick": 0.95}, "tune": {"kick": 2.0}, "trim": {"snare": 1.0, "perc": -4.0, "hat": -1.5}, "foot": 0.3,
        "loose": 2.8},
    "drag_strip": {
        "A": {"kick": "9....7....8.....", "snare": "....9..6....9...", "ghost": ".3.......4.3..3.",
              "opt": "...............3", "orn": "....d.......d...", "hat": _HAT8},
        "B": {"kick": "9..7......8..7..", "snare": "....9.......9.6.", "ghost": ".......3.3.....4",
              "opt": ".3..............", "orn": "....d...........", "hat": _HAT8},
        "vary": ["ghost", "answer", "push", "pickup", "double"], "fills": ["press", "run", "flams", "delay"],
        "lay": 0.012, "push": 0.004, "room": (0.32, -10.5), "damp": {"kick": 0.9, "snare": 0.1},
        "tune": {"snare": -3.5}, "foot": 0.9, "air": -1.5},
}

# kit.hit ``damp`` used unless the groove says otherwise: lightly taped toms; everything else rings
_DAMP = {"tom_hi": 0.5, "tom_lo": 0.6}
_VOICES = ("kick", "snare", "ghost", "opt", "stick", "rim", "hat", "open", "half", "pedal", "ride", "bell",
           "crash", "tom_hi", "tom_lo", "tamb", "shaker", "conga_hi", "conga_lo")
_PIECE = {"kick": "kick", "snare": "snare", "ghost": "snare", "stick": "sidestick", "rim": "rimshot",
          "hat": "hat_closed", "open": "hat_open", "half": "hat_half", "pedal": "hat_pedal", "ride": "ride",
          "bell": "ride_bell", "crash": "crash", "tom_hi": "tom_hi", "tom_lo": "tom_lo", "tamb": "tambourine",
          "shaker": "shaker", "conga_hi": "conga_hi", "conga_lo": "conga_lo"}
_V = (0.0, 0.13, 0.22, 0.32, 0.41, 0.50, 0.61, 0.73, 0.85, 0.96)      # row digit -> velocity
_SNARES = ("snare", "rim", "stick")
_HATS = ("hat", "open", "half", "pedal")
_PERC = ("tamb", "shaker", "conga_hi", "conga_lo")

# ----------------------------------------------------------------------------------------------
# studio tables
# ----------------------------------------------------------------------------------------------

_BUSES = ("kick", "snare", "hat", "tom_hi", "tom_lo", "ride", "crash", "perc")
_BUS_OF = {"kick": 0, "snare": 1, "rimshot": 1, "sidestick": 1, "hat_closed": 2, "hat_half": 2, "hat_open": 2,
           "hat_pedal": 2, "tom_hi": 3, "tom_lo": 4, "ride": 5, "ride_bell": 5, "crash": 6, "tambourine": 7,
           "shaker": 7, "conga_hi": 7, "conga_lo": 7}
# How loud each piece is in the room next to the snare (dB; kit.hit normalises every piece to the same peak).
_LEVEL = {"kick": 0.0, "snare": 3.7, "rimshot": 4.7, "sidestick": 1.5, "hat_closed": -5.5, "hat_half": -5.0,
          "hat_open": -4.5, "hat_pedal": -11.0, "ride": -9.0, "ride_bell": -9.0, "crash": -6.5, "tom_hi": -1.0,
          "tom_lo": -1.0, "tambourine": -7.5, "shaker": -13.0, "conga_hi": -4.0, "conga_lo": -4.0}
# bus: (kick mic dB, ms), (snare mic dB, ms), (overheads dB, ms, pan), room send dB.  Levels include the faders.
_MICS = {
    "kick":   ((0.0, 0.0), (-18.0, 1.7), (-13.0, 4.4, 0.0), -5.0),
    "snare":  ((-20.0, 2.2), (-2.0, 0.0), (-9.0, 3.1, -0.2), 0.0),
    "hat":    ((-38.0, 3.2), (-16.0, 0.9), (-5.0, 3.2, -0.28), -6.0),
    "tom_hi": ((-16.0, 1.6), (-13.0, 1.0), (-5.0, 2.7, -0.12), -2.0),
    "tom_lo": ((-14.0, 2.0), (-17.0, 2.2), (-5.0, 3.3, 0.28), -2.0),
    "ride":   ((-36.0, 2.7), (-22.0, 2.6), (-3.0, 2.4, 0.30), -3.0),
    "crash":  ((-36.0, 3.4), (-24.0, 2.2), (-3.0, 2.1, -0.20), -2.0),
    "perc":   ((-40.0, 6.3), (-28.0, 5.8), (-6.0, 5.4, 0.36), -3.0),
}
_EQ_KICK = [("hp", 32.0, 0.7), ("peak", 75.0, 2.5, 1.0), ("peak", 380.0, -4.5, 1.1), ("peak", 3200.0, 0.5, 0.9),
            ("lp", 9000.0, 0.7)]
_EQ_SNARE = [("hp", 95.0, 0.7), ("peak", 200.0, 2.0, 0.9), ("peak", 700.0, 2.5, 0.8), ("peak", 5200.0, 1.5, 0.8),
             ("lp", 13000.0, 0.7)]
# What the master desk (render.Desk) does to everything on its way out: an EQ, and on the side alone a shelf
# and two dips that take the top of the image in, a shelf that gives the air above 9 kHz most of its width back,
# and a high-pass at 75 Hz, whose phase turns the side against the mid in the low mids.
# A break's version of its room is chosen by how its kick, its snare and its loop sit after these (see _room_draw).
_MASTER_EQ = [("hp4", 27.0), ("peak", 150.0, 0.75, 0.8), ("peak", 4500.0, 0.5, 0.8), ("hs", 11000.0, 3.5)]
_MASTER_SIDE = [("hs", 3000.0, -2.25), ("peak", 3500.0, -0.5, 2.0), ("peak", 7500.0, -1.75, 3.0), ("hs", 9000.0, 2.5),
                ("hp", 75.0, 0.7071)]
# The side of the room pair above 3 kHz.  Its left and right are independent noise, about as wide at 5-8 kHz as at
# 1 kHz, and the room makes nearly all of a break's side above 2 kHz (the overheads' pans add a few tenths of a dB):
# left open, the hiss and sizzle between the hits spread out to the sides and the snap of the drums loses its middle.
# Shelved, the room keeps its colour and its decay in the middle and its width below 2 kHz.
_ROOM_TOP = [("hs", 3000.0, -4.0)]
# overhead reflections: (ms after the direct sound, dB, left gain, right gain)
_TAPS = ((4.1, -7.0, 1.0, 1.0), (6.4, -9.0, 1.0, 1.0), (8.3, -11.0, 1.0, 0.55), (11.7, -12.5, 0.5, 1.0),
         (16.9, -14.0, 0.9, 0.4), (23.3, -16.0, 0.45, 0.85))


def _arrival(bus: str) -> float:
    """Seconds between a stroke and its first audible arrival in any microphone."""
    (gk, dk), (gs, ds), (go, do, _pan), _gr = _MICS[bus]
    return min(d for g, d in ((gk, dk), (gs, ds), (go, do)) if g > -30.0) * 0.001


_ARRIVE = tuple(_arrival(b) for b in _BUSES)

# ----------------------------------------------------------------------------------------------
# the drummer
# ----------------------------------------------------------------------------------------------


class _Hit:
    __slots__ = ("pos", "voice", "piece", "vel", "t", "slot", "grid", "var", "x", "n0")


def _rows(d: dict) -> dict:
    out = {v: [0] * 16 for v in _VOICES}
    for v, s in d.items():
        if v in out:
            out[v] = [0 if c == "." else int(c) for c in s]
    out["orn"] = list(d.get("orn", "." * 16))
    return out


def _clone(b: dict) -> dict:
    return {k: list(v) for k, v in b.items()}


def _drum_at(b: dict, s: int) -> bool:
    return bool(b["kick"][s] or b["snare"][s] or b["stick"][s] or b["rim"][s] or b["tom_hi"][s] or b["tom_lo"][s])


def _soft_off(b: dict, s: int) -> None:
    b["ghost"][s] = 0
    b["opt"][s] = 0
    b["orn"][s] = "."


def _pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _rule(b: dict, rule: str, rng, back: str) -> bool:
    """One rule-based displacement for bar 3; returns False when the bar offers no place for it."""
    kick = b["kick"]
    if rule == "push":                      # a kick on an 8th comes a 16th early
        c = [s for s in (2, 6, 8, 10, 14) if kick[s] and not _drum_at(b, s - 1)]
        if not c:
            return False
        s = _pick(rng, c)
        kick[s - 1] = max(6, kick[s] - 1)
        kick[s] = 0
        _soft_off(b, s - 1)
        return True
    if rule == "pull":                      # a syncopated kick falls back onto the next 16th
        c = [s for s in (1, 3, 5, 7, 9, 11, 13) if kick[s] and not _drum_at(b, s + 1)]
        if not c:
            return False
        s = _pick(rng, c)
        kick[s + 1] = kick[s]
        kick[s] = 0
        _soft_off(b, s + 1)
        return True
    if rule == "pickup":                    # a kick leads into the next bar
        c = [s for s in (14, 15) if not _drum_at(b, s) and not kick[s - 1] and not b["open"][s - 1]]
        if not c:
            return False
        s = _pick(rng, c)
        kick[s] = 6 + int(rng.integers(2))
        _soft_off(b, s)
        return True
    if rule == "drop":                      # leave the weakest kick out
        c = [s for s in range(1, 16) if kick[s]]
        if len(c) < 2:
            return False
        s = min(c, key=lambda q: (kick[q], -q))
        kick[s] = 0
        return True
    if rule == "answer":                    # a medium snare answers the backbeat
        row = b[back]
        c = [s for s in (6, 7, 9, 10, 14, 15)
             if not _drum_at(b, s) and not row[s - 1] and not (s < 15 and row[s + 1])
             and not kick[s - 1] and not b["open"][s - 1]]
        if not c:
            return False
        s = _pick(rng, c)
        row[s] = 5 + int(rng.integers(2))
        _soft_off(b, s)
        return True
    if rule == "open":                      # an 8th-note hat opens
        c = [s for s in (2, 6, 10, 14) if b["hat"][s] and not b["open"][s]]
        if not c:
            return False
        s = _pick(rng, c)
        b["open"][s] = 7
        b["hat"][s] = 0
        return True
    if rule == "double":                    # a 16th kick in front of an existing one
        c = [s for s in range(2, 16) if kick[s] and not _drum_at(b, s - 1)
             and not (b["snare"][s - 2] or b["rim"][s - 2] or b["stick"][s - 2])]
        if not c:
            return False
        s = _pick(rng, c)
        kick[s - 1] = 6
        _soft_off(b, s - 1)
        return True
    if rule == "ghost":                     # a ghost note moves, appears or disappears
        gh = b["ghost"]
        free = [s for s in (1, 3, 5, 7, 9, 11, 13, 15) if not _drum_at(b, s) and not gh[s]]
        have = [s for s in range(16) if gh[s] and b["orn"][s] == "."]
        if have and (not free or rng.random() < 0.4):
            gh[_pick(rng, have)] = 0
            return True
        if free:
            gh[_pick(rng, free)] = 3
            return True
        return False
    if rule == "bell":                      # the ride hand goes to the bell on the 8th off-beats
        c = [s for s in (2, 6, 10, 14) if b["ride"][s]]
        if not c:
            return False
        for s in c:
            b["bell"][s] = 7
            b["ride"][s] = 0
        return True
    return False


def _fill(b: dict, kind: str, rng, back: str) -> None:
    """Bar 4: a small fill or turnaround in the last beat."""
    kick, sn, bk, gh = b["kick"], b["snare"], b[back], b["ghost"]

    def cymbals_off(lo: int, hi: int = 16) -> None:
        for v in ("hat", "open", "half", "ride", "bell"):
            for s in range(lo, hi):
                b[v][s] = 0

    def clear(lo: int, hi: int = 16, kicks: bool = True) -> None:
        for s in range(lo, hi):
            _soft_off(b, s)
            sn[s] = 0
            bk[s] = 0
            if kicks:
                kick[s] = 0

    acc = bk[12] or sn[12] or 9
    if kind == "delay":                     # the backbeat arrives an 8th late, a ghost marks its place
        clear(12, 16, kicks=False)
        kick[14] = 0
        gh[12] = 3
        bk[14] = acc
        if not kick[13] and not kick[12] and rng.random() < 0.5:
            kick[13] = 7
        if rng.random() < 0.6:
            gh[15] = 4
    elif kind == "antic":                   # the backbeat comes a 16th early
        clear(11, 16, kicks=False)
        kick[11] = 0
        bk[11] = acc
        gh[13] = 3
        if not kick[14]:
            kick[14] = 7
        if rng.random() < 0.5:
            gh[15] = 3
    elif kind == "run":                     # four snares into the one
        clear(12, 16)
        sn[12] = acc
        gh[13] = 4                          # the roll starts from a ghost and grows into the one
        sn[14], sn[15] = 6, 8
        cymbals_off(13)
    elif kind == "toms":                    # backbeat, then down the toms
        clear(13, 16)
        pat = _pick(rng, (("tom_hi", "tom_hi", "tom_lo"), ("tom_hi", "tom_lo", "tom_lo"),
                          ("tom_lo", "tom_hi", "tom_lo")))
        for s, v, d in zip((13, 14, 15), pat, (7, 7, 8)):
            b[v][s] = d
        cymbals_off(13)
    elif kind == "kicktalk":                # kick and snare talk across beat four
        clear(13, 16)
        kick[13] = 7
        sn[14] = 6
        if rng.random() < 0.6:
            kick[15] = 7
        else:
            sn[15] = 5
    elif kind == "bark":                    # open hat and kick on four-and
        clear(13, 16)
        cymbals_off(14)
        b["open"][14] = 8
        kick[14] = 8
        gh[13] = 3
        gh[15] = 4
    elif kind == "stop":                    # the cymbal hand stops, ghosts grow into the one
        cymbals_off(9, 12)
        cymbals_off(13)
        clear(13, 16)
        gh[13], gh[14], gh[15] = 3, 4, 5
    elif kind == "flams":                   # flammed accents on four and four-and, a kick leads out
        clear(11, 16)
        sn[12] = acc
        sn[14] = 8
        b["orn"][12] = "f"
        b["orn"][14] = "f"
        kick[15] = 7
        cymbals_off(11)
    elif kind == "press":                   # press roll into the one
        clear(14, 16)
        gh[14], gh[15] = 4, 4
        b["orn"][14] = "z"
        b["orn"][15] = "z"
        cymbals_off(14)
    elif kind == "six":                     # syncopated snare figure around the backbeat
        clear(13, 16)
        _soft_off(b, 10)
        kick[10] = 0
        sn[10] = 6
        gh[13] = 4
        kick[14] = 7
        sn[15] = 7
    elif kind == "pushcrash":               # kick and crash on four-and, ringing over the bar line
        clear(13, 16)
        cymbals_off(14)
        kick[14] = 9
        b["crash"][14] = 8
        if not kick[13]:
            gh[13] = 4
    elif kind == "congas":                  # the hand drums take the fill
        for s, v in zip((12, 13, 14), (7, 6, 7)):
            b["conga_hi"][s] = v
            b["conga_lo"][s] = 0
        b["conga_hi"][15] = 0
        b["conga_lo"][15] = 8
    else:
        _fill(b, "kicktalk", rng, back)


def _settle(b: dict, rng, p_opt: float, hands: int) -> None:
    """Roll the optional ghosts and resolve what two hands cannot do at once."""
    for s in range(16):
        if b["opt"][s] and not b["ghost"][s] and not _drum_at(b, s) and rng.random() < p_opt:
            b["ghost"][s] = b["opt"][s]
        b["opt"][s] = 0
        if b["snare"][s] or b["rim"][s] or b["stick"][s]:
            b["ghost"][s] = 0
    if hands == 2:
        for s in range(16):
            if b["snare"][s] or b["ghost"][s] or b["stick"][s] or b["rim"][s] or b["tom_hi"][s] or b["tom_lo"][s]:
                b["hat"][s] = b["open"][s] = b["half"][s] = 0


def _lv(db: float) -> float:
    """Velocity factor for a level change of ``db`` (drum level goes roughly with velocity^1.5)."""
    return 10.0 ** (db / 30.0)


def _perform(name: str, entry: dict, g: dict, take: int):
    """Four bars of the break as a list of strokes (native tempo, seconds from the nominal downbeat)."""
    rng = core.rng_for("breakbeat.take", name, int(take))
    back = g.get("back", "snare")
    hands = int(g.get("hands", 1))
    bar_a, bar_b = _rows(g["A"]), _rows(g["B"])
    b3 = _clone(bar_a)
    rules = list(g.get("vary", ()))
    want = 1 + int(rng.random() < 0.4)
    for i in rng.permutation(len(rules)):
        if want <= 0:
            break
        if _rule(b3, rules[int(i)], rng, back):
            want -= 1
    b4 = _clone(bar_b)
    fills = list(g.get("fills", ("kicktalk",)))
    _fill(b4, _pick(rng, fills), rng, back)
    bars = [_clone(bar_a), _clone(bar_b), b3, b4]
    p_opt = 0.25 + 0.6 * float(entry["busy"])
    for b in bars:
        _settle(b, rng, p_opt, hands)

    t16 = 15.0 / float(entry["native_bpm"])
    beat = 4.0 * t16
    sw = (float(entry["swing"]) - 0.5) * 2.0 * t16
    drift = [(rng.uniform(0.0015, 0.0045), 1.0, rng.uniform(0.0, _TAU)),
             (rng.uniform(0.0005, 0.0015), 2.0, rng.uniform(0.0, _TAU)),
             (rng.uniform(0.00015, 0.0005), 4.0, rng.uniform(0.0, _TAU))]

    def when(pos: float) -> float:
        d = 0.0
        for a, m, p in drift:
            d += a * (math.sin(_TAU * m * pos / SLOTS + p) - math.sin(p))
        fr = pos % 2.0
        return t16 * pos + d + sw * (1.0 - abs(fr - 1.0))

    def ou(sig: float, rho: float) -> np.ndarray:
        z = rng.standard_normal(SLOTS + 1)
        c = math.sqrt(1.0 - rho * rho)
        acc = 0.0
        out = np.empty(SLOTS + 1)
        for i, v in enumerate(z.tolist()):
            acc = v if i == 0 else rho * acc + c * v
            out[i] = acc
        return out * sig

    ou_hat, ou_ride, ou_perc = ou(0.0021, 0.7), ou(0.0023, 0.7), ou(0.0030, 0.75)
    lay = float(g.get("lay", 0.012)) * beat
    push = float(g.get("push", 0.004))
    rush = float(rng.uniform(0.0, 0.004))
    perc_lay = float(g.get("perc_lay", 0.002))
    hits: list[_Hit] = []

    def add(pos, voice, vel, t, slot, grid=True, hand=0, mode=0):
        h = _Hit()
        h.pos, h.voice, h.piece = float(pos), voice, _PIECE[voice]
        h.vel = float(min(1.0, max(0.06, vel)))
        h.t, h.slot, h.grid = float(t), int(slot), bool(grid)
        h.var, h.x, h.n0 = (3 * int(hand) + 4 * int(mode)) % 6, None, 0
        hits.append(h)
        return h

    loose = float(g.get("loose", 1.7))      # how far the strong strokes scatter around the grid

    def ghost_late() -> float:
        return float(np.clip(rng.normal(0.0045, 0.0026), -0.001, 0.011))

    def stick_hand(b, s) -> int:
        """Which hand plays the snare / tom stroke of step s: the left one (1) under a cymbal pattern,
        alternating sticking (right on the even 16ths) in two-handed grooves and in runs."""
        def busy(q):
            return 0 <= q < 16 and bool(b["snare"][q] or b["ghost"][q] or b["rim"][q] or b["tom_hi"][q]
                                        or b["tom_lo"][q])
        if hands == 2 or busy(s - 1) or busy(s + 1):
            return s % 2
        return 1

    for bi, b in enumerate(bars):
        up = 1.03 if bi == 3 else 1.0
        for s in range(16):
            k = 16 * bi + s
            hurry = rush * (s - 11) / 4.0 if (bi == 3 and s >= 12) else 0.0
            lock = None                     # offset of the drum stroke the cymbal hand lands with
            d = b["kick"][s]
            if d:
                if s % 4 == 0:
                    off = rng.normal(0.0, 0.0020 * loose)
                elif s % 2 == 0:
                    off = -0.35 * push * rng.uniform(0.5, 1.2) + rng.normal(0.0, 0.0024 * loose)
                else:
                    off = -push * rng.uniform(0.6, 1.15) + rng.normal(0.0, 0.0026 * loose)
                off -= hurry
                v = _V[d] * _lv(rng.normal(0.0, 1.2)) * up
                if s < 15 and b["kick"][s + 1]:
                    v *= 0.88               # the first stroke of a double is the lighter one
                if k == 0:
                    v = max(v, 0.9)
                add(k, "kick", v, when(k) + off, k)
                lock = off
            for voice in _SNARES:
                d = b[voice][s]
                if not d:
                    continue
                if s == 4:
                    off = lay * rng.uniform(0.75, 1.15)
                elif s == 12:
                    off = lay * rng.uniform(-0.25, 0.45)
                else:
                    off = lay * rng.uniform(0.1, 0.6)
                off += rng.normal(0.0, 0.0022 * loose) - hurry
                v = _V[d] * _lv(rng.normal(0.0, 1.2)) * up
                tm = when(k) + off
                hd = stick_hand(b, s)
                orn = b["orn"][s]
                if k > 0 and orn == "f":    # flam: the other stick lands just before, from a low height
                    add(k - 0.3, "ghost", v * rng.uniform(0.27, 0.36), tm - rng.uniform(0.024, 0.036), k, True,
                        1 - hd)
                elif k > 0 and orn == "d":  # drag: two 32nd ghosts lead in
                    if s >= 1 and not b["ghost"][s - 1] and not _drum_at(b, s - 1):
                        add(k - 1, "ghost", 0.30 * _lv(rng.normal(0.0, 2.0)), when(k - 1) + ghost_late(), k - 1, True,
                            1 - hd)
                    add(k - 0.5, "ghost", 0.34 * _lv(rng.normal(0.0, 2.0)), when(k - 0.5) + ghost_late(), k - 1, False,
                        1 - hd)
                elif k > 0 and orn == "r":  # ruff: three grace strokes
                    gap = rng.uniform(0.019, 0.027)
                    for j, gv in ((3, 0.24), (2, 0.28), (1, 0.33)):
                        add(k - j * gap / t16, "ghost", gv * _lv(rng.normal(0.0, 1.5)), tm - j * gap, k - 1, False,
                            (hd + j) % 2)
                add(k, voice, v, tm, k, True, hd)
                lock = off
            d = b["ghost"][s]
            if d:
                off = ghost_late() - hurry
                v = _V[d] * _lv(float(np.clip(rng.normal(0.0, 2.2), -3.3, 3.3))) * up
                tm = when(k) + off
                hd = stick_hand(b, s)
                add(k, "ghost", v, tm, k, True, hd)
                if b["orn"][s] == "z":      # buzz: the stick is pressed in and bounces
                    f = rng.uniform(26.0, 34.0)
                    for j in range(1, int(rng.integers(2, 4)) + 1):
                        if j / f < t16 - 0.060:         # the bounces have died out before the next stroke
                            add(k + j / (f * t16), "ghost", v * 0.84 ** j, tm + j / f, k, False, hd)
                if lock is None:
                    lock = off
            for voice in ("tom_hi", "tom_lo"):
                d = b[voice][s]
                if d:
                    off = rng.normal(0.0, 0.003) - hurry
                    add(k, voice, _V[d] * _lv(rng.normal(0.0, 1.2)) * up, when(k) + off, k, True, stick_hand(b, s))
                    if lock is None:
                        lock = off

            def cym(walk: float, white: float) -> float:
                # limbs that land together are within a couple of ms; alone the hand keeps its own time
                if lock is None:
                    return walk + rng.normal(0.0, white)
                return 0.85 * lock + 0.45 * walk + rng.normal(0.0, 0.6 * white)

            for voice in ("hat", "open", "half"):
                d = b[voice][s]
                if d:
                    off = cym(ou_hat[k], 0.0009)
                    v = _V[d] * _lv(rng.normal(0.0, 1.5))
                    if s < 15 and b["hat"][s + 1] >= d + 2:
                        v *= 0.94           # the stroke before an accent is the lighter one
                    if hands == 2 and s % 2 == 1:
                        v *= 0.92
                        off += 0.0012
                    if k == 0:
                        v = min(1.0, v * 1.04)
                    add(k, voice, v, when(k) + off, k)
            for voice in ("ride", "bell"):
                d = b[voice][s]
                if d:
                    add(k, voice, _V[d] * _lv(rng.normal(0.0, 1.5)), when(k) + cym(ou_ride[k], 0.0011), k)
            d = b["pedal"][s]
            if d:
                add(k, "pedal", _V[d] * _lv(rng.normal(0.0, 1.5)), when(k) + cym(0.001, 0.0022), k)
            d = b["crash"][s]
            if d:
                add(k, "crash", _V[d] * _lv(rng.normal(0.0, 1.0)), when(k) + cym(0.0005, 0.0012), k)
            for voice in _PERC:
                d = b[voice][s]
                if d:
                    off = perc_lay + ou_perc[k] + rng.normal(0.0, 0.0012)
                    hd, mode = s % 2, 0
                    if voice == "tamb":     # struck on the accents, shaken down / up in between
                        mode = 0 if d >= 7 else 1 + s % 2
                    elif voice == "shaker":  # forward stroke on the 8ths, back stroke in between
                        hd = s % 2
                    else:                   # hand drums: slaps on the off-beat accents, open tones else
                        mode = 2 if (d >= 7 and s % 4 >= 2) else s % 2
                    add(k, voice, _V[d] * _lv(rng.normal(0.0, 1.5)), when(k) + off, k, True, hd, mode)

    # an open hat that nothing closes is closed by the foot an 8th later
    loop = SLOTS * t16
    hatf = [h for h in hits if h.voice in _HATS]
    for h in [x for x in hatf if x.voice == "open"]:
        gaps = [q for q in ((x.t - h.t) % loop for x in hatf if x is not h) if q > 0.0]
        if not gaps or min(gaps) > 4.5 * t16:
            pos = (h.pos + 2.0) % SLOTS
            add(pos, "pedal", 0.42, when(pos) + rng.normal(0.001, 0.002), int(pos))
    hits.sort(key=lambda h: (h.t, h.piece))
    for i, h in enumerate(hits):            # unique round-robin index; its residues mod 2 / mod 3 are the
        h.var += 6 * (1000 * int(take) + i)  # hand and the stroke type the kit derives from ``var``
    return hits, t16


def _label(vs: list) -> str:
    def top(*names) -> float:
        return max((v for n, v in vs if n in names), default=0.0)

    if top("crash"):
        return "C"
    if top(*_SNARES) >= 0.45:
        return "S"
    if top("kick") >= 0.40:
        return "K"
    if top("tom_hi", "tom_lo"):
        return "T"
    if top("open", "half"):
        return "O"
    if top("ghost", *_SNARES):
        return "G"
    if top("kick"):
        return "K"
    drum = top("conga_hi", "conga_lo")
    cym = max(top("ride", "bell"), top("hat", "pedal"))
    if drum and drum >= cym - 0.15:
        return "P"
    if top("ride", "bell"):
        return "R"
    if top("hat", "pedal"):
        return "H"
    if top(*_PERC):
        return "P"
    return "-"


# Cymbal strokes are expensive to synthesise (a modal model with hundreds of partials).  To keep a 4-bar
# break inside its CPU budget the metal pieces share renders: per piece the strokes are sorted by velocity
# and split into as many groups as the budget allows; one stroke of each group is synthesised and the
# others reuse it with their own level, a slightly different brightness and their own choke.  Drums,
# tambourine and shaker are never shared.  _COST: worst-case milliseconds per kit.hit call (measured).
_COST = {"hat_closed": 12.0, "hat_half": 14.0, "hat_open": 28.0, "hat_pedal": 6.0, "ride": 50.0,
         "ride_bell": 48.0, "crash": 50.0}
_METAL_MS = 2400.0


def _pool(hits: list) -> dict:
    """Plan the shared cymbal renders: {id(stroke): stroke whose render it uses}."""
    groups: dict[str, list] = {}
    for h in hits:
        if h.piece in _COST:
            groups.setdefault(h.piece, []).append(h)
    count = {p: len(v) for p, v in groups.items()}
    floor = {p: min(2, len(v)) for p, v in groups.items()}
    while sum(count[p] * _COST[p] for p in count) > _METAL_MS:
        cand = [p for p in sorted(count) if count[p] > floor[p]]
        if not cand:
            break
        count[max(cand, key=lambda q: count[q] * _COST[q])] -= 1
    plan = {}
    for p, hs in groups.items():
        hs = sorted(hs, key=lambda h: (h.vel, h.t))
        k = count[p]
        for j in range(k):
            grp = hs[(j * len(hs)) // k:((j + 1) * len(hs)) // k]
            lead = grp[len(grp) // 2]
            for h in grp:
                plan[id(h)] = lead
    return plan


# ----------------------------------------------------------------------------------------------
# the studio
# ----------------------------------------------------------------------------------------------


def _shift_add(dst: np.ndarray, x: np.ndarray, d: int, g: float) -> None:
    if d <= 0:
        dst += g * x
    else:
        dst[d:] += g * x[:-d]


def _causal(h: np.ndarray) -> np.ndarray:
    """Fade the phase of an analog-prototype response to zero over the top 15 % of the band (as
    ``filt.apply_response`` does), so that its impulse response stays causal."""
    n = len(h)
    k0 = int(n * 0.85)
    ph = np.unwrap(np.angle(h[k0 - 1:]))[1:]
    w = 0.5 + 0.5 * np.cos(np.pi * (np.arange(n - k0) + 1) / (n - k0))
    out = h.copy()
    out[k0:] = np.abs(h[k0:]) * np.exp(1j * ph * w)
    return out


def _buzz(bus: np.ndarray, rng, level: float) -> np.ndarray:
    """The snare wires buzzing sympathetically under kick and tom hits (added to the snare source at
    ``level``).  What they do after a snare stroke is part of the kit's own snare sound."""
    src = bus[0] + 0.7 * (bus[3] + bus[4])
    lf = filt.eq(src, [("hp", 60.0, 0.7), ("lp", 250.0, 0.7)], tail=0.05)
    env = core.slew(np.abs(lf), 0.010, 0.15 / 6.908) * level
    wires = filt.eq(rng.standard_normal(len(src)), [("hp", 1200.0, 0.7), ("peak", 3800.0, 4.0, 0.8),
                                                    ("lp", 7500.0, 0.7)], tail=0.0)
    wires /= math.sqrt(float(np.mean(wires * wires))) + 1e-30
    return wires * env


def _mics(bus: np.ndarray, used: list, st: dict, m: int) -> tuple:
    """Dry sources (8, n) -> spectra (length ``m``) of what the kick mic, the snare mic and the overhead
    pair hear (left, right), and of the sound that reaches the room pair (before its response)."""
    n = bus.shape[1]
    km, sm, rm = np.zeros(n), np.zeros(n), np.zeros(n)
    oh = np.zeros((2, n))
    ms = 0.001 * SR * st["spread"]
    for i, b in enumerate(_BUSES):
        if not used[i]:
            continue
        (gk, dk), (gs, ds), (go, do, pan), gr = _MICS[b]
        x = bus[i]
        _shift_add(km, x, int(round(dk * ms)), core.db2lin(gk))
        _shift_add(sm, x, int(round(ds * ms)), core.db2lin(gs))
        gl, gr2 = core.pan_gains(pan)
        d = int(round(do * ms))
        go = core.db2lin(go + st["oh_db"]) * 1.41421356
        _shift_add(oh[0], x, d, go * gl)
        _shift_add(oh[1], x, d, go * gr2)
        rm += core.db2lin(gr) * x
    f = np.fft.rfftfreq(m, 1.0 / SR)
    taps = np.zeros((2, 2048))
    for t_ms, db, gl, gr2 in _TAPS:
        i = min(2047, int(round(t_ms * ms)))
        a = core.db2lin(db) * st["refl"]
        taps[0, i] += a * gl
        taps[1, i] += a * gr2
    h_refl = _causal(filt.response(f, [("lp", 6500.0, 0.6), ("hp1", 120.0)]))
    h_oh = _causal(filt.response(f, st["eq_oh"]))
    close = (np.fft.rfft(km, m) * _causal(filt.response(f, _EQ_KICK))
             + np.fft.rfft(sm, m) * _causal(filt.response(f, _EQ_SNARE)))
    direct = []
    for c in (0, 1):
        spec = np.fft.rfft(oh[c], m) * (h_oh * (1.0 + h_refl * np.fft.rfft(taps[c], m)))
        spec += close
        direct.append(spec)
    return direct, np.fft.rfft(rm, m)


def _record(bus: np.ndarray, used: list, st: dict) -> np.ndarray:
    """Dry sources (8, n) -> recorded stereo (2, n): kick mic, snare mic, overhead pair, room pair."""
    n = bus.shape[1]
    ir = st["ir"]
    m = core.fast_len(n + ir.shape[1] + 4096)
    direct, room = _mics(bus, used, st, m)
    out = np.empty((2, n))
    for c in (0, 1):
        spec = direct[c]
        if st["room_gain"] > 0.0:
            spec += room * (np.fft.rfft(ir[c], m) * st["room_gain"])
        out[c] = np.fft.irfft(spec, m)[:n]
    return out


def _narrowed(ir: np.ndarray) -> np.ndarray:
    """The room pair ``ir`` (2, n) with its side shelved by ``_ROOM_TOP`` (the mid as it was)."""
    mid, side = 0.5 * (ir[0] + ir[1]), 0.5 * (ir[0] - ir[1])
    side = filt.eq(side, _ROOM_TOP, tail=0.0)
    return np.stack([mid + side, mid - side])


def _shifted(ir: np.ndarray) -> list:
    """The room pair ``ir`` (2, n) and ``_DRAWS`` - 1 versions of it whose side lags its mid by ``_SHIFT``,
    twice that, and so on: the mid and the side keep their energy in every band, so every version has the room's
    width and colour, and only how the side lines up with the mid differs from one version to the next.  That
    sets where a single hit leans and, where the room's side meets the direct sound's in the low mids, how wide
    a break is there, which ``_room_draw`` holds near the own version's."""
    mid, side = 0.5 * (ir[0] + ir[1]), 0.5 * (ir[0] - ir[1])
    out = [ir]
    for j in range(1, _DRAWS):
        d = int(round(j * _SHIFT * SR))
        late = np.concatenate([np.zeros(d), side[:len(side) - d]])
        out.append(np.stack([mid + late, mid - late]))
    return out


def _probes(voices: list, onset: list, most: int = 3) -> list:
    """The strongest kicks that sound without a snare and the strongest snares (or rims, or sticks) that
    sound without a kick, at most ``most`` of each: ``[(slot, bus, weight)]``, ``weight`` = all the strokes
    of that drum in the break, counted in strokes of the strength of its strongest one (by energy) and
    shared out among its probes."""
    kick = [[vel for v, vel in vs if v == "kick"] for vs in voices]
    snare = [[vel for v, vel in vs if v == "ghost" or v in _SNARES] for vs in voices]
    out = []
    for b, mine, other in ((0, kick, snare), (1, snare, kick)):
        top = [max(x, default=0.0) for x in mine]
        alone = [k for k in range(SLOTS) if onset[k] is not None and top[k] >= 0.6 and max(other[k], default=0.0) < 0.3]
        alone = sorted(alone, key=lambda q: (-top[q], q))[:most]
        if alone:
            w = sum((vel / top[alone[0]]) ** 2 for x in mine for vel in x) / len(alone)
            out += [(k, b, w) for k in alone]
    return out


def _room_draw(bus: np.ndarray, n_loop: int, used: list, st: dict, irs: list, speed: float, probes: list,
               chain: dict) -> int:
    """Which of the room pair's versions ``irs`` (see _shifted) the break is recorded with (index; 0 = the
    session's own).

    The room pair's left and right are independent noise, so at the kick's and the snare's
    fundamentals every version leans a little to one side, and the same on every hit.  Each probe hit
    (``probes``: onset in ``bus``, bus, weight) is recorded under every version from a short excerpt of the
    dry buses (what rings into it from before and what sounds with it included) and measured the way the
    finished break is heard: through the record's EQ at the native pitch (``chain["record"]``), pitched up
    by ``speed``, through the producer's desk EQ and his last touches (``chain["desk"]``, ``chain["last"]``),
    mono below 95 Hz, and through the master desk, whose high-pass on the side alone turns the side against
    the mid in the low mids.  The producer's compressor (``chain["comp"]``) holds the first milliseconds of
    every hit down and lets the room come up behind them, so each sample of a hit counts with the gain it
    gets from that compressor, worked out from the own version's excerpts as the break's peak would set it.
    Lean: L-R level of the hit (100 ms of a kick, 60 ms of a snare) between 100 Hz and 10 kHz, averaged over
    the probes of each drum.  Balance: L-R level of the excerpts in that band after the desk, each probe
    weighted by how much of its drum the break holds.  Width: the energy of the excerpts' side after the
    desk, weighted the same way, per third octave from 100 to 250 Hz and between 100 Hz and 10 kHz; a
    version whose side differs from the own version's by more than ``_WIDE_LOW`` in one of those bands or
    by more than ``_WIDE_ALL`` between 100 Hz and 10 kHz is not taken.  Of the others, the version whose
    largest of |kick lean|, |snare lean| and |balance| is the smallest wins, but the session keeps its own
    unless another one is better by ``_DRAW_KEEP``."""
    if len(irs) < 2 or not probes:
        return 0
    back = int(0.3 * SR)                    # what still rings into the hit
    after = int(math.ceil(0.3 * speed * SR))
    span = back + after
    m = core.fast_len(2 * span + 4096)
    fn = np.fft.rfftfreq(m, 1.0 / SR)
    fo = fn * speed                         # where each frequency lands once the break is pitched up
    eq = np.abs(filt.response(fn, chain["record"]) * filt.response(fo, chain["desk"]))     # into the compressor
    u = np.clip(np.log2(np.maximum(fo, 1e-3) / 95.0) + 0.5, 0.0, 1.0)
    band = eq * np.abs(filt.response(fo, chain["last"] + [("hp", 100.0, 0.7), ("lp", 10000.0, 0.7)] + _MASTER_EQ))
    heard = (band, band * (0.5 - 0.5 * np.cos(np.pi * u)) * filt.response(fo, _MASTER_SIDE))
    rooms = [(np.fft.rfft(ir[0][:span], m) * st["room_gain"], np.fft.rfft(ir[1][:span], m) * st["room_gain"])
             for ir in irs]
    fade = 0.5 - 0.5 * np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    cuts = []
    for o, b, w in probes:
        t = np.arange(o - back, o + after) % n_loop        # the loop as it repeats
        cut = bus[:, t]
        for k in range(1, bus.shape[1] // n_loop + 1):
            tk = t + k * n_loop
            ok = tk < bus.shape[1]
            cut[:, ok] += bus[:, tk[ok]]
        cut[:, :64] *= fade
        direct, room = _mics(cut, used, st, m)
        own = np.fft.irfft(np.stack([direct[0] + room * rooms[0][0], direct[1] + room * rooms[0][1]]) * eq, m)
        cuts.append((direct, room, own[:, :span]))
    peak = max(float(np.max(np.abs(c[2]))) for c in cuts) + 1e-30
    comp = {**chain["comp"], "attack_ms": chain["comp"]["attack_ms"] * speed,
            "release_ms": chain["comp"]["release_ms"] * speed}
    lean = np.zeros((len(probes), len(irs)))
    energy = np.zeros((len(irs), 2))
    edges = np.searchsorted(fo, 100.0 * 2.0 ** ((np.arange(6) - 0.5) / 3.0))     # third octaves 100 .. 250 Hz
    h2 = np.abs(heard[1]) ** 2
    side = np.zeros((len(irs), 6))          # the side's energy after the desk: in those five bands, and in all
    for p, ((o, b, w), (direct, room, own)) in enumerate(zip(probes, cuts)):
        n_hit = int(round((0.100 if b == 0 else 0.060) * speed * SR))
        g2 = fx.Compressor(channels=1, **comp).process(np.ones(n_hit + back), sidechain=own[:, :n_hit + back] / peak)
        g2 = g2[back:] ** 2
        for j, (hl, hr) in enumerate(rooms):
            l, r = direct[0] + room * hl, direct[1] + room * hr
            mid, sd = 0.5 * (l + r), 0.5 * (l - r)
            e = []
            for c, sg in ((0, 1.0), (1, -1.0)):
                y = np.fft.irfft(mid * heard[0] + sg * sd * heard[1], m)[back:span]
                e.append(float(np.sum(g2 * y[:n_hit] ** 2)))
                energy[j, c] += w * float(np.sum(y * y))
            lean[p, j] = 10.0 * math.log10((e[0] + 1e-30) / (e[1] + 1e-30))
            s2 = (sd.real ** 2 + sd.imag ** 2) * h2
            side[j, :5] += w * np.add.reduceat(s2[edges[0]:edges[-1]], edges[:-1] - edges[0])
            side[j, 5] += w * float(np.sum(s2))
    terms = [np.mean(lean[[p for p, q in enumerate(probes) if q[1] == b]], axis=0)
             for b in (0, 1) if any(q[1] == b for q in probes)]
    terms.append(10.0 * np.log10((energy[:, 0] + 1e-30) / (energy[:, 1] + 1e-30)))
    score = np.max(np.abs(np.vstack(terms)), axis=0)
    wide = np.abs(10.0 * np.log10((side + 1e-30) / (side[0] + 1e-30)))
    score[(np.max(wide[:, :5], axis=1) > _WIDE_LOW) | (wide[:, 5] > _WIDE_ALL)] = np.inf
    best = int(np.argmin(score))
    return best if score[best] < score[0] - _DRAW_KEEP else 0


# ----------------------------------------------------------------------------------------------
# loudness (BS.1770 integrated)
# ----------------------------------------------------------------------------------------------

_KW: dict[int, np.ndarray] = {}           # immutable K-weighting tables per block length


def _k_weight(bl: int) -> np.ndarray:
    w = _KW.get(bl)
    if w is None:
        f = np.maximum(np.fft.rfftfreq(bl, 1.0 / SR), 1e-3)
        g = 10.0 ** (3.99984385397 / 20.0)
        s = 1j * f / 1681.9744509555319
        q = 0.7071752369554193
        h1 = (g * s * s + math.sqrt(g) * s / q + 1.0) / (s * s + s / q + 1.0)
        s2 = 1j * f / 38.13547087613982
        h2 = (s2 * s2) / (s2 * s2 + s2 / 0.5003270373253953 + 1.0)
        w = np.abs(h1 * h2) ** 2
        w[1:-1] *= 2.0
        w.setflags(write=False)
        _KW[bl] = w
    return w


def _lufs(x: np.ndarray) -> float:
    """Integrated loudness of a stereo signal (400 ms blocks, 100 ms hop, -70 / -10 LU gates)."""
    bl, hop = int(0.4 * SR), int(0.1 * SR)
    n = x.shape[1]
    if n < bl:
        x = np.concatenate([x, np.zeros((x.shape[0], bl - n))], axis=1)
        n = bl
    nb = 1 + (n - bl) // hop
    w = _k_weight(bl)
    z = np.empty(nb)
    for i in range(nb):
        p = np.abs(np.fft.rfft(x[:, i * hop: i * hop + bl], axis=1)) ** 2
        z[i] = float(np.sum(p * w)) / (bl * bl)
    lk = -0.691 + 10.0 * np.log10(np.maximum(z, 1e-12))
    gate = lk > -70.0
    if not np.any(gate):
        return -120.0
    rel = -0.691 + 10.0 * math.log10(max(float(np.mean(z[gate])), 1e-12)) - 10.0
    g2 = gate & (lk > rel)
    if not np.any(g2):
        return -120.0
    return -0.691 + 10.0 * math.log10(max(float(np.mean(z[g2])), 1e-12))


def _clip_drive(top_db: float) -> float:
    """Drive of the cubic soft clipper (``fx.waveshape`` 'soft') that takes ``top_db`` off a peak."""
    lo, hi = 0.05, 4.0
    for _ in range(40):
        g = 0.5 * (lo + hi)
        v = min(g, 1.5)
        cut = 20.0 * math.log10(g / (v - (4.0 / 27.0) * v ** 3))
        if cut < top_db:
            lo = g
        else:
            hi = g
    return 0.5 * (lo + hi)


def _clip(x: np.ndarray, top_db: float, os: int = 2) -> np.ndarray:
    """Soft-then-hard clip of the top ``top_db`` dB (input peak 1), result re-normalised to peak 1."""
    y = fx.saturate(x, 20.0 * math.log10(_clip_drive(top_db)), "soft", os=os, comp=False)
    return y / (float(np.max(np.abs(y))) + 1e-12)


# The air a sampler's converter filters take off a break that is pitched up only a little: the thrifty rate of the
# S950 (its filters at 9 and 8.5 kHz) leaves a break played at 1.25 times its native tempo, as the slower styles play
# it, 2 dB short at 10 kHz and 17 dB at 12.5 kHz, and the hits sound as if under a blanket.  The producer gives back
# half of what is lost beyond the first _AIR_KEEP_DB, up to _AIR_MAX_DB, as a bell at 11 kHz (an octave wide) on the
# hits alone (_hit_gate): the stick and the cymbal onsets open up, the images the converter leaves above 13 kHz are
# lifted less than the band under them, and the hiss and the room between the hits stay where they were.  A break
# pitched up further, or sampled at a better rate, has lost less than that up there, even at the slowest tempo its
# style plays it, and gets nothing: the dull edge it keeps is the sampler's own colour.
_AIR_HZ = 11000.0
_AIR_KEEP_DB = 2.0
_AIR_MAX_DB = 3.0

# Breaks that turn boxy in a big room: (room from which it applies, the producer's cut).  The cross-stick, the
# shaker and the soft kick of a soul-jazz break leave its body to the room, and with the room microphones far up
# the room's boom at 160-200 Hz sits over everything that plays there: 2 dB less, an octave wide, and the kit
# sounds like a kit in a room again rather than a box.
_BOXY = {"rim_city": (0.8, [("peak", 180.0, -2.0, 1.0)])}


def _boxy(name: str, room: float) -> list:
    """The producer's cut for a break that turns boxy in a big room: an EQ list, empty for every other."""
    b = _BOXY.get(name)
    return list(b[1]) if b is not None and room >= b[0] else []


def _sampler_loss(color: str, speed: float) -> float:
    """dB that the converter filters of sampler ``color`` take off at 10 and 12.5 kHz (the mean of the two) once
    the break plays ``speed`` times its native tempo (``fx.rate_reduce``: anti-alias filter at 0.45 times the rate)."""
    rate, _bits, aa, _hold, rfc, ro, _drive = fx.SAMPLER_MODELS[color]
    spec = [("blp", rfc * speed, ro)] + ([("blp", 0.45 * rate * speed, aa)] if aa > 0 else [])
    h = np.abs(filt.response(np.array([10000.0, 12500.0]), spec))
    return float(-np.mean(20.0 * np.log10(np.maximum(h, 1e-6))))


def _hit_gate(x: np.ndarray) -> np.ndarray:
    """0..1 per sample: how far the 5-10 kHz band of ``x`` stands over its median, nothing up to 6 dB over it and
    all from 12 dB over it, rising a hop (1.3 ms) ahead of a hit and falling by 1/e in 25 ms after it: a hit's crack
    and the onset of its cymbal are inside, the hiss and the room between the hits are not."""
    hop = 64
    n = x.shape[1]
    m = max(1, n // hop)
    band = filt.eq(x.mean(axis=0), [("hp", 5000.0, 0.7071), ("lp", 10000.0, 0.7071)], tail=0.0)
    lv = 10.0 * np.log10(np.mean(np.square(band[:m * hop]).reshape(m, hop), axis=1) + 1e-20)
    g = np.clip((lv - float(np.median(lv)) - 6.0) / 6.0, 0.0, 1.0)
    g[:-1] = np.maximum(g[:-1], g[1:])
    rel = math.exp(-hop / (0.025 * SR))
    gl = g.tolist()
    for i in range(1, m):
        gl[i] = max(gl[i], gl[i - 1] * rel)
    return np.interp(np.arange(n), np.arange(m) * hop + 0.5 * hop, np.asarray(gl))


# ----------------------------------------------------------------------------------------------
# a recorded kit
# ----------------------------------------------------------------------------------------------

_REC_PEAK_DB = -3.0           # peak of a recorded stroke at vel 1 and gain_db 0, as kit.hit has it
_REC_TUNE = (0.5, 2.0)        # a recorded drum is resampled by no more than this to reach the modelled drum's pitch
# How long the modelled piece takes to fall by 20 dB from its loudest 5 ms: a * exp(-b * damp) * vel ** c seconds
# (a, b, c), measured on kit.hit over the four kits (within 6-18 %).  A recording that rings longer than that is
# damped down to it; the pieces that are not here ring as they were recorded.
_REC_DECAY = {"kick": (0.340, 2.01, 0.0), "tom_hi": (0.187, 1.01, 0.0), "tom_lo": (0.340, 1.42, 0.0),
              "hat_closed": (0.049, 1.38, 0.50), "hat_half": (0.235, 1.34, 0.36)}


def _rec_entries(pack) -> list:
    """The entries of the sample pack ``pack`` that stand for a piece of the kit, sorted by id; none when one
    of the pack's sets is damaged (``sampler.damaged``): a kit plays whole or not at all."""
    if not isinstance(pack, str) or not pack:
        return []
    from . import sampler                  # (lazy, as the kit is)

    found = sampler.manifest()
    if any(name == pack or name.startswith(pack + ".") for name in getattr(sampler, "damaged", dict)()):
        return []
    return [found[i] for i in sorted(found) if i.startswith(pack + ".") and found[i]["kind"] in _BUS_OF]


def _rec_digest(entries: list) -> str:
    h = hashlib.blake2b(digest_size=16)
    for e in entries:
        h.update(f"{e['id']}|{e['sha']}|{e['kind']}|{e['art']}|{e['vel']!r}|{e['rr']}|{e['gain_db']!r}\n".encode())
    return h.hexdigest()


def kit_digest(pack: str = "") -> str:
    """What a request names the recorded kit ``pack`` by (``render(kit=pack, kit_sha=kit_digest(pack))``): a
    digest over its entries as they are in the pack's index now.  "" when there is no such pack, when none of its
    entries is a piece of the kit, or when a file of it is damaged: then there is nothing to ask for."""
    try:
        entries = _rec_entries(pack)
        return _rec_digest(entries) if entries else ""
    except Exception:                       # noqa: BLE001 - a broken pack is no pack
        return ""


def _rec_d20(x: np.ndarray) -> float:
    """Seconds from the loudest 5 ms of ``x`` to the last moment its level is within 20 dB of them."""
    w = int(0.005 * SR)
    c = np.cumsum(np.concatenate([np.zeros(w), x * x, np.zeros(w)]))
    e = c[w:] - c[:-w]
    i = int(np.argmax(e))
    return max(1, int(np.nonzero(e[i:] >= 0.01 * e[i])[0][-1])) / SR


def _rec_kit(pack, sha) -> dict | None:
    """The recorded kit that a request names: piece -> velocity layers ``[(vel, [recording, ...]), ...]``, each
    recording a dict with its audio (mono, peak 1), its gain at vel 1 and the fundamental its ``art`` gives (0:
    none).  None, which is the modelled kit, for no pack, for a digest that is not the one of the pack on disk,
    and for a pack of which one file cannot be read or is not the file its entry names."""
    if not pack or not isinstance(sha, str) or not sha:
        return None
    try:
        from . import sampler

        entries = _rec_entries(pack)
        if not entries or _rec_digest(entries) != sha:
            return None
        out: dict = {}
        for e in sorted(entries, key=lambda e: (e["kind"], e["vel"], e["rr"], e["id"])):
            x = np.asarray(sampler.audio(e["id"], e["sha"]), dtype=np.float64)
            if x.ndim > 1:
                x = x.mean(axis=0)
            pk = float(np.max(np.abs(x))) if x.size >= 64 else 0.0
            if not math.isfinite(pk) or pk <= 1e-9:
                return None
            art = e["art"]
            f0 = float(art[1:]) if len(art) > 1 and art[0] == "f" and art[1:].isdigit() else 0.0
            layers = out.setdefault(e["kind"], [])
            if not layers or layers[-1][0] != e["vel"]:
                layers.append((e["vel"], []))
            layers[-1][1].append({"x": x / pk, "gain": core.db2lin(_REC_PEAK_DB + e["gain_db"]), "f0": f0})
        return out
    except Exception:                       # noqa: BLE001 - whatever is wrong with a pack: the modelled kit plays
        return None


def _rec_hit(layers: list, turn: dict, first: int, vel: float, f_drum: float, decay) -> np.ndarray:
    """One stroke on a recorded piece -> mono float64, onset at sample 0.

    layers  the piece's velocity layers (``_rec_kit``); the one nearest ``vel`` plays, its recordings in turn
    turn    how many strokes each layer of this piece has played in this performance (counted here)
    first   the recording a layer starts its turns with (the take: another take, another order)
    f_drum  Hz the modelled drum is tuned to (0: the piece has no pitch to follow)
    decay   (a, b * damp, c) of ``_REC_DECAY`` for this stroke's damping, None: as recorded"""
    vel = max(vel, 1e-3)
    lv, pool = min(layers, key=lambda layer: abs(math.log(layer[0] / vel)))
    k = turn.get(lv, first)
    turn[lv] = k + 1
    r = pool[k % len(pool)]
    if "y" not in r:                        # the recording at this break's tuning, once per render
        y = r["x"]
        if r["f0"] > 0.0 and f_drum > 0.0:
            ratio = min(_REC_TUNE[1], max(_REC_TUNE[0], f_drum / r["f0"]))
            if abs(ratio - 1.0) > 1e-3:
                y = core.resample(y, ratio)
                y = y / (float(np.max(np.abs(y))) + 1e-12)
        r["y"], r["d20"], r["top"] = y, _rec_d20(y), int(np.argmax(np.abs(y)))
    x = r["y"] * (r["gain"] * vel ** 1.5)
    if decay is not None:
        want = decay[0] * math.exp(-decay[1]) * vel ** decay[2]
        if 0.0 < want < r["d20"]:           # 20 dB in ``want`` seconds instead of in d20: the rest from the peak on
            t = np.maximum(np.arange(len(x)) - r["top"], 0) / SR
            x *= np.exp(-math.log(10.0) * (1.0 / want - 1.0 / r["d20"]) * t)
    return x


# ----------------------------------------------------------------------------------------------
# render
# ----------------------------------------------------------------------------------------------


def _num(v, default: float) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _unit(v, default: float) -> float:
    return min(1.0, max(0.0, _num(v, default)))


def _int(v) -> int:
    try:
        return int(v) % 1000003
    except (TypeError, ValueError, OverflowError):
        return 0


def _geometry(bpm: float, native: float, n_loop: int) -> tuple:
    """Output samples <-> native samples of a break played at ``bpm``: (output samples of its 4 bars, of all
    of its output, of the pre-roll that warms the chain up; native samples of that pre-roll, native samples
    before the first arrival, native samples the output needs)."""
    speed = bpm / native
    n_bars = int(round(960.0 / bpm * SR))                     # 4 bars at the target tempo
    n_out = n_bars + int(0.25 * SR)
    m_pre = int(math.ceil(0.35 * SR / speed))                 # pre-roll (output samples) that warms the chain up
    n_pre = min(n_loop, int(math.floor(speed * m_pre)))
    lead = speed * (PRE + m_pre) - n_pre                      # native samples before the first arrival
    n_nat = int(speed * (n_out + 48)) + 8                     # native samples the output needs
    return n_bars, n_out, m_pre, n_pre, lead, n_nat


def render(name: str = "", bpm: float = 168.0, seed: int = 0, take: int = 0, color: str = "s950",
           crush: float = 0.5, room: float = 0.5, kit: str = "", kit_sha: str = "") -> dict:
    """Perform, record, sample and pitch up one break; see the module docstring and the contract.

    ``name``: a ``CATALOG`` key ("" = pick by ``seed``, unknown = the first break).  ``bpm`` is clamped
    to 0.5 .. 2.5 times the break's native tempo (the returned ``"bpm"`` is the one used).  ``seed``
    varies the kit and the session (tuning within +-0.1 semitone, microphone distances, room, record
    noise), ``take`` the performance.  ``color``: sampler model of ``fx.SAMPLER_MODELS``.  ``crush``
    0..1: how hard the producer's EQ / compressor / clipper are driven.  ``room`` 0..1: dead booth ..
    live room with the room microphones up.  ``kit`` and ``kit_sha``: a recorded kit (a sample pack and the
    digest ``kit_digest(kit)`` of its files) for the drummer to play instead of the modelled one; a request without
    them is the request it always was, and one whose pack is not there, or is not the one the digest names, is
    played by the modelled kit.
    """
    return _render(name, bpm, seed, take, color, crush, room, kit, kit_sha)[0]


def _render(name, bpm, seed, take, color, crush, room, kit="", kit_sha=""):
    """``render`` plus a dict of internals for the test scripts (strokes, clip amount, ...)."""
    from . import kit as _kit              # the drums (lazy: keeps this module's import light)

    seed, take = _int(seed), _int(take)
    names = list(CATALOG)
    if not isinstance(name, str) or name not in CATALOG:
        name = names[seed % len(names)] if name in ("", None) else names[0]
    entry, g = CATALOG[name], _GROOVES[name]
    native = float(entry["native_bpm"])
    bpm = min(2.5 * native, max(0.5 * native, _num(bpm, 168.0)))
    speed = bpm / native
    crush, room = _unit(crush, 0.5), _unit(room, 0.5)
    if not isinstance(color, str) or color not in fx.SAMPLER_MODELS:
        color = "s950"

    # ---- the performance ----
    hits, t16 = _perform(name, entry, g, take)
    t0 = min(h.t + _ARRIVE[_BUS_OF[h.piece]] for h in hits if h.slot == 0 and h.grid)
    for h in hits:
        h.t -= t0
    onset = [None] * SLOTS                  # first recorded arrival per slot (native seconds)
    voices: list[list] = [[] for _ in range(SLOTS)]
    for h in hits:
        if 0 <= h.slot < SLOTS:
            voices[h.slot].append((h.voice, h.vel))
            if h.grid:
                a = h.t + _ARRIVE[_BUS_OF[h.piece]]
                if onset[h.slot] is None or a < onset[h.slot]:
                    onset[h.slot] = a

    # ---- geometry: output samples <-> native samples ----
    n_loop = int(round(SLOTS * t16 * SR))                     # 4 bars at the native tempo
    n_bars, n_out, m_pre, n_pre, lead, n_nat = _geometry(bpm, native, n_loop)
    lead_ref, n_nat_ref = _geometry(_REF_BPM, native, n_loop)[4:]

    # ---- the kit ----
    srng = core.rng_for("breakbeat.session", name, seed)
    tune, damp, trim = g.get("tune", {}), {**_DAMP, **g.get("damp", {})}, g.get("trim", {})
    detune = {p: float(srng.normal(0.0, 0.1)) for p in sorted(_BUS_OF)}
    kname = entry["kit"]
    foot = float(g.get("foot", 0.5))
    own_damp: dict = {}
    for h in hits:                          # the foot on the hi-hat pedal: how many closed strokes sizzle
        if h.piece != "hat_closed":
            continue
        if foot >= 0.67 or (foot >= 0.34 and h.vel >= 0.66):
            h.piece = "hat_half"
            own_damp[id(h)] = min(1.0, max(0.0, 1.0 - 1.5 * (foot - 0.5)))
        else:
            own_damp[id(h)] = min(1.0, max(0.0, 0.5 - 0.6 * foot))
    plan = _pool(hits)
    rec = _rec_kit(kit, kit_sha) if kit else None         # a recorded kit, or None: every stroke is kit.hit
    turns: dict = {}
    for h in hits:
        if plan.get(id(h), h) is not h:
            continue
        if rec is not None and h.piece in rec:
            drum = _kit.KITS[kname if kname in _kit.KITS else "funk"]
            semis = float(tune.get(h.piece, 0.0)) + detune[h.piece]
            f_drum = float(drum["tuning"].get(h.piece, 0.0)) * 2.0 ** (semis / 12.0)
            law, dmp = _REC_DECAY.get(h.piece), own_damp.get(id(h), damp.get(h.piece))
            if law is not None and dmp is None and isinstance(drum.get(h.piece), dict):
                dmp = drum[h.piece].get("damp")             # the kit's own, as kit.hit takes it
            x = _rec_hit(rec[h.piece], turns.setdefault(h.piece, {}), take, round(h.vel, 4), f_drum,
                         None if law is None or dmp is None else (law[0], law[1] * float(dmp), law[2]))
        else:
            x = np.asarray(_kit.hit(kit=kname, piece=h.piece, vel=round(h.vel, 4), var=h.var, seed=seed,
                                    tune=float(tune.get(h.piece, 0.0)) + detune[h.piece],
                                    damp=own_damp.get(id(h), damp.get(h.piece))),
                           dtype=np.float64)
        if x.ndim > 1:
            x = x.mean(axis=0)
        if len(x) > n_loop:
            x = core.declick(x[:n_loop], 0, 2048)
        h.x = x
    prng = core.rng_for("breakbeat.pool", name, take)
    for h in hits:                          # shared cymbal renders: own level, own brightness
        src = plan.get(id(h), h)
        if src is h:
            continue
        x = src.x * (h.vel / src.vel) ** 1.45
        a = float(prng.uniform(-0.12, 0.12))
        x[1:] += a * np.diff(src.x) * (h.vel / src.vel) ** 1.45
        h.x = x
    hatf = [h for h in hits if h.voice in _HATS]

    def lay(at: float, n_need: int, keep: bool) -> tuple:
        """The dry buses (8, n) with every stroke ``at`` native samples after its time, long enough for ``n_need``
        native samples and for what still rings after bar 4: (buses, which are used, samples of that ring).
        ``keep``: the strokes keep their audio for another layout."""
        for h in hits:
            h.n0 = int(round(at + h.t * SR))
        xs = {id(h): h.x for h in hits}
        for h in hatf:                      # an open hat rings until the next hat stroke or the foot closes it
            if h.voice not in ("open", "half"):
                continue
            best = None
            for o in hatf:
                if o is h:
                    continue
                gap = (o.n0 - h.n0) % n_loop
                if gap > int(0.025 * SR) and (best is None or gap < best[0]):
                    best = (gap, o)
            if best is None:
                continue
            gap, o = best
            i0 = gap - (int(0.004 * SR) if o.voice in ("hat", "pedal") else 0)
            nf = int(0.020 * SR)
            if i0 + nf < len(xs[id(h)]):
                x = xs[id(h)][:i0 + nf].copy()
                x[i0:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(nf) + 0.5) / nf)
                xs[id(h)] = x
        end = max([0] + [h.n0 + len(xs[id(h)]) for h in hits])
        ring = max(n_need - n_loop, min(end - n_loop, int(3.5 * SR)) + irs[0].shape[1])
        ring = int(min(n_loop, max(ring, 0)))
        bus = np.zeros((len(_BUSES), n_loop + ring))
        used = [False] * len(_BUSES)
        for h in hits:
            b = _BUS_OF[h.piece]
            core.mix_into(bus[b], xs.pop(id(h)), h.n0, core.db2lin(_LEVEL[h.piece] + float(trim.get(_BUSES[b], 0.0))))
            used[b] = True
            if not keep:
                h.x = None
        if used[0] or used[1] or used[3] or used[4]:
            bus[1] += _buzz(bus, core.rng_for("breakbeat.buzz", name, seed), float(g.get("buzz", 0.05)))
            used[1] = True
        return bus, used, ring

    # ---- the studio (linear), wrapped around the loop point ----
    rt60, room_db = g.get("room", (0.34, -17.0))
    st = {
        "spread": float(srng.uniform(0.94, 1.06)),
        "oh_db": 0.0,
        "refl": 0.55 + 0.9 * room,
        "eq_oh": [("hp", 110.0, 0.7), ("hs", 8000.0, -3.0 + 5.0 * float(entry["bright"])), ("lp", 16000.0, 0.7)],
        "room_gain": core.db2lin(room_db) * (room / 0.5),
    }
    # what comes after the studio and is linear (the record's EQ at the native pitch, the producer's desk EQ and
    # his last touches) or holds the hits down (his compressor): the room's versions are judged through it as well
    bright = float(entry["bright"])
    chain = {
        "record": [("peak", 68.0, 1.8, 1.0), ("peak", 30.0, -2.5, 1.2), ("hp", 34.0, 0.7), ("hs", 10000.0, -1.5),
                   ("lp", (14500.0 + 4000.0 * bright) * native / 168.0, 0.6),
                   ("tilt", float(srng.uniform(-0.25, 0.25)))],
        "desk": [("hp", 50.0 + 20.0 * crush, 0.75), ("peak", 105.0, 1.5 + 3.0 * crush, 0.9),
                 ("peak", 480.0, -1.0 - 2.5 * crush, 1.3), ("peak", 3600.0, 1.0 + 2.5 * crush, 0.8),
                 ("hs", 11000.0, 0.5 + 3.0 * crush)],
        "comp": {"thresh_db": -(6.0 + 6.0 * crush) * 4.0 / 3.0, "ratio": 4.0, "attack_ms": 1.5,
                 "release_ms": 95.0 - 50.0 * crush, "knee_db": 4.0, "detector": "peak"},
        "last": [("peak", 2450.0, -3.5, 1.5), ("peak", 10000.0, float(g.get("air", 0.0)), 1.2), ("lp", 13500.0, 0.9)],
    }
    # the room pair: the session's own and, only when the room microphones are up, its versions with a later side
    ir = _narrowed(np.asarray(fx.reverb_ir(t60=rt60 * (0.7 + 0.6 * room), predelay=0.006, bright=0.65,
                                           bass_mult=1.3, er_level_db=-3.0, er_span=0.03, er_count=10, build=0.012,
                                           lo_cut=90.0, hi_cut=11000.0, width=0.6, seed=1 + seed % 7),
                              dtype=np.float64))
    irs = _shifted(ir) if st["room_gain"] > 0.0 else [ir]
    draw = 0
    if len(irs) > 1:
        # the version is chosen on the buses as a build at _REF_BPM lays them out: the pre-roll of another tempo
        # moves every stroke by a few dozen samples (-48 .. +32 from 120 to 200 BPM) and the end of the buses by
        # thousands, the choke of an open hat and the stretch of the wires' noise under each hit with it, and the
        # estimate by up to 0.013 dB, which tips a near tie between two versions
        other = (lead_ref, n_nat_ref) != (lead, n_nat)
        bus, used, ring = lay(lead_ref, n_nat_ref, other)
        probes = [(int(round(lead_ref + onset[k] * SR)), b, w) for k, b, w in _probes(voices, onset)]
        draw = _room_draw(bus, n_loop, used, st, irs, _REF_BPM / native, probes, chain)
        if other:
            del bus
            bus, used, ring = lay(lead, n_nat, False)
    else:
        bus, used, ring = lay(lead, n_nat, False)
    nb = bus.shape[1]
    st["ir"] = irs[draw]
    mix = _record(bus, used, st)
    del bus
    mix[:, :ring] += mix[:, n_loop:n_loop + ring]
    if n_nat > nb:
        mix = np.concatenate([mix, np.zeros((2, n_nat - nb))], axis=1)
    y = np.concatenate([mix[:, n_loop - n_pre:n_loop], mix[:, :n_nat]], axis=1)
    del mix

    # ---- tape and vinyl ----
    ref = float(np.max(np.abs(y))) + 1e-12
    y = fx.saturate(y * (0.7 / ref), float(g.get("tape", 6.0)), "tape")
    y = filt.eq(y, chain["record"], tail=0.1)
    y *= 0.9 / (float(np.max(np.abs(y))) + 1e-12)
    y += fx.vinyl_noise(y.shape[1], seed=seed, crackle_per_s=2.5, crackle_db=-40.0, dust_db=-60.0, rumble_db=-58.0)

    # ---- the sampler, variable clock ----
    y = fx.sampler_color(y, color)
    w = core.resample(y, speed, half=10)
    del y

    # ---- the producer: desk EQ, compressor, clip ----
    w = filt.eq(w, chain["desk"], tail=0.1)
    if w.shape[1] < m_pre + n_out:
        w = np.concatenate([w, np.zeros((2, m_pre + n_out - w.shape[1]))], axis=1)
    w *= 1.0 / (float(np.max(np.abs(w[:, m_pre:m_pre + n_bars]))) + 1e-12)
    dry = w
    # 4:1 with 6 + 6 c dB of gain reduction on the loudest hit; the attack lets 1-2 ms of crack through,
    # the release brings the room, the wires and the cymbals up between the hits
    w = fx.compress(w, **chain["comp"])
    loud = np.abs(dry[0]) > 0.05
    gr_max = float(-20.0 * np.log10(np.min(np.abs(w[0][loud]) / np.abs(dry[0][loud])))) if np.any(loud) else 0.0
    del dry
    w = w[:, m_pre:m_pre + n_out]
    w *= 1.0 / (float(np.max(np.abs(w))) + 1e-12)
    air = min(_AIR_MAX_DB, 0.5 * (_sampler_loss(color, speed) - _AIR_KEEP_DB))
    gate = _hit_gate(w) if air > 0.0 else None
    # his last touch, and on a boxy break in a big room one more: taken after the room is chosen, so the choice
    # does not change
    last = chain["last"] + _boxy(name, room)

    def master(top_db: float, os: int) -> np.ndarray:
        # clip, then the top octaves are soft-clipped on their own (the dense "air" of a sampled record)
        o = fx.air_sat(_clip(w, top_db, os), fc=4000.0, thresh=1.3, os=os)
        if gate is not None:
            o += gate * (filt.eq(o, [("peak", _AIR_HZ, air, 1.0)], tail=0.02) - o)
        # the saturator makes its own harmonics above 12 kHz on every hit: the sampler's output filter
        # (12 dB/octave at 13.5 kHz) and the producer's last touch at 10 kHz come after it
        o = filt.eq(o, last, tail=0.02)
        o = fx.mono_below(o, 95.0)
        o -= np.mean(o[:, :n_bars], axis=1, keepdims=True)
        o *= core.db2lin(-1.0) / (float(np.max(np.abs(o))) + 1e-12)
        return o

    target = -13.6 + 1.6 * crush
    top = 3.0 + 4.0 * crush
    lift = 0.0
    lk0 = None
    for it in range(3):
        out = master(top, 2)
        lk = _lufs(out)
        if lk0 is None:
            lk0 = lk
        err = target - lk
        new = min(9.0, max(1.5, top + err / 0.8))
        if abs(err) <= 0.5 or abs(new - top) < 0.05 or it == 2:
            break
        top = new
    del w

    # ---- slice points ----
    t16o = 15.0 / bpm
    starts = np.zeros(SLOTS + 1, dtype=np.int64)
    dev = np.zeros(SLOTS, dtype=np.float64)
    arrive = sorted(int(round((h.t + _ARRIVE[_BUS_OF[h.piece]]) / speed * SR)) for h in hits)
    for k in range(1, SLOTS):
        if onset[k] is None:
            c = int(round(k * t16o * SR))
            near = [q for q in arrive if c - 192 < q + PRE <= c + 24]
            starts[k] = near[0] if near else c          # never through a grace note or a stick bounce
        else:
            starts[k] = int(round(onset[k] / speed * SR))
        starts[k] = max(starts[k], starts[k - 1] + 64)
        dev[k] = starts[k] / SR - k * t16o
    starts[SLOTS] = max(n_bars + PRE, starts[SLOTS - 1] + 64)
    n_fi = 40
    out[:, :n_fi] *= 0.5 - 0.5 * np.cos(np.pi * (np.arange(n_fi) + 0.5) / n_fi)
    s_end = int(min(starts[SLOTS], n_out - 2))
    n_fo = n_out - s_end
    out[:, s_end:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(n_fo) + 1.0) / n_fo)
    audio = out.astype(np.float32)

    kick = np.zeros(SLOTS, dtype=np.float32)
    snare = np.zeros(SLOTS, dtype=np.float32)
    hat = np.zeros(SLOTS, dtype=np.float32)
    energy = np.zeros(SLOTS, dtype=np.float32)
    label = []
    for k in range(SLOTS):
        for v, vel in voices[k]:
            if v == "kick":
                kick[k] = max(kick[k], vel)
            elif v == "ghost" or v in _SNARES:
                snare[k] = max(snare[k], vel)
            elif v in _HATS or v in ("ride", "bell"):
                hat[k] = max(hat[k], vel)
        label.append(_label(voices[k]))
        seg = audio[:, starts[k]:starts[k + 1]].astype(np.float64)
        energy[k] = math.sqrt(float(np.mean(seg * seg))) if seg.size else 0.0
    res = {
        "audio": audio, "starts": starts, "pre": PRE, "dev": dev.astype(np.float32),
        "swing": float((float(entry["swing"]) - 0.5) * 2.0 * t16o), "label": label,
        "kick": kick, "snare": snare, "hat": hat, "energy": energy,
        "bpm": float(bpm), "native_bpm": native, "speed": float(speed), "name": name, "bars": BARS,
    }
    info = {"hits": hits, "clip_db": top, "lift_db": lift, "lufs_first": lk0, "gr_max": gr_max, "onset": onset,
            "t16": t16, "rendered": sum(1 for h in hits if plan.get(id(h), h) is h), "color": color,
            "room_draw": draw, "air_db": max(0.0, air), "kit": kit if rec is not None else ""}
    if kit and rec is None:
        # the request names a recorded kit that could not be had: this is the modelled break, and it says so, so
        # that the bank does not keep it on disk under a key that names the recordings (bank._obtain)
        res["stand_in"] = True
    return res, info


# ----------------------------------------------------------------------------------------------
# sound sheet:  python3 -m junglekit.audio.breakbeat OUTDIR
# ----------------------------------------------------------------------------------------------


def _wav(path: str, x: np.ndarray) -> None:
    import wave

    pcm = (np.clip(np.asarray(x, dtype=np.float64).T, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def _main(argv: list) -> int:
    import os
    import time

    out = argv[1] if len(argv) > 1 else "breakbeat_sheet"
    os.makedirs(out, exist_ok=True)
    lines = []

    def one(tag: str, **kw) -> None:
        t = time.perf_counter()
        r = render(**kw)
        dt = time.perf_counter() - t
        a = r["audio"].astype(np.float64)
        pk = 20.0 * math.log10(float(np.max(np.abs(a))) + 1e-12)
        rms = 10.0 * math.log10(float(np.mean(a[:, :int(r["starts"][-1])] ** 2)) + 1e-20)
        _wav(os.path.join(out, tag + ".wav"), r["audio"])
        lab = "".join(r["label"])
        lines.append(f"{tag}: {r['name']} native {r['native_bpm']:.0f} -> {r['bpm']:.0f} BPM (x{r['speed']:.3f}), "
                     f"peak {pk:.2f} dBFS, {_lufs(a):.1f} LUFS, crest {pk - rms:.1f} dB, {dt:.2f} s")
        lines.append("    " + " ".join(lab[i:i + 16] for i in range(0, SLOTS, 16)))
        print(lines[-2])
        print(lines[-1])

    for i, name in enumerate(CATALOG):
        one(f"{i + 1:02d}_{name}_168", name=name)
    first = next(iter(CATALOG))
    for tk in (1, 2):
        one(f"take{tk}_{first}_168", name=first, take=tk)
    one(f"native_{first}", name=first, bpm=CATALOG[first]["native_bpm"])
    for c in fx.SAMPLER_MODELS:
        if c != "s950":
            one(f"color_{c}_{first}_168", name=first, color=c)
    for cr in (0.0, 1.0):
        one(f"crush{int(cr * 100):03d}_{first}_168", name=first, crush=cr)
    for rm in (0.0, 1.0):
        one(f"room{int(rm * 100):03d}_{first}_168", name=first, room=rm)
    with open(os.path.join(out, "index.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(_main(sys.argv))
