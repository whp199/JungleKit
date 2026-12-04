# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cymbals, hi-hats, tambourine and shaker of the four acoustic kits (funk, soul, jazz, rock70).

    hit(kit, piece, vel, var, seed, tune, damp) -> mono float32

    pieces  hat_closed  hat_half  hat_open  hat_pedal  ride  ride_bell  crash  tambourine  shaker

Same conventions as ``kit.hit`` (which forwards these names here): the dry sound 30 cm away, no
room, no tape, onset at sample 0, natural decay (the caller chokes an open hat), peak
-3 dBFS + 30 log10(vel) (+-0.7 dB from take to take).  Everything is synthesised.  The metal is
a sum of partials, never filtered noise with an envelope; noise appears only where the real thing
is noise: the turbulent first moments of a hard blow, the air between the hats, the chatter of
their rims, the beads of a shaker.

The plate: what a cymbal is
    A cymbal is a thin bronze plate with hundreds of bending modes.  Their frequencies follow
    Chladni's law f(m, n) = f20 * ((m + 2n) / 2) ** 1.87 (m nodal diameters, n nodal circles) with
    f20 = 39 Hz * (18 in / diameter) ** 2 * thickness in mm: 68 Hz for a 14 in medium hi-hat top,
    50 Hz for a 20 in ride, 47 Hz for a 16 in crash, 34 Hz for a thin 18 in crash.  Every mode with
    m >= 1 is a pair split by 0.04-2 % (median 0.3 %): the low partials beat slowly, as they do on
    bronze.  Each family of nodal circles sits a little off the law and each mode is scattered, so
    the series is inharmonic from the first partial and statistically dense from 2-3 kHz on (the
    count per third octave grows as f ** 1.07).  Above 3-4 kHz a plate has more partials per
    auditory filter than anybody can hear apart: beyond 24 per ERB (14 for each of the two hi-hat
    cymbals) the surplus is left out at random and the rest made stronger by the same factor.  That
    leaves 760-810 partials for a pair of hats and 575-695 for a ride or crash below 21.5 kHz.
    The partial set, each partial's decay scatter (sigma 15 %), how well it reaches the microphone
    (sigma 3 dB) and a third-octave colour of the plate (+-1.3 dB) are drawn once per kit and
    cymbal from a seeded generator and cached: that is the instrument, it never changes.

The stroke: what var and seed change
    A stroke decides how strongly each partial is driven, never where it sits.  The piece has a
    third-octave table of band levels at full bloom and a table of T60 per frequency; a partial gets
    band level / sqrt(partials in the band) times sqrt(e + (1 - e) g^2), g normal.  ``e`` is how
    evenly the blow drives the plate: 0.55 for a crash on the edge, 0.3 for the ride's bow.  g is
    correlated with the plate's own pattern, strongly below 1 kHz and hardly above 5 kHz, so the
    low "notes" of a cymbal stay recognisable while the wash is new every time.
    ``var`` is the take: where the stick lands (edge to bow: +-1.5 dB of tilt, the tick +-0.5 dB),
    +-0.3 dB/oct of brightness, the decay (+-5 % on hats where a foot is involved, +-2 % on a free
    cymbal) and the hand (odd = left: 0.15 dB weaker, more tip, the other stick).  ``seed`` redraws
    what no drummer controls: the fine excitation, +-0.5 dB of level.  The phase of a partial (the
    sign of its pattern under stick and microphone) belongs to the plate below 1 kHz and is new
    with every take above 4 kHz.  Third-octave levels of the first 60 ms differ by 0.7-2 dB (rms)
    between takes, and the same low partial by 3-5 dB.

How a partial comes up and dies
    a(t) = exp(-t ln(1000) / T60) * [(1 - d) (1 - exp(-rho t)) + d (1 - exp(-beta t)) ** 2]
    The first term is what the stick puts in directly (it follows the tick within 0.2-3 ms, the
    time the bending wave needs to cross the plate a few times).  The second is the energy
    that reaches the partial through the plate's nonlinearity, the bloom: d is its share (crash
    0.45 at 1.5 kHz, 0.88 at 10 kHz, times sqrt(vel)) and beta its time (90 % after 6 ms at
    1.5 kHz and 20 ms at 16 kHz for a full crash, times vel ** -0.6).  So the highs of a crash
    arrive 10-20 ms after the lows, later and weaker for a soft stroke, and the highs then die
    faster than the mids because their T60 is shorter.  Ride and crash add a short-lived excess
    (the ride's ping: +5 to +9.5 dB over the wash at 2-10 kHz, T60 0.12-0.28 s; the crash's low
    thud).  All of it is a sum of decaying exponentials, 3000-5500 of them per stroke.

The engine
    y(t) = sum_k Re(z_k exp(s_k t)) is computed exactly, not from tables: within a chunk of H
    samples every component is (its phasor at the chunk start) x (its trajectory inside a chunk),
    so the audio is Re(Z E^T) with E (H, K) and Z (chunks, K), a real matrix product on the
    interleaved single-precision views.  Components are sorted by the time they fall 96 dB below
    the summed start level and rendered in runs of similar length (cut by dynamic programming over
    a measured cost model), so the short-lived majority costs almost nothing.  The product is
    sliced below the size at which a BLAS starts threads (``_mm``), so the samples do not depend
    on the thread count.  A component may start late (the contacts of a chick), on the exact sample.
    One core of a busy machine: 3-5 ms for a closed hat, 5-9 ms half open, 13-28 ms open, 32-70 ms
    for a ride or crash (they ring for 4-5 s), up to 90 ms when ``damp`` 0 lets them ring for 6-8 s.

On top of the partials
    tick        wood on bronze: the first dispersive bending-wave pulse, a band-limited impulse
                with the piece's own spectrum whose highs lead (delay ~ f ** -0.5), 2 ms at vel 1,
                longer and duller when soft; its level is tied to the energy of the first 8 ms
                (closed hat: the first 2 ms peak 1-4 dB over the ring that follows, least on the
                jazz hats and most on rock70; crash: 3-6 dB under it)
    stick       the stick's own modes (1.04 / 1.73 / 2.65 kHz, 9-16 ms), left stick 3 % sharp
    turbulence  band noise that blooms and dies with each band (crash -8 dB, open hat -12 dB, ride
                -16 dB, times vel ** 1.5): for a hard blow the first moments are a continuum
    swirl       ride and crash swing on the stand: three bands drift +-5-11 % at 1.3-2.2 Hz

Hi-hats: two cymbals on one rod (14 in, rock70 15 in; the bottom one is the heavier)
    closed   T60 45 ms at 250 Hz, 64 ms at 3 kHz, 36 ms at 16 kHz; soft strokes ring shorter
             (3-11 kHz: 61 ms at vel 1, 46 ms at 0.6, 39 ms at 0.3); the pressed edges stiffen the
             low modes (up to +22 %); the "chick": five chatter contacts within about 2 ms, each
             re-exciting a third of the partials
    half     T60 0.20-0.47 s, and the rims rattle (``_sizzle``).  The bottom cymbal sits tilted,
             so the rims are nearest at one place; they meet whenever the travel of the slow
             modes of both plates (below 250 Hz, knocked about by the collisions themselves, so
             a narrow-band random motion, not a hum) exceeds a gap that widens as that travel
             dies.  In contact they chatter: thousands of micro-impacts per second ring both
             plates for 20 ms, brighter than the stick does, 4.5 dB over the wash the stick left,
             which is itself held down by 16 dB while the rims keep meeting.  So the highs are
             bursts of 1-6 ms, some 140 a second at first and never two alike; they carry half
             of their energy within 20 ms and 95 % within 60 ms of a hard stroke (30 ms of a soft
             one), and against the dying ring they stand out for 0.1-0.15 s.  Then the clean ring
             is left.  Envelope above 2.5 kHz, 50-100 ms after a full stroke: it fluctuates by
             0.69-0.75 of its mean, 35-45 % of that at 40-250 Hz (0.52 and 4 % without the rattle;
             amplitude modulation by 0.5 x noise of 60-150 Hz gives 0.75 and 42 %), and no lag
             between 5 and 40 ms repeats (autocorrelation below 0.4)
    open     T60 2.0 s at 250 Hz, 1.2 s at 3 kHz, 0.8 s at 8 kHz, 0.4 s at 16 kHz; the rims are
             further apart and lose their excess travel quickly: a hard stroke makes them meet
             now and then for 0.1 s (fluctuation 0.57), a soft one (vel 0.3) hardly at all.  A
             tighter foot (``damp``) brings them closer: more rattle, shorter ring
    pedal    no stick: the rims meet at nine points within a few ms (rise 3-4 ms), spectrum centred
             on 1.6 kHz with the air squeezed out between the cymbals (0.5-3.2 kHz, -9 dB), T60
             45-66 ms.  A real foot chick is about 12 dB quieter than a stick: play it at vel 0.3-0.45
    Above vel 0.4 the shoulder of the stick meets the edge (+2 to +5 dB at 0.3-3 kHz, longer ring).
    ``damp`` is the foot: 0 loose (T60 x 1.8), 1 tight (x 0.55).  For ride and crash 1 is a strip
    of tape (T60 x 0.35) and 0 a cymbal hung free (x 1.5).  A loosened piece gets up to 1.7 times
    the room of the kit's own, so its ring ends at -72 dB and is not cut (open hats up to 4.4 s,
    ride and bell up to 8 s).

Ride (20 in; 22 in jazz and rock70) and its bell
    ride       tick + stick, the ping, and a wash that swells: 30-80 % of each partial above 1 kHz
               arrives through the bloom within 60-140 ms.  T60 4.6 s at 150 Hz, 3.5 s at 3 kHz,
               2.0 s at 10 kHz.  A quarter of a second after the stroke the wash sits 10 dB (jazz,
               soul), 12 dB (funk) or 14 dB (rock70) under the first 10 ms.
    ride_bell  the cup: 8 partial pairs at bell * (1, 1.93, 3.12, 4.48, 6.05, 7.8, 9.7, 11.8),
               bell = 610-780 Hz, T60 4.0-1.2 s, 22 dB stronger than under a bow stroke; the plate's
               wash 10 dB lower.  A soft stroke leaves the upper pairs out by the plate's own law
               (vel 0.3: -3 dB at 2.2 kHz, -9 dB at 8.4 kHz against the lowest pair)
Crash (16-18 in): edge blow, explosive bloom (the band above 6 kHz is 8 dB down in the first
    2 ms, within 3 dB of its maximum after 10 ms, within 1 dB after 15-20 ms, and peaks at
    30-40 ms), full band at the peak.  Measured T60 of the funk crash: 3.6 s at 500 Hz, 3.05 s at
    4 kHz, 2.8 s at 8 kHz, 2.6 s at 16 kHz (2.7-2.9 s at 8-16 kHz was measured on the reference;
    the thin jazz crash has 2.3 s, soul and rock70 2.8 s).  A soft crash is a dark gong: 0.75 dB
    less above 8 kHz for every dB of level, and no bloom below vel 0.4.
Tambourine: 6-16 pairs of jingles, each jingle a little dished bell of nine partials on a
    fundamental of 1.9-3.8 kHz (T60 0.06-0.4 s), each partial drawn once per kit.  var % 3 = 0 is a
    hit (all pairs thrown within 2-3 ms; the hand on the frame is a 235 / 410 / 790 Hz thump 20 dB
    under the jingles, 10 dB on the soul tambourine, which has a head), 1 a shake down, 2 a shake up
    (pairs arrive one after another over 20-40 ms); every pair bounces 2-7 times at shrinking
    intervals, each contact flat (bright) or edge-on (dull).
Shaker: beads in a shell.  Poisson grains (14-36 thousand per second at the densest) under the
    envelope of the bead cloud reaching the wall, with a rebound 25-30 ms later; the shell is 2-3
    broad resonances (3.4-12.5 kHz).  var % 2 = 0 is the forward stroke (rise 2.6 ms), 1 the softer,
    slower, duller back stroke (6.5 ms).  Beads differ and so do their knocks, but none is faster
    than the shell: a knock is bounded at 2.2 times the usual one.

Kits
    funk    crisp medium hats (closed centroid 7.0 kHz), 20 in ride, 16 in medium-thin crash
    soul    darker and looser (6.0 kHz, T60 x 1.15), 17 in crash, brass tambourine with a head
    jazz    thin and washy: light hats (6.5 kHz), a thin 22 in ride whose wash is 5 dB up, thin
            18 in crash
    rock70  heavy and bright: 15 in hats (7.2 kHz), heavy 22 in ride with a loud bell, 18 in crash

Velocity does more than level: -0.7 dB (hats; ride 0.6, crash 0.75) above 8 kHz and a further
-0.1 dB/oct above 5 kHz per dB of level, shorter decay on the hats, less and later bloom, less
turbulence, a longer and duller tick, tip instead of shoulder.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import filt, gen
from .core import LN1000, SR, db2lin, fade, fast_len, rng_for, trim_tail

VERSION = 2

PIECES = ("hat_closed", "hat_half", "hat_open", "hat_pedal", "ride", "ride_bell", "crash",
          "tambourine", "shaker")

_TWO_PI = 2.0 * math.pi
_CHLADNI = 1.87          # f(m, n) = f20 * ((m + 2n) / 2) ** _CHLADNI
_F_TOP = 21500.0         # highest partial that is synthesised
_F_GEN = 30000.0         # partials are generated up to here so that tuning down does not empty the top
_FLOOR_DB = -96.0        # a component is dropped once it is this far below the summed start level
_PER_ERB = 24.0          # partials kept per auditory filter where the plate has more (see _plate)
_Q_COMP = 0.92           # partials of a band decay at scattered rates (sigma 15 %), and the slow ones win:
#                          the median is set this much below the band T60 the tables ask for
_PEAK_DB = -3.0          # peak of a full stroke (vel 1.0), dBFS
_VEL_DB = 30.0           # peak falls by this many dB per decade of velocity (9 dB at vel 0.5), as in kit.hit

# ----------------------------------------------------------------------------- the instruments
#
# Third-octave band levels (dB, at full bloom, vel 1) and T60 (s) are breakpoint tables on a
# log-frequency axis.  Everything is for the "funk" kit; the other kits scale these.

KITS: dict[str, dict] = {
    "funk": {
        "desc": "crisp 14 inch medium hats, 20 inch medium ride, 16 inch medium-thin crash, "
                "single-row steel tambourine, tight metal shaker",
        "hats": dict(diam=14.0, thick=1.05, bottom=1.25, bright=0.8, t60=1.0, tick=0.0, damp=0.55,
                     mids=0.0, wash=0.0),
        "ride": dict(diam=20.0, thick=1.60, bright=0.0, t60=1.0, tick=0.0, damp=0.5, ping=0.0,
                     wash=0.0, bell=720.0, bell_db=0.0, bloom_time=1.0),
        "crash": dict(diam=16.0, thick=0.95, bright=0.0, t60=1.0, tick=0.0, damp=0.5,
                      bloom_time=1.0, noise=0.0),
        "tamb": dict(pairs=8, f0=2650.0, bright=0.0, t60=1.0, damp=0.5, thump=-21.0, loose=1.0),
        "shaker": dict(res=((6400.0, 3.0, 0.0), (10200.0, 4.0, -2.0)), hp=2600.0, rate=24000.0,
                       decay=0.016, damp=0.5, bright=0.0, knock=-34.0),
    },
    "soul": {
        "desc": "darker, looser 14 inch hats, dark 20 inch ride, 17 inch crash, brass tambourine "
                "with a head, gourd shaker",
        "hats": dict(diam=14.0, thick=0.95, bottom=1.12, bright=-2.0, t60=1.15, tick=-1.5, damp=0.42,
                     mids=1.5, wash=1.0),
        "ride": dict(diam=20.0, thick=1.45, bright=-1.5, t60=1.1, tick=-1.5, damp=0.5, ping=-2.0,
                     wash=2.0, bell=660.0, bell_db=-1.0, bloom_time=1.1),
        "crash": dict(diam=17.0, thick=0.95, bright=-1.6, t60=1.1, tick=-1.5, damp=0.5,
                      bloom_time=1.15, noise=-1.0),
        "tamb": dict(pairs=8, f0=2250.0, bright=-2.0, t60=1.2, damp=0.4, thump=-10.0, loose=1.3),
        "shaker": dict(res=((3400.0, 2.2, 0.0), (7000.0, 3.0, -4.0)), hp=1500.0, rate=14000.0,
                       decay=0.024, damp=0.4, bright=-1.5, knock=-22.0),
    },
    "jazz": {
        "desc": "thin washy 14 inch hats, thin 22 inch ride (the star), thin dark 18 inch crash, "
                "light tambourine, soft small shaker",
        "hats": dict(diam=14.0, thick=0.86, bottom=1.0, bright=-1.0, t60=1.15, tick=-2.0, damp=0.45,
                     mids=0.5, wash=2.0),
        "ride": dict(diam=22.0, thick=1.38, bright=-1.5, t60=1.15, tick=-1.0, damp=0.5, ping=-1.5,
                     wash=5.0, bell=610.0, bell_db=-3.0, bloom_time=1.0),
        "crash": dict(diam=18.0, thick=0.86, bright=-0.8, t60=0.92, tick=-2.0, damp=0.5,
                      bloom_time=0.8, noise=1.0),
        "tamb": dict(pairs=6, f0=3000.0, bright=0.5, t60=0.9, damp=0.5, thump=-21.0, loose=1.1),
        "shaker": dict(res=((5200.0, 2.0, 0.0), (8800.0, 2.5, -1.0)), hp=3200.0, rate=16000.0,
                       decay=0.014, damp=0.5, bright=-0.5, knock=-34.0),
    },
    "rock70": {
        "desc": "heavy bright 15 inch hats, heavy 22 inch ride with a big bell, 18 inch medium "
                "crash, double-row tambourine, big bright shaker",
        "hats": dict(diam=15.0, thick=1.30, bottom=1.5, bright=1.8, t60=1.15, tick=0.5, damp=0.5,
                     mids=3.0, wash=0.0),
        "ride": dict(diam=22.0, thick=2.10, bright=1.0, t60=1.2, tick=0.5, damp=0.5, ping=3.0,
                     wash=-3.0, bell=780.0, bell_db=3.0, bloom_time=1.2),
        "crash": dict(diam=18.0, thick=1.15, bright=1.4, t60=1.08, tick=0.5, damp=0.5,
                      bloom_time=1.25, noise=0.0),
        "tamb": dict(pairs=16, f0=2800.0, bright=1.0, t60=1.1, damp=0.5, thump=-19.0, loose=1.0),
        "shaker": dict(res=((5600.0, 2.5, 0.0), (9000.0, 3.5, 0.0), (12500.0, 4.0, -3.0)), hp=2200.0,
                       rate=36000.0, decay=0.020, damp=0.5, bright=1.0, knock=-26.0),
    },
}

# the cup of the ride: a small, stiff, strongly curved shell with few, widely spaced partials
_BELL_RATIOS = (1.0, 1.93, 3.12, 4.48, 6.05, 7.8, 9.7, 11.8)
_BELL_DB = (0.0, 0.0, -1.5, -3.0, -5.0, -8.0, -11.0, -14.0)
_BELL_T60 = (4.0, 3.6, 3.1, 2.6, 2.2, 1.8, 1.5, 1.2)

_SHANK = ((300.0, 2.0), (600.0, 4.5), (1500.0, 5.0), (3000.0, 2.5), (6000.0, 0.0))

_PIECE: dict[str, dict] = {
    "hat_closed": dict(
        inst="hats", cap=0.5, stiff=0.22, bottom_db=-2.0, damp_k=0.85, t60_vel=0.35, kvel=0.7,
        spec=((160, -38), (250, -30), (400, -22.5), (630, -17.5), (1000, -13.5), (1600, -10.5),
              (2500, -7.5), (4000, -4.5), (6300, -1), (8000, 0), (10000, -0.5), (12500, -3.5),
              (16000, -9), (20000, -17)),
        t60=((250, 0.045), (1000, 0.055), (3000, 0.064), (6000, 0.060), (10000, 0.050), (16000, 0.036)),
        bloom=((1000, 0.0), (4000, 0.25), (10000, 0.4)), bloom_ms=((2000, 1.0), (10000, 2.5)),
        rise_ms=0.8, tick_db=3.5, tick_disp=0.8, tick_ms=2.2,
        chick=dict(n=5, tau=0.0020, level=-6.0, frac=0.3),
    ),
    "hat_half": dict(
        inst="hats", cap=1.3, stiff=0.08, bottom_db=-5.0, damp_k=0.8, t60_vel=0.25, kvel=0.7,
        spec=((160, -36), (250, -28), (400, -21), (630, -16.5), (1000, -12.5), (1600, -9.5),
              (2500, -7), (4000, -4), (6300, -1), (8000, 0), (10000, -1), (12500, -4),
              (16000, -9.5), (20000, -17)),
        t60=((250, 0.26), (1000, 0.31), (3000, 0.37), (5000, 0.40), (8000, 0.36), (12000, 0.28),
             (16000, 0.20)),
        bloom=((1000, 0.0), (4000, 0.35), (10000, 0.5)), bloom_ms=((2000, 2.0), (10000, 5.0)),
        rise_ms=0.8, tick_db=2.0, tick_disp=0.8, tick_ms=2.2,
        sizzle=dict(gap=0.03, settle=1.0, level=4.5, depth=0.85, ring=0.020),
    ),
    "hat_open": dict(
        inst="hats", cap=2.8, stiff=0.0, bottom_db=-8.0, damp_k=1.0, t60_vel=0.2, kvel=0.7,
        spec=((160, -35), (250, -27), (400, -20), (630, -15.5), (1000, -11.5), (1600, -8.5),
              (2500, -6.5), (4000, -4), (6300, -0.5), (8000, 0), (10000, -1), (12500, -4),
              (16000, -9.5), (20000, -17)),
        t60=((250, 2.0), (600, 1.8), (1000, 1.5), (3000, 1.2), (5000, 1.0), (8000, 0.8),
             (12000, 0.55), (16000, 0.4)),
        bloom=((800, 0.0), (3000, 0.4), (10000, 0.6)), bloom_ms=((2000, 4.0), (10000, 10.0)),
        rise_ms=0.9, tick_db=1.0, tick_disp=0.8, tick_ms=2.2, noise_db=-12.0, noise_t60=0.35,
        sizzle=dict(gap=0.2, settle=0.375, level=3.0, depth=0.5, ring=0.035),
    ),
    "hat_pedal": dict(
        inst="hats", cap=0.5, stiff=0.22, bottom_db=0.0, damp_k=0.85, t60_vel=0.3, kvel=0.45,
        spec=((160, -30), (250, -22), (400, -15), (630, -9), (1000, -4), (1600, 0), (2500, -1),
              (4000, -4.5), (6300, -8), (8000, -10), (10000, -12), (12500, -16), (16000, -22),
              (20000, -30)),
        t60=((250, 0.045), (1000, 0.060), (3000, 0.066), (6000, 0.052), (10000, 0.040), (16000, 0.03)),
        bloom=((1000, 0.0), (10000, 0.0)), bloom_ms=((2000, 1.0), (10000, 2.0)),
        rise_ms=0.7, tick_db=None,
        clap=dict(n=9, spread=0.0013, chuff_db=-9.0),
    ),
    "ride": dict(
        inst="ride", cap=7.0, stiff=0.0, damp_k=1.3, t60_vel=0.0, kvel=0.6,
        spec=((125, -42), (200, -32), (315, -24), (500, -16), (800, -10), (1250, -5.5), (2000, -2),
              (3150, 0), (5000, -0.5), (8000, -3), (10000, -5.5), (12500, -9), (16000, -15),
              (20000, -23)),
        t60=((150, 4.6), (400, 4.5), (1000, 4.2), (3000, 3.5), (6000, 2.8), (10000, 2.0), (16000, 1.2)),
        bloom=((300, 0.0), (1000, 0.3), (3000, 0.7), (8000, 0.8)),
        bloom_ms=((1000, 60.0), (3000, 90.0), (10000, 140.0)),
        excess=((1200, -40), (2000, 5), (3000, 9), (7000, 9.5), (10000, 8), (16000, 5)),
        excess_t60=((2000, 0.28), (7000, 0.16), (16000, 0.12)),
        rise_ms=0.9, tick_db=3.5, tick_disp=0.7, tick_ms=2.0, noise_db=-16.0, noise_t60=0.3,
        bell_db=-18.0, wash_db=0.0, swirl=0.05, stick=-17.0, even=0.3,
    ),
    "ride_bell": dict(
        inst="ride", cap=7.0, stiff=0.0, damp_k=1.3, t60_vel=0.0, kvel=0.5,
        spec=((125, -42), (200, -32), (315, -24), (500, -16), (800, -10), (1250, -5.5), (2000, -2),
              (3150, 0), (5000, -0.5), (8000, -3), (10000, -5.5), (12500, -9), (16000, -15),
              (20000, -23)),
        t60=((150, 4.6), (400, 4.5), (1000, 4.2), (3000, 3.5), (6000, 2.8), (10000, 2.0), (16000, 1.2)),
        bloom=((300, 0.0), (1000, 0.3), (3000, 0.6), (8000, 0.7)),
        bloom_ms=((1000, 60.0), (3000, 90.0), (10000, 140.0)),
        excess=((800, -40), (1500, 4), (3000, 8), (7000, 8), (10000, 6), (16000, 2)),
        excess_t60=((2000, 0.30), (7000, 0.18), (16000, 0.12)),
        rise_ms=0.9, tick_db=0.5, tick_disp=0.6, tick_ms=2.0, noise_db=-20.0, noise_t60=0.3,
        bell_db=4.0, wash_db=-10.0, swirl=0.04, stick=-15.0, even=0.4,
    ),
    "crash": dict(
        inst="crash", cap=6.0, stiff=0.0, damp_k=1.5, t60_vel=0.0, kvel=0.75,
        spec=((100, -40), (200, -28), (315, -19.5), (500, -12.5), (800, -8.5), (1250, -5.5), (2000, -3.5),
              (3150, -1.5), (5000, 0), (8000, 0), (10000, -1), (12500, -3.5), (16000, -8),
              (20000, -15)),
        t60=((120, 4.2), (500, 3.8), (1000, 3.5), (2000, 3.2), (4000, 2.9), (8000, 2.6),
             (12500, 2.6), (16000, 2.35), (20000, 1.7)),
        bloom=((500, 0.0), (1500, 0.45), (4000, 0.75), (10000, 0.88)),
        bloom_ms=((1500, 6.0), (4000, 10.0), (8000, 15.0), (16000, 20.0)),
        excess=((120, -40), (250, -4), (400, -2), (1000, -2), (2000, -8), (3500, -40)),
        excess_t60=((250, 0.30), (2000, 0.20)),
        rise_ms=1.2, tick_db=1.0, tick_disp=0.6, tick_ms=2.4, noise_db=-8.0, noise_t60=0.4,
        swirl=0.11, stick=-22.0, even=0.55,
    ),
}


# ----------------------------------------------------------------------------- small helpers

def _tab(pairs, f, log: bool = False) -> np.ndarray:
    """Breakpoint table ((hz, value), ...) read at ``f`` on a log-frequency axis (ends held)."""
    xs = np.log([p[0] for p in pairs])
    ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
    lf = np.log(np.maximum(f, 1.0))
    if log:
        return np.exp(np.interp(lf, xs, np.log(ys)))
    return np.interp(lf, xs, ys)


def _smoothstep(x):
    """0 below 0, 1 above 1, 3 x^2 - 2 x^3 in between."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _frozen(**arrays) -> dict:
    """The arrays as a dict, made read-only: what is cached is the instrument, no hit may change it."""
    for a in arrays.values():
        if isinstance(a, np.ndarray):
            a.flags.writeable = False
    return arrays


def _powers(w: np.ndarray, m: int) -> np.ndarray:
    """(m, K) complex64 array of w**0 .. w**(m-1), built by doubling.

    The running power w**(2**i) is squared in double precision and only then rounded, so every
    entry is a product of at most log2(m) rounded factors (error below 1e-6, i.e. -120 dB).
    """
    out = np.empty((m, len(w)), dtype=np.complex64)
    out[0] = 1.0
    filled = 1
    wp = np.array(w, dtype=np.complex128)                 # always w ** filled
    while filled < m:
        take = min(filled, m - filled)
        np.multiply(out[:take], wp.astype(np.complex64)[None, :], out=out[filled:filled + take])
        filled += take
        wp = wp * wp
    return out


_MM_LIMIT = 1 << 18      # OpenBLAS keeps a product with m * n * k <= 65536 * 4 on the calling thread


def _mm(a: np.ndarray, bt: np.ndarray) -> np.ndarray:
    """a (m, k) @ bt (n, k).T in single precision, cut into products of at most 2**18 multiply-adds.

    Below that size an OpenBLAS never hands the work to its thread pool.  That matters twice: waking
    the pool costs milliseconds per product on a busy machine (it made a ride ten times slower),
    and a threaded product sums in another order, so the bits would depend on OMP_NUM_THREADS.
    """
    m, k = a.shape
    n = bt.shape[0]
    if m * n * k <= _MM_LIMIT:
        return a @ bt.T
    ks = int(min(k, max(16, _MM_LIMIT // (16 * n))))
    ms = max(1, _MM_LIMIT // (ks * n))
    out = np.empty((m, n), dtype=np.float32)
    tmp = np.empty((min(ms, m), n), dtype=np.float32)
    for k0 in range(0, k, ks):
        b = bt[:, k0:k0 + ks].T
        for m0 in range(0, m, ms):
            aa = a[m0:m0 + ms, k0:k0 + ks]
            if k0 == 0:
                np.matmul(aa, b, out=out[m0:m0 + ms])
            else:
                t = tmp[: aa.shape[0]]
                np.matmul(aa, b, out=t)
                out[m0:m0 + ms] += t
    return out


# cost model of one run of the engine, in nanoseconds (measured, one core): building the two phasor
# matrices per complex entry, the matrix product per component-sample, and the run's own overhead
_NS_ENTRY = 6.0
_NS_SAMPLE = 0.08
_NS_CALL = 2.0e5
_HOP_MAX = 256           # longest chunk: with more, the slices of _mm get too thin to be fast


def _hop(length: float) -> int:
    """Chunk length for a run: about sqrt(length), a power of two in 16 .. _HOP_MAX."""
    return int(min(_HOP_MAX, max(16, 1 << int(round(0.5 * math.log2(max(length, 256.0)))))))


def _runs(ls: np.ndarray) -> list:
    """Cut the ascending lifetimes ``ls`` into runs that are rendered at a common length.

    A run of K components and length L, rendered in chunks of H samples, costs
    K * (_NS_ENTRY * (H + L / H) + _NS_SAMPLE * L) + _NS_CALL; the cheapest cut is found by dynamic
    programming over 40 log-spaced lifetime bins.  Returns the end index of every run.
    """
    k = len(ls)
    if k == 0:
        return []
    lo, hi = max(16.0, float(ls[0])), max(16.0, float(ls[-1]))
    if k < 16 or hi <= 1.05 * lo:
        return [k]
    nb = 40
    edge = np.geomspace(lo, hi, nb + 1)[1:]
    edge[-1] = hi
    upto = np.searchsorted(ls, edge, side="right").astype(np.float64)      # components with life <= edge
    upto[-1] = k
    before = np.concatenate(([0.0], upto[:-1]))
    hops = np.array([_hop(e) for e in edge], dtype=np.float64)
    unit = _NS_ENTRY * (hops + edge / hops) + _NS_SAMPLE * edge
    best = np.zeros(nb + 1)                                                 # best[j]: cost of bins 0 .. j-1
    cut = np.zeros(nb, dtype=np.int64)
    for j in range(nb):
        cand = best[: j + 1] + (upto[j] - before[: j + 1]) * unit[j]
        cut[j] = int(np.argmin(cand))
        best[j + 1] = cand[cut[j]] + _NS_CALL
    ends, j = [], nb - 1
    while j >= 0:
        ends.append(int(upto[j]))
        j = int(cut[j]) - 1
    return sorted(set(e for e in ends if e > 0))


def _expsum(freq, rate, z, n: int, floor: float, delay=None) -> np.ndarray:
    """sum_k Re(z_k * exp((-rate_k + 2j*pi*freq_k) * (t - delay_k))) for t >= delay_k, t = arange(n) / SR.

    The engine behind every metal sound: thousands of exponentially decaying partials for the
    price of a few matrix products.  Component k is written as (phasor at the start of a chunk)
    x (its trajectory inside a chunk); the chunk trajectories of all components form a matrix
    E (hop, K), the chunk-start phasors a matrix Z (chunks, K), and the audio is Re(Z E^T), one
    real matrix product on the interleaved real / imaginary parts.  Components are sorted by the
    time they fall below ``floor`` and rendered in runs of similar length, so short-lived ones
    (attack, bloom, ping) cost almost nothing.  No table lookup, no interpolation: the result is
    the sum itself to single precision.  ``delay`` (seconds, per component) lets a component
    start later, on the nearest sample; components that share a delay are rendered together, so
    a handful of distinct delays (the contacts of a chick) is what this is made for.
    """
    freq = np.asarray(freq, dtype=np.float64)
    rate = np.asarray(rate, dtype=np.float64)
    z = np.asarray(z, dtype=np.complex128)
    amp = np.abs(z)
    ok = (amp > floor) & (freq > 0.0) & (freq < 0.49 * SR)
    out = np.zeros(n)
    if not np.any(ok) or n <= 0:
        return out
    freq, rate, z, amp = freq[ok], np.maximum(rate[ok], 1e-3), z[ok], amp[ok]
    life = np.log(amp / max(floor, 1e-300)) / rate * SR + 1.0
    s_all = (-rate + 1j * (_TWO_PI * freq)) / SR
    if delay is None:
        _render(out, s_all, z, life)
    else:
        start = np.rint(np.maximum(np.asarray(delay, dtype=np.float64)[ok], 0.0) * SR).astype(np.int64)
        for d in np.unique(start):
            if d < n:
                grp = start == d
                _render(out[d:], s_all[grp], z[grp], life[grp])
    return out


def _render(out, s_all, z, life) -> None:
    """Add the components to ``out`` (all start at its first sample), run by run."""
    n = len(out)
    if not len(z):
        return
    life = np.minimum(float(n), life)
    order = np.argsort(life, kind="stable")
    ls = life[order]
    i = 0
    for j in _runs(ls):
        if j <= i:
            continue
        length = int(min(n, math.ceil(float(ls[j - 1]))))
        hop = _hop(length)
        chunks = -(-length // hop)
        idx = order[i:j]
        sg = s_all[idx]
        e_mat = _powers(np.exp(sg), hop)                                    # (hop, K)
        z_mat = _powers(np.exp(np.conj(sg) * hop), chunks)                  # (chunks, K), conjugated
        z_mat *= np.conj(z[idx]).astype(np.complex64)[None, :]
        # Re(Z E^T) = [Zr, -Zi] [Er, Ei]^T on the interleaved float32 views: no copies
        y = _mm(z_mat.view(np.float32), e_mat.view(np.float32))
        m = min(n, chunks * hop)
        out[:m] += y.reshape(-1)[:m]
        i = j


# ----------------------------------------------------------------------------- the instrument's identity

@lru_cache(maxsize=64)
def _plate(kit: str, name: str, diam: float, thick: float, per_erb: float) -> dict:
    """Partials of one cymbal: the fixed part of the instrument (cached, read-only).

    Frequencies follow Chladni's law f(m, n) = f20 * ((m + 2n) / 2) ** 1.87 for m nodal diameters
    and n nodal circles.  Every m >= 1 mode is a pair, split by a fraction of a percent (the
    cymbal is never perfectly round), which is what makes the low partials beat.  Where the plate
    has more than ``per_erb`` partials per auditory filter (above 3-4 kHz) the surplus is left
    out at random and the rest made stronger: the ear cannot count them, the CPU can.
    """
    rng = rng_for("cymbals.plate", kit, name)
    f20 = 39.0 * (18.0 / diam) ** 2 * thick
    jmax = int(2.0 * (_F_GEN / f20) ** (1.0 / _CHLADNI)) + 1
    ms, ns = [], []
    for j in range(2, jmax + 1):
        nn = np.arange(0, j // 2 + 1)
        ms.append(j - 2 * nn)
        ns.append(nn)
    m = np.concatenate(ms)
    n = np.concatenate(ns)
    j = (m + 2 * n).astype(np.float64)
    dn = rng.uniform(-0.5, 0.5, int(n.max()) + 1)          # every family of nodal circles sits a little off
    dn[0] = 0.0
    spread = np.minimum(1.0, 0.15 + j / 14.0)
    je = j + dn[n] * np.minimum(1.0, j / 5.0) + spread * rng.uniform(-0.5, 0.5, len(j))
    fc = f20 * (np.maximum(je, 1.4) / 2.0) ** _CHLADNI * np.exp(0.004 * rng.standard_normal(len(j)))
    split = np.clip(np.exp(math.log(0.003) + 0.8 * rng.standard_normal(len(j))), 0.0004, 0.02)
    pair = m >= 1
    f = np.concatenate((fc[~pair], fc[pair] * (1.0 - 0.5 * split[pair]), fc[pair] * (1.0 + 0.5 * split[pair])))
    f = np.sort(f[(f < _F_GEN) & (f > 30.0)])
    c3 = 0.2310 * (4.0 / _CHLADNI) * (f / f20) ** (2.0 / _CHLADNI)        # partials per third octave
    erb = 24.7 * (4.37e-3 * f + 1.0)
    p_keep = np.minimum(1.0, per_erb / (c3 / (0.2310 * f) * erb))
    kept = rng.random(len(f)) < p_keep
    f, c3 = f[kept], (c3 * p_keep)[kept]
    k = len(f)
    grid = 100.0 * 2.0 ** (np.arange(26) / 3.0)
    return _frozen(
        f=f, f20=np.float64(f20), c3=c3,
        q=np.clip(np.exp(0.15 * rng.standard_normal(k)), 0.7, 1.45),     # decay scatter
        g0=rng.standard_normal(k),                                        # excitation at the home strike point
        rad=np.exp(0.35 * rng.standard_normal(k) - 0.1225),               # how well each mode reaches the mic
        u=rng.random(k), u2=rng.random(k),
        rip_f=np.log(grid), rip=np.clip(1.3 * rng.standard_normal(len(grid)), -2.6, 2.6),   # third-octave colour
        ph=rng.uniform(0.0, _TWO_PI, k),                                  # sign of the mode under stick and mic
    )


@lru_cache(maxsize=32)
def _body(kit: str, inst: str) -> dict:
    """All partials of an instrument (two cymbals for the hats, plate + bell for the ride)."""
    kd = KITS[kit][inst]
    if inst == "hats":
        parts = [_plate(kit, "hats.top", kd["diam"], kd["thick"], 0.6 * _PER_ERB),
                 _plate(kit, "hats.bottom", kd["diam"], kd["bottom"], 0.6 * _PER_ERB)]
    else:
        parts = [_plate(kit, inst, kd["diam"], kd["thick"], _PER_ERB)]
    f = np.concatenate([p["f"] for p in parts])
    side = np.concatenate([np.full(len(p["f"]), i) for i, p in enumerate(parts)])
    rip = np.concatenate([np.interp(np.log(p["f"]), p["rip_f"], p["rip"]) for p in parts])
    out = dict(f=f, side=side, rip=rip)
    for key in ("c3", "q", "g0", "rad", "u", "u2", "ph"):
        out[key] = np.concatenate([p[key] for p in parts])
    if inst == "ride":
        rng = rng_for("cymbals.bell", kit)
        nb = len(_BELL_RATIOS)
        fb = kd["bell"] * np.asarray(_BELL_RATIOS) * np.exp(0.025 * rng.standard_normal(nb))
        sp = np.clip(np.exp(math.log(0.004) + 0.5 * rng.standard_normal(nb)), 0.0015, 0.012)
        out["bell_f"] = np.concatenate((fb * (1.0 - 0.5 * sp), fb * (1.0 + 0.5 * sp)))
        lv = np.asarray(_BELL_DB) + 1.5 * rng.standard_normal(nb)
        out["bell_db"] = np.concatenate((lv, lv - 2.0 + 2.0 * rng.standard_normal(nb)))
        t6 = np.asarray(_BELL_T60) * np.exp(0.12 * rng.standard_normal(nb))
        out["bell_t60"] = np.concatenate((t6, t6 * np.exp(0.1 * rng.standard_normal(nb))))
        out["bell_ph"] = rng.uniform(0.0, _TWO_PI, 2 * nb)
    return _frozen(**out)


# ----------------------------------------------------------------------------- excitation details

def _tick(spec, tilt: float, disp_ms: float, dur_ms: float, rng: np.random.Generator) -> np.ndarray:
    """Stick tip on bronze: the first bending-wave pulse before any mode is resolved.

    A band-limited impulse with the instrument's spectral balance whose high frequencies arrive
    first (bending waves are dispersive: delay ~ f ** -0.5), 0.5-2 ms long.
    """
    nfft = 2048
    f = np.fft.rfftfreq(nfft, 1.0 / SR)
    fz = np.maximum(f, 60.0)
    mag = 10.0 ** ((_tab(spec, fz) + tilt * np.log2(fz / 3000.0)) / 20.0) / np.sqrt(fz)
    grid = np.geomspace(200.0, 24000.0, 16)
    mag *= 10.0 ** (np.interp(np.log(fz), np.log(grid), 2.0 * rng.standard_normal(16)) / 20.0)
    h = filt.response(f, [("hp", 900.0, 0.7), ("lp", 19000.0, 0.7)])
    tau = disp_ms * 1e-3 * np.sqrt(1000.0 / np.maximum(fz, 300.0))
    x = np.fft.irfft(mag * h * np.exp(-1j * _TWO_PI * f * tau), nfft)
    m = max(16, int(dur_ms * 1e-3 * SR))
    x = x[:m].copy()
    x[:4] *= np.arange(4) / 4.0
    k = m // 2
    x[m - k:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / k)
    return x


def _stick(n: int, kit: str, hand: int, rng: np.random.Generator) -> np.ndarray:
    """The stick's own bending modes (hickory, held in a hand): a faint woody 'tock', 10-20 ms.

    The pair of sticks belongs to the kit (the left one is 3 % sharp, as in ``kit``); what changes
    from stroke to stroke is how strongly each mode is driven.
    """
    own = rng_for("cymbals.stick", kit, hand)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for f0, lv, t60 in ((1040.0, 0.0, 0.016), (1730.0, -3.0, 0.012), (2650.0, -7.0, 0.009)):
        fr = f0 * (1.03 if hand else 1.0) * math.exp(0.02 * float(own.standard_normal()))
        out += db2lin(lv + 2.0 * float(rng.standard_normal())) * np.exp(-LN1000 * t / t60) * np.sin(_TWO_PI * fr * t)
    return out * (1.0 - np.exp(-t / 0.0002))


def _turbulence(n: int, centers, rms, beta, t60, rng: np.random.Generator) -> np.ndarray:
    """Band noise for the chaotic first moments of a hard hit: every band blooms and decays on its own."""
    bands = gen.noise_bands(n, centers, rng)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for b in range(len(centers)):
        if rms[b] <= 0.0:
            continue
        sd = math.sqrt(float(np.mean(bands[b] * bands[b]))) + 1e-30
        env = (1.0 - np.exp(-beta[b] * t)) ** 2 * np.exp(-LN1000 * t / t60[b])
        out += bands[b] * env * (rms[b] / sd)
    return out


def _swirl(y: np.ndarray, depth: float, rate: float, rng: np.random.Generator) -> np.ndarray:
    """A cymbal on a stand swings after a hard hit: three bands (split at 1.2 and 4.5 kHz) rise and
    fall by ``depth`` at ``rate`` Hz with unrelated phases; the movement starts after the attack and
    dies away with a time constant of 1.6 s (nothing is done beyond 3.2 s)."""
    ns = min(len(y), int(3.2 * SR))
    nfft = fast_len(ns)
    lf = np.log2(np.maximum(np.fft.rfftfreq(nfft, 1.0 / SR), 1e-3))
    spec = np.fft.rfft(y[:ns], nfft)
    w_lo = 0.5 + 0.5 * np.cos(np.pi * np.clip(lf - math.log2(1200.0) + 0.5, 0.0, 1.0))
    w_hi = 0.5 - 0.5 * np.cos(np.pi * np.clip(lf - math.log2(4500.0) + 0.5, 0.0, 1.0))
    lo = np.fft.irfft(spec * w_lo, nfft)[:ns]
    hi = np.fft.irfft(spec * w_hi, nfft)[:ns]
    t = np.arange(ns) / SR
    env = depth * (1.0 - np.exp(-t / 0.08)) * np.exp(-t / 1.6)
    k = ns // 5
    env[ns - k:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(k) + 1) / k)       # so the block edge is not a step
    ph = rng.uniform(0.0, _TWO_PI, 3)
    arg = _TWO_PI * rate * t
    m_mid = np.sin(arg + ph[1])
    out = y.copy()
    out[:ns] += env * (y[:ns] * m_mid + lo * (np.sin(arg + ph[0]) - m_mid) + hi * (np.sin(arg + ph[2]) - m_mid))
    return out


def _level(y: np.ndarray, v: float, jitter_db: float = 0.0, fade_in: float = 0.0) -> np.ndarray:
    """Fades, trims the tail at -72 dB, removes the net area and sets the peak: -3 dBFS at vel 1,
    30 dB per decade of velocity (9 dB down at vel 0.5), plus the take-to-take ``jitter_db``.

    The pressure radiated by a finite source integrates to zero, but a handful of partials below
    1 kHz that start within a millisecond do not (a short, dark hit can carry an area of ten samples
    at peak level).  The area is taken out with a raised-cosine arch as long as the hit, which is
    zero at both ends and lies below 2 / length Hz (35 Hz for the shortest hat): at most 1 % of the
    peak on a pianissimo 50 ms hat, tens of parts per million on a crash.  Returns float32."""
    y = fade(y, fade_in, 0.03)
    y = np.asarray(trim_tail(y, -72.0, pad=0.02), dtype=np.float64)
    n = y.shape[-1]
    if n > 8:
        w = np.sin((np.pi / n) * np.arange(n)) ** 2          # sums to n / 2
        y = y - w * (2.0 * float(np.sum(y)) / n)
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > 1e-12:
        y = y * (db2lin(_PEAK_DB + _VEL_DB * math.log10(v) + jitter_db) / pk)
    return np.ascontiguousarray(y, dtype=np.float32)


# ----------------------------------------------------------------------------- hats, ride, crash

def _metal(kit: str, piece: str, v: float, var: int, seed: int, tune: float, damp) -> np.ndarray:
    """Hats, ride, ride bell and crash: the plate's partials as this stroke drives them, then
    turbulence, chick / clap / sizzle, tick, stick and swirl (see the module docstring).
    ``v`` is 0.02 .. 1, ``damp`` None (the kit's own) or 0 .. 1."""
    pp = _PIECE[piece]
    inst = pp["inst"]
    kd = KITS[kit][inst]
    body = _body(kit, inst)
    rv = rng_for("cymbals.var", kit, piece, var)            # where and how the stick lands
    rs = rng_for("cymbals.hit", kit, piece, var, seed)      # what no drummer controls
    ratio = 2.0 ** (tune / 12.0)
    dmp = float(kd["damp"]) if damp is None else float(damp)

    zone = float(rv.uniform(-1.0, 1.0))
    hats = inst == "hats"
    jit = 1.0 if hats else 0.4                              # a foot never presses twice the same
    h_t60 = math.exp(jit * (0.05 * float(rv.standard_normal()) + 0.025 * float(rs.standard_normal())))
    h_tilt = 0.30 * float(rv.standard_normal()) + 0.12 * float(rs.standard_normal())
    h_tick = 0.5 * float(rv.standard_normal()) + 0.25 * float(rs.standard_normal())
    hand = var & 1                                          # odd = left hand, as in kit.hit
    h_lvl = float(np.clip(0.3 * rs.standard_normal(), -0.55, 0.55)) - (0.15 if hand else 0.0)
    k_all = len(body["f"])
    xi_v = rv.standard_normal(k_all)
    xi_s = rs.standard_normal(k_all)
    ph_v = rv.standard_normal(k_all)
    ph_s = rs.standard_normal(k_all)
    # hats: the harder the stroke, the more of the stick's shoulder meets the edge (the left hand
    # plays a little more with the tip)
    shank = float(np.clip(_smoothstep((v - 0.4) / 0.45) + 0.15 * zone - 0.1 * hand, 0.0, 1.0)) if hats else 0.0
    vdb = -_VEL_DB * math.log10(v)                          # how far below a full stroke this one is

    # --- partial frequencies of this hit
    f = body["f"] * ratio
    stiff = pp.get("stiff", 0.0)
    if stiff:
        f = f * (1.0 + stiff * np.exp(-f / 1200.0))         # edges pressed together stiffen the low modes
    f_all = f
    keep = (f < _F_TOP) & (f > 60.0)
    f = f[keep]
    fe = f / ratio ** 0.6                                   # position on the spectral tables
    side = body["side"][keep]
    u, u2, q = body["u"][keep], body["u2"][keep], body["q"][keep]

    # --- level of every partial at full bloom
    lev = _tab(pp["spec"], fe) + body["rip"][keep]
    lev += (kd["bright"] + h_tilt) * np.log2(np.maximum(fe, 3000.0) / 3000.0)
    lev -= pp["kvel"] * vdb * _smoothstep(np.log(fe / 800.0) / math.log(10.0))      # soft = dark ...
    lev -= 0.10 * vdb * np.log2(np.maximum(fe, 5000.0) / 5000.0)                    # ... and without air
    if hats:
        lev += (shank - 1.0) * _tab(_SHANK, fe)             # tip on the bow: thin; shoulder on the edge: chunky
        lev += kd["mids"] * np.exp(-0.5 * (np.log2(fe / 1200.0) / 1.2) ** 2)
        lev += np.where(side == 1, pp["bottom_db"], 0.0)
        lev += kd["wash"] * (0.0 if piece in ("hat_closed", "hat_pedal") else 1.0) * (fe < 3000.0)
    else:
        lev += pp.get("wash_db", 0.0) + kd.get("wash", 0.0) * _smoothstep(np.log(fe / 400.0) / math.log(3.0))
        lev += zone * 1.5 * np.log2(np.clip(fe, 300.0, 6000.0) / 1500.0) * 0.5      # edge = lower, bow = higher
    c_var = 1.0 / np.sqrt(1.0 + (f / 900.0) ** 2)           # low modes keep their strength from hit to hit
    c_seed = 1.0 / np.sqrt(1.0 + (f / 3000.0) ** 2)
    exc = c_var * body["g0"][keep] + np.sqrt(1.0 - c_var ** 2) * xi_v[keep]
    exc = c_seed * exc + np.sqrt(1.0 - c_seed ** 2) * xi_s[keep]
    even = pp.get("even", 0.4)                              # an edge hit drives every mode, a bow hit picks
    gain = np.minimum(np.sqrt(even + (1.0 - even) * exc * exc) * body["rad"][keep], 2.6)
    # a plate smaller than the wavelength radiates front against back: 12 dB/oct less below ~200 Hz
    lev -= 12.0 * np.log2(np.maximum(1.0, 3200.0 / kd["diam"] / f))
    # band level -> partial level; where a band holds less than one partial there is nothing to share
    amp = 10.0 ** (lev / 20.0) / np.sqrt(np.maximum(body["c3"][keep], 1.0)) * gain
    # the phase of a mode is set by where stick and microphone sit on its pattern: the plate's own
    # below 1 kHz (wavelengths longer than any change of the strike point), new with every take above
    z = amp * np.exp(1j * (body["ph"][keep] + np.minimum(3.0, f / 1200.0) * ph_v[keep]
                           + np.minimum(3.0, f / 4000.0) * ph_s[keep]))

    # --- decay of every partial
    t60 = _tab(pp["t60"], f, log=True) * (_Q_COMP * kd["t60"] * h_t60 * (1.0 - pp["t60_vel"] * (1.0 - v))) * q
    if hats:
        t60 *= 1.0 + 0.25 * (shank - 0.5)
    damp_k = pp["damp_k"]
    if not hats and dmp < 0.5:                              # a cymbal on a stand has little left to loosen
        damp_k = min(damp_k, 0.6)
    dscale = 2.0 ** (damp_k * (0.5 - dmp) * 2.0)
    t60 *= dscale ** np.clip(1.0 + 0.2 * np.log2(f / 2000.0), 0.6, 1.5)
    alpha = LN1000 / t60
    # room for the ring: ``cap`` holds the piece as the kits set it up, a looser one needs more
    n = int(pp["cap"] * min(1.7, max(1.0, dscale ** 0.75)) * SR)

    # --- how each partial comes up: direct part within the bending-wave spread, the rest blooms
    d = np.clip(_tab(pp["bloom"], fe) * v ** 0.5, 0.0, 0.95)
    t90 = _tab(pp["bloom_ms"], fe, log=True) * 1e-3 * kd.get("bloom_time", 1.0) * v ** -0.6
    beta = 2.97 / t90 * (0.75 + 0.5 * u2)
    rho = 1.0 / (pp["rise_ms"] * 1e-3 * (0.4 + 0.6 * np.sqrt(1000.0 / f)) * (0.5 + u))
    cf = [f, f, f, f]
    cr = [alpha, alpha + rho, alpha + beta, alpha + 2.0 * beta]
    cz = [z, -(1.0 - d) * z, -2.0 * d * z, d * z]
    if "excess" in pp:                                      # ping (ride) / thud that feeds the cascade (crash)
        xdb = _tab(pp["excess"], fe) + kd.get("ping", 0.0) + (1.5 * zone if inst == "ride" else 0.0)
        zx = z * 10.0 ** (xdb / 20.0)
        ax = LN1000 / (_tab(pp["excess_t60"], f, log=True) * (0.8 + 0.4 * u2))
        cf += [f, f]
        cr += [ax, ax + rho]
        cz += [zx, -zx]
    ref2 = float(np.sum(amp * amp))
    if "bell_f" in body:                                    # the cup of the ride: few strong partials
        fb = body["bell_f"] * ratio
        feb = fb / ratio ** 0.6
        lb = body["bell_db"] + pp["bell_db"] + kd["bell_db"]
        # a soft stroke leaves the cup's upper partials out, by the same law as the plate's
        lb = lb - pp["kvel"] * vdb * _smoothstep(np.log(feb / 800.0) / math.log(10.0))
        lb = lb - 0.10 * vdb * np.log2(np.maximum(feb, 5000.0) / 5000.0)
        ab = 10.0 ** (lb / 20.0)
        ab = ab * np.abs(1.0 + 0.35 * rv.standard_normal(len(fb)) + 0.15 * rs.standard_normal(len(fb)))
        zb = ab * np.exp(1j * (body["bell_ph"] + 0.3 * rs.standard_normal(len(fb))))
        tb = body["bell_t60"] * kd["t60"] * h_t60 * dscale
        cf += [fb, fb]
        cr += [LN1000 / tb, LN1000 / tb + 4000.0]
        cz += [zb, -zb]
        ref2 += float(np.sum(ab * ab))
    floor = db2lin(_FLOOR_DB) * math.sqrt(ref2)
    cd = None
    if "clap" in pp:                                        # pedal: no stick, the rims meet at a handful of
        cl = pp["clap"]                                     # points within a few ms, each drives its own modes
        t_on = np.sort(rs.gamma(2.0, cl["spread"] / v ** 0.3, int(cl["n"])))
        t_on -= 0.6 * t_on[0]
        cd = [np.tile(t_on[rs.integers(0, len(t_on), len(f))], len(cf))]
    if "chick" in pp:                                       # closed: the top edge chatters on the bottom one,
        ck = pp["chick"]                                    # every bounce re-excites some of the modes
        cd = [np.zeros(len(f) * len(cf))]
        tau = ck["tau"] * (0.45 + 0.9 * v) * dscale
        wgt = amp * (f / np.sqrt(f * f + 2000.0 ** 2))      # tiny contacts are bright
        for g in range(int(ck["n"])):
            tg = 0.0004 + float(rs.exponential(tau))
            pick = rs.random(len(f)) < ck["frac"]
            gg = db2lin(ck["level"]) * (0.5 + 0.5 * v) * math.exp(-tg / (2.5 * tau)) * float(rs.uniform(0.6, 1.3))
            zc = wgt[pick] * gg / math.sqrt(ck["frac"]) * np.exp(1j * rs.uniform(0.0, _TWO_PI, int(pick.sum())))
            ac = alpha[pick]
            rc = 1.0 / (0.00012 * (0.3 + 0.7 * u[pick]))
            cf += [f[pick], f[pick]]
            cr += [ac, ac + rc]
            cz += [zc, -zc]
            cd.append(np.full(2 * len(zc), tg))
    y = _expsum(np.concatenate(cf), np.concatenate(cr), np.concatenate(cz), n, floor,
                None if cd is None else np.concatenate(cd))

    # --- turbulence: for a hard hit the first moments are a continuum, not a set of lines
    if pp.get("noise_db") is not None and v > 0.12:
        centers = np.array([700.0, 1400.0, 2400.0, 4000.0, 6500.0, 10000.0, 14500.0, 21000.0])
        edges = np.sqrt(centers[:-1] * centers[1:])
        band = np.searchsorted(edges, f)
        e_b = np.bincount(band, weights=0.5 * amp * amp, minlength=len(centers))
        nu = db2lin(pp["noise_db"] + kd.get("noise", 0.0)) * v ** 1.5
        rms_b = np.sqrt(e_b) * nu
        rms_b[0] = 0.0
        t60_b = _tab(pp["t60"], centers, log=True) * kd["t60"] * pp["noise_t60"]
        beta_b = 2.97 / (_tab(pp["bloom_ms"], centers, log=True) * 1e-3 * kd.get("bloom_time", 1.0) * v ** -0.6)
        nn = min(n, int(float(t60_b.max()) * SR))
        y[:nn] += fade(_turbulence(nn, centers, rms_b, beta_b, t60_b, rs), 0.0, 0.1 * nn / SR)

    # --- two cymbals on one rod
    if "clap" in pp:                                        # ... and the air squeezed out between them
        cl = pp["clap"]
        nc = int(0.06 * SR)
        tc = np.arange(nc) / SR
        chuff = gen.colored(nc, rs, -2.0)
        chuff = filt.eq(chuff, [("hp", 500.0, 0.7), ("lp", 3200.0, 0.7)], tail=0.0)
        chuff *= (1.0 - np.exp(-tc / (0.003 / v ** 0.3))) ** 2 * np.exp(-tc / 0.007)
        y[:nc] += chuff * (db2lin(cl["chuff_db"]) * float(np.max(np.abs(y))) / (float(np.max(np.abs(chuff))) + 1e-30))
    # the stick's levels are tied to the energy of the first 8 ms of what it set ringing (x 3 = where
    # such a signal peaks), not to its random peak: tick and ring come from the same blow, their ratio
    # is not a matter of luck, and not of how the rims happen to rattle afterwards either
    early = 3.0 * math.sqrt(float(np.mean(y[: int(0.008 * SR)] ** 2))) + 1e-30
    if "sizzle" in pp:
        y = _sizzle(y, pp["sizzle"], body, f_all, keep, 250.0 * ratio, amp, t60, v, dmp,
                    rng_for("cymbals.rattle", kit, piece, var, seed))

    # --- the stick
    if pp.get("tick_db") is not None:
        tk = _tick(pp["spec"], kd["bright"] + h_tilt - 3.0 * (1.0 - v) - 1.5 * shank,
                   pp["tick_disp"] * (1.0 + 0.2 * zone), pp["tick_ms"] * v ** -0.3, rs)
        g = early * db2lin(pp["tick_db"] + kd["tick"] + h_tick + 0.5 * zone) / (float(np.max(np.abs(tk))) + 1e-30)
        y[: len(tk)] += g * tk
        if pp.get("stick") is not None:
            st = _stick(int(0.03 * SR), kit, hand, rs)
            y[: len(st)] += st * (early * db2lin(pp["stick"]) / (float(np.max(np.abs(st))) + 1e-30))

    # --- a cymbal on a stand swings after a hard hit: slow, shallow movement of the spectrum
    sw = pp.get("swirl", 0.0) * v
    if sw > 0.01:
        y = _swirl(y, sw, 1.3 + 0.9 * float(rv.random()), rs)
    return _level(y, v, h_lvl)


_RATTLE_RATE = 9600.0    # micro-impacts per second while the rims of a pair of hats are in contact
_RATTLE_TILT = 2.0       # metal on metal is this much brighter than wood on metal, dB per octave


def _sizzle(y, sz, body, f_all, keep, f_low, amp, t60, v, dmp, rng) -> np.ndarray:
    """Half-open and open hats: the rims of the two cymbals rattle against each other.

    The bottom cymbal sits tilted on its seat, so the rims are nearest at one place.  How far they
    travel towards each other there is set by the slowest modes of both plates (below ``f_low``,
    250 Hz untuned: the families with two and three nodal diameters; a struck mode's displacement
    goes as 1 / f, and the heavier bottom cymbal moves less).  Every collision knocks those modes
    about, so the travel is not a sum of steady sinusoids but a narrow-band random motion around
    them (Q 3): the irregular 60-150 Hz rhythm of a sizzle.  The gap between the rims is a distance.
    Counted in units of the dying travel it grows as exp(t / tau) (tau: ``settle`` x the amplitude
    time constant of those modes; an open pair loses its excess travel to the collisions long
    before the modes die), and it is the smaller the harder the stroke (travel ~ vel ** 1.5) and
    the tighter the foot.  While the travel exceeds the gap the rims are in contact:

      * they chatter - _RATTLE_RATE micro-impacts per second, as strong as the rims are pressed
        together (full strength 0.6 x the rms travel beyond the gap), weaker as the travel dies.
        Each one rings both cymbals (all partials above 500 Hz, brighter than the stick does) for
        ``ring`` seconds before the next contacts soak it up.  In full contact that chatter is
        ``level`` dB against the wash the stick left above 2 kHz
      * that wash itself is held down by up to ``depth`` for as long as the rims keep meeting (as
        often as a random travel exceeds the gap), from the first contact on

    So the highs of a half-open hat are mostly made by the rattle: bursts of 1-6 ms, some 140 of
    them per second at first and never two alike, over a ring that is 16 dB down while it lasts.
    The rattle thins out as the travel no longer reaches across the gap: it has delivered 95 % of
    its energy 60 ms after a hard half-open stroke and 30 ms after a soft one; an open pair rattles
    lightly for 0.1 s when hit hard and not at all at vel 0.15.  What is left then is the clean
    ring, at the level it would have had.  The generator ``rng`` is the rattle's own, so the stick
    and the plates of a take do not depend on whether the rims meet.
    """
    n = len(y)
    f = f_all[keep]
    low = np.nonzero(f_all < f_low)[0]
    slow = t60[f < f_low]
    if len(low) < 4 or not len(slow):
        return y
    tau = sz["settle"] * float(np.median(slow)) / LN1000    # amplitude time constant of the rims' travel
    g0 = sz["gap"] * 4.0 ** (0.5 - dmp) / v ** 1.5          # gap / rms travel right after the stroke
    if g0 >= 2.6:
        return y
    ns = int(min(n, min(0.9, max(0.02, tau * math.log(3.2 / g0))) * SR))
    t = np.arange(ns) / SR
    gap = g0 * np.exp(t / tau + 0.12 * np.interp(t, np.linspace(0.0, t[-1], 16), rng.standard_normal(16)))

    # --- the travel: noise shaped by the slow modes, starting from rest (the stick has only just hit)
    nf = fast_len(ns)
    fr = np.fft.rfftfreq(nf, 1.0 / SR)
    nb = min(len(fr), int(np.searchsorted(fr, 4.0 * f_low)) + 1)
    fl = f_all[low]
    w2 = ((0.4 + np.abs(body["g0"][low])) / fl) ** 2 * np.where(body["side"][low] == 0, 1.0, 0.5)
    lines = w2[:, None] / (1.0 + ((fr[None, :nb] - fl[:, None]) * (6.0 / fl[:, None])) ** 2)
    shape = np.sqrt(np.sum(lines, axis=0))
    shape[0] = 0.0
    spec = np.zeros(len(fr), dtype=np.complex128)
    spec[:nb] = shape * (rng.standard_normal(nb) + 1j * rng.standard_normal(nb))
    travel = np.fft.irfft(spec, nf)[:ns]
    travel *= (1.0 - np.exp(-t / 0.002)) / (math.sqrt(float(np.mean(travel * travel))) + 1e-30)

    # --- contact -> chatter: shot noise through the modes of both plates
    contact = np.clip((travel - gap) / 0.6, 0.0, 1.0)
    idx = np.nonzero(rng.random(ns) < (_RATTLE_RATE / SR) * (contact > 0.0))[0]
    if not len(idx):
        return y
    wash = (f > 3000.0) & (f < 9000.0)
    a_wash = LN1000 / float(np.median(t60[wash])) if np.any(wash) else 1.0 / tau
    hits = np.zeros(ns)
    # an impact is as hard as the travel is large (1 / tau), but it also frees what the plates hold
    # (the wash's own decay): the chatter follows the mean of the two
    hits[idx] = np.sqrt(contact[idx]) * np.exp(-0.5 * (a_wash + 1.0 / tau) * t[idx]) * rng.standard_normal(len(idx))
    sel = f > 500.0
    fc = f[sel]
    ac = amp[sel] * (np.clip(fc, 500.0, 12000.0) / 4000.0) ** (_RATTLE_TILT / 6.02)
    ac = ac * np.exp(0.35 * rng.standard_normal(len(fc)))
    tc = sz["ring"] * body["q"][keep][sel] * (np.clip(fc, 500.0, 16000.0) / 4000.0) ** -0.15
    rho = 1.0 / (0.00010 * (0.3 + 0.7 * body["u"][keep][sel]))
    zc = ac * np.exp(1j * rng.uniform(0.0, _TWO_PI, len(fc)))
    nc = int((2.2 * sz["ring"] + 0.01) * SR)
    burst = _expsum(np.concatenate((fc, fc)), np.concatenate((LN1000 / tc, LN1000 / tc + rho)),
                    np.concatenate((zc, -zc)), nc, db2lin(-80.0) * math.sqrt(float(np.sum(ac * ac))))
    nw = min(n, ns + nc)
    nfft = fast_len(ns + nc)
    wet = np.fft.irfft(np.fft.rfft(hits, nfft) * np.fft.rfft(burst, nfft), nfft)[:nw]
    # a steady train of unit impacts has the power rate * sum(ac^2 tc) / (4 ln 1000); the wash has sum(amp^2) / 2
    top = fc > 2000.0
    wet *= math.sqrt(10.0 ** (sz["level"] / 10.0) * 2.0 * LN1000 * float(np.sum(amp[sel][top] ** 2))
                     / (_RATTLE_RATE * float(np.sum(ac[top] ** 2 * tc[top])) + 1e-300))

    # --- the wash the stick left, held down while the rims keep meeting
    lo, hi = filt.band_split(y, [2000.0])
    meeting = np.exp(-(0.778 * gap + 0.38 * gap * gap))      # erfc(gap / sqrt 2): how often a random travel exceeds it
    meeting *= np.minimum(1.0, np.arange(ns - 1, -1, -1) / (0.1 * ns))
    am = np.ones(n)
    am[:ns] -= sz["depth"] * meeting * (1.0 - np.exp(-np.maximum(t - t[idx[0]], 0.0) / 0.0015))
    out = lo + hi * am
    out[:nw] += wet
    return out


# ----------------------------------------------------------------------------- tambourine

_JINGLE_RATIOS = (1.0, 1.72, 2.36, 3.05, 3.63, 4.4, 5.1, 6.0, 6.9)
_JINGLE_DB = (-15.0, -6.0, -1.5, 0.0, -1.0, -3.0, -6.0, -9.0, -13.0)


@lru_cache(maxsize=16)
def _jingles(kit: str) -> dict:
    """The jingles of a tambourine: 2 small dished discs per slot, each a tiny bell (cached)."""
    kd = KITS[kit]["tamb"]
    rng = rng_for("cymbals.jingles", kit)
    nj = 2 * int(kd["pairs"])
    m = len(_JINGLE_RATIOS)
    base = kd["f0"] * np.exp(0.10 * rng.standard_normal(nj))
    f = base[:, None] * np.asarray(_JINGLE_RATIOS)[None, :] * np.exp(0.05 * rng.standard_normal((nj, m)))
    db = np.asarray(_JINGLE_DB)[None, :] + 3.0 * rng.standard_normal((nj, m))
    db = db + kd["bright"] * np.log2(f / 6000.0)
    t60 = 0.17 * (f / 5000.0) ** -0.35 * kd["t60"] * np.exp(0.2 * rng.standard_normal((nj, m)))
    return _frozen(f=f, db=db, t60=t60, tilt=rng.standard_normal((nj, m)))


def _jingle_bank(f, t60, z, n: int) -> np.ndarray:
    """Impulse responses of all jingles at once: (J, n) from (J, M) partial tables."""
    hop = 128
    chunks = -(-n // hop)
    s = (-LN1000 / (t60 * SR) + 1j * _TWO_PI * f / SR)
    nj, m = f.shape
    e_mat = _powers(np.exp(s).reshape(-1), hop).T.reshape(nj, m, hop)
    z_mat = (_powers(np.exp(s * hop).reshape(-1), chunks).T * z.reshape(-1)[:, None]).reshape(nj, m, chunks)
    a = np.ascontiguousarray(np.concatenate((z_mat.real, -z_mat.imag), axis=1).transpose(0, 2, 1))   # (J, chunks, 2M)
    b = np.ascontiguousarray(np.concatenate((e_mat.real, e_mat.imag), axis=1).transpose(0, 2, 1))    # (J, hop, 2M)
    out = np.empty((nj, chunks * hop))
    for j in range(nj):
        out[j] = _mm(a[j], b[j]).reshape(-1)
    return out[:, :n]


def _tambourine(kit: str, v: float, var: int, seed: int, tune: float, damp) -> np.ndarray:
    """One tambourine stroke: var % 3 = 0 a hit, 1 a shake down, 2 a shake up (module docstring)."""
    kd = KITS[kit]["tamb"]
    jg = _jingles(kit)
    mode = var % 3                                          # 0 hit, 1 shake down, 2 shake up
    rv = rng_for("cymbals.tamb.var", kit, var)
    rs = rng_for("cymbals.tamb.hit", kit, var, seed)
    ratio = 2.0 ** (tune / 12.0)
    dmp = float(kd["damp"]) if damp is None else float(damp)
    dscale = 2.0 ** (1.4 * (0.5 - dmp))
    loose = kd["loose"] * dscale ** 0.5
    nj, m = jg["f"].shape
    f = jg["f"] * ratio
    t60 = jg["t60"] * dscale
    n_ir = int(min(0.45, 1.25 * float(t60.max())) * SR)
    # two ways a jingle gets hit: flat against its partner (bright) or edge-on against the slot (duller)
    tilt = jg["tilt"] + 0.5 * rv.standard_normal((nj, m))
    amp_a = 10.0 ** ((jg["db"] + 2.5 * tilt) / 20.0)
    amp_b = 10.0 ** ((jg["db"] - 2.5 * tilt - 3.0 * np.log2(f / 5000.0)) / 20.0)
    amp_a *= (f < _F_TOP)
    amp_b *= (f < _F_TOP)
    ph = rs.uniform(0.0, _TWO_PI, (2, nj, m))
    ir_a = _jingle_bank(f, t60, amp_a * np.exp(1j * ph[0]), n_ir)
    ir_b = _jingle_bank(f, t60, amp_b * np.exp(1j * ph[1]), n_ir)

    # --- when the jingles collide
    lead = int(0.0002 * SR)
    burst = (0.05, 0.075, 0.065)[mode] * loose
    n = int((burst + 0.03) * SR) + n_ir
    out = np.zeros(n)
    clicks = np.zeros(n)
    pairs = nj // 2
    active = rs.random(pairs) < min(1.0, 0.4 + 0.75 * v)
    active[int(rs.integers(0, pairs))] = True
    for p in np.nonzero(active)[0]:
        if mode == 0:                                       # struck: everything is thrown at once
            t0 = 0.0002 + float(rs.exponential(0.0022 / v ** 0.5))
            strength = math.exp(0.45 * float(rs.standard_normal()))
        else:                                               # shaken: the slots arrive one after another
            centre, width = ((0.010, 0.0055), (0.013, 0.0065))[mode - 1]
            t0 = max(0.0004, centre * loose + width * loose * float(rs.standard_normal()))
            strength = math.exp(0.5 * float(rs.standard_normal())) * (0.8 if mode == 2 else 1.0)
        gap = float(rs.uniform(0.004, 0.013)) * loose
        bounces = 1 + int(rs.integers(1, 4 + int(3 * v)))
        tt, ss = t0, strength
        for b in range(bounces):
            if tt > burst + 0.02:
                break
            i0 = lead + int(tt * SR)
            bright = float(np.clip(0.25 + 0.6 * ss * v + 0.2 * rs.standard_normal(), 0.0, 1.0))
            for jn in (2 * p, 2 * p + 1):
                g = ss * float(rs.uniform(0.5, 1.2)) * (1.0 if rs.random() < 0.5 else -1.0)
                seg = min(n_ir, n - i0)
                out[i0:i0 + seg] += g * (bright * ir_a[jn, :seg] + (1.0 - bright) * ir_b[jn, :seg])
            clicks[i0] += ss * (1.0 if rs.random() < 0.5 else -1.0)
            tt += gap * float(rs.uniform(0.7, 1.3))
            gap *= 0.62
            ss *= float(rs.uniform(0.35, 0.7))
    # brass on brass and brass on wood: the contact itself
    cl = filt.eq(clicks, [("hp", 3200.0, 0.7), ("peak", 7500.0, 4.0, 0.8), ("lp", 17000.0, 0.7)], tail=0.0)
    ref = float(np.max(np.abs(out))) + 1e-30
    out += cl * (db2lin(-9.0) * ref / (float(np.max(np.abs(cl))) + 1e-30))
    if mode == 0:                                           # hand on the frame (and the head, if it has one)
        nt = min(n, int(0.12 * SR))
        t = np.arange(nt) / SR
        th = np.zeros(nt)
        for f0, lv, td in ((235.0, 0.0, 0.07), (410.0, -4.0, 0.05), (790.0, -9.0, 0.03), (1320.0, -14.0, 0.02)):
            fr = f0 * ratio ** 0.5 * math.exp(0.03 * float(rv.standard_normal()))
            th += db2lin(lv) * np.exp(-LN1000 * t / td) * np.sin(_TWO_PI * fr * t + float(rs.uniform(0, 0.6)))
        slap = filt.eq(rs.standard_normal(nt), [("hp", 700.0, 0.7), ("lp", 3500.0, 0.7)], tail=0.0)
        th += 0.5 * slap * np.exp(-t / 0.0025) / (float(np.max(np.abs(slap))) + 1e-30)
        th *= 1.0 - np.exp(-t / (0.0004 / v ** 0.3))
        g = db2lin(kd["thump"] + 2.0 * (1.0 - v)) * ref / (float(np.max(np.abs(th))) + 1e-30)
        out[lead:lead + nt] += g * th[: n - lead]
    return _level(out, v, float(np.clip(0.3 * rs.standard_normal(), -0.6, 0.6)), fade_in=0.0003)


# ----------------------------------------------------------------------------- shaker

def _shaker(kit: str, v: float, var: int, seed: int, tune: float, damp) -> np.ndarray:
    """One shaker stroke: var % 2 = 0 forward (the accent), 1 back (module docstring)."""
    kd = KITS[kit]["shaker"]
    back = var % 2 == 1                                     # even = forward (accent), odd = back
    rv = rng_for("cymbals.shaker.var", kit, var)
    rs = rng_for("cymbals.shaker.hit", kit, var, seed)
    ratio = 2.0 ** (tune / 12.0)
    dmp = float(kd["damp"]) if damp is None else float(damp)
    dscale = 2.0 ** (1.6 * (0.5 - dmp))
    td = kd["decay"] * dscale * (1.25 if back else 1.0) * math.exp(0.08 * float(rv.standard_normal()))
    ta = (0.0065 if back else 0.0026) / v ** 0.35 * math.exp(0.15 * float(rv.standard_normal()))
    n = int(min(0.6, ta * 3.0 + td * 9.0 + 0.03) * SR)
    t = np.arange(n) / SR
    # the bead cloud reaches the wall (rise), most beads have landed (decay), a few rebound
    env = (1.0 - np.exp(-t / ta)) ** 2 * np.exp(-t / td)
    t2 = (0.024 if back else 0.030) * dscale * (0.85 + 0.3 * float(rv.random()))
    env += 0.16 * np.exp(-0.5 * ((t - t2 - 2.0 * ta) / (0.35 * t2)) ** 2) * np.exp(-t / (2.5 * td))
    env /= float(env.max())
    lam = kd["rate"] * (0.6 + 0.4 * v) * env ** 0.6
    cnt = rs.poisson(lam / SR)
    knock = rs.standard_normal(n) * np.exp(0.3 * rs.standard_normal(n))    # beads differ, so do their knocks,
    grains = 2.2 * np.tanh(knock / 2.2) * np.sqrt(cnt) * np.sqrt(env)      # but none is faster than the shell
    hiss = rs.standard_normal(n) * env * 0.12               # beads sliding over each other
    x = grains / (math.sqrt(float(np.mean(grains * grains))) + 1e-30) * math.sqrt(float(np.mean(env * env)))
    x = x + hiss
    # the shell: a few broad resonances, nothing below its high-pass
    nfft = fast_len(n + 512)
    fq = np.fft.rfftfreq(nfft, 1.0 / SR)
    h = np.zeros(len(fq), dtype=np.complex128)
    for f0, qq, g in kd["res"]:
        fr = min(20000.0, f0 * ratio * math.exp(0.02 * float(rv.standard_normal())))
        h += db2lin(g) * filt.h_bp2(fq, fr, qq)
    h += 0.22 * filt.h_hp2(fq, 4000.0 * ratio, 0.7)
    tilt = kd["bright"] - (1.6 if back else 0.0) - 2.5 * (1.0 - v)
    h *= filt.h_hp2(fq, kd["hp"] * ratio ** 0.5, 0.8) * filt.h_lp2(fq, 18500.0, 0.7)
    h *= 10.0 ** (tilt * np.log2(np.maximum(fq, 500.0) / 6000.0) / 20.0)
    y = np.fft.irfft(np.fft.rfft(x, nfft) * h, nfft)[:n]
    if kd["knock"] > -30.0:                                 # the mass of beads thumps the shell
        nk = min(n, int(0.03 * SR))
        tk = np.arange(nk) / SR
        fk = 520.0 * ratio ** 0.5 * math.exp(0.05 * float(rv.standard_normal()))
        kn = np.sin(_TWO_PI * fk * tk) * np.exp(-tk / 0.004) * (1.0 - np.exp(-tk / ta))
        g = db2lin(kd["knock"] - 6.0 * (1.0 - v)) * float(np.max(np.abs(y))) / (float(np.max(np.abs(kn))) + 1e-30)
        y[:nk] += g * kn
    return _level(y, v, float(np.clip(0.3 * rs.standard_normal(), -0.6, 0.6)), fade_in=0.0005)


# ----------------------------------------------------------------------------- public API

def _num(x, default: float, lo: float, hi: float) -> float:
    """``x`` as a finite float clamped to lo .. hi; ``default`` if it cannot be read as one."""
    try:
        val = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return min(hi, max(lo, val))


def _int(x) -> int:
    """``x`` as an int of any size; 0 if it cannot be read as one."""
    try:
        return int(x)
    except (TypeError, ValueError, OverflowError):
        return 0


def hit(kit: str = "funk", piece: str = "hat_closed", vel: float = 0.8, var: int = 0, seed: int = 0,
        tune: float = 0.0, damp: float | None = None) -> np.ndarray:
    """One hit of a metal or shaken piece -> mono float32, dry, natural decay, onset at sample 0.

    kit    "funk" | "soul" | "jazz" | "rock70" (anything else: funk)
    piece  one of PIECES (anything else: hat_closed)
    vel    0.02 .. 1: peak -3 dBFS + 30 log10(vel); timbre, decay and bloom follow it
    var    the take, any integer: a new var is a new stroke at another spot.  Odd = left hand;
           shaker: odd = back stroke; tambourine: var % 3 = 0 hit, 1 shake down, 2 shake up
    seed   the session: same var, other seed = the same stroke played again
    tune   semitones, -12 .. 12: moves every partial, the spectral balance follows by 60 %
    damp   None = the kit's own, else 0 .. 1: the foot on the hats (loose .. tight), tape on ride
           and crash, a grip on tambourine and shaker
    Never raises: out-of-range values are clamped, anything unreadable falls back to the default.
    """
    kit = kit if isinstance(kit, str) and kit in KITS else "funk"
    piece = piece if isinstance(piece, str) and piece in PIECES else "hat_closed"
    v = _num(vel, 0.8, 0.02, 1.0)
    tune = _num(tune, 0.0, -12.0, 12.0)
    dmp = None if damp is None else _num(damp, -1.0, 0.0, 1.0)
    if dmp is not None and dmp < 0.0:
        dmp = None
    var, seed = _int(var), _int(seed)
    if piece == "tambourine":
        return _tambourine(kit, v, var, seed, tune, dmp)
    if piece == "shaker":
        return _shaker(kit, v, var, seed, tune, dmp)
    return _metal(kit, piece, v, var, seed, tune, dmp)


# ----------------------------------------------------------------------------- sound sheet

def _sheet(outdir: str) -> None:
    """Render the labelled sound sheet: per kit and piece one WAV with the stroke at vel 1.0, 0.6
    and 0.3 followed by four more takes at vel 0.8, per kit a short pattern that uses every piece
    in context (open hats choked by the foot), and index.txt with what is where."""
    import os
    import wave

    def write(name: str, x: np.ndarray) -> None:
        pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(os.path.join(outdir, name), "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(SR)
            fh.writeframes(pcm.tobytes())

    os.makedirs(outdir, exist_ok=True)
    index = [f"{'file':<24}{'t (s)':>8}  {'piece':<11}{'vel':>5} {'var':>4}  {'len s':>6} {'peak dB':>8}"]
    step = 60.0 / 104.0 / 4.0                                # a sixteenth at 104 BPM
    # (step, piece, vel) - the hats lane is choked by its next stroke, the rest ring
    hats = [(0, "hat_closed", 0.9), (1, "hat_closed", 0.4), (2, "hat_closed", 0.65), (3, "hat_closed", 0.4),
            (4, "hat_closed", 0.9), (5, "hat_closed", 0.4), (6, "hat_open", 0.8), (8, "hat_pedal", 0.4),
            (9, "hat_closed", 0.45), (10, "hat_half", 0.75), (11, "hat_closed", 0.4), (12, "hat_closed", 0.9),
            (13, "hat_closed", 0.35), (14, "hat_open", 0.85), (16, "hat_pedal", 0.42)]
    ride = [(16 + 2 * i, "ride_bell" if i in (2, 6) else "ride", (0.8, 0.5)[i % 2] + 0.1 * (i == 0)) for i in range(8)]
    perc = ([(16 + i, "shaker", (0.75, 0.45, 0.6, 0.45)[i % 4]) for i in range(16)]
            + [(16 + i, "tambourine", 0.8 if i % 8 == 4 else 0.45) for i in range(0, 16, 2)])
    for kit in KITS:
        for piece in PIECES:
            segs, pos = [], 0
            for vel, var in ((1.0, 0), (0.6, 0), (0.3, 0), (0.8, 1), (0.8, 2), (0.8, 3), (0.8, 4)):
                y = hit(kit, piece, vel, var)
                pk = 20.0 * math.log10(float(np.max(np.abs(y))) + 1e-12)
                index.append(f"{kit + '_' + piece + '.wav':<24}{pos / SR:8.2f}  {piece:<11}{vel:5.2f} {var:4d}  "
                             f"{len(y) / SR:6.2f} {pk:8.1f}")
                segs.append(np.concatenate([y, np.zeros(int(0.25 * SR), dtype=np.float32)]))
                pos += len(segs[-1])
            write(f"{kit}_{piece}.wav", np.concatenate(segs))
        mix = np.zeros(int((32 * step + 4.0) * SR))
        lanes = ((hats, True, -8.0), (ride, False, -11.0), (perc, False, -11.0), ([(0, "crash", 0.9)], False, -5.0))
        for lane, choke, gain_db in lanes:
            for i, (st, piece, vel) in enumerate(lane):
                if piece == "shaker":
                    var = i % 2 + 2 * i                      # forward on the beat, back in between
                elif piece == "tambourine":
                    var = (0 if vel > 0.6 else 1 + i % 2) + 3 * i       # struck accent, else shake down / up
                else:
                    var = i % 2 + 6 * i                      # alternating hands, a new take every time
                y = hit(kit, piece, vel, var, seed=1).astype(np.float64)
                if choke and i + 1 < len(lane):
                    y = fade(y[: int((lane[i + 1][0] - st) * step * SR) + int(0.02 * SR)], 0.0, 0.02)
                a = int(st * step * SR)
                mix[a:a + len(y)] += db2lin(gain_db) * y[: len(mix) - a]
                index.append(f"{kit + '_pattern.wav':<24}{a / SR:8.2f}  {piece:<11}{vel:5.2f} {var:4d}  "
                             f"{len(y) / SR:6.2f} {'':>8}")
        write(f"{kit}_pattern.wav", trim_tail(mix, -60.0))
        print(f"{kit}: {len(PIECES)} pieces and a pattern - {KITS[kit]['desc']}")
    with open(os.path.join(outdir, "index.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(index) + "\n")
    print(f"wrote {len(KITS) * (len(PIECES) + 1)} WAV files and index.txt to {outdir}")


if __name__ == "__main__":      # sound sheet: python3 -m junglekit.audio.cymbals OUTDIR
    import sys

    _sheet(sys.argv[1] if len(sys.argv) > 1 else "cymbals_sheet")
