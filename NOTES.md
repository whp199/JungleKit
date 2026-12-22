# Notes on the sound work (December 2026)

Where the audio stands after the rebuild and eight rounds of fixes, what is still open, and what
to listen for. Delete this file whenever it has served its purpose.

## Singing around the snare (11 December 2026)

Try `./bin/junglekit -g jungle --genre-variant rave --seed 245`. Around 0:53,
the snare arrives early in a fill. The singer breaks off and brings the same
vowel back a little softer. In Liquid Cruise seed 9, listen around 1:00 and
1:02 for a held note breaking and the lower singer coming in late.

After the first eight bars of a main section, a recorded line can make room for
one snare. The singer comes back one or two sixteenths later, clear of the
written kicks and snares. The note still ends on time. The new rhythm can also
change the vowel choices elsewhere in the phrase. The band plays its original
parts. Live drum overrides happen after the singer learns the break.

Cruise allows one edit every four bars in alternate eight-bar blocks. Rave
allows one every two bars and gives the original rhythm eight bars out of 32.
Focus leaves the timing alone. In 36,000 planned bars (Liquid Cruise and Rave,
Jungle Rave and Atmospheric Focus, seeds 9, 40 and 42), 54 notes broke around
a snare and 30 came in late. In the nine runs used below, 132 of the 136 exact
melodic returns changed takes once the timing edits were in.

With and without the edits, five 500-bar plans differed in 56 of 109,858 events,
all sung phrases. The paired two-minute exports (Jungle Rave 245 and 87, Liquid
Cruise 9, Liquid Rave 84, Atmospheric Focus 40) stayed within 0.01 LU. The
Focus files were byte-identical. The lead in Jungle Rave 87 was 0.72 dB
quieter during full sections.

## Two singers, turntable cuts and Rave calls (11 December 2026)

Try these from the checkout with the default sample settings.

| Command | First track |
|---|---|
| `./bin/junglekit -g liquid --genre-variant cruise --seed 9` | The hook starts near 0:45. A high reply at 0:50 comes back in a lower voice around 1:01. |
| `./bin/junglekit -g atmospheric --genre-variant focus --seed 40` | Long sung notes from about 1:22. |
| `./bin/junglekit -g jungle --genre-variant rave --seed 42` | A chopped “yeah” leads into the drop around 0:56. |
| `./bin/junglekit -g liquid --genre-variant cruise --seed 7` | A scratch before the drop around 0:44. |

The singer plays the score from 24 short vowels. The melody sets the pitch of each
pulse, and the length of the note controls how fast the voice moves through the recording.
Slurred notes keep one take. The choices rotate over five eight-bar blocks against the
two readings of the rhythm. On alternate blocks the lower singer can take a whole reply
if its range fits. The lead channel and backing stay the same.

Focus leaves out the DJ cuts. Cruise can trade a reverse cymbal for a backspin, rewind
or scratch. Rave can also draw from 20 short calls. A track gets at most one of these
substitutions. The last 12 calls stay out of rotation, including other takes of the same
words. The seed determines the clip, speed and placement of any pickup fragments.

These 47 recordings add about 3 MB. [Credits and licences](junglekit/audio/samples/LICENSES.md)
ship with the packs. Missing recordings fall back to the synth or reverse cymbal.
`JUNGLEKIT_SAMPLES=0` disables all packs, including the older drums and piano.

In nine 3,000-bar plans (the three style and mood pairs above with seeds 9, 40 and 42),
143 of 148 returns of a recorded melody at least eight bars later changed the sequence
of takes. The comparison matched pitch, onset and duration within each track. The plans
used 35 turntable cuts and 27 spoken calls. Four paired two-minute offline renders of
the examples above kept the older packs active and toggled only the new ones. Integrated
loudness changed by less than 0.02 LU in every pair. Full sections measured −13.84 to
−13.43 LUFS and true peaks stayed below −1.5 dBTP.

## Drum performances, harmony, arrangements and wordless singing (11 December 2026)

Try `./bin/junglekit -g liquid --genre-variant cruise --seed 9`. The first track has a sung
intro and a vocal hook around 45 seconds in. Atmospheric Focus seed 14 has longer spaces
between phrases. Jungle Rave seed 33 has short replies over a busier beat.

- **Drums.** The main and top breaks each draw a performance, remembering the last 32
  tracks. Timing, ghost notes, fills and dynamics can change when a break returns. Four
  takes with large spectral changes stay out of rotation, leaving 44 across the 12 breaks.
  The bank can build a new take the first time it comes up.
- **Drops.** Several tracks can pass without a sub drop. The pitch sweep and drive now
  move through 32 positions within their previous ranges. Impacts rotate through six groups
  of four takes. In 60 Rave sets of 2,000 bars, none of the 327 sub drops or 1,135 impacts
  immediately repeated the previous take of its kind.
- **Harmony.** On uneven loops the tonic takes one of the longest slots. The composer
  can move an inner voice by semitones and change chords above a held bass. It checks the
  pad and keyboard voicings against that bass. Nine specialist progressions stay written.
  P51 and P68 can become ordinary modal loops, losing their IV to iv turn.
- **Arrangement.** Generated forms leave room for the lift into the bass and limit energy
  dips inside a drop. A short opening pickup is still possible, and a first bass run can
  still last 80 bars or more. The energy limits can also soften builds in Cruise because
  Focus shares some of those arrangements.
- **Voice.** On tracks that already use the wordless voice, the singer moves between a
  rounded and an open vowel. A stepwise melody can share one breath across up to three
  notes. Focus favours those connections. Rave clips some offbeat syllables. The same
  rhythm gets a second reading in alternate eight-bar blocks. The singer uses the existing
  lead channel and formant model, with no recordings or extra backing parts.

In three 200-track runs per style (seeds 77, 321 and 4242, Liquid Cruise, Atmospheric Focus
and Jungle Rave), 1,574 of 1,800 tracks wrote their chord loop. Of 1,692 returns of a main
break, 32 used the same take as its previous appearance as a main break. The seed still
reproduces a set. `JUNGLEKIT_WRITTEN=1` also restores take zero and the steady vowel.

Two-minute silent exports with and without just `"vocals"` in `tracks.GENERATIVE` used
the three listening examples above. Full sections measured −13.55 to −13.40 LUFS with
the new voices, within 0.04 LU of the old ones. True peaks stayed below −1.5 dBTP.
These measurements check levels. The vowel colour and spacing are listening decisions.

## Tracks that write their own chord loops and song forms (10 December 2026)

Nobody has listened to this. It was measured on plans and on silent exports, and the way to
judge it is the same set number with `"chords"` and `"form"` in `GENERATIVE` and with one or
both names taken out.

**What is new**

- **Before:** every track played one of the 86 chord loops of the song book in one of the 12
  arrangements of the style book. In 200 tracks a listener met 41 to 58 different root
  movements and 8 to 12 forms; a root movement came back after 20 to 28 tracks, a form after 5
  to 7, and the first drop fell on 4 to 6 different bars.
- **Three tracks in four write their chord loop.** A track draws a written loop exactly as
  before, and that loop fixes what the rest of the track was drawn for: mode, moods, length
  (4, 8 or 16 bars), key, and whether the chords are one planed shape or have no thirds. Then
  `chords` in `junglekit/audio/motif.py` writes a new loop of that kind in its place.
- **Where the chords come from.** From counts of the song book's own loops of the track's
  mode: which chord opens a loop, which chord follows which, where each root goes next, and
  which qualities each root takes. Loops of the track's harmonic mood count three times
  (`LOOP_MOOD`). A new loop may join two chords that no written loop joins, as long as the
  roots move as some written loop of the mode moves (`LOOP_NEW`), and one root move in about
  thirty is one the mode's loops do not make (`LOOP_STRAY`). A chord with a note from outside
  the mode (a dominant, a borrowed subdominant, a passing diminished chord) only goes where a
  written loop takes it. The last chord must lead back to the first, because the loop repeats.
  How long the chords last is taken from the written loops of the same length; liquid leans to
  chords of one or two bars (`LOOP_PACE`).
- **What a new loop always has:** the tonic's root, two roots or more, the tone that gives its
  mode its colour (the major sixth in dorian, the raised fourth in lydian, and so on), no chord
  twice running (the last chord and the first count, because the loop repeats), no half played
  twice, and other roots than the track before. A chord that only leads on (a diminished or
  half-diminished chord, or a chord off the tonic with a note from outside the mode) lasts two
  bars at most, as in every written loop of the kinds written here. Its device tags
  (`dev`) are given by what it really does, so the pads, the themes and the B section treat it
  as they treat a written loop. The B section is still a written loop, chosen for the new one.
- **Which loops stay written.** 18 of the 86 loops hang on something the counts cannot carry: a
  line cliche, a pedal or another written bass line, one held chord, or a chromatic mediant
  between chords that are not planed. A track that draws one of them keeps it (one track in
  five). Of the others one in twenty keeps its written loop (`P_WRITTEN_LOOP`).
- **Four tracks in five play a form of their own** (`junglekit/audio/forms.py`); one in five
  keeps the written arrangement it drew, bar for bar (`P_WRITTEN_FORM`). The track draws its
  written arrangement as it always did. The new form is walked from the rows of the four
  arrangements of the same mood letter: it starts on the first row of one of them, and after a
  row comes any written row that has the type and the place (intro, first run of bass, bridge,
  later run, outro) of the row that follows it in its own arrangement. A row is taken whole,
  with its stems, filters, chops and what happens at its end, so a riser still leads into a
  drop and a drop-out into a breakdown. Half the sections take their length anew from the
  lengths the written rows have in the same place (`P_LENGTH`), and a section's energy moves
  by up to 0.04 (`E_WANDER`). No row comes twice.
- **The rules of a form.** A walk that breaks one is thrown away and walked again (16 walks a
  form on average for the focus letter, 23 for cruise, 2 to 3 for rave; of 10,000 forms a
  letter 8, 44 and 0 find none in 120 walks and keep the written arrangement). They are what
  the written arrangements of a letter have in common: every boundary on 8 bars, sections with
  bass 16 or 32 bars; drums before the first bass; two or three runs of bass with a breakdown
  between; a section without drums somewhere; an outro with drums; every part as long as it is
  in one of the written ones, the whole within 16 bars of
  them; the energy rises into every run of bass and falls out of it, by no more than the
  mood's largest step; a later run comes up to the first; the mean energy stays in the mood's
  range; the lead has as many bars of full sections with the keys on as in the written
  arrangement that gives it the fewest; one tape stop at most.
- **Cue points** follow the style book's rule (`forms.cues`), which gives exactly the written
  cue points for all 12 arrangements. Two more rules keep the DJ's windows: from its first drop
  a form has as many bars left as the shortest written one of its letter, and its first run of
  bass ends no later than in the latest.
- **On screen** nothing names the arrangement; the status line shows section names as before.
  A walked form has the id `Cg11.3` (letter, set, track), which only `Composer.describe()`
  reports, and its sections are named by a rule (`intro`, `build`, `groove`, `drop`, `peak`,
  `switch`, `halftime`, `rollout`, `breakdown`, `rebuild`, `outro`, `outro_tail`,
  `outro_atmos`; further ones of a kind are numbered `_2`, `_3` and so on).
- **The two together.** The loop and the form are drawn on streams of their own and neither
  reads the other: a track has the same loop whatever its form and the same form whatever its
  loop. Of 3,600 planned tracks (six styles, three moods, two sets of 100 each) 60 % have both
  new, 21 % a new form over a written loop, 14 % a new loop in a written arrangement and 6 %
  both written. A section still plays its loop from the first chord: 16 % of the sections are
  shorter than the loop they play (an 8-bar section under a 16-bar loop) with the new parts
  and 15 % without, and no pairing of loop length and section length is new.
- **Three rules were added after two reviews of this pass** (10 December), each with a check
  that fails without it. Five new loops in 4,078 ended on the chord they began with: forbidden.
  3 % held a chord that only leads on (a V7b9, a ii7b5, a borrowed chord) for longer than two
  bars, which no written loop of these kinds does: such a loop is drawn again, none is lost,
  3.8 % of the loops changed. 17 % of the walked forms of the cruise letter (and so 4 to 9 %
  of all tracks, by mood) had drums in every bar, which no written arrangement has: such a walk
  is thrown away. The share of tracks with no bar without drums between their runs of bass is
  now the written one (cruise 16 %, focus 6 %, rave 8 to 9 %).
- **Not changed:** every draw a track made before (title, key, mode, tempo, break, kick,
  percussion, instruments), the memory that keeps the song book's loops and arrangements from
  repeating (it still holds the written ones a track drew), the DJ and the hand-over recipes,
  the desk and master, every gain. Compared on nine sets of 300 bars (six again after the
  three rules), every event of every stem and every bus: with both names taken out the plan is
  the one before this change; with
  `"chords"` alone the breaks, the kick, the top break and the effects are the same and the
  pads, the lead and the bass play other notes (the low-pass of the bass bus under the drone
  follows the chord's root, as it always did); with `"form"` alone a track keeps its title,
  key, chords, sounds, themes and bass lines, and its sections, cue points and hand-overs move.

**Switches**

| Switch | What it holds | Off |
|---|---|---|
| `"chords"` in `GENERATIVE` (`tracks.py`) | the chord loops the tracks write | take the name out |
| `"form"` in `GENERATIVE` (`tracks.py`) | the forms the tracks walk | take the name out |
| `P_WRITTEN_LOOP` in `tracks.py` | share of the tracks that could write a loop and keep the written one (0.05) | `1.0`: every loop is a written one |
| `P_WRITTEN_FORM` in `tracks.py` | share of tracks that keep the written arrangement (0.2) | `1.0` |
| `LOOP_NEW`, `LOOP_STRAY` in `motif.py` | how far a loop may leave what the written loops do (0.5, 0.05) | `0`: only joins and moves the song book has |
| `LOOP_PACE` in `motif.py` | liquid's lean to chords of one or two bars (3.0) | `{}` |
| `P_LENGTH` in `forms.py` | share of sections whose length is drawn anew (0.5) | `0`: written rows in a new order, every length as written |
| `E_WANDER` in `forms.py` | how far a section's energy moves (0.04) | `0` |
| `TRIES` in `forms.py` | walks before a track keeps its written arrangement (120) | |

`JUNGLEKIT_WRITTEN=1` empties `GENERATIVE` and so plays the written loops and arrangements as
well.

**Measured**

- **Repetition**, sets left alone until 200 tracks had been in front, two sets each, without
  both names -> with both:

| | liquid cruise | atmospheric focus | jungle rave |
|---|---|---|---|
| different root movements in 200 tracks | 56, 58 -> 116, 116 | 55, 55 -> 108, 122 | 45, 41 -> 107, 103 |
| tracks until a root movement returns (median) | 28, 28 -> 38, 36 | 22, 26 -> 28, 30 | 20, 21 -> 25, 34 |
| different forms in 200 tracks | 12, 12 -> 158, 170 | 8, 8 -> 154, 158 | 8, 8 -> 148, 155 |
| tracks until a form returns (median) | 7, 7 -> 25, 28 | 6, 5 -> 16, 26 | 5, 6 -> 23, 15 |
| bars the first drop falls on | 6 -> 6 | 5 -> 6 | 4 -> 6 |
| track length in bars (different lengths) | 160-200 (6) -> 152-216 (9) | 160-200 (5) -> 152-216 (9) | 160-200 (6) -> 152-216 (9), 152-208 (8) |
| bars a track is in front (mean) | 99, 101 -> 100, 101 | 148, 149 -> 149, 148 | 89, 88 -> 89, 88 |

  The shortest and the longest time in front stay inside the DJ's windows both ways: 64 to 144
  bars in liquid cruise (one of the two sets with the new parts has a track of 56, as other
  cruise sets have on the written arrangements), 112 to 192 in atmospheric focus (200 once with
  the new parts, the end of the window), 40 to 128 in jungle rave.
- **Lead** (the check's own count, a lead bar equal to the bar eight earlier): liquid 0.51 ->
  0.51, atmospheric 0.69 -> 0.71, jungle 0.48 -> 0.44 on the two hours a style the check plays;
  over six hours a style 0.49 -> 0.49, 0.69 -> 0.68, 0.42 -> 0.41. The atmospheric number on
  the check's two hours (0.7085) is close to its bound of 0.72; single hours run from 0.53 to
  0.82 with the new parts and from 0.62 to 0.76 without, so the next change that moves those
  36 tracks may fail that check without the lead repeating more. The forms move it, the chord
  loops do not (0.689 with `"chords"` alone, 0.713 with `"form"` alone). Heard bars with a lead
  line in liquid: 0.305 -> 0.281 on the check's two hours (the check asks for 0.27; this is
  the second number close to its bound, and the forms move it), 0.311 -> 0.296 over six hours.
- **Chord loops** (3,600 tracks, the loops alone): a new loop has the root movement of some
  written loop in 31 % of the cases (two-chord loops mostly) and is a written loop chord for
  chord in 9 to 10 %. Against the written loops they replace, chords per loop, number of roots,
  chord length, root movement and chord family are within 0.09 total variation (0.08 before the
  rule on chords that lead on); mode by mode the largest differences are in dorian (four-chord
  loops 32 % against 12 %) and lydian. The voice leading of the pads costs 20.7 on average with
  new loops and 20.6 without (`harmony.vl_cost`); the pad's top note moves 1.49 semitones on
  average (1.43), never more than 8. Long notes of themes lie on an avoid note of their chord
  for 0 sixteenths in 351,000 with the new loops and for 8 with the written ones (720 tracks).
  Lowest bass note 24, highest 51, as before.
- **Forms** (18 sets of 200 tracks, the forms alone): energy by bars focus 0.407 -> 0.403,
  cruise 0.577 -> 0.579, rave 0.679 -> 0.684; bars with bass 64.8 -> 64.7 %, 63.5 -> 64.5 %,
  62.1 -> 63.3 %; bars without drums 6.6 -> 6.3 %; ways out per track 3 at least, 3.26 -> 3.24
  on average. No hand-over left a hole.
- **Both together** (3,600 tracks): every harmony a section can ask for came at the first try
  (201,600); the checks of themes, figures, bass lines and block plans found nothing on 6,480
  tracks; 72 sets of 300 bars planned the same twice and with the look-ahead.
- **Cost.** Designing a track takes 2.5 ms instead of 1.8 (mean of 900, the quickest of three
  passes), 6.8 ms at worst instead of 2.3. A form of the cruise letter that finds none in 120
  walks takes 5 ms.
- **Exports** (6 minutes, without both names / with both; the last seven columns are with
  minus without in the tracks' fullest sections, the stems as they reach the desk):

| Set | LUFS | LUFS, fullest sections | True peak | kick | bass | breaks | pad | lead | 31.5 Hz | 63 Hz |
|---|---|---|---|---|---|---|---|---|---|---|
| liquid cruise 11 | -13.75 / -13.77 | -13.35 / -13.28 | -1.54 / -1.55 dBTP | -0.42 | -0.24 | +0.17 | +0.49 | +2.71 | -5.1 dB | +0.3 dB |
| atmospheric focus 12 | -14.05 / -14.26 | -13.46 / -13.56 | -1.48 / -1.54 | -0.98 | -0.19 | +0.08 | +0.47 | -0.61 | -0.3 | -0.3 |
| jungle rave 13 | -13.68 / -13.74 | -13.39 / -13.40 | -1.53 / -1.21 | +0.12 | -0.01 | +0.08 | -0.24 | +0.42 | -0.3 | 0.0 |

  No clipped sample, no sound late for its bar, none that failed to build, in any of them.
  Each set was also exported with one name alone, to see which of the two moves a number:
  - *The chord loops* move no drum: breaks and kick 0.00 dB in all three sets, bass +0.02,
    lead within 0.1, pad -0.15 to +0.40. They move the 31.5 Hz octave of liquid cruise 11 by
    -3.3 dB with the bass bus at the same level: in its fullest sections the written loops put
    the sub's root on F1 or F sharp 1 (43.7 and 46.2 Hz) in 55 of 131 bars, the new ones in 12.
    (The one-name exports of atmospheric focus 12 and jungle rave 13 were made before the
    three rules; their plans of 300 bars are the same event for event after them. Liquid
    cruise 11 changed, its second track had drums in every bar, and was exported again.)
  - *The forms* decide which sections are the fullest and what plays in them. In liquid
    cruise 11 the written arrangements have the keys at half or off in 80 of their 131 fullest
    bars, the walked forms in 32 of 112: lead +2.7 dB. The layer kick is at half in 32 of the
    112 bars instead of 16 of 131: -0.4 dB. In atmospheric
    focus 12 the fullest sections sit at energy 0.43 to 0.56 instead of 0.50 to 0.58. The
    layer kick is written from the section's energy, 2.0 hits a bar instead of 2.4 and a
    lower trim: -1.0 dB. The second break above the drums plays from energy 0.55 in focus, in
    16 of 116 fullest bars instead of 60 of 124: its stem (top break and percussion) -3.7 dB.
    No gain was touched.
  - *Loudness over a whole export* moves with the forms (-0.2 LU in atmospheric focus 12),
    because other sections fill the minutes; the fullest sections moved by 0.10 LU at most.
    Jungle rave 13
    reaches -1.2 dBTP between samples with a walked form (the samples stay at -1.54 dBFS, and
    the limit of -1 dBTP holds); of ten earlier exports of the forms alone three reached -1.1
    to -1.2 dBTP, two of them on the written arrangements.

**What to listen for**

- **Does a new loop hold together?** Set 12 in atmospheric focus opens with three tracks on
  new loops and new forms, set 11 in liquid cruise with two. A loop that wanders, that never
  feels at home on its first chord, or whose last chord does not want to go back to the first
  is what to listen for. `LOOP_NEW = 0` and `LOOP_STRAY = 0` keep the loops closest to the
  song book.
- **Borrowed chords and long loops.** 37 % of the new loops have a chord from outside the mode
  (a major IV in minor, a bVII in major, a V7b9), placed as the song book places them but in
  loops it does not have. One loop in five is 16 bars long with five to seven chords; these
  have the most room to go wrong.
- **Does a track still have a shape?** A build should lead somewhere, the breakdown should feel
  like a rest and the second drop like an arrival. If tracks seem to wander, try
  `P_LENGTH = 0` first (the written lengths in a new order), then a higher `P_WRITTEN_FORM`.
- **Joins.** Every row is followed by a section of the type it was written to lead into, but
  not by the same one: a riser may now land on a peak that was written after a breakdown, a
  drop-out on a groove at half keys. Listen at the boundaries for fills and risers that promise
  more than comes, and for drops that arrive without one.
- **The melody in the drops.** A walked form must give the lead as many full bars as the
  written arrangement with the fewest, and in liquid cruise 11 the first drop now has the
  keys full on where the written arrangement had them at half: the lead is 2.7 dB up in the
  fullest sections. Whether that is too much melody over the drop is for the ear.
- **Three runs of bass** (about one track in four, as before): two breakdowns in one track,
  now in orders nobody wrote. Tracks of 152 bars and of 208 to 216 bars are new.
- **The low end of liquid cruise 11** in its first two tracks, where the 31.5 Hz octave
  measured 5.1 dB lower (the roots fall higher). It goes the other way as well: in the review's
  exports of five minutes (made before the three rules) that octave measured 10.9 dB higher in
  liquid cruise 24 and 7.4 dB higher in atmospheric focus 20 with both names in, the bass
  stem's share of it 12 and 8 dB up. The level of the deepest octave follows where the roots
  fall, set by set; no gain was touched.
- **The longest chord is not always home.** Where the chords of a loop last differently (44 %
  of the new loops, 49 % of the written ones they replace), the tonic is among the longest in
  every written loop and in 60 % of the new ones; 4 % of the new loops neither open on the
  tonic nor rest on it, and in 1.6 % the tonic passes in an eighth of the loop or less. Such a
  loop may seem to be in another key. The rule that would force it (draw again unless the
  tonic is among the longest chords; one line in `motif.chords`) was tried and left out: it
  took the uneven rhythms from 44 % to 35 % of the loops and moved the chord rhythm twice as
  far from the written loops (0.11 to 0.20 total variation).
- **Other things a new loop does more often than the written one it replaces**, each in 2 to
  4 % of the new loops: the same roots twice over in a loop of four or six chords (other
  chords on them; 2.6 % against none), the same root twice running under two chords (2.7 %
  against 1.4 %), and a last chord that goes back to the first by a step no written loop of
  the mode ends with (3.5 % against none). A dominant that does not resolve is as common as in
  the written loops (5.5 % against 5.0 %).
- **Energy that sags inside a drop.** A run of bass now and then steps down by 0.10 or more
  and up again: cruise 23 % of the tracks (8 % on the written arrangements), rave 12 % (4 %),
  focus 11 % (9 %). Part of it is `E_WANDER` pushing a written step of just under 0.10 over
  the line. `E_WANDER = 0` is the switch.
- **Smaller things in walked forms**, each in under one track in ten: the same section type
  and length three times running (focus 7 %), a later run of bass that stays under the first
  (cruise 7 %, rave 4 %; written 4 % and 0), fewer than 16 bars of drums before the bass
  after a long opening (cruise 7 %, rave 5 %), a build into a section that is less than 0.10
  above it (focus 2 %).
- **True peak.** Jungle rave 13 reaches -1.21 dBTP between samples with both names in, -1.53
  without; the limit of -1 dBTP held in every export made, with 0.1 to 0.2 dB to spare in the
  worst of them.
- **Pedals and line cliches** are as they were; if the new loops are liked, these would be the
  next kinds to write (they need a bass line and an inner line, not only chords).

## A recorded drum kit and a Wurlitzer (10 December 2026)

Nobody has listened to this. It was measured on plans and on silent exports, and the way to
judge it is the same set number with `JUNGLEKIT_SAMPLES=1` and with `JUNGLEKIT_SAMPLES=0`.
Two reviews of the first version were acted on the same day; this section describes the result.

**What is new**

- **A recorded kit for the drummer.** `junglekit/audio/samples/vkit` holds 48 single strokes of
  a jazz kit from Virtuosity Drums (Versilian Studios, CC0, 2.5 MB): kick, snare in seven
  layers, cross-stick, closed, half-open, open and pedal hi-hat, ride, crash and two toms. On a
  track that draws it, the drummer of `breakbeat.py` plays the same strokes at the same times on
  these recordings instead of the modelled kit, and the take goes through the same room, tape
  and sampler. The main break and the top break of a track are on the same kit. About three
  tracks in ten draw it in Atmospheric and Liquid and one in seven in Jungle; the other three
  styles never do (`P_KIT` in `tracks.py`).
- **A Wurlitzer for the tine piano.** `samples/wurli` holds fourteen notes of Greg Sullivan's
  Wurlitzer EP200 in two layers (CC-BY 3.0, 2.0 MB; the credit the licence asks for is in
  `samples/LICENSES.md` and in the README). `sampkeys.py` plays the tine piano's chords and
  melodies on it: the same notes, lengths and vibrato, with a recording repitched by up to
  three semitones for each note. Of the tracks that have a tine piano (a little under half of
  all tracks), half draw the Wurlitzer in Liquid, 0.4 in Jungle and Drumfunk, 0.35 in
  Atmospheric, 0.3 in Halftime and 0.2 in Techstep (`P_SAMPLED_KEYS`). Over 3,600 planned
  tracks that is one track in six.
- **Which layer a note takes.** The Wurlitzer has a soft and a hard layer, meeting at velocity
  0.675. A note takes the layer of the velocity it was written with; as the pack first came,
  the 3 % by which every hit's strength wanders decided it, and at the 0.69 of melody notes
  off the beat 3 % of the notes fell into the soft layer (26 of 71 sixteen-note phrases mixed
  the two). Now no phrase written at one velocity mixes layers.
- **A missing or damaged pack** is as before: a track draws nothing from it and plays the
  modelled kit or piano, request for request. A pack that breaks after a track was planned (a
  file altered or gone while the program runs) gives the modelled break or phrase as well.
  Such a break says that it stands in for a recorded one (`stand_in`) and the bank does not
  keep it on disk. As the pack first came it was stored under the key that names the
  recordings, and later runs played it from disk after the files were whole again (3 cases of
  3). `tools/samples_index.py check` passes with 117 recordings in 5.65 MB (the budget is
  14 MB).
- **Taken out or turned down after the reviews.** Both packs were rebuilt with
  `tools/samples_index.py`; every file that stayed is byte for byte the one before, and each
  pack's `curation.json` says what was left out.
  - *The Wurlitzer's soft B4.* Its source is 0.78 s long and stops while the note still
    sounds. A soft B4 held for 0.72 s was 3.6 dB under the modelled note 100 ms before the key
    came up and 14.8 dB under it at key-up (A#4: 8.0 dB, A4: 5.1 dB). In 863 planned phrases,
    58 of 7,221 chord notes ended more than 3 dB into that fade, all of them soft notes at A4
    to B4; now no chord note ends more than 1 dB into a fade (one melody note of 620 does, as
    before), and the three notes are within 1.4 dB of the modelled one at key-up. Soft A4 now
    plays the F#4 recording, soft A#4 and B4 the C#5 one (1.06 s long). 424 of the 863 phrases
    changed; their level moved by -0.05 to +0.14 dB.
  - *The second take of the hard half-open hi-hat.* The two takes took the drummer's damping
    differently: 40 to 150 ms after the stroke the second was 1.0 to 7.9 dB over the first,
    the more the hat is damped. The first is nearer the modelled hat. 260 of 5,340 half-open
    strokes (4.9 %) are hard ones; they now play one recording.
  - *The kick's soft layer* (two takes). Against the modelled kick at the same strength they
    peaked 3.4 dB lower and were loudest 20 to 28 ms after the stroke (modelled: 5 to 8 ms).
    Soft kicks (160 of 925 kick strokes) now play the two hard recordings turned down: 1.4 dB
    under the modelled peak, loudest at 5 to 9 ms. Under 120 Hz they are 0.8 to 2.1 dB under
    the modelled kick (before: 0.3 to 1.5 dB).
  - *The cross-stick is 1.5 dB lower.* In five `rim_city` breaks the 2-8 kHz band was 1.0 to
    2.5 dB over the modelled break (mean 1.7) and is 0.7 to 2.2 dB over now (mean 1.4); the
    stick's slots are 0.4 dB over the modelled ones on average instead of 0.8. A take is
    brought to full scale by its peak after the strokes are mixed, so the trim can raise kick
    and hats instead of lowering the stick: on the breaks bus of the exported sets it gave
    +0.38 dB in liquid cruise 37 and -0.30 dB in atmospheric focus 12, both of which open on
    `rim_city`.
  - Over the 60 break requests of the sound review the recorded kit is
    0.30 dB over the modelled one in level on average (-0.33 to +1.53; before: 0.31, -0.38 to
    +1.46), 0.50 dB over under 120 Hz (-0.48 to +1.73; before: 0.69) and 0.01 dB over at
    2-8 kHz (-1.36 to +2.22; before: 0.04, up to +2.52).
- **Not changed:** every gain, the desk and master, what the drummer plays and how the breaks
  are chopped, the notes of every part. With the two new packs taken out of the samples
  folder a set is the one it was before, event for event (seven sets of 400 bars against the
  code before this change, every stem and bus).

**Switches**

| Switch | What it does |
|---|---|
| `JUNGLEKIT_SAMPLES=0` | no recordings at all: modelled percussion, kit and piano on every track |
| `JUNGLEKIT_SAMPLES=1` | a recording wherever a pack has one, on every track |
| `JUNGLEKIT_WRITTEN=1` | the song book's melodies, figures, bass lines, chord loops and arrangements (`GENERATIVE` empty) |
| `P_KIT`, `P_SAMPLED_KEYS` in `tracks.py` | the shares per style; take a style out or set it to 0 |

The first three are environment variables, read once when the program starts. A set number
plays the same tracks, breaks and notes with any of them; only what plays them changes.

**Measured** (4-minute exports, all recordings on against all off; "off" also turns the
recorded percussion off, so the differences include it)

| Set | LUFS off / on | True peak off / on | Breaks bus | Keys bus | Kit breaks | Piano phrases |
|---|---|---|---|---|---|---|
| liquid cruise 11 | -13.81 / -13.78 | -1.53 / -1.54 | +0.27 dB | 0.00 dB | 1,508 | 16 |
| atmospheric focus 12 | -14.37 / -14.33 | -1.54 / -1.57 | -0.23 | -0.04 | 1,118 | 2 |
| jungle rave 13 | -13.74 / -13.71 | -1.53 / -1.53 | +0.48 | 0.00 | 1,957 | 0 |
| liquid rave 24 | -13.78 / -13.77 | -1.52 / -1.54 | +0.53 | 0.00 | 1,830 | 0 |
| liquid cruise 37 | -14.08 / -14.01 | -1.20 / -1.52 | +0.64 | -0.03 | 1,312 | 100 |
| jungle rave 38 | -13.98 / -13.98 | -1.42 / -1.40 | -0.20 | +0.07 | 1,675 | 59 |

- All six sets were exported again with the packs as they are now. The bus columns are the
  stems as they reach the desk in the tracks' fullest sections, on against off; the keys bus
  (`lead`) carries the piano with the other melody instruments. The bus of the top break and
  the percussion moved by 0.42 dB at most (liquid cruise 37; 0.23 before the soft kicks were
  taken out); kick, bass and pads did not move. No clipped sample, no sound late for its bar,
  none that failed to build. Liquid cruise 11 as shipped (its first track on the kit, the
  piano not yet playing in four minutes): -13.78 LUFS, -1.54 dBTP.
- Against the first version of the packs, loudness and true peak of the six sets are the same
  to 0.01; the breaks bus moved by +0.08, -0.30, +0.03, +0.01, +0.37 and 0.00 dB.
- The first four sets hardly play the piano in their first four minutes, which is why the last
  two were added: they are the sets with the most piano phrases among 108 that were planned.
  With every recording on, 63 of those 108 sets have no piano phrase in their first four
  minutes.
- Spectrum, on minus off: the 4 kHz octave is 0.8 to 1.7 dB up in all six sets and the 8 kHz
  octave 0.1 to 1.2 dB down; 2 kHz moves between 1.1 dB down and 0.4 up, 250 Hz between 0.4
  down and 0.8 up, everything else by less than 0.8 dB.
- The snare recordings carry a shelf of +17 dB above 2.8 kHz, which lifts their noise too. In
  the last 100 ms of the eleven stored snare files (they are 450 ms long and fade out over the
  last 150) the level is 48 to 67 dB under the file's peak, and the part of it at 6-16 kHz is
  62 to 82 dB under (worst: the off-centre stroke of the fifth layer); the shelf raised that
  part by 10 to 13 dB. The modelled snare is over by then in two of the four kits and at soft
  strokes; where it still sounds it is 73 dB under its peak at the most, and 107 dB at 6-16 kHz.
  Before the fade, at 200 to 300 ms, the files are 36 to 49 dB under their peak (6-16 kHz: 47
  to 60 dB) and the loudest modelled kit 54 to 78 dB (6-16 kHz: 70 to 92 dB): the recorded
  snare is 4 to 37 dB over it there, 13 to 40 dB at 6-16 kHz. Whether that is noise or the
  drum's own ring was not separated.
- Building (timed with the first version of the packs, not again): a break on the recorded kit
  takes as long as one on the modelled kit (20 breaks
  through two worker processes: 2.0 and 3.1 s each on average in two runs, 3.7 s at worst;
  modelled 2.2 and 3.3 s, 4.8 s at worst). A piano phrase takes 18 to 29 ms on average, 93 ms
  at worst (modelled: 20 to 27 ms, 69 ms). A worker holds 274 MB at most while it builds
  recorded breaks (modelled: 265 MB).

**What to listen for**

- **The snare of the recorded kit:** whether backbeats and ghost notes are harsh or noisy with
  that shelf, and whether its ring (see above) is heard between strokes. The breaks
  `drag_strip` (38 snares) and `crescent_street` (57, with rolls) also show repetition: there
  are one or two recordings per layer.
- **Hi-hats:** closed and half-open hats peak 4 to 9 dB over the modelled hat at the same
  average level; `tight_sixteens` and `pocket_change` have the most of them. The half-open hat
  and the kick's tail were given a decay when packing (`stairwell_stomp`, `double_dutch`), and
  the pedal hat is loudest 6 ms after its cut. Hard half-open strokes are one recording now,
  each time the same one. In `crescent_street` the hat's slots are 2.7 to 4.5 dB over the
  modelled ones; turning the pedal hat down by 3 dB was tried and moved them by 0.03 dB, so
  what fills those slots is something else (not found).
- **Soft kicks:** they are the hard recordings turned down now and rise to -6 dB in 2.5 to
  4.7 ms (the soft takes: 3.4 to 6.6 ms, the modelled kick: 2.5 to 2.9 ms). `crescent_street`
  moved most: its kick slots were between 0.0 and 0.8 dB over the modelled ones and are
  between 0.7 dB under and 0.5 over.
- **Kick and snare tuning:** the kick is tuned down to between 0.65 (`stairwell_stomp`) and
  0.95 (`blue_note_ride`) of its pitch and has no beater click; `bongo_canyon` tunes the snare
  down to 0.66, and the snare wires move with the drum.
- **Outliers:** the cross-stick in `rim_city` (1.5 dB lower than it first was, the break
  still 0.7 to 2.2 dB over the modelled one at 2-8 kHz, and kick and hats up against the stick
  where the stick was the take's peak), `double_dutch` (in Atmospheric 1.5 dB over the modelled
  break in level, the most of the 60), and the ride in `blue_note_ride` and `sunday_ride`
  (peaks 8 to 9 dB over the modelled ride, 500 Hz 7 to 10 dB up).
- **The Wurlitzer against the tine piano:** at the same level its chords carry up to 8 dB more
  around 1 kHz and much less at 4-8 kHz. Whether it sits where the tine piano sat, or covers
  the melody.
- **The two layers:** the hard layer has about 8.5 dB more above 1 kHz than the soft one. A
  chord whose notes are written either side of 0.675 still takes both; listen for a step
  between neighbouring notes.
- **Single notes of the Wurlitzer:** the lowest ones played hard (D3 to F3, one peaky
  recording), the notes repitched by three semitones (E4 and F4 played hard, A4 and A#4
  played soft, E5 and A#5), and long soft melody notes above B4, where the recordings are
  short (0.7 to 0.95 s) and the note ends sooner than the modelled one.
- **Soft A#4 and B4 of the Wurlitzer:** they play the C#5 recording now, which is much duller
  than the one taken out: the energy from the second harmonic up is 23 dB under the note's (it
  was 14.5 dB with the recording that faded; the modelled piano has 12 to 13.5 dB). 435 of 7,221
  planned chord notes (6 %) are such notes. The step between two soft recordings that was
  between B4 and C5 is between A4 and A#4 now. If that is worse than a note that fades 0.1 s
  early, put `n071_1_1` back (the map is `samples/wurli/curation.json`).
- **Attack and vibrato:** melodies peak 1 dB lower on average at the same level and soft low
  notes rise more slowly than the model's; the tine piano's stereo vibrato is applied to a
  mono recording. Fast repeated notes are the same recording each time.
- **Hum:** a 100 Hz line 57 to 62 dB under the note is left in the four lowest soft
  recordings; dense chords in quiet sections would show it.
- **First start after the update.** Every break is built anew once (the drummer's code
  changed), as after any update.

## Tracks that write their own parts, and the first samples (9 and 10 December 2026)

Nobody has listened to this yet. Everything below was measured on plans and on silent exports;
the comparison to make by ear is the same set number with a switch off. On 10 December two
reviews of the first version were acted on; this section describes the result.

**What changed**

- **Melody.** About six tracks in seven write their own hook, answer, fill and slow top line
  from their key, scale and chords, plus a second theme (`junglekit/audio/motif.py`). The seventh
  keeps a hook from the song book. In six sets of an hour each, one track's main phrase came
  back in a later track (before: in 14 to 34 % of the tracks).
- **How a line moves.** A line that moves by step or skip is twice as likely to go on the same
  way as to turn back (`KEEP_ON` in `motif.py`), and a repeated pitch is half as likely as it
  was (`STEP[0]`). Hooks turn back on 50 % of their moves and repeat a pitch on 8 % (first
  version: 59 % and 15 %; the song book's hooks: 40 % and 0 %). About a third of the themes
  end on a note pushed ahead of the bar line, two sixteenths long on step 14 (`PUSH`).
- **Development.** Through its main sections a track moves in 8-bar blocks: theme, theme with
  one variation, second theme, and in about one block in twenty-three the lead rests while the
  chords or the arpeggio play in every bar of it. The first thing the lead plays in a track is
  always the first theme, and it comes back unchanged after every build, breakdown and main
  section in which the lead was silent.
- **The third main section** plays a thinned form of each phrase. That form is now one per
  phrase and track, so the phrase comes back as it was; in the first version a different note
  was dropped each time.
- **How much repeats.** A lead bar equals the bar eight earlier 51 % of the time in liquid, 69 %
  in atmospheric and 48 % in jungle (before: 75, 90 and 70 %; first version: 43, 44 and 42 %).
  The rise is the price of the two points above. Atmospheric focus sets are the ones to judge:
  their lead mostly plays the third main section, where a block "with one variation" is nearly
  the plain block. The plan allowed 55 %; `tests/compose_check.py` now allows atmospheric 72 %,
  and that bound is waiting for a yes or no.
- **One octave per voice.** A theme the track wrote stays in one octave of its instrument for
  the whole track; its statements no longer jump an octave from one to the next. The fill lies
  in the hook's octave and is written against the chord it lands on. Where parallel chords
  move so far apart that an instrument has no room left for a theme that follows them, the
  track writes its themes in the key instead (51 of 1,905 such tracks). In 14,400 designs no
  theme, variation or sequence leaves its instrument. What is left: about 17 notes in a million
  are still folded an octave, where a long note retuned to its chord leaves the patch's range.
- **Long notes and chord changes.** A long note of a theme or top line the track wrote ends at
  the bar line if the next chord would make it an avoid note (`_held` in `parts.py`). On 900
  tracks no top-line note is left sounding on such a chord (first version: 176 notes).
- **Arpeggio and chord rhythms** are written per track.
- **Bass.** Still the hand-written lines. Bar 1 is the line the track drew, bar 2 comes from
  another line of the same kind, with one small edit at most. Sub drops fall where they fell.
- **Recorded percussion.** `junglekit/audio/samples/worldperc` holds 55 single strokes from the
  FreePats World Percussion set (CC0, 1.2 MB; credits in `samples/LICENSES.md`). Half the tracks
  play them where they have the piece: the egg shaker for the 16th shaker, the tambourine
  (struck on the backbeats, shaken between), maracas for the off-beat shaker, a hand clap for the
  808 clap under the snare. The other half plays the modelled pieces as before.
- **A damaged pack.** When the samples folder is first read, every listed file is checked
  (2 ms for this pack). A set with a missing or altered file is left out whole and its piece
  is the modelled one again, hit for hit; in the first version such a file left holes in the
  shaker or the clap. Nothing is logged when that happens. `tools/samples_index.py check`
  still exits with an error for such a pack, but it now lists every file of the set as not
  taken and not indexed instead of naming the one that is wrong.
- **Not changed:** the desk and master, every gain, the breaks and how they are chopped, the
  kick, pads, chord progressions, song forms, hand-overs and titles. A set number still plays
  the same tracks in the same order over the same drums.

**Switches** (all in `junglekit/audio/tracks.py`)

| Switch | What it holds | Off |
|---|---|---|
| `GENERATIVE` | the parts a track writes: `"lead"`, `"blocks"`, `"figures"`, `"bass"`, and since 10 December `"chords"` and `"form"` (see the top of this file) | take a name out; `frozenset()` is the engine as it was |
| `P_WRITTEN` | share of tracks that keep a hook from the song book (0.15) | `1.0`: every hook is a written one |
| `P_SAMPLED` | share of tracks that play the recorded percussion (0.5) | `0` |

With `GENERATIVE = frozenset()` and `P_SAMPLED = 0` the plan is the old one event for event
(compared again on 10 December with the code before this change: six sets, 2,400 bars, every
stem and bus). `"blocks"` without `"lead"` develops the written hooks; `"bass"` is the one
change to the low end and can go alone.

**Measured** (4-minute exports, as shipped against the switches off. First version: liquid
cruise 11, atmospheric focus 12, jungle rave 13, drill rave 44, jungle rave 17. The first three
were exported again on 10 December.)

- Loudness within 0.1 LU, true peak at the guard's -1.5 dBTP both ways, no clipped sample, no
  sound late for its bar. The three new exports: -13.81, -14.37 and -13.74 LUFS, within 0.03 LU
  of the switches off.
- Spectrum within 0.7 dB per octave, except 22-45 Hz on two sets: 1.5 dB less on atmospheric 12
  and 1.3 dB less on jungle 17. That is those sets' new bass pairs, which spend less time on
  their lowest notes. Over 72 planned sets the bass spends the same share of its time on every
  low note as before (within 0.6 points); a single set moves 4 points either way.
- Breaks, kick, pads and effects reach the desk at the same level to 0.02 dB, with the recorded
  percussion and clap in. Over 41 sets of the first version the bass bus is 0.0 dB off on
  average in the full sections (1.3 dB either way at most) and the lead bus 0.1 dB down (2.6
  down to 1.9 up).
- The lead bus in the full sections of the three new exports, against the switches off:
  liquid 11 0.1 dB down, atmospheric 12 1.2 dB up, jungle 13 1.4 dB down (first version: 0.5
  down, 0.9 up, 1.6 down). The bass bus did not move.

**What to listen for**

- **Does a track still have a tune you would know again?** The theme should be clear by the
  second time it comes round, and the second theme should sound like the same track. If a track
  seems to noodle, `"blocks"` is the first switch to try, then `"lead"`.
- **Too much of the same in atmospheric focus?** See "How much repeats" above. If eight bars
  come round too literally there, the place to start is the table of what follows a theme
  (`TRANS` in `motif.py`); nothing has been tried there yet.
- **Phrase ends.** The new themes end on a note of two sixteenths or more, answers at home.
  Listen for endings that hang, most of all over the progressions that move in parallel
  chords, and for the pushed last note: whether it leads into the next bar or sounds cut off.
- **Top lines in breakdowns.** A long note that ends early at a chord change leaves the rest
  of its length empty (117 of 8,488 long top-line notes on 720 tracks).
- **Melody against chords.** No gain was changed. The themes tracks write sit more off the beat
  and have shorter notes than the song book's, and a note off the beat is played softer
  (`_realise` in `parts.py`: 0.69 against 0.75 on a beat). With 0.65 there, 18 sets of the
  first version had the melody 0.7 dB softer and the chords and arpeggio 0.3 dB louder than
  before. With 0.69 the lead bus of the three new exports is 0.2 to 0.3 dB up on the first
  version; the themes changed too, so that is not the 0.69 alone. If melodies still seem to
  sit back, that is the number to raise.
- **Variations.** On the tracks that keep a song-book hook, a variation may change note
  lengths even where no pitch changes.
- **Bass.** Whether a line still reads as one riff over its two bars. `"bass"` out of
  `GENERATIVE` gives the written lines back and nothing else.
- **Recorded shaker and tambourine.** They are brighter than the modelled ones (most of their
  energy is at 8-16 kHz) and were matched by level, not by ear: they may read thinner. The maracas
  are 3 dB down for the length of their strokes.
- **The hand clap** is one dry clap, as loud as the 808 clap it replaces but shorter and without
  its burst. It plays under the snares of about one track in ten (jungle rave 17 from bar 17).
- **The tambourine's struck backbeats.** The modelled tambourine only ever shakes with the
  patterns in use; the recorded one is struck on beats 2 and 4 (`_perc_spec` in `parts.py`).
- **First start after the update.** Phrases, bass lines and the recorded hits are new sounds and
  are built on first use, as after any update.

## Where it stands

- The music is a composed DJ set: `composer.py` plans tracks and hand-overs, `parts.py` writes
  each bar, `render.py` mixes it on two decks into a mastering chain, and `engine.py` plays it
  live or exports it. Sounds are built from the instrument modules and cached on disk. The
  README's "How the music is made" describes all of it.
- History: `a5af04d` replaced the Tidal patterns with this engine, then eight fix rounds
  followed, one commit each. Every round fixed problems found by measuring rendered sets, and
  added a test for each fix to `tests/audio_check.py`.
- Rounds 1 to 7 were each re-measured afterwards on fresh seeds by a separate check; what that
  check found went into the next round. Round 8 (`20e514a`) passed all four test programs, and its
  authors measured it, but it has not had that separate check: the work stopped there.
- After an update, the sounds whose code changed are built again on first use. Round 8 changed
  the bass lines and the rhodes phrases, so the first minutes of the next start build those
  again. A sound that is not ready in time is left out of its bar, not waited for.

## What round 8 changed, and what to listen for

- **New tracks reach the set's level sooner.** On a new track's first eight full bars the master
  fader reads that track afresh and moves faster, still at most 0.3 dB a second. Before, a
  quieter track's first drop could sit up to 1.4 dB low for 10-15 s, and so could the drop
  right after a double drop. If a drop seems to swell during its first bars, this is the cause
  (`_FRESH_BARS` in `composer.py`; 0 turns it off).
- **The fader and make-up hold still while the limiter is busy.** Pushing harder there only
  drove the drums further into the limiter (`Desk.LIM_HOLD_S` in `render.py`; 0 turns it off).
- **Drop impacts are 3 dB quieter.** They used to push the limiter 1.3-2 dB on the drop's first
  beat.
- **Double drops** only go into a new track whose beat carries on for 32 bars after the cut.
  Before, about one in twelve fell into the new track's ambient breakdown.
- **Breakdowns without a beat** that still carry the track get up to 1 dB of make-up.
- **The high-pass filter-out hand-over** brings the new track in near full as the old one goes.
- **Lowest bass notes.** The reese gives way note by note under A1, like the other bass patches.
  A track whose line sits mostly at F1 and below gives way a little more there.
- **Held lead notes and chords** that are too hot now stay down evenly instead of picking up a
  slight grain.
- **The rhodes** has a slightly deeper stereo vibrato.
- **Engine.**
  - Over a set's first 16 bars and during hand-overs the engine keeps about 0.8 s of audio
    queued instead of 0.45 s. The genre, tempo, fill and event keys can then answer up to about
    0.4 s later; faders, volume and mute are not affected.
  - The audio process now hands freed memory back every 30 s. In 40 minutes it stayed at
    0.6-0.75 GB instead of climbing past 1.1 GB.

## Known open issues (measured, not fixed)

The sets named here can be exported to hear them, e.g.
`junglekit --export-audio x.wav --minutes 4 -g drill --variant focus --start drop --seed 208`.
Measurements were on the code as it was then. Round 8 changed hand-overs, so a set may not
replay the same way.

1. **Deep bass on some drill and phonk sets.**
   - Still too much at 40-50 Hz:
     - drill focus 208: lines on F1;
     - drill focus 306: one track entirely at F1 and under, another on A1 roots;
     - drill focus 301: A1 roots, since the reese change.
   - Short of sub at 31.5-40 Hz: drill cruise 302, drill focus 301 and 316.
   - Next step: a per-track rule like the one for F1, keyed on time spent at A1, and giving
     lines that hardly go under A1 their fundamental back.
2. **A breakcore groove drives the limiter by itself** (breakcore cruise 144, "theme" sections,
   about 4-5 % of the time). A break hit and the kick land together, in phase.
   - Fix to try: dip the break bus about 3 dB for 20-30 ms where a kick lands on a break hit,
     or trim the kick about 2 dB in such grooves.
3. **Two drop landings without an impact still take 1.3-1.9 dB of limiting on their first
   beat.** One lands on a riser (atmospheric cruise 12, second drop); one is two breaks in a
   hand-over (breakcore cruise 314, first drop). Next step: the riser's gain, or the drum
   level.
4. **A very sparse intro after a filter-out hand-over sits about 2.7 dB under where it should**
   (phonk cruise 315). Its breaks are very quiet and it has no bass. Next step: fuller intros
   in `tracks.py`, or a larger make-up allowance for intros.
5. **Two sets are slightly narrow in stereo** (atmospheric cruise 12; liquid rave 333).
   - The first loses a little side in the desk's mid/side stage.
   - The second is held in by `_PAD_WIDTH_ALONE`, which was narrowed earlier on purpose for
     other sets. This needs a decision, not just a number.
6. **Drill riffs come back sounding identical.** Drill draws as many lines as other styles, but
   always plays them on the same reese. A variant of a returning line (rhythm, ghost notes)
   would fix it.
7. **The same set number in two styles gives the same song forms** (sections and hand-over
   choices), though keys, progressions, tempos and breaks differ. Putting the style into that
   draw changes every set and every test that expects a fixed plan.
8. **Audio margin at section changes under heavy machine load.** The hand-over margin does not
   cover a jump into a fuller section. In one 40-minute run on a busy machine the queue fell to
   0.07 s there, close to a dropout. Next step: the same 0.25 s floor for the first bars after
   such a change.
9. **The big-room cut on one break** (rim_city in a large room) costs the kick about 0.5-1 dB of
   low-mid punch. Accepted for now; cutting only the room did not reach the same depth.

## If it sounds overengineered

Most of the automatic mixing sits in a few places, and each newer layer is a one-line switch:

| Layer | Where | Off |
|---|---|---|
| Fresh reading of a new track's level | `composer.py` `_FRESH_BARS` | `0` |
| Hold while the limiter works | `render.py` `Desk.LIM_HOLD_S` | `0.0` |
| Peak guard on the lead bus | `parts.py` `_LEAD_PEAK_DB` | `None` |

The older layers (the slow loudness ride, the make-up for lighter sections, the double drop's
rest on beat one, the bass rules under A1) are woven into the composer and the desk. Taking them
out would need re-tuning and re-testing, not a switch.

## Decisions for you

- **Real drum sounds:** every sound is made by the program. The breaks are a modelled kit,
  recorded and resampled in code. Loading your own break recordings, or a CC0 sample pack,
  would come closest to real drum machines and samplers. It would mean a loader for sample files
  and a choice of where they live. A pack is a download, so it needs your go-ahead.
- Whether to keep refining the automatic mixing, or pull some of it back (see above).

## Running the checks

```bash
python3 -I tests/audio_check.py     # the music engine: planning, rendering, controls, the live client
python3 -I tests/compose_check.py   # the melodies, figures and bass lines tracks write; the sample pack
python3 -I tests/fuzz.py            # the app: every key, every scene, resizes, the command line
python3 -I tests/encoder_check.py
python3 -I tests/vterm_check.py
python3 -I tests/hosted_check.py    # inside the Android app (android/)
```

The measuring scripts used during this work lived in a temporary folder and are not part of the
project.
