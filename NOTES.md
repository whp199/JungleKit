# Notes on the sound work (December 2026)

Where the audio stands after the rebuild and eight rounds of fixes, what is still open, and what
to listen for. Delete this file whenever it has served its purpose.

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
| `JUNGLEKIT_WRITTEN=1` | the song book's melodies, figures and bass lines (`GENERATIVE` empty) |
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
| `GENERATIVE` | the parts a track writes: `"lead"`, `"blocks"`, `"figures"`, `"bass"` | take a name out; `frozenset()` is the engine as it was |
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
```

The measuring scripts used during this work lived in a temporary folder and are not part of the
project.
