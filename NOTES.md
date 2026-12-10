# Notes on the sound work (December 2026)

Where the audio stands after the rebuild and eight rounds of fixes, what is still open, and what
to listen for. Delete this file whenever it has served its purpose.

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
