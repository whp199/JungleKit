# Notes on the sound work (December 2026)

Where the audio stands after the rebuild and eight rounds of fixes, what is still open, and what
to listen for. Delete this file whenever it has served its purpose.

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
python3 -I tests/fuzz.py            # the app: every key, every scene, resizes, the command line
python3 -I tests/encoder_check.py
python3 -I tests/vterm_check.py
```

The measuring scripts used during this work lived in a temporary folder and are not part of the
project.
