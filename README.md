# JungleKit

*An endless, self-composing set of atmospheric jungle and drum & bass for your terminal, with visuals that follow the music.*

JungleKit writes its own tracks and mixes them into one another like a DJ would: an intro over the
last track's drop, a bass swap on the phrase, a breakdown, a second drop, the next record. The set
never repeats and never stops. Leave it running while you work, or turn the mood up for a party.

The audio engine uses no loops and next to no samples: a modelled
drummer plays original breaks on a modelled kit, the takes go through a modelled tape machine and
sampler, and the composer chops them the way jungle producers chopped funk records. Drum machines,
basses, electric pianos, pads, flutes, bells, rain and vinyl surface are synthesised the same way,
the first time a track needs them. The exceptions are three small packs of recordings that some
tracks play in place of the modelled instruments: hand percussion (shaker, tambourine, maracas,
hand claps) on about half the tracks, a jazz drum kit for the drummer on about three in ten of
the Atmospheric and Liquid tracks and one Jungle track in seven, and a Wurlitzer electric piano
in place of the tine piano on about one track in six.

Sister project of **StasisKit**: the same terminal framework and companions, for work and parties
instead of sleep.

Scene `9` is also a game of its own: **[Chibi Pac-Party](https://github.com/whp199/Pac-Party)**, a 3D
maze game for Windows and Linux with music composed by JungleKit.

*This is an unofficial fan project. It is not affiliated with, endorsed by or sponsored by any of the companies
whose AI models inspired its characters, or the makers of the games its scenes nod to. Their names and
trademarks belong to them.*

![JungleKit visual gallery](docs/gallery.png)

## Audio samples

**[▶ Listen in browser (interactive audio showcase)](https://whp199.github.io/JungleKit/)**

Each 33-second excerpt below was exported straight from the procedural engine with `--start drop`:

| Style | Mood | Home tempo | Listen / Download | Replay in JungleKit |
|---|---|---|---|---|
| Atmospheric | Cruise | 166 BPM | [MP3](docs/audio/atmospheric.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/atmospheric.mp3) | `junglekit --seed 42 -g atmospheric --genre-variant cruise` |
| Liquid | Cruise | 172 BPM | [MP3](docs/audio/liquid.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/liquid.mp3) | `junglekit --seed 7 -g liquid --genre-variant cruise` |
| Jungle | Rave | 164 BPM | [MP3](docs/audio/jungle.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/jungle.mp3) | `junglekit --seed 3 -g jungle --genre-variant rave` |
| Drumfunk | Rave | 170 BPM | [MP3](docs/audio/drumfunk.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/drumfunk.mp3) | `junglekit --seed 11 -g breakcore --genre-variant rave` |
| Halftime | Cruise | 160 BPM | [MP3](docs/audio/halftime.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/halftime.mp3) | `junglekit --seed 19 -g phonk --genre-variant cruise` |
| Techstep | Cruise | 172 BPM | [MP3](docs/audio/techstep.mp3) · [Download](https://github.com/whp199/JungleKit/raw/main/docs/audio/techstep.mp3) | `junglekit --seed 23 -g drill --genre-variant cruise` |

## Quick start

### Windows (standalone `.exe`)

Download **`JungleKit.exe`** from the **[latest GitHub Release](https://github.com/whp199/JungleKit/releases/latest)** and double-click it — no Python, WSL, or extra audio player needed.

* Because this is an unsigned indie build, Windows Defender SmartScreen may show *"Windows protected your PC"* on first launch (click **More info → Run anyway**).
* Looks sharpest in **Windows Terminal** (the default on Windows 11), with native 24-bit TrueColor and built-in Windows audio (`winmm`).

### Linux / Android (from source)

```bash
./bin/junglekit
```

or, from the repository folder:

```bash
python3 -m junglekit
```

To have it on your `PATH`:

```bash
ln -s /path/to/JungleKit/bin/junglekit ~/bin/junglekit
```

Requirements:

* Python 3.11 or newer and NumPy. Nothing else is needed to play.
* A sound player on Linux, any one of `paplay`, `pw-cat`, `pacat`, `aplay`, `play` (SoX), `ffplay`
  or `mpv`. On Windows (`winmm`) and Android (Termux, Android 8 or newer, `aaudio`), the native OS
  audio API is used directly.
* A terminal with 24-bit colour and a monospace font that has the block and box-drawing glyphs.
* Optional: Pillow, only for `--snapshot`.

The first seconds of a new track are composed while the previous one plays. Every start opens
without drums (eight bars of lead-in, or the first track's own beatless intro), so the music begins
within a second or two (about a second once its sounds are built) while the first break is still
being built. A sound that is not ready when its
bar comes up is left out of that bar rather than waited
for, and `~/.cache/junglekit/audio.log` says which. Built sounds are kept in
`~/.cache/junglekit/bank` (up to 1 GB, least recently
used files are removed first), so later starts are quicker. After an update, the sounds whose code
changed are built again the same way.

A few ways to start it:

```bash
junglekit                                   # where you left off (Atmospheric the very first time)
junglekit -g atmospheric --genre-variant focus
junglekit -g jungle --genre-variant rave -s rave
junglekit --seed 7 -g liquid                # set number 7, in Liquid
junglekit --no-audio                        # visuals only
junglekit --screensaver                     # no HUD, scenes change by themselves, any key exits
junglekit --export-audio set.wav --minutes 10 -g liquid
junglekit --list                            # scenes, styles, moods, companions, stems
```

## Styles and moods

A style decides the sound of the set: its tempo range, its harmony, which instruments and breaks
the composer reaches for. Change it with `g` / `G`; the next track is written in the new style and
mixed in without stopping the music. A track that is already on its way in plays first, so the new
style can take up to about a minute to arrive; pressing again does not delay it.

| Style | Key | Home tempo | Character |
|---|---|---|---|
| Atmospheric | `atmospheric` | 166 BPM | deep pads, bells and floating breaks |
| Liquid | `liquid` | 172 BPM | jazzy keys, warm sub, rolling breaks |
| Jungle | `jungle` | 164 BPM | chopped breaks, deep sub pressure, misty pads |
| Drumfunk | `breakcore` | 170 BPM | intricate live-sounding edits over sparse harmony |
| Halftime | `phonk` | 160 BPM | slow-motion breaks, dub space, deep gliding kick |
| Techstep | `drill` | 172 BPM | cold two-step, reese bass, city-light pads |

A mood decides how hard the set pushes. Change it with `b` / `B`.

| Mood | | |
|---|---|---|
| Focus | `0` | steady and spacious, long grooves, few surprises: for working |
| Cruise | `1` | rolling and melodic, full drops |
| Rave | `2` | bigger drops, busier breaks, faster mixing: for the party |

Every track gets its own title, key, tempo, break, kit, bass and instruments. Tracks follow one
another in related keys, and the tempo moves by a BPM or two per track, as it does on two
turntables.

## Keys

| Key | Action |
|---|---|
| `←` `→` `pgup` `pgdn` `1`–`9` `0` | scene (its style comes along unless the style is locked) |
| `v` `V` | next / previous variant of the scene |
| `g` `G` | next / previous style |
| `b` `B` | next / previous mood |
| `<` `,` and `>` `.` | tempo 2 BPM down / up, then held there (120 to 200) through every style and scene |
| `/` | release the held tempo: the set follows its tracks again |
| `space` | drop: one bar of build, then the crash |
| `f` | drum fill on the next bar |
| `n` | mix in the next track (within 32 bars, also during a hand-over) |
| `m` | stem mixer |
| `r` | ASCII or hi-res half-block rendering |
| `[` `]` | dim / brighten the screen |
| `-` `+` and `M` | volume down / up, mute |
| `l` | keep the style when the scene changes |
| `a` | change scenes automatically |
| `c` `C` `s` | companion: talk, switch, pin the portrait |
| `i` `tab` | HUD: automatic, pinned, hidden |
| `?` `f1` | help |
| `ctrl-l` | redraw |
| `q` `esc` | quit |

The stem mixer (`m`) has a fader for each of the seven stems and the master:
Breaks, Kick, Bass / Sub, Keys / Lead, Pads, Atmos / FX and Tops / Perc.
`↑` `↓` choose a stem, `←` `→` move the fader, `pgup` `pgdn` move it in large steps, `0` mutes
or restores the stem, `M` mutes everything, `R` resets the faders to the style's own balance.

## Scenes

Eleven scenes draw to the music: the kick, snare, bass and pad levels, the slice the break is
playing, the chord, the section and the drops all reach the visuals about 47 times a second.

| # | Key | Scene | Variants |
|---|---|---|---|
| 1 | `rave` | 3D multi-cam DJ booth, twin decks, lasers, crowd | `warehouse`, `cyberpunk`, `sunset_fest`, `booth_pov`, `stage_orbit` |
| 2 | `ark` | StasisKit Space Ark scanning an exoplanet of dancing flora & creatures | `exo_dawn`, `monsoon_scan`, `biolum_twilight`, `highland_mist` |
| 3 | `campfire` | moonlit campfire under the landed Space Ark: crafting, tea, dancing & swimming | `lakeside`, `pine_meadow`, `beach_bonfire` |
| 4 | `snowboard` | 1080° alpine snowboarding down infinite N64 slopes | `bluebird`, `alpenglow`, `night_powder` |
| 5 | `kart` | first-person Mario Kart-style race against Gemma, Neon & Claude | `rainbow_road`, `koopa_coast`, `royal_raceway` |
| 6 | `whiplash` | Gemma-chan teasing Claude on a 3D acoustic drum kit | `conservatory`, `carnegie_stage`, `midnight_practice` |
| 7 | `christmas` | Cloud & Local LLM-tans + Claude decorating a dove-topped tree, gifting, toasting & admiring the Nativity | `cozy_lodge`, `starlight_chapel`, `snowy_courtyard` |
| 8 | `jetski` | Wave Race 64-style jetski racing with Gemma, Neon, Kimi & Dipsy over 3D swells | `dolphin_park`, `sunset_bay`, `twilight_city` |
| 9 | `pacman` | Pac-Man-ified chibi LLM-tans eating cakes, sweets & sharing hugs | `pastel_bakery`, `neon_arcade`, `tea_garden` |
| 10 (`0`) | `band` | all 7 LLM-tans jamming live on 3D drums, grand piano, synths, guitar, bass, keytar & violin | `jazz_lounge`, `rooftop_twilight`, `festival_dome` |
| 11 | `canal` | rain-slick midnight canal, pulsing neon signs & drifting lantern skiff *(by Gemini Neon aboard StasisArk)* | `midnight_canal`, `harbour_fog`, `violet_arcade` |

Each scene brings a style of its own when you change to it, or start on it with `-s` or
`start_scene`; press `l` to keep the style you have. A plain start comes back in the style and mood
you left, and the very first start plays Atmospheric.

## How the music is made

**The studio.** All of it is NumPy code in `junglekit/audio/`.

* *Breaks* (`breakbeat.py`): twelve original four-bar breaks. A drummer model plays them with
  ghost notes, flams, drags and a human hand's timing; the kit (`kit.py`, `cymbals.py`: four kits,
  drums and cymbals as resonating heads and plates) is recorded with close, overhead and room
  microphones, sent through tape and vinyl, sampled by a model of a twelve-bit sampler and pitched
  up by changing the clock, which is where the tight, high sound of jungle breaks comes from.
* *Drum machines* (`tr808.py`, `tr909.py`, `machines.py`): the voices of the TR-808 and the
  TR-909, built from the circuits: bridged-T resonators, the six-oscillator metal of the 808's
  hats, the 909's six-bit cymbal samples. Under the break's own kick plays a layer kick whose
  pitch glides down onto the track's key.
* *Bass* (`bass.py`): sub, 808 boom, reese, FM, deep and upright bass on one voice that glides and
  never clicks.
* *Keys, mallets, pads, leads* (`keys.py`, `mallets.py`, `pads.py`, `leads.py`): tine and FM
  electric pianos, a workstation piano, organ and sampled-chord stabs; vibraphone, bells, kalimba,
  marimba and music box; string, choir, glass and tape pads; flute, pan pipes, voice, harp and koto.
* *Atmosphere and effects* (`atmos.py`, `sfx.py`): rain, surf, wind, forest and city at night,
  vinyl surface; risers, reverse cymbals, impacts, sub drops, thunder and chimes.
* *Recordings* (`sampler.py`, `sampkeys.py`, `samples/`, 5.7 MB in all). Hand percussion: single
  strokes of an egg shaker, a tambourine, maracas and hand claps. A drum kit: kick, snare,
  cross-stick, hi-hats, ride, crash and toms in up to seven velocity layers, which the drummer of
  `breakbeat.py` plays stroke for stroke in place of the modelled kit, through the same room, tape
  and sampler. A Wurlitzer electric piano: fourteen notes in two layers, repitched to the notes
  between, which plays the tine piano's chords and melodies. A track either plays a recording or
  the modelled instrument, and with a pack missing or damaged it plays the modelled one.

**The composer** (`composer.py`, `tracks.py`, `parts.py`, `motif.py`, with its song book in
`stylebook.py` and `harmony.py`). A track draws one of 12 arrangements, one of 86 chord progressions and
some of 81 ways of chopping a break, in a key that fits the track before it, never on that track's
chord progression (nor on one of the last four tracks' while another is free) and, wherever another
fits, not on its bass lines. About three tracks in four then write a chord loop of their own in the
manner of the one they drew, and about four in five put their sections together anew from the rows
of the written arrangements, so the drop, the breakdown and the length differ from track to track. Most tracks then write their own melody from their key, scale and chords: a
theme with its answer, a second theme, a fill and a slow top line (about one track in seven keeps
a theme from the song book). Through its main sections a track develops the melody in 8-bar
blocks (theme, variation, second theme, now and then eight bars without the lead) and brings the
theme back unchanged after every build and breakdown. The rhythms of its arpeggio and chords are
the track's own, and its bass lines pair hand-written bars anew. The composer decides where the
bass drops out and where the fills go, and keeps
varying the bars as it goes. A DJ model then chooses one of ten ways to bring the next track in
(long blend with a bass swap, quick cut on the one, echo out, double drop, and so on), each about
as often as the mood calls for where the two tracks' keys and tempos allow it, and when to do it.

**The desk** (`render.py`, `engine.py`). Each of the two decks has seven stem buses with filters,
ducking, and sends to convolution reverbs and a tempo-synced echo; the lead bus holds the sharpest
onsets of its patches (a sampled chord stab, a bell) a little under the rest, so that they never
pull the whole mix down at the master's limiter, and keeps a note or chord sustained over that line
down evenly rather than following its waveform. The master bus has a mid/side
equaliser, a glue compressor, a look-ahead limiter, a soft clipper and a true-peak guard. A slow
hand on the master fader brings the fullest sections of every track to about -13.5 LUFS, so the
drops of a set land at the same loudness: it reads a new track afresh on its first full bars, as a
DJ sets the gain of a track coming in, and never pushes while the limiter is at work. Lighter
grooves, builds, bridges and breakdowns sit a little to a few dB under the drops, and a lighter
section whose drums come out quieter than it was arranged gets up to 2 dB of make-up (a breakdown
without a beat that still carries the track, up to 1 dB). Both listen to the mix as it would sound
with every fader at
unity, so they never work against a fader you move (a fader pushed above unity does drive the
master's compressor and limiter harder, as on a hardware desk). True peaks stay below -1 dBTP. The
stereo image narrows below about 75 Hz (the sub sources themselves are mono) and a little between 3
and 9 kHz, so the snap of the drums stays in the middle while the air above keeps its width.

Audio runs in its own process at 48 kHz, so the picture can never make the sound stutter. Sounds
are built by background workers a few bars before they are needed.

## Export and replay

```bash
junglekit --export-audio set.wav --minutes 30 -g atmospheric --variant cruise
junglekit --export-audio drop.wav --minutes 2 -g jungle --variant rave --start drop --seed 3
```

`--export-audio` writes a 48 kHz, 16-bit stereo WAV faster than real time. `--seed N` chooses the
set: the same seed gives the same tracks in the same order, in the app and in an export (an export
uses seed 42 unless told otherwise). The app picks a new set number on every start and shows it on
the boot screen and in the help (`?`). When you quit, it prints the command that plays the set again
from its first track, for example `junglekit --seed 48213 -g atmospheric --genre-variant focus`;
with the same `config.toml`, that command plays the same set in the style, mood and tempo it began
with. `--start drop` begins at a track's first drop instead of its intro.

## Command line

| Flag | |
|---|---|
| `-s`, `--scene SCENE` | start on a scene, by key or number; its style comes along unless the style is locked |
| `-g`, `--genre STYLE` | style of the set |
| `--genre-variant MOOD` | `focus`, `cruise` or `rave` (or `0`, `1`, `2`) |
| `--bpm BPM` | hold this tempo (120 to 200) instead of following the set; `0` follows the set even when `config.toml` holds a tempo |
| `--seed N` | set number N (the app shows it; quitting prints the command that replays the set) |
| `--mode ascii\|blocks` | render mode |
| `--fps N` | frames per second, 4 to 60 (default 30) |
| `-c`, `--companion ID` | `gemma`, `neon`, `claude` or one of your own |
| `--show-companion` | keep the companion's portrait on screen |
| `--no-audio` | no sound; the visuals follow a built-in pulse |
| `--mute` | start muted |
| `--no-boot` | skip the start-up sequence |
| `--screensaver` | no HUD or chatter, scenes change by themselves, any key exits |
| `--list` | list scenes, styles, moods, companions and stems |
| `--init-config` | write an example `~/.config/junglekit/config.toml` |
| `--snapshot VIEW` | render a scene to a PNG (`--out`, `--size 140x44`, `--at SECONDS`, `--variant`, `--hud`, `--overlay`) |
| `--export-audio FILE.wav` | render the set to a WAV file (`--minutes`, `--variant`, `--start`, `--seed`, `--bpm`) |
| `--version` | print the version |

## Configuration and companions

`junglekit --init-config` writes `~/.config/junglekit/config.toml` with every setting explained.
What you change in the app (faders, volume, style, mood, scene, companion, render mode) is saved
in `~/.config/junglekit/state.json` and comes back on the next start; a line you edit in
`config.toml` wins over the saved value.

The companions (Gemma-chan, Neon-chan and Claude) are TOML files in `junglekit/companions/`. To
add your own, copy one to `~/.config/junglekit/companions/` and change it; `C` cycles through them.

If there is no sound, the reason is on the boot screen and in the mixer, and
`~/.cache/junglekit/audio.log` names every player that was tried and how it ended, with what to
install when there is none (or, when the audio engine itself failed to load, why). When the sound
server goes away (a PipeWire or PulseAudio restart, a slow resume from suspend), the set waits where
it was and comes back by itself: at once when the server makes its socket anew (within a second or two
when it serves a moment after that), otherwise at the next round of tries, at most ten seconds
later; the players are tried for about a minute. If the audio process
ends (it gave up, or the system ran out of memory), the app starts it again after 2, 5 and 15 seconds
and then every minute; the set then begins again from its opening, and the HUD says AUDIO RESTARTED
once the sound is back.

## Tests

```bash
python3 -I tests/audio_check.py     # the music engine: planning, rendering, controls, the live client
python3 -I tests/compose_check.py   # the melodies, figures and bass lines tracks write; the sample packs
python3 -I tests/fuzz.py            # the app: every key, every scene, resizes, the command line
python3 -I tests/encoder_check.py   # the terminal encoder
python3 -I tests/vterm_check.py     # the terminal emulator used by the tests
python3 -I tests/hosted_check.py    # inside the Android app: its buttons, pauses and playing unseen
```

The audio test plays into a silent stand-in player, so it makes no sound. `tools/audio_report.py`
measures loudness, spectrum and stereo width of a WAV file and draws spectrograms.

Two environment variables are there for listening to a change with and without it, on the same
set number. `JUNGLEKIT_SAMPLES=0` plays no recording at all (modelled percussion, kit and piano),
`JUNGLEKIT_SAMPLES=1` plays a recording wherever a pack has one, and without the variable each
track draws its own. `JUNGLEKIT_WRITTEN=1` plays the hand-written chord loops, arrangements,
melodies, figures and bass lines of the song book instead of the ones a track writes for itself. Both are read once, when
the program starts:

```bash
JUNGLEKIT_SAMPLES=1 junglekit --seed 11 -g liquid --genre-variant cruise    # every track on the recordings
JUNGLEKIT_SAMPLES=0 junglekit --seed 11 -g liquid --genre-variant cruise    # the same set, all modelled
```

## License

JungleKit is free software under the GNU Affero General Public License, version 3 or later
(`AGPL-3.0-or-later`). See [LICENSE](LICENSE).

The terminal view of the Android app comes from Termux and is under the Apache License 2.0: see
[android/terminal](android/terminal/README.md).

The recordings in `junglekit/audio/samples/` have licences of their own: the hand percussion comes
from the FreePats World Percussion set (CC0 1.0), the drum kit from Virtuosity Drums by Versilian
Studios (CC0 1.0), and the electric piano from Greg Sullivan's Wurlitzer EP200 (Creative Commons
Attribution 3.0; the recordings were cut, retuned and filtered for this package). Credits, sources
and licences are in [junglekit/audio/samples/LICENSES.md](junglekit/audio/samples/LICENSES.md).
