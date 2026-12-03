# JungleKit

*A procedural ASCII/half-block rave, breakbeat synthesizer, and TidalCycles live-coding environment for your terminal.*

JungleKit pairs real-time beat-locked procedural terminal visuals with a pure-Python **TidalCycles-inspired pattern engine** and a vectorized **NumPy procedural breakbeat & synth DSP engine**. Every frame is computed live in 24-bit truecolor (switchable between edge-aware **ASCII** and hi-res **half-block** pixels), and every drum break, Reese bass, Rhodes chord, 808 cowbell, gabber kick, and dub siren is synthesized live from math—zero external WAV samples, zero compiled build step.

Sister project to **StasisKit**, sharing its lightweight zero-framework terminal architecture (`Canvas`, diffing 24-bit `AnsiEncoder`, raw TTY, translucent HUD, TOML companions, and isolated child-process audio) and cranking it from hypersleep to 174 BPM.

---

## Quickstart

```bash
./bin/junglekit
# or
python3 -m junglekit
```

Put it on your `PATH`:

```bash
ln -s /path/to/JungleKit/bin/junglekit ~/bin/junglekit
```

### Requirements

* **Python ≥ 3.11** and **NumPy** (zero other runtime dependencies).
* **Audio on Linux**: any one of `paplay` (PulseAudio / PipeWire-pulse), `pw-cat`, `pacat`, `aplay`, `play` (SoX), `ffplay`, or `mpv`.
* **Audio on Android (Termux, Android 8+)**: native `aaudio` via `ctypes` out of the box.
* **Headless / Muted**: `--no-audio` drives all visuals from deterministic beat-locked synthetic telemetry (`Telemetry.synthetic`), so every strobe, laser, jet afterburner, and skyline equalizer stays 100% reactive even without a sound card.
* **Optional**: `Pillow` (`PIL`) for `--snapshot` PNG export.

### Quick Examples

```bash
junglekit                                    # DJ Gemma-chan rave + Jungle breaks @ 166 BPM
junglekit -s highway -g phonk                # Midnight highway weave + Memphis Phonk @ 134 BPM
junglekit -s jets -g liquid --mode blocks    # Supersonic fighter jets in HI-RES half-block mode
junglekit -s breakmatrix -g breakcore --bpm 200
junglekit --no-audio --no-boot               # Visual-only mode with synthetic beat telemetry
junglekit --screensaver                      # Pure visuals, auto-cycles scenes, any key exits
junglekit --list                             # List all scenes, genres, companions & stems
junglekit --snapshot rave --mode blocks --size 140x44 --at 12 --out rave.png
junglekit --export-audio set.wav --genre liquid --variant 1 --minutes 2 --bpm 174
```

**Terminal tips**: Any 24-bit truecolor terminal works (Konsole, Kitty, Alacritty, WezTerm, Ghostty, iTerm2, Windows Terminal). Use a monospace font with full box-drawing & block glyph coverage such as **Hack** or **Noto Sans Mono**. A larger window or slightly smaller font yields sharper pixel geometry.

---

## Visual Scenes

Press `←` / `→` or `1`–`7` to switch scenes (each scene automatically selects its signature `default_genre` unless you toggle genre-lock with `l`). Press `v` / `V` to cycle each scene's visual variants, and `r` to toggle `ASCII` ⇄ `HI-RES` half-block rendering.

| # | Key | Scene | Default Genre | Highlights & Variants |
|---|---|---|---|---|
| 1 | `rave` | **DJ Gemma-chan Rave** | `jungle` | Procedural DJ Gemma-chan (cyan hair, beret with 4-color pins, headphones) behind twin spinning vinyl decks, 16-band LED wall, flexing bass stacks, sweeping club lasers, and bouncing crowd · *`warehouse` · `cyberpunk` · `sunset_fest`* |
| 2 | `highway` | **Midnight Highway Weave** | `phonk` | High-speed 3D perspective curving highway, JDM sports car dynamically weaving past traffic with exhaust pops, neon streetlights pulsing to 808 cowbells, and cockpit drift HUD · *`wangan` · `memphis` · `outrun`* |
| 3 | `jets` | **Supersonic Fighter Jets** | `liquid` | 3D swept-wing fighter jet & wingman executing phrase-synced maneuvers with Mach-diamond afterburners, vapor cones, scrolling canyon/cloud terrain, and fighter HUD overlay · *`canyon_run` · `mach_clouds` · `dogfight`* |
| 4 | `breakmatrix` | **Breakcore Slice Matrix** | `breakcore` | 3D cyber-tunnel, live break-slice matrix highlighting `break_slice_idx`, waveform trace, chromatic scanline tearing scaled to chaos, and calm breakdown wireframes · *`glitch_core` · `acid_wire` · `crt_overload`* |
| 5 | `canopy` | **Neon Jungle Canopy** | `jungle` | Deep parallax rainforest with swaying ferns, hanging vines, volumetric moonbeams, rising bioluminescent spores, monsoon rain, snare lightning, and bass-rippled river reflection · *`monsoon` · `biolum` · `dub_dawn`* |
| 6 | `skyline` | **Liquid Horizon** | `liquid` | Futuristic waterfront skyline over Fresnel-rippled water, skyscraper windows dancing as a 16-band equalizer, maglev light-trails, and chord-reactive twilight aurora · *`cobalt_dusk` · `amber_rain` · `emerald_night`* |
| 7 | `reactor` | **Bass Reactor** | `drill` | Rotating 3D plasma torus & bass core, stereo Lissajous oscilloscope trace, and concentric Tidal cycle / Euclidean beat rings with Sobel ASCII edge strokes · *`plasma_ring` · `acid_torus` · `monochrome_scope`* |

---

## Genres & Procedural DSP Engine

All audio runs in an isolated child process at **48 kHz** and streams low-latency spectral, envelope, slice, and pattern-span `Telemetry` back to the TUI over an IPC pipe.

Press `g` / `G` to cycle genres, `b` / `B` to switch between 3 musical variants (`0`, `1`, `2`) per genre, `<` / `>` to nudge BPM (`±2`), `space` / `f` to trigger live breakbeat fills and drops, and `m` to open the **Stems & FX Mixer** (`breaks`, `kick`, `bass`, `lead`, `pad`, `fx`, `grit`, plus master & mute).

| Genre | Default BPM | Sonic Signature |
|---|---|---|
| `liquid` | **174 BPM** | Crisp two-step breaks, warm jazzy Rhodes 7th/9th chords, rolling sub & filtered Reese bass, lush atmospheric pads |
| `jungle` | **166 BPM** | Chopped & time-stretched Amen breaks (with Akai S950 12-bit grit), deep sub-bass drops, dub sirens, reggae skank stabs |
| `breakcore` | **196 BPM** | High-speed sliced & reversed Amen/Think flurries, distorted gabber kicks, acid 303 stabs, glitch stutters |
| `phonk` | **134 BPM** | Iconic Roland TR-808 cowbell melodies (`1 : 1.4815` locked ratio), clipped sliding 808 subs, Memphis trap hats, lo-fi vinyl crackle |
| `atmospheric` | **170 BPM** | Flowing Apache breaks, wide dual-formant ethereal pads, tape-delayed Rhodes arpeggios, spacious Hadamard FDN reverb |
| `drill` | **182 BPM** | Hyper-syncopated Think/Amen micro-edits, rapid snare rushes, elastic pitch-shifted breaks, cerebral IDM acid bass |

### Virtual Break Buffers

Instead of bundling copyrighted WAV loops, JungleKit procedurally synthesizes stereo 1-bar/2-bar drum breaks (`amen`, `think`, `apache`, `twostep`, `phonk`) at startup (<20 ms each) with multi-layer acoustic kicks, modal shell snares, metallic ride/hat banks, baked room early reflections, tape saturation, and optional S950 12-bit crunch—then slices, pitches, reverses, and re-triggers them sample-accurately in real time.

---

## Live TidalCycles Mini-Notation Guide

JungleKit includes a pure-Python **rational-time** (`fractions.Fraction`) pattern engine modeled after [TidalCycles](https://tidalcycles.org/). The bottom HUD bar streams the active pattern ticker and highlights each firing token in real time via source `Span`s.

Press **`t`** at any time to open the **Live Tidal Pattern Editor**:

1. Press **`Tab`** (or `↑`/`↓`) to select a musical layer: `breaks`, `bass`, `lead`, `pad`, or `fx`.
2. Edit the TidalCycles mini-notation string inline (`←`/`→`, `Home`/`End`, `Backspace`, `Delete`, `Ctrl-U` clear).
3. Press **`Enter`** to hot-apply immediately! If there is a syntax error, it displays inline in red without stopping playback.
4. Press **`Ctrl-R`** to reset the current layer to its genre default, or **`Ctrl-X`** to reset all layers. Press **`Esc`** to close.

### Mini-Notation Reference

| Syntax | Meaning | Example |
|---|---|---|
| `a b c` | Sequence events evenly across 1 cycle | `amen:0 amen:2 amen:4 amen:6` |
| `~` | Rest / silence | `amen:0 ~ amen:4 ~` |
| `[a b]` | Subdivide one step into a sub-sequence | `amen:0 [amen:2 amen:3] amen:4` |
| `<a b c>` | Slowcat — alternate one element per cycle | `amen:0 amen:4 <amen:6 amen:7>` |
| `a, b` | Stack — play patterns simultaneously | `[amen:0 amen:4], [~ hat*4]` |
| `*n` / `/n` | Speed up by `n` / slow down by `n` | `amen:4*4` · `pad/2` |
| `!n` / `@n` | Replicate `n` times / elongate weight `n` | `amen:0!2 amen:4@2` |
| `?` / `?p` | Randomly drop events (50% or probability `p`) | `amen:3?` · `hat*8?0.25` |
| `(k,n)` / `(k,n,r)` | Bjorklund Euclidean rhythm (optional rotation `r`) | `bd(3,8)` · `cb(5,16,2)` |
| `{a b c}%n` | Polymeter aligned to `n` steps per cycle | `{c3 eb3 g3 bb3}%3` |
| `a\|b\|c` | Random choice each cycle | `amen:2\|amen:5\|amen:7` |
| `name:n` | Sample / break slice index | `amen:0`, `think:4`, `twostep:6` |
| Notes | Pitch names or MIDI numbers (`bass`/`lead`/`pad`) | `f2 ~ [f2 g2] c2 ~ eb2` |

### Pipe Combinators

Append `|` combinators right inside the Live Tidal Pattern Editor for instant breakbeat mangling:

```text
amen:0 amen:1 [amen:2 amen:3] amen:4 amen:5 amen:6 amen:7 | fast 2
amen:0 amen:2 amen:4 amen:6 | chop 8 | rev
amen:0 [amen:4*2] amen:2 amen:7 | stut 4 0.7 0.125
amen:0 amen:1 amen:4 amen:6 | hurry 1.5 | jux rev
think:0 ~ think:4 think:6 | every 4 rev | degrade 0.15
```

Supported pipe transforms: `fast`, `slow`, `rev`, `chop`, `striate`, `slice`, `splice`, `hurry`, `stut`, `jux`, `every`, `degrade`, `iter`, `linger`, `off`.

---

## SuperDirt OSC Bridge

JungleKit speaks standard **OSC 1.0** `/dirt/play` over UDP (pure Python stdlib, zero external deps), enabling bidirectional interoperability with external **TidalCycles**, **Strudel**, or **SuperCollider / SuperDirt**:

```bash
# Forward JungleKit's internal Tidal events out to SuperDirt (default port 57120)
junglekit --osc-out 127.0.0.1:57120

# Receive external TidalCycles /dirt/play messages and synthesize + visualize them live
junglekit --osc-in 57120
```

---

## Keybindings

| Key | Action |
|---|---|
| `←` `→` / `1`–`7` | Switch visual scene (auto-selects scene's genre unless locked) |
| `v` / `V` | Next / previous visual variant of current scene |
| `g` / `G` | Next / previous music genre |
| `b` / `B` | Next / previous musical variant (`0`, `1`, `2`) |
| `<` `,` / `>` `.` | Nudge BPM `-2` / `+2` |
| `space` / `f` | Trigger live breakbeat drop / snare fill rush |
| `t` | Open **Live TidalCycles Pattern Editor** (`Tab` layer, `Enter` apply, `Ctrl-R` reset, `Esc` close) |
| `m` | Open **Stems & FX Mixer** (`↑↓` select, `←→` level, `0` mute stem, `R` reset genre, `Esc` close) |
| `r` | Toggle `ASCII` ⇄ `HI-RES` half-block rendering |
| `[` `]` | Dim / brighten display |
| `-` `+` / `M` | Master volume / mute all |
| `l` | Lock / unlock genre when switching scenes |
| `a` | Toggle auto-cycling scenes |
| `c` / `C` / `s` | Talk to companion / switch companion / pin companion portrait |
| `i` / `tab` | Cycle HUD mode (`auto` → `pinned` → `hidden`) |
| `ctrl-l` | Force full terminal redraw |
| `?` | Help & TidalCycles quick cheat sheet |
| `q` / `esc` | Quit |

---

## CLI Reference

| Flag | Description |
|---|---|
| `-s`, `--scene SCENE` | Start on scene by key or number `1`–`7` |
| `-g`, `--genre GENRE` | Start with genre (`liquid`, `jungle`, `breakcore`, `phonk`, `atmospheric`, `drill`) |
| `--genre-variant N` | Musical variant (`0`, `1`, or `2`) |
| `--bpm BPM` | Override starting BPM (`60`–`240`) |
| `--mode ascii\|blocks` | Render style (`ascii` or `blocks`) |
| `--fps N` | Target frame rate (`4`–`60`, default `30`) |
| `-c`, `--companion ID` | Companion (`gemma`, `neon`, `claude`, or custom TOML) |
| `--show-companion` | Keep companion portrait pinned on screen |
| `--no-audio` | Disable audio process and run on synthetic reactive telemetry |
| `--mute` | Start muted |
| `--no-boot` | Skip startup boot check overlay |
| `--screensaver` | No HUD or chatter, auto-cycle scenes, any key exits |
| `--osc-out HOST:PORT` | Forward `/dirt/play` events via UDP OSC |
| `--osc-in PORT` | Listen for external `/dirt/play` UDP OSC events |
| `--list` | List scenes, genres, companions, and stem layers |
| `--init-config` | Write an example `~/.config/junglekit/config.toml` |
| `--snapshot VIEW` | Render a PNG snapshot (`--out`, `--size WxH`, `--at SEC`, `--variant V`, `--mode M`, `--genre G`, `--hud`, `--overlay`) |
| `--export-audio FILE.wav` | Export procedural audio to 16-bit stereo WAV (`--genre G`, `--variant V`, `--minutes M`, `--bpm B`) |
| `--version` | Show version and exit |

---

## Configuration & Companions

Generate a starter config with:

```bash
junglekit --init-config
```

Settings live in `~/.config/junglekit/config.toml`, while live session choices (mixer levels, companion, mode, scene variants, genre lock) persist in `~/.config/junglekit/state.json`. Manual edits to `config.toml` automatically override saved state on next launch.

Built-in companions (**Gemma-chan**, **Neon-chan**, and **Claude**) live in `junglekit/companions/*.toml`. Drop your own TOML companion into `~/.config/junglekit/companions/` and cycle to it with `C`.

---

## Credits & License

JungleKit is a proud sister project to **StasisKit**, building directly on its pure-Python + NumPy terminal framebuffer (`Canvas` / `AnsiEncoder`), raw TTY management, translucent HUD design, companion portrait system, and isolated child-process audio architecture.

JungleKit is free software licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**. See [LICENSE](LICENSE) for full details.
