# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command line entry point: python3 -m junglekit (or ./bin/junglekit)."""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import re
import sys

from . import __version__

_NUM = r"((?>\d+(?:\.\d*)?|\.\d+))\s*"
_DURATION = re.compile(
    rf"(?:{_NUM}h(?:ours?|rs?)?)?\s*(?:{_NUM}(?:m(?:in(?:ute)?s?)?)?)?\s*"
    rf"(?:{_NUM}s(?:ec(?:ond)?s?)?)?"
)


def parse_minutes(s: str) -> float:
    """'2' -> 2.0, '2m' -> 2.0, '90s' -> 1.5, '1h30m' -> 90.0."""
    m = _DURATION.fullmatch(str(s).strip().lower().replace(",", "."))
    if not m or not any(m.groups()):
        raise argparse.ArgumentTypeError(f"can't read duration {s!r} (try 1, 2m, 90s, 1h30m)")
    h, mins, secs = (float(g or 0) for g in m.groups())
    return h * 60.0 + mins + secs / 60.0


def parse_size(s: str) -> tuple[int, int]:
    """'140x44' -> (140, 44)."""
    m = re.fullmatch(r"\s*(\d+)\s*[x×*]\s*(\d+)\s*", str(s).lower())
    w, h = (int(m[1]), int(m[2])) if m else (0, 0)
    if not (16 <= w <= 1000 and 8 <= h <= 500):
        raise argparse.ArgumentTypeError(f"bad size {s!r}: use WIDTHxHEIGHT in cells, 16x8 up to 1000x500")
    return w, h


def parse_mood(s: str) -> int:
    """'2' -> 2, 'rave' -> 2: a mood by number or by name."""
    from .app import style_registry

    moods = style_registry().MOODS
    q = str(s).strip().lower()
    try:
        return int(q) % len(moods)
    except ValueError:
        pass
    for m in moods:
        if q in (m.key, m.label.lower()):
            return m.index
    names = ", ".join(m.key for m in moods)
    raise argparse.ArgumentTypeError(f"unknown mood {s!r} (use 0, 1, 2 or {names})")


def pick_style(name, fallback=None) -> str:
    """The style key for --genre, or for `fallback` without the flag; exits on an unknown name."""
    from .app import DEFAULT_STYLE, resolve_style

    if name:
        key = resolve_style(name)
        if key is None:
            sys.exit(f"unknown style {name!r}; try --list")
        return key
    return resolve_style(fallback) or DEFAULT_STYLE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="junglekit",
        description=(
            "JungleKit plays an endless, generated DJ set of atmospheric jungle and drum & bass "
            "in the terminal, with visuals that follow the music. A composer writes each track "
            "and mixes it into the next one; the set never repeats and never stops."
        ),
    )
    p.add_argument("-s", "--scene",
                   help="start on this scene and in its style, unless the style is locked (key or number 1–9, 0, "
                        "see --list)")
    p.add_argument("-g", "--genre", metavar="STYLE",
                   help="style of the set: atmospheric, liquid, jungle, breakcore, phonk or drill (see --list)")
    p.add_argument("--genre-variant", type=parse_mood, metavar="MOOD",
                   help="mood of the set: focus, cruise or rave (or 0, 1, 2)")
    p.add_argument("--bpm", type=float,
                   help="hold this tempo instead of following the set (the engine plays 120..200); "
                        "0 follows the set")
    p.add_argument("--seed", type=int, metavar="N",
                   help="replay set N, the number the app shows for every set: the same tracks in the same "
                        "order (default: a different set on every start; --export-audio uses 42)")
    p.add_argument("--mode", choices=("ascii", "blocks"), help="render mode (ascii or hi-res blocks)")
    p.add_argument("--fps", type=int, help="frames per second (4..60, default 30)")
    p.add_argument("-c", "--companion", help="companion id (gemma, neon, claude, or custom)")
    p.add_argument("--show-companion", action="store_true", help="always show the companion portrait")
    p.add_argument("--no-audio", action="store_true",
                   help="run without sound (the visuals follow a built-in pulse)")
    p.add_argument("--mute", action="store_true", help="start with audio muted")
    p.add_argument("--no-boot", action="store_true", help="skip the startup boot sequence")
    p.add_argument("--screensaver", action="store_true",
                   help="no HUD or chatter, auto-cycle scenes, any key exits")
    p.add_argument("--list", action="store_true", help="list scenes, styles, moods, companions and stems")
    p.add_argument("--init-config", action="store_true",
                   help="write an example ~/.config/junglekit/config.toml")
    p.add_argument("--snapshot", metavar="VIEW", help="render a scene to a PNG instead of running interactively")
    p.add_argument("--out", default="junglekit.png", help="output PNG path for --snapshot")
    p.add_argument("--size", type=parse_size, default=(140, 44),
                   help="snapshot size in cells, e.g. 140x44 or 160x48")
    p.add_argument("--at", type=float, default=12.0, help="snapshot time in seconds (default 12.0)")
    p.add_argument("--variant",
                   help="scene variant for --snapshot (name or number), or the mood for --export-audio")
    p.add_argument("--hud", action="store_true", help="include the HUD overlay in --snapshot")
    p.add_argument("--overlay", choices=("hud", "mixer", "help", "boot"),
                   help="draw a specific UI overlay in --snapshot")
    p.add_argument("--export-audio", metavar="FILE.wav",
                   help="render the set offline to a 48 kHz stereo 16-bit WAV file")
    p.add_argument("--minutes", type=parse_minutes, default=1.0,
                   help="duration for --export-audio (e.g. 1, 2m, 30s; default 1m)")
    p.add_argument("--start", choices=("top", "drop"), default="top",
                   help="where --export-audio begins: at the top of a track (default) or at its first drop")
    p.add_argument("--version", action="version", version=f"JungleKit {__version__}")
    return p


def cmd_list() -> None:
    from .app import style_registry
    from .companion import load_all
    from .scenes import SCENES
    from .ui import STEM_KEYS, STEM_LABELS

    print("SCENES")
    for i, s in enumerate(SCENES, 1):
        dgen = pick_style(None, getattr(s, "default_genre", None))
        sub = getattr(s, "subtitle", "")
        print(f"  {i:>2}. {s.key:<13} {s.title:<26} [{dgen}]  {sub}")
        variants = getattr(s, "variants", ())
        if len(variants) > 1:
            print(f"      {'':<13} variants: {', '.join(variants)}")

    reg = style_registry()
    print("\nSTYLES")
    for key in reg.STYLE_ORDER:
        style = reg.STYLES[key]
        print(f"  {key:<13} {style.title:<13} {style.default_bpm:>3.0f} BPM  {style.subtitle}".rstrip())

    print("\nMOODS")
    for mood in reg.MOODS:
        print(f"  {mood.index:<13} {mood.label:<13} {mood.blurb}".rstrip())

    print("\nCOMPANIONS")
    for cid, d in sorted(load_all().items()):
        print(f"  {cid:<13} {d.get('name', cid)} - {d.get('title', '')}  ({d.get('_path', '')})")

    print("\nSTEMS")
    for key in STEM_KEYS:
        print(f"  {key:<13} {STEM_LABELS.get(key, key.title())}")


def pick_scene_variant(cls, name: str) -> int:
    """Resolve a scene variant by name, unique partial match, or number."""
    variants = list(getattr(cls, "variants", ()))
    if not variants:
        return 0
    names = [str(v).lower() for v in variants]
    q = str(name).strip().lower()
    if q.isdigit():
        val = int(q)
        if val == 0:
            return 0
        if 1 <= val <= len(names):
            return val - 1
    hits = [names.index(q)] if q in names else [i for i, v in enumerate(names) if q and q in v]
    if len(hits) == 1:
        return hits[0]
    known = ", ".join(f"{i}. {v}" for i, v in enumerate(variants, 1))
    sys.exit(f"unknown variant {name!r} for {cls.key}; choose one of: {known}")


def write_png(cv, path: str) -> None:
    """Save a snapshot; exits with the reason when the file cannot be written."""
    from .canvas import save_png

    try:
        save_png(cv, path)
    except ImportError:
        sys.exit("--snapshot needs the Pillow package to write images")
    except OSError as e:
        sys.exit(f"can't write {path}: {e.strerror or e}")
    except ValueError:
        sys.exit(f"can't write {path}: use a file name that ends in .png")
    print(f"wrote {path}")


def cmd_snapshot(args) -> None:
    from .app import App, held_tempo
    from .canvas import Canvas
    from .scenes import get_scene_class
    from .telemetry import Telemetry

    w, h = args.size
    cls = get_scene_class(args.snapshot)
    if cls is None:
        sys.exit(f"unknown scene {args.snapshot!r}; try --list")
    if not math.isfinite(args.at) or args.at < 0:
        sys.exit("--at needs a finite non-negative number of seconds")

    style = pick_style(args.genre, getattr(cls, "default_genre", None))
    mood = args.genre_variant or 0
    hold = held_tempo(args.bpm)
    mode = args.mode or "ascii"

    if args.hud or args.overlay:
        from .config import DEFAULTS

        snap_opts = argparse.Namespace(
            scene=cls.key,
            genre=style,
            genre_variant=mood,
            bpm=hold,
            mode=mode,
            fps=30,
            companion=args.companion,
            show_companion=args.show_companion,
            no_audio=True,
            mute=False,
            no_boot=True,
            screensaver=False,
        )
        cfg = dict(DEFAULTS)
        cfg["audio"] = False
        cfg["boot_sequence"] = False
        app = App(cfg, {}, snap_opts)
        app.cv.resize(w, h)
        if args.variant is not None:
            app.scene.set_variant(pick_scene_variant(cls, args.variant))
        app.scene.on_enter()
        dt = 1.0 / 30.0
        steps = max(1, int(args.at / dt))
        now = 1000.0
        for _ in range(steps):
            now += dt
            app.step(dt, now)
        app.hud_pin = True
        if args.overlay == "mixer":
            app.panel = "mixer"
        elif args.overlay == "help":
            app.panel = "help"
        elif args.overlay == "boot":
            app.panel = "boot"
            app.boot_t0 = now - 3.5
        app.draw(now)
        write_png(app.cv, args.out)
        return

    try:
        sc = cls(None, seed=42)
    except TypeError:
        sc = cls(seed=42)
    if args.variant is not None:
        sc.set_variant(pick_scene_variant(cls, args.variant))
    sc.on_enter()
    sc.ensure_size(w, h)

    cv = Canvas(w, h)
    dt = 1.0 / 30.0
    steps = max(1, int(args.at / dt))
    t = 0.0
    telem = Telemetry.synthetic(0.0, genre=style, bpm=hold, genre_variant=mood)
    for _ in range(steps):
        t += dt
        telem = Telemetry.synthetic(t, genre=style, bpm=hold, genre_variant=mood)
        sc.update(dt, telem)
    sc.render(cv, mode, telem)
    write_png(cv, args.out)


def cmd_export(args) -> None:
    from .app import held_tempo, style_registry
    from .audio.core import SR
    from .audio.engine import render_wav

    secs = args.minutes * 60.0
    if not math.isfinite(secs) or secs <= 0:
        sys.exit("--minutes must be more than 0")
    max_samples = (0xFFFFFFFF - 36) // 4
    if math.ceil(secs * SR) > max_samples:
        lim = int(max_samples / SR / 60)
        sys.exit(f"--minutes {args.minutes:g} exceeds WAV limit ({lim} minutes)")

    style = pick_style(args.genre)
    if args.variant is not None:
        try:
            mood = parse_mood(args.variant)
        except argparse.ArgumentTypeError as e:
            sys.exit(f"--variant: {e}")
    else:
        mood = args.genre_variant or 0

    reg = style_registry()
    what = f"{reg.STYLES[style].title} · {reg.MOODS[mood].label}"

    shown = False

    def prog(frac: float) -> None:
        nonlocal shown
        shown = True
        print(f"\r  rendering {what}… {frac * 100:5.1f}%", end="", file=sys.stderr, flush=True)

    try:
        render_wav(
            args.export_audio,
            genre=style,
            variant=mood,
            minutes=args.minutes,
            bpm=held_tempo(args.bpm),
            seed=42 if args.seed is None else args.seed,
            start="drop" if args.start == "drop" else None,
            progress_cb=prog,
        )
    except OSError as e:
        sys.exit(("\n" if shown else "") + f"can't write {args.export_audio}: {e.strerror or e}")
    print(f"\r  wrote {args.export_audio} ({what}, {args.minutes:g} min)          ", file=sys.stderr)


def main(argv=None) -> None:
    mp.freeze_support()
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            reconf = getattr(stream, "reconfigure", None)
            if reconf is not None:
                try:
                    reconf(encoding="utf-8", errors="replace")
                except Exception:
                    pass
    args = build_parser().parse_args(argv)
    if args.list:
        cmd_list()
        return
    if args.init_config:
        from .config import EXAMPLE_CONFIG, config_path
        p = config_path()
        if os.path.exists(p):
            sys.exit(f"{p} already exists — not overwriting")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(EXAMPLE_CONFIG)
        print(f"wrote {p}")
        return
    if args.snapshot:
        cmd_snapshot(args)
        return
    if args.export_audio:
        cmd_export(args)
        return

    from .app import App
    from .companion import load_all
    from .config import load_config, load_state
    from .scenes import get_scene_class

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("JungleKit needs an interactive terminal (or use --snapshot / --export-audio / --list).")
    if args.genre:
        args.genre = pick_style(args.genre)
    if args.scene and get_scene_class(args.scene) is None:
        sys.exit(f"unknown scene {args.scene!r}; try --list")
    if args.companion and args.companion not in load_all():
        sys.exit(f"unknown companion {args.companion!r}; try --list")

    cfg = load_config()
    app = App(cfg, load_state(), args)
    try:
        app.run()
    except KeyboardInterrupt:
        pass
    if not args.screensaver:
        try:
            print(app.farewell())
        except OSError:
            pass


if __name__ == "__main__":
    main()
