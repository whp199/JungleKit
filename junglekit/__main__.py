# SPDX-License-Identifier: AGPL-3.0-or-later
"""Command line entry point: python3 -m junglekit (or ./bin/junglekit)."""

from __future__ import annotations

import argparse
import math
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


def parse_osc_out(s: str) -> str:
    """Validate HOST:PORT string for --osc-out."""
    raw = str(s).strip()
    if ":" not in raw:
        raise argparse.ArgumentTypeError(f"bad --osc-out {s!r}: expected HOST:PORT (e.g. 127.0.0.1:57120)")
    host, port_s = raw.rsplit(":", 1)
    try:
        port = int(port_s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad port in --osc-out {s!r}") from None
    if not (1 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"port out of range in --osc-out {s!r} (1..65535)")
    return f"{host or '127.0.0.1'}:{port}"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="junglekit",
        description=(
            "JungleKit — procedural ASCII/half-block terminal visuals & TidalCycles-inspired "
            "Liquid D&B, Jungle, Breakcore & Phonk audio engine."
        ),
    )
    p.add_argument("-s", "--scene", help="start on this scene (key or number 1–7, see --list)")
    p.add_argument("-g", "--genre", help="audio genre (liquid, jungle, breakcore, phonk, atmospheric, drill)")
    p.add_argument("--genre-variant", type=int, help="genre musical variant (0, 1, or 2)")
    p.add_argument("--bpm", type=float, help="override starting BPM (60..240)")
    p.add_argument("--mode", choices=("ascii", "blocks"), help="render mode (ascii or hi-res blocks)")
    p.add_argument("--fps", type=int, help="frames per second (4..60, default 30)")
    p.add_argument("-c", "--companion", help="companion id (gemma, neon, claude, or custom)")
    p.add_argument("--show-companion", action="store_true", help="always show the companion portrait")
    p.add_argument("--no-audio", action="store_true", help="disable audio engine (use synthetic reactive telemetry)")
    p.add_argument("--mute", action="store_true", help="start with audio muted")
    p.add_argument("--no-boot", action="store_true", help="skip the startup boot sequence")
    p.add_argument("--screensaver", action="store_true",
                   help="no HUD or chatter, auto-cycle scenes, any key exits")
    p.add_argument("--osc-out", type=parse_osc_out, metavar="HOST:PORT",
                   help="send Tidal events as SuperDirt OSC /dirt/play to HOST:PORT")
    p.add_argument("--osc-in", type=int, metavar="PORT",
                   help="listen for incoming SuperDirt OSC /dirt/play events on UDP PORT")
    p.add_argument("--list", action="store_true", help="list scenes, genres, companions and stem layers")
    p.add_argument("--init-config", action="store_true",
                   help="write an example ~/.config/junglekit/config.toml")
    p.add_argument("--snapshot", metavar="VIEW", help="render a scene to a PNG instead of running interactively")
    p.add_argument("--out", default="junglekit.png", help="output PNG path for --snapshot")
    p.add_argument("--size", type=parse_size, default=(140, 44),
                   help="snapshot size in cells, e.g. 140x44 or 160x48")
    p.add_argument("--at", type=float, default=12.0, help="snapshot time in seconds (default 12.0)")
    p.add_argument("--variant", help="variant for --snapshot (scene variant name/number) or --export-audio (0..2)")
    p.add_argument("--hud", action="store_true", help="include the HUD overlay in --snapshot")
    p.add_argument("--overlay", choices=("hud", "mixer", "tidal", "help", "boot"),
                   help="draw a specific UI overlay in --snapshot")
    p.add_argument("--export-audio", metavar="FILE.wav",
                   help="render procedural breakbeat audio offline to a stereo 16-bit WAV file")
    p.add_argument("--minutes", type=parse_minutes, default=1.0,
                   help="duration for --export-audio (e.g. 1, 2m, 30s; default 1m)")
    p.add_argument("--version", action="version", version=f"JungleKit {__version__}")
    return p


def cmd_list() -> None:
    from .companion import load_all
    from .scenes import SCENES
    from .telemetry import GENRE_DEFAULT_BPMS
    from .ui import STEM_KEYS, STEM_LABELS

    print("SCENES")
    for i, s in enumerate(SCENES, 1):
        dgen = getattr(s, "default_genre", "jungle")
        sub = getattr(s, "subtitle", "")
        print(f"  {i:>2}. {s.key:<13} {s.title:<26} [{dgen}]  {sub}")
        variants = getattr(s, "variants", ())
        if len(variants) > 1:
            print(f"      {'':<13} variants: {', '.join(variants)}")

    print("\nGENRES")
    genres_reg = None
    try:
        from .audio.presets import GENRES
        genres_reg = GENRES
    except Exception:
        pass

    if isinstance(genres_reg, dict):
        items = list(genres_reg.items())
    elif isinstance(genres_reg, (list, tuple)):
        items = [
            ((g.get("key") if isinstance(g, dict) else getattr(g, "key", "")), g)
            for g in genres_reg
        ]
    else:
        items = [(k, {"title": k.title(), "default_bpm": bpm, "subtitle": ""})
                 for k, bpm in GENRE_DEFAULT_BPMS.items()]

    for key, spec in items:
        if isinstance(spec, dict):
            title = spec.get("title", key.title())
            bpm = spec.get("default_bpm", GENRE_DEFAULT_BPMS.get(key, 170))
            sub = spec.get("subtitle", "")
            vlabels = spec.get("variant_labels", ())
            nvar = len(spec.get("variants", ())) or 3
        else:
            title = getattr(spec, "title", key.title())
            bpm = getattr(spec, "default_bpm", GENRE_DEFAULT_BPMS.get(key, 170))
            sub = getattr(spec, "subtitle", "")
            vlabels = getattr(spec, "variant_labels", ())
            nvar = len(getattr(spec, "variants", ())) or 3
        print(f"  {key:<13} {title:<18} {bpm:>5.0f} BPM  {sub}")
        if vlabels:
            vstr = ", ".join(f"{i}:{lbl}" for i, lbl in enumerate(vlabels))
            print(f"                variants: {vstr}")
        elif nvar:
            print(f"                variants: 0..{nvar - 1}")

    print("\nCOMPANIONS")
    for cid, d in sorted(load_all().items()):
        print(f"  {cid:<13} {d.get('name', cid)} - {d.get('title', '')}  ({d.get('_path', '')})")

    print("\nSTEM LAYERS")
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


def cmd_snapshot(args) -> None:
    from .canvas import Canvas, save_png
    from .scenes import get_scene_class
    from .telemetry import GENRE_DEFAULT_BPMS, Telemetry

    w, h = args.size
    cls = get_scene_class(args.snapshot)
    if cls is None:
        sys.exit(f"unknown scene {args.snapshot!r}; try --list")
    if not math.isfinite(args.at) or args.at < 0:
        sys.exit("--at needs a finite non-negative number of seconds")

    genre = (args.genre or getattr(cls, "default_genre", "jungle")).lower()
    if genre not in GENRE_DEFAULT_BPMS:
        sys.exit(f"unknown genre {args.genre!r}; try --list")
    gvar = int(args.genre_variant or 0) % 3
    bpm = float(args.bpm) if args.bpm and args.bpm > 0 else GENRE_DEFAULT_BPMS[genre]
    mode = args.mode or "ascii"

    if args.hud or args.overlay:
        from .app import App
        from .config import DEFAULTS

        snap_opts = argparse.Namespace(
            scene=cls.key,
            genre=genre,
            genre_variant=gvar,
            bpm=bpm,
            mode=mode,
            fps=30,
            companion=args.companion,
            show_companion=args.show_companion,
            no_audio=True,
            mute=False,
            no_boot=True,
            screensaver=False,
            osc_out=None,
            osc_in=None,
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
        elif args.overlay == "tidal":
            app._open_tidal_editor()
        elif args.overlay == "help":
            app.panel = "help"
        elif args.overlay == "boot":
            app.panel = "boot"
            app.boot_t0 = now - 3.5
        app.draw(now)
        save_png(app.cv, args.out)
        print(f"wrote {args.out}")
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
    telem = Telemetry.synthetic(0.0, genre=genre, bpm=bpm, genre_variant=gvar)
    for _ in range(steps):
        t += dt
        telem = Telemetry.synthetic(t, genre=genre, bpm=bpm, genre_variant=gvar)
        sc.update(dt, telem)
    sc.render(cv, mode, telem)
    save_png(cv, args.out)
    print(f"wrote {args.out}")


def cmd_export(args) -> None:
    from .audio.dsp import SR
    from .audio.engine import render_wav
    from .telemetry import GENRE_DEFAULT_BPMS

    secs = args.minutes * 60.0
    if not math.isfinite(secs) or secs <= 0:
        sys.exit("--minutes must be more than 0")
    max_samples = (0xFFFFFFFF - 36) // 4
    if math.ceil(secs * SR) > max_samples:
        lim = int(max_samples / SR / 60)
        sys.exit(f"--minutes {args.minutes:g} exceeds WAV limit ({lim} minutes)")

    genre = (args.genre or "jungle").lower()
    if genre not in GENRE_DEFAULT_BPMS:
        sys.exit(f"unknown genre {args.genre!r}; try --list")

    if args.variant is not None:
        try:
            variant = int(args.variant) % 3
        except ValueError:
            sys.exit(f"for --export-audio, --variant must be 0, 1, or 2 (got {args.variant!r})")
    elif args.genre_variant is not None:
        variant = int(args.genre_variant) % 3
    else:
        variant = 0

    bpm = float(args.bpm) if args.bpm and args.bpm > 0 else None

    def prog(frac: float) -> None:
        print(f"\r  rendering {genre} (v{variant})… {frac * 100:5.1f}%", end="", file=sys.stderr, flush=True)

    render_wav(
        args.export_audio,
        genre=genre,
        variant=variant,
        minutes=args.minutes,
        bpm=bpm,
        progress_cb=prog,
    )
    print(f"\r  wrote {args.export_audio} ({genre} v{variant}, {args.minutes:g} min)          ", file=sys.stderr)


def main(argv=None) -> None:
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
    from .config import load_config, load_state

    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("JungleKit needs an interactive terminal (or use --snapshot / --export-audio / --list).")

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
