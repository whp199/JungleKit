# SPDX-License-Identifier: AGPL-3.0-or-later
"""The JungleKit TUI application: main loop, beat-locked telemetry, input & overlays."""

from __future__ import annotations

import functools
import math
import os
import random
import signal
import sys
import time
import traceback
from types import SimpleNamespace

from . import ui
from .canvas import AnsiEncoder, Canvas
from .companion import Companion, load_all
from .config import TEMPO_HOLD, clean_config, clean_state, clean_value, config_snapshot, resolve_state, save_state
from .scenes import SCENES, get_scene_class, resolve_scene_index
from .telemetry import GENRE_DEFAULT_BPMS, Telemetry
from .term import Terminal

DEFAULT_STYLE = "atmospheric"
MOOD_COUNT = 3
IDLE_GAP = {1: (480, 900), 2: (200, 420), 3: (90, 180)}
SCENE_LINE_P = {0: 0.0, 1: 0.30, 2: 0.65, 3: 0.95}
FLASH_SECS = 1.0    # how long the HUD shows the tag of a fill, drop, next-track or tempo key
LIVE_GRACE = 0.5    # seconds the last live telemetry stands in for frames that get no new block
HIDDEN_DT = 0.25    # seconds between two looks at the music while nobody sees the screen
# What the engine says is playing; the built-in pulse leaves these alone while it bridges a gap
NOW_PLAYING_FIELDS = (
    "track_title", "track_index", "section", "section_bar", "section_bars", "key_name", "mix_title",
    "mix_in", "chord_root_midi", "chord_quality", "is_drop", "is_breakdown", "pattern_text",
)


def _units(n: int, unit: str) -> str:
    return f"{n} {unit}" + ("" if n == 1 else "s")


def human_duration(minutes: float) -> str:
    secs = max(1, round(minutes * 60))
    if secs < 60:
        return _units(secs, "second")
    h, m = divmod(int(minutes + 0.5), 60)
    if not h:
        return _units(m, "minute")
    return _units(h, "hour") + (f" {_units(m, 'minute')}" if m else "")


@functools.cache
def style_registry():
    """The engine's styles and moods, or a plain stand-in when the audio package cannot be imported."""
    try:
        from .audio import styles
        return styles
    except Exception:
        return SimpleNamespace(
            STYLE_ORDER=tuple(GENRE_DEFAULT_BPMS),
            STYLES={k: SimpleNamespace(key=k, title=k.title(), subtitle="", default_bpm=bpm, volumes={})
                    for k, bpm in GENRE_DEFAULT_BPMS.items()},
            MOODS=tuple(SimpleNamespace(index=i, key=f"mood{i + 1}", label=f"Mood {i + 1}", blurb="")
                        for i in range(MOOD_COUNT)),
            ALIASES={},
            TEMPO_HOLD=TEMPO_HOLD,
        )


def resolve_style(name) -> str | None:
    """The style key for a key, a title or an older name; None when there is no such style."""
    reg = style_registry()
    key = str(name or "").strip().lower()
    key = reg.ALIASES.get(key, key)
    return key if key in reg.STYLES else None


def style_volumes(key: str) -> dict[str, float]:
    """The stem mix a style starts from (a fader is at unity gain at 0.8)."""
    vols = style_registry().STYLES[key].volumes
    return {k: max(0.0, min(1.0, float(vols.get(k, 0.8)))) for k in ui.STEM_KEYS}


def held_tempo(bpm) -> float | None:
    """`bpm` as a tempo inside the range the engine holds one in; None when it means "follow the set"."""
    bpm = clean_value("bpm", bpm)
    lo, hi = style_registry().TEMPO_HOLD
    return min(hi, max(lo, bpm)) if bpm else None


def _audio_log(msg: str) -> None:
    """A line in audio.log, the file the audio process writes its faults to, about one it cannot write
    itself: the audio engine that would write it did not load."""
    try:
        if sys.platform == "win32":
            base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        else:
            base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
        d = os.path.join(base, "junglekit")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "audio.log"), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg.rstrip()}\n")
    except OSError:
        pass


class App:
    def __init__(self, cfg, state, opts):
        self.cfg = cfg = clean_config(dict(cfg) if cfg else {})
        self.state = state = resolve_state(cfg, clean_state(state or {}))
        self.opts = opts
        self.screensaver = bool(getattr(opts, "screensaver", False))

        # Companion
        self.companions = load_all()
        cid = getattr(opts, "companion", None) or state.get("companion") or cfg.get("companion", "gemma")
        if cid not in self.companions:
            cid = "gemma" if "gemma" in self.companions else next(iter(self.companions))
        self.hosted = bool(os.environ.get("JUNGLEKIT_HOSTED"))   # an app with buttons of its own shows the terminal
        self.companion = Companion(self.companions[cid], cfg.get("human_name") or None, keys=not self.hosted)

        # Scenes: the one asked for (command line, then config.toml), else the last session's
        self.scene_classes = SCENES
        self.scenes = {}
        self.variants = dict(state.get("variants", {}))
        asked_scene = next((s for s in (getattr(opts, "scene", None), cfg.get("start_scene"))
                            if s and get_scene_class(s) is not None), None)
        start_scene = asked_scene or state.get("scene") or (SCENES[0].key if SCENES else "rave")
        self.scene_idx = resolve_scene_index(start_scene, default=0)

        # Render mode, brightness, FPS, companion pin
        self.mode = getattr(opts, "mode", None) or state.get("mode") or cfg.get("render_mode", "ascii")
        if self.mode not in ("ascii", "blocks"):
            self.mode = "ascii"
        self.brightness = float(state.get("brightness", cfg.get("brightness", 1.0)))
        self.brightness = max(0.1, min(1.0, self.brightness))
        self.autocycle = True if self.screensaver else bool(state.get("autocycle", cfg.get("autocycle", False)))
        self._cli_show_companion = bool(getattr(opts, "show_companion", False))
        self._show_companion_toggled = False
        self.always_show_companion = (
            False if self.screensaver else bool(
                self._cli_show_companion
                or state.get("always_show_companion", cfg.get("always_show_companion", False))
            )
        )
        raw_fps = getattr(opts, "fps", None)
        if raw_fps is None:
            raw_fps = cfg.get("fps", 30)
        self.fps = max(4, min(60, int(raw_fps)))

        # Style, mood, tempo & stem volumes. A style asked for (command line, then config.toml) wins; a scene
        # asked for brings its own style, unless the style is locked and there is one to keep; otherwise the
        # set comes back in the style it was left in, and a first start plays the default style.
        self.genre_locked = bool(state.get("genre_lock", cfg.get("genre_lock", False)))
        saved_style = resolve_style(state.get("genre"))
        scene_style = None
        if asked_scene and SCENES and not (self.genre_locked and saved_style):
            scene_style = resolve_style(getattr(SCENES[self.scene_idx], "default_genre", None))
        self.genre = (resolve_style(getattr(opts, "genre", None))
                      or resolve_style(cfg.get("start_genre"))
                      or scene_style
                      or saved_style
                      or DEFAULT_STYLE)
        cli_mood = getattr(opts, "genre_variant", None)
        self.genre_variant = int(state.get("genre_variant", 0) if cli_mood is None else cli_mood) % MOOD_COUNT

        # A held tempo (None = the set follows the tempo of each track); it lasts for this session at most
        cli_bpm = getattr(opts, "bpm", None)
        self.tempo_hold = held_tempo(cfg.get("bpm") if cli_bpm is None else cli_bpm)

        self.volumes: dict[str, float] = style_volumes(self.genre)
        self.volumes.update(state.get("volumes", {}))

        self.master = max(0.0, min(1.0, float(state.get("master", cfg.get("master_volume", 0.82)))))
        self._cli_mute = bool(getattr(opts, "mute", False))
        self._mute_toggled = False
        self.muted = bool(self._cli_mute or state.get("muted", False))

        # The set number is the composer's seed: the same number, style, mood and held tempo give the same set.
        # The app's own numbers are short, to be read off the screen and typed back in with --seed.
        seed = getattr(opts, "seed", None)
        self.set_number = int(seed) if seed is not None else random.randint(1, 999_999)
        self._set_start = (self.genre, self.genre_variant, self.tempo_hold)

        # Audio engine client
        self.audio_enabled = bool(cfg.get("audio", True)) and not bool(getattr(opts, "no_audio", False))
        self.audio = None
        self._audio_fault: str | None = None
        if self.audio_enabled:
            self._init_audio_client()

        # Framebuffer, encoder, terminal & runtime state
        self.cv = Canvas(80, 24)
        self.enc = AnsiEncoder()
        self.term = None
        self.running = True
        self.panel: str | None = None
        self.tempo_entry = ""
        self._tempo_parent = None
        self.mixer_sel = 1
        self._mixer_mem: dict[str, float] = {}
        self.speech: ui.Speech | None = None
        self.hud_until = 0.0
        self.hud_pin: bool | None = None     # None=auto, True=pinned, False=hidden
        self.trans = None
        self.trans_gain = 1.0
        self.boot_t0 = 0.0
        self.boot_greeted = False
        self.started = time.time()
        self.sim_time = 0.0
        self.hidden = False                  # that app is out of sight: nothing is drawn
        self._title = ""                     # what it was last told is playing
        self.next_idle = self.started + self._idle_gap()
        self.cycle_at = self.started + self._cycle_secs()
        self.flash_tag = ""
        self.flash_until = 0.0
        self._fill_boost_until = 0.0
        self._live: Telemetry | None = None  # the last telemetry the engine sent
        self._live_at = -math.inf
        self.telem = Telemetry.synthetic(0.0, genre=self.genre, bpm=self.tempo_hold,
                                         genre_variant=self.genre_variant)
        self.bpm = float(self.telem.bpm)     # the tempo that is playing
        self._chord = (self.telem.chord_root_midi, self.telem.chord_quality)
        self.chord_at = -math.inf            # when the chord last changed

    def _init_audio_client(self):
        try:
            from .audio.engine import AudioClient
        except Exception:
            # A broken install or a missing library: the reason goes to audio.log with the other faults of
            # the audio, and the word fits the boot screen's row (47 characters).
            _audio_log("the audio engine failed to load:\n" + traceback.format_exc())
            self._audio_fault = "the audio engine failed to load (see audio.log)"
            return
        self.audio = AudioClient(
            genre=self.genre,
            variant=self.genre_variant,
            bpm=self.tempo_hold,
            volumes=dict(self.volumes),
            master=self.master,
            muted=self.muted,
            backend=self.cfg.get("audio_backend") or "auto",
            seed=self.set_number,
        )

    @property
    def audio_error(self) -> str | None:
        """Why there is no sound although audio is on, or None."""
        if self.audio is None:
            return self._audio_fault
        if self.audio.error is None and self.audio.status == "stopped":
            return "the audio process stopped"      # it went away without a last word
        return self.audio.error

    # ------------------------------------------------------------------ scenes
    @property
    def scene(self):
        sc = self.scenes.get(self.scene_idx)
        if sc is None:
            cls = SCENES[self.scene_idx]
            try:
                sc = cls(self, seed=random.randrange(1 << 30))
            except TypeError:
                sc = cls(seed=random.randrange(1 << 30))
            v = self.variants.get(cls.key)
            if v is not None:
                sc.set_variant(int(v))
            self.scenes[self.scene_idx] = sc
        return sc

    def _cycle_secs(self) -> float:
        m = float(self.cfg.get("scene_cycle_minutes", 5.0))
        return m * 60.0 if m > 0 else math.inf

    def _target(self) -> int:
        tr = self.trans
        return tr["to"] if tr and tr["phase"] == "out" else self.scene_idx

    def goto(self, idx: int, by_user: bool = True, now: float | None = None):
        if not SCENES:
            return
        idx %= len(SCENES)
        tr = self.trans
        now = time.time() if now is None else now
        if tr and tr["phase"] == "out":
            if idx == self.scene_idx:
                self.trans = {"phase": "in", "t0": now - self.trans_gain * 0.35, "to": idx, "user": by_user}
            else:
                tr["to"], tr["user"] = idx, tr["user"] or by_user
        elif idx != self.scene_idx:
            self.trans = {"phase": "out", "t0": now - (1.0 - self.trans_gain) * 0.25, "to": idx, "user": by_user}

    def _switch_now(self, idx: int, by_user: bool, now: float | None = None):
        now = time.time() if now is None else now
        self.scene.on_exit()
        self.scene_idx = idx
        sc = self.scene
        sc.on_enter()
        if not self.genre_locked:
            target = resolve_style(getattr(sc, "default_genre", None))
            if target and target != self.genre:
                self.set_genre(target, announce=False, now=now)
        self.cycle_at = now + self._cycle_secs()
        p = SCENE_LINE_P.get(int(self.cfg.get("chattiness", 2)), 0.6) * (1.0 if by_user else 0.5)
        if not self.screensaver and random.random() < p:
            self.say(f"scene.{sc.key}", now=now)

    # ------------------------------------------------------------------ style, mood, tempo & mixer
    @property
    def style_title(self) -> str:
        return style_registry().STYLES[self.genre].title

    @property
    def mood_label(self) -> str:
        return style_registry().MOODS[self.genre_variant].label

    def set_genre(self, genre: str, variant: int | None = None, announce: bool = True,
                  now: float | None = None):
        """Steer the set to a style (and to a mood; `variant` None keeps the current one).

        The music does not restart: the composer brings in a track in the new style within a
        few bars. The stem faders stay where they are, and so does a held tempo (only `/` lets
        go of it), so a tempo given on the command line outlasts every change of scene."""
        key = resolve_style(genre)
        if key is None:
            return
        self.genre = key
        if variant is not None:
            self.genre_variant = int(variant) % MOOD_COUNT
        if self.audio is not None:
            self.audio.set_genre(self.genre, self.genre_variant)
        if announce and not self.screensaver and random.random() < 0.45:
            self.say(f"genre.{self.genre}", now=now)

    def cycle_genre(self, step: int = 1, now: float | None = None):
        order = style_registry().STYLE_ORDER
        i = order.index(self.genre) if self.genre in order else 0
        self.set_genre(order[(i + step) % len(order)], now=now)

    def cycle_genre_variant(self, step: int = 1, now: float | None = None):
        self.set_genre(self.genre, variant=self.genre_variant + step, announce=False, now=now)

    def _hold_tempo(self, bpm: float | None):
        self.tempo_hold = held_tempo(bpm)
        if self.audio is not None:
            self.audio.set_bpm(self.tempo_hold)

    def nudge_bpm(self, delta: float, now: float | None = None):
        """Hold a tempo `delta` BPM away from the one that is playing.

        The engine walks to a held tempo over a few bars; further nudges move the held tempo,
        so that quick presses add up."""
        base = round(self.bpm) if self.tempo_hold is None else self.tempo_hold
        self._hold_tempo(base + delta)
        self._flash(f"HOLD {self.tempo_hold:g} BPM", time.time() if now is None else now)

    def release_tempo(self) -> bool:
        """Let the set follow the tempo of its tracks again; False when no tempo was held."""
        if self.tempo_hold is None:
            return False
        self._hold_tempo(None)
        return True

    def set_master(self, val: float):
        self.master = max(0.0, min(1.0, round(float(val), 3)))
        if self.audio is not None:
            self.audio.set_master(self.master)

    def set_stem_volume(self, layer: str, val: float):
        v = max(0.0, min(1.0, round(float(val), 3)))
        self.volumes[layer] = v
        if self.audio is not None:
            self.audio.set_layer_volume(layer, v)

    def toggle_mute(self):
        self.muted = not self.muted
        self._mute_toggled = True
        if self.audio is not None:
            self.audio.set_muted(self.muted)

    def reset_mixer_to_genre(self):
        self.volumes = style_volumes(self.genre)
        if self.audio is not None:
            for k, v in self.volumes.items():
                self.audio.set_layer_volume(k, v)

    def _flash(self, tag: str, now: float):
        self.flash_tag = tag
        self.flash_until = now + FLASH_SECS

    def trigger_fill(self, kind: str = "fill", now: float | None = None):
        now = time.time() if now is None else now
        self._flash("DROP!" if kind == "drop" else "FILL!", now)
        self._fill_boost_until = now + 1.25
        if self.audio is not None:
            self.audio.trigger_fill(kind)
        if not self.screensaver and random.random() < 0.35:
            self.say("fill", happy=True, now=now)

    def next_track(self, now: float | None = None):
        """Ask the composer to mix the next track in now."""
        now = time.time() if now is None else now
        self._flash("NEXT TRACK", now)
        if self.audio is not None:
            self.audio.send_event("next")
        if not self.screensaver and random.random() < 0.35:
            self.say("next", now=now)

    # ------------------------------------------------------------------ speech
    def say(self, category: str, happy: bool | None = None, now: float | None = None, **kw):
        if self.screensaver:
            return None
        text = self.companion.line(category, **kw)
        if not text and "." in category:
            text = self.companion.line("talk", **kw)
        if text:
            if happy is None:
                happy = category == "greeting"
            t_now = time.time() if now is None else now
            self.speech = ui.Speech(text, t_now, self.companion.cps, happy=happy)
        return text

    def _idle_gap(self) -> float:
        gap = IDLE_GAP.get(int(self.cfg.get("chattiness", 2)))
        return random.uniform(*gap) if gap else 1e12

    # ------------------------------------------------------------------ the app around the terminal (android/)
    def _host_key(self, what: str):
        """hide / show: is the screen in sight; hush / unhush: fade the sound out before the app stops
        all of JungleKit's processes to pause, and in again after it; peek: show the HUD for a while."""
        if what in ("hide", "show"):
            self.hidden = what == "hide"
            self.enc.invalidate()
        elif what == "peek":
            self.hud_until = time.time() + float(self.cfg.get("hud_seconds", 8.0))
        elif self.audio is not None:
            self.audio.set_muted(what == "hush" or self.muted)

    def _tell_title(self):
        """The window title says what is playing; the app shows it on the lock screen."""
        name = str(getattr(self._live, "track_title", "") or "")
        title = f"{name} — {self.style_title} · {self.mood_label}" if name else ""
        if title and title != self._title:
            self._title = title
            self.term.write(f"\x1b]2;{title}\x07")

    # ------------------------------------------------------------------ input
    def on_key(self, k: str, now: float):
        if k.startswith("app-"):
            self._host_key(k[4:])
            return
        if self.screensaver:
            self.running = False
            return
        if self.panel == "boot":
            self.panel = None
            if not self.boot_greeted:
                self.boot_greeted = True
                self.say("greeting", now=now)
            self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))
            if not self.hosted:             # a button says what it does: it also does it
                return
        if self.panel == "help":
            self.panel = None
            return
        if self.panel == "tempo":
            self._key_tempo(k)
            return
        if k == "t":
            self._tempo_parent, self.panel = self.panel, "tempo"
            self.tempo_entry = ""
            if hasattr(self.term, "slider_mouse"):
                self.term.slider_mouse(True)
            return
        if self.panel == "mixer":
            self._key_mixer(k)
            return

        self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))
        n = len(SCENES)

        if k in ("q", "esc", "ctrl-c", "ctrl-d"):
            self.running = False
        elif k in ("right", "pgdn"):
            self.goto(self._target() + 1, now=now)
        elif k in ("left", "pgup"):
            self.goto(self._target() - 1, now=now)
        elif len(k) == 1 and k in "1234567890":
            i = 10 if k == "0" else int(k)
            if i <= n:
                self.goto(i - 1, now=now)
        elif k in ("v", "V"):
            sc = self.scene
            sc.next_variant(1 if k == "v" else -1)
            self.variants[sc.key] = sc.variant
        elif k == "g":
            self.cycle_genre(1, now=now)
        elif k == "G":
            self.cycle_genre(-1, now=now)
        elif k == "b":
            self.cycle_genre_variant(1, now=now)
        elif k == "B":
            self.cycle_genre_variant(-1, now=now)
        elif k in ("<", ","):
            self.nudge_bpm(-2.0, now=now)
        elif k in (">", "."):
            self.nudge_bpm(2.0, now=now)
        elif k == "/":
            if self.release_tempo():
                self._flash("TEMPO RELEASED", now)
        elif k in ("space", "f"):
            self.trigger_fill("drop" if k == "space" else "fill", now=now)
        elif k == "n":
            self.next_track(now=now)
        elif k == "m":
            self.panel = "mixer"
            if random.random() < 0.35:
                self.say("mixer", now=now)
        elif k == "r":
            self.mode = "blocks" if self.mode == "ascii" else "ascii"
        elif k == "[":
            self.brightness = max(0.1, round(self.brightness - 0.1, 2))
        elif k == "]":
            self.brightness = min(1.0, round(self.brightness + 0.1, 2))
        elif k in ("-", "_"):
            self.set_master(self.master - 0.05)
        elif k in ("+", "="):
            self.set_master(self.master + 0.05)
        elif k == "M":
            self.toggle_mute()
        elif k == "l":
            self.genre_locked = not self.genre_locked
        elif k == "a":
            self.autocycle = not self.autocycle
            self.cycle_at = now + self._cycle_secs()
        elif k == "c":
            self.say("talk", now=now)
        elif k == "C":
            ids = sorted(self.companions)
            i = (ids.index(self.companion.id) + 1) % len(ids) if self.companion.id in ids else 0
            self.companion = Companion(self.companions[ids[i]], self.cfg.get("human_name") or None,
                                       keys=not self.hosted)
            self.say("greeting", now=now)
        elif k == "s":
            self.always_show_companion = not self.always_show_companion
            self._show_companion_toggled = True
        elif k in ("i", "tab"):
            self.hud_pin = {None: True, True: False, False: None}[self.hud_pin]
        elif k in ("?", "f1"):
            self.panel = "help"
        elif k == "ctrl-l":
            self.enc.invalidate()

    def _key_tempo(self, k: str):
        lo, hi = TEMPO_HOLD
        if k in ("esc", "t", "q", "enter", "ctrl-c"):
            if k == "enter" and self.tempo_entry:
                if not lo <= float(self.tempo_entry) <= hi:
                    return
                self._hold_tempo(float(self.tempo_entry))
            if hasattr(self.term, "slider_mouse"):
                self.term.slider_mouse(False)
            self.panel, self.tempo_entry = self._tempo_parent, ""
        elif k == "backspace":
            self.tempo_entry = self.tempo_entry[:-1]
        elif k == "." and self.tempo_entry and "." not in self.tempo_entry:
            self.tempo_entry += "."
        elif len(k) == 1 and k in "0123456789":
            if len(self.tempo_entry.split(".")[-1]) < 3:
                self.tempo_entry += k
        elif k == "/":
            self.tempo_entry = ""
            self.release_tempo()
        elif k.startswith("mouse:"):
            _, col, row = k.split(":")
            x, y, width = ui.tempo_rail(self.cv)
            if int(row) == y and x <= int(col) < x + width:
                self.tempo_entry = ""
                self._hold_tempo(round(lo + (hi - lo) * (int(col) - x) / (width - 1)))
        else:
            delta = {"left": -1, "right": 1, "down": -1, "up": 1, "-": -1, "+": 1,
                     "pgdn": -10, "pgup": 10, "<": -.1, ">": .1}.get(k)
            if delta is not None:
                base = float(self.tempo_entry) if self.tempo_entry else self.tempo_hold or round(self.bpm)
                self.tempo_entry = ""
                self._hold_tempo(round(min(hi, max(lo, base + delta)), 3))

    def _key_mixer(self, k: str):
        rows = ["master"] + list(ui.STEM_KEYS)
        sel = self.mixer_sel % len(rows)
        key = rows[sel]
        level = self.master if key == "master" else self.volumes.get(key, 0.8)

        def setv(v: float):
            if key == "master":
                self.set_master(v)
            else:
                self.set_stem_volume(key, v)

        if k in ("up", "k"):
            self.mixer_sel = (sel - 1) % len(rows)
        elif k in ("down", "j", "tab"):
            self.mixer_sel = (sel + 1) % len(rows)
        elif k in ("left", "h", "-"):
            setv(level - 0.05)
        elif k in ("right", "l", "+", "="):
            setv(level + 0.05)
        elif k == "pgdn":
            setv(level - 0.20)
        elif k == "pgup":
            setv(level + 0.20)
        elif k == "0":
            if level > 0.0:
                self._mixer_mem[key] = level
                setv(0.0)
            else:
                setv(self._mixer_mem.get(key, 0.8))
        elif k == "M":
            self.toggle_mute()
        elif k in ("R", "r"):
            self.reset_mixer_to_genre()
        elif k in ("esc", "m", "q", "ctrl-c"):
            self.panel = None
            self._save()

    # ------------------------------------------------------------------ frame
    def _update_telemetry(self, now: float):
        live = None
        if self.audio is not None:
            # The engine meters the set before the listener's volume, so this is real while muted too.
            try:
                live = self.audio.poll_telemetry()
            except Exception:
                live = None

        if live is not None:
            self._live, self._live_at = live, now
            telem = live
        elif now - self._live_at < LIVE_GRACE:
            return
        else:
            telem = self._synthetic_telemetry(now)

        self.telem = telem
        if 0 < telem.bpm < math.inf:
            self.bpm = float(telem.bpm)
        chord = (telem.chord_root_midi, telem.chord_quality)
        if chord != self._chord:
            self._chord = chord
            self.chord_at = now

    def _synthetic_telemetry(self, now: float) -> Telemetry:
        """A built-in pulse for the visuals while no live telemetry arrives.

        Without sound the pulse sketches a set of its own. While the engine runs it only bridges
        a gap: it keeps the tempo and leaves what is playing to the engine's last word."""
        # an audio process that is there still holds the set while it waits for a player: its last word stands
        engine_on = self.audio is not None and (not self.audio_error or getattr(self.audio, "proc", None) is not None)
        last = self._live if engine_on else None
        syn = Telemetry.synthetic(self.sim_time, genre=self.genre,
                                  bpm=self.tempo_hold if last is None else self.bpm,
                                  genre_variant=self.genre_variant)
        if last is not None:
            for name in NOW_PLAYING_FIELDS:
                setattr(syn, name, getattr(last, name))
        elif engine_on:
            # Nothing plays yet: the pulse names no track and marks no drop
            syn.track_title = syn.mix_title = ""
            syn.pattern_text = "building the first track"
            syn.is_drop = syn.is_breakdown = False
        # Apply live fill / drop boost pulse if user pressed space/f
        if now < self._fill_boost_until:
            rem = max(0.0, min(1.0, (self._fill_boost_until - now) / 1.25))
            syn.snare_env = min(1.0, max(syn.snare_env, 0.55 + 0.45 * math.sin(now * 42.0) ** 2))
            syn.break_env = min(1.0, max(syn.break_env, 0.85))
            syn.energy = min(1.0, max(syn.energy, 0.78 + 0.22 * rem))
            syn.chaos = min(1.0, syn.chaos + 0.35 * rem)
            syn.is_drop = True
            syn.is_breakdown = False
        return syn

    def step(self, dt: float, now: float):
        dt = max(0.0, float(dt))
        self.sim_time += dt

        if self.term is not None:
            w, h = self.term.size()
            if (w, h) != (self.cv.w, self.cv.h):
                self.cv.resize(w, h)
                self.enc.invalidate()

        # Scene fade transition
        if self.trans:
            tr = self.trans
            el = now - tr["t0"]
            if tr["phase"] == "out":
                self.trans_gain = max(0.0, 1.0 - el / 0.25)
                if el >= 0.25:
                    self._switch_now(tr["to"], tr["user"], now=now)
                    tr["phase"] = "in"
                    tr["t0"] = now
                    tr["wait"] = 1
            elif tr.get("wait"):
                tr["wait"] -= 1
                tr["t0"] = now
                self.trans_gain = 0.0
            else:
                self.trans_gain = min(1.0, el / 0.35)
                if el >= 0.35:
                    self.trans = None
                    self.trans_gain = 1.0

        # Boot sequence progression
        if self.panel == "boot":
            done_t = 0.30 + len(ui.boot_lines(self)) * 0.28
            el = now - self.boot_t0
            if el > done_t and not self.boot_greeted:
                self.boot_greeted = True
                self.say("greeting", now=now)
            if self.boot_greeted and self.speech and now > self.speech.t0 + self.speech.type_time + 2.5:
                self.panel = None
                self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))

        # Auto-cycle scenes
        if (self.autocycle and self.panel is None and self.trans is None and now >= self.cycle_at):
            self.goto(self.scene_idx + 1, by_user=False, now=now)
            self.cycle_at = now + self._cycle_secs()

        # Idle chatter
        if now >= self.next_idle:
            self.next_idle = now + self._idle_gap()
            if self.panel is None and self.speech is None:
                self.say("idle", now=now)

        if self.speech and self.speech.done(now):
            self.speech = None

        # Telemetry + scene update
        self._update_telemetry(now)
        if not SCENES:
            return
        sc = self.scene
        sc.ensure_size(self.cv.w, self.cv.h)
        n = max(1, math.ceil(dt / 0.1 - 1e-9)) if dt > 0 else 1
        step_dt = dt / n
        for _ in range(n):
            sc.update(step_dt, self.telem)
        # Forward any emitted scene events to the audio engine
        events = sc.drain_events()
        if events and self.audio is not None and self.audio_enabled:
            for item in events:
                if isinstance(item, tuple) and len(item) == 2:
                    ev_name, ev_kw = item
                    self.audio.send_event(ev_name, **(ev_kw if isinstance(ev_kw, dict) else {}))

    def hud_alpha(self, now: float) -> float:
        if self.screensaver or self.hud_pin is False:
            return 0.0
        if self.hud_pin or self.panel in ("mixer", "help", "tempo"):
            return 1.0
        return max(0.0, min(1.0, (self.hud_until - now) / 0.8))

    def draw(self, now: float) -> float:
        cv = self.cv
        if cv.w < 16 or cv.h < 8:
            cv.clear()
            msg = "JungleKit"
            cv.text(max(0, (cv.w - len(msg)) // 2), cv.h // 2, msg[:cv.w], ui.DIM)
            return 1.0

        if SCENES:
            sc = self.scene
            sc.ensure_size(cv.w, cv.h)
            sc.render(cv, self.mode, self.telem)
        else:
            cv.clear()

        if self.panel == "boot" and cv.w >= 32 and cv.h >= 10:
            cv.scale(0.42)
            ui.draw_boot(cv, self, now)

        a = self.hud_alpha(now)
        bottom_off = 1
        if self.panel != "boot" and cv.w >= 32 and cv.h >= 10:
            if a > 0.02:
                ui.draw_hud(cv, self, a, now=now)
                bottom_off = ui.hud_bottom_rows(cv, self, a)
        if self.hosted and (a > 0.02 or self.panel == "boot"):
            bottom_off = max(bottom_off, round(cv.h * 0.2))     # the app's buttons are up then

        if self.panel not in ("mixer", "help", "tempo") and cv.w >= 32 and cv.h >= 10:
            ui.draw_speech(cv, self, now, bottom_offset=bottom_off)

        if self.panel == "tempo" and cv.w >= 32 and cv.h >= 10:
            ui.draw_tempo(cv, self)
        elif self.panel == "mixer" and cv.w >= 32 and cv.h >= 10:
            ui.draw_mixer(cv, self)
        elif self.panel == "help" and cv.w >= 32 and cv.h >= 10:
            ui.draw_help(cv, self)

        return self.brightness * self.trans_gain

    # ------------------------------------------------------------------ run & shutdown
    def _save(self):
        save_state(dict(
            volumes=dict(self.volumes),
            master=self.master,
            muted=(self.muted if (self._mute_toggled or not self._cli_mute)
                   else bool(self.state.get("muted", False))),
            companion=self.companion.id,
            scene=SCENES[self.scene_idx].key if SCENES else "rave",
            genre=self.genre,
            genre_variant=self.genre_variant,
            genre_lock=self.genre_locked,
            mode=self.mode,
            always_show_companion=(
                self.always_show_companion
                if (self._show_companion_toggled or not self._cli_show_companion)
                else bool(self.state.get("always_show_companion", self.cfg.get("always_show_companion", False)))
            ),
            brightness=self.brightness,
            autocycle=(self.autocycle if not self.screensaver
                       else self.state.get("autocycle", self.cfg.get("autocycle", False))),
            variants=self.variants,
            _config_seen=config_snapshot(self.cfg),
        ))

    # A dead audio process is started again after these pauses, one after the other; a minute of
    # sound since the last start makes the next pause the first again.
    AUDIO_RESTART_SECS = (2.0, 5.0, 15.0, 60.0)
    AUDIO_SETTLED_SECS = 60.0

    def run(self, term=None):
        self._audio_restarts = 0            # starts of a dead audio process since there was sound for a minute
        self._audio_due: float | None = None        # when the next one is due
        self._audio_restarted: float | None = None  # when the last one was made, until it has sound
        self._audio_back: float | None = None       # since when it has had sound
        if self.audio is not None and self.audio_enabled:
            self.audio.start()
        own_term = term is None
        term = term or Terminal()
        try:
            if own_term:
                term.start()
            self.term = term
            now = time.time()
            if (self.cfg.get("boot_sequence", True) and not self.screensaver
                    and not getattr(self.opts, "no_boot", False)):
                self.panel = "boot"
                self.boot_t0 = now
            elif not self.screensaver:
                self.say("greeting")
                self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))
            if SCENES:
                self.scene.on_enter()
            self._loop()
        finally:
            self._shutdown(term if own_term else None)
        return self

    def _shutdown(self, term):
        old = {}
        if term is not None:
            for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
                if sig is None:
                    continue
                try:
                    old[sig] = signal.signal(sig, signal.SIG_IGN)
                except (ValueError, OSError):
                    pass
        err = None
        for fn in (self._save, term and term.stop, self.audio and self.audio.stop):
            try:
                if fn:
                    fn()
            except Exception as e:
                err = err or e
        for sig, h in old.items():
            signal.signal(sig, h if h is not None else signal.SIG_DFL)
        if err is not None and sys.exception() is None:
            raise err

    def _keep_audio(self, now: float):
        """Start the audio process again when it is gone while audio is on: it was killed, ran the
        system out of memory, or ended after giving up on the players. The pauses between starts
        grow, so that a process that is killed again at once, as an out-of-memory victim would be,
        costs the machine little. The set starts again from its opening under the same number, and
        the HUD says so once the sound is back; until then the word about the fault stays up."""
        audio = self.audio
        if audio is None or not self.audio_enabled or not getattr(audio, "enabled", True):
            return
        sounding = self.audio_error is None and now - self._live_at < 1.0
        if self._audio_restarted is not None and sounding and self._live_at >= self._audio_restarted:
            self._audio_restarted = None
            self._flash("AUDIO RESTARTED", now)
            self.flash_until = now + 4.0             # a word about the sound stays up longer than a key's tag
            self.hud_until = max(self.hud_until, now + float(self.cfg.get("hud_seconds", 8.0)))
        if getattr(audio, "proc", None) is not None or self.audio_error is None:
            # a process is there: it plays, starts, or deals with a fault of its own
            if not sounding:
                self._audio_back = None
            elif self._audio_back is None:
                self._audio_back = now
            elif now - self._audio_back >= self.AUDIO_SETTLED_SECS:
                self._audio_restarts = 0
            return
        self._audio_back = None
        if self._audio_due is None:
            steps = self.AUDIO_RESTART_SECS
            self._audio_due = now + steps[min(self._audio_restarts, len(steps) - 1)]
        elif now >= self._audio_due:
            self._audio_due = None
            self._audio_restarts += 1
            self._audio_restarted = now
            self._live = None                       # the new process begins the set anew: the old track is over
            audio.start()

    def _loop(self):
        term = self.term
        frame_dt = 1.0 / self.fps
        next_frame = time.perf_counter()
        last = time.time()
        while self.running:
            hidden = self.hidden
            keys = term.read_keys(max(0.0, next_frame - time.perf_counter()))
            now = time.time()
            for k in keys:
                self.on_key(k, now)
                if not self.running:
                    break
            if not self.running:
                break
            pc = time.perf_counter()
            if hidden and not self.hidden:
                next_frame = pc                     # in sight again: draw at once
            if pc < next_frame:
                continue
            if self.hidden:
                next_frame, last = pc + HIDDEN_DT, now
                self._update_telemetry(now)
                self._keep_audio(now)
                self._tell_title()
                continue
            next_frame = next_frame + frame_dt if pc - next_frame < frame_dt else pc + frame_dt
            dt = max(0.0, min(max(0.1, 1.5 * frame_dt), now - last))
            last = now
            self.step(dt, now)
            self._keep_audio(now)
            if self.hosted:
                self._tell_title()
            gain = self.draw(now)
            out = self.enc.encode(self.cv, gain)
            if out:
                term.write(out)

    def replay_command(self) -> str:
        """The command line that plays this session's set again from its first track.

        The composer starts from the set number and the style, mood and held tempo the set began with. A
        plain start comes back in the style and mood the session ended in, so the command names them."""
        genre, mood, hold = self._set_start
        cmd = f"junglekit --seed {self.set_number} -g {genre} --genre-variant {style_registry().MOODS[mood].key}"
        if hold:
            # the shortest digits that give the held tempo back exactly: the set comes back at the very same tempo
            return cmd + f" --bpm {repr(float(hold)).removesuffix('.0')}"
        # A set that followed its tracks' tempo: config.toml's tempo would be held otherwise
        return cmd + (" --bpm 0" if held_tempo(self.cfg.get("bpm")) else "")

    def farewell(self) -> str:
        line = self.companion.line("quit")
        r, g, b = (int(v * 255) for v in self.companion.accent)
        mins = (time.time() - self.started) / 60.0
        took = human_duration(mins) if mins >= 1 else "under a minute"
        s = f"\x1b[38;2;{r};{g};{b}m{self.companion.name}\x1b[0m: {line}" if line else ""
        # Without sound there was no set to name or to play again
        head = f"set {self.set_number} · {took}" if self.audio is not None else f"set {took}"
        s += f"\n\x1b[2m  {head} · {self.style_title} · {self.mood_label} · {self.bpm:.0f} BPM\x1b[0m"
        if self.audio is not None:
            s += f"\n\x1b[2m  {self.replay_command()} plays it again\x1b[0m"
        return s
