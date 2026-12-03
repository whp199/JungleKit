# SPDX-License-Identifier: AGPL-3.0-or-later
"""The JungleKit TUI application: main loop, beat-locked telemetry, input & overlays."""

from __future__ import annotations

import math
import random
import signal
import sys
import time

from . import ui
from .canvas import AnsiEncoder, Canvas
from .companion import Companion, load_all
from .config import clean_config, clean_state, config_snapshot, resolve_state, save_state
from .scenes import SCENES, resolve_scene_index
from .telemetry import GENRE_DEFAULT_BPMS, Telemetry
from .term import Terminal

GENRE_ORDER: tuple[str, ...] = ("liquid", "jungle", "breakcore", "phonk", "atmospheric", "drill")
IDLE_GAP = {1: (480, 900), 2: (200, 420), 3: (90, 180)}
SCENE_LINE_P = {0: 0.0, 1: 0.30, 2: 0.65, 3: 0.95}

_FALLBACK_PATTERNS: dict[str, dict[str, str]] = {
    "liquid": {
        "breaks": "twostep:0 ~ [twostep:2 twostep:3] twostep:4 ~ twostep:5 [twostep:6 ~] twostep:7",
        "bass": "f2 ~ ~ [f2 g2] c2 ~ [eb2 d2] ~",
        "lead": "f4 ~ a4 c5 ~ [g4 f4] e4 ~",
        "pad": "f3 ~ ~ ~ c3 ~ ~ ~",
        "fx": "~ ~ ~ ~ ~ ~ ~ <riser ~>",
    },
    "jungle": {
        "breaks": "amen:0 amen:1 [amen:2 amen:3] amen:4 [amen:5*2] amen:6 <amen:7 amen:3>",
        "bass": "c2 ~ c2 [~ g1] bb1 ~ eb2 c2",
        "lead": "c4 ~ ~ eb4 ~ g4 ~ ~",
        "pad": "c3 ~ ~ ~ bb2 ~ ~ ~",
        "fx": "~ ~ ~ siren ~ ~ ~ ~",
    },
    "breakcore": {
        "breaks": "amen:0*2 [amen:4*4] amen:2 [amen:7/2 amen:5*3] ~ [amen:3*4]",
        "bass": "a1 a2 [bb1 a1] ~ c2 g#1 a1 e2",
        "lead": "a4 [bb4 c5] ~ e5 a5 ~ [bb4 a4] ~",
        "pad": "a2 ~ ~ ~ ~ ~ ~ ~",
        "fx": "~ ~ glitch ~ ~ ~ siren ~",
    },
    "phonk": {
        "breaks": "phonk:0 ~ phonk:2 phonk:3 ~ phonk:4 [phonk:5 phonk:6] phonk:7",
        "bass": "f1 ~ f1 f#1 ~ c2 bb1 f1",
        "lead": "c5 ~ eb5 c5 ~ f5 [f#5 f5] eb5",
        "pad": "f2 ~ ~ ~ ~ ~ ~ ~",
        "fx": "~ ~ ~ ~ ~ ~ riser ~",
    },
    "atmospheric": {
        "breaks": "apache:0 ~ apache:2 [~ apache:3] apache:4 ~ apache:6 [apache:7 ~]",
        "bass": "d2 ~ ~ ~ g2 ~ f2 c2",
        "lead": "a4 ~ d5 ~ e5 ~ a5 ~",
        "pad": "d3 ~ ~ ~ g3 ~ f3 ~",
        "fx": "~ ~ ~ ~ ~ ~ ~ shimmer",
    },
    "drill": {
        "breaks": "think:0 [think:1*3] ~ think:4 [think:5 think:2*2] think:6 [think:7*2]",
        "bass": "a1 [a2 d2] ~ a1 b1 c2 e2 a1",
        "lead": "a4 c5 [e5 g5] ~ d5 b4 a4 ~",
        "pad": "a2 ~ ~ ~ d3 ~ ~ ~",
        "fx": "~ ~ ~ ~ siren ~ ~ ~",
    },
}

_FALLBACK_VOLUMES: dict[str, float] = {
    "breaks": 0.85,
    "kick": 0.82,
    "bass": 0.85,
    "lead": 0.72,
    "pad": 0.65,
    "fx": 0.55,
    "grit": 0.35,
}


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


def parse_osc_target(spec: str | tuple | None) -> tuple[str, int] | None:
    """Parse 'HOST:PORT' string (or tuple) into (host, port)."""
    if not spec:
        return None
    if isinstance(spec, (tuple, list)) and len(spec) == 2:
        return str(spec[0]), int(spec[1])
    s = str(spec).strip()
    if ":" not in s:
        return None
    host, port_s = s.rsplit(":", 1)
    try:
        port = int(port_s)
    except ValueError:
        return None
    if not (1 <= port <= 65535):
        return None
    return host or "127.0.0.1", port


def _extract_preset_data(genre: str, variant: int = 0) -> tuple[float, dict[str, float], dict[str, str]]:
    """Return (default_bpm, stem_volumes, tidal_patterns) for (genre, variant)."""
    g = genre if genre in GENRE_DEFAULT_BPMS else "jungle"
    v_idx = int(variant) % 3
    try:
        from .audio.presets import get_genre
        preset, var = get_genre(g, v_idx)
        bpm = float(preset.default_bpm + var.bpm_offset)
        vols = {k: max(0.0, min(1.0, float(var.volumes.get(k, _FALLBACK_VOLUMES[k])))) for k in ui.STEM_KEYS}
        pats = {k: str(var.patterns.get(k, "~")) for k in ui.TIDAL_LAYERS}
        return bpm, vols, pats
    except Exception:
        pass

    bpm = float(GENRE_DEFAULT_BPMS[g])
    vols = dict(_FALLBACK_VOLUMES)
    pats = dict(_FALLBACK_PATTERNS.get(g, _FALLBACK_PATTERNS["jungle"]))
    return bpm, vols, pats


def _get_genre_variant_label(genre: str, variant: int = 0) -> str:
    try:
        from .audio.presets import get_genre
        _, var = get_genre(genre, variant)
        return str(var.label)
    except Exception:
        return f"v{int(variant) % 3 + 1}"


def _validate_tidal_line(text: str, layer: str) -> str | None:
    """Validate a Tidal mini-notation line locally; return None if OK or error string."""
    s = text.strip()
    if not s or s == "~":
        return None
    try:
        from fractions import Fraction
        from .audio import tidal
        from .audio.presets import compile_layer_pattern
        pat = compile_layer_pattern(layer, s)
        pat.query(tidal.Arc(Fraction(0), Fraction(1)))
        return None
    except Exception as e:
        return str(e)


def _token_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    i, n = 0, len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            i += 1
        spans.append((start, i))
    return spans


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
        self.companion = Companion(self.companions[cid], cfg.get("human_name") or None)

        # Scenes
        self.scene_classes = SCENES
        self.scenes = {}
        self.variants = dict(state.get("variants", {}))
        start_scene = (getattr(opts, "scene", None) or cfg.get("start_scene")
                       or state.get("scene") or (SCENES[0].key if SCENES else "rave"))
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

        # Genre, musical variant, BPM & stem volumes
        self.genre_locked = bool(state.get("genre_lock", cfg.get("genre_lock", False)))
        cli_genre = getattr(opts, "genre", None)
        cfg_genre = cfg.get("start_genre", "")
        scene_default_genre = getattr(SCENES[self.scene_idx], "default_genre", "jungle") if SCENES else "jungle"
        if cli_genre and str(cli_genre).lower() in GENRE_ORDER:
            self.genre = str(cli_genre).lower()
        elif cfg_genre and str(cfg_genre).lower() in GENRE_ORDER:
            self.genre = str(cfg_genre).lower()
        elif self.genre_locked and state.get("genre") in GENRE_ORDER:
            self.genre = state["genre"]
        elif scene_default_genre in GENRE_ORDER:
            self.genre = scene_default_genre
        else:
            self.genre = state.get("genre") if state.get("genre") in GENRE_ORDER else "jungle"

        self.genre_variants: dict[str, int] = dict(state.get("genre_variants", {}))
        cli_gvar = getattr(opts, "genre_variant", None)
        if cli_gvar is not None:
            self.genre_variant = int(cli_gvar) % 3
        elif self.genre in self.genre_variants:
            self.genre_variant = int(self.genre_variants[self.genre]) % 3
        else:
            self.genre_variant = int(state.get("genre_variant", 0)) % 3
        self.genre_variants[self.genre] = self.genre_variant

        preset_bpm, preset_vols, preset_pats = _extract_preset_data(self.genre, self.genre_variant)
        cli_bpm = getattr(opts, "bpm", None)
        cfg_bpm = float(cfg.get("bpm", 0.0) or 0.0)
        if cli_bpm is not None and float(cli_bpm) > 0:
            self.bpm = max(60.0, min(260.0, float(cli_bpm)))
        elif cfg_bpm >= 60.0:
            self.bpm = max(60.0, min(260.0, cfg_bpm))
        else:
            self.bpm = preset_bpm

        self.volumes: dict[str, float] = dict(preset_vols)
        saved_vols = state.get("volumes") or state.get("levels")
        if isinstance(saved_vols, dict):
            for k in ui.STEM_KEYS:
                if k in saved_vols and isinstance(saved_vols[k], (int, float)):
                    self.volumes[k] = max(0.0, min(1.0, float(saved_vols[k])))

        self.master = max(0.0, min(1.0, float(state.get("master", cfg.get("master_volume", 0.82)))))
        self._cli_mute = bool(getattr(opts, "mute", False))
        self._mute_toggled = False
        self.muted = bool(self._cli_mute or state.get("muted", False))

        # OSC bridge
        self.osc_out = getattr(opts, "osc_out", None) or cfg.get("osc_out") or None
        osc_in_raw = getattr(opts, "osc_in", None)
        if osc_in_raw is None:
            osc_in_raw = cfg.get("osc_in") or None
        self.osc_in = int(osc_in_raw) if osc_in_raw else None
        self.osc_active = bool(self.osc_out or self.osc_in)

        # Live Tidal Pattern Editor buffers
        self.tidal_layer_idx = 0
        self.tidal_applied: dict[str, str] = dict(preset_pats)
        self.tidal_buffers: dict[str, str] = dict(preset_pats)
        self.tidal_cursor = len(self.tidal_buffers.get(ui.TIDAL_LAYERS[0], ""))
        self.tidal_scroll = 0
        self.tidal_error = ""

        # Audio engine client
        self.audio_enabled = bool(cfg.get("audio", True)) and not bool(getattr(opts, "no_audio", False))
        self.audio = None
        if self.audio_enabled:
            self._init_audio_client()

        # Framebuffer, encoder, terminal & runtime state
        self.cv = Canvas(80, 24)
        self.enc = AnsiEncoder()
        self.term = None
        self.running = True
        self.panel: str | None = None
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
        self.next_idle = self.started + self._idle_gap()
        self.cycle_at = self.started + self._cycle_secs()
        self.fill_flash_until = 0.0
        self._fill_boost_until = 0.0
        self.telem = Telemetry.synthetic(0.0, genre=self.genre, bpm=self.bpm, genre_variant=self.genre_variant)

    def _init_audio_client(self):
        try:
            from .audio.engine import AudioClient
        except Exception:
            self.audio = None
            return
        osc_out_arg = parse_osc_target(self.osc_out) if self.osc_out else None
        kwargs = dict(
            genre=self.genre,
            variant=self.genre_variant,
            bpm=self.bpm,
            volumes=dict(self.volumes),
            master=self.master,
            muted=self.muted,
            osc_out=osc_out_arg,
            osc_in=self.osc_in,
        )
        backend = self.cfg.get("audio_backend")
        if backend and backend != "auto":
            try:
                self.audio = AudioClient(**kwargs, backend=backend)
                return
            except TypeError:
                pass
        self.audio = AudioClient(**kwargs)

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
            target_genre = getattr(sc, "default_genre", None)
            if target_genre in GENRE_ORDER and target_genre != self.genre:
                gvar = int(self.genre_variants.get(target_genre, 0)) % 3
                self.set_genre(target_genre, variant=gvar, announce=False, now=now)
        self.cycle_at = now + self._cycle_secs()
        p = SCENE_LINE_P.get(int(self.cfg.get("chattiness", 2)), 0.6) * (1.0 if by_user else 0.5)
        if not self.screensaver and random.random() < p:
            self.say(f"scene.{sc.key}", now=now)

    # ------------------------------------------------------------------ audio / genre / tidal
    def set_genre(self, genre: str, variant: int = 0, announce: bool = True, now: float | None = None):
        if genre not in GENRE_ORDER:
            return
        self.genre = genre
        self.genre_variant = int(variant) % 3
        self.genre_variants[self.genre] = self.genre_variant
        preset_bpm, preset_vols, preset_pats = _extract_preset_data(self.genre, self.genre_variant)
        self.bpm = preset_bpm
        self.volumes = dict(preset_vols)
        self.tidal_applied = dict(preset_pats)
        self.tidal_buffers = dict(preset_pats)
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        self.tidal_cursor = len(self.tidal_buffers.get(cur, ""))
        self.tidal_scroll = 0
        self.tidal_error = ""
        if self.audio is not None:
            self.audio.set_genre(self.genre, self.genre_variant)
            self.audio.set_bpm(self.bpm)
            for k, v in self.volumes.items():
                self.audio.set_layer_volume(k, v)
        if announce and not self.screensaver and random.random() < 0.45:
            self.say(f"genre.{self.genre}", now=now)

    def cycle_genre(self, step: int = 1, now: float | None = None):
        i = GENRE_ORDER.index(self.genre) if self.genre in GENRE_ORDER else 0
        nxt = GENRE_ORDER[(i + step) % len(GENRE_ORDER)]
        self.set_genre(nxt, variant=0, now=now)

    def cycle_genre_variant(self, step: int = 1, now: float | None = None):
        self.set_genre(self.genre, variant=(self.genre_variant + step) % 3, announce=False, now=now)

    def nudge_bpm(self, delta: float):
        self.bpm = max(60.0, min(260.0, round(self.bpm + delta, 1)))
        if self.audio is not None:
            self.audio.set_bpm(self.bpm)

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
        _, preset_vols, _ = _extract_preset_data(self.genre, self.genre_variant)
        self.volumes = dict(preset_vols)
        if self.audio is not None:
            for k, v in self.volumes.items():
                self.audio.set_layer_volume(k, v)

    def trigger_fill(self, kind: str = "fill", now: float | None = None):
        now = time.time() if now is None else now
        self.fill_flash_until = now + 1.0
        self._fill_boost_until = now + 1.25
        if self.audio is not None:
            self.audio.trigger_fill(kind)
        if not self.screensaver and random.random() < 0.35:
            self.say("fill", happy=True, now=now)

    def get_display_pattern(self) -> str:
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        return self.tidal_applied.get("breaks") or self.tidal_applied.get(cur) or ""

    @property
    def tidal_dirty(self) -> bool:
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        return self.tidal_buffers.get(cur, "") != self.tidal_applied.get(cur, "")

    def _sync_patterns_from_audio(self):
        if self.audio is None:
            return
        active = getattr(self.audio, "active_patterns", None)
        if isinstance(active, dict) and active:
            for lyr in ui.TIDAL_LAYERS:
                if lyr in active and isinstance(active[lyr], str):
                    self.tidal_applied[lyr] = active[lyr]

    def _open_tidal_editor(self, now: float | None = None):
        self._sync_patterns_from_audio()
        self.tidal_buffers = dict(self.tidal_applied)
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        self.tidal_cursor = len(self.tidal_buffers.get(cur, ""))
        self.tidal_scroll = 0
        self.tidal_error = ""
        self.panel = "tidal"
        if not self.screensaver and random.random() < 0.35:
            self.say("editor", now=now)

    def _select_tidal_layer(self, idx: int):
        self.tidal_layer_idx = idx % len(ui.TIDAL_LAYERS)
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx]
        self.tidal_cursor = len(self.tidal_buffers.get(cur, ""))
        self.tidal_scroll = 0
        self.tidal_error = ""

    @property
    def genre_variant_label(self) -> str:
        return _get_genre_variant_label(self.genre, self.genre_variant)

    def _apply_tidal_layer(self):
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        text = self.tidal_buffers.get(cur, "").strip()
        err = _validate_tidal_line(text, cur)
        if err:
            self.tidal_error = err
            return False
        if self.audio is not None:
            aerr = self.audio.set_pattern(cur, text)
            if aerr:
                self.tidal_error = str(aerr)
                return False
        self.tidal_error = ""
        self.tidal_applied[cur] = text
        self.tidal_buffers[cur] = text
        self.tidal_cursor = min(self.tidal_cursor, len(text))
        return True

    def _reset_tidal_layer(self, reset_all: bool = False):
        _, _, preset_pats = _extract_preset_data(self.genre, self.genre_variant)
        if reset_all:
            self.tidal_applied = dict(preset_pats)
            self.tidal_buffers = dict(preset_pats)
            if self.audio is not None:
                self.audio.reset_patterns()
        else:
            cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
            default_pat = preset_pats.get(cur, "~")
            self.tidal_applied[cur] = default_pat
            self.tidal_buffers[cur] = default_pat
            if self.audio is not None:
                self.audio.set_pattern(cur, default_pat)
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        self.tidal_cursor = len(self.tidal_buffers.get(cur, ""))
        self.tidal_scroll = 0
        self.tidal_error = ""

    # ------------------------------------------------------------------ speech
    def say(self, category: str, happy: bool | None = None, now: float | None = None, **kw):
        if self.screensaver:
            return None
        text = self.companion.line(category, **kw)
        if not text and "." in category:
            text = self.companion.line("talk", **kw)
        if text:
            if happy is None:
                happy = category in ("greeting", "fill", "drop", "quit")
            t_now = time.time() if now is None else now
            self.speech = ui.Speech(text, t_now, self.companion.cps, happy=happy)
        return text

    def _idle_gap(self) -> float:
        gap = IDLE_GAP.get(int(self.cfg.get("chattiness", 2)))
        return random.uniform(*gap) if gap else 1e12

    # ------------------------------------------------------------------ input
    def on_key(self, k: str, now: float):
        if self.screensaver:
            self.running = False
            return
        if self.panel == "boot":
            self.panel = None
            if not self.boot_greeted:
                self.boot_greeted = True
                self.say("greeting", now=now)
            self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))
            return
        if self.panel == "help":
            self.panel = None
            return
        if self.panel == "mixer":
            self._key_mixer(k)
            return
        if self.panel == "tidal":
            self._key_tidal(k)
            return

        self.hud_until = now + float(self.cfg.get("hud_seconds", 8.0))
        n = len(SCENES)

        if k in ("q", "esc", "ctrl-c", "ctrl-d"):
            self.running = False
        elif k in ("right", "pgdn"):
            self.goto(self._target() + 1, now=now)
        elif k in ("left", "pgup"):
            self.goto(self._target() - 1, now=now)
        elif len(k) == 1 and k in "1234567":
            i = int(k)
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
            self.nudge_bpm(-2.0)
        elif k in (">", "."):
            self.nudge_bpm(2.0)
        elif k in ("space", "f"):
            self.trigger_fill("drop" if k == "space" else "fill", now=now)
        elif k == "t":
            self._open_tidal_editor(now=now)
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
            self.companion = Companion(self.companions[ids[i]], self.cfg.get("human_name") or None)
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
                setv(self._mixer_mem.get(key, 0.75))
        elif k == "M":
            self.toggle_mute()
        elif k in ("R", "r"):
            self.reset_mixer_to_genre()
        elif k in ("esc", "m", "q", "ctrl-c"):
            self.panel = None
            self._save()

    def _key_tidal(self, k: str):
        cur = ui.TIDAL_LAYERS[self.tidal_layer_idx % len(ui.TIDAL_LAYERS)]
        buf = self.tidal_buffers.get(cur, "")
        pos = max(0, min(len(buf), self.tidal_cursor))

        if k in ("esc", "ctrl-c"):
            self.panel = None
            self.tidal_error = ""
            return
        if k in ("tab", "down"):
            self._select_tidal_layer(self.tidal_layer_idx + 1)
            return
        if k in ("shift-tab", "up"):
            self._select_tidal_layer(self.tidal_layer_idx - 1)
            return
        if k == "enter":
            self._apply_tidal_layer()
            return
        if k == "ctrl-r":
            self._reset_tidal_layer(reset_all=False)
            return
        if k == "ctrl-x":
            self._reset_tidal_layer(reset_all=True)
            return
        if k == "left":
            self.tidal_cursor = max(0, pos - 1)
            return
        if k == "right":
            self.tidal_cursor = min(len(buf), pos + 1)
            return
        if k in ("home", "ctrl-a"):
            self.tidal_cursor = 0
            return
        if k in ("end", "ctrl-e"):
            self.tidal_cursor = len(buf)
            return
        if k == "ctrl-u":
            self.tidal_buffers[cur] = ""
            self.tidal_cursor = 0
            self.tidal_scroll = 0
            self.tidal_error = ""
            return
        if k == "backspace":
            if pos > 0:
                self.tidal_buffers[cur] = buf[:pos - 1] + buf[pos:]
                self.tidal_cursor = pos - 1
                self.tidal_error = ""
            return
        if k == "delete":
            if pos < len(buf):
                self.tidal_buffers[cur] = buf[:pos] + buf[pos + 1:]
                self.tidal_error = ""
            return
        if k == "space":
            ch = " "
        elif len(k) == 1 and ord(k) >= 32 and ord(k) != 127:
            ch = k
        else:
            return

        if len(buf) < 240:
            self.tidal_buffers[cur] = buf[:pos] + ch + buf[pos:]
            self.tidal_cursor = pos + 1
            self.tidal_error = ""

    # ------------------------------------------------------------------ frame
    def _update_telemetry(self, now: float):
        live = None
        if self.audio is not None and self.audio_enabled and not self.muted:
            try:
                live = self.audio.poll_telemetry()
            except Exception:
                live = None
            perr = getattr(self.audio, "pattern_error", None)
            if perr and not self.tidal_error:
                self.tidal_error = str(perr)

        if live is not None:
            self.telem = live
            if getattr(live, "bpm", 0) > 0:
                self.bpm = float(live.bpm)
            return

        # Graceful synthetic reactive telemetry fallback (--no-audio, muted, or warming up)
        syn = Telemetry.synthetic(self.sim_time, genre=self.genre, bpm=self.bpm, genre_variant=self.genre_variant)
        # Reflect live edited breaks pattern in synthetic ticker too
        custom_pat = self.tidal_applied.get("breaks", "")
        if custom_pat:
            syn.pattern_text = custom_pat
            spans = _token_spans(custom_pat)
            if spans:
                syn.active_spans = (spans[int(syn.cycle_phase * len(spans)) % len(spans)],)
        # Apply live fill / drop boost pulse if user pressed space/f
        if now < self._fill_boost_until:
            rem = max(0.0, min(1.0, (self._fill_boost_until - now) / 1.25))
            syn.snare_env = min(1.0, max(syn.snare_env, 0.55 + 0.45 * math.sin(now * 42.0) ** 2))
            syn.break_env = min(1.0, max(syn.break_env, 0.85))
            syn.energy = min(1.0, max(syn.energy, 0.78 + 0.22 * rem))
            syn.chaos = min(1.0, syn.chaos + 0.35 * rem)
            syn.is_drop = True
            syn.is_breakdown = False
        self.telem = syn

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
        if self.hud_pin or self.panel in ("mixer", "tidal", "help"):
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

        if self.panel == "boot":
            cv.scale(0.42)
            ui.draw_boot(cv, self, now)

        a = self.hud_alpha(now)
        bottom_off = 1
        if self.panel != "boot" and cv.w >= 32 and cv.h >= 10:
            if a > 0.02:
                ui.draw_hud(cv, self, a, now=now)
                bottom_off = ui.hud_bottom_rows(cv, self, a)

        if self.panel not in ("mixer", "tidal", "help") and cv.w >= 32 and cv.h >= 10:
            ui.draw_speech(cv, self, now, bottom_offset=bottom_off)

        if self.panel == "mixer" and cv.w >= 32 and cv.h >= 10:
            ui.draw_mixer(cv, self)
        elif self.panel == "tidal" and cv.w >= 32 and cv.h >= 10:
            ui.draw_tidal_editor(cv, self, now)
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
            genre_variants=dict(self.genre_variants),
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

    def run(self, term=None):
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
            for sig in (signal.SIGTERM, signal.SIGHUP):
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

    def _loop(self):
        term = self.term
        frame_dt = 1.0 / self.fps
        next_frame = time.perf_counter()
        last = time.time()
        while self.running:
            keys = term.read_keys(max(0.0, next_frame - time.perf_counter()))
            now = time.time()
            for k in keys:
                self.on_key(k, now)
                if not self.running:
                    break
            if not self.running:
                break
            pc = time.perf_counter()
            if pc < next_frame:
                continue
            next_frame = next_frame + frame_dt if pc - next_frame < frame_dt else pc + frame_dt
            dt = max(0.0, min(max(0.1, 1.5 * frame_dt), now - last))
            last = now
            self.step(dt, now)
            gain = self.draw(now)
            out = self.enc.encode(self.cv, gain)
            if out:
                term.write(out)

    def farewell(self) -> str:
        line = self.companion.line("quit")
        r, g, b = (int(v * 255) for v in self.companion.accent)
        mins = (time.time() - self.started) / 60.0
        s = f"\x1b[38;2;{r};{g};{b}m{self.companion.name}\x1b[0m: {line}" if line else ""
        s += f"\n\x1b[2m  set {human_duration(mins) if mins >= 1 else 'under a minute'} · {self.genre} @ {self.bpm:.0f} BPM\x1b[0m"
        return s
