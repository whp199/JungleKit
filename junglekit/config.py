# SPDX-License-Identifier: AGPL-3.0-or-later
"""User configuration (~/.config/junglekit/config.toml) and saved state (state.json).

Both files are hand-editable, so every value is checked on load: a wrong type
falls back to the default and out-of-range numbers are clamped.
"""

import json
import math
import os
import sys
import tomllib

TEMPO_HOLD = (40.0, 400.0)   # Quarter notes per minute. Zero follows the set.

DEFAULTS = {
    "companion": "gemma",           # companion id (file name in companions/)
    "always_show_companion": False, # keep the companion portrait visible even when quiet
    "human_name": "",               # what your companion calls you ("" = companion's default)
    "fps": 30,                      # 4 .. 60
    "render_mode": "ascii",         # "ascii" or "blocks" (hi-res half-block pixels)
    "start_scene": "",              # scene key; "" = resume last scene
    "start_genre": "",              # style key; "" = resume last style (a start_scene brings its own)
    "genre_lock": False,            # keep the current style when switching scenes
    "scene_cycle_minutes": 5.0,     # auto-cycle interval when autocycle is on (0 = never)
    "autocycle": False,
    "chattiness": 2,                # 0 silent .. 3 chatty
    "boot_sequence": True,
    "audio": True,
    "audio_backend": "auto",        # auto, aaudio, winmm, paplay, pw-cat, pacat, aplay, sox, ffplay, mpv
    "hud_seconds": 8.0,             # HUD auto-hides after this many idle seconds
    "brightness": 1.0,              # 0.1 .. 1.0
    "master_volume": 0.82,          # 0.0 .. 1.0
    "bpm": 0.0,                     # 0 = follow the set, or a tempo to hold
}

STATE_VERSION = 2
RENDER_MODES = ("ascii", "blocks")
AUDIO_BACKENDS = ("auto", "aaudio", "winmm", "paplay", "pw-cat", "pacat", "aplay", "sox", "ffplay", "mpv")
GENRE_CHOICES = ("", "liquid", "jungle", "breakcore", "phonk", "atmospheric", "drill")
LAYER_KEYS = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")

CHOICES = {
    "render_mode": RENDER_MODES,
    "audio_backend": AUDIO_BACKENDS,
    "start_genre": GENRE_CHOICES,
}
RANGES = {
    "fps": (4, 60),
    "chattiness": (0, 3),
    "brightness": (0.1, 1.0),
    "master_volume": (0.0, 1.0),
    "bpm": (0.0, TEMPO_HOLD[1]),
}

# Config keys that saved state overrides unless config.toml was edited afterwards
STATE_KEYS = {
    "companion": "companion",
    "always_show_companion": "always_show_companion",
    "render_mode": "mode",
    "autocycle": "autocycle",
    "genre_lock": "genre_lock",
    "master_volume": "master",
    "brightness": "brightness",
}


def config_dir():
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "junglekit")


def config_path():
    return os.path.join(config_dir(), "config.toml")


def state_path():
    return os.path.join(config_dir(), "state.json")


# ---------------------------------------------------------------------- checking values
def _bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int) and v in (0, 1):
        return bool(v)
    s = v.strip().lower()
    if s in ("true", "yes", "on", "1"):
        return True
    if s in ("false", "no", "off", "0"):
        return False
    raise ValueError(v)


def _num(v, lo=0.0, hi=math.inf):
    """A finite number (or numeric string) clamped to lo..hi."""
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise TypeError(v)
    try:
        x = float(v)
    except OverflowError:
        raise ValueError(v) from None
    if not math.isfinite(x):
        raise ValueError(v)
    return min(hi, max(lo, x))


def _int(v, lo=0, hi=math.inf):
    x = _num(v, lo, hi)
    if not x.is_integer():
        raise ValueError(v)
    return int(x)


def _text(v):
    if not isinstance(v, str) or not v:
        raise ValueError(v)
    return v


def _choice(v, choices):
    if v not in choices:
        raise ValueError(v)
    return v


def _scalar(v):
    if not isinstance(v, (str, int, float, bool)):
        raise TypeError(v)
    return v


def _each(d, fn, keys=None):
    if not isinstance(d, dict):
        raise TypeError(d)
    out = {}
    for k, v in d.items():
        if keys is None or k in keys:
            try:
                out[k] = fn(v)
            except (TypeError, ValueError, AttributeError):
                pass
    return out


def clean_value(key, v):
    """`v` as a valid value for config key `key`, or the default."""
    d = DEFAULTS[key]
    try:
        if isinstance(d, bool):
            return _bool(v)
        if key in CHOICES:
            return _choice(v.strip().lower(), CHOICES[key])
        if isinstance(d, str):
            if key == "start_scene" and type(v) is int:
                v = str(v)
            return v.strip() if isinstance(v, str) else d
        if key == "master_volume" and _num(v) > 2:
            v = _num(v) / 100.0
        x = _num(v, *RANGES.get(key, (0.0, math.inf)))
        if key == "bpm" and x:
            x = max(TEMPO_HOLD[0], x)
        return int(round(x)) if isinstance(d, int) else x
    except (TypeError, ValueError, AttributeError):
        return d


def clean_config(cfg):
    """Check every known key of `cfg` in place (missing keys get defaults); return it."""
    cfg.update({k: clean_value(k, cfg.get(k, d)) for k, d in DEFAULTS.items()})
    return cfg


def clean_state(st):
    """Drop malformed fields of a loaded state.json, so the config value is used instead."""
    if not isinstance(st, dict):
        return {}

    def unit(v):
        return _num(v, 0.0, 1.0)

    fields = {
        "volumes": lambda v: _each(v, unit, LAYER_KEYS),
        "variants": lambda v: _each(v, _int),
        "_config_seen": lambda v: _each(v, _scalar, STATE_KEYS),
        "master": unit,
        "brightness": lambda v: _num(v, 0.1, 1.0),
        "muted": _bool,
        "autocycle": _bool,
        "genre_lock": _bool,
        "always_show_companion": _bool,
        "companion": _text,
        "scene": _text,
        "genre": lambda v: _choice(str(v).strip().lower(), GENRE_CHOICES[1:]),
        "genre_variant": _int,
        "mode": lambda v: _choice(v, RENDER_MODES),
    }
    out = dict(st)
    try:
        version = _int(out.get("_v", 0))
    except (TypeError, ValueError):
        version = 0
    if version < 2:
        # From state version 2 on a stem fader is at unity gain at 0.8; faders saved
        # with another law would unbalance the mix, so they start from the style's mix.
        out.pop("volumes", None)
        out.pop("levels", None)
    for k, fn in fields.items():
        if k in out:
            try:
                out[k] = fn(out[k])
            except (TypeError, ValueError, AttributeError):
                del out[k]
    return out


def config_snapshot(cfg):
    """The config values saved state can override, stored with state.json."""
    return {k: cfg[k] for k in STATE_KEYS}


def resolve_state(cfg, state):
    """Saved state normally wins over config.toml, so in-app choices resume.
    If a config.toml key changed since state was saved, config.toml wins."""
    seen = state.get("_config_seen")
    seen = seen if isinstance(seen, dict) else {}
    st = dict(state)
    for ck, sk in STATE_KEYS.items():
        if cfg[ck] != seen.get(ck, DEFAULTS[ck]):
            st.pop(sk, None)
    return st


# ---------------------------------------------------------------------- files
def load_config():
    cfg = dict(DEFAULTS)
    p = config_path()
    if os.path.exists(p):
        try:
            with open(p, "rb") as f:
                user = tomllib.load(f)
            for k, v in user.items():
                if k in DEFAULTS:
                    cfg[k] = v
        except (OSError, ValueError, RecursionError) as e:
            cfg = dict(DEFAULTS)
            cfg["_config_error"] = str(e)
    return clean_config(cfg)


def load_state():
    try:
        with open(state_path(), encoding="utf-8") as f:
            return clean_state(json.load(f))
    except (OSError, ValueError, RecursionError):
        return {}


def save_state(state):
    data = json.dumps({**state, "_v": STATE_VERSION}, indent=1, sort_keys=True)
    try:
        os.makedirs(config_dir(), exist_ok=True)
        tmp = state_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, state_path())
    except OSError:
        pass


EXAMPLE_CONFIG = """\
# JungleKit configuration - every key is optional.
# companion, always_show_companion, render_mode, autocycle, genre_lock,
# master_volume and brightness are also remembered from the last session;
# editing a key here overrides the saved value.
companion = "gemma"           # "gemma", "neon", "claude", or your own companion file
always_show_companion = false # keep the companion portrait visible when quiet (toggle with s)
human_name = ""               # what your companion calls you
fps = 30                      # 4 .. 60
render_mode = "ascii"         # "ascii" or "blocks" (hi-res half-block pixels)
start_scene = ""              # "" = resume last scene, or rave/ark/campfire/snowboard/kart/whiplash/christmas/jetski/pacman/band/canal
                              # (a scene named here brings its own style unless the style is locked)
start_genre = ""              # style: "" = resume last style, or atmospheric/liquid/jungle/breakcore/phonk/drill
                              # (breakcore is Drumfunk, phonk is Halftime, drill is Techstep)
genre_lock = false            # keep the current style when switching scenes (toggle with l)
autocycle = false             # auto-cycle scenes (toggle with a)
scene_cycle_minutes = 5       # 0 = never switch scenes automatically
chattiness = 2                # 0 silent, 1 quiet, 2 normal, 3 chatty
boot_sequence = true
audio = true
audio_backend = "auto"        # auto, aaudio, winmm, paplay, pw-cat, pacat, aplay, sox, ffplay, mpv
master_volume = 0.82
bpm = 0                       # 0 = follow the set, or hold 40 .. 400 BPM (t slider, < > nudge, / releases)
hud_seconds = 8
"""
