# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translucent HUD, now-playing line, stem mixer, help, boot & companion UI."""

from __future__ import annotations

import math
import time

from .util import mix, scale, wrap_text
from .config import TEMPO_HOLD

TEXT = (0.88, 0.92, 0.97)
DIM = (0.50, 0.56, 0.65)
FAINT = (0.28, 0.32, 0.39)
OK = (0.35, 1.0, 0.62)
WARN = (1.0, 0.80, 0.32)
ERR = (1.0, 0.38, 0.42)
NEON_HI = (1.0, 1.0, 1.0)
PARTIAL = " ▏▎▍▌▋▊▉█"

STEM_KEYS: tuple[str, ...] = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
STEM_LABELS: dict[str, str] = {
    "breaks": "Breaks",
    "kick": "Kick",
    "bass": "Bass / Sub",
    "lead": "Keys / Lead",
    "pad": "Pads",
    "fx": "Atmos / FX",
    "grit": "Tops / Perc",
}
LAYER_TAGS: tuple[tuple[str, str], ...] = (
    ("BRK", "breaks"), ("BAS", "bass"), ("KEY", "lead"), ("PAD", "pad"), ("FX", "fx"),
)
NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
SEP = "  ·  "
CHORD_FLASH = 0.45      # seconds a new chord stays lit in the now-playing line


def _a(c, alpha):
    return tuple(v * alpha for v in c)


def _fit(s: str, n: int) -> str:
    """Cut `s` to at most `n` cells, marking truncation with an ellipsis."""
    if n <= 0:
        return ""
    return s if len(s) <= n else (s[:n - 1] + "…" if n > 1 else s[:1])


def _shade(cv, x, y, w, h, factor=0.18, tint=None, tint_amt=0.0):
    """Darken and optionally tint a canvas rectangle across Canvas.shade variants."""
    try:
        cv.shade(x, y, w, h, factor, tint=tint, tint_amt=tint_amt)
    except TypeError:
        if tint is not None and tint_amt > 0:
            scaled_tint = tuple(v * tint_amt for v in tint)
            cv.shade(x, y, w, h, factor=factor, tint=scaled_tint)
        else:
            cv.shade(x, y, w, h, factor=factor)


def _draw_box(cv, x, y, w, h, fg, style="round", title=None, title_fg=None):
    try:
        cv.box(x, y, w, h, fg, style=style, title=title or "", title_fg=title_fg)
    except TypeError:
        cv.box(x, y, w, h, fg, style=style, title=title or "")


def _draw_portrait_compat(cv, portrait, x, y, face, now, bg):
    """Render a companion portrait via companion.draw_portrait or canvas.draw_portrait."""
    try:
        from .companion import draw_portrait as comp_draw_portrait
        comp_draw_portrait(cv, portrait, x, y, face, now, bg)
        return
    except (ImportError, AttributeError):
        pass
    if hasattr(cv, "draw_portrait"):
        px = portrait.pixels(face, now) if hasattr(portrait, "pixels") else portrait
        try:
            cv.draw_portrait(x, y, px, bg=bg)
        except TypeError:
            cv.draw_portrait(x, y, px)


def panel(cv, x, y, w, h, accent, title=None, alpha=1.0, shade=0.18):
    """Translucent rounded panel: darken what's underneath, then draw a rounded frame."""
    _shade(cv, x, y, w, h, shade, tint=accent, tint_amt=0.04 * alpha)
    cv.fill(x, y, w, h, " ")
    _draw_box(cv, x, y, w, h, _a(scale(accent, 0.78), alpha), style="round",
              title=title, title_fg=_a(accent, alpha))


def meter(cv, x, y, width, value, c0, c1, empty=FAINT):
    """8-level unicode block meter (` ▏▎▍▌▋▊▉█`) with smooth color gradient."""
    if width <= 0:
        return
    value = max(0.0, min(1.0, float(value)))
    full = value * width
    for i in range(width):
        t = i / max(1, width - 1)
        col = mix(c0, c1, t)
        fill = full - i
        if fill >= 1.0:
            cv.put(x + i, y, "█", col)
        elif fill > 0.0:
            idx = max(1, min(8, int(fill * 8.0)))
            cv.put(x + i, y, PARTIAL[idx], col)
        else:
            cv.put(x + i, y, "·", empty)


def _center_box(cv, w, h):
    w = max(12, min(w, cv.w - 2))
    h = max(6, min(h, cv.h - 2))
    return (cv.w - w) // 2, (cv.h - h) // 2, w, h


def _stem_env(telem, key: str) -> float:
    if telem is None:
        return 0.0
    if key == "master":
        return float(getattr(telem, "energy", 0.0))
    if key == "breaks":
        return float(getattr(telem, "break_env", 0.0))
    if key == "kick":
        return float(getattr(telem, "kick_env", 0.0))
    if key == "bass":
        return max(float(getattr(telem, "bass_env", 0.0)), float(getattr(telem, "sub_env", 0.0)))
    if key == "lead":
        return float(getattr(telem, "lead_env", 0.0))
    if key == "pad":
        return float(getattr(telem, "pad_env", 0.0))
    if key == "fx":
        return float(getattr(telem, "fx_env", 0.0))
    if key == "grit":
        return float(getattr(telem, "hat_env", 0.0))
    return 0.0


def _tempo_text(app) -> str:
    """The tempo that is playing; a held tempo carries an `=` mark."""
    return f"{app.bpm:g} BPM =" if app.tempo_hold else f"{app.bpm:.0f} BPM"


def hud_bottom_rows(cv, app, alpha) -> int:
    """How many bottom rows the HUD occupies right now (0, 1, or 2)."""
    if alpha <= 0.02:
        return 0
    return 2 if cv.h >= 16 and not getattr(app, "hosted", False) else 1


# =============================================================================
# HUD (top bar, now-playing line & key hints)
# =============================================================================
def draw_hud(cv, app, alpha, now=None):
    if alpha <= 0.02:
        return
    now = time.time() if now is None else now
    w, h = cv.w, cv.h
    comp = app.companion
    acc, acc2 = comp.accent, comp.accent2
    telem = app.telem
    scene = app.scene

    # --- Top bar (row 0) ---
    _shade(cv, 0, 0, w, 1, 0.14, tint=acc, tint_amt=0.035 * alpha)
    cv.fill(0, 0, w, 1, " ")

    x = 1
    brand = "◆ JUNGLEKIT"
    cv.text(x, 0, brand, _a(acc, alpha))
    x += len(brand) + 1
    cv.text(x, 0, "│", _a(FAINT, alpha))
    x += 2

    # Build right-side items first so scene title cleanly fills remaining space
    right: list[tuple[str, tuple[float, float, float], str]] = []

    style = app.style_title.upper()
    lock_tag = " [L]" if app.genre_locked else ""
    right.append((f"{style}·{app.mood_label.upper()}{lock_tag}", acc2, "style"))

    right.append((_tempo_text(app), WARN if app.tempo_hold else TEXT, "bpm"))

    bar_i = int(getattr(telem, "bar_index", 0)) + 1
    beat_i = int(getattr(telem, "beat_index", 0)) % 4 + 1
    right.append((f"B{bar_i:02d}·{beat_i}", DIM, "counter"))

    # The breakdown flag is also up through the quiet opening and closing bars of a track
    section = str(getattr(telem, "section", "") or "").lower()
    if getattr(telem, "is_drop", False):
        right.append(("DROP!", ERR, "state"))
    elif getattr(telem, "is_breakdown", False) and not section.startswith(("intro", "outro", "lead")):
        right.append(("BREAKDOWN", WARN, "state"))

    if getattr(app, "autocycle", False):
        right.append(("⟳", DIM, "auto"))

    if not app.audio_enabled:
        right.append(("♪ off", FAINT, "audio"))
    elif app.audio_error:
        right.append(("♪ err", ERR, "audio"))
    elif app.muted:
        right.append(("♪ muted", DIM, "audio"))
    else:
        right.append((f"♪ {int(round(app.master * 100))}%", DIM, "audio"))

    mode_tag = "HI-RES" if app.mode == "blocks" else "ASCII"
    right.append((mode_tag, acc if app.mode == "blocks" else DIM, "mode"))

    # Shed until the scene title fits beside the badges: the 6-cell energy meter first, then
    # the lower-priority badges; "mood" shortens the mood name in the style badge to its number.
    n_scenes = max(1, len(app.scene_classes))
    idx_str = f"{app.scene_idx + 1}/{n_scenes}"
    title_room = min(len(idx_str) + len(scene.title) + 2, 28)
    show_energy = w >= 96
    energy_w = 6
    for tag in ("energy", "auto", "counter", "state", "mode", "mood", "audio"):
        need_r = sum(len(s) + 2 for s, _, _ in right) + (energy_w + 4 if show_energy else 0)
        if need_r <= max(10, w - 1 - x - title_room):
            break
        if tag == "energy":
            show_energy = False
        elif tag == "mood":
            right[0] = (f"{style}·{app.genre_variant + 1}{lock_tag}", acc2, "style")
        else:
            right = [r for r in right if r[2] != tag]

    # What is left goes in from the right edge; the style badge is cut rather than left out
    rx = w - 1
    for s, col, tag in reversed(right):
        room = rx - x
        if tag == "style" and len(s) > room:
            s = _fit(style, room) if room >= 5 else ""
        if not s or len(s) > room:
            continue
        rx -= len(s)
        cv.text(rx, 0, s, _a(col, alpha))
        rx -= 2

    if show_energy and rx - (energy_w + 5) > x + 12:
        rx -= energy_w + 2
        cv.put(rx, 0, "[", _a(FAINT, alpha))
        meter(cv, rx + 1, 0, energy_w, getattr(telem, "energy", 0.0), _a(acc, alpha), _a(acc2, alpha), _a(FAINT, alpha))
        cv.put(rx + 1 + energy_w, 0, "]", _a(FAINT, alpha))
        rx -= 2

    # Left-middle: scene index, scene title, variant (nothing when the title would be a stub)
    least = min(len(scene.title), 8)
    if rx - x - 1 - (len(idx_str) + 1) >= least:
        cv.text(x, 0, idx_str, _a(DIM, alpha))
        x += len(idx_str) + 1
    avail_title = rx - x - 1
    if avail_title >= least:
        title = _fit(scene.title, avail_title)
        cv.text(x, 0, title, _a(TEXT, alpha))
        x += len(title) + 1
        vname = getattr(scene, "variant_name", "")
        if not vname and getattr(scene, "variants", ()):
            vi = getattr(scene, "variant", 0) % len(scene.variants)
            labels = getattr(scene, "variant_labels", ())
            vname = labels[vi] if labels and vi < len(labels) else scene.variants[vi]
        if vname and rx - x > 6:
            sub = _fit(f"· {vname}", rx - x - 1)
            if sub:
                cv.text(x, 0, sub, _a(DIM, alpha))

    # --- Bottom bar(s) ---
    rows = hud_bottom_rows(cv, app, alpha)
    if rows == 2:
        _draw_now_playing(cv, app, h - 2, alpha, now)
        _draw_key_hints(cv, app, h - 1, alpha, now)
    elif rows == 1:
        # One row: what is playing, or the key hints on a narrow terminal and while a key's tag is up
        if w >= 56 and app.flash_until <= now:
            _draw_now_playing(cv, app, h - 1, alpha, now)
        else:
            _draw_key_hints(cv, app, h - 1, alpha, now)


def _now_playing(app, alpha: float, now: float) -> list[list[tuple]]:
    """The now-playing line as parts, most important first: track, section, key, chord.

    Each part is a list of (text, fg, bg) runs. Without a track title the engine's ready-made
    one-line description stands in for all of them."""
    telem = app.telem
    acc, acc2 = app.companion.accent, app.companion.accent2
    text, dim = _a(TEXT, alpha), _a(DIM, alpha)
    lit = (_a(NEON_HI, alpha), _a(scale(acc2, 0.36), alpha))

    title = str(getattr(telem, "track_title", "") or "")
    if not title:
        line = str(getattr(telem, "pattern_text", "") or "")
        return [[(line, text, None)]] if line else []

    other = str(getattr(telem, "mix_title", "") or "")
    if other:
        # Two tracks in the mix read "outgoing » incoming"; the one in front is the brighter
        pair = [(title, text, None), (other, dim, None)]
        if not getattr(telem, "mix_in", False):
            pair.reverse()
        parts = [[pair[0], (" » ", _a(acc2, alpha), None), pair[1]]]
    else:
        parts = [[(title, text, None)]]

    section = str(getattr(telem, "section", "") or "")
    if section:
        bar = int(getattr(telem, "section_bar", 0))
        bars = int(getattr(telem, "section_bars", 0))
        count = f" {bar + 1:02d}/{bars:02d}" if 0 < bars < 100 else f" {bar + 1:02d}"
        name = lit if bar == 0 else (_a(acc, alpha), None)      # lit during its first bar
        parts.append([(section.upper(), *name), (count, dim, None)])

    key = str(getattr(telem, "key_name", "") or "")
    if key:
        parts.append([(key, dim, None)])

    chord = NOTE_NAMES[int(getattr(telem, "chord_root_midi", 0)) % 12] + str(getattr(telem, "chord_quality", ""))
    changed = now - app.chord_at < CHORD_FLASH
    parts.append([(chord, *(lit if changed else (text, None)))])
    return parts


def _draw_runs(cv, x: int, y: int, runs, room: int, cut_fg):
    """Write (text, fg, bg) runs from `x`, cut to `room` cells with an ellipsis."""
    end = x + max(0, room)
    total = sum(len(s) for s, _, _ in runs)
    for s, fg, bg in runs:
        s = s[:end - x]
        cv.text(x, y, s, fg, bg)
        x += len(s)
    if total > room > 0:
        cv.put(end - 1, y, "…", cut_fg)


def _draw_now_playing(cv, app, y: int, alpha: float, now: float):
    """Beat dot, NOW, slice badge, then track · section · key · chord, and the layer tags."""
    w = cv.w
    comp = app.companion
    acc, acc2 = comp.accent, comp.accent2
    telem = app.telem

    _shade(cv, 0, y, w, 1, 0.16, tint=acc2, tint_amt=0.03 * alpha)
    cv.fill(0, y, w, 1, " ")

    # Beat pulse indicator
    bphase = float(getattr(telem, "beat_phase", 0.0))
    bidx = int(getattr(telem, "beat_index", 0)) % 4
    if bphase < 0.22:
        dot, dot_col = ("◉", acc2) if bidx == 0 else ("●", acc)
    else:
        dot, dot_col = "○", DIM

    x = 1
    cv.put(x, y, dot, _a(dot_col, alpha))
    x += 2

    tag = "NOW"
    cv.text(x, y, tag, _a(acc, alpha))
    x += len(tag) + 1

    # Slice indicator when breaks are active
    scount = int(getattr(telem, "break_slice_count", 0))
    sidx = int(getattr(telem, "break_slice_idx", 0))
    rev_mark = "◂" if getattr(telem, "break_reversed", False) else ""
    if scount > 0 and w >= 72:
        sbadge = f"[{sidx + 1}/{scount}{rev_mark}]"
        cv.text(x, y, sbadge, _a(acc2 if getattr(telem, "break_env", 0.0) > 0.35 else DIM, alpha))
        x += len(sbadge) + 1

    # Right side: active layers indicators when wide enough
    rx = w - 1
    if w >= 96:
        active_set = set(getattr(telem, "active_layers", ()) or ())
        for lbl, key in reversed(LAYER_TAGS):
            env = _stem_env(telem, key)
            lit = (key in active_set) or (env > 0.25)
            rx -= len(lbl)
            if rx > x + 16:
                col = acc2 if env > 0.5 else (acc if lit else FAINT)
                cv.text(rx, y, lbl, _a(col, alpha))
            rx -= 1
        rx -= 1

    # Parts leave from the right until the line fits; the last one standing is cut
    parts = _now_playing(app, alpha, now)
    room = rx - x
    while len(parts) > 1 and sum(len(s) for p in parts for s, _, _ in p) + len(SEP) * (len(parts) - 1) > room:
        parts.pop()
    runs = []
    for part in parts:
        if runs:
            runs.append((SEP, _a(FAINT, alpha), None))
        runs += part
    _draw_runs(cv, x, y, runs, room, _a(DIM, alpha))


def _draw_key_hints(cv, app, y: int, alpha: float, now: float | None = None):
    now = time.time() if now is None else now
    w = cv.w
    acc, acc2 = app.companion.accent, app.companion.accent2
    _shade(cv, 0, y, w, 1, 0.14, tint=acc, tint_amt=0.025 * alpha)
    cv.fill(0, y, w, 1, " ")

    hints = [
        ("←→", "scene"),
        ("g", "style"),
        ("b", "mood"),
        ("n", "next"),
        ("spc", "drop"),
        ("f", "fill"),
        ("t", "tempo"),
        ("m", "mixer"),
        ("v", "var"),
        ("r", "mode"),
        ("l", "lock"),
        ("c", "talk"),
    ]
    last = [("?", "help"), ("q", "quit")]
    if getattr(app, "hosted", False):
        hints, last = [], []            # the app has buttons for these: the row is for the tag alone

    def cells(items):
        return sum(len(k) + len(label) + 3 for k, label in items)

    if app.flash_until > now:
        right_tag = f"» {app.flash_tag} «"
        right_col = acc2
    else:
        if app.genre_locked and app.tempo_hold:
            right_tag = "LOCK · HOLD"
        else:
            right_tag = "STYLE LOCK" if app.genre_locked else ("TEMPO HOLD" if app.tempo_hold else "")
        right_col = WARN
        # The top bar marks both as well, so the reminder gives way before help and quit do
        if 1 + cells(last) > w - (len(right_tag) + 3):
            right_tag = ""

    # Help and quit always close the row; the other hints take the room in front of them
    max_x = w - (len(right_tag) + 3 if right_tag else 1)
    while hints and 1 + cells(hints) + cells(last) > max_x:
        hints.pop()
    x = 1
    for k, label in hints + last:
        need = len(k) + len(label) + 3
        if x + need > max_x:
            break
        cv.text(x, y, k, _a(acc, alpha))
        cv.text(x + len(k) + 1, y, label, _a(DIM, alpha))
        x += need

    if right_tag and w - len(right_tag) - 1 > x:
        cv.text(w - len(right_tag) - 1, y, right_tag, _a(right_col, alpha))


# =============================================================================
# Companion Speech Bubble & Portrait
# =============================================================================
class Speech:
    def __init__(self, text, now, cps, happy=False, hold=None):
        self.text = str(text)
        self.t0 = float(now)
        self.cps = min(1e6, max(1.0, float(cps) if math.isfinite(cps) else 34.0))
        self.happy = bool(happy)
        self.type_time = len(self.text) / self.cps
        self.hold = hold if hold is not None else 4.0 + len(self.text) / 16.0
        self.fade = 1.2

    def visible_chars(self, now):
        return min(len(self.text), max(0, int((now - self.t0) * self.cps)))

    def typing(self, now):
        return (now - self.t0) < self.type_time

    def alpha(self, now):
        end = self.t0 + self.type_time + self.hold
        if now < end:
            return 1.0
        return max(0.0, 1.0 - (now - end) / self.fade)

    def done(self, now):
        return self.alpha(now) <= 0.0


def keep_clear(app):
    """Cell rectangles (x, y, w, h) the current scene asks overlays to leave alone."""
    f = getattr(getattr(app, "scene", None), "keep_clear", None)
    if f is None:
        return []
    try:
        res = f()
    except Exception:
        return []
    if not res:
        return []
    # Support single (x, y, w, h) tuple OR sequence of (x, y, w, h) tuples
    if (isinstance(res, (tuple, list)) and len(res) == 4
            and all(isinstance(v, (int, float)) for v in res)):
        return [tuple(int(v) for v in res)]
    out = []
    try:
        for r in res:
            if isinstance(r, (tuple, list)) and len(r) == 4:
                out.append(tuple(int(v) for v in r))
    except TypeError:
        return []
    return out


def _clear(rects, x, y, w, h):
    return all(x + w <= rx or rx + rw <= x or y + h <= ry or ry + rh <= y for rx, ry, rw, rh in rects)


def _beside(rects, text, w, bottom):
    left = min(r[0] for r in rects)
    right = max(r[0] + r[2] for r in rects)
    top = min(r[1] for r in rects)
    for x0, room in ((2, left - 3), (right + 1, w - right - 3)):
        if room >= 24:
            bw = min(66, room)
            lines = wrap_text(text, bw - 4)
            bh = max(len(lines) + 2, 4)
            if bottom - bh + 1 >= 1 and _clear(rects, x0, bottom - bh + 1, bw, bh):
                return x0, bottom - bh + 1, bw, lines
    bw = max(8, min(66, w - 4))
    lines = wrap_text(text, bw - 4)
    bh = max(len(lines) + 2, 4)
    if 1 + bh <= top and _clear(rects, 2, 1, bw, bh):
        return 2, 1, bw, lines
    return None


def _line_of(lines, n):
    c = 0
    for i, ln in enumerate(lines):
        c += len(ln) + 1
        if n < c:
            return i
    return max(0, len(lines) - 1)


def draw_speech(cv, app, now, bottom_offset=1):
    sp = app.speech
    pin = (bool(getattr(app, "always_show_companion", False))
           and not getattr(app, "screensaver", False))
    a = sp.alpha(now) if sp is not None else 0.0
    has_bubble = a > 0.01
    if not has_bubble and not pin:
        return
    comp = app.companion
    w, h = cv.w, cv.h
    pw, ph = comp.portrait.cells
    bottom = h - 1 - max(1, bottom_offset)
    if bottom < 4:
        return
    keep = keep_clear(app)

    if not has_bubble:
        if min(pw, ph) > 0 and w >= pw + 6 and bottom >= ph + 3:
            px, py = 2, bottom - ph - 1
            if py < 1 or not _clear(keep, px - 1, py - 1, pw + 2, ph + 2):
                return
            panel(cv, px - 1, py - 1, pw + 2, ph + 2, comp.accent, title=comp.name, alpha=1.0)
            bg = tuple(float(v) for v in cv.bg[py, px])
            face = comp.face(now, False, False)
            _draw_portrait_compat(cv, comp.portrait, px, py, face, now, bg)
        return

    show_portrait = (w >= 64 and min(pw, ph) > 0 and bottom >= ph + 3 and w - (pw + 7) >= 24)
    if show_portrait:
        bw = min(66, w - (pw + 7))
        lines = wrap_text(sp.text, bw - 4)
        show_portrait = len(lines) + 2 <= bottom
    if not show_portrait:
        bw = max(8, min(66, w - 4))
        lines = wrap_text(sp.text, bw - 4)

    shown = sp.visible_chars(now)
    bh = max(len(lines) + 2, 4 if not show_portrait else 3)
    spot = None
    if keep:
        px, py = 2, bottom - ph - 1
        bx = px + pw + 2 if show_portrait else 2
        if not (_clear(keep, bx, bottom - bh + 1, bw, bh)
                and (not show_portrait or (py >= 1 and _clear(keep, px - 1, py - 1, pw + 2, ph + 2)))):
            spot = _beside(keep, sp.text, w, bottom)
            if spot is None:
                return
            show_portrait, (bx, by, bw, lines) = False, spot
            bh = max(len(lines) + 2, 4)

    if spot is not None:
        pass
    elif show_portrait:
        pa = 1.0 if pin else a
        px, py = 2, max(2, bottom - ph - 1)
        panel(cv, px - 1, py - 1, pw + 2, ph + 2, comp.accent, alpha=pa)
        bg = tuple(float(v) for v in cv.bg[py, px])
        face = comp.face(now, sp.typing(now), sp.happy)
        _draw_portrait_compat(cv, comp.portrait, px, py, face, now, bg)
        if pa < 1.0:
            cv.fg[py:py + ph, px:px + pw] *= pa
            cv.bg[py:py + ph, px:px + pw] *= pa
        bx = px + pw + 2
        by = max(1, bottom - bh + 1)
    else:
        bx, by = 2, max(1, bottom - bh + 1)

    panel(cv, bx, by, bw, bh, comp.accent, title=comp.name, alpha=a)
    if show_portrait and by + bh // 2 < h:
        cv.put(bx, by + bh // 2, "◀", _a(comp.accent, a))

    count = 0
    for i, ln in enumerate(lines):
        if count >= shown or by + 1 + i >= by + bh - 1:
            break
        seg = ln[:max(0, shown - count)]
        cv.text(bx + 2, by + 1 + i, seg, _a(comp.text, a))
        count += len(ln) + 1

    if sp.typing(now) and int(now * 3) % 2 == 0 and lines:
        li = min(len(lines) - 1, max(0, _line_of(lines, shown)))
        if by + 1 + li < by + bh - 1:
            cx = bx + 2 + min(len(lines[li]), shown - sum(len(l) + 1 for l in lines[:li]))
            cv.put(min(cx, bx + bw - 2), by + 1 + li, "▌", _a(comp.accent2, a))


# =============================================================================
# Stem Mixer Overlay (`m`)
# =============================================================================
STEM_LABEL_W = max(len(v) for v in STEM_LABELS.values())
MIXER_KEYS: tuple[str, ...] = (
    "↑ ↓ k j tab stem", "← → h l - + = level", "pgdn pgup level -20 / +20",
    "0 mute stem", "M mute all", "R r reset faders", "t tempo", "esc m q ctrl-c close",
)
MIXER_KEYS_SHORT: tuple[str, ...] = ("↑↓ stem", "←→ level", "0 mute", "M mute all", "R reset", "esc close")


def _flow(items, width: int, gap: str = "   ") -> list[str]:
    """Set `items` on as few lines of at most `width` cells as their order allows."""
    lines: list[str] = []
    for item in items:
        if lines and len(lines[-1]) + len(gap) + len(item) <= width:
            lines[-1] += gap + item
        else:
            lines.append(item)
    return lines


def tempo_rail(cv):
    x, y, w, h = _center_box(cv, 62, 11)
    return x + 3, y + (4 if h >= 10 else 3), w - 6


def draw_tempo(cv, app):
    x, y, w, h = _center_box(cv, 62, 11)
    accent = app.companion.accent
    panel(cv, x, y, w, h, accent, title="TEMPO")
    left, row, width = tempo_rail(cv)
    lo, hi = TEMPO_HOLD
    value = float(app.tempo_entry) if app.tempo_entry else app.tempo_hold or app.bpm
    where = round((width - 1) * min(1., max(0., (value - lo) / (hi - lo))))
    heading = ("ENTER  " + app.tempo_entry + "▏" if app.tempo_entry else
               ("HOLD  " if app.tempo_hold else "AUTO  ") + f"{value:g} BPM")
    cv.text(left, row - 2, heading, WARN if app.tempo_entry else TEXT)
    if width >= 36:
        now = f"playing {app.bpm:g}"
        cv.text(left + width - len(now), row - 2, now, DIM)
    cv.text(left, row, "━" * where, accent)
    cv.text(left + where + 1, row, "─" * (width - 1 - where), FAINT)
    cv.put(left + where, row, "◆", app.companion.accent2)
    cv.text(left, row + 1, f"{lo:g}", DIM)
    cv.text(left + width - len(f"{hi:g}"), row + 1, f"{hi:g}", DIM)
    if h >= 10 and width >= 42:
        hints = ["← → 1 BPM    PgUp PgDn 10    < > 0.1", "Type BPM + Enter    / auto    Esc close"]
    else:
        hints = ["←→ BPM   / auto   Esc", "Type BPM + Enter"]
    if not lo <= value <= hi:
        hints[-1] = "Enter 40 to 400 BPM"
    for i, hint in enumerate(hints):
        cv.text(left, y + h - 3 + i, hint, DIM if lo <= value <= hi else WARN)


def draw_mixer(cv, app):
    acc, acc2 = app.companion.accent, app.companion.accent2
    telem = app.telem
    rows = ["master"] + list(STEM_KEYS)

    # The footer lists every mixer key when the terminal is tall enough for the full layout.
    # A short terminal gets the main ones, on one line unless more leave every fader on screen.
    text_w = min(78, cv.w - 2) - 6
    hints = _flow(MIXER_KEYS, text_w)
    compact = cv.h < len(rows) + 8 + len(hints)
    if compact:
        hints = _flow(MIXER_KEYS_SHORT, text_w, gap="  ")
        if len(hints) > cv.h - 4 - len(rows):
            hints = ["  ".join(MIXER_KEYS_SHORT)]
    inner_h = len(rows) + len(hints) + (2 if compact else 5)
    x, y, w, h = _center_box(cv, 78, inner_h + 2)
    panel(cv, x, y, w, h, acc, title="♪ STEM MIXER")
    hy = y + h - 1 - len(hints)

    # Header strip with the current style, mood and tempo
    yy_top = y + 1
    if not compact:
        g_info = (f"style: {app.style_title.upper()} · {app.mood_label} ({app.genre_variant + 1}/3)"
                  f" · {_tempo_text(app)}")
        cv.text(x + 3, yy_top, _fit(g_info, w - 6), acc2)
        yy_top += 1
        cv.text(x + 2, yy_top, "─" * max(0, w - 4), FAINT)
        yy_top += 1

    sel = app.mixer_sel % len(rows)
    show_vu = w >= 58
    vu_w = 8 if show_vu else 0
    mx = x + 5 + STEM_LABEL_W
    meter_w = max(8, w - 16 - STEM_LABEL_W - (vu_w + 3 if show_vu else 0))

    # MASTER pinned at top of list; stems scroll if terminal is very short
    master_y = yy_top
    ly = master_y + (1 if compact else 2)
    nl = len(rows) - 1
    max_vis = max(1, hy - (0 if compact else 1) - ly)
    nvis = min(nl, max_vis)
    first = max(0, min(sel - 1 - nvis // 2, nl - nvis))
    shown = [(0, master_y)] + [(i + 1, ly + i - first) for i in range(first, first + nvis)]

    for i, yy in shown:
        if yy >= y + h - 1:
            break
        key = rows[i]
        selected = (i == sel)
        label = "MASTER" if key == "master" else STEM_LABELS.get(key, key.title())
        level = app.master if key == "master" else app.volumes.get(key, 0.8)
        col = TEXT if selected else DIM
        if selected:
            cv.fill(x + 1, yy, w - 2, 1, " ", None, scale(acc, 0.17))
            cv.put(x + 2, yy, "▸", acc)
        cv.text(x + 4, yy, label, col)
        meter(cv, mx, yy, meter_w, level, scale(acc, 0.82), acc2)
        pct = f"{int(round(level * 100)):3d}%"
        cv.text(mx + meter_w + 1, yy, pct, col)
        if show_vu:
            meter(cv, mx + meter_w + 6, yy, vu_w, _stem_env(telem, key), OK, acc2, FAINT)

    if first > 0 and ly < y + h - 1:
        cv.put(x + w - 1, ly, "▲", acc2)
    if first + nvis < nl and ly + nvis - 1 < y + h - 1:
        cv.put(x + w - 1, ly + nvis - 1, "▼", acc2)

    # Status line (when a row is free for it) + key hints
    for i, hint in enumerate(hints):
        cv.text(x + 3, hy + i, _fit(hint, w - 6), DIM)

    err = app.audio_error
    if not app.audio_enabled:
        status = "audio is off · the visuals follow a built-in pulse"
    elif err:
        status = f"no sound: {err}"
    elif app.muted:
        status = "muted · press M for sound"
    elif app.audio.backend_name:
        status = f"playing through {app.audio.backend_name}"
    else:
        status = "audio is starting"
    if hy - 1 >= ly + nvis:
        cv.text(x + 3, hy - 1, _fit(status, w - 6), ERR if err else FAINT)


# =============================================================================
# Help Overlay (`?`)
# =============================================================================
HELP_KEYS: list[tuple[str, str]] = [
    ("t", "tempo slider or type a BPM"),
    ("← → pgup pgdn 1–9 0", "scene (its style comes along)"),
    ("v V", "scene variant: next / previous"),
    ("g G", "style: next / previous"),
    ("b B", "mood: next / previous"),
    ("< ,  > .", "tempo -2 / +2 BPM, then held"),
    ("/", "release the held tempo"),
    ("space", "drop after a one-bar build"),
    ("f", "drum fill on the next bar"),
    ("n", "mix in the next track now"),
    ("m", "stem mixer (shows its own keys)"),
    ("r", "ASCII ⇄ hi-res blocks"),
    ("[ ]", "dim / brighten the screen"),
    ("- _  + =  M", "volume down / up, mute"),
    ("l", "keep the style on scene changes"),
    ("a", "auto-cycle scenes on / off"),
    ("c C s", "companion: talk, switch, pin"),
    ("i tab", "HUD: auto / pinned / hidden"),
    ("? f1  ctrl-l", "this help / redraw the screen"),
    ("q esc ctrl-c ctrl-d", "quit"),
]
HELP_KEY_W = max(len(k) for k, _ in HELP_KEYS)


def set_number(app) -> int | None:
    """The number of the set that is playing (the composer's seed), or None while the app runs without sound."""
    return getattr(app, "set_number", None) if getattr(app, "audio", None) is not None else None


def draw_help(cv, app):
    acc, acc2 = app.companion.accent, app.companion.accent2
    n = len(HELP_KEYS)
    # A blank line above and below the list once the box clears the HUD rows with them
    pad = 1 if cv.h >= n + 8 else 0
    x, y, w, h = _center_box(cv, HELP_KEY_W + 40, n + 2 + 2 * pad)
    title = "? JUNGLEKIT CONTROLS"
    panel(cv, x, y, w, h, acc, title=title)
    shown = max(0, min(n, h - 2 - 2 * pad))
    for i, (k, d) in enumerate(HELP_KEYS[:shown]):
        ry = y + 1 + pad + i
        cv.text(x + 3, ry, k, acc2)
        cv.text(x + 5 + HELP_KEY_W, ry, _fit(d, w - 8 - HELP_KEY_W), TEXT)

    # The set's number and the flag that plays it again sit in the top border, right of the title, so the
    # list keeps its rows
    n_set = set_number(app)
    if n_set is not None:
        for tag in (f" set {n_set} · --seed {n_set} ", f" set {n_set} "):
            if len(tag) <= w - len(title) - 8:
                cv.text(x + w - 2 - len(tag), y, tag, DIM)
                break

    # The closing hint sits in the bottom border, the way the title sits in the top one
    footer = "press any key to close"
    if shown < n:
        footer = f"{n - shown} more on a taller terminal · " + footer
    cv.text(x + 2, y + h - 1, f" {_fit(footer, w - 6)} ", DIM)


# =============================================================================
# Boot Sequence Overlay
# =============================================================================
def boot_lines(app):
    mode_str = "hi-res blocks" if app.mode == "blocks" else "truecolor ascii"
    lines = [("Terminal display", f"{app.cv.w}x{app.cv.h} · {mode_str}")]
    if app.audio is not None:
        lines += [
            ("Composer", "writes and mixes an endless set"),
            ("Studio", "breaks · 808/909 · synths · reverb"),
        ]
    if not app.audio_enabled:
        audio = "off · visuals only"
    elif app.audio_error:
        audio = app.audio_error
    elif app.audio.backend_name:
        audio = f"online · {app.audio.backend_name}"
    else:
        audio = "starting"
    lines.append(("Style", f"{app.style_title} · {app.mood_label}"))
    n_set = set_number(app)
    if n_set is not None:
        lines.append(("Set number", f"{n_set} · --seed {n_set} plays it again"))
    return lines + [
        ("Audio output", audio),
        ("Visual decks", f"{len(app.scene_classes)} procedural scenes"),
        ("Companion link", f"{app.companion.name.upper()} online"),
    ]


def draw_boot(cv, app, now):
    el = now - app.boot_t0
    acc, acc2 = app.companion.accent, app.companion.accent2
    lines = boot_lines(app)
    w = min(74, max(32, cv.w - 4))
    h = min(cv.h - 2, len(lines) + 7)
    x = (cv.w - w) // 2
    y = max(1, (cv.h - h) // 2 - 2)
    panel(cv, x, y, w, h, acc, title="◆ JUNGLEKIT", shade=0.10)
    title = "J U N G L E K I T"
    if y + 1 < y + h - 1:
        cv.text(x + max(2, (w - len(title)) // 2), y + 1, _fit(title, w - 4), acc)
    if y + 2 < y + h - 1:
        cv.text(x + 2, y + 2, "─" * max(0, w - 4), FAINT)
    step = 0.28
    for i, (lbl, val) in enumerate(lines):
        yy = y + 3 + i
        if yy >= y + h - 2:
            break
        t = el - 0.30 - i * step
        if t < 0:
            break
        if t < step * 0.65:
            spin = "|/-\\"[int(now * 14) % 4]
            cv.text(x + 2, yy, f"[ {spin}  ]", DIM)
            cv.text(x + 10, yy, _fit(lbl, w - 12), DIM)
        else:
            is_warn = val == app.audio_error
            cv.text(x + 2, yy, "[WARN]" if is_warn else "[ OK ]", WARN if is_warn else OK)
            lbl_fit = _fit(lbl, max(4, w - 14))
            cv.text(x + 10, yy, lbl_fit, TEXT)
            val_max = max(0, w - 15 - len(lbl_fit))
            val_fit = _fit(val, val_max)
            if val_fit:
                dots_n = max(1, w - 14 - len(lbl_fit) - len(val_fit))
                cv.text(x + 11 + len(lbl_fit), yy, "." * dots_n, FAINT)
                cv.text(x + w - 2 - len(val_fit), yy, val_fit, WARN if is_warn else acc2)
    done_t = 0.30 + len(lines) * step
    if el > done_t and y + h - 2 > y + 2:
        msg = "ready" if getattr(app, "hosted", False) else "ready · press any key"
        cv.text(x + max(2, (w - len(msg)) // 2), y + h - 2, _fit(msg, w - 4),
                DIM if int(now * 2.0) % 2 else acc)
    return done_t
