# SPDX-License-Identifier: AGPL-3.0-or-later
"""Translucent HUD, live TidalCycles ticker, Stems Mixer, Pattern Editor, Help, Boot & Companion UI."""

from __future__ import annotations

import math
import time

from .util import mix, scale, wrap_text

TEXT = (0.88, 0.92, 0.97)
DIM = (0.50, 0.56, 0.65)
FAINT = (0.28, 0.32, 0.39)
OK = (0.35, 1.0, 0.62)
WARN = (1.0, 0.80, 0.32)
ERR = (1.0, 0.38, 0.42)
NEON_HI = (1.0, 1.0, 1.0)
PANEL_BG = (0.025, 0.03, 0.05)
PARTIAL = " ▏▎▍▌▋▊▉█"

STEM_KEYS: tuple[str, ...] = ("breaks", "kick", "bass", "lead", "pad", "fx", "grit")
STEM_LABELS: dict[str, str] = {
    "breaks": "Breaks",
    "kick": "Kick",
    "bass": "Bass / Sub",
    "lead": "Lead / Synth",
    "pad": "Pad / Atmos",
    "fx": "FX / Dub",
    "grit": "Grit / Vinyl",
}
TIDAL_LAYERS: tuple[str, ...] = ("breaks", "bass", "lead", "pad", "fx")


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
        return min(1.0, float(getattr(telem, "hat_env", 0.0)) * 0.5 + 0.15)
    return 0.0


def hud_bottom_rows(cv, app, alpha) -> int:
    """How many bottom rows the HUD occupies right now (0, 1, or 2)."""
    if alpha <= 0.02:
        return 0
    return 2 if cv.h >= 16 else 1


# =============================================================================
# HUD (Top bar + Bottom TidalCycles Live Ticker & Key Hints)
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

    genre_name = str(getattr(app, "genre", getattr(telem, "genre", "jungle"))).upper()
    gvar = int(getattr(app, "genre_variant", getattr(telem, "genre_variant", 0))) + 1
    lock_tag = " [L]" if getattr(app, "genre_locked", False) else ""
    right.append((f"{genre_name}·{gvar}{lock_tag}", acc2, "genre"))

    bpm = float(getattr(telem, "bpm", getattr(app, "bpm", 170.0)))
    right.append((f"{bpm:.0f} BPM", TEXT, "bpm"))

    bar_i = int(getattr(telem, "bar_index", 0)) + 1
    cyc_i = int(getattr(telem, "cycle", 0.0)) + 1
    right.append((f"B{bar_i:02d}·c{cyc_i:02d}", DIM, "counter"))

    if getattr(telem, "is_drop", False):
        right.append(("DROP!", ERR, "state"))
    elif getattr(telem, "is_breakdown", False):
        right.append(("BRK", WARN, "state"))

    # Reserve an optional 6-cell energy meter slot
    show_energy = w >= 96
    energy_w = 6 if show_energy else 0

    if getattr(app, "osc_active", False):
        right.append(("OSC", OK, "osc"))
    if getattr(app, "autocycle", False):
        right.append(("⟳", DIM, "auto"))

    au = app.audio
    if getattr(app, "audio_enabled", False) and au is not None:
        if getattr(app, "muted", False):
            right.append(("♪ muted", DIM, "audio"))
        elif getattr(au, "error", None):
            right.append(("♪ err", ERR, "audio"))
        else:
            right.append((f"♪ {int(round(getattr(app, 'master', 0.82) * 100))}%", DIM, "audio"))
    else:
        right.append(("♪ off", FAINT, "audio"))

    mode_tag = "HI-RES" if app.mode == "blocks" else "ASCII"
    right.append((mode_tag, acc if app.mode == "blocks" else DIM, "mode"))

    # Progressively shed lower-priority right badges on narrower terminals
    drop_order = ("osc", "auto", "counter", "audio", "mode", "state")
    for tag in drop_order:
        need_r = sum(len(s) + 2 for s, _, _ in right) + (energy_w + 4 if show_energy else 0)
        if need_r <= max(10, w - x - 14):
            break
        if show_energy:
            show_energy = False
            energy_w = 0
            continue
        right = [r for r in right if r[2] != tag]

    rx = w - 1
    for s, col, _ in reversed(right):
        rx -= len(s)
        if rx > x + 4:
            cv.text(rx, 0, s, _a(col, alpha))
        rx -= 2

    if show_energy and rx - (energy_w + 5) > x + 12:
        rx -= energy_w + 2
        cv.put(rx, 0, "[", _a(FAINT, alpha))
        meter(cv, rx + 1, 0, energy_w, getattr(telem, "energy", 0.0), _a(acc, alpha), _a(acc2, alpha), _a(FAINT, alpha))
        cv.put(rx + 1 + energy_w, 0, "]", _a(FAINT, alpha))
        rx -= 2

    # Left-middle: scene index, scene title, variant
    n_scenes = max(1, len(app.scene_classes))
    idx_str = f"{app.scene_idx + 1}/{n_scenes}"
    if x + len(idx_str) + 1 + 6 <= rx:
        cv.text(x, 0, idx_str, _a(DIM, alpha))
        x += len(idx_str) + 1
    avail_title = max(0, rx - x - 1)
    title = _fit(scene.title, avail_title)
    if title:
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
        _draw_tidal_ticker(cv, app, h - 2, alpha)
        _draw_key_hints(cv, app, h - 1, alpha, now)
    elif rows == 1:
        if w >= 56:
            _draw_tidal_ticker(cv, app, h - 1, alpha)
        else:
            _draw_key_hints(cv, app, h - 1, alpha, now)


def _draw_tidal_ticker(cv, app, y: int, alpha: float):
    """Draw the live TidalCycles mini-notation ticker with active_spans neon highlighting."""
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

    tag = "TIDAL"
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
        layer_tags = [("BRK", "breaks"), ("BAS", "bass"), ("LED", "lead"), ("PAD", "pad"), ("FX", "fx")]
        for lbl, key in reversed(layer_tags):
            env = _stem_env(telem, key)
            lit = (key in active_set) or (env > 0.25)
            rx -= len(lbl)
            if rx > x + 16:
                col = acc2 if env > 0.5 else (acc if lit else FAINT)
                cv.text(rx, y, lbl, _a(col, alpha))
            rx -= 1
        rx -= 1

    # Pattern text + active_spans highlighting
    pat = getattr(telem, "pattern_text", "") or ""
    if not pat:
        pat = app.get_display_pattern()
    spans = tuple(getattr(telem, "active_spans", ()) or ())

    avail = max(0, rx - x)
    if avail <= 0 or not pat:
        return

    # Window into `pat` if longer than `avail`, keeping the first active span visible
    start_off = 0
    if len(pat) > avail:
        anchor = 0
        for s0, _ in spans:
            if 0 <= s0 < len(pat):
                anchor = s0
                break
        start_off = max(0, min(len(pat) - avail, anchor - avail // 3))

    visible = pat[start_off:start_off + avail]
    # Build per-char active mask
    active_chars = [False] * len(visible)
    for sp in spans:
        if not isinstance(sp, (tuple, list)) or len(sp) != 2:
            continue
        s0, s1 = int(sp[0]), int(sp[1])
        if s1 <= s0:
            s1 = s0 + 1
        lo = max(0, s0 - start_off)
        hi = min(len(visible), s1 - start_off)
        for i in range(lo, hi):
            active_chars[i] = True

    hi_fg = _a(NEON_HI, alpha)
    hi_bg = _a(scale(acc2, 0.36), alpha)
    base_fg = _a(TEXT, alpha)
    punct_fg = _a(DIM, alpha)

    for i, ch in enumerate(visible):
        px = x + i
        if active_chars[i]:
            cv.put(px, y, ch, hi_fg, hi_bg)
        elif ch in "[]<>(),*~/@!?|":
            cv.put(px, y, ch, punct_fg)
        else:
            cv.put(px, y, ch, base_fg)

    if start_off > 0:
        cv.put(x, y, "…", _a(DIM, alpha))
    if start_off + avail < len(pat):
        cv.put(x + avail - 1, y, "…", _a(DIM, alpha))


def _draw_key_hints(cv, app, y: int, alpha: float, now: float | None = None):
    now = time.time() if now is None else now
    w = cv.w
    acc, acc2 = app.companion.accent, app.companion.accent2
    _shade(cv, 0, y, w, 1, 0.14, tint=acc, tint_amt=0.025 * alpha)
    cv.fill(0, y, w, 1, " ")

    hints = [
        ("←→", "scene"),
        ("v", "var"),
        ("g", "genre"),
        ("b", "beat"),
        ("<>", "bpm"),
        ("spc", "fill"),
        ("t", "tidal"),
        ("m", "mixer"),
        ("r", "mode"),
        ("l", "lock"),
        ("c", "talk"),
        ("?", "help"),
        ("q", "quit"),
    ]

    right_tag = ""
    right_col = FAINT
    if getattr(app, "fill_flash_until", 0.0) > now:
        right_tag = "» FILL! «"
        right_col = acc2
    elif getattr(app, "genre_locked", False):
        right_tag = "GENRE LOCK"
        right_col = WARN

    max_x = w - (len(right_tag) + 3 if right_tag else 1)
    x = 1
    for k, label in hints:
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
# Stems & FX Mixer Overlay (`m`)
# =============================================================================
def draw_mixer(cv, app):
    acc, acc2 = app.companion.accent, app.companion.accent2
    telem = app.telem
    rows = ["master"] + list(STEM_KEYS)
    compact = cv.h < len(rows) + 10
    inner_h = len(rows) + (3 if compact else 7)
    x, y, w, h = _center_box(cv, 78, inner_h + 2)
    panel(cv, x, y, w, h, acc, title="♪ STEMS & FX MIXER")

    # Header strip with current genre / variant / BPM
    yy_top = y + 1
    if not compact:
        vlabel = getattr(app, "genre_variant_label", "")
        vpart = f" · {vlabel}" if vlabel else f" · variant {app.genre_variant + 1}/3"
        g_info = f"genre: {app.genre.upper()}{vpart} ({app.genre_variant + 1}/3) · {app.bpm:.0f} BPM"
        cv.text(x + 3, yy_top, _fit(g_info, w - 6), acc2)
        yy_top += 1
        cv.text(x + 2, yy_top, "─" * max(0, w - 4), FAINT)
        yy_top += 1

    sel = app.mixer_sel % len(rows)
    show_vu = w >= 58
    vu_w = 8 if show_vu else 0
    meter_w = max(8, w - 30 - (vu_w + 3 if show_vu else 0))

    # MASTER pinned at top of list; stems scroll if terminal is very short
    master_y = yy_top
    ly = master_y + (1 if compact else 2)
    nl = len(rows) - 1
    max_vis = max(1, y + h - (2 if compact else 3) - ly)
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
        cv.text(x + 4, yy, _fit(label, 14), col)
        mx = x + 19
        meter(cv, mx, yy, meter_w, level, scale(acc, 0.82), acc2)
        pct = f"{int(round(level * 100)):3d}%"
        cv.text(mx + meter_w + 1, yy, pct, col)
        if show_vu:
            vx = mx + meter_w + 6
            env = _stem_env(telem, key)
            if vx + vu_w < x + w - 1:
                meter(cv, vx, yy, vu_w, env, OK, acc2, FAINT)

    if first > 0 and ly < y + h - 1:
        cv.put(x + w - 1, ly, "▲", acc2)
    if first + nvis < nl and ly + nvis - 1 < y + h - 1:
        cv.put(x + w - 1, ly + nvis - 1, "▼", acc2)

    # Status + hint footer
    hy = y + h - 2
    au = app.audio
    if not app.audio_enabled or au is None:
        status = "audio disabled (--no-audio) · synthetic reactive telemetry"
    elif app.muted:
        status = "MUTED (press M to unmute)"
    elif getattr(au, "error", None):
        status = f"audio error: {au.error}"
    else:
        bname = getattr(au, "backend_name", None) or "initializing"
        status = f"streaming via {bname} · 48 kHz"
        if getattr(app, "osc_out", None):
            status += f" · OSC→{app.osc_out}"
    if not compact and hy - 1 > ly:
        cv.text(x + 3, hy - 1, _fit(status, w - 6), ERR if (au and getattr(au, "error", None)) else FAINT)

    hint = "↑↓ select  ←→ level  0 mute  M mute all  R reset genre  esc close"
    cv.text(x + 3, hy, _fit(hint, w - 6), DIM)


# =============================================================================
# Live TidalCycles Pattern Editor Overlay (`t`)
# =============================================================================
def draw_tidal_editor(cv, app, now=None):
    now = time.time() if now is None else now
    acc, acc2 = app.companion.accent, app.companion.accent2
    telem = app.telem
    compact = cv.h < 22
    desired_h = 11 if compact else 17
    x, y, w, h = _center_box(cv, min(92, cv.w - 4), desired_h)
    panel(cv, x, y, w, h, acc, title="◈ LIVE TIDAL PATTERN EDITOR", shade=0.14)

    layers = TIDAL_LAYERS
    cur_layer = layers[app.tidal_layer_idx % len(layers)]

    # Row y+1: Layer tabs + Genre/BPM badge
    tx = x + 3
    ty = y + 1
    for i, lyr in enumerate(layers):
        active = (i == app.tidal_layer_idx % len(layers))
        dirty = (app.tidal_buffers.get(lyr, "") != app.tidal_applied.get(lyr, ""))
        mark = "*" if dirty else ""
        pill = f" {lyr.upper()}{mark} "
        if tx + len(pill) + 1 >= x + w - 2:
            break
        if active:
            cv.text(tx, ty, pill, (0.04, 0.05, 0.08), bg=acc)
        else:
            env = _stem_env(telem, lyr)
            cv.text(tx, ty, pill, acc2 if env > 0.35 else DIM)
        tx += len(pill) + 1

    meta = f"{app.genre.upper()}·{app.genre_variant + 1} · {app.bpm:.0f} BPM"
    if x + w - 3 - len(meta) > tx + 1:
        cv.text(x + w - 3 - len(meta), ty, meta, DIM)

    # Input editor box (rows y+2 .. y+4)
    box_y = y + 2
    box_w = max(10, w - 4)
    if box_y + 2 < y + h - 2:
        border_col = ERR if app.tidal_error else (WARN if app.tidal_dirty else acc2)
        _draw_box(cv, x + 2, box_y, box_w, 3, border_col, style="thin",
                  title=f"{cur_layer} mini-notation", title_fg=acc2)
        buf = app.tidal_buffers.get(cur_layer, "")
        cursor = max(0, min(len(buf), app.tidal_cursor))
        inner_w = max(1, box_w - 4)
        # Keep cursor inside horizontal viewport
        scroll = getattr(app, "tidal_scroll", 0)
        if cursor < scroll:
            scroll = cursor
        elif cursor >= scroll + inner_w:
            scroll = cursor - inner_w + 1
        app.tidal_scroll = max(0, scroll)
        visible = buf[scroll:scroll + inner_w]

        ix, iy = x + 4, box_y + 1
        cv.fill(ix, iy, inner_w, 1, " ", None, PANEL_BG)
        for i, ch in enumerate(visible):
            col = acc2 if ch in "[]<>(),*~/@!?|:" else TEXT
            cv.put(ix + i, iy, ch, col, PANEL_BG)
        # Blinking block cursor
        cx = cursor - scroll
        if 0 <= cx < inner_w:
            blink = int(now * 2.5) % 2 == 0
            ch_at = visible[cx] if cx < len(visible) else " "
            if blink:
                cv.put(ix + cx, iy, ch_at, (0.04, 0.05, 0.08), acc2)
            else:
                cv.put(ix + cx, iy, ch_at if ch_at != " " else "▏", acc2, PANEL_BG)
        if scroll > 0:
            cv.put(x + 3, iy, "◂", DIM)
        if scroll + inner_w < len(buf):
            cv.put(x + 2 + box_w - 2, iy, "▸", DIM)

    # Status / error line (row y+5)
    sy = box_y + 3
    if sy < y + h - 2:
        if app.tidal_error:
            msg = f"[ERR] SYNTAX ERROR: {app.tidal_error}"
            cv.text(x + 3, sy, _fit(msg, w - 6), ERR)
        elif app.tidal_dirty:
            cv.text(x + 3, sy, _fit("[MOD] EDITED — press Enter to hot-apply · Ctrl-R to reset layer", w - 6), WARN)
        else:
            cyc = float(getattr(telem, "cycle", 0.0))
            msg = f"[LIVE] {cur_layer} active · cycle {cyc:.1f}"
            if not app.audio_enabled:
                msg += " · dry-run validation"
            cv.text(x + 3, sy, _fit(msg, w - 6), OK)

    # Multi-layer overview (rows y+7 .. y+11 when room allows)
    ov_y = sy + 2
    if not compact and ov_y + len(layers) <= y + h - 3:
        cv.text(x + 3, ov_y - 1, _fit("ACTIVE PATTERN STACK", w - 6), FAINT)
        for i, lyr in enumerate(layers):
            ry = ov_y + i
            if ry >= y + h - 3:
                break
            is_cur = (lyr == cur_layer)
            if is_cur:
                cv.fill(x + 2, ry, w - 4, 1, " ", None, scale(acc, 0.12))
            cv.put(x + 3, ry, "▸" if is_cur else " ", acc)
            cv.text(x + 5, ry, f"{lyr:<6}", acc2 if is_cur else DIM)
            meter(cv, x + 12, ry, 5, _stem_env(telem, lyr), acc, acc2, FAINT)
            ptxt = app.tidal_applied.get(lyr, "") or "~"
            cv.text(x + 19, ry, _fit(ptxt, max(0, w - 22)), TEXT if is_cur else DIM)

    # Cheat sheet line + controls footer
    hy = y + h - 2
    if not compact and hy - 1 > sy + 1:
        cheat = "~ rest · [a b] sub · <a b> alt · *n /n · (k,n) euclid · | fast rev chop stut jux"
        cv.text(x + 3, hy - 1, _fit(cheat, w - 6), FAINT)
    hint = "enter apply  tab layer  ←→ cursor  ctrl-r reset layer  ctrl-x reset all  esc close"
    cv.text(x + 3, hy, _fit(hint, w - 6), DIM)


# =============================================================================
# Help Overlay (`?`)
# =============================================================================
HELP_KEYS: list[tuple[str, str]] = [
    ("← →  1–7", "switch scene (auto-sets genre)"),
    ("v / V", "next / previous scene variant"),
    ("g / G", "next / previous genre"),
    ("b / B", "next / previous genre beat variant"),
    ("< ,  > .", "nudge BPM -2 / +2"),
    ("space / f", "trigger live breakbeat fill / drop"),
    ("t", "live TidalCycles pattern editor"),
    ("m", "stems & FX mixer"),
    ("r", "ASCII ⇄ HI-RES half-block mode"),
    ("[  ]", "dim / brighten screen"),
    ("- + / M", "master volume / mute all"),
    ("l", "lock/unlock genre on scene change"),
    ("a", "toggle auto-cycling scenes"),
    ("c / C / s", "companion talk / switch / pin"),
    ("i / tab", "cycle HUD (auto / pinned / hidden)"),
    ("ctrl-l", "force full redraw"),
    ("? / q esc", "help / quit"),
]

TIDAL_CHEAT: list[tuple[str, str]] = [
    ("a b c", "sequence over 1 cycle"),
    ("~", "rest / silence"),
    ("[a b]", "subdivide step into sub-sequence"),
    ("<a b c>", "slowcat: alternate 1 item/cycle"),
    ("a, b", "stack / play simultaneously"),
    ("*n  /n", "speed up ×n / slow down ÷n"),
    ("!n  @n", "repeat n times / weight n"),
    ("?  ?0.3", "degrade (50% or custom drop prob)"),
    ("(k,n,r)", "Bjorklund Euclidean rhythm"),
    ("{a b}%n", "polymeter stepped to n"),
    ("a|b|c", "random choice per cycle"),
    ("amen:3", "break slice / sample index"),
    ("| fast 2", "pipe combinators: fast slow rev"),
    ("| chop 8", "slice/chop/striate/hurry/linger"),
    ("| stut 4", "stut N gain time · jux rev"),
]


def draw_help(cv, app):
    acc, acc2 = app.companion.accent, app.companion.accent2
    two_col = cv.w >= 96 and cv.h >= 22
    if two_col:
        rows = max(len(HELP_KEYS), len(TIDAL_CHEAT))
        x, y, w, h = _center_box(cv, 102, rows + 6)
        panel(cv, x, y, w, h, acc, title="? JUNGLEKIT CONTROLS & TIDAL CHEAT SHEET")
        mid = x + w // 2
        cv.text(x + 3, y + 1, "KEYBINDINGS", acc)
        cv.text(mid + 2, y + 1, "TIDAL MINI-NOTATION", acc2)
        for yy in range(y + 1, y + h - 2):
            cv.put(mid, yy, "│", FAINT)
        for i, (k, d) in enumerate(HELP_KEYS):
            ry = y + 3 + i
            if ry >= y + h - 2:
                break
            cv.text(x + 3, ry, _fit(k, 11), acc2)
            cv.text(x + 15, ry, _fit(d, mid - x - 16), TEXT)
        for i, (k, d) in enumerate(TIDAL_CHEAT):
            ry = y + 3 + i
            if ry >= y + h - 2:
                break
            cv.text(mid + 2, ry, _fit(k, 10), acc)
            cv.text(mid + 13, ry, _fit(d, x + w - mid - 15), TEXT)
    else:
        x, y, w, h = _center_box(cv, 68, len(HELP_KEYS) + 6)
        panel(cv, x, y, w, h, acc, title="? JUNGLEKIT CONTROLS")
        for i, (k, d) in enumerate(HELP_KEYS):
            ry = y + 2 + i
            if ry >= y + h - 2:
                break
            cv.text(x + 3, ry, _fit(k, 11), acc2)
            cv.text(x + 15, ry, _fit(d, w - 18), TEXT)

    footer = f"companion: {app.companion.name} · genre: {app.genre} ({app.bpm:.0f} BPM) · press any key"
    cv.text(x + 3, y + h - 2, _fit(footer, w - 6), DIM)


# =============================================================================
# Boot Sequence Overlay
# =============================================================================
def boot_lines(app):
    au = app.audio
    if not app.audio_enabled or au is None:
        audio = "disabled (synthetic)"
    elif getattr(au, "error", None):
        audio = "unavailable"
    elif getattr(au, "backend_name", None):
        audio = f"online · {au.backend_name}"
    else:
        audio = "warming up"

    mode_str = "hi-res blocks" if app.mode == "blocks" else "truecolor ascii"
    return [
        ("Terminal display", f"{app.cv.w}x{app.cv.h} · {mode_str}"),
        ("Tidal pattern engine", "rational clock · ready"),
        ("Virtual break buffers", "amen · think · apache · 2step · phonk"),
        ("Procedural DSP core", f"6 genres · {app.genre} @ {app.bpm:.0f} BPM"),
        ("Audio sink", audio),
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
            is_warn = (val == "unavailable")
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
        msg = "decks armed · press any key to drop in"
        cv.text(x + max(2, (w - len(msg)) // 2), y + h - 2, _fit(msg, w - 4),
                DIM if int(now * 2.0) % 2 else acc)
    return done_t
