# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cell framebuffer (numpy) + diffing truecolor ANSI encoder + PNG snapshots.

A Canvas holds three arrays:
    ch  (h, w)     unicode code points (one per cell)
    fg  (h, w, 3)  float32 0..1 foreground colour
    bg  (h, w, 3)  float32 0..1 background colour

Pixel scenes render an RGB float image of shape (2*h, w, 3) and blit it with
either the "ascii" renderer (luminance -> glyph ramp + optional Sobel edges)
or the "blocks" renderer (upper-half-block glyphs: 2 pixels per cell).
"""

import os
import sys

import numpy as np

RAMPS = {
    "classic": " .:-=+*#%@",
    "soft": " .,:;~=+*x#",
    "dense": " .'`^\":;Il!i><~+_-?][}{1)(|tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@",
    "dots": " .·:+*oO0@",
    "water": " .-~=≈*%#@",
    "stars": " ..·:+*✦#@",
    "neon": " .·:;=+*#%@",
    "cyber": " .,:;i1tfLCG08@",
}
DEFAULT_RAMP = "classic"

_F32 = np.float32
_F32_ZERO = _F32(0.0)
_F32_HALF = _F32(0.5)
_F32_ONE = _F32(1.0)
_F32_255 = _F32(255.0)
_LUMA = np.array([0.2126, 0.7152, 0.0722], _F32)
_ramp_cache = {}
_BOX_STYLES = {
    "round": "╭╮╰╯─│",
    "square": "┌┐└┘─│",
    "heavy": "┏┓┗┛━┃",
    "double": "╔╗╚╝═║",
    "thin": "┌┐└┘╌╎",
}

# Precomputed LUTs for Canvas.blit_pixels (tiny memory: <20 KB total)
_LUT_N = 2048
_LUT_SCALE = _F32(_LUT_N - 1)
_BOOST_LUT = np.power(np.maximum(np.linspace(0.0, 1.0, _LUT_N, dtype=_F32), _F32(1e-4)), _F32(-0.38))
_GAMMA_LUTS: dict[float, np.ndarray] = {}


def _gamma_lut(gamma: float) -> np.ndarray:
    g = round(float(gamma), 4)
    lut = _GAMMA_LUTS.get(g)
    if lut is None:
        if len(_GAMMA_LUTS) > 32:
            _GAMMA_LUTS.clear()
        lut = np.power(np.linspace(0.0, 1.0, _LUT_N, dtype=_F32), _F32(g))
        _GAMMA_LUTS[g] = lut
    return lut


def _max3(arr: np.ndarray) -> np.ndarray:
    """Unrolled channel max for (..., 3) arrays (~25x faster than arr.max(-1))."""
    return np.maximum(np.maximum(arr[..., 0], arr[..., 1]), arr[..., 2])


def _ramp_array(ramp):
    arr = _ramp_cache.get(ramp)
    if arr is None:
        text = RAMPS.get(ramp, ramp)
        if not text:
            text = RAMPS[DEFAULT_RAMP]
        arr = np.array(list(text), dtype="<U1")
        _ramp_cache[ramp] = arr
    return arr


class Canvas:
    def __init__(self, w, h):
        self.resize(w, h)

    def resize(self, w, h):
        self.w, self.h = max(1, int(w)), max(1, int(h))
        self.ch = np.full((self.h, self.w), " ", dtype="<U1")
        self.fg = np.zeros((self.h, self.w, 3), _F32)
        self.bg = np.zeros((self.h, self.w, 3), _F32)

    def clear(self, bg=(0.0, 0.0, 0.0)):
        self.ch.fill(" ")
        self.fg.fill(_F32_ZERO)
        self.bg[:] = bg

    # -- primitives -------------------------------------------------------
    def _clip_span(self, x, y, n):
        if y < 0 or y >= self.h or n <= 0:
            return None
        x0, x1 = max(0, x), min(self.w, x + n)
        if x0 >= x1:
            return None
        return x0, x1, x0 - x

    def text(self, x, y, s, fg=(1.0, 1.0, 1.0), bg=None, alpha=1.0):
        """Write a string. `alpha` < 1 blends colours toward what is underneath."""
        if not s:
            return
        if type(s) is not str:
            s = str(s)
        x, y = int(x), int(y)
        if y < 0 or y >= self.h:
            return
        n = len(s)
        x0 = x if x > 0 else 0
        x1 = x + n
        if x1 > self.w:
            x1 = self.w
        if x0 >= x1:
            return
        off = x0 - x
        m = x1 - x0
        chars = s if (off == 0 and m == n) else s[off:off + m]
        if m == 1:
            self.ch[y, x0] = chars
        else:
            self.ch[y, x0:x1].view("<u4")[:] = np.frombuffer(chars.encode("utf-32-le"), dtype="<u4")
        if alpha >= 1.0:
            self.fg[y, x0:x1] = fg
            if bg is not None:
                self.bg[y, x0:x1] = bg
        else:
            a = float(alpha)
            if a < 0.0:
                a = 0.0
            fa = _F32(a)
            f1a = _F32(1.0 - a)
            bg_sl = self.bg[y, x0:x1]
            fg_a = np.asarray(fg, _F32)
            self.fg[y, x0:x1] = fg_a * fa + bg_sl * f1a
            if bg is not None:
                bg_sl[:] = np.asarray(bg, _F32) * fa + bg_sl * f1a

    def put(self, x, y, ch, fg=(1.0, 1.0, 1.0), bg=None):
        x, y = int(x), int(y)
        if 0 <= x < self.w and 0 <= y < self.h:
            self.ch[y, x] = ch[0] if ch else " "
            self.fg[y, x] = fg
            if bg is not None:
                self.bg[y, x] = bg

    def fill(self, x, y, w, h, ch=" ", fg=None, bg=None):
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(self.w, int(x + w)), min(self.h, int(y + h))
        if x0 >= x1 or y0 >= y1:
            return
        if ch is not None:
            self.ch[y0:y1, x0:x1] = ch[0] if ch else " "
        if fg is not None:
            self.fg[y0:y1, x0:x1] = fg
        if bg is not None:
            self.bg[y0:y1, x0:x1] = bg

    def shade(self, x, y, w, h, factor=0.4, tint=(0.0, 0.0, 0.0), tint_amt=None, *, k=None):
        """Darken (and optionally tint) a region - used for translucent panels."""
        if k is not None:
            factor = k
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(self.w, int(x + w)), min(self.h, int(y + h))
        if x0 >= x1 or y0 >= y1:
            return
        f = _F32(factor)
        self.fg[y0:y1, x0:x1] *= f
        bg_sl = self.bg[y0:y1, x0:x1]
        bg_sl *= f
        if tint is not None:
            if isinstance(tint, (tuple, list)) and len(tint) == 3:
                t0, t1, t2 = float(tint[0]), float(tint[1]), float(tint[2])
                if tint_amt is not None:
                    ta = float(tint_amt)
                    if ta > 0.0:
                        bg_sl += (_F32(t0 * ta), _F32(t1 * ta), _F32(t2 * ta))
                else:
                    tmax = max(t0, t1, t2)
                    if tmax > 0.0:
                        st = 0.045 if tmax > 0.25 else 1.0
                        bg_sl += (_F32(t0 * st), _F32(t1 * st), _F32(t2 * st))
            else:
                t = np.asarray(tint, _F32)
                if tint_amt is not None:
                    if tint_amt > 0:
                        bg_sl += t * _F32(tint_amt)
                else:
                    tmax = float(t.max())
                    if tmax > 0.0:
                        scale_t = _F32(0.045 if tmax > 0.25 else 1.0)
                        bg_sl += t * scale_t
            np.clip(bg_sl, _F32_ZERO, _F32_ONE, out=bg_sl)

    def scale(self, factor):
        f = _F32(factor)
        self.fg *= f
        self.bg *= f

    def blit_canvas(self, src, dx, dy, skip_blank=False):
        """Copy another canvas onto this one at (dx, dy)."""
        dx, dy = int(dx), int(dy)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w = min(src.w - sx0, self.w - dx0)
        h = min(src.h - sy0, self.h - dy0)
        if w <= 0 or h <= 0:
            return
        src_ch = src.ch[sy0:sy0 + h, sx0:sx0 + w]
        sfg = src.fg[sy0:sy0 + h, sx0:sx0 + w]
        sbg = src.bg[sy0:sy0 + h, sx0:sx0 + w]
        if skip_blank:
            m = (src_ch != " ") | (_max3(sbg) > _F32(0.004))
            dch = self.ch[dy0:dy0 + h, dx0:dx0 + w]
            dch[m] = src_ch[m]
            self.fg[dy0:dy0 + h, dx0:dx0 + w][m] = sfg[m]
            self.bg[dy0:dy0 + h, dx0:dx0 + w][m] = sbg[m]
        else:
            self.ch[dy0:dy0 + h, dx0:dx0 + w] = src_ch
            self.fg[dy0:dy0 + h, dx0:dx0 + w] = sfg
            self.bg[dy0:dy0 + h, dx0:dx0 + w] = sbg

    def box(self, x, y, w, h, fg, bg=None, style="round", title="", title_fg=None):
        tl, tr, bl, br, hz, vt = _BOX_STYLES.get(style, "╭╮╰╯─│")
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w < 2 or h < 2:
            return
        if bg is not None:
            self.fill(x, y, w, h, " ", None, bg)
        hz_run = hz * (w - 2)
        self.text(x, y, tl + hz_run + tr, fg)
        self.text(x, y + h - 1, bl + hz_run + br, fg)
        y0v = max(0, y + 1)
        y1v = min(self.h, y + h - 1)
        if y0v < y1v:
            if 0 <= x < self.w:
                self.ch[y0v:y1v, x] = vt
                self.fg[y0v:y1v, x] = fg
            xr = x + w - 1
            if 0 <= xr < self.w:
                self.ch[y0v:y1v, xr] = vt
                self.fg[y0v:y1v, xr] = fg
        if title and w > 6:
            t = f" {title} "
            if len(t) > w - 4:
                t = f" {str(title)[:max(1, w - 7)]}… "
            self.text(x + 2, y, t, title_fg or fg)

    def draw_portrait(self, x, y, pixels, bg=None):
        """Blit an RGBA (ph, pw, 4) or RGB (ph, pw, 3) sprite using half-blocks."""
        px = pixels if (type(pixels) is np.ndarray and pixels.dtype == _F32) else np.asarray(pixels, _F32)
        if px.ndim != 3 or px.shape[0] < 2 or px.shape[1] < 1:
            return
        ph = (px.shape[0] // 2) * 2
        px = px[:ph]
        top, bot = px[0::2], px[1::2]
        h, w = top.shape[:2]
        x, y = int(x), int(y)
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        cw = min(w - sx0, self.w - dx0)
        ch = min(h - sy0, self.h - dy0)
        if cw <= 0 or ch <= 0:
            return
        top = top[sy0:sy0 + ch, sx0:sx0 + cw]
        bot = bot[sy0:sy0 + ch, sx0:sx0 + cw]
        top_rgb = np.clip(top[..., :3], _F32_ZERO, _F32_ONE)
        bot_rgb = np.clip(bot[..., :3], _F32_ZERO, _F32_ONE)
        if px.shape[2] < 4:
            self.ch[dy0:dy0 + ch, dx0:dx0 + cw] = "▀"
            self.fg[dy0:dy0 + ch, dx0:dx0 + cw] = top_rgb
            self.bg[dy0:dy0 + ch, dx0:dx0 + cw] = bot_rgb
            return
        ta = top[..., 3] > _F32_HALF
        ba = bot[..., 3] > _F32_HALF
        if bg is None:
            bgc = self.bg[dy0:dy0 + ch, dx0:dx0 + cw]
        else:
            bgc = np.broadcast_to(np.asarray(bg, _F32), (ch, cw, 3))
        glyphs = np.where(ta, "▀", np.where(ba, "▄", " "))
        fg = np.where(ta[..., None], top_rgb, np.where(ba[..., None], bot_rgb, _F32_ZERO))
        bgo = np.where((ta & ba)[..., None], bot_rgb, bgc)
        self.ch[dy0:dy0 + ch, dx0:dx0 + cw] = glyphs
        self.fg[dy0:dy0 + ch, dx0:dx0 + cw] = fg
        self.bg[dy0:dy0 + ch, dx0:dx0 + cw] = bgo

    # -- pixel blitting ------------------------------------------------------
    def blit_pixels(self, rgb, mode="ascii", ramp=DEFAULT_RAMP, bgfill=0.14, gamma=0.95,
                    floor=0.04, edges=False, x=0, y=0):
        """Blit an RGB float image of shape (2*rows, cols, 3) at cell (x, y)."""
        img = rgb if (type(rgb) is np.ndarray and rgb.dtype == _F32) else np.asarray(rgb, _F32)
        if img.ndim != 3 or img.shape[0] < 2 or img.shape[1] < 1 or img.shape[2] < 3:
            return
        rows, cols = img.shape[0] // 2, img.shape[1]
        x, y = int(x), int(y)
        sx0, sy0 = max(0, -x), max(0, -y)
        dx0, dy0 = max(0, x), max(0, y)
        w = min(cols - sx0, self.w - dx0)
        h = min(rows - sy0, self.h - dy0)
        if w <= 0 or h <= 0:
            return
        sub = img[2 * sy0:2 * (sy0 + h), sx0:sx0 + w, :3]
        top = np.clip(sub[0::2], _F32_ZERO, _F32_ONE)
        bot = np.clip(sub[1::2], _F32_ZERO, _F32_ONE)
        dch = self.ch[dy0:dy0 + h, dx0:dx0 + w]
        dfg = self.fg[dy0:dy0 + h, dx0:dx0 + w]
        dbg = self.bg[dy0:dy0 + h, dx0:dx0 + w]
        if mode == "blocks":
            thr = _F32(0.012)
            same = (
                (np.abs(top[..., 0] - bot[..., 0]) < thr)
                & (np.abs(top[..., 1] - bot[..., 1]) < thr)
                & (np.abs(top[..., 2] - bot[..., 2]) < thr)
            )
            dch.fill("▀")
            dch[same] = " "
            dfg[:] = top
            dbg[:] = bot
            return
        c = (top + bot) * _F32_HALF
        m = _max3(c)
        lum = c @ _LUMA
        raw = _F32(0.55) * lum + _F32(0.45) * m
        np.clip(raw, _F32_ZERO, _F32_ONE, out=raw)
        # Black point: dark areas become blank cells retaining smooth bg colour
        fl = max(0.0, min(0.95, float(floor)))
        vn = (raw - _F32(fl)) * _F32(1.0 / max(1e-6, 1.0 - fl))
        np.clip(vn, _F32_ZERO, _F32_ONE, out=vn)
        g = float(gamma)
        if abs(g - 1.0) < 1e-4:
            v = vn
        else:
            v = _gamma_lut(g)[(vn * _LUT_SCALE + _F32_HALF).astype(np.int32)]
        ra = _ramp_array(ramp)
        n_ra = len(ra) - 1
        idx = (v * _F32(n_ra) + _F32_HALF).astype(np.int32)
        np.minimum(idx, n_ra, out=idx)
        dch[:] = ra[idx]
        edge_thresh = 0.38 if edges is True else (0.0 if edges is False or edges is None else float(edges))
        if edge_thresh > 0.0 and h > 2 and w > 2:
            L = np.pad(v, 1, mode="edge")
            gx = (L[1:-1, 2:] - L[1:-1, :-2]) * _F32(2.0) + (L[:-2, 2:] - L[:-2, :-2]) + (L[2:, 2:] - L[2:, :-2])
            gy = ((L[2:, 1:-1] - L[:-2, 1:-1]) * _F32(2.0) + (L[2:, :-2] - L[:-2, :-2]) + (L[2:, 2:] - L[:-2, 2:])) * _F32_HALF
            mag2 = gx * gx + gy * gy
            edge = (mag2 > _F32(edge_thresh * edge_thresh)) & (v > _F32(0.12)) & (v < _F32(0.88))
            if edge.any():
                ey, ex = edge.nonzero()
                gxe, gye = gx[ey, ex], gy[ey, ex]
                ax, ay = np.abs(gxe), np.abs(gye)
                eg = np.where(ay > ax * _F32(1.9), "-", np.where(ax > ay * _F32(1.9), "|",
                              np.where(gxe * gye > _F32_ZERO, "/", "\\")))
                dch[ey, ex] = eg
        b_idx = (m * _LUT_SCALE + _F32_HALF).astype(np.int32)
        boost = np.where(m > _F32(1e-4), _BOOST_LUT[b_idx], _F32_ZERO)[..., None]
        np.multiply(c, boost, out=dfg)
        np.clip(dfg, _F32_ZERO, _F32_ONE, out=dfg)
        keep = (raw - _F32(fl * 0.6)) * _F32(1.0 / (fl * 1.6 + 1e-6))
        np.clip(keep, _F32_ZERO, _F32_ONE, out=keep)
        bf = _F32(bgfill)
        scale_bg = (bf + (_F32_ONE - bf) * (_F32_ONE - keep))[..., None]
        np.multiply(c, scale_bg, out=dbg)
        np.clip(dbg, _F32_ZERO, _F32_ONE, out=dbg)


# -- Vectorized truecolor ANSI encoder tables (~310 KB total, zero dicts) ----
def _pack_bytes_u32(strings, n_u32: int) -> np.ndarray:
    buf = np.zeros((len(strings), n_u32 * 4), np.uint8)
    for i, s in enumerate(strings):
        b = s.encode("ascii")
        buf[i, :len(b)] = np.frombuffer(b, np.uint8)
    arr = buf.view(np.uint32).copy()
    return arr.ravel() if n_u32 == 1 else arr


def _pack_bytes_u64(strings) -> np.ndarray:
    buf = np.zeros((len(strings), 8), np.uint8)
    for i, s in enumerate(strings):
        b = s.encode("ascii")
        buf[i, :len(b)] = np.frombuffer(b, np.uint8)
    return buf.view(np.uint64).ravel().copy()


_ENC_BG_PREF4 = _pack_bytes_u32(["\x1b[48"], 1)[0]
_ENC_BG_R = _pack_bytes_u64([f";2;{r * 2};" for r in range(128)])
_ENC_GB = _pack_bytes_u64([f"{g * 2};{b * 2}m" for g in range(128) for b in range(128)])
_ENC_FG_PREF = _pack_bytes_u64(["\x1b[38;2;"])[0]
_ENC_RG = _pack_bytes_u64([f"{r * 2};{g * 2};" for r in range(128) for g in range(128)])
_ENC_B = _pack_bytes_u32([f"{b * 2}m" for b in range(128)], 1)
_ENC_ROW_CUP = _pack_bytes_u64([f"\x1b[{y + 1};" for y in range(1024)])
_ENC_COL_CUP = _pack_bytes_u32([f"{x + 1}H" for x in range(999)], 1)
_ENC_ASCII_U32 = _pack_bytes_u32([chr(i) if 32 <= i < 127 else " " for i in range(128)], 1)
_ENC_BMP_LIMIT = 0x2800
_ENC_BMP_U32: np.ndarray | None = None
_ENC_EXTRA_CH: dict[int, int] = {}
_ENC_BYTEORDER = sys.byteorder


def _get_bmp_u32() -> np.ndarray:
    global _ENC_BMP_U32
    if _ENC_BMP_U32 is None:
        tbl = np.empty(_ENC_BMP_LIMIT, np.uint32)
        tbl[:128] = _ENC_ASCII_U32
        sp = int(_ENC_ASCII_U32[32])
        tbl[128:0xA0] = sp
        bo = _ENC_BYTEORDER
        for cp in range(0xA0, _ENC_BMP_LIMIT):
            b = chr(cp).encode("utf-8")
            tbl[cp] = int.from_bytes(b.ljust(4, b"\x00"), bo)
        _ENC_BMP_U32 = tbl
    return _ENC_BMP_U32


def _ensure_row_cup(h: int) -> np.ndarray:
    global _ENC_ROW_CUP
    if h > len(_ENC_ROW_CUP):
        _ENC_ROW_CUP = _pack_bytes_u64([f"\x1b[{y + 1};" for y in range(max(h, len(_ENC_ROW_CUP) * 2))])
    return _ENC_ROW_CUP


class AnsiEncoder:
    """Turns a Canvas into the minimal 24-bit ANSI escape stream since the last frame."""

    def __init__(self, heal=True):
        self.prev = None
        self._fgc = {}
        self._bgc = {}
        self.heal = heal       # repaint one row per frame so terminal glitches self-correct
        self._heal_row = 0
        self._buf = None
        self._ftmp = None
        self._fu8 = None
        self._bu8 = None
        self._grid_shape = None
        self._full_yy = None
        self._full_xx = None
        self._full_cup = None

    def invalidate(self):
        self.prev = None

    def _encode_wide_fallback(self, ch_u32, fgp, bgp, changed, full: bool) -> str:
        """Fallback for rare terminals with width >= 1000 columns."""
        parts = ["\x1b[?2026h"]
        if full:
            parts.append("\x1b[0m\x1b[2J")
        rows = changed.any(axis=1).nonzero()[0]
        if len(rows) == 0:
            return ""
        ap = parts.append
        cur_f = cur_b = -1
        for y in rows.tolist():
            cols = changed[y].nonzero()[0].tolist()
            chs = ch_u32[y].tolist()
            fr = fgp[y].tolist()
            br = bgp[y].tolist()
            nextx = -100
            for x in cols:
                if x != nextx:
                    gap = x - nextx
                    if 0 < gap <= 3:
                        xs = range(nextx, x + 1)
                    else:
                        ap(f"\x1b[{y + 1};{x + 1}H")
                        xs = (x,)
                else:
                    xs = (x,)
                for gx in xs:
                    b = br[gx]
                    if b != cur_b:
                        ap(f"\x1b[48;2;{(b >> 14) * 2};{((b >> 7) & 127) * 2};{(b & 127) * 2}m")
                        cur_b = b
                    c = chs[gx]
                    if c != 32:
                        f = fr[gx]
                        if f != cur_f:
                            ap(f"\x1b[38;2;{(f >> 14) * 2};{((f >> 7) & 127) * 2};{(f & 127) * 2}m")
                            cur_f = f
                    ap(chr(c))
                nextx = x + 1
        ap("\x1b[?2026l")
        return "".join(parts)

    def encode(self, cv, gain=1.0, heal=None):
        fg, bg = cv.fg, cv.bg
        H, W = fg.shape[0], fg.shape[1]
        if self._ftmp is None or self._ftmp.shape != fg.shape:
            self._ftmp = np.empty(fg.shape, _F32)
            self._fu8 = np.empty(fg.shape, np.uint8)
            self._bu8 = np.empty(fg.shape, np.uint8)
        ftmp = self._ftmp
        f8 = self._fu8
        b8 = self._bu8
        f_scale = _F32(255.0 * gain) if gain != 1.0 else _F32_255
        np.multiply(fg, f_scale, out=ftmp)
        ftmp += _F32_HALF
        np.clip(ftmp, _F32_ZERO, _F32_255, out=ftmp)
        np.copyto(f8, ftmp, casting="unsafe")
        f8 >>= 1
        np.multiply(bg, f_scale, out=ftmp)
        ftmp += _F32_HALF
        np.clip(ftmp, _F32_ZERO, _F32_255, out=ftmp)
        np.copyto(b8, ftmp, casting="unsafe")
        b8 >>= 1

        # 21-bit packed 7-bit-per-channel RGB: (r7 << 14) | (g7 << 7) | b7
        fgp = (f8[..., 0].astype(np.uint32) << np.uint32(14)) | (f8[..., 1].astype(np.uint32) << np.uint32(7)) | f8[..., 2]
        bgp = (b8[..., 0].astype(np.uint32) << np.uint32(14)) | (b8[..., 1].astype(np.uint32) << np.uint32(7)) | b8[..., 2]

        ch_u32 = cv.ch.view("<u4")
        # Strip C0, DEL, C1 control characters and lone surrogates so rogue text never executes terminal commands.
        bad = (ch_u32 < 32) | ((ch_u32 >= 0x7F) & (ch_u32 <= 0x9F)) | ((ch_u32 >= 0xD800) & (ch_u32 <= 0xDFFF))
        if bad.any():
            ch_u32 = np.where(bad, np.uint32(32), ch_u32)

        prev = self.prev
        full = prev is None or prev[0].shape != ch_u32.shape
        do_heal = self.heal if heal is None else bool(heal)
        if full:
            self.prev = (ch_u32.copy(), fgp, bgp)
            M = H * W
            if M == 0:
                return ""
            if W >= 1000:
                return self._encode_wide_fallback(ch_u32, fgp, bgp, np.ones((H, W), bool), True)
            if self._grid_shape != (H, W):
                self._grid_shape = (H, W)
                self._full_yy = np.repeat(np.arange(H, dtype=np.int32), W)
                self._full_xx = np.tile(np.arange(W, dtype=np.int32), H)
                self._full_cup = np.arange(0, M, W, dtype=np.int32)
            yy = self._full_yy
            xx = self._full_xx
            cup_idx = self._full_cup
            c_em = ch_u32.ravel()
            fg_em = fgp.ravel()
            bg_em = bgp.ravel()
        else:
            pch, pfg, pbg = prev
            changed = (ch_u32 != pch) | (bgp != pbg) | ((fgp != pfg) & (ch_u32 != 32))
            if do_heal and H:
                self._heal_row = (self._heal_row + 1) % H
                changed[self._heal_row] = True
            self.prev = (ch_u32.copy(), fgp, bgp)
            if not changed.any():
                return ""
            if W >= 1000:
                return self._encode_wide_fallback(ch_u32, fgp, bgp, changed, False)
            # Bridge runs of 1..3 unchanged cells between changed cells on the same row.
            emit = changed.copy()
            if W >= 3:
                emit[:, 1:-1] |= changed[:, :-2] & changed[:, 2:]
            if W >= 4:
                g2 = changed[:, :-3] & changed[:, 3:]
                emit[:, 1:-2] |= g2
                emit[:, 2:-1] |= g2
            if W >= 5:
                g3 = changed[:, :-4] & changed[:, 4:]
                emit[:, 1:-3] |= g3
                emit[:, 2:-2] |= g3
                emit[:, 3:-1] |= g3
            yy, xx = emit.nonzero()
            M = len(yy)
            c_em = ch_u32[yy, xx]
            fg_em = fgp[yy, xx]
            bg_em = bgp[yy, xx]
            need_cup = xx == 0
            nzx = ~need_cup
            if nzx.any():
                need_cup[nzx] = ~emit[yy[nzx], xx[nzx] - 1]
            cup_idx = need_cup.nonzero()[0]

        # Fixed 56-byte (14 uint32 / 7 uint64) aligned slot per emitted cell, zero padding:
        #   u64[0]: \x1b[YYYY;   u32[2]: XXXH      u32[3]: \x1b[48
        #   u64[2]: ;2;RRR;      u64[3]: GGG;BBBm
        #   u64[4]: \x1b[38;2;   u64[5]: RRR;GGG;  u32[12]: BBBm   u32[13]: UTF-8 char
        buf = self._buf
        if buf is None or buf.shape[0] < M:
            buf = np.zeros((max(M, 8192), 14), np.uint32)
            self._buf = buf
        out32 = buf[:M]
        out32.fill(0)
        out64 = out32.view(np.uint64)

        if len(cup_idx):
            row_cup = _ensure_row_cup(H)
            out64[cup_idx, 0] = row_cup[yy[cup_idx]]
            out32[cup_idx, 2] = _ENC_COL_CUP[xx[cup_idx]]

        # Background colour transitions
        chg_bg = np.empty(M, bool)
        chg_bg[0] = True
        if M > 1:
            chg_bg[1:] = bg_em[1:] != bg_em[:-1]
        bi = chg_bg.nonzero()[0]
        bv = bg_em[bi]
        out32[bi, 3] = _ENC_BG_PREF4
        out64[bi, 2] = _ENC_BG_R[bv >> np.uint32(14)]
        out64[bi, 3] = _ENC_GB[bv & np.uint32(0x3FFF)]

        # Foreground colour transitions (non-space cells only, matching terminal state)
        ns = (c_em != 32).nonzero()[0]
        if len(ns):
            fg_ns = fg_em[ns]
            chg_fg = np.empty(len(ns), bool)
            chg_fg[0] = True
            if len(ns) > 1:
                chg_fg[1:] = fg_ns[1:] != fg_ns[:-1]
            fi = ns[chg_fg]
            fv = fg_em[fi]
            out64[fi, 4] = _ENC_FG_PREF
            out64[fi, 5] = _ENC_RG[fv >> np.uint32(7)]
            out32[fi, 12] = _ENC_B[fv & np.uint32(0x7F)]

        # UTF-8 glyphs
        c_max = int(c_em.max())
        if c_max < 128:
            out32[:, 13] = _ENC_ASCII_U32[c_em]
        elif c_max < _ENC_BMP_LIMIT:
            out32[:, 13] = _get_bmp_u32()[c_em]
        else:
            bmp = _get_bmp_u32()
            hi = c_em >= _ENC_BMP_LIMIT
            lo = ~hi
            if lo.any():
                out32[lo, 13] = bmp[c_em[lo]]
            hi_idx = hi.nonzero()[0]
            hi_c = c_em[hi_idx]
            bo = _ENC_BYTEORDER
            if len(_ENC_EXTRA_CH) > 4096:
                _ENC_EXTRA_CH.clear()
            vals = np.empty(len(hi_idx), np.uint32)
            for k, cp in enumerate(hi_c.tolist()):
                v = _ENC_EXTRA_CH.get(cp)
                if v is None:
                    b = chr(cp).encode("utf-8", "replace")[:4]
                    v = int.from_bytes(b.ljust(4, b"\x00"), bo)
                    _ENC_EXTRA_CH[cp] = v
                vals[k] = v
            out32[hi_idx, 13] = vals

        b8v = out32.view(np.uint8).ravel()
        body = b8v[b8v != 0].tobytes().decode("utf-8")
        if full:
            return "\x1b[?2026h\x1b[0m\x1b[2J" + body + "\x1b[?2026l"
        return "\x1b[?2026h" + body + "\x1b[?2026l"


# -- PNG snapshots (development / sharing) ---------------------------------
_FONT_CANDIDATES = [
    "/usr/share/fonts/hack/Hack-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/TTF/Hack-Regular.ttf",
    "/usr/share/fonts/truetype/hack/Hack-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/dejavu/DejaVuSansMono.ttf",
]
_FALLBACK_CANDIDATES = [
    "/usr/share/fonts/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols2-Regular.ttf",
    "/usr/share/fonts/noto/NotoSansSymbols-Regular.ttf",
]
_FONT_CACHE: dict[int, list] = {}


def _load_png_fonts(font_size: int):
    fonts = _FONT_CACHE.get(font_size)
    if fonts is None:
        from PIL import ImageFont
        fonts = [ImageFont.truetype(p, font_size) for p in _FONT_CANDIDATES if os.path.exists(p)][:1]
        fonts += [ImageFont.truetype(p, font_size) for p in _FALLBACK_CANDIDATES if os.path.exists(p)]
        if not fonts:
            fonts = [ImageFont.load_default()]
        if len(_FONT_CACHE) > 8:
            _FONT_CACHE.clear()
        _FONT_CACHE[font_size] = fonts
    return fonts


def save_png(cv, path, font_size=16, gain=1.0):
    from PIL import Image, ImageDraw

    fonts = _load_png_fonts(font_size)
    cw = max(1, round(fonts[0].getlength("M")))
    chh = cw * 2
    f8 = np.clip(cv.fg * _F32(gain * 255.0) + _F32_HALF, _F32_ZERO, _F32_255).astype(np.uint8)
    b8 = np.clip(cv.bg * _F32(gain * 255.0) + _F32_HALF, _F32_ZERO, _F32_255).astype(np.uint8)
    ch = cv.ch
    half = chh // 2
    # Vectorized half-block & full-block fill (zero Python per-cell loop)
    top_is_fg = (ch == "▀") | (ch == "█")
    bot_is_fg = (ch == "▄") | (ch == "█")
    top_rgb = np.where(top_is_fg[..., None], f8, b8)
    bot_rgb = np.where(bot_is_fg[..., None], f8, b8)
    pix_rows = np.empty((cv.h, chh, cv.w, 3), np.uint8)
    pix_rows[:, :half, :, :] = top_rgb[:, None, :, :]
    pix_rows[:, half:, :, :] = bot_rgb[:, None, :, :]
    pix = pix_rows.reshape(cv.h * chh, cv.w, 3).repeat(cw, 1)
    im = Image.fromarray(pix, "RGB")
    ch_u32 = ch.view("<u4")
    # Only draw non-block, non-space printable glyphs
    draw_mask = (
        (ch_u32 > 32)
        & ~((ch_u32 >= 0x7F) & (ch_u32 <= 0x9F))
        & (ch_u32 != 0x2580)
        & (ch_u32 != 0x2584)
        & (ch_u32 != 0x2588)
    )
    if draw_mask.any():
        dr = ImageDraw.Draw(im)
        glyph_ok = {}
        y_off = (chh - font_size) // 2 - 1
        ys, xs = draw_mask.nonzero()
        for yy, xx in zip(ys.tolist(), xs.tolist()):
            c = ch[yy, xx]
            font = glyph_ok.get(c)
            if font is None:
                oc = ord(c)
                font = fonts[0]
                if oc > 0x2400 and len(fonts) > 1:
                    font = fonts[1] if oc < 0x2600 else fonts[-1]
                glyph_ok[c] = font
            r, g, b = f8[yy, xx]
            dr.text((xx * cw, yy * chh + y_off), c, fill=(int(r), int(g), int(b)), font=font)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    im.save(path)
    return path
