# SPDX-License-Identifier: AGPL-3.0-or-later
"""DJ Gemma-chan Rave — flagship procedural breakbeat club visual scene.

Renders DJ Gemma-chan (faithful to StasisKit's iconic beret, 4-color Google
emblem, glossy cyan hair, and expressive face) spinning twin turntables behind
a glowing DJ booth backed by a towering 16-band LED equalizer wall, flexing
subwoofer speaker stacks, sweeping stereo-reactive club lasers, drop strobes,
and a bouncing foreground rave crowd.
"""

from __future__ import annotations

import math
import numpy as np

from .base import Scene


# ---------------------------------------------------------------------------
# Color & SDF helpers (pure vectorized float32 NumPy)
# ---------------------------------------------------------------------------

def _hex(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array(
        [int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0],
        dtype=np.float32,
    )


def _aa(dist: np.ndarray, px_scale: float) -> np.ndarray:
    """Smooth anti-aliased alpha mask for signed distance <= 0."""
    return np.clip(0.5 - dist / max(px_scale, 1e-4), 0.0, 1.0).astype(np.float32)


def _blend(dst: np.ndarray, col: np.ndarray, alpha: np.ndarray) -> None:
    """In-place alpha-blend RGB color (shape (3,) or (H,W,3)) onto dst."""
    a = alpha[..., None]
    dst *= (1.0 - a)
    dst += col * a


def _sd_capsule(
    x: np.ndarray,
    y: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    r: float,
) -> np.ndarray:
    dx = bx - ax
    dy = by - ay
    denom = dx * dx + dy * dy + 1e-8
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / denom, 0.0, 1.0)
    px = x - (ax + dx * t)
    py = y - (ay + dy * t)
    return np.hypot(px, py) - r


def _sd_box(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    rad: float = 0.0,
) -> np.ndarray:
    qx = np.abs(x - cx) - (hx - rad)
    qy = np.abs(y - cy) - (hy - rad)
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inn = np.minimum(np.maximum(qx, qy), 0.0)
    return out + inn - rad


def _sd_ellipse(
    x: np.ndarray,
    y: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
) -> np.ndarray:
    dx = (x - cx) / max(rx, 1e-4)
    dy = (y - cy) / max(ry, 1e-4)
    k = np.hypot(dx, dy)
    return (k - 1.0) * min(rx, ry)


# Faithful StasisKit Gemma-chan palette (from gemma.toml)
_C_OUTLINE = _hex("#4a2a33")
_C_BERET = _hex("#3a3e4d")
_C_BERET_HI = _hex("#575d73")
_C_BERET_DK = _hex("#252834")
_C_WHITE = _hex("#ffffff")
_C_COLLAR = _hex("#e0e5f2")
_C_PIN_R = _hex("#ea4335")
_C_PIN_Y = _hex("#fbbc05")
_C_PIN_G = _hex("#34a853")
_C_PIN_B = _hex("#4285f4")
_C_HAIR = _hex("#8ad4ff")
_C_HAIR_HI = _hex("#c6eeff")
_C_HAIR_SH = _hex("#58a8e4")
_C_ACCENT = _hex("#7cd4ff")
_C_ACCENT2 = _hex("#ff9ec4")
_C_SKIN = _hex("#fff5f0")
_C_SKIN_SH = _hex("#f1d7ce")
_C_BLUSH = _hex("#ffb4bc")
_C_EYE_DK = _hex("#3b2028")
_C_MOUTH_LINE = _hex("#8e4a58")
_C_MOUTH_HI = _hex("#e07284")
_C_MOUTH_DK = _hex("#8f3246")

# Variant club themes
_VARIANTS = {
    "warehouse": {
        "sky_top": _hex("#050611"),
        "sky_bot": _hex("#160b28"),
        "haze": _hex("#2a1148"),
        "laser_l": _hex("#00f0ff"),
        "laser_r": _hex("#ff2a9d"),
        "laser_c": _hex("#5cff78"),
        "eq_lo": _hex("#00c8ff"),
        "eq_mid": _hex("#9b4dff"),
        "eq_hi": _hex("#ff3ea5"),
        "eq_peak": _hex("#ffffff"),
        "booth_trim": _hex("#38f2ff"),
        "booth_trim2": _hex("#ff4db8"),
        "strobe": _hex("#d8f6ff"),
        "rim": _hex("#5ce8ff"),
        "crowd_rim": _hex("#ff45b0"),
    },
    "cyberpunk": {
        "sky_top": _hex("#060314"),
        "sky_bot": _hex("#1f0836"),
        "haze": _hex("#400e5c"),
        "laser_l": _hex("#38f2ff"),
        "laser_r": _hex("#ff5cd6"),
        "laser_c": _hex("#ffbe2e"),
        "eq_lo": _hex("#1ee6ff"),
        "eq_mid": _hex("#ff44cc"),
        "eq_hi": _hex("#ffcf40"),
        "eq_peak": _hex("#fff8d6"),
        "booth_trim": _hex("#ff5cd6"),
        "booth_trim2": _hex("#38f2ff"),
        "strobe": _hex("#ffe8ff"),
        "rim": _hex("#ff72e1"),
        "crowd_rim": _hex("#38f2ff"),
    },
    "sunset_fest": {
        "sky_top": _hex("#170a2e"),
        "sky_bot": _hex("#5e1c3b"),
        "haze": _hex("#a83c32"),
        "laser_l": _hex("#ff9e3b"),
        "laser_r": _hex("#2ef2e2"),
        "laser_c": _hex("#ff4f8b"),
        "eq_lo": _hex("#2ce6d8"),
        "eq_mid": _hex("#ff5588"),
        "eq_hi": _hex("#ffca4a"),
        "eq_peak": _hex("#fff9e6"),
        "booth_trim": _hex("#ffaa44"),
        "booth_trim2": _hex("#3ef0e4"),
        "strobe": _hex("#fff0d4"),
        "rim": _hex("#ffb866"),
        "crowd_rim": _hex("#ff6a8a"),
    },
}


class RaveScene(Scene):
    key = "rave"
    title = "DJ Gemma-chan Rave"
    subtitle = "Twin decks, club lasers & breakbeat rave"
    default_genre = "jungle"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.16
    gamma = 0.88
    floor = 0.045
    edges = False
    variants = ("warehouse", "cyberpunk", "sunset_fest")
    variant_labels = ("Warehouse", "Cyberpunk", "Sunset Fest")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._grid_shape: tuple[int, int] = (0, 0)
        self._xn: np.ndarray | None = None
        self._yn: np.ndarray | None = None
        self._aspect: float = 1.6

        # Smooth animation state
        self._vinyl_angle: float = 0.0
        self._laser_snap: float = 0.0
        self._laser_seed_angle: float = 0.25
        self._last_snare_hits: int = -1
        self._last_kick_hits: int = -1
        self._shock_phase: float = 1.0
        self._wink_timer: float = 0.0
        self._blink_timer: float = 2.6
        self._strobe_env: float = 0.0
        self._hand_fader: float = 0.0
        self._hype_arm: float = 0.0
        self._energy_bar: float = 0.0  # energy averaged over about a bar: drop-like passages, not single kicks
        self._energy_high: bool = False
        self._drop_flash: float = 0.0

        # Pre-generate deterministic crowd silhouettes (26 crowd heads/arms)
        rng = np.random.default_rng(707)
        n_crowd = 26
        self._crowd_x = np.linspace(-1.75, 1.75, n_crowd).astype(np.float32) + rng.uniform(
            -0.05, 0.05, n_crowd
        ).astype(np.float32)
        self._crowd_depth = rng.uniform(0.0, 1.0, n_crowd).astype(np.float32)
        self._crowd_phase = rng.uniform(0.0, math.tau, n_crowd).astype(np.float32)
        self._crowd_arm_l = rng.uniform(0.3, 1.0, n_crowd).astype(np.float32)
        self._crowd_arm_r = rng.uniform(0.3, 1.0, n_crowd).astype(np.float32)
        self._crowd_glow = rng.choice([0, 1, 2, 3], size=n_crowd, p=[0.45, 0.2, 0.2, 0.15])

    def _ensure_grid(self, H: int, W: int) -> tuple[np.ndarray, np.ndarray, float]:
        if self._grid_shape != (H, W):
            self._grid_shape = (H, W)
            aspect = float(W) / max(float(H), 1.0)
            self._aspect = aspect
            ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
            xs = np.linspace(-aspect, aspect, W, dtype=np.float32)
            self._yn, self._xn = np.meshgrid(ys, xs, indexing="ij")
        return self._xn, self._yn, self._aspect

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 24 or self.h < 12:
            return None
        # Protect Gemma-chan's face, hair, and twin DJ decks in the center
        cx0 = int(self.w * 0.28)
        cy0 = int(self.h * 0.14)
        cw = max(12, int(self.w * 0.44))
        ch = max(6, int(self.h * 0.58))
        return (cx0, cy0, cw, ch)

    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt
        if telem is None:
            return

        # Vinyl deck rotation synced to break_speed & break_reversed
        direction = -1.0 if getattr(telem, "break_reversed", False) else 1.0
        spd = float(getattr(telem, "break_speed", 1.0))
        self._vinyl_angle = (self._vinyl_angle + dt * 3.8 * max(0.25, abs(spd)) * direction) % math.tau

        # Snare/FX laser snap + playful wink trigger
        snare_hits = int(getattr(telem, "snare_hits", 0))
        snare_env = float(getattr(telem, "snare_env", 0.0))
        fx_env = float(getattr(telem, "fx_env", 0.0))
        if self._last_snare_hits >= 0 and snare_hits != self._last_snare_hits:
            self._laser_snap = 1.0
            self._laser_seed_angle = ((snare_hits * 1.6180339) % 1.0) * 0.85 + 0.15
            if snare_hits % 4 == 0:
                self._wink_timer = 0.28
        self._last_snare_hits = snare_hits
        self._laser_snap = max(0.0, self._laser_snap - dt * 4.5)
        if fx_env > 0.65 and self._wink_timer <= 0.0:
            self._wink_timer = 0.24
        self._wink_timer = max(0.0, self._wink_timer - dt)

        # Natural blink cycle
        self._blink_timer -= dt
        if self._blink_timer <= -0.13:
            self._blink_timer = 2.4 + (math.sin(self.t * 3.1) * 0.5 + 0.5) * 2.2

        # Kick subwoofer shockwave ring
        kick_hits = int(getattr(telem, "kick_hits", 0))
        kick_env = float(getattr(telem, "kick_env", 0.0))
        if self._last_kick_hits >= 0 and kick_hits != self._last_kick_hits:
            self._shock_phase = 0.0
        elif kick_env > 0.72 and self._shock_phase > 0.45:
            self._shock_phase = 0.0
        self._last_kick_hits = kick_hits
        self._shock_phase = min(1.5, self._shock_phase + dt * 2.4)

        # Strobe & hype arm state on drops
        is_drop = bool(getattr(telem, "is_drop", False))
        energy = float(getattr(telem, "energy", 0.4))
        self._energy_bar += (energy - self._energy_bar) * min(1.0, dt / 1.4)
        # held from a passage at drop level until it has clearly fallen back, so the arms stay up through a drop
        if self._energy_bar > 0.70:
            self._energy_high = True
        elif self._energy_bar < 0.55:
            self._energy_high = False
        target_hype = 1.0 if (is_drop or self._energy_high) else 0.0
        self._hype_arm += (target_hype - self._hype_arm) * min(1.0, dt * 8.0)

        if is_drop:
            # High-energy club strobe pulse on 16th-note subdivisions
            beat_p = float(getattr(telem, "beat_phase", 0.0))
            strobe_gate = 1.0 if ((beat_p * 4.0) % 1.0) < 0.22 else 0.0
            self._strobe_env = max(self._strobe_env * math.exp(-dt * 14.0), strobe_gate * 0.85)
            self._drop_flash = min(1.0, self._drop_flash + dt * 5.0)
        else:
            self._strobe_env *= math.exp(-dt * 12.0)
            self._drop_flash = max(0.0, self._drop_flash - dt * 3.0)

        # Crossfader smoothly shifts toward active deck/slice
        slice_idx = int(getattr(telem, "break_slice_idx", 0))
        target_fader = math.sin(self.t * 1.8 + slice_idx * 0.7) * 0.75
        self._hand_fader += (target_fader - self._hand_fader) * min(1.0, dt * 10.0)

    def _variant_palette(self) -> dict[str, np.ndarray]:
        name = self.variants[self.variant % len(self.variants)]
        return _VARIANTS.get(name, _VARIANTS["warehouse"])

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H <= 0 or W <= 0:
            return px
        xn, yn, aspect = self._ensure_grid(H, W)
        px_scale = 2.2 / max(float(H), 1.0)
        pal = self._variant_palette()

        # Safely extract telemetry fields
        beat_phase = float(getattr(telem, "beat_phase", (self.t * 2.8) % 1.0)) if telem else (self.t * 2.8) % 1.0
        kick_env = float(getattr(telem, "kick_env", 0.3)) if telem else 0.3
        snare_env = float(getattr(telem, "snare_env", 0.2)) if telem else 0.2
        hat_env = float(getattr(telem, "hat_env", 0.2)) if telem else 0.2
        sub_env = float(getattr(telem, "sub_env", 0.35)) if telem else 0.35
        pad_env = float(getattr(telem, "pad_env", 0.3)) if telem else 0.3
        fx_env = float(getattr(telem, "fx_env", 0.1)) if telem else 0.1
        energy = float(getattr(telem, "energy", 0.5)) if telem else 0.5
        stereo_w = float(getattr(telem, "stereo_width", 0.45)) if telem else 0.45
        l_rms = float(getattr(telem, "l_rms", 0.45)) if telem else 0.45
        r_rms = float(getattr(telem, "r_rms", 0.45)) if telem else 0.45
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem else False

        fft_bands = getattr(telem, "fft_bands", None) if telem else None
        if fft_bands is None or len(fft_bands) < 16:
            fft_bands = np.full(16, 0.35, dtype=np.float32)
        else:
            fft_bands = np.asarray(fft_bands[:16], dtype=np.float32)

        fft_peaks = getattr(telem, "fft_peaks", None) if telem else None
        if fft_peaks is None or len(fft_peaks) < 16:
            fft_peaks = np.clip(fft_bands + 0.12, 0.0, 1.0)
        else:
            fft_peaks = np.asarray(fft_peaks[:16], dtype=np.float32)

        waveform = getattr(telem, "waveform", None) if telem else None
        if waveform is None or len(waveform) < 8:
            waveform = np.zeros(64, dtype=np.float32)
        else:
            waveform = np.asarray(waveform, dtype=np.float32)

        # Beat bounce curve: snappy upward bounce right on beat 0
        beat_bounce = math.exp(-beat_phase * 5.0) * (0.45 + 0.55 * kick_env)
        head_bob = -0.032 * beat_bounce + 0.012 * math.sin(beat_phase * math.tau)
        hair_sway = math.sin(self.t * 4.5 + beat_phase * math.tau) * (0.018 + 0.024 * energy)

        # ------------------------------------------------------------------
        # 1. Club backdrop & atmospheric fog/haze
        # ------------------------------------------------------------------
        vgrad = np.clip((yn + 1.0) * 0.5, 0.0, 1.0)[..., None]
        px[:] = pal["sky_top"] * (1.0 - vgrad) + pal["sky_bot"] * vgrad

        # Sunset fest horizon glow or cyberpunk neon perspective grid behind booth
        vname = self.variants[self.variant % len(self.variants)]
        if vname == "sunset_fest":
            sun_d = np.hypot(xn, (yn + 0.05) * 1.15)
            sun_glow = np.exp(-sun_d * sun_d * 2.4)[..., None]
            px += pal["haze"] * sun_glow * (0.42 + 0.25 * pad_env)
        elif vname == "cyberpunk":
            # Faint synth backwall grid
            gx = np.abs(((xn * 4.5 + 0.5) % 1.0) - 0.5)
            gy = np.abs(((yn * 4.5 + 0.5) % 1.0) - 0.5)
            grid_line = ((gx < 0.035) | (gy < 0.035)).astype(np.float32) * np.clip(0.35 - yn, 0.0, 1.0)
            px += pal["booth_trim"] * grid_line[..., None] * (0.08 + 0.06 * pad_env)

        # Atmospheric radial stage haze behind Gemma-chan
        center_r2 = xn * xn * 0.55 + (yn + 0.12) ** 2
        haze_amt = (0.30 + 0.35 * pad_env + 0.28 * energy) * np.exp(-center_r2 * 1.55)
        px += pal["haze"] * haze_amt[..., None]

        # ------------------------------------------------------------------
        # 2. Towering 16-Band LED Equalizer Wall
        # ------------------------------------------------------------------
        eq_half_w = min(aspect * 0.80, 1.04)
        eq_top = -0.80
        eq_bot = 0.28
        in_eq_x = (xn >= -eq_half_w) & (xn <= eq_half_w)
        in_eq_y = (yn >= eq_top) & (yn <= eq_bot)
        in_eq = in_eq_x & in_eq_y

        if np.any(in_eq):
            u_eq = (xn - (-eq_half_w)) / max(2.0 * eq_half_w, 1e-4)  # 0..1
            band_f = u_eq * 16.0
            band_i = np.clip(band_f.astype(np.int32), 0, 15)
            band_frac = band_f - band_i
            bar_mask = (band_frac > 0.14) & (band_frac < 0.86)

            # Vertical progress from bottom (0) to top (1)
            v_eq = np.clip((eq_bot - yn) / (eq_bot - eq_top), 0.0, 1.0)
            # Segmented LED bricks
            seg_frac = (v_eq * 18.0) % 1.0
            seg_mask = seg_frac > 0.18

            # Map bands symmetrically/linearly across wall
            b_val = np.clip(fft_bands[band_i] * (0.85 + 0.25 * energy), 0.02, 1.0)
            p_val = np.clip(fft_peaks[band_i], b_val, 1.0)

            lit = in_eq & bar_mask & seg_mask & (v_eq <= b_val)
            peak_lit = in_eq & bar_mask & (np.abs(v_eq - p_val) < 0.032) & (p_val > 0.06)
            dim_cell = in_eq & bar_mask & seg_mask & (v_eq > b_val)

            # Color gradient along vertical height
            t_lo = np.clip(v_eq * 2.0, 0.0, 1.0)[..., None]
            t_hi = np.clip((v_eq - 0.5) * 2.0, 0.0, 1.0)[..., None]
            eq_col = np.where(
                v_eq[..., None] < 0.5,
                pal["eq_lo"] * (1.0 - t_lo) + pal["eq_mid"] * t_lo,
                pal["eq_mid"] * (1.0 - t_hi) + pal["eq_hi"] * t_hi,
            )

            # Slightly dim directly behind Gemma-chan's upper body so her silhouette pops
            behind_gemma = np.exp(-((xn / 0.42) ** 2 + ((yn + 0.20) / 0.44) ** 2))
            contrast_keep = 1.0 - 0.48 * behind_gemma

            px += eq_col * (lit.astype(np.float32) * (0.72 + 0.22 * energy) * contrast_keep)[..., None]
            px += pal["eq_peak"] * (peak_lit.astype(np.float32) * 0.85 * contrast_keep)[..., None]
            px += eq_col * (dim_cell.astype(np.float32) * 0.065 * contrast_keep)[..., None]

        # ------------------------------------------------------------------
        # 3. Top Lighting Truss & Volumetric Sweeping RGB Club Lasers
        # ------------------------------------------------------------------
        # Truss bar at very top
        truss_mask = _aa(yn - (-0.86), px_scale)
        _blend(px, np.array([0.07, 0.08, 0.13], dtype=np.float32), truss_mask * 0.92)
        # Diagonal truss lattice highlights
        truss_lat = (yn < -0.86) & (np.abs(((xn * 6.0 + yn * 6.0) % 1.0) - 0.5) < 0.09)
        px += np.array([0.14, 0.16, 0.24], dtype=np.float32) * truss_lat[..., None]

        # Sweeping club lasers (mirrored L/R widening with stereo_width, snapping on snare/fx)
        laser_y0 = -0.87
        dy_l = yn - laser_y0
        below_truss = np.clip(dy_l * 6.0, 0.0, 1.0)
        laser_gain = (0.32 if is_breakdown else 0.72) + 0.48 * snare_env + 0.40 * fx_env + 0.30 * self._laser_snap
        spread_w = 0.45 + 0.55 * stereo_w

        # 3 symmetric laser pairs + 1 center fan
        for idx, (ox, base_a, freq, col_key) in enumerate((
            (min(aspect * 0.78, 1.10), 0.48, 1.35, "laser_l"),
            (min(aspect * 0.46, 0.62), 0.26, -1.95, "laser_c"),
            (min(aspect * 0.18, 0.24), 0.62, 2.55, "laser_r"),
        )):
            sweep = math.sin(self.t * freq + self._laser_seed_angle * 4.0 + idx * 1.3) * 0.55 * spread_w
            snap_kick = (self._laser_snap * (0.28 if idx % 2 == 0 else -0.24))
            ang = base_a * spread_w + sweep + snap_kick
            # Left emitter (-ox) & Right emitter (+ox) mirrored
            for sign, ckey in ((-1.0, col_key), (1.0, "laser_r" if col_key == "laser_l" else col_key)):
                ex = sign * ox
                tx = -sign * math.sin(ang)
                ty = math.cos(ang)
                # Perpendicular distance to ray (ex, laser_y0) + s*(tx, ty)
                rx_ = xn - ex
                ry_ = dy_l
                proj = np.maximum(0.0, rx_ * tx + ry_ * ty)
                perp = np.abs(rx_ * (-ty) + ry_ * tx)
                # Cone widens gently with distance
                beam_w = 0.011 + 0.020 * proj
                core = np.exp(-((perp / beam_w) ** 2))
                halo = np.exp(-((perp / (beam_w * 4.2)) ** 2)) * 0.30
                atten = np.exp(-proj * 0.45) * below_truss
                lcol = pal[ckey]
                px += lcol * ((core * 0.68 + halo) * atten * laser_gain)[..., None]
                # Bright white core on sharpest part
                px += _C_WHITE * (core * core * 0.32 * atten * laser_gain)[..., None]

            # Emitter spotlight flare on truss
            for sign in (-1.0, 1.0):
                d_em = np.hypot(xn - sign * ox, yn - laser_y0)
                px += _C_WHITE * (np.exp(-d_em * d_em * 260.0) * (0.7 + 0.3 * hat_env))[..., None]

        # Drop strobe radial burst behind Gemma-chan
        if self._strobe_env > 0.02 or self._drop_flash > 0.02:
            ang_c = np.arctan2(yn + 0.18, xn)
            rad_c = np.hypot(xn, yn + 0.18)
            rays = np.maximum(0.0, np.cos(ang_c * 12.0 + self.t * 4.0)) ** 4
            burst = rays * np.exp(-rad_c * 1.1) * (0.35 * self._drop_flash + 0.55 * self._strobe_env)
            px += pal["strobe"] * burst[..., None]
            # Subtle full-room strobe wash
            px += pal["strobe"] * (self._strobe_env * 0.16)

        # ------------------------------------------------------------------
        # 4. Flanking Bass Speaker Stacks + Flexing Woofers + Shockwaves
        # ------------------------------------------------------------------
        if aspect >= 1.02:
            spk_cx = min(aspect * 0.83, 1.24)
            spk_hw = min(0.22, aspect * 0.145)
            spk_top = -0.58
            spk_bot = 0.68
            spk_cy = 0.5 * (spk_top + spk_bot)
            spk_hy = 0.5 * (spk_bot - spk_top)
            woofer_flex = 1.0 + 0.16 * sub_env + 0.14 * kick_env

            for side in (-1.0, 1.0):
                sx = side * spk_cx
                # Cabinet box
                d_cab = _sd_box(xn, yn, sx, spk_cy, spk_hw, spk_hy, 0.03)
                cab_a = _aa(d_cab, px_scale)
                if np.any(cab_a > 0.005):
                    # Subtle metallic bevel gradient
                    bevel = np.clip(0.55 - 0.35 * side * (xn - sx) / max(spk_hw, 1e-4), 0.2, 1.0)
                    cab_col = np.array([0.08, 0.09, 0.14], dtype=np.float32) * bevel[..., None]
                    _blend(px, cab_col, cab_a)
                    # Glowing neon LED edge trim on inner speaker edge
                    edge_x = sx - side * (spk_hw - 0.018)
                    d_trim = _sd_box(xn, yn, edge_x, spk_cy, 0.011, spk_hy - 0.04, 0.005)
                    trim_glow = np.exp(-np.maximum(d_trim, 0.0) * 45.0)
                    tcol = pal["booth_trim"] if side < 0 else pal["booth_trim2"]
                    px += tcol * (trim_glow * (0.55 + 0.55 * sub_env))[..., None]

                    # Twin woofer cones (upper mid-bass + larger lower sub)
                    for wy, base_r in ((-0.26, spk_hw * 0.62), (0.24, spk_hw * 0.78)):
                        r_cone = base_r * woofer_flex
                        d_cone = np.hypot(xn - sx, yn - wy)
                        ring_outer = _aa(d_cone - r_cone, px_scale)
                        cone_shade = np.clip(d_cone / max(r_cone, 1e-4), 0.0, 1.0)
                        cone_col = (
                            np.array([0.04, 0.05, 0.08], dtype=np.float32)
                            + np.array([0.14, 0.16, 0.22], dtype=np.float32) * (cone_shade ** 2)[..., None]
                        )
                        _blend(px, cone_col, ring_outer)
                        # Neon surround ring
                        ring_rim = np.exp(-((d_cone - r_cone * 0.92) / 0.018) ** 2)
                        px += tcol * (ring_rim * (0.45 + 0.65 * kick_env))[..., None]
                        # Metallic center dust cap
                        cap_a = _aa(d_cone - r_cone * 0.34, px_scale)
                        cap_hi = np.clip(1.0 - np.hypot(xn - (sx - 0.02), yn - (wy - 0.02)) / max(r_cone * 0.4, 1e-4), 0.0, 1.0)
                        cap_col = np.array([0.16, 0.19, 0.26], dtype=np.float32) + _C_WHITE * (0.28 * cap_hi)[..., None]
                        _blend(px, cap_col, cap_a)

                # Expanding bass shockwave ring from lower subwoofer
                if self._shock_phase < 1.2:
                    r_sh = 0.14 + self._shock_phase * 0.62
                    d_sh = np.hypot(xn - sx, yn - 0.24)
                    sh_band = np.exp(-((d_sh - r_sh) / 0.028) ** 2)
                    sh_fade = max(0.0, 1.0 - self._shock_phase / 1.2) * (0.45 + 0.55 * sub_env)
                    tcol = pal["booth_trim"] if side < 0 else pal["booth_trim2"]
                    px += tcol * (sh_band * sh_fade * 0.55)[..., None]

        # ------------------------------------------------------------------
        # 5. Procedural High-Res DJ Gemma-chan (Center Stage Behind Booth)
        # ------------------------------------------------------------------
        self._draw_gemma(
            px,
            xn,
            yn,
            px_scale,
            pal,
            beat_phase=beat_phase,
            head_bob=head_bob,
            hair_sway=hair_sway,
            kick_env=kick_env,
            snare_env=snare_env,
            energy=energy,
            is_drop=is_drop,
        )

        # ------------------------------------------------------------------
        # 6. DJ Booth, Twin Spinning Vinyl Decks, Mixer VU & Front Waveform
        # ------------------------------------------------------------------
        self._draw_dj_booth(
            px,
            xn,
            yn,
            px_scale,
            aspect,
            pal,
            l_rms=l_rms,
            r_rms=r_rms,
            kick_env=kick_env,
            sub_env=sub_env,
            energy=energy,
            waveform=waveform,
        )

        # ------------------------------------------------------------------
        # 7. Foreground Silhouette Rave Crowd Bouncing with Raised Hands
        # ------------------------------------------------------------------
        self._draw_crowd(
            px,
            xn,
            yn,
            px_scale,
            aspect,
            pal,
            beat_phase=beat_phase,
            kick_env=kick_env,
            energy=energy,
            is_drop=is_drop,
        )

        np.clip(px, 0.0, 1.0, out=px)
        return px

    # ----------------------------------------------------------------------
    # DJ Gemma-chan character renderer
    # ----------------------------------------------------------------------
    def _draw_gemma(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        pal: dict[str, np.ndarray],
        *,
        beat_phase: float,
        head_bob: float,
        hair_sway: float,
        kick_env: float,
        snare_env: float,
        energy: float,
        is_drop: bool,
    ) -> None:
        # Restrict Gemma-chan SDF evaluation to her screen bounding box (~3x faster!)
        H, W = px.shape[0], px.shape[1]
        cx = 0.0
        cy = -0.29 + head_bob
        bx0 = max(0, int(((-0.62) / self._aspect * 0.5 + 0.5) * W) - 2)
        bx1 = min(W, int(((0.62) / self._aspect * 0.5 + 0.5) * W) + 3)
        by0 = max(0, int(((cy - 0.45) * 0.5 + 0.5) * H) - 2)
        by1 = min(H, int(((cy + 0.65) * 0.5 + 0.5) * H) + 2)
        if bx0 >= bx1 or by0 >= by1:
            return
        sub_px = px[by0:by1, bx0:bx1]
        gx = xn[by0:by1, bx0:bx1] - cx
        gy = yn[by0:by1, bx0:bx1] - cy

        # Dark silhouette contrast backdrop right behind Gemma-chan's head/hair so she pops in ASCII & blocks
        aura_d = np.hypot(gx * 0.85, gy - 0.04)
        sub_px *= (1.0 - 0.68 * np.exp(-aura_d * aura_d * 4.8))[..., None]
        aura = np.exp(-((aura_d - 0.34) / 0.14) ** 2) * (0.18 + 0.14 * energy + 0.14 * kick_env)
        sub_px += _C_ACCENT * aura[..., None]

        # -- 5a. Back hair & bouncing glossy cyan twin-tails --
        bounce_y = -0.035 * math.sin(beat_phase * math.tau) - 0.030 * kick_env
        flare_x = 0.035 * kick_env + 0.025 * self._hype_arm
        tail_mask = np.zeros_like(gx)
        tail_hi = np.zeros_like(gx)
        tail_out = np.full_like(gx, 10.0)
        for side in (-1.0, 1.0):
            p0x, p0y = side * 0.21, -0.04
            p1x, p1y = side * (0.37 + flare_x) + hair_sway, 0.10 + bounce_y
            p2x, p2y = side * (0.44 + flare_x * 1.4) + hair_sway * 1.5, 0.34 + bounce_y * 1.3
            d_t1 = _sd_capsule(gx, gy, p0x, p0y, p1x, p1y, 0.072)
            d_t2 = _sd_capsule(gx, gy, p1x, p1y, p2x, p2y, 0.056)
            d_tail = np.minimum(d_t1, d_t2)
            tail_out = np.minimum(tail_out, d_tail)
            a_t = _aa(d_tail, px_scale)
            tail_mask = np.maximum(tail_mask, a_t)
            gloss_band = np.exp(-((gy - (0.04 + bounce_y * 0.6)) / 0.055) ** 2) * a_t
            tail_hi = np.maximum(tail_hi, gloss_band)

        # Back hair curtain behind neck/shoulders
        d_back_hair = _sd_ellipse(gx, gy, 0.0, 0.05, 0.27, 0.26)
        d_all_back = np.minimum(d_back_hair, tail_out)
        back_hair_a = np.maximum(tail_mask, _aa(d_back_hair, px_scale))
        _blend(sub_px, _C_OUTLINE, _aa(d_all_back - 0.018, px_scale) * 0.92)
        hair_grad = np.clip((gy + 0.24) / 0.56, 0.0, 1.0)[..., None]
        back_col = _C_HAIR * (1.0 - hair_grad * 0.45) + _C_HAIR_SH * (hair_grad * 0.45)
        back_col = back_col * (1.0 - tail_hi[..., None] * 0.55) + _C_HAIR_HI * (tail_hi[..., None] * 0.55)
        _blend(sub_px, back_col, back_hair_a)

        # -- 5b. Torso: StasisKit white sailor collar + dark rave jacket + arms --
        d_torso = _sd_box(gx, gy, 0.0, 0.41, 0.21, 0.20, 0.09)
        torso_a = _aa(d_torso, px_scale)
        jacket_col = _C_BERET_DK * 0.85 + pal["rim"] * (0.14 * np.clip(np.abs(gx) / 0.22, 0.0, 1.0))[..., None]
        _blend(sub_px, jacket_col, torso_a)

        collar_l = _sd_capsule(gx, gy, -0.14, 0.24, 0.0, 0.39, 0.036)
        collar_r = _sd_capsule(gx, gy, 0.14, 0.24, 0.0, 0.39, 0.036)
        d_collar = np.minimum(collar_l, collar_r)
        collar_a = _aa(d_collar, px_scale) * torso_a
        _blend(sub_px, _C_COLLAR, collar_a)
        d_tie = _sd_ellipse(gx, gy, 0.0, 0.39, 0.032, 0.042)
        _blend(sub_px, _C_ACCENT2, _aa(d_tie, px_scale) * torso_a)

        # Animated DJ arms & hands
        scratch_x = -0.34 + 0.045 * math.sin(self.t * 9.0)
        scratch_y = 0.53 + 0.015 * math.cos(self.t * 9.0)
        d_arm_l = _sd_capsule(gx, gy, -0.17, 0.33, scratch_x, scratch_y, 0.044)
        _blend(sub_px, _C_BERET, _aa(d_arm_l, px_scale))
        d_wrist_l = _sd_ellipse(gx, gy, scratch_x + 0.025, scratch_y - 0.02, 0.040, 0.022)
        _blend(sub_px, pal["booth_trim"], _aa(d_wrist_l, px_scale))
        d_hand_l = _sd_ellipse(gx, gy, scratch_x, scratch_y, 0.046, 0.036)
        _blend(sub_px, _C_SKIN, _aa(d_hand_l, px_scale))

        hype = self._hype_arm
        rx_deck = 0.12 + self._hand_fader * 0.18
        ry_deck = 0.52 + 0.015 * math.sin(self.t * 7.5)
        rx_up = 0.36 + 0.03 * math.sin(beat_phase * math.tau)
        ry_up = -0.02 - 0.06 * abs(math.sin(beat_phase * math.pi))
        rx_hand = rx_deck * (1.0 - hype) + rx_up * hype
        ry_hand = ry_deck * (1.0 - hype) + ry_up * hype
        d_arm_r = _sd_capsule(gx, gy, 0.17, 0.33, rx_hand, ry_hand, 0.044)
        _blend(sub_px, _C_BERET, _aa(d_arm_r, px_scale))
        d_wrist_r = _sd_ellipse(gx, gy, rx_hand - 0.02, ry_hand + 0.025 * hype, 0.040, 0.022)
        _blend(sub_px, _C_ACCENT2, _aa(d_wrist_r, px_scale))
        d_hand_r = _sd_ellipse(gx, gy, rx_hand, ry_hand, 0.048, 0.040)
        _blend(sub_px, _C_SKIN, _aa(d_hand_r, px_scale))

        d_neck = _sd_box(gx, gy, 0.0, 0.20, 0.052, 0.055, 0.02)
        _blend(sub_px, _C_SKIN_SH, _aa(d_neck, px_scale))

        # -- 5c. Head & Expressive Anime Face --
        chin_taper = np.where(gy > 0.02, 1.0 + 0.42 * (gy - 0.02), 1.0)
        d_face = _sd_ellipse(gx * chin_taper, gy, 0.0, -0.01, 0.215, 0.215)
        _blend(sub_px, _C_OUTLINE, _aa(d_face - 0.016, px_scale) * 0.94)
        face_a = _aa(d_face, px_scale)
        skin_shade = np.clip((gy + 0.14) / 0.36, 0.0, 1.0)
        skin_col = _C_SKIN * (0.94 - 0.16 * (1.0 - skin_shade))[..., None] + _C_SKIN_SH * (0.16 * (1.0 - skin_shade))[..., None]
        _blend(sub_px, skin_col, face_a)

        # Rosy cheek blush (#ffb4bc)
        blush_int = 0.58 + 0.24 * self._hype_arm + 0.10 * energy
        for side in (-1.0, 1.0):
            bd = np.hypot((gx - side * 0.118) * 1.15, (gy - 0.072) * 1.8)
            blush_a = np.exp(-bd * bd * 185.0) * face_a * blush_int
            _blend(sub_px, _C_BLUSH, blush_a)

        # -- 5d. Animated Eyes (Normal big anime eyes, Blink, Wink, or Hype ^ ^ on drop!) --
        is_blinking = self._blink_timer < 0.0
        is_winking = self._wink_timer > 0.0 and not is_drop
        is_happy = is_drop

        for side in (-1.0, 1.0):
            ex = side * 0.088
            ey = 0.005
            if is_happy:
                # Crisp arched happy ^ ^ eyes!
                arc_y = ey + 0.014 - 0.036 * np.cos(np.clip((gx - ex) / 0.056, -1.0, 1.0) * math.pi * 0.5)
                d_arc = np.abs(gy - arc_y) - 0.014
                in_x = np.abs(gx - ex) < 0.052
                _blend(sub_px, _C_EYE_DK, _aa(d_arc, px_scale) * in_x * face_a)
            elif is_blinking or (is_winking and side > 0.0):
                wink_curve = (0.024 if (is_winking and side > 0.0) else -0.010) * (
                    1.0 - np.clip(((gx - ex) / 0.052) ** 2, 0.0, 1.0)
                )
                d_line = np.abs(gy - (ey + 0.014 - wink_curve)) - 0.013
                in_x = np.abs(gx - ex) < 0.050
                _blend(sub_px, _C_EYE_DK, _aa(d_line, px_scale) * in_x * face_a)
            else:
                # Expressive dark anime eyes with cyan iris glint & bright catchlights
                d_eye = _sd_ellipse(gx, gy, ex, ey, 0.048, 0.058)
                eye_a = _aa(d_eye, px_scale) * face_a
                iris_glow = np.clip((gy - (ey - 0.005)) / 0.062, 0.0, 1.0)[..., None]
                eye_col = _C_EYE_DK * (1.0 - 0.42 * iris_glow) + _C_HAIR_SH * (0.42 * iris_glow)
                _blend(sub_px, eye_col, eye_a)
                d_hi1 = np.hypot(gx - (ex - 0.015), gy - (ey - 0.020)) - 0.017
                d_hi2 = np.hypot(gx - (ex + 0.016), gy - (ey + 0.020)) - 0.009
                _blend(sub_px, _C_WHITE, _aa(np.minimum(d_hi1, d_hi2), px_scale) * eye_a)

        # -- 5e. Animated Mouth (Open beaming hype smile on drop, smug cat 'ω' otherwise) --
        my = 0.114
        if is_happy or snare_env > 0.72:
            d_mouth_outer = _sd_ellipse(gx, gy, 0.0, my, 0.052, 0.040)
            mouth_top_cut = _aa(my - 0.014 - gy, px_scale)
            mouth_a = _aa(d_mouth_outer, px_scale) * (1.0 - mouth_top_cut) * face_a
            _blend(sub_px, _C_MOUTH_DK, mouth_a)
            d_tongue = _sd_ellipse(gx, gy, 0.0, my + 0.020, 0.036, 0.020)
            _blend(sub_px, _C_MOUTH_HI, _aa(d_tongue, px_scale) * mouth_a)
        else:
            cat_y = my + 0.014 * np.abs(np.sin(np.clip(gx / 0.054, -1.0, 1.0) * math.pi)) - 0.007
            d_cat = np.abs(gy - cat_y) - 0.011
            in_mx = np.abs(gx) < 0.052
            _blend(sub_px, _C_MOUTH_LINE, _aa(d_cat, px_scale) * in_mx * face_a)

        # -- 5f. Glossy Cyan Front Bangs & Side-Locks --
        d_crown = _sd_ellipse(gx, gy, 0.0, -0.145, 0.235, 0.135)
        bang_notch = _sd_ellipse(gx, gy, -0.01, -0.055, 0.045, 0.055)
        bang_notch2 = _sd_ellipse(gx, gy, 0.085, -0.055, 0.038, 0.050)
        d_bangs = np.maximum(d_crown, -np.minimum(bang_notch, bang_notch2))
        d_lock_l = _sd_capsule(gx, gy, -0.20, -0.06, -0.225 + hair_sway * 0.4, 0.20, 0.045)
        d_lock_r = _sd_capsule(gx, gy, 0.20, -0.06, 0.225 + hair_sway * 0.4, 0.20, 0.045)
        d_front_hair = np.minimum(d_bangs, np.minimum(d_lock_l, d_lock_r))
        front_hair_a = _aa(d_front_hair, px_scale)
        shine = np.exp(-((gy + 0.135 - 0.02 * np.cos(gx * 8.0)) / 0.032) ** 2)
        hcol = _C_HAIR * (1.0 - 0.55 * shine)[..., None] + _C_HAIR_HI * (0.55 * shine)[..., None]
        rim_h = np.clip((np.abs(gx) - 0.16) / 0.10, 0.0, 1.0)[..., None]
        hcol = np.clip(hcol + pal["rim"] * rim_h * (0.20 + 0.15 * energy), 0.0, 1.0)
        _blend(sub_px, hcol, front_hair_a)

        # Cute colorful bangs hairpins (left temple)
        for hx, hy, hcol_pin in (
            (-0.145, -0.105, _C_PIN_R),
            (-0.118, -0.118, _C_PIN_Y),
            (-0.092, -0.125, _C_PIN_B),
        ):
            d_hp = _sd_capsule(gx, gy, hx - 0.018, hy - 0.008, hx + 0.018, hy + 0.008, 0.009)
            _blend(sub_px, hcol_pin, _aa(d_hp, px_scale))

        # -- 5g. Glowing DJ Headphones (Headband + Illuminated LED Earcups) --
        band_r = np.hypot(gx, (gy + 0.04) * 0.92)
        d_band = np.abs(band_r - 0.255) - 0.022
        band_a = _aa(d_band, px_scale) * _aa(gy - 0.02, px_scale)
        _blend(sub_px, np.array([0.16, 0.19, 0.27], dtype=np.float32), band_a)
        d_band_hi = np.abs(band_r - 0.268) - 0.008
        sub_px += _C_ACCENT * (_aa(d_band_hi, px_scale) * _aa(gy - 0.02, px_scale) * (0.45 + 0.45 * kick_env))[..., None]

        for side in (-1.0, 1.0):
            cup_x = side * 0.242
            cup_y = 0.015
            d_cup = _sd_box(gx, gy, cup_x, cup_y, 0.048, 0.074, 0.026)
            _blend(sub_px, _C_BERET_DK, _aa(d_cup, px_scale))
            d_led = _sd_ellipse(gx, gy, cup_x + side * 0.012, cup_y, 0.024, 0.048)
            led_col = _C_ACCENT if side < 0 else _C_ACCENT2
            led_a = _aa(d_led, px_scale)
            _blend(sub_px, np.clip(led_col * (0.85 + 0.45 * kick_env), 0.0, 1.0), led_a)
            cup_glow = np.exp(-((gx - cup_x) ** 2 + (gy - cup_y) ** 2) * 140.0)
            sub_px += led_col * (cup_glow * (0.28 + 0.35 * kick_env))[..., None]

        # -- 5h. Iconic StasisKit Tilted Dark Beret + 4-Color Google Gem Badge --
        ca, sa = math.cos(-0.22), math.sin(-0.22)
        bx = (gx - 0.025) * ca - (gy + 0.235) * sa
        by = (gx - 0.025) * sa + (gy + 0.235) * ca
        d_beret = _sd_ellipse(bx, by, 0.0, 0.0, 0.245, 0.105)
        d_stem = _sd_capsule(bx, by, -0.01, -0.095, 0.015, -0.130, 0.016)
        d_hat = np.minimum(d_beret, d_stem)
        _blend(sub_px, _C_OUTLINE, _aa(d_hat - 0.014, px_scale) * 0.90)
        hat_a = _aa(d_hat, px_scale)
        hat_hi = np.clip(1.0 - np.hypot(bx + 0.05, by + 0.04) / 0.20, 0.0, 1.0)[..., None]
        hat_col = _C_BERET * (1.0 - 0.55 * hat_hi) + _C_BERET_HI * (0.55 * hat_hi)
        _blend(sub_px, hat_col, hat_a)

        # Signature 4-Color Google Gem Pin Cluster right on the beret
        pin_cx, pin_cy = 0.088, 0.005
        pin_off = 0.022
        for px_o, py_o, pcol in (
            (-pin_off, -pin_off, _C_PIN_R),
            (pin_off, -pin_off, _C_PIN_B),
            (-pin_off, pin_off, _C_PIN_Y),
            (pin_off, pin_off, _C_PIN_G),
        ):
            d_gem = _sd_ellipse(bx, by, pin_cx + px_o, pin_cy + py_o, 0.018, 0.018)
            _blend(sub_px, pcol, _aa(d_gem, px_scale))
        d_spark = np.hypot(bx - pin_cx, by - pin_cy) - 0.010
        _blend(sub_px, _C_WHITE, _aa(d_spark, px_scale))

    # ----------------------------------------------------------------------
    # DJ Booth, Twin Spinning Turntables, Stereo VU Meters & Waveform Strip
    # ----------------------------------------------------------------------
    def _draw_dj_booth(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        aspect: float,
        pal: dict[str, np.ndarray],
        *,
        l_rms: float,
        r_rms: float,
        kick_env: float,
        sub_env: float,
        energy: float,
        waveform: np.ndarray,
    ) -> None:
        booth_hw = min(aspect * 0.72, 0.96)
        top_y = 0.22
        mid_y = 0.46
        bot_y = 0.68

        # Perspective trapezoid top surface (narrower at back, wider at front edge)
        t_persp = np.clip((yn - top_y) / (mid_y - top_y), 0.0, 1.0)
        half_w_at_y = booth_hw * (0.86 + 0.14 * t_persp)
        in_top = (yn >= top_y) & (yn <= mid_y) & (np.abs(xn) <= half_w_at_y)
        in_front = (yn > mid_y) & (yn <= bot_y) & (np.abs(xn) <= booth_hw)

        # Brushed dark metal console top
        top_col = np.array([0.07, 0.08, 0.13], dtype=np.float32) + np.array([0.05, 0.06, 0.10], dtype=np.float32) * (1.0 - t_persp)[..., None]
        _blend(px, top_col, in_top.astype(np.float32))

        # Front DJ booth facade
        front_t = np.clip((yn - mid_y) / (bot_y - mid_y), 0.0, 1.0)[..., None]
        front_col = np.array([0.05, 0.055, 0.095], dtype=np.float32) * (1.0 - 0.4 * front_t)
        _blend(px, front_col, in_front.astype(np.float32))

        # Glowing neon console trim strips along front lip & bottom edge
        for ty, tcol, strength in (
            (mid_y, pal["booth_trim"], 0.85 + 0.35 * kick_env),
            (bot_y - 0.01, pal["booth_trim2"], 0.55 + 0.35 * sub_env),
        ):
            in_x = np.abs(xn) <= booth_hw
            lip = np.exp(-((yn - ty) / 0.015) ** 2) * in_x
            px += tcol * (lip * strength)[..., None]

        # -- Twin Spinning Vinyl Decks (Deck A left, Deck B right) --
        deck_dx = booth_hw * 0.52
        deck_y = 0.34
        rx = min(0.27, booth_hw * 0.30)
        ry = 0.102

        for side, label_col, trim_col in (
            (-1.0, _C_ACCENT, pal["booth_trim"]),
            (1.0, _C_ACCENT2, pal["booth_trim2"]),
        ):
            dcx = side * deck_dx
            # Platter base bevel
            d_platter = _sd_ellipse(xn, yn, dcx, deck_y, rx * 1.07, ry * 1.08)
            _blend(px, np.array([0.16, 0.18, 0.25], dtype=np.float32), _aa(d_platter, px_scale))

            # Vinyl disc
            vx = (xn - dcx) / max(rx, 1e-4)
            vy = (yn - deck_y) / max(ry, 1e-4)
            vr = np.hypot(vx, vy)
            vang = np.arctan2(vy, vx)
            in_vinyl = _aa((vr - 1.0) * ry, px_scale)

            # Rotating vinyl grooves + specular anisotropic vinyl sheen
            grooves = 0.5 + 0.5 * np.sin(vr * 36.0)
            sheen = np.maximum(0.0, np.cos(2.0 * (vang - 0.65))) ** 3
            vinyl_col = (
                np.array([0.04, 0.045, 0.07], dtype=np.float32)
                + np.array([0.06, 0.07, 0.11], dtype=np.float32) * grooves[..., None]
                + trim_col * (0.28 * sheen * np.clip(vr, 0.25, 1.0))[..., None]
            )
            _blend(px, vinyl_col, in_vinyl)

            # Rotating white strobe-dot ring around outer platter edge!
            rot_ang = vang - self._vinyl_angle * (1.0 if side < 0 else -0.92)
            strobe_ring = np.exp(-((vr - 0.94) / 0.065) ** 2)
            dots = np.maximum(0.0, np.cos(rot_ang * 12.0)) ** 6
            px += _C_WHITE * (strobe_ring * dots * 0.85 * in_vinyl)[..., None]

            # Bright spinning scratch cue marker line on the vinyl
            cue_ang = ((rot_ang + math.pi) % math.tau) - math.pi
            cue_line = (np.abs(cue_ang) < 0.11) & (vr > 0.34) & (vr < 0.88)
            px += _C_WHITE * (cue_line.astype(np.float32) * 0.85)[..., None]

            # Center record label + spindle
            label_a = _aa((vr - 0.34) * ry, px_scale)
            _blend(px, label_col, label_a)
            spindle_a = _aa((vr - 0.08) * ry, px_scale)
            _blend(px, _C_WHITE, spindle_a)

            # Metallic tonearm resting from back-outer corner onto vinyl
            arm_x0 = dcx + side * rx * 0.95
            arm_y0 = deck_y - ry * 0.85
            arm_x1 = dcx + side * rx * 0.42
            arm_y1 = deck_y + ry * 0.18
            d_arm = _sd_capsule(xn, yn, arm_x0, arm_y0, arm_x1, arm_y1, 0.010)
            _blend(px, np.array([0.78, 0.82, 0.90], dtype=np.float32), _aa(d_arm, px_scale))

        # -- Center DJ Mixer: Stereo VU Meters & Crossfader --
        mix_hw = booth_hw * 0.18
        d_mix = _sd_box(xn, yn, 0.0, deck_y, mix_hw, 0.105, 0.015)
        _blend(px, np.array([0.09, 0.10, 0.16], dtype=np.float32), _aa(d_mix, px_scale))

        # L & R vertical glowing VU meter bars (green -> yellow -> hot red)
        vu_top = deck_y - 0.092
        vu_bot = deck_y + 0.055
        for side, level in ((-1.0, l_rms), (1.0, r_rms)):
            vx0 = side * mix_hw * 0.36
            in_vu = (np.abs(xn - vx0) < mix_hw * 0.17) & (yn >= vu_top) & (yn <= vu_bot)
            if np.any(in_vu):
                v_prog = np.clip((vu_bot - yn) / (vu_bot - vu_top), 0.0, 1.0)
                seg = ((v_prog * 7.0) % 1.0) > 0.18
                lit = in_vu & seg & (v_prog <= min(1.0, level * 1.45 + 0.18))
                vu_col = np.where(
                    v_prog[..., None] < 0.55,
                    np.array([0.15, 0.98, 0.45], dtype=np.float32),
                    np.where(
                        v_prog[..., None] < 0.82,
                        np.array([1.0, 0.84, 0.15], dtype=np.float32),
                        np.array([1.0, 0.20, 0.32], dtype=np.float32),
                    ),
                )
                px += vu_col * (lit.astype(np.float32) * 0.95)[..., None]

        # Crossfader slot & animated fader knob
        cf_y = deck_y + 0.076
        d_slot = _sd_box(xn, yn, 0.0, cf_y, mix_hw * 0.65, 0.008, 0.003)
        _blend(px, np.array([0.02, 0.02, 0.04], dtype=np.float32), _aa(d_slot, px_scale))
        knob_x = self._hand_fader * mix_hw * 0.52
        d_knob = _sd_box(xn, yn, knob_x, cf_y, 0.018, 0.018, 0.005)
        _blend(px, _C_WHITE, _aa(d_knob, px_scale))

        # -- Front Booth Live Oscilloscope Waveform Strip --
        wf_cy = 0.57
        wf_amp = 0.075 * (0.7 + 0.5 * energy)
        in_wf = (yn >= mid_y + 0.02) & (yn <= bot_y - 0.02) & (np.abs(xn) <= booth_hw * 0.88)
        if np.any(in_wf):
            u_wf = np.clip((xn + booth_hw * 0.88) / max(2.0 * booth_hw * 0.88, 1e-4), 0.0, 0.999)
            w_idx = (u_wf * (len(waveform) - 1)).astype(np.int32)
            w_val = waveform[w_idx]
            d_wf = np.abs(yn - (wf_cy - w_val * wf_amp))
            wf_line = np.exp(-((d_wf / 0.015) ** 2)) * in_wf
            wf_glow = np.exp(-((d_wf / 0.045) ** 2)) * in_wf * 0.35
            wf_col = pal["booth_trim"] * (1.0 - u_wf[..., None]) + pal["booth_trim2"] * u_wf[..., None]
            px += wf_col * (wf_line * 0.95 + wf_glow)[..., None]

    # ----------------------------------------------------------------------
    # Foreground Silhouette Rave Crowd Bouncing on Beat with Raised Hands
    # ----------------------------------------------------------------------
    def _draw_crowd(
        self,
        px: np.ndarray,
        xn: np.ndarray,
        yn: np.ndarray,
        px_scale: float,
        aspect: float,
        pal: dict[str, np.ndarray],
        *,
        beat_phase: float,
        kick_env: float,
        energy: float,
        is_drop: bool,
    ) -> None:
        # Restrict evaluation to bottom crowd band (below DJ booth waveform)
        H = px.shape[0]
        y_start = int(H * 0.78)
        if y_start >= H:
            return
        sub_x = xn[y_start:]
        sub_y = yn[y_start:]
        sub_px = px[y_start:]

        # Composite silhouette signed distance across crowd members
        crowd_d = np.full(sub_x.shape, 10.0, dtype=np.float32)
        glow_acc = np.zeros(sub_px.shape, dtype=np.float32)

        drop_boost = 0.055 if is_drop else 0.0
        beat_ang = beat_phase * math.tau
        glow_colors = (pal["laser_l"], pal["laser_r"], pal["laser_c"])

        for i in range(len(self._crowd_x)):
            cx = float(self._crowd_x[i])
            if abs(cx) > aspect + 0.25:
                continue
            depth = float(self._crowd_depth[i])
            ph = float(self._crowd_phase[i])
            # Bouncing motion locked to beat_phase + kick
            hop = abs(math.sin(beat_ang * 0.5 + ph * 0.35)) * (0.040 + 0.048 * kick_env + drop_boost)
            base_y = 0.93 + depth * 0.07 - hop
            scale = 0.85 + 0.25 * depth

            # Head + shoulders
            d_head = np.hypot(sub_x - cx, sub_y - base_y) - 0.062 * scale
            d_shld = _sd_ellipse(sub_x, sub_y, cx, base_y + 0.14 * scale, 0.115 * scale, 0.12 * scale)
            d_p = np.minimum(d_head, d_shld)

            # Raised waving hands!
            wave = math.sin(self.t * 6.5 + ph) * 0.04
            if self._crowd_arm_l[i] > 0.52 or is_drop:
                hx_l = cx - 0.095 * scale + wave
                hy_l = base_y - (0.11 + 0.07 * energy + drop_boost) * scale
                d_al = _sd_capsule(sub_x, sub_y, cx - 0.07 * scale, base_y + 0.04, hx_l, hy_l, 0.022 * scale)
                d_p = np.minimum(d_p, d_al)
            if self._crowd_arm_r[i] > 0.48 or is_drop:
                hx_r = cx + 0.095 * scale - wave
                hy_r = base_y - (0.12 + 0.08 * energy + drop_boost) * scale
                d_ar = _sd_capsule(sub_x, sub_y, cx + 0.07 * scale, base_y + 0.04, hx_r, hy_r, 0.022 * scale)
                d_p = np.minimum(d_p, d_ar)

                # Tiny neon glowstick held aloft in raised hand!
                gkind = int(self._crowd_glow[i])
                if gkind > 0:
                    d_gs = _sd_capsule(sub_x, sub_y, hx_r, hy_r, hx_r + wave * 0.9, hy_r - 0.065 * scale, 0.011)
                    gs_bloom = np.exp(-np.maximum(d_gs, 0.0) * 55.0)
                    glow_acc += glow_colors[(gkind - 1) % 3] * (gs_bloom * 0.85)[..., None]

            crowd_d = np.minimum(crowd_d, d_p)

        # Dark backlit silhouette + crisp neon rim light along top contour of crowd!
        crowd_a = _aa(crowd_d, px_scale)
        rim = np.exp(-((crowd_d / 0.018) ** 2)) * (0.45 + 0.55 * energy)
        sil_col = np.array([0.025, 0.022, 0.048], dtype=np.float32) + pal["crowd_rim"] * (rim * 0.42)[..., None]
        _blend(sub_px, sil_col, crowd_a)
        sub_px += glow_acc

    # ----------------------------------------------------------------------
    # Crisp minimal booth HUD accents
    # ----------------------------------------------------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 56 or h < 18 or telem is None:
            return
        # Subtle crisp status stamp right on the lower-center DJ booth facade
        is_drop = bool(getattr(telem, "is_drop", False))
        rev = bool(getattr(telem, "break_reversed", False))
        spd = float(getattr(telem, "break_speed", 1.0))
        by = int(h * 0.74)
        if by < 2 or by >= h - 2:
            return

        if is_drop:
            tag = "◆ DROP ◆"
            col = (1.0, 0.92, 0.45) if int(self.t * 10) % 2 == 0 else (1.0, 0.42, 0.78)
            cv.text(w // 2 - len(tag) // 2, by, tag, col)
        elif w >= 88:
            # Tiny deck telemetry indicators flanking the booth edge
            a_tag = f"<A {spd:+.1f}x" if rev else f"A> {spd:.1f}x"
            b_tag = f"B> {int(getattr(telem, 'bpm', 170)):d}"
            lx = max(2, int(w * 0.24) - len(a_tag) // 2)
            rx = min(w - len(b_tag) - 2, int(w * 0.76) - len(b_tag) // 2)
            cv.text(lx, by, a_tag, (0.48, 0.85, 1.0), alpha=0.82)
            cv.text(rx, by, b_tag, (1.0, 0.56, 0.80), alpha=0.82)
