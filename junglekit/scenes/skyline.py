# SPDX-License-Identifier: AGPL-3.0-or-later
"""Liquid Horizon — futuristic waterfront skyline, 16-band tower EQ, maglev bridge & Fresnel bay."""

from __future__ import annotations

import colorsys
import math
import numpy as np

from .base import Scene

# Gerstner-style harbor swells: (wavelength_m, amplitude_m, dir_deg)
_SWELLS = (
    (28.0, 0.14, 6.0),
    (18.0, 0.095, -14.0),
    (11.5, 0.062, 22.0),
    (7.2, 0.040, -28.0),
    (4.6, 0.026, 15.0),
    (2.9, 0.016, -38.0),
)
_G = 9.81
_EYE = 2.2

_LOOKS = {
    "cobalt_dusk": {
        "sky_zen": np.array([0.012, 0.022, 0.075], np.float32),
        "sky_hor": np.array([0.075, 0.145, 0.340], np.float32),
        "aurora_a": np.array([0.16, 0.88, 1.00], np.float32),
        "aurora_b": np.array([0.52, 0.38, 1.00], np.float32),
        "far_bldg": np.array([0.032, 0.055, 0.135], np.float32),
        "bldg_body": np.array([0.020, 0.030, 0.068], np.float32),
        "bldg_edge": np.array([0.075, 0.155, 0.280], np.float32),
        "win_lo": np.array([0.24, 0.72, 1.00], np.float32),
        "win_hi": np.array([0.92, 0.98, 1.00], np.float32),
        "win_peak": np.array([1.00, 0.42, 0.78], np.float32),
        "mag_east": np.array([0.36, 0.96, 1.00], np.float32),
        "mag_west": np.array([1.00, 0.38, 0.62], np.float32),
        "water_deep": np.array([0.008, 0.020, 0.055], np.float32),
        "base_hue": 0.57,
        "rain_base": 0.0,
    },
    "amber_rain": {
        "sky_zen": np.array([0.038, 0.020, 0.062], np.float32),
        "sky_hor": np.array([0.360, 0.155, 0.095], np.float32),
        "aurora_a": np.array([1.00, 0.56, 0.22], np.float32),
        "aurora_b": np.array([0.24, 0.82, 0.88], np.float32),
        "far_bldg": np.array([0.105, 0.058, 0.078], np.float32),
        "bldg_body": np.array([0.045, 0.025, 0.042], np.float32),
        "bldg_edge": np.array([0.260, 0.140, 0.110], np.float32),
        "win_lo": np.array([1.00, 0.68, 0.22], np.float32),
        "win_hi": np.array([1.00, 0.95, 0.72], np.float32),
        "win_peak": np.array([0.26, 0.98, 1.00], np.float32),
        "mag_east": np.array([1.00, 0.86, 0.42], np.float32),
        "mag_west": np.array([1.00, 0.28, 0.32], np.float32),
        "water_deep": np.array([0.028, 0.018, 0.032], np.float32),
        "base_hue": 0.08,
        "rain_base": 0.55,
    },
    "emerald_night": {
        "sky_zen": np.array([0.008, 0.034, 0.046], np.float32),
        "sky_hor": np.array([0.045, 0.210, 0.215], np.float32),
        "aurora_a": np.array([0.16, 1.00, 0.68], np.float32),
        "aurora_b": np.array([0.24, 0.66, 1.00], np.float32),
        "far_bldg": np.array([0.022, 0.082, 0.095], np.float32),
        "bldg_body": np.array([0.014, 0.042, 0.052], np.float32),
        "bldg_edge": np.array([0.070, 0.240, 0.230], np.float32),
        "win_lo": np.array([0.20, 0.92, 0.66], np.float32),
        "win_hi": np.array([0.84, 1.00, 0.94], np.float32),
        "win_peak": np.array([0.98, 0.42, 0.92], np.float32),
        "mag_east": np.array([0.32, 1.00, 0.78], np.float32),
        "mag_west": np.array([0.98, 0.36, 0.86], np.float32),
        "water_deep": np.array([0.006, 0.032, 0.040], np.float32),
        "base_hue": 0.45,
        "rain_base": 0.12,
    },
}


class SkylineScene(Scene):
    key = "skyline"
    title = "Liquid Horizon"
    subtitle = "futuristic waterfront skyline & 16-band tower EQ"
    default_genre = "liquid"
    kind = "pixels"
    ramp = " .:-~=+*#%@"
    bgfill = 0.24
    gamma = 0.86
    floor = 0.05
    edges = False
    variants = ("cobalt_dusk", "amber_rain", "emerald_night")
    variant_labels = ("Cobalt Dusk", "Amber Rain", "Emerald Night")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, "rng") or self.rng is None:
            self.rng = np.random.default_rng(174)

        self._eq_smooth = np.full(16, 0.22, dtype=np.float32)
        self._eq_peak = np.full(16, 0.28, dtype=np.float32)
        self._chord_hue = 0.0
        self._prev_beat = -1
        self._prev_hat = 0.0
        self._rain_t = 0.0

        # 16 hero waterfront skyscrapers mapped 1:1 to fft_bands[0..15]
        # Architectural profile: (max_height_frac, width_rel, has_spire, crown_style)
        # Sculpted metropolis silhouette (tallest iconic supertalls toward center-left/right)
        heights = [
            0.34, 0.44, 0.56, 0.48, 0.66, 0.78, 0.62, 0.84,
            0.74, 0.60, 0.76, 0.64, 0.50, 0.58, 0.42, 0.34,
        ]
        widths = [
            0.88, 0.96, 0.84, 0.92, 0.86, 0.96, 0.82, 0.98,
            0.90, 0.84, 0.94, 0.86, 0.90, 0.84, 0.92, 0.88,
        ]
        spires = [0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0]
        crowns = [0, 1, 2, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 0, 1]
        self._towers = list(zip(heights, widths, spires, crowns))

        # Far misty background megastructures: (x0, x1, height_frac)
        self._far_towers = [
            (0.01, 0.09, 0.40), (0.11, 0.18, 0.52), (0.20, 0.29, 0.60),
            (0.32, 0.41, 0.68), (0.43, 0.52, 0.75), (0.55, 0.64, 0.70),
            (0.67, 0.76, 0.64), (0.78, 0.86, 0.54), (0.88, 0.98, 0.42),
        ]

        # Maglev light-trails zipping across the suspension bridge:
        # [x_norm, dir(+1/-1), speed, trail_len, brightness, active]
        self._maglevs = np.zeros((10, 6), dtype=np.float32)
        for i in range(4):
            d = 1.0 if (i % 2 == 0) else -1.0
            self._maglevs[i] = [
                float(self.rng.uniform(0.05, 0.95)),
                d,
                float(self.rng.uniform(0.45, 0.75)),
                float(self.rng.uniform(0.10, 0.22)),
                0.95,
                1.0,
            ]

        # Ambient rain droplets for amber_rain variant
        n_rain = 95
        self._rain = np.column_stack([
            self.rng.uniform(0.0, 1.0, n_rain),
            self.rng.uniform(0.0, 1.0, n_rain),
            self.rng.uniform(0.75, 1.35, n_rain),
            self.rng.uniform(0.03, 0.07, n_rain),
        ]).astype(np.float32)

        self._cache_shape = (0, 0)
        self._yh = 0
        self._sky_x = None
        self._sky_y = None
        self._stars = None
        self._xw = None
        self._zw = None
        self._view = None
        self._sw = None
        self._f_water = 1.0
        self._win_seed = self.rng.random((16, 48, 8)).astype(np.float32)

    def _spawn_maglev(self, boost: float = 1.0) -> None:
        inactive = np.where(self._maglevs[:, 5] < 0.5)[0]
        slot = int(inactive[0]) if len(inactive) else int(np.argmin(self._maglevs[:, 4]))
        d = 1.0 if self.rng.random() < 0.5 else -1.0
        self._maglevs[slot] = [
            -0.06 if d > 0 else 1.06,
            d,
            float(self.rng.uniform(0.55, 0.95) * (0.85 + 0.45 * boost)),
            float(self.rng.uniform(0.11, 0.24) * (0.85 + 0.35 * boost)),
            min(1.3, 0.85 + 0.45 * boost),
            1.0,
        ]

    def _ensure_grid(self, H: int, W: int) -> None:
        if self._cache_shape == (H, W):
            return
        self._cache_shape = (H, W)
        yh = max(6, min(H - 3, int(round(H * 0.56))))
        self._yh = yh

        xs = (np.arange(W, dtype=np.float32) + 0.5) / max(1.0, float(W))
        ys = (np.arange(yh, dtype=np.float32) + 0.5) / max(1.0, float(yh))
        self._sky_x = xs[None, :]
        self._sky_y = ys[:, None]

        # Deterministic twinkling stars in upper zenith
        n_st = max(8, int(W * yh / 85))
        s_rng = np.random.default_rng(4242 + W * 7 + H)
        self._stars = (
            s_rng.integers(0, W, n_st),
            s_rng.integers(0, max(1, int(yh * 0.58)), n_st),
            s_rng.uniform(0.0, math.tau, n_st).astype(np.float32),
            (s_rng.uniform(0.25, 1.0, n_st) ** 2).astype(np.float32),
        )

        # Perspective harbor water plane (StasisKit tideline cousin)
        wh = H - yh
        self._f_water = float(max(8.0, H * 1.05))
        wy = np.arange(1, wh + 1, dtype=np.float32) + 0.2
        zrow = (_EYE * self._f_water) / wy
        wx_px = np.arange(W, dtype=np.float32) + 0.5 - W * 0.5
        self._xw = (zrow[:, None] * wx_px[None, :] / self._f_water).astype(np.float32)
        self._zw = np.broadcast_to(zrow[:, None], (wh, W)).astype(np.float32)

        fp = np.maximum(zrow / self._f_water, (zrow * zrow) / (_EYE * self._f_water))
        sw_rng = np.random.default_rng(2026)
        self._sw = []
        for lam, amp, deg in _SWELLS:
            k = float(math.tau / lam)
            th = math.radians(deg)
            omega = math.sqrt(_G * k)
            lod = np.clip((lam / fp - 2.0) / 3.2, 0.0, 1.0).astype(np.float32)[:, None]
            self._sw.append((
                k,
                amp,
                math.sin(th),
                math.cos(th),
                omega,
                float(sw_rng.uniform(0.0, math.tau)),
                lod,
            ))

        vx = self._xw
        vy = np.full_like(self._xw, -_EYE)
        vz = self._zw
        inv_n = 1.0 / np.sqrt(vx * vx + vy * vy + vz * vz + 1e-6)
        self._view = np.stack([vx * inv_n, vy * inv_n, vz * inv_n], axis=-1).astype(np.float32)

    def update(self, dt: float, telem=None) -> None:
        dt = float(min(max(dt, 0.0), 0.1))
        self.t = getattr(self, "t", 0.0) + dt
        self._rain_t += dt

        bpm = float(getattr(telem, "bpm", 174.0)) if telem else 174.0
        energy = float(getattr(telem, "energy", 0.45)) if telem else 0.45
        hat = float(getattr(telem, "hat_env", 0.25)) if telem else 0.25
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        beat_idx = int(getattr(telem, "beat_index", 0)) if telem else int(self.t * 2.8)
        chord_midi = int(getattr(telem, "chord_root_midi", 53)) if telem else 53

        # Smooth harmonic hue tracking from Rhodes chord_root_midi
        target_hue = ((chord_midi % 12) / 12.0)
        # Shortest circular distance
        dh = (target_hue - self._chord_hue + 0.5) % 1.0 - 0.5
        self._chord_hue = (self._chord_hue + dh * min(1.0, dt * 1.8)) % 1.0

        # Smooth 16-band skyline FFT equalizer + peak hold
        bands = getattr(telem, "fft_bands", None) if telem else None
        peaks = getattr(telem, "fft_peaks", None) if telem else None
        if bands is not None and len(bands) >= 16:
            b = np.clip(np.asarray(bands[:16], dtype=np.float32), 0.0, 1.0)
        else:
            idx = np.arange(16, dtype=np.float32)
            b = np.clip(0.25 + 0.35 * np.sin(self.t * 2.4 + idx * 0.55) ** 2, 0.0, 1.0)

        atk = min(1.0, dt * 22.0)
        rel = min(1.0, dt * 6.5)
        self._eq_smooth = np.where(
            b > self._eq_smooth,
            self._eq_smooth + (b - self._eq_smooth) * atk,
            self._eq_smooth + (b - self._eq_smooth) * rel,
        )
        if peaks is not None and len(peaks) >= 16:
            p = np.clip(np.asarray(peaks[:16], dtype=np.float32), 0.0, 1.0)
            self._eq_peak = np.maximum(p, self._eq_peak - dt * 0.38)
        else:
            self._eq_peak = np.maximum(self._eq_smooth, self._eq_peak - dt * 0.35)

        # Spawn maglev light-trails on beat changes & hat pulses
        if beat_idx != self._prev_beat:
            self._prev_beat = beat_idx
            self._spawn_maglev(boost=0.65 + 0.55 * energy)
        elif hat > 0.62 and self._prev_hat <= 0.62:
            self._spawn_maglev(boost=0.45 + 0.5 * hat)
        self._prev_hat = hat

        # Advance active maglev trails
        spd_scale = (bpm / 170.0) * (0.85 + 0.55 * energy + 0.25 * snare)
        active = self._maglevs[:, 5] > 0.5
        if np.any(active):
            self._maglevs[active, 0] += self._maglevs[active, 1] * self._maglevs[active, 2] * dt * spd_scale
            off = active & ((self._maglevs[:, 0] < -0.35) | (self._maglevs[:, 0] > 1.35))
            self._maglevs[off, 5] = 0.0

        # Ensure at least 2 maglevs remain flowing smoothly across the bridge
        if int(np.sum(self._maglevs[:, 5] > 0.5)) < 2:
            self._spawn_maglev(boost=0.5)

        # Advance optional amber rain
        r_spd = 0.8 + 0.9 * hat
        self._rain[:, 1] += self._rain[:, 2] * dt * r_spd
        self._rain[:, 0] -= self._rain[:, 2] * dt * r_spd * 0.18
        out = self._rain[:, 1] > 1.05
        if np.any(out):
            cnt = int(np.sum(out))
            self._rain[out, 1] = self.rng.uniform(-0.08, 0.02, cnt).astype(np.float32)
            self._rain[out, 0] = self.rng.uniform(0.0, 1.15, cnt).astype(np.float32)
        self._rain[:, 0] %= 1.15

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W, _ = px.shape
        if H <= 0 or W <= 0:
            return px
        self._ensure_grid(H, W)

        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        L = _LOOKS[vname]
        yh = self._yh
        t = self.t

        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        hat = float(getattr(telem, "hat_env", 0.25)) if telem else 0.25
        sub = float(getattr(telem, "sub_env", 0.25)) if telem else 0.25
        pad = float(getattr(telem, "pad_env", 0.45)) if telem else 0.45
        lead = float(getattr(telem, "lead_env", 0.25)) if telem else 0.25
        energy = float(getattr(telem, "energy", 0.45)) if telem else 0.45

        sx = self._sky_x  # (1, W) 0..1
        sy = self._sky_y  # (yh, 1) 0..1

        # ------------------------------------------------------------------
        # 1. Chord-Shifted Atmospheric Dusk/Night Sky & Flowing Aurora
        # ------------------------------------------------------------------
        # Harmonic Rhodes chord tint smoothly shifts aurora & horizon hues
        hue_shift = (L["base_hue"] + 0.15 * math.sin(self._chord_hue * math.tau)) % 1.0
        hue_alt = (hue_shift + 0.14 + 0.08 * math.cos(self._chord_hue * math.tau)) % 1.0
        chord_col_a = np.array(colorsys.hsv_to_rgb(hue_shift, 0.72, 1.0), dtype=np.float32)
        chord_col_b = np.array(colorsys.hsv_to_rgb(hue_alt, 0.76, 1.0), dtype=np.float32)

        aur_a = L["aurora_a"] * 0.58 + chord_col_a * 0.42
        aur_b = L["aurora_b"] * 0.55 + chord_col_b * 0.45
        hor_col = L["sky_hor"] * 0.80 + chord_col_a * (0.14 + 0.14 * pad)

        sky = np.empty((yh, W, 3), dtype=np.float32)
        g_vert = np.power(sy, 1.55)
        sky[:] = L["sky_zen"] * (1.0 - g_vert)[..., None] + hor_col * g_vert[..., None]

        # Subtle atmospheric city glow dome centered behind the downtown skyline
        city_dome = np.exp(-((sx - 0.50) / 0.44) ** 2) * np.exp(-((1.0 - sy) / 0.34) ** 2)
        sky += hor_col * (city_dome * (0.35 + 0.25 * pad + 0.15 * energy))[..., None]

        # Twinkling stars in upper sky
        st_x, st_y, st_ph, st_b = self._stars
        tw = st_b * (0.55 + 0.45 * np.sin(t * 1.6 + st_ph))
        np.add.at(sky, (st_y, st_x), (tw[:, None] * np.array([0.82, 0.90, 1.00], np.float32) * 0.78))

        # Two luminous flowing aurora curtains modulated by pad_env & Rhodes chords
        aur_gain = 0.26 + 0.72 * pad + 0.28 * lead
        y_rib1 = 0.26 + 0.09 * np.sin(sx * 5.4 + t * 0.38) + 0.045 * np.sin(sx * 11.2 - t * 0.52)
        dy1 = sy - y_rib1
        # Sharp bright lower edge, soft fading upper curtain
        curtain1 = np.where(dy1 < 0.0, np.exp(dy1 / 0.18), np.exp(-dy1 / 0.045))
        shimmer1 = 0.55 + 0.45 * np.sin(sx * 24.0 + t * 1.15 + dy1 * 6.0)
        sky += aur_a * (curtain1 * shimmer1 * aur_gain * 0.62)[..., None]

        y_rib2 = 0.36 + 0.07 * np.cos(sx * 4.2 - t * 0.30 + 1.2) + 0.04 * np.sin(sx * 9.5 + t * 0.44)
        dy2 = sy - y_rib2
        curtain2 = np.where(dy2 < 0.0, np.exp(dy2 / 0.15), np.exp(-dy2 / 0.040))
        shimmer2 = 0.55 + 0.45 * np.cos(sx * 19.0 - t * 0.95)
        sky += aur_b * (curtain2 * shimmer2 * aur_gain * 0.46)[..., None]

        # ------------------------------------------------------------------
        # 2. Far Distant Skyline Silhouette Layer
        # ------------------------------------------------------------------
        for fx0, fx1, fh in self._far_towers:
            ix0 = max(0, int(round(fx0 * W)))
            ix1 = min(W, int(round(fx1 * W)))
            iy0 = max(1, int(round(yh * (1.0 - fh * 0.72))))
            if ix1 > ix0 and iy0 < yh:
                sky[iy0:yh, ix0:ix1] = sky[iy0:yh, ix0:ix1] * 0.30 + L["far_bldg"] * 0.78

        # ------------------------------------------------------------------
        # 3. 16 Hero Skyscraper Towers with 16-Band Skyline Equalizer Windows
        # ------------------------------------------------------------------
        margin_x = max(1, int(round(W * 0.025)))
        usable_w = max(16, W - 2 * margin_x)
        slot_w = usable_w / 16.0
        bldg_base_y = yh

        for i, (h_frac, w_rel, has_spire, crown) in enumerate(self._towers):
            cx = margin_x + (i + 0.5) * slot_w
            tw_px = max(2, int(round(slot_w * w_rel)))
            if slot_w >= 4.0 and tw_px >= int(slot_w):
                tw_px = max(2, int(slot_w) - 1)
            bx0 = max(0, int(round(cx - tw_px * 0.5)))
            bx1 = min(W, bx0 + tw_px)
            if bx1 <= bx0:
                continue

            bh = max(4, int(round(yh * h_frac * 0.84)))
            by0 = max(2, bldg_base_y - bh)

            # Main architectural tower silhouette
            sky[by0:bldg_base_y, bx0:bx1] = L["bldg_body"]
            # Subtle illuminated right architectural rim edge for 3D tower form
            if bx1 - bx0 >= 3:
                sky[by0:bldg_base_y, bx1 - 1] = L["bldg_edge"] * (0.65 + 0.35 * pad)
            # Crown setback or bevel
            if crown == 1 and bx1 - bx0 >= 4 and by0 >= 2:
                sky[by0 - 2:by0, bx0 + 1:bx1 - 1] = L["bldg_body"]
                sky[by0 - 2, bx0 + 1:bx1 - 1] = L["bldg_edge"] * 0.9
            elif crown == 2 and bx1 - bx0 >= 5 and by0 >= 3:
                sky[by0 - 3:by0, bx0 + 1:bx1 - 1] = L["bldg_body"]
                sky[by0 - 3, bx0 + 1:bx1 - 1] = L["win_lo"] * 0.55

            # Antenna spire + blinking aviation beacon
            if has_spire and by0 >= 4:
                mid_x = (bx0 + bx1) // 2
                sp_h = max(2, min(by0 - 1, int(round(yh * 0.11))))
                sky[by0 - sp_h:by0, mid_x] = L["bldg_edge"] * 0.85
                blink = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 3.8 + i * 1.1))
                sky[by0 - sp_h, mid_x] = L["win_peak"] * (0.75 + 0.55 * blink + 0.35 * snare)

            # 16-Band Skyline Equalizer Illuminated Windows!
            eq_val = float(self._eq_smooth[i])
            peak_val = float(self._eq_peak[i])
            inner_h = max(2, bldg_base_y - by0 - 2)
            # Always keep ~16% base lobby/lower floors warmly lit; EQ drives the rest
            lit_frac = min(1.0, 0.16 + 0.84 * eq_val)
            lit_rows = max(1, int(round(inner_h * lit_frac)))
            lit_top_y = max(by0 + 1, bldg_base_y - 1 - lit_rows)

            # Window column & row strides adapt cleanly to terminal size
            win_x0 = bx0 + (1 if (bx1 - bx0) >= 4 else 0)
            win_x1 = bx1 - (1 if (bx1 - bx0) >= 4 else 0)
            if win_x1 > win_x0 and inner_h >= 2:
                step_x = 2 if (win_x1 - win_x0) >= 4 else 1
                step_y = 2 if inner_h >= 12 else 1
                xs_w = np.arange(win_x0, win_x1, step_x)
                ys_w = np.arange(by0 + 1, bldg_base_y - 1, step_y)
                if len(xs_w) > 0 and len(ys_w) > 0:
                    # Active EQ rows (from bottom up to lit_top_y)
                    active_ys = ys_w[ys_w >= lit_top_y]
                    if len(active_ys) > 0:
                        # Vertical gradient inside tower: warm/cool base -> glowing bright EQ crest
                        rel_h = (bldg_base_y - active_ys).astype(np.float32) / max(1.0, float(inner_h))
                        rel_h = np.clip(rel_h / max(0.2, lit_frac), 0.0, 1.0)
                        wcol = L["win_lo"] * (1.0 - rel_h[:, None]) + L["win_hi"] * rel_h[:, None]
                        # Slight architectural window variation (some offices brighter than others)
                        r_idx = np.arange(len(active_ys)) % 48
                        c_idx = np.arange(len(xs_w)) % 8
                        w_var = 0.68 + 0.48 * self._win_seed[i][np.ix_(r_idx, c_idx)]
                        boost = 0.72 + 0.55 * eq_val + 0.25 * kick
                        sky[np.ix_(active_ys, xs_w)] = np.clip(
                            wcol[:, None, :] * (w_var[..., None] * boost),
                            0.0,
                            1.2,
                        )
                    # Dim ambient office lights scattered above EQ level so dark towers still feel alive
                    idle_ys = ys_w[ys_w < lit_top_y]
                    if len(idle_ys) > 0:
                        r_idx = np.arange(len(idle_ys)) % 48
                        c_idx = np.arange(len(xs_w)) % 8
                        lit_idle = (self._win_seed[i][np.ix_(r_idx, c_idx)] > 0.78).astype(np.float32)
                        sky[np.ix_(idle_ys, xs_w)] += lit_idle[..., None] * (L["win_lo"] * 0.24)

            # Peak-hold glowing penthouse line on each tower
            peak_rows = max(1, int(round(inner_h * min(1.0, 0.16 + 0.84 * peak_val))))
            peak_y = max(by0, min(bldg_base_y - 2, bldg_base_y - 1 - peak_rows))
            sky[peak_y, bx0:bx1] = np.maximum(
                sky[peak_y, bx0:bx1],
                L["win_peak"] * (0.75 + 0.45 * peak_val),
            )

        # ------------------------------------------------------------------
        # 4. Suspension Bridge & Zipping Maglev Light-Trails
        # ------------------------------------------------------------------
        y_deck = max(3, min(yh - 2, int(round(yh * 0.88))))
        p1_x = int(round(W * 0.26))
        p2_x = int(round(W * 0.74))
        pyl_top = max(2, int(round(yh * 0.44)))

        # Graceful parabolic suspension catenary cables hanging DOWN between twin pylons!
        if W >= 24 and yh >= 14:
            span = max(1.0, float(p2_x - p1_x))
            xs_all = np.arange(W, dtype=np.float32)
            mid_x = 0.5 * (p1_x + p2_x)
            sag = float(y_deck - pyl_top) * 0.82
            # True suspension catenary: high at p1_x & p2_x, draping down smoothly to mid_x & outer banks
            u_mid = (xs_all - mid_x) / (0.5 * span)
            u_left = np.clip(xs_all / max(1.0, float(p1_x)), 0.0, 1.0)
            u_right = np.clip((W - 1 - xs_all) / max(1.0, float(W - 1 - p2_x)), 0.0, 1.0)
            yc = np.where(
                (xs_all >= p1_x) & (xs_all <= p2_x),
                (y_deck - 2.0) - sag * (u_mid * u_mid),
                np.where(
                    xs_all < p1_x,
                    (y_deck - 1.5) - sag * (u_left * u_left),
                    (y_deck - 1.5) - sag * (u_right * u_right),
                ),
            )
            yc_i = np.clip(np.round(yc).astype(np.int32), 0, yh - 1)
            cable_col = L["bldg_edge"] * 0.95 + L["aurora_a"] * (0.24 + 0.18 * pad)
            sky[yc_i, np.arange(W)] = np.maximum(sky[yc_i, np.arange(W)], cable_col)

            # Vertical suspender hangers spaced cleanly across the suspension span
            h_step = max(3, W // 26)
            for hx in range(2, W - 2, h_step):
                cy0 = int(yc_i[hx])
                if cy0 < y_deck:
                    sky[cy0:y_deck, hx] = np.maximum(sky[cy0:y_deck, hx], cable_col * 0.36)

            # Twin sculpted bridge pylons with glowing apex beacons
            for px_c in (p1_x, p2_x):
                pw0 = max(0, px_c - (1 if W >= 60 else 0))
                pw1 = min(W, px_c + (2 if W >= 60 else 1))
                sky[pyl_top:yh, pw0:pw1] = L["bldg_body"] * 1.15
                sky[pyl_top:yh, pw0] = L["bldg_edge"] * 0.95
                sky[pyl_top, pw0:pw1] = L["win_peak"] * (0.90 + 0.35 * kick)

        # Bridge roadway deck & spaced warm waterfront lamps
        deck_y1 = min(yh, y_deck + (2 if yh >= 28 else 1))
        sky[y_deck:deck_y1, :] = L["bldg_body"] * 0.9 + L["bldg_edge"] * 0.25
        lamp_step = max(4, W // 20)
        sky[max(0, y_deck - 1), ::lamp_step] += L["win_lo"] * 0.55

        # High-speed Maglev Light-Trails zipping across the bridge deck!
        xs_norm = (np.arange(W, dtype=np.float32) + 0.5) / max(1.0, float(W))
        mag_row = np.zeros((W, 3), dtype=np.float32)
        for m in self._maglevs:
            if m[5] < 0.5:
                continue
            mx, mdir, _, mlen, mbright, _ = m
            # Distance behind the leading nose
            behind = (mx - xs_norm) * mdir
            in_trail = (behind >= 0.0) & (behind <= mlen)
            if not np.any(in_trail):
                continue
            decay = np.zeros(W, dtype=np.float32)
            decay[in_trail] = np.exp(-behind[in_trail] / max(0.012, mlen * 0.32))
            nose = np.exp(-((xs_norm - mx) / max(0.008, 1.5 / W)) ** 2)
            mcol = L["mag_east"] if mdir > 0 else L["mag_west"]
            white = np.array([1.0, 1.0, 1.0], np.float32)
            mag_row += decay[:, None] * mcol * (mbright * 0.95) + nose[:, None] * white * (mbright * 0.90)

        sky[max(0, y_deck - 1)] += mag_row
        sky[y_deck] += mag_row * 0.85
        if y_deck - 2 >= 0:
            sky[y_deck - 2] += mag_row * 0.28

        # Optional delicate atmospheric rain in amber_rain / high hat_env
        rain_amt = min(1.0, L["rain_base"] + (0.35 * hat if L["rain_base"] > 0.05 else 0.0))
        if rain_amt > 0.08 and W >= 24 and yh >= 12:
            n_r = int(len(self._rain) * rain_amt)
            r_col = L["win_lo"] * (0.24 * rain_amt)
            for i in range(n_r):
                rx = float(self._rain[i, 0]) * W
                ry = float(self._rain[i, 1]) * yh
                rlen = max(1.5, float(self._rain[i, 3]) * yh)
                steps = max(2, min(5, int(rlen)))
                for s in range(steps):
                    frac = s / float(steps)
                    xi = int(rx - frac * rlen * 0.18)
                    yi = int(ry + frac * rlen)
                    if 0 <= xi < W and 0 <= yi < yh:
                        sky[yi, xi] += r_col * (0.5 + 0.5 * frac)

        px[:yh] = sky

        # ------------------------------------------------------------------
        # 5. Fresnel-Rippled Waterfront (Gerstner swells + skyline reflection)
        # ------------------------------------------------------------------
        wh = H - yh
        if wh > 0:
            xw = self._xw
            zw = self._zw
            sx_w = np.zeros_like(xw)
            sz_w = np.zeros_like(xw)
            bass_wave = 1.0 + 0.55 * sub + 0.45 * kick

            for k, amp, dx, dz, omega, ph, lod in self._sw:
                phase = k * (xw * dx + zw * dz) - omega * t + ph
                slope = (k * amp * bass_wave) * np.cos(phase) * lod
                sx_w += slope * dx
                sz_w += slope * dz

            # Analytical wave surface normal N = normalize(-sx, 1, -sz)
            inv_len = 1.0 / np.sqrt(sx_w * sx_w + 1.0 + sz_w * sz_w)
            nx = -sx_w * inv_len
            ny = inv_len
            nz = -sz_w * inv_len

            # View ray V (pointing from eye toward water pixel); cos_theta = -V . N
            vx = self._view[..., 0]
            vy = self._view[..., 1]
            vz = self._view[..., 2]
            cos_th = np.clip(-(vx * nx + vy * ny + vz * nz), 0.0, 1.0)
            fresnel = 0.07 + 0.93 * np.power(1.0 - cos_th, 4.0)

            # Map rippled reflection back into the skyline buffer!
            # Base reflection mirrors vertically with slight perspective foreshortening
            wy_frac = (np.arange(wh, dtype=np.float32) + 0.5) / max(1.0, float(wh))
            base_sy = (yh - 1) - np.power(wy_frac[:, None], 0.88) * (yh * 0.94)
            base_sx = np.arange(W, dtype=np.float32)[None, :]

            # Wave slope + fine bay ripple shimmer -> luminous shimmering skyscraper light-pillars!
            row_rip = np.sin(wy_frac[:, None] * 68.0 - t * 4.8 + base_sx * 0.14) * (0.85 + 1.35 * wy_frac[:, None])
            distort_x = nx * (W * 0.42 * (0.35 + 0.95 * wy_frac[:, None])) + row_rip * (0.65 + 0.85 * sub + 0.55 * kick)
            distort_y = nz * (yh * 0.65 * (0.35 + 0.95 * wy_frac[:, None]))
            ref_x = np.clip(np.round(base_sx + distort_x).astype(np.int32), 0, W - 1)
            ref_y = np.clip(np.round(base_sy + distort_y).astype(np.int32), 0, yh - 1)
            refl = sky[ref_y, ref_x]

            # Shimmering vertical & horizontal light-pillar blur across wave crests
            ref_y2 = np.clip(np.round(base_sy - distort_y * 0.75).astype(np.int32), 0, yh - 1)
            ref_x2 = np.clip(np.round(base_sx - distort_x * 0.55).astype(np.int32), 0, W - 1)
            refl = refl * 0.52 + sky[ref_y2, ref_x] * 0.28 + sky[ref_y, ref_x2] * 0.20

            # Horizontal wave ripple luminance modulation (authentic dark troughs & bright wave crests)
            wave_bands = 0.78 + 0.28 * np.sin(wy_frac[:, None] * 54.0 - t * 3.6 + nz * 14.0)
            refl *= wave_bands[..., None]

            # Water crest specular sparkle catching skyline & maglev glow
            crest = np.power(np.clip(np.abs(nz) * 4.5 + np.abs(nx) * 2.5, 0.0, 1.0), 3.2)
            # Horizontal column brightness from the skyline above boosts wave glints right below lit towers!
            col_luma = np.mean(sky[max(0, yh - max(4, yh // 3)):yh], axis=0)  # (W, 3)
            glint = crest[..., None] * col_luma[None, :, :] * (0.75 + 0.45 * energy)

            water = (
                L["water_deep"] * (1.0 - 0.68 * fresnel)[..., None]
                + refl * (0.28 + 0.72 * fresnel)[..., None]
                + glint
            )

            # Soft glowing horizon waterline seam
            seam = np.exp(-wy_frac[:, None] * 18.0)[..., None] * (L["aurora_a"] * 0.18 + L["win_lo"] * 0.15)
            water += seam

            px[yh:] = water

        np.clip(px, 0.0, 1.0, out=px)
        return px

    def draw_overlay(self, cv, telem=None) -> None:
        # Clean unobstructed Liquid D&B waterfront panorama
        pass
