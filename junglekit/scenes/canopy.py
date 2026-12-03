# SPDX-License-Identifier: AGPL-3.0-or-later
"""Neon Jungle Canopy — nocturnal rainforest, ferns, vines, lightning & bass river."""

from __future__ import annotations

import math
import numpy as np

from .base import Scene

# Variant palettes
_LOOKS = {
    "monsoon": {
        "sky_top": np.array([0.014, 0.032, 0.068], np.float32),
        "sky_hor": np.array([0.045, 0.135, 0.175], np.float32),
        "cloud": np.array([0.09, 0.19, 0.28], np.float32),
        "moon": np.array([0.82, 0.95, 1.00], np.float32),
        "beam": np.array([0.16, 0.44, 0.56], np.float32),
        "mist": np.array([0.10, 0.34, 0.36], np.float32),
        "far_tree": np.array([0.022, 0.075, 0.088], np.float32),
        "mid_leaf": np.array([0.018, 0.095, 0.068], np.float32),
        "fg_leaf": np.array([0.010, 0.052, 0.038], np.float32),
        "biolum": np.array([0.12, 0.92, 0.68], np.float32),
        "spore_a": np.array([0.24, 1.00, 0.72], np.float32),
        "spore_b": np.array([0.32, 0.84, 1.00], np.float32),
        "bolt": np.array([0.74, 0.92, 1.00], np.float32),
        "rain": np.array([0.42, 0.72, 0.88], np.float32),
        "river_deep": np.array([0.010, 0.050, 0.064], np.float32),
        "rain_base": 0.55,
        "biolum_base": 0.32,
    },
    "biolum": {
        "sky_top": np.array([0.022, 0.012, 0.062], np.float32),
        "sky_hor": np.array([0.052, 0.125, 0.185], np.float32),
        "cloud": np.array([0.12, 0.14, 0.30], np.float32),
        "moon": np.array([0.74, 0.96, 0.98], np.float32),
        "beam": np.array([0.14, 0.52, 0.58], np.float32),
        "mist": np.array([0.12, 0.44, 0.48], np.float32),
        "far_tree": np.array([0.028, 0.055, 0.105], np.float32),
        "mid_leaf": np.array([0.018, 0.085, 0.095], np.float32),
        "fg_leaf": np.array([0.012, 0.042, 0.058], np.float32),
        "biolum": np.array([0.16, 1.00, 0.88], np.float32),
        "spore_a": np.array([0.18, 1.00, 0.82], np.float32),
        "spore_b": np.array([0.96, 0.28, 0.88], np.float32),
        "bolt": np.array([0.76, 0.68, 1.00], np.float32),
        "rain": np.array([0.28, 0.86, 0.92], np.float32),
        "river_deep": np.array([0.012, 0.042, 0.072], np.float32),
        "rain_base": 0.22,
        "biolum_base": 0.88,
    },
    "dub_dawn": {
        "sky_top": np.array([0.065, 0.024, 0.092], np.float32),
        "sky_hor": np.array([0.460, 0.185, 0.115], np.float32),
        "cloud": np.array([0.34, 0.16, 0.22], np.float32),
        "moon": np.array([1.00, 0.86, 0.56], np.float32),
        "beam": np.array([0.62, 0.36, 0.16], np.float32),
        "mist": np.array([0.48, 0.24, 0.14], np.float32),
        "far_tree": np.array([0.085, 0.065, 0.075], np.float32),
        "mid_leaf": np.array([0.045, 0.092, 0.045], np.float32),
        "fg_leaf": np.array([0.020, 0.048, 0.024], np.float32),
        "biolum": np.array([0.98, 0.74, 0.20], np.float32),
        "spore_a": np.array([1.00, 0.82, 0.26], np.float32),
        "spore_b": np.array([0.36, 0.96, 0.44], np.float32),
        "bolt": np.array([1.00, 0.90, 0.68], np.float32),
        "rain": np.array([0.86, 0.64, 0.46], np.float32),
        "river_deep": np.array([0.045, 0.036, 0.048], np.float32),
        "rain_base": 0.30,
        "biolum_base": 0.45,
    },
}


def _draw_bolt_seg(px: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                   color: np.ndarray, width: float, gain: float) -> None:
    """Additive jagged lightning segment with bright core & electric halo."""
    H, W, _ = px.shape
    pad = int(math.ceil(width * 3.0 + 2.0))
    bx0 = max(0, int(math.floor(min(x0, x1))) - pad)
    bx1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
    by0 = max(0, int(math.floor(min(y0, y1))) - pad)
    by1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
    if bx0 >= bx1 or by0 >= by1:
        return
    dx = x1 - x0
    dy = y1 - y0
    len2 = dx * dx + dy * dy + 1e-6
    xs = np.arange(bx0, bx1, dtype=np.float32)[None, :]
    ys = np.arange(by0, by1, dtype=np.float32)[:, None]
    t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / len2, 0.0, 1.0)
    d2 = (xs - (x0 + t * dx)) ** 2 + (ys - (y0 + t * dy)) ** 2
    core = np.exp(-d2 / (width * width * 0.5 + 1e-5))
    halo = np.exp(-d2 / (width * width * 5.5 + 1e-5)) * 0.45
    white = np.array([1.0, 1.0, 1.0], np.float32)
    px[by0:by1, bx0:bx1] += ((core * gain)[..., None] * (0.55 * white + 0.45 * color)
                             + (halo * gain)[..., None] * color)


class CanopyScene(Scene):
    key = "canopy"
    title = "Neon Jungle Canopy"
    subtitle = "nocturnal rainforest, lightning & bass river"
    default_genre = "jungle"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.22
    gamma = 0.80
    floor = 0.04
    edges = False
    variants = ("monsoon", "biolum", "dub_dawn")
    variant_labels = ("Monsoon", "Biolum", "Dub Dawn")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not hasattr(self, "rng") or self.rng is None:
            self.rng = np.random.default_rng(707)

        # Lightning state
        self._flash = 0.0
        self._flash_cd = 0.0
        self._flash_x = 0.48
        self._bolt_segs: list[tuple[float, float, float, float, float]] = []
        self._prev_snare = 0.0
        self._prev_fx = 0.0
        self._wind_phase = 0.0
        self._bass_ring_t = 0.0

        # Bioluminescent spores (72 particles in normalized [0..1] coords):
        # [x, y, vy, drift_amp, drift_freq, phase, size, color_mix]
        n_sp = 72
        self._spores = np.column_stack([
            self.rng.uniform(0.04, 0.96, n_sp),
            self.rng.uniform(0.08, 0.68, n_sp),
            self.rng.uniform(0.035, 0.11, n_sp),
            self.rng.uniform(0.010, 0.038, n_sp),
            self.rng.uniform(0.6, 2.2, n_sp),
            self.rng.uniform(0.0, math.tau, n_sp),
            self.rng.uniform(0.6, 1.5, n_sp),
            self.rng.uniform(0.0, 1.0, n_sp),
        ]).astype(np.float32)

        # Monsoon rain particles (130 streaks): [x, y, speed, length, depth]
        n_rain = 130
        self._rain = np.column_stack([
            self.rng.uniform(0.0, 1.0, n_rain),
            self.rng.uniform(0.0, 0.72, n_rain),
            self.rng.uniform(0.75, 1.55, n_rain),
            self.rng.uniform(0.035, 0.085, n_rain),
            self.rng.uniform(0.35, 1.0, n_rain),
        ]).astype(np.float32)

        # Hanging vines: (x0_norm, length_norm, sway_amp, sway_freq, phase, has_glow_nodes)
        self._vines = [
            (0.07, 0.50, 0.020, 0.85, 0.4, True),
            (0.14, 0.36, 0.016, 1.15, 1.9, True),
            (0.22, 0.44, 0.022, 0.92, 3.2, False),
            (0.31, 0.26, 0.014, 1.35, 0.8, True),
            (0.41, 0.21, 0.012, 1.10, 4.5, False),
            (0.66, 0.24, 0.014, 1.25, 2.1, True),
            (0.76, 0.42, 0.020, 0.95, 5.1, True),
            (0.85, 0.48, 0.022, 0.82, 1.3, False),
            (0.92, 0.54, 0.018, 0.90, 3.8, True),
        ]

        # Tropical fern fronds: (x0, y0, angle_rad, length, width, droop, n_leaflets, sway_phase, layer)
        # Bold graceful lush tropical fern silhouettes framing the rainforest clearing
        self._ferns = [
            # Left bank lower foreground ferns
            (-0.02, 0.98, -0.52, 0.36, 0.088, 0.28, 7, 0.3, 1),
            (-0.01, 0.85, -0.18, 0.31, 0.078, 0.34, 6, 1.4, 1),
            (0.05, 1.02, -0.95, 0.33, 0.076, 0.24, 7, 2.5, 1),
            (0.00, 0.62, 0.16, 0.27, 0.068, 0.38, 6, 3.7, 0),
            # Right bank lower foreground ferns
            (1.02, 0.98, math.pi + 0.52, 0.38, 0.090, -0.28, 7, 0.9, 1),
            (1.01, 0.84, math.pi + 0.18, 0.32, 0.078, -0.34, 6, 2.1, 1),
            (0.95, 1.02, math.pi + 0.95, 0.32, 0.074, -0.22, 7, 4.2, 1),
            (1.00, 0.60, math.pi - 0.16, 0.28, 0.068, -0.36, 6, 5.0, 0),
            # Upper overhanging palm/fern boughs
            (-0.02, 0.10, 0.24, 0.32, 0.070, 0.32, 6, 1.8, 0),
            (1.02, 0.09, math.pi - 0.26, 0.33, 0.072, -0.32, 6, 4.6, 0),
        ]

        self._cache_shape = (0, 0)
        self._sky_x = None
        self._sky_y = None
        self._far_ridge = None
        self._mid_ridge = None
        self._top_canopy = None

    def _spawn_lightning(self) -> None:
        self._flash = 1.0
        self._flash_cd = 0.26
        fx = float(self.rng.uniform(0.24, 0.76))
        self._flash_x = fx
        segs: list[tuple[float, float, float, float, float]] = []
        # Main jagged trunk from top cloud to ~0.78 of sky height
        x, y = fx, 0.02
        steps = 8
        for s in range(steps):
            ny = y + float(self.rng.uniform(0.075, 0.115))
            nx = float(np.clip(x + self.rng.uniform(-0.065, 0.065), 0.10, 0.90))
            segs.append((x, y, nx, ny, 1.0))
            # Occasional fork branch
            if s in (2, 4, 5) and self.rng.random() < 0.78:
                bx, by = nx, ny
                bdir = -1.0 if self.rng.random() < 0.5 else 1.0
                for _ in range(3):
                    bnx = float(np.clip(bx + bdir * self.rng.uniform(0.02, 0.065), 0.06, 0.94))
                    bny = by + float(self.rng.uniform(0.055, 0.095))
                    segs.append((bx, by, bnx, bny, 0.58))
                    bx, by = bnx, bny
            x, y = nx, ny
            if y > 0.85:
                break
        self._bolt_segs = segs

    def _ensure_grid(self, H: int, W: int) -> None:
        if self._cache_shape == (H, W):
            return
        self._cache_shape = (H, W)
        yr = max(4, int(H * 0.68))
        xs = (np.arange(W, dtype=np.float32) + 0.5) / max(1.0, float(W))
        ys = (np.arange(yr, dtype=np.float32) + 0.5) / max(1.0, float(yr))
        self._sky_x = xs[None, :]
        self._sky_y = ys[:, None]

        # Far misty rainforest valley ridges (dips LOWER in center to frame moon & moonbeams!)
        r_far = (
            0.46
            + 0.06 * np.sin(xs * 6.4 + 0.7)
            + 0.035 * np.sin(xs * 14.5 + 2.1)
            + 0.020 * np.sin(xs * 31.0 - 0.5)
            + 0.20 * np.exp(-((xs - 0.52) / 0.24) ** 2)  # true open river valley clearing in center
        )
        self._far_ridge = np.clip(r_far, 0.30, 0.86).astype(np.float32)

        # Mid-ground lush rainforest tree crowns bordering left & right riverbanks
        valley = np.exp(-((xs - 0.50) / 0.30) ** 2)
        crown_bumps = 0.040 * np.sin(xs * 22.0 + 1.1) + 0.022 * np.sin(xs * 47.0 + 0.4)
        self._mid_ridge = np.clip(0.50 + 0.38 * valley + crown_bumps, 0.32, 0.96).astype(np.float32)

        # Overhanging upper canopy silhouette (arch framing moon clearing)
        arch = 0.14 + 0.16 * (1.0 - np.exp(-((xs - 0.53) / 0.36) ** 2))
        arch += 0.026 * np.sin(xs * 27.0 + 0.8) + 0.015 * np.cos(xs * 55.0)
        self._top_canopy = np.clip(arch, 0.04, 0.36).astype(np.float32)

    def update(self, dt: float, telem=None) -> None:
        dt = float(min(max(dt, 0.0), 0.1))
        self.t = getattr(self, "t", 0.0) + dt

        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        fx = float(getattr(telem, "fx_env", 0.0)) if telem else 0.0
        pad = float(getattr(telem, "pad_env", 0.35)) if telem else 0.35
        hat = float(getattr(telem, "hat_env", 0.25)) if telem else 0.25
        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        energy = float(getattr(telem, "energy", 0.4)) if telem else 0.4

        self._wind_phase += dt * (1.1 + 0.8 * energy + 0.4 * hat)
        self._bass_ring_t += dt * (2.2 + 2.5 * kick)

        # Lightning trigger on snare / fx transients
        self._flash_cd = max(0.0, self._flash_cd - dt)
        trigger_snare = snare > 0.62 and self._prev_snare <= 0.62
        trigger_fx = fx > 0.58 and self._prev_fx <= 0.58
        if (trigger_snare or trigger_fx) and self._flash_cd <= 0.0:
            self._spawn_lightning()
        elif self._flash < 0.02 and (snare > 0.84 or fx > 0.80) and self._flash_cd <= 0.0:
            self._spawn_lightning()
        self._flash *= math.exp(-6.8 * dt)
        self._prev_snare = snare
        self._prev_fx = fx

        # Rise floating bioluminescent spores (accelerated by pad_env)
        rise_boost = 0.65 + 2.2 * pad
        self._spores[:, 1] -= self._spores[:, 2] * dt * rise_boost
        wrapped = self._spores[:, 1] < 0.04
        if np.any(wrapped):
            cnt = int(np.sum(wrapped))
            self._spores[wrapped, 1] = self.rng.uniform(0.62, 0.70, cnt).astype(np.float32)
            self._spores[wrapped, 0] = self.rng.uniform(0.06, 0.94, cnt).astype(np.float32)

        # Advance monsoon rain streaks
        rain_spd = 0.75 + 1.35 * hat + 0.35 * energy
        self._rain[:, 1] += self._rain[:, 2] * dt * rain_spd
        self._rain[:, 0] -= self._rain[:, 2] * dt * rain_spd * 0.24
        out = self._rain[:, 1] > 0.74
        if np.any(out):
            cnt = int(np.sum(out))
            self._rain[out, 1] = self.rng.uniform(-0.08, 0.04, cnt).astype(np.float32)
            self._rain[out, 0] = self.rng.uniform(0.0, 1.18, cnt).astype(np.float32)
        self._rain[:, 0] %= 1.18

    def _draw_fern(self, sky: np.ndarray, yr: int, W: int, spec: tuple,
                   leaf_col: np.ndarray, rim_col: np.ndarray, biolum_amt: float,
                   flash_amt: float, kick: float) -> None:
        x0n, y0n, base_ang, length_n, width_n, droop, n_leaf, phase, _ = spec
        sway = (0.095 * math.sin(self._wind_phase + phase)
                + 0.042 * math.sin(self._wind_phase * 2.1 + phase * 1.7)
                + 0.055 * kick * math.sin(phase * 3.0))
        ang = base_ang + sway
        scale = float(min(W, yr))
        L = length_n * max(W * 0.85, yr * 1.15)
        max_w = max(1.6, width_n * scale)
        x0 = x0n * W
        y0 = y0n * yr

        ca = math.cos(ang)
        sa = math.sin(ang)
        # Estimate conservative bounding box along curved frond
        end_x = x0 + ca * L
        end_y = y0 + sa * L + abs(droop) * L * 0.45
        pad = int(math.ceil(max_w * 1.4 + abs(droop) * L * 0.35 + 2.0))
        bx0 = max(0, int(math.floor(min(x0, end_x))) - pad)
        bx1 = min(W, int(math.ceil(max(x0, end_x))) + pad + 1)
        by0 = max(0, int(math.floor(min(y0, end_y))) - pad)
        by1 = min(yr, int(math.ceil(max(y0, end_y))) + pad + 1)
        if bx0 >= bx1 or by0 >= by1:
            return

        xs = np.arange(bx0, bx1, dtype=np.float32)[None, :] - x0
        ys = np.arange(by0, by1, dtype=np.float32)[:, None] - y0
        along = xs * ca + ys * sa
        perp = -xs * sa + ys * ca
        u = along / max(1.0, L)
        # Parabolic frond droop
        perp_c = perp - droop * L * 0.34 * (u * u)

        # Tropical sword-fern taper + lush rounded pinnae leaflets (clean botanical silhouette!)
        u_clip = np.clip(u, 0.0, 1.0)
        envelope = np.sin(math.pi * np.power(u_clip, 0.72)) * (1.0 - 0.22 * u_clip)
        serration = 0.56 + 0.44 * np.abs(np.sin(u_clip * (n_leaf * math.pi)))
        half_w = max_w * envelope * serration

        dist = np.abs(perp_c)
        in_len = (u >= 0.0) & (u <= 1.0)
        mask = in_len & (dist <= half_w)
        if not np.any(mask):
            return

        # Clean central stem + soft bioluminescent leaf sheen (no pixel-confetti edges!)
        stem = in_len & (dist <= max(0.55, max_w * 0.12))
        tip_band = mask & (u_clip > 0.68) & (dist >= half_w * 0.65)
        sub = sky[by0:by1, bx0:bx1]

        # Lush dark emerald body with subtle moonlight depth & gentle inner glow
        body_glow = (0.10 + 0.16 * biolum_amt + 0.18 * flash_amt) * np.clip(1.0 - dist / np.maximum(half_w, 1e-4), 0.0, 1.0)
        shade = (0.85 + 0.45 * u_clip)[..., None] * leaf_col + rim_col * body_glow[..., None]
        sub[mask] = shade[mask]
        if biolum_amt > 0.08 or flash_amt > 0.08:
            sub[stem] += rim_col * (0.18 * biolum_amt + 0.24 * flash_amt)
            sub[tip_band] += rim_col * (0.28 * biolum_amt + 0.40 * flash_amt)

    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W, _ = px.shape
        if H <= 0 or W <= 0:
            return px
        self._ensure_grid(H, W)

        vname = self.variants[int(getattr(self, "variant", 0)) % len(self.variants)]
        L = _LOOKS[vname]

        kick = float(getattr(telem, "kick_env", 0.0)) if telem else 0.0
        snare = float(getattr(telem, "snare_env", 0.0)) if telem else 0.0
        hat = float(getattr(telem, "hat_env", 0.25)) if telem else 0.25
        sub = float(getattr(telem, "sub_env", 0.25)) if telem else 0.25
        pad = float(getattr(telem, "pad_env", 0.35)) if telem else 0.35
        lead = float(getattr(telem, "lead_env", 0.2)) if telem else 0.2
        fx = float(getattr(telem, "fx_env", 0.0)) if telem else 0.0

        yr = max(4, int(H * 0.68))
        sky = np.empty((yr, W, 3), dtype=np.float32)
        sx = self._sky_x  # (1, W) in 0..1
        sy = self._sky_y  # (yr, 1) in 0..1
        t = self.t

        # ------------------------------------------------------------------
        # 1. Sky Gradient, Storm Clouds & Lightning Cloud Glow
        # ------------------------------------------------------------------
        grad = np.power(sy, 1.35)
        sky[:] = L["sky_top"] * (1.0 - grad)[..., None] + L["sky_hor"] * grad[..., None]

        # Multi-octave drifting monsoon storm clouds
        c1 = np.sin(sx * 7.2 + t * 0.16 + np.sin(sy * 5.0) * 0.6)
        c2 = np.cos(sx * 14.8 - t * 0.24 + sy * 8.4)
        c3 = np.sin((sx * 23.0 + sy * 15.0) + t * 0.32)
        clouds = np.clip(0.5 + 0.26 * c1 + 0.16 * c2 + 0.10 * c3, 0.0, 1.0)
        cloud_mask = np.clip(1.0 - sy * 1.15, 0.0, 1.0) * clouds
        sky += L["cloud"] * (cloud_mask * 0.58)[..., None]

        # Lightning illuminates storm clouds dramatically around bolt
        flash = min(1.0, self._flash + 0.35 * snare * (1.0 if snare > 0.72 else 0.0) + 0.25 * fx)
        if flash > 0.02:
            bolt_dist = np.hypot((sx - self._flash_x) * 1.4, (sy - 0.22) * 1.6)
            cloud_lit = np.exp(-bolt_dist * 2.4) * (0.45 + 0.95 * clouds) * flash
            sky += L["bolt"] * (cloud_lit * 0.95)[..., None]

        # ------------------------------------------------------------------
        # 2. Luminous Moon & Volumetric Moonbeams
        # ------------------------------------------------------------------
        mx, my = 0.54, 0.23
        aspect = W / max(1.0, float(yr))
        md = np.hypot((sx - mx) * aspect, sy - my)
        moon_r = 0.095
        moon_disc = np.clip((moon_r - md) / 0.018 + 0.5, 0.0, 1.0)
        moon_halo = np.exp(-md / 0.26) * (0.42 + 0.22 * pad) + np.exp(-md / 0.11) * 0.48
        sky += L["moon"] * (moon_disc * 1.05 + moon_halo * 0.55)[..., None]

        # Volumetric angled moonbeams piercing down through canopy gaps
        ray_u = (sx - mx) * 1.15 + (sy - my) * 0.42
        beam_pat = (
            0.55
            + 0.45 * np.sin(ray_u * 26.0 + 0.6 * math.sin(self._wind_phase * 0.7))
        ) * (0.5 + 0.5 * np.cos(ray_u * 13.0 - 0.4))
        beam_cone = np.exp(-((ray_u) / 0.48) ** 2) * np.clip((sy - my + 0.10) * 1.4, 0.0, 1.0)
        beam_gain = (0.28 + 0.42 * pad + 0.22 * lead + 0.35 * flash) * (1.0 - 0.25 * sy)
        sky += L["beam"] * (beam_pat * beam_cone * beam_gain)[..., None]

        # Draw forked electric lightning bolt behind mid-canopy
        if self._flash > 0.08 and self._bolt_segs:
            bw = max(0.75, min(W, yr) * 0.012)
            for x0, y0, x1, y1, br in self._bolt_segs:
                _draw_bolt_seg(sky, x0 * W, y0 * yr, x1 * W, y1 * yr, L["bolt"], bw * br, self._flash * br * 1.35)

        # ------------------------------------------------------------------
        # 3. Far Rainforest Ridges + Mist Bank + Mid-ground Trees
        # ------------------------------------------------------------------
        # Far mountain/canopy ridge
        far_mask = sy >= self._far_ridge[None, :]
        far_haze = np.clip((sy - self._far_ridge[None, :]) / 0.30, 0.0, 1.0)
        far_col = L["far_tree"] * (1.0 - 0.35 * far_haze)[..., None] + L["bolt"] * (flash * 0.16)
        sky = np.where(far_mask[..., None], far_col, sky)

        # Rolling horizon jungle mist drifting above the river
        mist_wave = 0.5 + 0.5 * np.sin(sx * 9.0 + t * 0.55) * np.cos(sx * 19.0 - t * 0.35)
        mist_band = np.exp(-((sy - 0.94) / 0.18) ** 2) * (0.45 + 0.55 * mist_wave)
        sky += L["mist"] * (mist_band * (0.52 + 0.42 * pad + 0.28 * sub + 0.35 * flash))[..., None]

        # Mid-ground rainforest trees & side trunks framing the river valley
        sway_px = 0.012 * math.sin(self._wind_phase * 0.85)
        mid_y = self._mid_ridge[None, :] + sway_px * (1.0 - sy)
        mid_mask = sy >= mid_y
        rim_mid = (sy >= mid_y) & (sy < mid_y + 0.032)
        sky = np.where(mid_mask[..., None], L["mid_leaf"], sky)
        if flash > 0.05 or pad > 0.2:
            rim_gain = flash * 0.72 + (L["biolum_base"] + 0.35 * pad) * 0.22
            sky += np.where(rim_mid[..., None], L["biolum"] * rim_gain, 0.0)

        # Upper overhanging canopy arch
        top_y = self._top_canopy[None, :] + 0.010 * np.sin(sx * 16.0 + self._wind_phase)
        top_mask = sy <= top_y
        top_rim = (sy <= top_y) & (sy > top_y - 0.028)
        sky = np.where(top_mask[..., None], L["fg_leaf"], sky)
        if flash > 0.05:
            sky += np.where(top_rim[..., None], L["bolt"] * (flash * 0.58), 0.0)

        # ------------------------------------------------------------------
        # 4. Hanging Vines (organic curved pendulum sway + glowing dew nodes)
        # ------------------------------------------------------------------
        biolum_amt = min(1.0, L["biolum_base"] + 0.55 * pad + 0.25 * lead)
        for vx0, vlen, vamp, vfreq, vph, has_nodes in self._vines:
            y_end = max(2, min(yr, int(vlen * yr)))
            ys_v = np.arange(0, y_end, dtype=np.float32)
            frac = ys_v / max(1.0, float(yr))
            # Natural organic S-curve + wind pendulum sway
            curve = (0.016 * W) * np.sin(frac * 9.5 + vph) * np.power(frac, 0.8)
            xv = vx0 * W + curve + vamp * 1.4 * W * math.sin(self._wind_phase * vfreq + vph) * np.power(frac, 1.45)
            xi = np.clip(np.round(xv).astype(np.int32), 0, W - 1)
            yi = ys_v.astype(np.int32)
            sky[yi, xi] = L["fg_leaf"] * 1.15 + L["biolum"] * (0.14 * biolum_amt + 0.22 * flash)
            if has_nodes and y_end >= 8:
                node_idx = np.arange(5, y_end, max(5, yr // 10))
                nx = xi[node_idx]
                ny = yi[node_idx]
                pulse = 0.55 + 0.45 * math.sin(t * 2.8 + vph)
                sky[ny, nx] += L["biolum"] * (0.58 * biolum_amt * pulse + 0.22 * hat)

        # ------------------------------------------------------------------
        # 5. Swaying Layered Tropical Ferns (foreground & mid-bank)
        # ------------------------------------------------------------------
        if W >= 20 and yr >= 10:
            for spec in self._ferns:
                lcol = L["fg_leaf"] if spec[8] == 1 else L["mid_leaf"]
                self._draw_fern(sky, yr, W, spec, lcol, L["biolum"], biolum_amt, flash, kick)

        # ------------------------------------------------------------------
        # 6. Bioluminescent Floating Spores (delicate embers, rising on pad_env)
        # ------------------------------------------------------------------
        if W >= 16 and yr >= 8:
            sp_gain = 0.42 + 0.95 * pad + 0.35 * lead
            sp_x = (self._spores[:, 0] + self._spores[:, 3] * np.sin(t * self._spores[:, 4] + self._spores[:, 5])) * W
            sp_y = (self._spores[:, 1] / 0.70) * yr
            sp_ix = np.round(sp_x).astype(np.int32)
            sp_iy = np.round(sp_y).astype(np.int32)
            valid = (sp_ix >= 1) & (sp_ix < W - 1) & (sp_iy >= 1) & (sp_iy < yr - 1)
            for idx in np.nonzero(valid)[0]:
                ix, iy = int(sp_ix[idx]), int(sp_iy[idx])
                twinkle = 0.45 + 0.55 * math.sin(t * 3.2 + float(self._spores[idx, 5]))
                mix = float(self._spores[idx, 7])
                sz = float(self._spores[idx, 6])
                scol = (L["spore_a"] * (1.0 - mix) + L["spore_b"] * mix) * (sp_gain * twinkle)
                sky[iy, ix] += scol * (0.95 if sz < 1.15 else 1.20)
                # Subtle soft horizontal/diagonal bloom only on largest floating embers (avoids blocky '+' sprites)
                if sz >= 1.25:
                    halo = scol * (0.18 + 0.14 * pad)
                    sky[iy, ix - 1] += halo
                    sky[iy, ix + 1] += halo
                    sky[iy - 1, ix] += halo * 0.7
                    sky[iy + 1, ix] += halo * 0.7

        # ------------------------------------------------------------------
        # 7. Monsoon Rain Streaks (modulated by hat_env)
        # ------------------------------------------------------------------
        rain_lvl = min(1.0, L["rain_base"] + 0.78 * hat + 0.18 * snare)
        n_active_rain = int(len(self._rain) * np.clip(rain_lvl, 0.15, 1.0))
        if n_active_rain > 0 and yr >= 8 and W >= 16:
            r_col = L["rain"] * (0.32 + 0.58 * rain_lvl + 0.38 * flash)
            for i in range(n_active_rain):
                rx = float(self._rain[i, 0]) * W
                ry = float(self._rain[i, 1] / 0.72) * yr
                rlen = max(1.5, float(self._rain[i, 3]) * yr * (0.75 + 0.7 * hat))
                rdep = float(self._rain[i, 4])
                steps = max(2, min(6, int(rlen)))
                for s in range(steps):
                    frac = s / float(steps)
                    px_i = int(rx - frac * rlen * 0.24)
                    py_i = int(ry + frac * rlen)
                    if 0 <= px_i < W and 0 <= py_i < yr:
                        sky[py_i, px_i] += r_col * (rdep * (0.4 + 0.6 * frac))

        # Copy upper rainforest into output buffer
        px[:yr] = sky

        # ------------------------------------------------------------------
        # 8. Rippling Bass-Distorted Jungle River Reflection (bottom 32%)
        # ------------------------------------------------------------------
        rh = H - yr
        if rh > 0:
            d = (np.arange(rh, dtype=np.float32) + 0.5) / max(1.0, float(rh))  # 0 (horizon) .. 1 (near)
            d_col = d[:, None]
            x_idx = np.arange(W, dtype=np.float32)[None, :]

            # Perspective water frequency increases toward horizon
            persp = 1.0 / (d_col + 0.08)
            bass_amp = 0.55 + 2.6 * sub + 1.9 * kick
            wave_x = (
                np.sin(persp * 2.1 - t * 4.4 + x_idx * 0.09)
                + 0.55 * np.sin(persp * 4.3 + t * 6.2 - x_idx * 0.17)
            ) * (bass_amp * (0.45 + 1.35 * d_col) * max(0.5, W / 110.0))

            wave_y = np.sin(persp * 3.1 - t * 5.0) * (0.5 + 1.6 * sub + 1.2 * kick) * (0.3 + 0.9 * d_col)

            src_y = np.clip(
                np.round((yr - 1) - np.power(d_col, 0.92) * (yr * 0.88) + wave_y).astype(np.int32),
                0,
                yr - 1,
            )
            src_x = np.clip(np.round(x_idx + wave_x).astype(np.int32), 0, W - 1)
            refl = sky[src_y, src_x]

            # Fresnel & water absorption
            fresnel = (0.32 + 0.56 * np.power(1.0 - d_col, 1.8))[..., None]
            river = L["river_deep"] * (1.0 - fresnel * 0.6) + refl * (0.42 + 0.52 * fresnel)

            # Rippling horizontal moon & lightning glint down river center
            rx_norm = x_idx / max(1.0, float(W))
            glint_env = np.exp(-((rx_norm - mx) / (0.10 + 0.14 * d_col)) ** 2)
            glint_rip = np.power(
                np.clip(0.5 + 0.5 * np.sin(persp * 5.2 - t * 6.5 + rx_norm * 18.0), 0.0, 1.0),
                6.0,
            )
            river += L["moon"] * (glint_env * glint_rip * (0.42 + 0.35 * flash + 0.25 * sub))[..., None]

            # Expanding bass shockwave ripples across the jungle river
            bass_wave = np.power(
                np.clip(0.5 + 0.5 * np.sin(d_col * 16.0 - self._bass_ring_t * 2.4), 0.0, 1.0),
                8.0,
            ) * (0.42 * sub + 0.52 * kick) * (1.0 - 0.35 * d_col)
            river += L["biolum"] * (bass_wave * 0.65)[..., None]

            # Subtle horizon shoreline blend
            shore_glow = np.exp(-d_col * 16.0)[..., None] * (L["mist"] * 0.35)
            river += shore_glow

            # Dark muddy/mossy foreground riverbanks on far left & right bottom corners
            bank_l = rx_norm < (0.14 * np.power(d_col, 1.4) + 0.02 * np.sin(d_col * 12.0))
            bank_r = rx_norm > (1.0 - 0.14 * np.power(d_col, 1.4) - 0.02 * np.cos(d_col * 11.0))
            bank = bank_l | bank_r
            river = np.where(bank[..., None], L["fg_leaf"] * 0.75, river)

            px[yr:] = river

        np.clip(px, 0.0, 1.0, out=px)
        return px

    def draw_overlay(self, cv, telem=None) -> None:
        # Pure atmospheric rainforest — no text clutter over the foliage
        pass
