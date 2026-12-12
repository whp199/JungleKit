# SPDX-License-Identifier: AGPL-3.0-or-later
"""Atmospheric alien sky, ringed gas giant, aurora, clouds, and variant palettes for Space Ark Descent.

Inspired by StasisKit's garden_sky.py & Forward Viewport:
  * Smooth zenith-to-horizon atmospheric gradient + sun/moon glow + galactic band
  * Analytic 3D ringed exoplanet (banded gas giant + tilted rings + Cassini gap + planet shadow)
  * Companion crescent moon & multi-tinted twinkling celestial stars
  * Drifting layered procedural clouds with backlit rims & snare-triggered storm lightning
  * Dancing Aurora Borealis curtains modulated by pad_env & fft_bands
  * Cohesive StasisKit-grade palettes for all 4 variants:
      exo_dawn, monsoon_scan, biolum_twilight, highland_mist
"""

from __future__ import annotations

import math

import numpy as np

from ..util import periodic_noise

MAT_SKY = 0
MAT_GLOW = 9
MAT_STAR = 11

VARIANTS = ("exo_dawn", "monsoon_scan", "biolum_twilight", "highland_mist")
VARIANT_LABELS = ("Exoplanet Dawn", "Monsoon Search", "Biolum Twilight", "Highland Mist")


def _f3(r, g, b):
    return np.array([r, g, b], dtype=np.float32)


def _norm3(x, y, z):
    v = np.array([x, y, z], dtype=np.float32)
    return v / max(1e-6, float(np.linalg.norm(v)))


# 4 cohesive, carefully tuned StasisKit-grade atmospheric & biome palettes
LOOKS = {
    "exo_dawn": dict(
        # Warm golden-rose alien sunrise rising into cerulean-indigo zenith
        zenith=_f3(0.055, 0.115, 0.255),
        mid_sky=_f3(0.185, 0.285, 0.440),
        horizon=_f3(0.920, 0.560, 0.340),
        sun_dir=_norm3(0.62, 0.22, 0.75),
        sun_col=_f3(1.00, 0.84, 0.56),
        sun_strength=0.95,
        amb_sky=_f3(0.22, 0.30, 0.46),
        amb_gnd=_f3(0.14, 0.19, 0.13),
        cloud_col=_f3(0.66, 0.52, 0.50),
        cloud_lit=_f3(1.00, 0.76, 0.48),
        cloud_cover=0.46,
        cloud_alpha=0.66,
        stars=0.32,
        aurora=0.0,
        lightning=0.0,
        weather="spores",
        planet_dir=_norm3(0.42, 0.18, 0.89),
        planet_rad=0.118,
        planet_vis=1.0,
        planet_a=_f3(0.86, 0.62, 0.44),
        planet_b=_f3(0.54, 0.36, 0.46),
        ring_col=_f3(0.96, 0.84, 0.64),
        moon_dir=_norm3(-0.34, 0.20, 0.92),
        # Terrain biome colors
        meadow_a=_f3(0.13, 0.41, 0.19),
        meadow_b=_f3(0.26, 0.52, 0.21),
        clearing_col=_f3(0.32, 0.58, 0.26),
        ridge_col=_f3(0.22, 0.36, 0.22),
        cliff_col=_f3(0.34, 0.30, 0.28),
        peak_col=_f3(0.64, 0.58, 0.54),
        peak_snow_h=28.0,
        water_deep=_f3(0.05, 0.26, 0.36),
        water_refl=0.72,
        vein_col=_f3(0.32, 0.90, 0.62),
        vein_strength=0.16,
        mist_col=_f3(0.68, 0.54, 0.48),
        fog_dist=142.0,
        mist_density=0.015,
        # Scanner & Ark accent
        scan_col=_f3(0.24, 0.92, 0.84),
        scan_ring_col=_f3(0.96, 0.82, 0.34),
        dome_tint=_f3(0.34, 0.94, 0.52),
        glider_body=_f3(0.94, 0.90, 0.82),
        glider_tip=_f3(0.30, 0.94, 0.86),
        # 9-slot flora & creature palette (matches ark_world ROLE_*)
        flora_palette=np.array([
            [0.34, 0.22, 0.15],  # 0 TRUNK
            [0.08, 0.29, 0.15],  # 1 CANOPY_DARK
            [0.16, 0.48, 0.21],  # 2 CANOPY_MID
            [0.42, 0.66, 0.25],  # 3 CANOPY_LIT
            [0.95, 0.56, 0.24],  # 4 BLOSSOM (rich golden-apricot glow, never white-out!)
            [0.24, 0.60, 0.28],  # 5 FERN
            [0.86, 0.72, 0.54],  # 6 CREATURE_BODY (warm sunlit fawn-gold, crisp under beam!)
            [0.22, 0.90, 0.84],  # 7 CREATURE_ACCENT (luminous turquoise antlers/ears)
            [0.20, 0.16, 0.18],  # 8 CREATURE_DARK
        ], dtype=np.float32),
    ),
    "monsoon_scan": dict(
        # Brooding tempest slate-navy clouds, snare lightning, piercing Ark searchlights!
        zenith=_f3(0.020, 0.035, 0.075),
        mid_sky=_f3(0.055, 0.090, 0.150),
        horizon=_f3(0.140, 0.210, 0.275),
        sun_dir=_norm3(0.45, 0.38, 0.81),
        sun_col=_f3(0.64, 0.78, 0.96),
        sun_strength=0.45,
        amb_sky=_f3(0.12, 0.18, 0.26),
        amb_gnd=_f3(0.06, 0.10, 0.11),
        cloud_col=_f3(0.10, 0.15, 0.22),
        cloud_lit=_f3(0.46, 0.62, 0.82),
        cloud_cover=0.76,
        cloud_alpha=0.88,
        stars=0.05,
        aurora=0.0,
        lightning=1.0,
        weather="rain",
        planet_dir=_norm3(0.42, 0.19, 0.89),
        planet_rad=0.112,
        planet_vis=0.38,
        planet_a=_f3(0.38, 0.50, 0.66),
        planet_b=_f3(0.22, 0.32, 0.46),
        ring_col=_f3(0.40, 0.54, 0.68),
        moon_dir=_norm3(-0.34, 0.21, 0.92),
        meadow_a=_f3(0.06, 0.22, 0.15),
        meadow_b=_f3(0.11, 0.30, 0.19),
        clearing_col=_f3(0.14, 0.34, 0.22),
        ridge_col=_f3(0.10, 0.20, 0.18),
        cliff_col=_f3(0.16, 0.20, 0.25),
        peak_col=_f3(0.28, 0.34, 0.42),
        peak_snow_h=34.0,
        water_deep=_f3(0.03, 0.14, 0.22),
        water_refl=0.78,
        vein_col=_f3(0.20, 0.92, 0.86),
        vein_strength=0.25,
        mist_col=_f3(0.17, 0.25, 0.34),
        fog_dist=132.0,
        mist_density=0.020,
        scan_col=_f3(0.28, 0.96, 1.00),
        scan_ring_col=_f3(1.00, 0.80, 0.30),
        dome_tint=_f3(0.36, 0.94, 0.54),
        glider_body=_f3(0.68, 0.84, 0.96),
        glider_tip=_f3(0.32, 1.00, 1.00),
        flora_palette=np.array([
            [0.18, 0.16, 0.16],
            [0.04, 0.18, 0.13],
            [0.09, 0.30, 0.20],
            [0.18, 0.44, 0.28],
            [0.35, 0.98, 0.92],  # Electric rain-glow blossoms
            [0.12, 0.40, 0.26],
            [0.64, 0.86, 0.94],
            [1.00, 0.82, 0.36],  # Warm gold lanterns/antlers in the storm
            [0.12, 0.16, 0.22],
        ], dtype=np.float32),
    ),
    "biolum_twilight": dict(
        # Deep velvety cosmic dusk, starry sky, glowing cyan/magenta flora & creatures!
        zenith=_f3(0.014, 0.016, 0.058),
        mid_sky=_f3(0.042, 0.036, 0.135),
        horizon=_f3(0.155, 0.088, 0.240),
        sun_dir=_norm3(-0.36, 0.24, 0.90),
        sun_col=_f3(0.52, 0.64, 1.00),
        sun_strength=0.42,
        amb_sky=_f3(0.11, 0.13, 0.28),
        amb_gnd=_f3(0.06, 0.12, 0.18),
        cloud_col=_f3(0.09, 0.07, 0.20),
        cloud_lit=_f3(0.38, 0.28, 0.58),
        cloud_cover=0.36,
        cloud_alpha=0.52,
        stars=1.0,
        aurora=0.25,
        lightning=0.0,
        weather="spores",
        planet_dir=_norm3(0.42, 0.18, 0.89),
        planet_rad=0.125,
        planet_vis=1.0,
        planet_a=_f3(0.52, 0.38, 0.88),
        planet_b=_f3(0.20, 0.50, 0.82),
        ring_col=_f3(0.70, 0.86, 1.00),
        moon_dir=_norm3(-0.34, 0.20, 0.92),
        meadow_a=_f3(0.04, 0.15, 0.22),
        meadow_b=_f3(0.08, 0.24, 0.31),
        clearing_col=_f3(0.10, 0.30, 0.38),
        ridge_col=_f3(0.07, 0.14, 0.26),
        cliff_col=_f3(0.12, 0.12, 0.24),
        peak_col=_f3(0.24, 0.24, 0.44),
        peak_snow_h=33.0,
        water_deep=_f3(0.03, 0.18, 0.34),
        water_refl=0.84,
        vein_col=_f3(0.16, 0.96, 0.96),
        vein_strength=0.95,
        mist_col=_f3(0.13, 0.16, 0.34),
        fog_dist=138.0,
        mist_density=0.017,
        scan_col=_f3(0.22, 0.96, 0.98),
        scan_ring_col=_f3(1.00, 0.42, 0.86),
        dome_tint=_f3(0.88, 0.84, 0.34),
        glider_body=_f3(0.62, 0.88, 1.00),
        glider_tip=_f3(1.00, 0.42, 0.88),
        flora_palette=np.array([
            [0.16, 0.14, 0.26],
            [0.05, 0.22, 0.30],
            [0.10, 0.44, 0.56],
            [0.24, 0.82, 0.90],
            [1.00, 0.36, 0.84],  # Vivid bioluminescent magenta-pink blossoms & mushrooms!
            [0.16, 0.78, 0.82],  # Electric cyan glowing ferns!
            [0.74, 0.94, 1.00],  # Glowing cyan-white striders
            [1.00, 0.48, 0.92],  # Neon magenta-gold antlers & ears!
            [0.14, 0.12, 0.26],
        ], dtype=np.float32),
    ),
    "highland_mist": dict(
        # Nordic alien fjord highlands, shimmering Aurora Borealis, snow-dusted dancing pines!
        zenith=_f3(0.018, 0.038, 0.085),
        mid_sky=_f3(0.045, 0.105, 0.175),
        horizon=_f3(0.180, 0.320, 0.360),
        sun_dir=_norm3(0.64, 0.16, 0.75),
        sun_col=_f3(0.76, 0.92, 1.00),
        sun_strength=0.62,
        amb_sky=_f3(0.18, 0.28, 0.36),
        amb_gnd=_f3(0.12, 0.18, 0.20),
        cloud_col=_f3(0.18, 0.26, 0.34),
        cloud_lit=_f3(0.56, 0.78, 0.84),
        cloud_cover=0.40,
        cloud_alpha=0.50,
        stars=0.82,
        aurora=1.0,
        lightning=0.0,
        weather="snow",
        planet_dir=_norm3(-0.36, 0.19, 0.91),
        planet_rad=0.115,
        planet_vis=1.0,
        planet_a=_f3(0.62, 0.78, 0.90),
        planet_b=_f3(0.32, 0.50, 0.68),
        ring_col=_f3(0.82, 0.95, 1.00),
        moon_dir=_norm3(0.16, 0.28, 0.94),
        meadow_a=_f3(0.12, 0.28, 0.24),
        meadow_b=_f3(0.24, 0.38, 0.34),
        clearing_col=_f3(0.34, 0.48, 0.44),
        ridge_col=_f3(0.26, 0.36, 0.38),
        cliff_col=_f3(0.30, 0.34, 0.40),
        peak_col=_f3(0.84, 0.90, 0.96),
        peak_snow_h=14.5,
        water_deep=_f3(0.03, 0.18, 0.28),
        water_refl=0.82,
        vein_col=_f3(0.32, 0.98, 0.78),
        vein_strength=0.30,
        mist_col=_f3(0.26, 0.39, 0.46),
        fog_dist=142.0,
        mist_density=0.017,
        scan_col=_f3(0.28, 0.96, 0.80),
        scan_ring_col=_f3(0.98, 0.84, 0.42),
        dome_tint=_f3(0.88, 0.82, 0.36),
        glider_body=_f3(0.90, 0.96, 1.00),
        glider_tip=_f3(0.36, 1.00, 0.78),
        flora_palette=np.array([
            [0.28, 0.22, 0.20],
            [0.08, 0.24, 0.22],
            [0.16, 0.38, 0.34],
            [0.72, 0.84, 0.88],  # Snow-dusted frosted pine crowns!
            [0.42, 1.00, 0.80],  # Aurora-mint frost lanterns
            [0.24, 0.52, 0.44],
            [0.92, 0.95, 0.98],  # Snow-white alpine striders
            [0.42, 1.00, 0.82],  # Glowing aurora-teal antlers & ears
            [0.18, 0.22, 0.28],
        ], dtype=np.float32),
    ),
}


class ExoSky:
    """Procedural alien exoplanet sky dome renderer (<0.3 MB persistent RAM)."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed + 101)
        self.cloud_tex = periodic_noise(128, 128, beta=2.7, seed=int(rng.integers(1 << 30)))

        # Celestial star catalog (unit directions in upper hemisphere)
        n_stars = 720
        az = rng.uniform(0.0, math.tau, n_stars)
        el = np.arcsin(rng.uniform(0.04, 0.94, n_stars))
        self.star_dir = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], axis=1).astype(np.float32)
        self.star_mag = (rng.uniform(0.0, 1.0, n_stars) ** 2.6 * 0.82 + 0.14).astype(np.float32)
        self.star_ph = rng.uniform(0.0, math.tau, n_stars).astype(np.float32)
        self.star_freq = rng.uniform(0.8, 2.4, n_stars).astype(np.float32)
        tint = rng.uniform(0.0, 1.0, (n_stars, 1)).astype(np.float32)
        self.star_col = (np.array([0.74, 0.86, 1.00], np.float32) * (1.0 - tint)
                         + np.array([1.00, 0.88, 0.72], np.float32) * tint)

        # Precomputed 512-sample seamless angular distant mountain horizon ridges (eliminates flat horizon void!)
        ang = np.linspace(0.0, math.tau, 512, endpoint=False, dtype=np.float32)
        ph_r = rng.uniform(0.0, math.tau, 10).astype(np.float32)
        # Far alpine silhouettes (up to ~0.088 sin-elevation)
        r_far = (
            0.036
            + 0.024 * np.sin(ang * 3.0 + ph_r[0])
            + 0.015 * np.abs(np.cos(ang * 5.0 + ph_r[1]))
            + 0.010 * np.sin(ang * 11.0 + ph_r[2])
            + 0.006 * np.cos(ang * 19.0 + ph_r[3])
            + 0.004 * np.sin(ang * 31.0 + ph_r[4])
        )
        # Closer lower foothill ridge line
        r_near = (
            0.015
            + 0.015 * np.sin(ang * 4.0 + ph_r[5])
            + 0.009 * np.cos(ang * 9.0 + ph_r[6])
            + 0.006 * np.sin(ang * 17.0 + ph_r[7])
            + 0.003 * np.cos(ang * 29.0 + ph_r[8])
        )
        self._ridge_far = np.clip(r_far, 0.008, 0.105).astype(np.float32)
        self._ridge_near = np.clip(r_near, -0.005, 0.058).astype(np.float32)

        # Weather particles (normalized box coordinates in [0, 1]^3 wrapped around camera)
        n_part = 140
        self.part_pos = rng.uniform(0.0, 1.0, (n_part, 3)).astype(np.float32)
        self.part_ph = rng.uniform(0.0, math.tau, n_part).astype(np.float32)
        self.part_speed = rng.uniform(0.65, 1.35, n_part).astype(np.float32)

    @staticmethod
    def _sample_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Fast 2x2 bilinear sample on a 128x128 periodic float32 noise texture."""
        uf = u + np.float32(4096.0)
        vf = v + np.float32(4096.0)
        iu0 = uf.astype(np.int32)
        iv0 = vf.astype(np.int32)
        fx = uf - iu0.astype(np.float32)
        fy = vf - iv0.astype(np.float32)
        x0 = iu0 & 127
        y0 = iv0 & 127
        x1 = (x0 + 1) & 127
        y1 = (y0 + 1) & 127
        a0 = tex[y0, x0]
        a1 = tex[y0, x1]
        b0 = tex[y1, x0]
        b1 = tex[y1, x1]
        top = a0 + (a1 - a0) * fx
        bot = b0 + (b1 - b0) * fx
        return top + (bot - top) * fy

    def draw(self, rgb: np.ndarray, mat: np.ndarray, cam, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
             t: float, telem, look: dict, lightning_flash: float = 0.0, weather_state: dict | None = None,
             sky_mask: np.ndarray | None = None):
        """Render the full atmospheric exoplanet sky (restricted to visible sky_mask pixels when given!)."""
        F32 = np.float32
        ws = weather_state or {}
        if sky_mask is not None:
            sy_i, sx_i = np.nonzero(sky_mask)
            if len(sy_i) == 0:
                return
            rrx = rx[sy_i, sx_i]
            rry = ry[sy_i, sx_i]
            rrz = rz[sy_i, sx_i]
        else:
            sy_i = sx_i = None
            rrx = rx.ravel()
            rry = ry.ravel()
            rrz = rz.ravel()

        n_pix = len(rrx)
        el_pos = np.maximum(rry, F32(0.0))

        # Biome + weather atmospheric color shift
        hz_tint = ws.get("horizon_tint", np.ones(3, F32))
        squall = float(ws.get("squall", 0.0))
        storm_dim = F32(1.0 - 0.32 * squall)
        zen_c = look["zenith"] * storm_dim
        mid_c = look["mid_sky"] * storm_dim
        hz_c = np.clip(look["horizon"] * hz_tint * storm_dim, F32(0.0), F32(1.2))

        # 1. Three-stop atmospheric sky gradient (horizon -> mid -> zenith)
        k_hz = np.exp(-el_pos * F32(5.0))
        el_s = np.minimum(el_pos * F32(1.45), F32(1.0))
        # Fast x^0.75 via sqrt(x * sqrt(x))
        k_zen = np.sqrt(el_s * np.sqrt(el_s))
        sky = mid_c * (F32(1.0) - k_zen)[:, None] + zen_c * k_zen[:, None]
        sky = sky * (F32(1.0) - k_hz)[:, None] + hz_c * k_hz[:, None]

        # 2. Sun / Moon directional atmospheric scatter + corona + crepuscular sunbeams!
        sdir = ws.get("sun_dir", look["sun_dir"])
        sx, sy, sz = F32(sdir[0]), F32(sdir[1]), F32(sdir[2])
        c_sun = rrx * sx + rry * sy + rrz * sz
        cs_neg = np.minimum(c_sun - F32(1.0), F32(0.0))
        g_wide = np.exp(cs_neg * F32(6.0))
        g_core = np.exp(cs_neg * F32(175.0))
        sun_disc = np.clip((c_sun - F32(0.9983)) * F32(1000.0), F32(0.0), F32(1.0))
        s_str = F32(look["sun_strength"] * (1.0 - 0.50 * squall))
        sky += ((F32(0.20) * g_wide + F32(0.54) * g_core + F32(0.72) * sun_disc) * s_str)[:, None] * look["sun_col"]

        # Crepuscular light shafts fanning down from sun breaks!
        beams = float(ws.get("sunbeams", 0.0))
        if beams > 0.05 and float(s_str) > 0.22:
            ang_s = np.arctan2(rry - sy, rrx - sx)
            rf_s = F32(0.5) + F32(0.5) * np.sin(ang_s * F32(9.0) + F32(t * 0.18))
            ray_fan = (rf_s * rf_s * rf_s) * np.exp(cs_neg * F32(3.0))
            ray_fan *= np.minimum(el_pos * F32(5.5), F32(1.0)) * np.clip(F32(0.68) - el_pos, F32(0.0), F32(1.0))
            sky += (ray_fan * F32(0.26 * beams * float(s_str)))[:, None] * look["sun_col"]

        # Subtle galactic band when stars are prominent
        star_lvl = float(ws.get("stars", look["stars"]))
        if star_lvl > 0.22:
            dm = rrx * F32(0.32) + rry * F32(0.55) - rrz * F32(0.77)
            band = np.exp(-(dm * F32(5.2)) ** 2) * np.minimum(el_pos * F32(4.0), F32(1.0))
            sky += (band * F32(0.062 * star_lvl))[:, None] * np.array([0.46, 0.56, 0.92], F32)

        # Track per-pixel material ID for sky pixels
        smat = np.full(n_pix, MAT_SKY, dtype=np.uint8)

        # 3. Analytic 3D Ringed Gas Giant + Sculpted Companion Crescent Moon
        self._draw_ringed_planet_1d(sky, smat, rrx, rry, rrz, t, look, ws)
        self._draw_crescent_moon_1d(sky, rrx, rry, rrz, look, ws)

        # 4. Shimmering dual-curtain Aurora Borealis
        aurora_lvl = float(ws.get("aurora", look["aurora"]))
        if aurora_lvl > 0.05:
            self._draw_aurora_1d(sky, rrx, rry, rrz, t, telem, aurora_lvl)

        # 5. Smooth bilinear volumetric drifting clouds + high cirrus wisps + storm lightning
        self._draw_clouds_1d(sky, rrx, rry, rrz, t, look, g_wide, lightning_flash, ws)

        # 6. Seamless Multi-Layered Distant Mountain Horizon Silhouette + Below-Horizon Mist
        #    (Completely eliminates the harsh flat fog seam at the edge of terrain raymarch!)
        mist_c = ws.get("mist_col", look["mist_col"])
        hor_band = rry < F32(0.115)
        if hor_band.any():
            hi = np.flatnonzero(hor_band)
            hrx, hry, hrz = rrx[hi], rry[hi], rrz[hi]
            az_h = np.arctan2(hrx, hrz)
            # Map [-pi, pi] -> [0, 511]
            idx_a = ((az_h * F32(512.0 / math.tau) + F32(512.0)).astype(np.int32)) & 511
            rf_h = self._ridge_far[idx_a]
            rn_h = self._ridge_near[idx_a]

            # Far distant mountain range silhouette (veiled in atmospheric haze + warm sun-scatter rim!)
            in_far = hry < rf_h
            if in_far.any():
                fi = hi[in_far]
                depth_f = np.minimum((rf_h[in_far] - hry[in_far]) * F32(22.0), F32(1.0))
                far_base = mist_c * F32(0.76) + mid_c * F32(0.24)
                sun_rim = g_wide[fi] * F32(0.22 * float(s_str))
                far_col = far_base[None, :] + look["sun_col"][None, :] * sun_rim[:, None]
                # Soft crest anti-aliasing
                cov_f = np.minimum((rf_h[in_far] - hry[in_far]) * F32(120.0), F32(1.0))
                blend_f = cov_f * (F32(0.52) + F32(0.32) * depth_f)
                sky[fi] = sky[fi] * (F32(1.0) - blend_f)[:, None] + far_col * blend_f[:, None]

            # Closer foothill silhouette blending seamlessly into valley mist below horizon
            in_near = hry < rn_h
            if in_near.any():
                ni = hi[in_near]
                h_n = hry[in_near]
                cov_n = np.minimum((rn_h[in_near] - h_n) * F32(120.0), F32(1.0))
                below_k = np.clip(-h_n * F32(14.0), F32(0.0), F32(1.0))
                near_ridge_c = mist_c * F32(0.58) + look["amb_gnd"] * F32(0.45)
                near_col = near_ridge_c[None, :] * (F32(1.0) - below_k)[:, None] + mist_c[None, :] * below_k[:, None]
                blend_n = cov_n * (F32(0.76) + F32(0.24) * below_k)
                sky[ni] = sky[ni] * (F32(1.0) - blend_n)[:, None] + near_col * blend_n[:, None]

        # Scatter back into framebuffer
        if sy_i is not None:
            rgb[sy_i, sx_i] = sky
            mat[sy_i, sx_i] = smat
        else:
            rgb[:] = sky.reshape(rx.shape[0], rx.shape[1], 3)
            mat[:] = smat.reshape(rx.shape[0], rx.shape[1])

        # 7. Twinkling celestial stars + occasional shooting stars (strictly masked to sky!)
        if star_lvl > 0.04:
            self._draw_stars(rgb, mat, cam, t, star_lvl, sky_mask)

    def _draw_stars(self, rgb: np.ndarray, mat: np.ndarray, cam, t: float, strength: float,
                    sky_mask: np.ndarray | None = None):
        H, W = rgb.shape[:2]
        pts = cam.pos[None, :] + self.star_dir * np.float32(500.0)
        sx, sy, _depth, valid = cam.project(pts)
        ix = np.rint(sx).astype(np.int32)
        iy = np.rint(sy).astype(np.int32)
        ok = valid & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        if not ok.any():
            return
        idx = np.flatnonzero(ok)
        ix, iy = ix[idx], iy[idx]
        if sky_mask is not None:
            on_sky = sky_mask[iy, ix]
            if not on_sky.any():
                return
            sel = np.flatnonzero(on_sky)
            idx, ix, iy = idx[sel], ix[sel], iy[sel]
        twinkle = np.float32(0.68) + np.float32(0.32) * np.sin(np.float32(t) * self.star_freq[idx] + self.star_ph[idx])
        mag = self.star_mag[idx] * twinkle * np.float32(strength)
        col = self.star_col[idx] * mag[:, None]
        np.add.at(rgb, (iy, ix), col)
        bright = mag > np.float32(0.28)
        if bright.any():
            mat[iy[bright], ix[bright]] = MAT_STAR

        # Occasional delicate shooting star streaking across starry twilight/highland skies
        if strength > 0.35:
            cyc_s = t * 0.16
            slot = int(math.floor(cyc_s))
            frac = cyc_s - slot
            if frac < 0.16:
                u_m = frac / 0.16
                # Deterministic per-slot meteor trajectory in upper sky
                az0 = ((slot * 1.6180339) % 1.0) * math.tau
                el0 = 0.24 + ((slot * 0.75487) % 1.0) * 0.28
                d_az = 0.22 if (slot & 1) == 0 else -0.22
                d_el = -0.11
                m_pts = []
                for k in range(6):
                    uk = max(0.0, u_m - k * 0.032)
                    a_k = az0 + d_az * uk
                    e_k = el0 + d_el * uk
                    ce = math.cos(e_k)
                    m_pts.append((math.sin(a_k) * ce, math.sin(e_k), math.cos(a_k) * ce))
                mp = cam.pos[None, :] + np.asarray(m_pts, dtype=np.float32) * np.float32(500.0)
                mx, my, _, mv = cam.project(mp)
                fade_m = math.sin(u_m * math.pi) * min(1.0, strength)
                for k in range(6):
                    if not mv[k]:
                        continue
                    px_k, py_k = int(round(float(mx[k]))), int(round(float(my[k])))
                    if 0 <= px_k < W and 0 <= py_k < H and (sky_mask is None or sky_mask[py_k, px_k]):
                        gain_k = np.float32((1.0 - k / 6.0) * 0.95 * fade_m)
                        rgb[py_k, px_k] += np.array([0.85, 0.94, 1.00], np.float32) * gain_k
                        if k == 0 and gain_k > 0.25:
                            mat[py_k, px_k] = MAT_STAR

    def _draw_ringed_planet_1d(self, sky: np.ndarray, smat: np.ndarray,
                               rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                               t: float, look: dict, ws: dict):
        """Analytic 3D banded gas giant + tilted planetary ring system with Cassini gap & atmospheric limb."""
        F32 = np.float32
        pdir = ws.get("planet_dir", look["planet_dir"])
        R = float(look["planet_rad"])
        pvis = F32(ws.get("planet_vis", look.get("planet_vis", 1.0)))
        if float(pvis) <= 0.04:
            return
        dot_p = rx * F32(pdir[0]) + ry * F32(pdir[1]) + rz * F32(pdir[2])
        cos_cut = math.cos(min(1.2, R * 2.85))
        mask = (dot_p > F32(cos_cut)) & (ry > F32(-0.02))
        if not mask.any():
            return

        up_ref = np.array([0.0, 1.0, 0.0], dtype=F32)
        pu = np.cross(up_ref, pdir)
        pu /= max(1e-6, float(np.linalg.norm(pu)))
        pv0 = np.cross(pdir, pu)
        tilt = 0.36
        ct, st = math.cos(tilt), math.sin(tilt)
        pu_t = pu * ct + pv0 * st
        pv_t = -pu * st + pv0 * ct

        idx = np.flatnonzero(mask)
        rrx, rry, rrz = rx[idx], ry[idx], rz[idx]
        inv_dp = F32(1.0) / np.maximum(dot_p[idx], F32(0.2))
        inv_R = F32(1.0 / R)
        u = (rrx * F32(pu_t[0]) + rry * F32(pu_t[1]) + rrz * F32(pu_t[2])) * inv_dp * inv_R
        v = (rrx * F32(pv_t[0]) + rry * F32(pv_t[1]) + rrz * F32(pv_t[2])) * inv_dp * inv_R

        sdir = look["sun_dir"]
        su = float(np.dot(sdir, pu_t))
        sv = float(np.dot(sdir, pv_t))
        sw = float(np.dot(sdir, -pdir))
        sn = math.sqrt(su * su + sv * sv + sw * sw) + 1e-6
        su, sv, sw = su / sn, sv / sn, sw / sn

        r2 = u * u + v * v
        in_sphere = r2 < F32(1.0)
        sphere_cov = np.clip((F32(1.0) - np.sqrt(np.maximum(r2, F32(0.0)))) * F32(12.0), F32(0.0), F32(1.0))

        # Tilted ring plane intersection
        xr = u
        zr = v * F32(1.0 / 0.32)
        rr = np.sqrt(xr * xr + zr * zr)
        in_ring = (rr > F32(1.30)) & (rr < F32(2.48))
        cassini = F32(1.0) - np.exp(-((rr - F32(1.94)) * F32(1.0 / 0.085)) ** 2)
        bands = F32(0.72) + F32(0.22) * np.sin(rr * F32(11.0)) + F32(0.08) * np.cos(rr * F32(23.0))
        ring_edge = (np.clip((rr - F32(1.30)) * F32(7.0), F32(0.0), F32(1.0))
                     * np.clip((F32(2.48) - rr) * F32(6.5), F32(0.0), F32(1.0)))
        ring_alpha = np.where(in_ring, np.clip(bands * cassini * ring_edge * F32(0.84) * pvis, F32(0.0), F32(0.88)), F32(0.0))
        behind_sun = (np.clip((zr - F32(0.10)) * F32(2.5), F32(0.0), F32(1.0))
                      * np.clip((F32(0.95) - np.abs(xr)) * F32(3.5), F32(0.0), F32(1.0)))
        ring_lit = F32(0.96) - F32(0.64) * behind_sun
        # Subtle warm/cool radial tint across the inner & outer rings
        ring_tint = F32(0.92) + F32(0.14) * np.sin(rr * F32(4.2))
        ring_col = look["ring_col"][None, :] * (ring_lit * ring_tint)[:, None]

        is_back = v >= F32(0.0)
        back_ring = np.where(is_back, ring_alpha, F32(0.0))
        front_ring = np.where(is_back, F32(0.0), ring_alpha)

        cur = sky[idx].copy()
        cur = cur * (F32(1.0) - back_ring)[:, None] + ring_col * back_ring[:, None]

        if in_sphere.any():
            w = np.sqrt(np.clip(F32(1.0) - r2, F32(0.0), F32(1.0)))
            lat_band = F32(0.5) + F32(0.5) * np.sin(v * F32(14.0) + F32(0.45) * np.sin(u * F32(4.5) + F32(t * 0.04)))
            storm = np.exp(-((u - F32(0.22)) ** 2 * F32(33.3) + (v + F32(0.18)) ** 2 * F32(83.3)))
            alb = look["planet_a"][None, :] * (F32(1.0) - lat_band)[:, None] + look["planet_b"][None, :] * lat_band[:, None]
            alb += storm[:, None] * np.array([0.24, 0.15, 0.09], F32)
            ndotl = u * F32(su) + v * F32(sv) + w * F32(max(0.25, sw + 0.48))
            lit = np.clip(ndotl * F32(1.18) + F32(0.18), F32(0.0), F32(1.0))
            mw = F32(1.0) - w
            limb = (mw * mw * np.sqrt(mw)) * (F32(0.32) + F32(0.68) * lit)
            p_col = alb * (F32(0.16) + F32(0.86) * lit)[:, None] + look["sun_col"][None, :] * (limb * F32(0.38))[:, None]
            eff_cov = sphere_cov * np.clip(F32(0.55) + F32(0.45) * lit, F32(0.0), F32(1.0)) * np.minimum(pvis * F32(1.35), F32(1.0))
            cur = cur * (F32(1.0) - eff_cov)[:, None] + p_col * eff_cov[:, None]

        cur = cur * (F32(1.0) - front_ring)[:, None] + ring_col * front_ring[:, None]
        sky[idx] = cur
        if float(pvis) > 0.55:
            bright_p = (sphere_cov > F32(0.6)) | (ring_alpha > F32(0.45))
            if bright_p.any():
                smat[idx[bright_p]] = MAT_STAR

    def _draw_crescent_moon_1d(self, sky: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                               look: dict, ws: dict):
        """Sculpted companion crescent moon with crisp dark terminator so it never blooms into a white blob."""
        F32 = np.float32
        mdir = look["moon_dir"]
        R = 0.042
        dot_m = rx * F32(mdir[0]) + ry * F32(mdir[1]) + rz * F32(mdir[2])
        mask = dot_m > F32(math.cos(R * 1.35))
        if not mask.any():
            return
        up_ref = np.array([0.0, 1.0, 0.0], dtype=F32)
        mu = np.cross(up_ref, mdir)
        mu /= max(1e-6, float(np.linalg.norm(mu)))
        mv = np.cross(mdir, mu)
        idx = np.flatnonzero(mask)
        rrx, rry, rrz = rx[idx], ry[idx], rz[idx]
        inv_R = F32(1.0 / R)
        u = (rrx * F32(mu[0]) + rry * F32(mu[1]) + rrz * F32(mu[2])) * inv_R
        v = (rrx * F32(mv[0]) + rry * F32(mv[1]) + rrz * F32(mv[2])) * inv_R
        r2 = u * u + v * v
        cov = np.clip((F32(1.0) - np.sqrt(np.maximum(r2, F32(0.0)))) * F32(7.5), F32(0.0), F32(1.0))
        w = np.sqrt(np.clip(F32(1.0) - r2, F32(0.0), F32(1.0)))
        # Crisp sculptural crescent phase (sun grazing from side-behind -> thin glowing sickle!)
        lit = np.clip((u * F32(0.88) + v * F32(0.30) + w * F32(0.18) - F32(0.32)) * F32(2.8), F32(0.0), F32(1.0))
        vis_m = F32(max(0.25, 1.0 - 0.65 * float(ws.get("squall", 0.0))))
        mcol = np.array([0.92, 0.94, 0.96], dtype=F32) * (F32(0.08) + F32(0.80) * lit)[:, None]
        eff = cov * (F32(0.24) + F32(0.76) * lit) * vis_m
        sky[idx] = sky[idx] * (F32(1.0) - eff)[:, None] + mcol * eff[:, None]

    def _draw_aurora_1d(self, sky: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                        t: float, telem, strength: float):
        """Dual-ribbon shimmering Aurora Borealis curtains with fine vertical ray striations."""
        F32 = np.float32
        band = (ry > F32(0.05)) & (ry < F32(0.76))
        if not band.any():
            return
        idx = np.flatnonzero(band)
        rrx, rry, rrz = rx[idx], ry[idx], rz[idx]
        az = np.arctan2(rrx, rrz)

        pad = float(telem.pad_env)
        e_boost = F32((0.72 + 0.55 * pad + 0.30 * float(telem.lead_env)) * strength)
        el_fade = np.minimum(rry * F32(6.0), F32(1.0))

        # Primary emerald-to-violet ribbon
        w1 = np.sin(az * F32(3.2) + F32(t * 0.42)) + F32(0.55) * np.sin(az * F32(7.5) - F32(t * 0.78))
        dy1 = rry - (F32(0.23) + F32(0.068) * w1)
        s1 = np.where(dy1 > F32(0.0), dy1 * F32(5.2), dy1 * F32(16.5))
        curt1 = np.exp(-(s1 * s1))
        stripes1 = F32(0.52) + F32(0.48) * np.sin(az * F32(28.0) + w1 * F32(2.8) + F32(t * 1.45))
        int1 = curt1 * stripes1 * e_boost * el_fade

        # Secondary higher counter-drifting teal-magenta ribbon
        w2 = np.cos(az * F32(2.4) - F32(t * 0.32)) + F32(0.45) * np.sin(az * F32(6.2) + F32(t * 0.58))
        dy2 = rry - (F32(0.36) + F32(0.06) * w2)
        s2 = np.where(dy2 > F32(0.0), dy2 * F32(6.2), dy2 * F32(14.0))
        curt2 = np.exp(-(s2 * s2))
        stripes2 = F32(0.55) + F32(0.45) * np.cos(az * F32(22.0) - w2 * F32(2.2) - F32(t * 1.15))
        int2 = curt2 * stripes2 * e_boost * el_fade * F32(0.55)

        up_mix = np.clip(dy1 * F32(3.8), F32(0.0), F32(1.0))[:, None]
        c_low = np.array([0.14, 0.96, 0.68], dtype=F32)
        c_hi = np.array([0.52, 0.30, 0.96], dtype=F32)
        c_sec = np.array([0.26, 0.72, 1.00], dtype=F32)
        acol = c_low * (F32(1.0) - up_mix) + c_hi * up_mix
        sky[idx] += acol * (int1 * F32(0.58))[:, None] + c_sec[None, :] * (int2 * F32(0.42))[:, None]

    def _draw_clouds_1d(self, sky: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                        t: float, look: dict, sun_glow: np.ndarray, lightning_flash: float, ws: dict):
        """Smooth bilinear dual-layer volumetric clouds with backlit silver-lining rims & storm lightning."""
        F32 = np.float32
        cover = float(ws.get("cloud_cover", look["cloud_cover"]))
        alpha = float(ws.get("cloud_alpha", look["cloud_alpha"]))
        if alpha <= 0.02:
            return
        above = ry > F32(0.015)
        if not above.any():
            return
        idx = np.flatnonzero(above)
        rrx, rry, rrz = rx[idx], ry[idx], rz[idx]

        wind_x = float(ws.get("wind_x", 0.95))
        wind_z = float(ws.get("wind_z", 0.45))
        inv_y = F32(1.0) / np.maximum(rry, F32(0.048))
        u = rrx * inv_y * F32(14.5) + F32(t * wind_x)
        v = rrz * inv_y * F32(14.5) + F32(t * wind_z)
        tex = self.cloud_tex

        # Smooth bilinear primary deck + higher wispy cirrus layer
        n1 = self._sample_bilinear(tex, u, v)
        n2 = self._sample_bilinear(tex, u * F32(2.25) + F32(31.0), v * F32(2.25) + F32(17.0))
        dens = np.clip((n1 * F32(0.68) + n2 * F32(0.32) - F32(0.75 - cover * 0.48)) * F32(3.15), F32(0.0), F32(1.0))
        fade = np.minimum((rry - F32(0.015)) * F32(6.5), F32(1.0))
        dens *= fade * F32(alpha)

        squall = float(ws.get("squall", 0.0))
        sg = sun_glow[idx]
        # Rich sunlit upper edge / silver lining vs cool shaded cloud belly
        rim = np.clip(
            sg * F32(0.92 * (1.0 - 0.5 * squall)) + (F32(1.0) - dens) * F32(0.38) + (n2 - F32(0.45)) * F32(0.30),
            F32(0.0), F32(1.0),
        )
        c_base = look["cloud_col"] * F32(1.0 - 0.45 * squall)
        c_lit = look["cloud_lit"] * F32(1.0 - 0.32 * squall)
        ccol = c_base[None, :] * (F32(1.0) - rim)[:, None] + c_lit[None, :] * rim[:, None]
        if lightning_flash > 0.02:
            cell = np.clip((n1 - F32(0.45)) * F32(3.0), F32(0.0), F32(1.0))
            bolt = cell * F32(lightning_flash * 1.15)
            ccol = ccol + bolt[:, None] * np.array([0.62, 0.80, 1.00], dtype=F32)

        sky[idx] = sky[idx] * (F32(1.0) - dens * F32(0.94))[:, None] + ccol * dens[:, None]
