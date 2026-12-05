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
        sun_dir=_norm3(0.50, 0.22, 0.84),
        sun_col=_f3(0.76, 0.92, 1.00),
        sun_strength=0.68,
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
        moon_dir=_norm3(0.40, 0.22, 0.89),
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

        # Weather particles (normalized box coordinates in [0, 1]^3 wrapped around camera)
        n_part = 140
        self.part_pos = rng.uniform(0.0, 1.0, (n_part, 3)).astype(np.float32)
        self.part_ph = rng.uniform(0.0, math.tau, n_part).astype(np.float32)
        self.part_speed = rng.uniform(0.65, 1.35, n_part).astype(np.float32)

    def draw(self, rgb: np.ndarray, mat: np.ndarray, cam, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
             t: float, telem, look: dict, lightning_flash: float = 0.0, weather_state: dict | None = None):
        """Render the full atmospheric exoplanet sky with procedurally evolving weather & celestial drift."""
        H, W = rx.shape
        ws = weather_state or {}
        sinel = np.clip(ry, -0.25, 1.0)
        el_pos = np.clip(sinel, 0.0, 1.0)

        # Biome + weather atmospheric color shift (so the sky subtly breathes as biomes & fronts pass!)
        hz_tint = ws.get("horizon_tint", np.ones(3, np.float32))
        storm_dim = np.float32(1.0 - 0.32 * float(ws.get("squall", 0.0)))
        zen_c = look["zenith"] * storm_dim
        mid_c = look["mid_sky"] * storm_dim
        hz_c = np.clip(look["horizon"] * hz_tint * storm_dim, 0.0, 1.2)

        # 1. Three-stop atmospheric sky gradient (horizon -> mid -> zenith)
        k_hz = np.exp(-el_pos * np.float32(5.2))
        k_zen = np.clip(el_pos * np.float32(1.45), 0.0, 1.0) ** np.float32(0.75)
        sky = (mid_c * (1.0 - k_zen)[..., None] + zen_c * k_zen[..., None])
        sky = sky * (1.0 - k_hz)[..., None] + hz_c * k_hz[..., None]

        # 2. Sun / Moon directional atmospheric scatter + bright solar corona + crepuscular sunbeams!
        sdir = ws.get("sun_dir", look["sun_dir"])
        sx, sy, sz = sdir
        c_sun = rx * sx + ry * sy + rz * sz
        g_wide = np.exp(np.minimum(c_sun - np.float32(1.0), np.float32(0.0)) * np.float32(6.0))
        g_core = np.exp(np.minimum(c_sun - np.float32(1.0), np.float32(0.0)) * np.float32(180.0))
        sun_disc = np.clip((c_sun - np.float32(0.9982)) * np.float32(950.0), 0.0, 1.0)
        s_str = np.float32(look["sun_strength"] * (1.0 - 0.50 * float(ws.get("squall", 0.0))))
        sky += ((0.18 * g_wide + 0.55 * g_core + 0.75 * sun_disc) * s_str)[..., None] * look["sun_col"]

        # Crepuscular light shafts fanning down from sun breaks when sunbeams swell!
        beams = float(ws.get("sunbeams", 0.0))
        if beams > 0.05 and float(s_str) > 0.25:
            # Diagonal fan angles relative to sun direction
            du = rx - sx
            dv = ry - sy
            ang_s = np.arctan2(dv, du)
            ray_fan = (0.5 + 0.5 * np.sin(ang_s * np.float32(9.0) + np.float32(t * 0.18))) ** 3
            ray_fan *= np.exp(np.minimum(c_sun - np.float32(1.0), np.float32(0.0)) * np.float32(3.2))
            ray_fan *= np.clip(el_pos * np.float32(5.5), 0.0, 1.0) * np.clip(np.float32(0.65) - el_pos, 0.0, 1.0)
            sky += (ray_fan * np.float32(0.24 * beams * float(s_str)))[..., None] * look["sun_col"]

        # Subtle galactic band when stars are prominent
        star_lvl = float(ws.get("stars", look["stars"]))
        if star_lvl > 0.22:
            dm = rx * np.float32(0.32) + ry * np.float32(0.55) - rz * np.float32(0.77)
            band = np.exp(-(dm * np.float32(5.2)) ** 2) * np.clip(el_pos * np.float32(4.0), 0.0, 1.0)
            sky += (band * np.float32(0.055 * star_lvl))[..., None] * np.array([0.45, 0.55, 0.90], np.float32)

        # 3. Twinkling celestial stars
        mat[:] = MAT_SKY
        if star_lvl > 0.04:
            self._draw_stars(sky, mat, cam, t, star_lvl)

        # 4. Analytic 3D Ringed Gas Giant + Companion Crescent Moon (slowly drifting!)
        self._draw_ringed_planet(sky, mat, rx, ry, rz, look, ws)
        self._draw_crescent_moon(sky, rx, ry, rz, look)

        # 5. Shimmering procedural Aurora Borealis curtains (evolving with biomes & swells!)
        aurora_lvl = float(ws.get("aurora", look["aurora"]))
        if aurora_lvl > 0.05:
            self._draw_aurora(sky, mat, rx, ry, rz, t, telem, aurora_lvl)

        # 6. Drifting layered volumetric sky clouds + storm lightning illumination
        self._draw_clouds(sky, rx, ry, rz, t, look, g_wide, lightning_flash, ws)

        below = ry < np.float32(0.0)
        if below.any():
            mist_c = ws.get("mist_col", look["mist_col"])
            sky[below] = mist_c

        rgb[:] = sky

    def _draw_stars(self, sky: np.ndarray, mat: np.ndarray, cam, t: float, strength: float):
        H, W = sky.shape[:2]
        # Place stars at huge distance along their celestial directions relative to cam.pos
        pts = cam.pos[None, :] + self.star_dir * np.float32(500.0)
        sx, sy, _depth, valid = cam.project(pts)
        ix = np.rint(sx).astype(np.int32)
        iy = np.rint(sy).astype(np.int32)
        ok = valid & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        if not ok.any():
            return
        idx = np.flatnonzero(ok)
        ix, iy = ix[idx], iy[idx]
        twinkle = np.float32(0.70) + np.float32(0.30) * np.sin(np.float32(t) * self.star_freq[idx] + self.star_ph[idx])
        mag = self.star_mag[idx] * twinkle * np.float32(strength)
        col = self.star_col[idx] * mag[:, None]
        np.add.at(sky, (iy, ix), col)
        bright = mag > np.float32(0.28)
        if bright.any():
            mat[iy[bright], ix[bright]] = MAT_STAR

    def _draw_ringed_planet(self, sky: np.ndarray, mat: np.ndarray,
                            rx: np.ndarray, ry: np.ndarray, rz: np.ndarray, look: dict, ws: dict | None = None):
        """Analytic 3D banded gas giant + tilted planetary ring system with Cassini gap & shadow."""
        ws = ws or {}
        pdir = ws.get("planet_dir", look["planet_dir"])
        R = float(look["planet_rad"])
        pvis = np.float32(ws.get("planet_vis", look.get("planet_vis", 1.0)))
        if float(pvis) <= 0.04:
            return
        # Quick angular proximity cull (planet + rings span <= 2.7*R)
        dot_p = rx * pdir[0] + ry * pdir[1] + rz * pdir[2]
        cos_cut = math.cos(min(1.2, R * 2.85))
        mask = (dot_p > np.float32(cos_cut)) & (ry > np.float32(-0.02))
        if not mask.any():
            return

        # Build local planet tangent frame (pu right, pv tilted polar up)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        pu = np.cross(up_ref, pdir)
        pu /= max(1e-6, float(np.linalg.norm(pu)))
        pv0 = np.cross(pdir, pu)
        # Tilt planet axis ~21 degrees for iconic dramatic ring slant!
        tilt = 0.36
        ct, st = math.cos(tilt), math.sin(tilt)
        pu_t = pu * ct + pv0 * st
        pv_t = -pu * st + pv0 * ct

        ys, xs = np.nonzero(mask)
        rrx, rry, rrz = rx[ys, xs], ry[ys, xs], rz[ys, xs]
        dp = dot_p[ys, xs]
        inv_dp = np.float32(1.0) / np.maximum(dp, np.float32(0.2))
        # Normalized tangent plane coordinates in units of planet radius R
        u = (rrx * pu_t[0] + rry * pu_t[1] + rrz * pu_t[2]) * inv_dp / np.float32(R)
        v = (rrx * pv_t[0] + rry * pv_t[1] + rrz * pv_t[2]) * inv_dp / np.float32(R)

        # Sun direction in planet local coordinates
        sdir = look["sun_dir"]
        su = float(np.dot(sdir, pu_t))
        sv = float(np.dot(sdir, pv_t))
        sw = float(np.dot(sdir, -pdir))  # positive when sun lights the face toward us
        sn = math.sqrt(su * su + sv * sv + sw * sw) + 1e-6
        su, sv, sw = su / sn, sv / sn, sw / sn

        # Sphere intersection in normalized disk coords
        r2 = u * u + v * v
        in_sphere = r2 < np.float32(1.0)
        sphere_cov = np.clip((np.float32(1.0) - np.sqrt(np.maximum(r2, np.float32(0.0)))) * np.float32(12.0), 0.0, 1.0)

        # Tilted ring plane intersection: clean elliptical Saturn-like rings wrapping around equator
        sin_rp = np.float32(0.32)
        xr = u
        zr = v / sin_rp
        rr = np.sqrt(xr * xr + zr * zr)
        in_ring = (rr > np.float32(1.30)) & (rr < np.float32(2.48))
        # Crisp Cassini division gap + smooth alias-free concentric ringlet bands
        cassini = 1.0 - np.exp(-((rr - np.float32(1.94)) / np.float32(0.085)) ** 2)
        bands = 0.74 + 0.26 * np.sin(rr * np.float32(10.5))
        ring_edge = (np.clip((rr - np.float32(1.30)) * np.float32(7.0), 0.0, 1.0)
                     * np.clip((np.float32(2.48) - rr) * np.float32(6.5), 0.0, 1.0))
        # Attenuate rings proportionally to planet_vis (veiled softly in monsoon storms!)
        ring_alpha = np.where(in_ring, np.clip(bands * cassini * ring_edge * np.float32(0.84) * pvis, 0.0, 0.88), np.float32(0.0))
        # Planet casts soft smooth shadow on the far back side of the rings
        behind_sun = np.clip((zr - np.float32(0.10)) * np.float32(2.5), 0.0, 1.0) * np.clip((np.float32(0.95) - np.abs(xr)) * np.float32(3.5), 0.0, 1.0)
        ring_lit = np.float32(0.96) - np.float32(0.62) * behind_sun
        ring_col = look["ring_col"][None, :] * ring_lit[:, None]

        # Back half of rings (v >= 0 passes cleanly behind top half of planet; v < 0 crosses cleanly in front!)
        back_ring = ring_alpha * (v >= np.float32(0.0)).astype(np.float32)
        front_ring = ring_alpha * (v < np.float32(0.0)).astype(np.float32)

        cur = sky[ys, xs].copy()
        # Composite back rings first
        cur = cur * (1.0 - back_ring)[:, None] + ring_col * back_ring[:, None]

        # Composite banded gas giant sphere (keep disc silhouette clearly readable whenever rings show!)
        if in_sphere.any():
            w = np.sqrt(np.clip(np.float32(1.0) - r2, 0.0, 1.0))
            lat_band = np.float32(0.5) + np.float32(0.5) * np.sin(v * np.float32(13.5) + np.float32(0.5) * np.sin(u * np.float32(4.5)))
            storm = np.exp(-((u - np.float32(0.22)) ** 2 / np.float32(0.03) + (v + np.float32(0.18)) ** 2 / np.float32(0.012)))
            alb = look["planet_a"][None, :] * (1.0 - lat_band)[:, None] + look["planet_b"][None, :] * lat_band[:, None]
            alb += storm[:, None] * np.array([0.22, 0.14, 0.08], np.float32)
            # Soft spherical Lambert + subtle atmospheric limb glow
            ndotl = u * np.float32(su) + v * np.float32(sv) + w * np.float32(max(0.25, sw + 0.48))
            lit = np.clip(ndotl * np.float32(1.15) + np.float32(0.20), 0.0, 1.0)
            limb = (np.float32(1.0) - w) ** np.float32(2.4) * (np.float32(0.35) + np.float32(0.65) * lit)
            p_col = alb * (np.float32(0.18) + np.float32(0.84) * lit)[:, None] + look["sun_col"][None, :] * (limb * np.float32(0.34))[:, None]
            # Blend smoothly with atmospheric sky haze (sphere stays cohesive with rings at all pvis!)
            eff_cov = sphere_cov * np.clip(np.float32(0.52) + np.float32(0.48) * lit, 0.0, 1.0) * np.clip(pvis * np.float32(1.35), 0.0, 1.0)
            cur = cur * (1.0 - eff_cov)[:, None] + p_col * eff_cov[:, None]

        # Composite front rings crossing cleanly over the planet!
        cur = cur * (1.0 - front_ring)[:, None] + ring_col * front_ring[:, None]
        sky[ys, xs] = cur
        # Mark bright ring/planet pixels as MAT_STAR only when clearly visible (not buried in storm clouds)
        if float(pvis) > 0.55:
            bright_p = (sphere_cov > np.float32(0.6)) | (ring_alpha > np.float32(0.45))
            if bright_p.any():
                mat[ys[bright_p], xs[bright_p]] = MAT_STAR

    def _draw_crescent_moon(self, sky: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray, look: dict):
        """Small sculpted companion crescent moon high in the exoplanet sky."""
        mdir = look["moon_dir"]
        R = 0.044
        dot_m = rx * mdir[0] + ry * mdir[1] + rz * mdir[2]
        mask = dot_m > np.float32(math.cos(R * 1.35))
        if not mask.any():
            return
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        mu = np.cross(up_ref, mdir)
        mu /= max(1e-6, float(np.linalg.norm(mu)))
        mv = np.cross(mdir, mu)
        ys, xs = np.nonzero(mask)
        rrx, rry, rrz = rx[ys, xs], ry[ys, xs], rz[ys, xs]
        u = (rrx * mu[0] + rry * mu[1] + rrz * mu[2]) / np.float32(R)
        v = (rrx * mv[0] + rry * mv[1] + rrz * mv[2]) / np.float32(R)
        r2 = u * u + v * v
        cov = np.clip((np.float32(1.0) - np.sqrt(np.maximum(r2, np.float32(0.0)))) * np.float32(6.0), 0.0, 1.0)
        w = np.sqrt(np.clip(np.float32(1.0) - r2, 0.0, 1.0))
        lit = np.clip((u * np.float32(0.75) + v * np.float32(0.32) + w * np.float32(0.58)) * np.float32(2.2), 0.0, 1.0)
        mcol = np.array([0.96, 0.94, 0.88], dtype=np.float32) * (np.float32(0.10) + np.float32(0.95) * lit)[:, None]
        eff = cov * (np.float32(0.35) + np.float32(0.65) * lit)
        sky[ys, xs] = sky[ys, xs] * (1.0 - eff)[:, None] + mcol * eff[:, None]

    def _draw_aurora(self, sky: np.ndarray, mat: np.ndarray,
                     rx: np.ndarray, ry: np.ndarray, rz: np.ndarray, t: float, telem, strength: float):
        """Shimmering vertical Aurora Borealis curtains undulating to pad_env & spectrum."""
        band = (ry > np.float32(0.05)) & (ry < np.float32(0.72))
        if not band.any():
            return
        ys, xs = np.nonzero(band)
        rrx, rry, rrz = rx[ys, xs], ry[ys, xs], rz[ys, xs]
        az = np.arctan2(rrx, rrz)

        # Dual undulating luminous ribbons
        pad = float(telem.pad_env)
        e_boost = np.float32((0.72 + 0.55 * pad + 0.30 * float(telem.lead_env)) * strength)
        w1 = np.sin(az * np.float32(3.2) + np.float32(t * 0.42)) + np.float32(0.55) * np.sin(az * np.float32(7.5) - np.float32(t * 0.78))
        y_base = np.float32(0.24) + np.float32(0.07) * w1
        dy = rry - y_base
        curtain = np.exp(-np.where(dy > 0, dy * np.float32(5.2), dy * np.float32(16.0)) ** 2)
        stripes = np.float32(0.55) + np.float32(0.45) * np.sin(az * np.float32(26.0) + w1 * np.float32(2.8) + np.float32(t * 1.4))
        intensity = curtain * stripes * e_boost * np.clip(rry * np.float32(6.0), 0.0, 1.0)

        # Emerald-cyan lower edge transitioning to shimmering violet-magenta upper fringe
        up_mix = np.clip(dy * np.float32(3.8), 0.0, 1.0)[:, None]
        c_low = np.array([0.14, 0.96, 0.68], dtype=np.float32)
        c_hi = np.array([0.52, 0.30, 0.96], dtype=np.float32)
        acol = c_low * (1.0 - up_mix) + c_hi * up_mix
        sky[ys, xs] += acol * (intensity * np.float32(0.62))[:, None]

    def _draw_clouds(self, sky: np.ndarray, rx: np.ndarray, ry: np.ndarray, rz: np.ndarray,
                     t: float, look: dict, sun_glow: np.ndarray, lightning_flash: float,
                     ws: dict | None = None):
        """Planar projected drifting volumetric sky clouds with evolving fronts & lightning."""
        ws = ws or {}
        cover = float(ws.get("cloud_cover", look["cloud_cover"]))
        alpha = float(ws.get("cloud_alpha", look["cloud_alpha"]))
        if alpha <= 0.02:
            return
        above = ry > np.float32(0.015)
        if not above.any():
            return
        ys, xs = np.nonzero(above)
        rrx, rry, rrz = rx[ys, xs], ry[ys, xs], rz[ys, xs]

        wind_x = float(ws.get("wind_x", 0.95))
        wind_z = float(ws.get("wind_z", 0.45))
        inv_y = np.float32(1.0) / np.maximum(rry, np.float32(0.045))
        u = rrx * inv_y * np.float32(16.0) + np.float32(t * wind_x)
        v = rrz * inv_y * np.float32(16.0) + np.float32(t * wind_z)
        tex = self.cloud_tex
        n1 = tex[(v + np.float32(2048.0)).astype(np.int32) & 127,
                 (u + np.float32(2048.0)).astype(np.int32) & 127]
        n2 = tex[(v * np.float32(2.3) + np.float32(2079.0)).astype(np.int32) & 127,
                 (u * np.float32(2.3) + np.float32(2111.0)).astype(np.int32) & 127]
        dens = np.clip((n1 * np.float32(0.66) + n2 * np.float32(0.34) - np.float32(0.76 - cover * 0.48)) * np.float32(3.1),
                       0.0, 1.0)
        # Soft fade near horizon so clouds dissolve naturally into mist
        fade = np.clip((rry - np.float32(0.018)) * np.float32(6.5), 0.0, 1.0)
        dens *= fade * np.float32(alpha)

        # Sunlit cloud rims + optional storm lightning core glow on snares!
        squall = float(ws.get("squall", 0.0))
        sg = sun_glow[ys, xs]
        rim = np.clip(sg * np.float32(0.85 * (1.0 - 0.5 * squall)) + (np.float32(1.0) - dens) * np.float32(0.35), 0.0, 1.0)
        c_base = look["cloud_col"] * np.float32(1.0 - 0.45 * squall)
        c_lit = look["cloud_lit"] * np.float32(1.0 - 0.35 * squall)
        ccol = c_base[None, :] * (1.0 - rim)[:, None] + c_lit[None, :] * rim[:, None]
        if lightning_flash > 0.02:
            # Concentrated storm cell illumination inside dense clouds!
            cell = np.clip((n1 - np.float32(0.45)) * np.float32(3.0), 0.0, 1.0)
            bolt = cell * np.float32(lightning_flash * 1.15)
            ccol = ccol + bolt[:, None] * np.array([0.62, 0.80, 1.00], dtype=np.float32)

        # Dense storm clouds genuinely veil sky/planet behind them!
        sky[ys, xs] = sky[ys, xs] * (1.0 - dens * np.float32(0.95))[:, None] + ccol * dens[:, None]
