# SPDX-License-Identifier: AGPL-3.0-or-later
"""Endless forward-streaming procedural exoplanet world for Space Ark Descent.

Inspired by StasisKit's garden_world.py (Planter / Zone streaming):
  * NO repeating terrain tiles! A sliding 256x256 ring-buffer heightfield streams
    unique non-repeating terrain rows ahead at the horizon and recycles behind.
  * Seeded BiomeZone sequence morphs geology, palettes, water basins, flora mix,
    and dancing creature herds endlessly across 6 distinct exoplanet regions:
      - emerald_valley   : winding turquoise river, rolling emerald foothills, mixed groves
      - canyon_mesas     : towering terraced terracotta sandstone mesas & deep turquoise gorge
      - biolum_grove     : mystical mossy hollow dense with glowing lantern mushrooms & veins
      - mirror_lakes     : expansive glass-calm lakes & wooded archipelago islands
      - highland_plateaus: elevated craggy snow-capped fjord peaks & frost-tipped pines
      - landing_meadow   : wide flat terraced flower plateau & big dancing creature herds
  * Row-by-row flora & creature streaming keeps O(1) RAM forever (~3.5 MB).
  * Fast chunked vectorized 3D raymarcher with exact bilinear refinement + water plane.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..util import periodic_noise

# Sliding ring-buffer terrain grid dimensions (384 m x 384 m active window at 1.5 m/cell)
GRID_NX = 256
GRID_NZ = 256
DX = 1.5
DZ = 1.5
HALF_W = 0.5 * GRID_NX * DX   # 192 m lateral reach each side of valley spine
WATER_LEVEL = 2.8

# Semantic material IDs aligned with junglekit.scenes._gfx3d
MAT_TERRAIN = 1
MAT_WATER = 2
MAT_FOLIAGE = 3
MAT_WOOD = 4
MAT_SNOW = 6
MAT_CHAR = 8
MAT_GLOW = 9

# Flora / creature color role indices (mapped per-biome & tinted by variant lighting)
ROLE_TRUNK = 0
ROLE_CANOPY_DARK = 1
ROLE_CANOPY_MID = 2
ROLE_CANOPY_LIT = 3
ROLE_BLOSSOM = 4
ROLE_FERN = 5
ROLE_CREATURE_BODY = 6
ROLE_CREATURE_ACCENT = 7
ROLE_CREATURE_DARK = 8


def _f3(r, g, b):
    return np.array([r, g, b], dtype=np.float32)


# -----------------------------------------------------------------------------
# Six Distinct Procedural Exoplanet Biomes
# -----------------------------------------------------------------------------
BIOME_NAMES = (
    "emerald_valley",
    "canyon_mesas",
    "biolum_grove",
    "mirror_lakes",
    "highland_plateaus",
    "landing_meadow",
)

BIOMES = {
    "emerald_valley": dict(
        length=(105.0, 145.0),
        valley_w=22.0,
        wall_h=18.5,
        wall_pow=1.45,
        terrace=0.0,
        hill_amp=8.5,
        ridge_amp=6.5,
        base_h=3.6,
        river_w=(7.0, 12.0),
        lake_factor=0.0,
        clearing_prob=0.80,
        # Biome ground & rock albedo
        ground_a=_f3(0.13, 0.43, 0.19),
        ground_b=_f3(0.26, 0.54, 0.22),
        clearing=_f3(0.34, 0.62, 0.27),
        ridge=_f3(0.21, 0.37, 0.22),
        cliff=_f3(0.36, 0.32, 0.30),
        peak=_f3(0.68, 0.63, 0.58),
        snow_h=29.0,
        vein_col=_f3(0.30, 0.92, 0.62),
        vein_str=0.18,
        mist_tint=_f3(1.00, 0.98, 0.96),
        mist_mul=1.0,
        aurora_add=0.0,
        # Flora mix weights: (canopy, spiral_palm, mushroom, fern)
        flora_w=(0.38, 0.26, 0.18, 0.18),
        flora_density=0.76,
        flora_pal=np.array([
            [0.34, 0.22, 0.15],
            [0.08, 0.30, 0.15],
            [0.17, 0.50, 0.21],
            [0.44, 0.69, 0.26],
            [0.96, 0.60, 0.24],
            [0.24, 0.62, 0.29],
            [0.86, 0.74, 0.56],
            [0.22, 0.92, 0.85],
            [0.20, 0.16, 0.18],
        ], dtype=np.float32),
        creature_n=7,
    ),
    "canyon_mesas": dict(
        length=(105.0, 145.0),
        valley_w=17.5,
        wall_h=27.0,
        wall_pow=0.92,
        terrace=0.78,        # Sculpted stepped sandstone mesa strata!
        hill_amp=6.5,
        ridge_amp=8.5,
        base_h=3.4,
        river_w=(6.5, 10.5),
        lake_factor=0.0,
        clearing_prob=0.65,
        ground_a=_f3(0.50, 0.29, 0.17),
        ground_b=_f3(0.64, 0.38, 0.21),
        clearing=_f3(0.56, 0.44, 0.24),
        ridge=_f3(0.58, 0.30, 0.18),
        cliff=_f3(0.68, 0.34, 0.20),
        peak=_f3(0.84, 0.58, 0.36),
        snow_h=39.0,
        vein_col=_f3(1.00, 0.70, 0.28),
        vein_str=0.22,
        mist_tint=_f3(1.16, 0.86, 0.72),
        mist_mul=0.92,
        aurora_add=0.0,
        flora_w=(0.14, 0.46, 0.12, 0.28),
        flora_density=0.52,
        flora_pal=np.array([
            [0.42, 0.26, 0.16],
            [0.22, 0.34, 0.16],
            [0.34, 0.48, 0.19],
            [0.64, 0.62, 0.24],
            [1.00, 0.54, 0.22],
            [0.40, 0.56, 0.22],
            [0.92, 0.76, 0.52],
            [1.00, 0.66, 0.24],
            [0.26, 0.16, 0.14],
        ], dtype=np.float32),
        creature_n=6,
    ),
    "biolum_grove": dict(
        length=(105.0, 145.0),
        valley_w=24.0,
        wall_h=17.5,
        wall_pow=1.35,
        terrace=0.0,
        hill_amp=7.5,
        ridge_amp=6.0,
        base_h=3.8,
        river_w=(6.0, 11.0),
        lake_factor=0.12,
        clearing_prob=0.85,
        ground_a=_f3(0.05, 0.18, 0.25),
        ground_b=_f3(0.09, 0.28, 0.34),
        clearing=_f3(0.11, 0.34, 0.42),
        ridge=_f3(0.08, 0.17, 0.30),
        cliff=_f3(0.14, 0.14, 0.28),
        peak=_f3(0.28, 0.26, 0.48),
        snow_h=34.0,
        vein_col=_f3(0.18, 0.96, 0.96),
        vein_str=0.92,
        mist_tint=_f3(0.62, 0.76, 1.18),
        mist_mul=1.18,
        aurora_add=0.35,
        flora_w=(0.12, 0.14, 0.52, 0.22),  # Dense glowing mushroom & lantern forest!
        flora_density=0.86,
        flora_pal=np.array([
            [0.18, 0.16, 0.28],
            [0.05, 0.24, 0.32],
            [0.11, 0.48, 0.58],
            [0.26, 0.84, 0.92],
            [1.00, 0.36, 0.84],  # Vivid bioluminescent magenta mushrooms!
            [0.16, 0.80, 0.84],
            [0.74, 0.94, 1.00],
            [1.00, 0.46, 0.90],
            [0.15, 0.13, 0.28],
        ], dtype=np.float32),
        creature_n=8,
    ),
    "mirror_lakes": dict(
        length=(110.0, 150.0),
        valley_w=36.0,
        wall_h=17.0,
        wall_pow=1.55,
        terrace=0.0,
        hill_amp=6.8,
        ridge_amp=5.8,
        base_h=2.1,          # Wide flooded mirror basin with scenic wooded islands!
        river_w=(22.0, 34.0),
        lake_factor=0.85,
        clearing_prob=0.60,
        ground_a=_f3(0.12, 0.38, 0.28),
        ground_b=_f3(0.22, 0.48, 0.34),
        clearing=_f3(0.28, 0.56, 0.36),
        ridge=_f3(0.16, 0.30, 0.34),
        cliff=_f3(0.26, 0.30, 0.36),
        peak=_f3(0.72, 0.78, 0.86),
        snow_h=22.0,
        vein_col=_f3(0.24, 0.94, 0.88),
        vein_str=0.28,
        mist_tint=_f3(0.84, 1.00, 1.12),
        mist_mul=1.12,
        aurora_add=0.20,
        flora_w=(0.30, 0.42, 0.14, 0.14),
        flora_density=0.58,
        flora_pal=np.array([
            [0.32, 0.24, 0.18],
            [0.07, 0.28, 0.22],
            [0.15, 0.46, 0.36],
            [0.38, 0.70, 0.52],
            [0.42, 0.98, 0.86],
            [0.20, 0.62, 0.48],
            [0.88, 0.92, 0.94],
            [0.30, 0.96, 0.92],
            [0.18, 0.20, 0.26],
        ], dtype=np.float32),
        creature_n=6,
    ),
    "highland_plateaus": dict(
        length=(105.0, 145.0),
        valley_w=21.0,
        wall_h=24.0,
        wall_pow=1.22,
        terrace=0.22,
        hill_amp=9.5,
        ridge_amp=8.5,
        base_h=4.6,
        river_w=(5.5, 9.5),
        lake_factor=0.05,
        clearing_prob=0.75,
        ground_a=_f3(0.13, 0.28, 0.25),
        ground_b=_f3(0.24, 0.39, 0.35),
        clearing=_f3(0.36, 0.50, 0.46),
        ridge=_f3(0.26, 0.36, 0.40),
        cliff=_f3(0.32, 0.36, 0.44),
        peak=_f3(0.86, 0.92, 0.98),  # Gleaming snow-capped peaks!
        snow_h=14.0,
        vein_col=_f3(0.34, 0.98, 0.78),
        vein_str=0.26,
        mist_tint=_f3(0.86, 0.98, 1.12),
        mist_mul=1.22,
        aurora_add=0.65,
        flora_w=(0.60, 0.12, 0.14, 0.14),  # Frosted alpine conifer groves
        flora_density=0.70,
        flora_pal=np.array([
            [0.28, 0.22, 0.20],
            [0.08, 0.24, 0.22],
            [0.16, 0.38, 0.34],
            [0.74, 0.86, 0.92],  # Snow-dusted crowns!
            [0.42, 1.00, 0.82],
            [0.24, 0.52, 0.44],
            [0.92, 0.95, 0.98],
            [0.38, 1.00, 0.82],
            [0.18, 0.22, 0.28],
        ], dtype=np.float32),
        creature_n=7,
    ),
    "landing_meadow": dict(
        length=(95.0, 125.0),
        valley_w=30.0,
        wall_h=15.0,
        wall_pow=1.60,
        terrace=0.0,
        hill_amp=5.5,
        ridge_amp=4.5,
        base_h=4.1,
        river_w=(6.0, 9.0),
        lake_factor=0.0,
        clearing_prob=1.0,   # Guaranteed wide flat landing-zone clearing!
        ground_a=_f3(0.18, 0.48, 0.21),
        ground_b=_f3(0.34, 0.62, 0.24),
        clearing=_f3(0.42, 0.70, 0.30),
        ridge=_f3(0.24, 0.42, 0.24),
        cliff=_f3(0.38, 0.34, 0.30),
        peak=_f3(0.72, 0.66, 0.60),
        snow_h=28.0,
        vein_col=_f3(0.48, 0.96, 0.58),
        vein_str=0.22,
        mist_tint=_f3(1.06, 1.00, 0.90),
        mist_mul=0.88,
        aurora_add=0.0,
        flora_w=(0.30, 0.24, 0.22, 0.24),
        flora_density=0.66,
        flora_pal=np.array([
            [0.36, 0.23, 0.15],
            [0.10, 0.34, 0.16],
            [0.22, 0.56, 0.23],
            [0.52, 0.76, 0.28],
            [1.00, 0.70, 0.28],
            [0.30, 0.68, 0.30],
            [0.90, 0.76, 0.54],
            [0.24, 0.94, 0.86],
            [0.20, 0.16, 0.18],
        ], dtype=np.float32),
        creature_n=9,
    ),
}

# Variant-weighted biome sequences (every variant explores ALL regions, starting in its signature!)
VARIANT_BIOME_POOLS = {
    "exo_dawn": (
        "emerald_valley",
        ("canyon_mesas", "biolum_grove", "mirror_lakes", "highland_plateaus", "landing_meadow", "emerald_valley"),
    ),
    "monsoon_scan": (
        "canyon_mesas",
        ("mirror_lakes", "emerald_valley", "highland_plateaus", "biolum_grove", "landing_meadow", "canyon_mesas"),
    ),
    "biolum_twilight": (
        "biolum_grove",
        ("mirror_lakes", "landing_meadow", "canyon_mesas", "highland_plateaus", "emerald_valley", "biolum_grove"),
    ),
    "highland_mist": (
        "highland_plateaus",
        ("mirror_lakes", "biolum_grove", "landing_meadow", "emerald_valley", "canyon_mesas", "highland_plateaus"),
    ),
}


@dataclass
class FloraArchetype:
    """Local-space disc cloud for one procedural dancing tree/plant type."""

    lx: np.ndarray      # (K,) float32
    ly: np.ndarray      # (K,) float32
    lz: np.ndarray      # (K,) float32
    rad: np.ndarray     # (K,) float32 world radius
    role: np.ndarray    # (K,) uint8 color role
    mat: np.ndarray     # (K,) uint8 material ID
    hfrac: np.ndarray   # (K,) float32 normalized height 0..1
    crown: np.ndarray   # (K,) float32 1 on upper fronds/crown
    glow: np.ndarray    # (K,) float32 0..1 bioluminescence weight


@dataclass
class BiomeZone:
    """One non-repeating procedural region along +Z."""

    name: str
    z0: float
    z1: float
    river_side: float
    river_half: float
    clearing: tuple[float, float, float] | None   # (cx, cz, radius) if zone has a landing clearing
    clearing_scanned: bool = False


def _build_archetypes() -> list[FloraArchetype]:
    """Build 4 distinct, charming 3D dancing flora archetypes with solid overlapping trunks."""

    def _pack(rows):
        arr = np.asarray(rows, dtype=np.float32)
        return FloraArchetype(
            lx=arr[:, 0].copy(),
            ly=arr[:, 1].copy(),
            lz=arr[:, 2].copy(),
            rad=arr[:, 3].copy(),
            role=arr[:, 4].astype(np.uint8),
            mat=arr[:, 5].astype(np.uint8),
            hfrac=arr[:, 6].copy(),
            crown=arr[:, 7].copy(),
            glow=arr[:, 8].copy(),
        )

    # 0: Lush Dancing Canopy Tree / Frosted Pine
    t0 = []
    for i in range(9):
        f = i / 8.0
        t0.append((0.28 * math.sin(f * 2.2), 0.28 + f * 3.7, 0.14 * f, 0.62 - 0.16 * f,
                   ROLE_TRUNK, MAT_WOOD, f * 0.55, 0.0, 0.0))
    for k in range(5):
        a = k * math.tau / 5.0 + 0.2
        t0.append((math.cos(a) * 1.45, 3.85 + 0.25 * math.sin(k * 2.1), math.sin(a) * 1.45,
                   1.28, ROLE_CANOPY_DARK, MAT_FOLIAGE, 0.68, 0.7, 0.0))
    for k in range(5):
        a = k * math.tau / 5.0 + 0.85
        t0.append((math.cos(a) * 1.20, 4.95 + 0.2 * math.cos(k * 1.7), math.sin(a) * 1.20,
                   1.22, ROLE_CANOPY_MID, MAT_FOLIAGE, 0.84, 0.95, 0.0))
    t0.append((0.0, 5.85, 0.0, 1.32, ROLE_CANOPY_LIT, MAT_FOLIAGE, 1.00, 1.0, 0.0))
    t0.append((0.65, 5.55, 0.35, 0.98, ROLE_CANOPY_LIT, MAT_FOLIAGE, 0.96, 1.0, 0.0))
    t0.append((-0.55, 5.50, -0.40, 0.95, ROLE_CANOPY_LIT, MAT_FOLIAGE, 0.95, 1.0, 0.0))
    for k in range(4):
        a = k * math.tau / 4.0 + 0.4
        t0.append((math.cos(a) * 1.55, 4.35 + 0.45 * (k % 2), math.sin(a) * 1.55,
                   0.48, ROLE_BLOSSOM, MAT_GLOW, 0.82, 1.0, 0.65))
    arch0 = _pack(t0)

    # 1: Swaying Alien Spiral Palm / Willow
    t1 = []
    for i in range(12):
        f = i / 11.0
        t1.append((0.55 * math.sin(f * 2.6), 0.28 + f * 5.75, 0.25 * math.cos(f * 2.0) - 0.25,
                   0.54 - 0.16 * f, ROLE_TRUNK, MAT_WOOD, f * 0.75, 0.0, 0.0))
    top_x, top_y, top_z = 0.55 * math.sin(2.6), 6.08, 0.25 * math.cos(2.0) - 0.25
    for k in range(5):
        a = k * math.tau / 5.0
        ca, sa = math.cos(a), math.sin(a)
        for j in range(1, 4):
            u = j / 3.0
            reach = 0.75 + u * 2.25
            dy = 0.65 * math.sin(u * math.pi * 0.82) - 0.55 * u * u
            role = ROLE_CANOPY_LIT if j == 1 else (ROLE_CANOPY_MID if j == 2 else ROLE_FERN)
            t1.append((top_x + ca * reach, top_y + dy, top_z + sa * reach,
                       0.85 - 0.20 * u, role, MAT_FOLIAGE, 0.85 + 0.15 * u, 1.0, 0.12 if j == 3 else 0.0))
    t1.append((top_x, top_y + 0.55, top_z, 0.62, ROLE_BLOSSOM, MAT_GLOW, 0.96, 1.0, 0.72))
    arch1 = _pack(t1)

    # 2: Bioluminescent Lantern Mushroom Tree
    t2 = []
    for i in range(7):
        f = i / 6.0
        t2.append((0.35 * math.sin(f * 3.0), 0.25 + f * 3.0, 0.12 * f,
                   0.54 - 0.12 * f, ROLE_CREATURE_BODY, MAT_WOOD, f * 0.62, 0.0, 0.18))
    for k in range(7):
        a = k * math.tau / 7.0
        t2.append((math.cos(a) * 1.48, 3.25, math.sin(a) * 1.48,
                   0.82, ROLE_BLOSSOM, MAT_GLOW, 0.86, 1.0, 0.68))
    for k in range(3):
        a = k * math.tau / 3.0 + 0.5
        t2.append((math.cos(a) * 0.65, 3.85, math.sin(a) * 0.65,
                   0.92, ROLE_BLOSSOM, MAT_GLOW, 0.96, 1.0, 0.62))
    t2.append((0.0, 4.15, 0.0, 0.95, ROLE_CANOPY_LIT, MAT_GLOW, 1.00, 1.0, 0.55))
    arch2 = _pack(t2)

    # 3: Dancing Meadow Fern & Blossom Clump
    t3 = []
    t3.append((0.0, 0.45, 0.0, 0.72, ROLE_CANOPY_DARK, MAT_FOLIAGE, 0.30, 0.4, 0.0))
    for k in range(5):
        a = k * math.tau / 5.0 + 0.3
        ca, sa = math.cos(a), math.sin(a)
        t3.append((ca * 0.85, 0.95, sa * 0.85, 0.64, ROLE_FERN, MAT_FOLIAGE, 0.68, 0.9, 0.1))
        t3.append((ca * 1.45, 1.45, sa * 1.45, 0.50, ROLE_CANOPY_LIT, MAT_FOLIAGE, 0.92, 1.0, 0.25))
    for k in range(3):
        a = k * math.tau / 3.0 + 0.9
        t3.append((math.cos(a) * 0.92, 1.75, math.sin(a) * 0.92, 0.40,
                   ROLE_BLOSSOM, MAT_GLOW, 1.0, 1.0, 0.95))
    arch3 = _pack(t3)

    return [arch0, arch1, arch2, arch3]


_ARCHETYPES = _build_archetypes()


class ExoplanetWorld:
    """Seeded, endless forward-streaming procedural exoplanet world (<4 MB fixed RAM)."""

    def __init__(self, seed: int = 42, variant: str = "exo_dawn"):
        self.seed = int(seed)
        self.variant = variant if variant in VARIANT_BIOME_POOLS else "exo_dawn"
        self.rng = np.random.default_rng(self.seed)

        # Base seamless noise textures sampled with non-repeating irrational-angle warps
        self._n_broad = periodic_noise(256, 256, beta=2.5, seed=int(self.rng.integers(1 << 30)))
        self._n_ridge = periodic_noise(256, 256, beta=1.9, seed=int(self.rng.integers(1 << 30)))
        self._n_detail = periodic_noise(256, 256, beta=1.35, seed=int(self.rng.integers(1 << 30)))
        self._n_vein = periodic_noise(256, 256, beta=2.1, seed=int(self.rng.integers(1 << 30)))
        self._ph = self.rng.uniform(0.0, 256.0, 8).astype(np.float64)

        self.archetypes = _ARCHETYPES
        self.max_h = 38.0

        # Sliding ring-buffer terrain grids (indexed by [row % GRID_NZ, col])
        self.hmap = np.full((GRID_NZ, GRID_NX), 4.0, dtype=np.float32)
        self.h_sm = np.full((GRID_NZ, GRID_NX), 4.0, dtype=np.float32)
        self.nmap = np.zeros((GRID_NZ, GRID_NX, 3), dtype=np.float32)
        self.nmap[..., 1] = 1.0
        self.nmap_far = self.nmap.copy()
        self.slope = np.zeros((GRID_NZ, GRID_NX), dtype=np.float32)
        self.slope_far = np.zeros((GRID_NZ, GRID_NX), dtype=np.float32)
        self.clearing = np.zeros((GRID_NZ, GRID_NX), dtype=np.float32)
        self.broad = np.full((GRID_NZ, GRID_NX), 0.5, dtype=np.float32)
        self.detail = np.full((GRID_NZ, GRID_NX), 0.5, dtype=np.float32)
        self.veins = np.zeros((GRID_NZ, GRID_NX), dtype=np.float32)

        # Per-row valley spine & smoothly blended biome shading tables (StasisKit planter.tab style!)
        self.row_spine = np.zeros(GRID_NZ, dtype=np.float32)
        self.row_ground_a = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_ground_b = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_clearing = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_ridge = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_cliff = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_peak = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_vein_col = np.zeros((GRID_NZ, 3), dtype=np.float32)
        self.row_snow_h = np.full(GRID_NZ, 28.0, dtype=np.float32)
        self.row_vein_str = np.zeros(GRID_NZ, dtype=np.float32)
        self.row_terrace = np.zeros(GRID_NZ, dtype=np.float32)

        # Fixed lateral column offsets [-HALF_W .. +HALF_W]
        self._col_dx = ((np.arange(GRID_NX, dtype=np.float32) + 0.5) * DX - HALF_W)

        # Streaming state
        self.zones: list[BiomeZone] = []
        self._spine_knots: list[tuple[float, float]] = []  # (z, x) non-repeating spline knots
        self.row_lo = 0
        self.row_hi = 0  # exclusive
        self._zone_count = 0

        # Active streamed dancing trees & creatures (parallel Python lists -> compact arrays on demand)
        self._trees: list[tuple] = []   # (x, y, z, atype, scale, yaw, phase, tint3, biome_name)
        self._crits: list[tuple] = []   # (x, y, z, species, scale, yaw, phase, tint3, biome_name)
        self._tree_dirty = True
        self._crit_dirty = True
        self._tree_arrs = None
        self._crit_arrs = None
        self._pals_cache_key = None
        self._pals_cache_flora = None
        self._pals_cache_crit = None
        self._tbuf_cache = None
        self._wmask_cache = None

        self.reset(variant)

    def reset(self, variant: str | None = None):
        """Reset streaming world cleanly from z = -80 m onward."""
        if variant is not None and variant in VARIANT_BIOME_POOLS:
            self.variant = variant
        self.rng = np.random.default_rng(self.seed + (list(VARIANT_BIOME_POOLS).index(self.variant) * 7919))
        self.zones = []
        self._zone_count = 0
        self._spine_knots = [(-160.0, 0.0), (-60.0, 0.0), (40.0, 6.0), (140.0, -14.0)]
        self._trees = []
        self._crits = []
        self._tree_dirty = True
        self._crit_dirty = True
        self._tree_arrs = None
        self._crit_arrs = None
        self.max_h = 34.0
        self.row_lo = -50
        self.row_hi = -50
        self.ensure_streamed(20.0)

    # ------------------------------------------------------------------
    # Streaming non-repeating valley spine (Catmull-Rom random knots)
    # ------------------------------------------------------------------
    def _ensure_spine(self, z_target: float):
        while self._spine_knots[-1][0] < z_target + 220.0:
            last_z, last_x = self._spine_knots[-1]
            step_z = float(self.rng.uniform(78.0, 128.0))
            # Smoothly meandering lateral excursion (balances left/right, never repeats!)
            drift_bias = -0.18 * last_x
            next_x = last_x + drift_bias + float(self.rng.uniform(-44.0, 44.0))
            self._spine_knots.append((last_z + step_z, next_x))
        # Prune knots far behind
        while len(self._spine_knots) > 8 and self._spine_knots[2][0] < self.row_lo * DZ - 140.0:
            self._spine_knots.pop(0)

    def valley_x(self, z: float) -> float:
        """Continuous non-repeating valley centerline X at arbitrary world Z."""
        self._ensure_spine(z)
        knots = self._spine_knots
        # Find segment [i, i+1] containing z
        idx = 1
        n = len(knots)
        for i in range(1, n - 2):
            if knots[i + 1][0] >= z:
                idx = i
                break
        else:
            idx = max(1, n - 3)
        z0, x0 = knots[idx - 1]
        z1, x1 = knots[idx]
        z2, x2 = knots[idx + 1]
        z3, x3 = knots[min(idx + 2, n - 1)]
        u = max(0.0, min(1.0, (z - z1) / max(1e-4, z2 - z1)))
        # Catmull-Rom cubic interpolation
        u2 = u * u
        u3 = u2 * u
        return 0.5 * ((2.0 * x1) + (-x0 + x2) * u
                      + (2.0 * x0 - 5.0 * x1 + 4.0 * x2 - x3) * u2
                      + (-x0 + 3.0 * x1 - 3.0 * x2 + x3) * u3)

    # ------------------------------------------------------------------
    # Streaming BiomeZone sequence
    # ------------------------------------------------------------------
    def _ensure_zones(self, z_target: float):
        first_name, pool = VARIANT_BIOME_POOLS[self.variant]
        while not self.zones or self.zones[-1].z1 < z_target + 260.0:
            if not self.zones:
                name = first_name
                z0 = -90.0
                z1 = 105.0
            else:
                z0 = self.zones[-1].z1
                # Walk diverse sequence: first few zones guarantee vivid contrast for exploration,
                # then seeded random avoiding the last 2 biomes!
                recent = [q.name for q in self.zones[-2:]]
                if self._zone_count < len(pool):
                    cand_name = pool[self._zone_count - 1]
                    name = cand_name if cand_name not in recent else next(n for n in pool if n not in recent)
                else:
                    cands = [n for n in pool if n not in recent] or list(pool)
                    name = cands[int(self.rng.integers(len(cands)))]
                lo_l, hi_l = BIOMES[name]["length"]
                z1 = z0 + float(self.rng.uniform(lo_l, hi_l))

            b = BIOMES[name]
            r_side = 1.0 if self.rng.random() < 0.5 else -1.0
            r_half = float(self.rng.uniform(*b["river_w"]))
            clearing = None
            if self.rng.random() < b["clearing_prob"] or self._zone_count == 0:
                cz = 0.5 * (z0 + z1) + float(self.rng.uniform(-14.0, 14.0))
                if self._zone_count == 0:
                    cz = 36.0  # Scenic opening clearing right ahead at start!
                vc = self.valley_x(cz)
                # Place flat landing clearing on the scenic dry terrace opposite the river
                side_off = (-r_side) * (15.5 if b["lake_factor"] < 0.4 else 22.0)
                cx = vc + side_off
                crad = 21.5 if name == "landing_meadow" else 18.5
                clearing = (cx, cz, crad)

            self.zones.append(BiomeZone(
                name=name, z0=z0, z1=z1,
                river_side=r_side, river_half=r_half,
                clearing=clearing,
            ))
            self._zone_count += 1

        # Keep recent history + active window
        while len(self.zones) > 10 and self.zones[0].z1 < self.row_lo * DZ - 120.0:
            self.zones.pop(0)

    def zone_at(self, z: float) -> BiomeZone:
        self._ensure_zones(z)
        for q in reversed(self.zones):
            if q.z0 <= z:
                return q
        return self.zones[0]

    def biome_blend_at(self, z: float) -> tuple[BiomeZone, BiomeZone, float]:
        """Return (zone_a, zone_b, blend_t in [0..1]) for silky 24m biome transitions."""
        self._ensure_zones(z)
        trans = 24.0
        for i, q in enumerate(self.zones):
            if q.z0 <= z < q.z1:
                if i + 1 < len(self.zones) and z > q.z1 - trans:
                    u = (z - (q.z1 - trans)) / trans
                    u = u * u * (3.0 - 2.0 * u)
                    return q, self.zones[i + 1], u
                return q, q, 0.0
        q = self.zones[-1]
        return q, q, 0.0

    def upcoming_clearings(self, z_min: float, z_max: float) -> list[tuple[BiomeZone, float, float, float]]:
        """List (zone, cx, cz, radius) for candidate clearings in [z_min, z_max]."""
        self._ensure_zones(z_max)
        out = []
        for q in self.zones:
            if q.clearing is not None:
                cx, cz, cr = q.clearing
                if z_min <= cz <= z_max:
                    out.append((q, cx, cz, cr))
        return out

    # ------------------------------------------------------------------
    # Row-by-row terrain & flora/creature streaming
    # ------------------------------------------------------------------
    def _sample_tex_row(self, tex: np.ndarray, wx: np.ndarray, wz_s: float,
                        scale: float, ang: float, off_u: float, off_v: float) -> np.ndarray:
        """Sample a 256x256 seamless texture along a rotated world row (no axis repetition)."""
        ca, sa = math.cos(ang), math.sin(ang)
        u = (wx * ca - wz_s * sa) * scale + off_u + 4096.0
        v = (wx * sa + wz_s * ca) * scale + off_v + 4096.0
        iu = u.astype(np.int32) & 255
        iv = v.astype(np.int32) & 255
        return tex[iv, iu]

    def _generate_row(self, row_idx: int):
        """Synthesize one complete 256-cell terrain row + flora/creatures into the ring buffer."""
        z = (row_idx + 0.5) * DZ
        slot = row_idx % GRID_NZ
        vc = self.valley_x(z)
        self.row_spine[slot] = np.float32(vc)

        za, zb, bt = self.biome_blend_at(z)
        ba, bb = BIOMES[za.name], BIOMES[zb.name]
        w_a, w_b = 1.0 - bt, bt

        # Smoothly blend biome shading parameters into per-row table
        self.row_ground_a[slot] = ba["ground_a"] * w_a + bb["ground_a"] * w_b
        self.row_ground_b[slot] = ba["ground_b"] * w_a + bb["ground_b"] * w_b
        self.row_clearing[slot] = ba["clearing"] * w_a + bb["clearing"] * w_b
        self.row_ridge[slot] = ba["ridge"] * w_a + bb["ridge"] * w_b
        self.row_cliff[slot] = ba["cliff"] * w_a + bb["cliff"] * w_b
        self.row_peak[slot] = ba["peak"] * w_a + bb["peak"] * w_b
        self.row_vein_col[slot] = ba["vein_col"] * w_a + bb["vein_col"] * w_b
        self.row_snow_h[slot] = np.float32(ba["snow_h"] * w_a + bb["snow_h"] * w_b)
        self.row_vein_str[slot] = np.float32(ba["vein_str"] * w_a + bb["vein_str"] * w_b)
        self.row_terrace[slot] = np.float32(ba["terrace"] * w_a + bb["terrace"] * w_b)

        wx = vc + self._col_dx
        dv = np.abs(self._col_dx)

        # Non-repeating multi-angle rotated noise samples
        p = self._ph
        nb = self._sample_tex_row(self._n_broad, wx, z, 0.72, 0.37, p[0], p[1])
        nr = self._sample_tex_row(self._n_ridge, wx, z, 0.85, -0.58, p[2], p[3])
        nd = self._sample_tex_row(self._n_detail, wx, z, 1.35, 1.04, p[4], p[5])
        nv = self._sample_tex_row(self._n_vein, wx, z, 1.05, -0.29, p[6], p[7])
        self.broad[slot] = nb
        self.detail[slot] = nd

        # Blend geological parameters cleanly across biome boundary
        val_w = ba["valley_w"] * w_a + bb["valley_w"] * w_b
        wall_h = ba["wall_h"] * w_a + bb["wall_h"] * w_b
        wall_p = ba["wall_pow"] * w_a + bb["wall_pow"] * w_b
        terrace = ba["terrace"] * w_a + bb["terrace"] * w_b
        hill_a = ba["hill_amp"] * w_a + bb["hill_amp"] * w_b
        ridge_a = ba["ridge_amp"] * w_a + bb["ridge_amp"] * w_b
        base_h = ba["base_h"] * w_a + bb["base_h"] * w_b
        lake_f = ba["lake_factor"] * w_a + bb["lake_factor"] * w_b

        wall_u = np.clip((dv - val_w) / 62.0, 0.0, 1.0)
        wall_rise = (wall_u ** wall_p) * wall_h

        # Optional canyon mesa terracing (sculptural flat-topped plateaus!)
        if terrace > 0.02:
            step_h = 6.2
            t_raw = wall_rise / step_h
            t_fl = np.floor(t_raw)
            t_fr = t_raw - t_fl
            # Smooth plateau ledge profile
            t_step = (t_fl + np.clip((t_fr - 0.55) / 0.35, 0.0, 1.0)) * step_h
            wall_rise = wall_rise * (1.0 - terrace) + t_step * terrace

        ridge_sh = 1.0 - np.abs(2.0 * nr - 1.0)
        hills = nb * (2.4 + hill_a * wall_u) + (ridge_sh ** 1.65) * (0.9 + ridge_a * (wall_u ** 1.15))
        h = base_h + wall_rise + hills + (nd - 0.5) * 0.25

        # Meandering river or expansive mirror lake with archipelago islands
        r_side = za.river_side * w_a + zb.river_side * w_b
        r_half = za.river_half * w_a + zb.river_half * w_b
        r_off = r_side * (10.5 * (1.0 - lake_f)) + 7.5 * math.sin(z * 0.052 + 0.7)
        dr = np.abs((wx - vc) - r_off)
        rw_loc = r_half * (0.85 + 0.28 * math.sin(z * 0.037 + 1.4))
        rt = np.clip(1.0 - (dr / max(2.0, rw_loc)) ** 2, 0.0, 1.0)
        rs = rt * rt * (3.0 - 2.0 * rt)
        # In mirror_lakes, occasional broad noise mounds rise above WATER_LEVEL as wooded islands!
        if lake_f > 0.2:
            island = np.clip((nb - 0.66) * 4.5, 0.0, 1.0) * lake_f
            rs = rs * (1.0 - 0.85 * island)
        h = h * (1.0 - 0.88 * rs) + (0.75 + 0.45 * nd) * rs

        # Carve flat lush meadow clearings from active/nearby zones
        cm = np.zeros(GRID_NX, dtype=np.float32)
        for q in (za, zb):
            if q.clearing is not None:
                cx, cz, crad = q.clearing
                dz_c = z - cz
                if abs(dz_c) < crad * 1.15:
                    d = np.hypot(wx - cx, dz_c)
                    m = np.clip(1.0 - d / crad, 0.0, 1.0)
                    m = m * m * (3.0 - 2.0 * m)
                    cm = np.maximum(cm, m)
        dry = np.clip((h - (WATER_LEVEL + 0.45)) * 1.4, 0.0, 1.0)
        cm_eff = cm * dry
        target_h = 4.65 + 0.42 * nb
        h = h * (1.0 - 0.84 * cm_eff) + target_h * (0.84 * cm_eff)

        # Gentle 1D lateral smoothing for sculptural ridges
        h_lat = h * 0.48 + (np.roll(h, 1) + np.roll(h, -1)) * 0.26
        h_lat[0], h_lat[-1] = h[0], h[-1]
        self.hmap[slot] = h_lat.astype(np.float32)
        self.clearing[slot] = cm
        vein_row = (np.clip(1.0 - np.abs(2.0 * nv - 1.0) * 6.5, 0.0, 1.0) ** 2
                    * (0.35 + 0.65 * cm) * (h_lat > WATER_LEVEL + 0.15))
        self.veins[slot] = vein_row.astype(np.float32)

        hmax_r = float(h_lat.max())
        if hmax_r > self.max_h:
            self.max_h = min(48.0, hmax_r)

        # Spawn dancing flora on every 4th row (~6m spacing along Z)
        dom = zb if bt > 0.5 else za
        if row_idx % 4 == 0:
            self._plant_flora_row(z, vc, h_lat, cm, dom)

        # Spawn well-spaced dancing creature herd when streaming across a clearing center!
        for q in (za, zb):
            if q.clearing is not None:
                cx, cz, crad = q.clearing
                if abs(z - cz) < DZ * 0.6 and not getattr(q, "_herd_spawned", False):
                    q._herd_spawned = True  # type: ignore[attr-defined]
                    self._spawn_clearing_herd(cx, cz, crad, q.name)

    def _update_normals_for_rows(self, r0: int, r1: int):
        """Recompute exact near & silky-smooth far normals for newly streamed rows [r0, r1)."""
        # Include 2-row border so central differences across freshly written rows stay seamless
        lo = max(self.row_lo + 1, r0 - 2)
        hi = min(self.row_hi - 1, r1 + 1)
        if lo >= hi:
            return
        hm = self.hmap
        inv_2dx = np.float32(0.5 / DX)
        inv_2dz = np.float32(0.5 / DZ)
        for r in range(lo, hi):
            s = r % GRID_NZ
            sp = (r - 1) % GRID_NZ
            sn = (r + 1) % GRID_NZ
            row_h = hm[s]
            dhdx = (np.roll(row_h, -1) - np.roll(row_h, 1)) * inv_2dx
            dhdx[0] = (row_h[1] - row_h[0]) / DX
            dhdx[-1] = (row_h[-1] - row_h[-2]) / DX
            dhdz = (hm[sn] - hm[sp]) * inv_2dz
            inv_l = 1.0 / np.sqrt(dhdx * dhdx + 1.0 + dhdz * dhdz)
            self.nmap[s, :, 0] = -dhdx * inv_l
            self.nmap[s, :, 1] = inv_l
            self.nmap[s, :, 2] = -dhdz * inv_l
            self.slope[s] = np.clip(1.0 - inv_l, 0.0, 1.0)

            # Low-pass smoothed height row (7-tap lateral + 3-row axial) -> silky painterly far ridges!
            r3 = (hm[sp] + row_h * 2.0 + hm[sn]) * 0.25
            r5 = (np.roll(r3, -2) + np.roll(r3, -1) * 2.0 + r3 * 3.0 + np.roll(r3, 1) * 2.0 + np.roll(r3, 2)) * (1.0 / 9.0)
            self.h_sm[s] = r5

        for r in range(max(self.row_lo + 2, lo), min(self.row_hi - 2, hi)):
            s = r % GRID_NZ
            sp = (r - 2) % GRID_NZ
            sn = (r + 2) % GRID_NZ
            row_s = self.h_sm[s]
            dhdx = (np.roll(row_s, -2) - np.roll(row_s, 2)) * np.float32(0.25 / DX)
            dhdz = (self.h_sm[sn] - self.h_sm[sp]) * np.float32(0.25 / DZ)
            inv_lf = 1.0 / np.sqrt(dhdx * dhdx + 1.0 + dhdz * dhdz)
            self.nmap_far[s, :, 0] = -dhdx * inv_lf
            self.nmap_far[s, :, 1] = inv_lf
            self.nmap_far[s, :, 2] = -dhdz * inv_lf
            self.slope_far[s] = np.clip(1.0 - inv_lf, 0.0, 1.0)

    def _plant_flora_row(self, z: float, vc: float, h_row: np.ndarray, cm_row: np.ndarray, zone: BiomeZone):
        """Plant procedural dancing trees/ferns across one lateral slice matching the biome."""
        b = BIOMES[zone.name]
        fw = b["flora_w"]
        cdf = (fw[0], fw[0] + fw[1], fw[0] + fw[1] + fw[2], 1.0)
        dens = b["flora_density"]
        rng = self.rng
        # Sample ~11 lateral candidate bands across [-98m .. +98m] from valley spine
        for k in range(11):
            if rng.random() > dens:
                continue
            dx_off = -96.0 + (k + float(rng.uniform(0.12, 0.88))) * (192.0 / 11.0)
            col = int((dx_off + HALF_W) / DX)
            if col < 4 or col >= GRID_NX - 4:
                continue
            h = float(h_row[col])
            cm = float(cm_row[col])
            # Approximate local lateral slope
            sl_approx = abs(float(h_row[col + 1] - h_row[col - 1])) / (2.0 * DX)
            if h < WATER_LEVEL + 0.40 or sl_approx > 0.65 or h > 27.5:
                continue
            if cm > 0.52:
                # Keep flat clearing centers open for dancing creatures & landing scans!
                if cm > 0.68 or rng.random() > 0.42:
                    continue
                atype = 3
                sc = float(rng.uniform(0.85, 1.22))
            else:
                u = float(rng.random())
                atype = 0 if u < cdf[0] else (1 if u < cdf[1] else (2 if u < cdf[2] else 3))
                sc = float(rng.uniform(0.84, 1.36))
            px = vc + dx_off
            pz = z + float(rng.uniform(-2.2, 2.2))
            tint = (
                float(rng.uniform(0.88, 1.12)),
                float(rng.uniform(0.88, 1.12)),
                float(rng.uniform(0.88, 1.12)),
            )
            self._trees.append((px, h - 0.16, pz, atype, sc, float(rng.uniform(0.0, math.tau)),
                                float(rng.uniform(0.0, math.tau)), tint, zone.name))
            self._tree_dirty = True

    def _spawn_clearing_herd(self, cx: float, cz: float, crad: float, biome_name: str):
        """Spawn a well-spaced golden-ring dancing herd of Meadow Striders & Puff-Hoppers."""
        b = BIOMES[biome_name]
        n = b["creature_n"]
        rng = self.rng
        ring_slots = (
            (0.0, 5.0, 0), (1.05, 9.6, 1), (2.15, 6.6, 0),
            (3.25, 11.2, 1), (4.30, 7.6, 0), (5.30, 10.6, 1),
            (0.60, 13.4, 0), (2.75, 13.8, 1), (4.85, 13.2, 0),
        )
        for ang0, rr0, sp in ring_slots[:n]:
            ang = ang0 + float(rng.uniform(-0.15, 0.15))
            rr = min(crad * 0.72, rr0 + float(rng.uniform(-0.6, 0.6)))
            px = cx + math.cos(ang) * rr
            pz = cz + math.sin(ang) * rr
            h = sample_height(self, px, pz)
            if h < WATER_LEVEL + 0.35:
                continue
            sc = float(rng.uniform(0.95, 1.18))
            tint = (
                float(rng.uniform(0.90, 1.08)),
                float(rng.uniform(0.90, 1.08)),
                float(rng.uniform(0.90, 1.08)),
            )
            self._crits.append((px, h, pz, sp, sc, ang + math.pi * 0.5,
                                float(rng.uniform(0.0, math.tau)), tint, biome_name))
            self._crit_dirty = True

    def ensure_streamed(self, z_center: float):
        """Stream new terrain rows & flora ahead of z_center and recycle behind."""
        want_hi = int(math.floor((z_center + 245.0) / DZ))
        want_lo = want_hi - (GRID_NZ - 4)
        if want_hi <= self.row_hi:
            return
        # Cap catch-up if clock jumped hugely (re-anchor cleanly)
        if want_hi - self.row_hi > GRID_NZ - 4:
            self.row_lo = want_lo
            self.row_hi = want_lo
        r_start = self.row_hi
        self._ensure_zones(want_hi * DZ)
        for r in range(r_start, want_hi):
            self._generate_row(r)
        self.row_hi = want_hi
        self.row_lo = max(self.row_lo, self.row_hi - (GRID_NZ - 4))
        self._update_normals_for_rows(r_start, self.row_hi)

        # Recycle flora & creatures far behind camera -> constant O(1) memory forever!
        z_cut = z_center - 115.0
        if self._trees and len(self._trees) > 420:
            self._trees = [tr for tr in self._trees if tr[2] >= z_cut]
            self._tree_dirty = True
        if self._crits and len(self._crits) > 64:
            self._crits = [cr for cr in self._crits if cr[2] >= z_cut]
            self._crit_dirty = True

    def _pack_trees(self):
        if not self._tree_dirty:
            return self._tree_arrs
        self._tree_dirty = False
        if not self._trees:
            self._tree_arrs = None
            return None
        n = len(self._trees)
        tx = np.empty(n, np.float32)
        ty = np.empty(n, np.float32)
        tz = np.empty(n, np.float32)
        tt = np.empty(n, np.uint8)
        ts = np.empty(n, np.float32)
        tyw = np.empty(n, np.float32)
        tph = np.empty(n, np.float32)
        ttn = np.empty((n, 3), np.float32)
        tbi = np.empty(n, np.uint8)
        b_idx = {name: i for i, name in enumerate(BIOME_NAMES)}
        for i, row in enumerate(self._trees):
            tx[i], ty[i], tz[i], tt[i], ts[i], tyw[i], tph[i], ttn[i], bname = row
            tbi[i] = b_idx[bname]
        self._tree_arrs = (tx, ty, tz, tt, ts, np.cos(tyw).astype(np.float32), np.sin(tyw).astype(np.float32), tph, ttn, tbi)
        return self._tree_arrs

    def _pack_crits(self):
        if not self._crit_dirty:
            return self._crit_arrs
        self._crit_dirty = False
        if not self._crits:
            self._crit_arrs = None
            return None
        n = len(self._crits)
        cx = np.empty(n, np.float32)
        cy = np.empty(n, np.float32)
        cz = np.empty(n, np.float32)
        csp = np.empty(n, np.uint8)
        csc = np.empty(n, np.float32)
        cyw = np.empty(n, np.float32)
        cph = np.empty(n, np.float32)
        ctn = np.empty((n, 3), np.float32)
        cbi = np.empty(n, np.uint8)
        b_idx = {name: i for i, name in enumerate(BIOME_NAMES)}
        for i, row in enumerate(self._crits):
            cx[i], cy[i], cz[i], csp[i], csc[i], cyw[i], cph[i], ctn[i], bname = row
            cbi[i] = b_idx[bname]
        self._crit_arrs = (cx, cy, cz, csp, csc, cyw, cph, ctn, cbi)
        return self._crit_arrs


# Precomputed stacked biome flora palettes (6, 9, 3) float32 for O(1) vectorized tinting
_BIOME_FLORA_PALS = np.stack([BIOMES[n]["flora_pal"] for n in BIOME_NAMES], axis=0).astype(np.float32)


def build_world(seed: int = 42, variant: str = "exo_dawn") -> ExoplanetWorld:
    """Create a streaming procedural exoplanet world."""
    return ExoplanetWorld(seed=seed, variant=variant)


def sample_height(world: ExoplanetWorld, x, z):
    """Exact bilinear terrain elevation from the sliding ring buffer (fast scalar & array paths)."""
    if isinstance(x, (int, float, np.floating, np.integer)) and isinstance(z, (int, float, np.floating, np.integer)):
        r_min = world.row_lo + 1
        r_max = max(r_min, world.row_hi - 3)
        fz = float(z) * (1.0 / DZ) - 0.5
        if fz < r_min:
            fz = float(r_min)
        elif fz > r_max:
            fz = float(r_max)
        rz0 = int(math.floor(fz))
        uz = fz - rz0
        s0 = rz0 & 255
        s1 = (rz0 + 1) & 255
        xf = float(x)
        r_spine = world.row_spine
        fx0 = (xf - float(r_spine[s0]) + HALF_W) * (1.0 / DX) - 0.5
        if fx0 < 0.0:
            fx0 = 0.0
        elif fx0 > GRID_NX - 1.001:
            fx0 = GRID_NX - 1.001
        fx1 = (xf - float(r_spine[s1]) + HALF_W) * (1.0 / DX) - 0.5
        if fx1 < 0.0:
            fx1 = 0.0
        elif fx1 > GRID_NX - 1.001:
            fx1 = GRID_NX - 1.001
        ix0 = int(fx0)
        ix1 = int(fx1)
        ux0 = fx0 - ix0
        ux1 = fx1 - ix1
        hm = world.hmap
        h0 = float(hm[s0, ix0]) * (1.0 - ux0) + float(hm[s0, ix0 + 1]) * ux0
        h1 = float(hm[s1, ix1]) * (1.0 - ux1) + float(hm[s1, ix1 + 1]) * ux1
        return h0 * (1.0 - uz) + h1 * uz

    F32 = np.float32
    is_scalar = (np.ndim(x) == 0 and np.ndim(z) == 0)
    xa = x if (isinstance(x, np.ndarray) and x.dtype == F32) else np.asarray(x, dtype=F32)
    za = z if (isinstance(z, np.ndarray) and z.dtype == F32) else np.asarray(z, dtype=F32)
    r_min = world.row_lo + 1
    r_max = max(r_min, world.row_hi - 3)
    fz = np.clip(za * F32(1.0 / DZ) - F32(0.5), F32(r_min), F32(r_max))
    rz0 = np.floor(fz).astype(np.int32)
    uz = fz - rz0
    s0 = rz0 & 255
    s1 = (rz0 + 1) & 255

    r_spine = world.row_spine
    fx0 = np.clip((xa - r_spine[s0] + F32(HALF_W)) * F32(1.0 / DX) - F32(0.5), F32(0.0), F32(GRID_NX - 1.001))
    fx1 = np.clip((xa - r_spine[s1] + F32(HALF_W)) * F32(1.0 / DX) - F32(0.5), F32(0.0), F32(GRID_NX - 1.001))
    ix0 = fx0.astype(np.int32)
    ix1 = fx1.astype(np.int32)
    ux0 = fx0 - ix0
    ux1 = fx1 - ix1

    hm = world.hmap
    h0 = hm[s0, ix0] * (F32(1.0) - ux0) + hm[s0, ix0 + 1] * ux0
    h1 = hm[s1, ix1] * (F32(1.0) - ux1) + hm[s1, ix1 + 1] * ux1
    out = h0 * (F32(1.0) - uz) + h1 * uz
    return float(out) if is_scalar else out


def world_to_grid(world: ExoplanetWorld, wx: np.ndarray, wz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert world (wx, wz) arrays into ring-buffer (slot_z, col_x) int32 indices."""
    F32 = np.float32
    f0 = F32(0.0)
    r_min = world.row_lo + 1
    r_max = max(r_min, world.row_hi - 2)
    r_span = F32(r_max - r_min)
    rz = np.minimum(np.maximum(wz * F32(1.0 / DZ) - F32(r_min), f0), r_span).astype(np.int32) + np.int32(r_min)
    slot = rz & 255
    col = np.minimum(np.maximum((wx - world.row_spine[slot] + F32(HALF_W)) * F32(1.0 / DX), f0), F32(GRID_NX - 1)).astype(np.int32)
    return slot, col


# Precomputed non-linear march distances from 1.6 m to 212.0 m (48 steps)
_N_STEPS = 48
_T_STEPS = (1.6 + 210.4 * (np.linspace(0.0, 1.0, _N_STEPS, dtype=np.float32) ** 1.68)).astype(np.float32)
_MISS_K = np.int16(127)


def _sample_height_fast(hm: np.ndarray, r_spine: np.ndarray, r_min: int, r_span: float,
                        xa: np.ndarray, za: np.ndarray) -> np.ndarray:
    """Inlined bilinear heightfield lookup for float32 arrays (zero wrapper overhead)."""
    F32 = np.float32
    f0 = F32(0.0)
    fz_off = np.minimum(np.maximum(za * F32(1.0 / DZ) - F32(0.5 + r_min), f0), F32(r_span))
    rz_off = fz_off.astype(np.int32)
    uz = fz_off - rz_off.astype(F32)
    rz0 = rz_off + np.int32(r_min)
    s0 = rz0 & 255
    s1 = (rz0 + 1) & 255

    nx_lim = F32(GRID_NX - 1.001)
    hw_f = F32(HALF_W)
    inv_dx = F32(1.0 / DX)
    fx0 = np.minimum(np.maximum((xa - r_spine[s0] + hw_f) * inv_dx - F32(0.5), f0), nx_lim)
    fx1 = np.minimum(np.maximum((xa - r_spine[s1] + hw_f) * inv_dx - F32(0.5), f0), nx_lim)
    ix0 = fx0.astype(np.int32)
    ix1 = fx1.astype(np.int32)
    ux0 = fx0 - ix0.astype(F32)
    ux1 = fx1 - ix1.astype(F32)

    h00 = hm[s0, ix0]
    h10 = hm[s1, ix1]
    h0 = h00 + (hm[s0, ix0 + 1] - h00) * ux0
    h1 = h10 + (hm[s1, ix1 + 1] - h10) * ux1
    return h0 + (h1 - h0) * uz


def raymarch_terrain(world: ExoplanetWorld, cam_pos: np.ndarray,
                     rx: np.ndarray, ry: np.ndarray, rz: np.ndarray):
    """Blazing-fast 2x2 hierarchical active-compaction 3D heightfield raymarcher + water plane."""
    F32 = np.float32
    I32 = np.int32
    f0 = F32(0.0)
    H, W = rx.shape
    HW = H * W
    cx = F32(cam_pos[0])
    cy = F32(cam_pos[1])
    cz = F32(cam_pos[2])

    rfx = rx.ravel()
    rfy = ry.ravel()
    rfz = rz.ravel()

    max_ry = float((world.max_h + 1.5 - float(cy)) / 22.0 + 0.06)
    max_ry = min(0.48, max(0.03, max_ry)) if float(cy) <= world.max_h + 1.5 else 0.02
    max_ry_f = F32(max_ry)

    hm = world.hmap
    r_spine = world.row_spine
    r_min_i = world.row_lo + 1
    r_max_i = max(r_min_i, world.row_hi - 2)
    r_span_f = F32(r_max_i - r_min_i)
    r_min_f = F32(r_min_i)
    r_min_i32 = I32(r_min_i)
    inv_dx = F32(1.0 / DX)
    inv_dz = F32(1.0 / DZ)
    hw_f = F32(HALF_W)
    nx_max = F32(GRID_NX - 1)
    t_steps = _T_STEPS

    hit_idx_parts: list[np.ndarray] = []
    hit_lo_parts: list[np.ndarray] = []
    hit_hi_parts: list[np.ndarray] = []

    if H >= 8 and W >= 8:
        # ---- Stage 1: Coarse 2x2 subsampled batched raymarch (4 steps/iter -> 12 iters max!) ----
        rx_c = rx[0::2, 0::2]
        ry_c = ry[0::2, 0::2]
        rz_c = rz[0::2, 0::2]
        Hc, Wc = rx_c.shape
        c_act = np.flatnonzero(ry_c.ravel() < max_ry_f).astype(I32)
        k_coarse = np.full(Hc * Wc, _MISS_K, dtype=np.int16)

        if len(c_act):
            crx = rx_c.ravel()[c_act]
            cry = ry_c.ravel()[c_act]
            crz = rz_c.ravel()[c_act]
            for k0 in range(0, _N_STEPS, 4):
                if len(c_act) == 0:
                    break
                k1 = min(_N_STEPS, k0 + 4)
                tk = t_steps[k0:k1, None]
                wx = cx + crx[None, :] * tk
                wy = cy + cry[None, :] * tk
                wz = cz + crz[None, :] * tk
                rz_i = np.minimum(np.maximum(wz * inv_dz - r_min_f, f0), r_span_f).astype(I32) + r_min_i32
                sl_z = rz_i & 255
                ix_i = np.minimum(np.maximum((wx - r_spine[sl_z] + hw_f) * inv_dx, f0), nx_max).astype(I32)
                below = wy <= hm[sl_z, ix_i]
                any_h = below.any(axis=0)
                if any_h.any():
                    k_first = np.argmax(below[:, any_h], axis=0) + k0
                    k_coarse[c_act[any_h]] = k_first.astype(np.int16)
                    keep = ~any_h
                    if not keep.any():
                        break
                    c_act = c_act[keep]
                    crx = crx[keep]
                    cry = cry[keep]
                    crz = crz[keep]

        # ---- Stage 2: 3x3 min dilation of coarse hits -> tight safe fine bounds ----
        kc2 = k_coarse.reshape(Hc, Wc)
        pad_min = np.pad(kc2, 1, mode="edge")
        k_min3 = np.minimum(
            np.minimum(np.minimum(pad_min[:-2, :-2], pad_min[:-2, 1:-1]), np.minimum(pad_min[:-2, 2:], pad_min[1:-1, :-2])),
            np.minimum(np.minimum(pad_min[1:-1, 1:-1], pad_min[1:-1, 2:]), np.minimum(pad_min[2:, :-2], np.minimum(pad_min[2:, 1:-1], pad_min[2:, 2:]))),
        )
        k_start2 = np.empty((H, W), dtype=np.int16)
        ks_val = np.where(k_min3 < _MISS_K, np.maximum(k_min3 - np.int16(2), np.int16(0)), _MISS_K)
        h2, w2 = Hc * 2, Wc * 2
        if h2 <= H and w2 <= W:
            k_start2[0:h2:2, 0:w2:2] = ks_val
            k_start2[1:h2:2, 0:w2:2] = ks_val
            k_start2[0:h2:2, 1:w2:2] = ks_val
            k_start2[1:h2:2, 1:w2:2] = ks_val
            if H > h2:
                k_start2[h2:, :w2] = k_start2[h2 - 1 : h2, :w2]
            if W > w2:
                k_start2[:, w2:] = k_start2[:, w2 - 1 : w2]
        else:
            k_start2[0::2, 0::2] = ks_val
            if H > 1:
                k_start2[1::2, 0::2] = ks_val[: H // 2, :]
            if W > 1:
                k_start2[0::2, 1::2] = ks_val[:, : W // 2]
            if H > 1 and W > 1:
                k_start2[1::2, 1::2] = ks_val[: H // 2, : W // 2]

        ks_flat = k_start2.ravel()
        act = np.flatnonzero((ks_flat < _MISS_K) & (rfy < max_ry_f)).astype(I32)
        if len(act):
            k_cur = ks_flat[act].astype(I32)
            arx = rfx[act]
            ary = rfy[act]
            arz = rfz[act]
            # Fast single-step peel for the first 5 iterations (catches ~94% of all terrain hits!)
            for _ in range(5):
                if len(act) == 0:
                    break
                tk = t_steps[k_cur]
                wx = cx + arx * tk
                wy = cy + ary * tk
                wz = cz + arz * tk
                rz_i = np.minimum(np.maximum(wz * inv_dz - r_min_f, f0), r_span_f).astype(I32) + r_min_i32
                sl_z = rz_i & 255
                ix_i = np.minimum(np.maximum((wx - r_spine[sl_z] + hw_f) * inv_dx, f0), nx_max).astype(I32)
                hit = wy <= hm[sl_z, ix_i]
                if hit.any():
                    kh = k_cur[hit]
                    hit_idx_parts.append(act[hit])
                    hit_hi_parts.append(t_steps[kh])
                    hit_lo_parts.append(np.where(kh > 0, t_steps[np.maximum(kh - 1, 0)], F32(0.4)))
                    keep = ~hit
                    if not keep.any():
                        act = act[:0]
                        break
                    act = act[keep]
                    k_cur = k_cur[keep]
                    arx = arx[keep]
                    ary = ary[keep]
                    arz = arz[keep]
                k_cur += 1
                in_rng = k_cur < _N_STEPS
                if not in_rng.all():
                    if not in_rng.any():
                        act = act[:0]
                        break
                    act = act[in_rng]
                    k_cur = k_cur[in_rng]
                    arx = arx[in_rng]
                    ary = ary[in_rng]
                    arz = arz[in_rng]

            # Finish remaining silhouette/edge rays in batched 8-step blocks (eliminates 40 Python loop iters!)
            while len(act) > 0:
                rem_max = _N_STEPS - int(k_cur.min())
                if rem_max <= 0:
                    break
                blk = min(8, rem_max)
                ks_blk = np.minimum(k_cur[None, :] + np.arange(blk, dtype=I32)[:, None], I32(_N_STEPS - 1))
                tk = t_steps[ks_blk]
                wx = cx + arx[None, :] * tk
                wy = cy + ary[None, :] * tk
                wz = cz + arz[None, :] * tk
                rz_i = np.minimum(np.maximum(wz * inv_dz - r_min_f, f0), r_span_f).astype(I32) + r_min_i32
                sl_z = rz_i & 255
                ix_i = np.minimum(np.maximum((wx - r_spine[sl_z] + hw_f) * inv_dx, f0), nx_max).astype(I32)
                below = wy <= hm[sl_z, ix_i]
                any_h = below.any(axis=0)
                if any_h.any():
                    hi_loc = np.flatnonzero(any_h)
                    off_k = np.argmax(below[:, hi_loc], axis=0)
                    kh = np.minimum(k_cur[hi_loc] + off_k, I32(_N_STEPS - 1))
                    hit_idx_parts.append(act[hi_loc])
                    hit_hi_parts.append(t_steps[kh])
                    hit_lo_parts.append(np.where(kh > 0, t_steps[np.maximum(kh - 1, 0)], F32(0.4)))
                    keep = ~any_h
                    if not keep.any():
                        break
                    act = act[keep]
                    k_cur = k_cur[keep]
                    arx = arx[keep]
                    ary = ary[keep]
                    arz = arz[keep]
                k_cur += blk
                in_rng = k_cur < _N_STEPS
                if not in_rng.all():
                    if not in_rng.any():
                        break
                    act = act[in_rng]
                    k_cur = k_cur[in_rng]
                    arx = arx[in_rng]
                    ary = ary[in_rng]
                    arz = arz[in_rng]
    else:
        # Direct active-compaction fallback for tiny canvases (<8x8)
        act = np.flatnonzero(rfy < max_ry_f).astype(I32)
        if len(act):
            arx, ary, arz = rfx[act], rfy[act], rfz[act]
            t_prev = F32(0.4)
            for k in range(_N_STEPS):
                if len(act) == 0:
                    break
                tk = t_steps[k]
                wx = cx + arx * tk
                wy = cy + ary * tk
                wz = cz + arz * tk
                rz_i = np.minimum(np.maximum(wz * inv_dz - r_min_f, f0), r_span_f).astype(I32) + r_min_i32
                sl_z = rz_i & 255
                ix_i = np.minimum(np.maximum((wx - r_spine[sl_z] + hw_f) * inv_dx, f0), nx_max).astype(I32)
                hit = wy <= hm[sl_z, ix_i]
                if hit.any():
                    nh = int(hit.sum())
                    hit_idx_parts.append(act[hit])
                    hit_lo_parts.append(np.full(nh, t_prev, F32))
                    hit_hi_parts.append(np.full(nh, tk, F32))
                    keep = ~hit
                    if not keep.any():
                        break
                    act = act[keep]
                    arx = arx[keep]
                    ary = ary[keep]
                    arz = arz[keep]
                t_prev = tk

    # ---- Stage 3: Fast 2-step inlined bilinear bisection refinement ----
    r_max_bi = max(r_min_i, world.row_hi - 3)
    r_span_bi = float(r_max_bi - r_min_i)
    if hit_idx_parts:
        h_idx = np.concatenate(hit_idx_parts) if len(hit_idx_parts) > 1 else hit_idx_parts[0]
        t_lo = np.concatenate(hit_lo_parts) if len(hit_lo_parts) > 1 else hit_lo_parts[0]
        t_hi = np.concatenate(hit_hi_parts) if len(hit_hi_parts) > 1 else hit_hi_parts[0]
        hrx, hry, hrz = rfx[h_idx], rfy[h_idx], rfz[h_idx]
        for _ in range(2):
            tm = (t_lo + t_hi) * F32(0.5)
            mx = cx + hrx * tm
            my = cy + hry * tm
            mz = cz + hrz * tm
            mh = _sample_height_fast(hm, r_spine, r_min_i, r_span_bi, mx, mz)
            under = my <= mh
            t_hi = np.where(under, tm, t_hi)
            t_lo = np.where(under, t_lo, tm)
        t_ter = (t_lo + t_hi) * F32(0.5)
        twx = cx + hrx * t_ter
        twy = cy + hry * t_ter
        twz = cz + hrz * t_ter
    else:
        h_idx = np.zeros(0, dtype=I32)
        t_ter = twx = twy = twz = np.zeros(0, dtype=F32)

    # ---- Stage 4: Analytic water plane intersection at y = WATER_LEVEL + bed depth ----
    wl = F32(WATER_LEVEL)
    if float(cy) > WATER_LEVEL:
        w_cand = np.flatnonzero(rfy < F32(-1e-4)).astype(I32)
        tw_all = (wl - cy) / rfy[w_cand]
        ok_w = (tw_all > F32(0.8)) & (tw_all < F32(212.0))
        w_cand = w_cand[ok_w]
        tw_all = tw_all[ok_w]
    else:
        w_cand = np.zeros(0, dtype=I32)
        tw_all = np.zeros(0, dtype=F32)

    w_depth = np.zeros(0, dtype=F32)
    if len(w_cand):
        wwx = cx + rfx[w_cand] * tw_all
        wwz = cz + rfz[w_cand] * tw_all
        bed_h = _sample_height_fast(hm, r_spine, r_min_i, r_span_bi, wwx, wwz)
        in_water = bed_h < wl + F32(0.03)
        if in_water.any():
            w_cand = w_cand[in_water]
            tw_all = tw_all[in_water]
            wwx = wwx[in_water]
            wwz = wwz[in_water]
            w_depth = np.maximum(wl - bed_h[in_water], F32(0.0))
            if len(h_idx):
                if world._tbuf_cache is None or len(world._tbuf_cache) != HW:
                    world._tbuf_cache = np.empty(HW, dtype=F32)
                    world._wmask_cache = np.empty(HW, dtype=bool)
                tbuf = world._tbuf_cache
                tbuf.fill(F32(1e6))
                tbuf[h_idx] = t_ter
                vis_w = tw_all < tbuf[w_cand] + F32(0.25)
                w_cand = w_cand[vis_w]
                tw_all = tw_all[vis_w]
                wwx = wwx[vis_w]
                wwz = wwz[vis_w]
                w_depth = w_depth[vis_w]
                if len(w_cand):
                    wmask = world._wmask_cache
                    wmask.fill(False)
                    wmask[w_cand] = True
                    keep_t = ~wmask[h_idx]
                    h_idx = h_idx[keep_t]
                    t_ter = t_ter[keep_t]
                    twx = twx[keep_t]
                    twy = twy[keep_t]
                    twz = twz[keep_t]
        else:
            w_cand = np.zeros(0, dtype=I32)
            tw_all = wwx = wwz = w_depth = np.zeros(0, dtype=F32)
    else:
        wwx = wwz = np.zeros(0, dtype=F32)

    return dict(
        terrain_idx=h_idx,
        terrain_t=t_ter,
        terrain_wx=twx,
        terrain_wy=twy,
        terrain_wz=twz,
        water_idx=w_cand,
        water_t=tw_all,
        water_wx=wwx,
        water_wz=wwz,
        water_depth=w_depth,
    )


def _get_blended_pals(world: ExoplanetWorld, variant_pal: np.ndarray):
    key = id(variant_pal)
    if world._pals_cache_key != key:
        world._pals_cache_key = key
        world._pals_cache_flora = (_BIOME_FLORA_PALS * np.float32(0.72) + variant_pal[None, :, :] * np.float32(0.28)).astype(np.float32)
        world._pals_cache_crit = (_BIOME_FLORA_PALS * np.float32(0.75) + variant_pal[None, :, :] * np.float32(0.25)).astype(np.float32)
    return world._pals_cache_flora, world._pals_cache_crit


def gather_dancing_flora(world: ExoplanetWorld, cam_pos: np.ndarray, cam_fwd: np.ndarray,
                         variant_pal: np.ndarray, t: float, telem,
                         scan_excite: float = 0.0, max_dist: float = 112.0,
                         cam_right: np.ndarray | None = None, half_tan_x: float = 1.45):
    """Build world-space disc arrays for frustum-culled streamed dancing trees & plants."""
    F32 = np.float32
    packed = world._pack_trees()
    if packed is None:
        return None
    tx, ty, tz, tt, ts, tcy, tsy, tph, ttn, tbi = packed

    cx, cz = float(cam_pos[0]), float(cam_pos[2])
    fx, fz = float(cam_fwd[0]), float(cam_fwd[2])
    dx = tx - F32(cx)
    dz = tz - F32(cz)
    dist2 = dx * dx + dz * dz
    fwd_dot = dx * F32(fx) + dz * F32(fz)
    min_d = 11.0 if float(cam_pos[1]) < 10.5 else 7.5
    mask = (dist2 < F32(max_dist * max_dist)) & (dist2 > F32(min_d * min_d)) & (fwd_dot > F32(-5.0))
    if cam_right is not None:
        rx_c, rz_c = float(cam_right[0]), float(cam_right[2])
        right_dot = np.abs(dx * F32(rx_c) + dz * F32(rz_c))
        mask &= right_dot < np.maximum(fwd_dot, F32(4.0)) * F32(half_tan_x) + F32(10.0)
    vis = np.flatnonzero(mask)
    if not len(vis):
        return None

    beat_ang = float(telem.cycle) * math.tau * 2.0
    kick = float(telem.kick_env)
    snare = float(telem.snare_env)
    hat = float(telem.hat_env)
    pad = float(telem.pad_env)
    bass = float(telem.bass_env)
    energy = float(telem.energy)
    drop_boost = (1.35 if telem.is_drop else 1.0) * (1.0 + 0.30 * scan_excite)

    ox_v, oy_v, oz_v = tx[vis], ty[vis], tz[vis]
    ty_v, sc_v, cy_v, sy_v, ph_v, tn_v, bi_v = tt[vis], ts[vis], tcy[vis], tsy[vis], tph[vis], ttn[vis], tbi[vis]

    pals_eff, _ = _get_blended_pals(world, variant_pal)
    blossom_gain = F32(0.85 + 0.55 * pad + 0.35 * bass + (0.25 if telem.is_drop else 0.0))

    xs, ys, zs, rs, cs, ms = [], [], [], [], [], []
    for atype, arch in enumerate(world.archetypes):
        sel = np.flatnonzero(ty_v == atype)
        if not len(sel):
            continue
        k = len(arch.lx)
        n = len(sel)

        ph = ph_v[sel] + ox_v[sel] * F32(0.06) + oz_v[sel] * F32(0.05)
        groove = np.sin(F32(beat_ang) + ph) * F32((0.52 + 0.55 * energy) * drop_boost)
        groove2 = np.cos(F32(beat_ang * 0.5) + ph * F32(1.3)) * F32(0.32 + 0.30 * energy)
        kick_pulse = F32(kick * (0.26 if atype == 2 else 0.19) * drop_boost)
        shimmy = np.sin(F32(t * 28.0) + ph * F32(3.1)) * F32(0.28 * snare + 0.14 * hat)

        cy_i = cy_v[sel][:, None]
        sy_i = sy_v[sel][:, None]
        sc_i = sc_v[sel][:, None]

        lx, ly, lz = arch.lx[None, :], arch.ly[None, :], arch.lz[None, :]
        hf = arch.hfrac[None, :]
        hf2 = hf * hf
        cr = arch.crown[None, :]

        rx_l = (lx * cy_i + lz * sy_i) * sc_i
        rz_l = (lz * cy_i - lx * sy_i) * sc_i
        flare = F32(1.0) + kick_pulse * F32(0.55) * cr
        wx = ox_v[sel][:, None] + rx_l * flare + (groove[:, None] * hf2 + shimmy[:, None] * cr) * sc_i
        wz = oz_v[sel][:, None] + rz_l * flare + (groove2[:, None] * hf2) * sc_i
        wy = oy_v[sel][:, None] + ly * sc_i * (F32(1.0) + kick_pulse * hf)
        rad = (arch.rad[None, :] * sc_i * (F32(1.0) + kick_pulse * F32(0.35) * cr)).ravel()

        base_col = pals_eff[bi_v[sel]][:, arch.role, :]
        col = base_col * tn_v[sel][:, None, :]
        gl = arch.glow[None, :, None]
        if (arch.glow > 0.01).any():
            col = col * (F32(1.0) + gl * (blossom_gain - F32(1.0)))
        np.clip(col, F32(0.0), F32(1.35), out=col)
        col = col.reshape(-1, 3)
        mat = np.broadcast_to(arch.mat[None, :], (n, k)).ravel()

        xs.append(wx.ravel())
        ys.append(wy.ravel())
        zs.append(wz.ravel())
        rs.append(rad)
        cs.append(col)
        ms.append(mat)

    if not xs:
        return None
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(zs),
        np.concatenate(rs),
        np.concatenate(cs),
        np.concatenate(ms),
    )


# Precomputed local creature disc templates for fully vectorized creature rendering!
# Columns: (lx, ly, lz, rad, role, col_gain, mat, anim_tag)
# anim_tag: 0=body, 1=leg+, 2=leg-, 3=neck_half, 4=head, 5=antler_L, 6=antler_R, 7=tail, 8=ear_L, 9=ear_R
_STRIDER_TPL = np.array([
    # 4 lower legs + 4 upper legs
    [-0.36, 0.42,  0.48, 0.23, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 1],
    [-0.36, 0.92,  0.43, 0.25, ROLE_CREATURE_BODY,   0.85, MAT_CHAR, 0],
    [ 0.36, 0.42,  0.48, 0.23, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 2],
    [ 0.36, 0.92,  0.43, 0.25, ROLE_CREATURE_BODY,   0.85, MAT_CHAR, 0],
    [-0.36, 0.42, -0.48, 0.23, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 2],
    [-0.36, 0.92, -0.43, 0.25, ROLE_CREATURE_BODY,   0.85, MAT_CHAR, 0],
    [ 0.36, 0.42, -0.48, 0.23, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 1],
    [ 0.36, 0.92, -0.43, 0.25, ROLE_CREATURE_BODY,   0.85, MAT_CHAR, 0],
    # Torso & luminous spine crest
    [ 0.00, 1.38, -0.45, 0.56, ROLE_CREATURE_BODY,   1.00, MAT_CHAR, 0],
    [ 0.00, 1.45,  0.05, 0.60, ROLE_CREATURE_BODY,   1.06, MAT_CHAR, 0],
    [ 0.00, 1.42,  0.52, 0.54, ROLE_CREATURE_BODY,   1.00, MAT_CHAR, 0],
    [ 0.00, 1.72,  0.00, 0.32, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 0],
    # Neck, head, snout
    [ 0.00, 1.92,  0.72, 0.36, ROLE_CREATURE_BODY,   1.04, MAT_CHAR, 3],
    [ 0.00, 2.35,  0.92, 0.42, ROLE_CREATURE_BODY,   1.12, MAT_CHAR, 4],
    [ 0.00, 2.38,  1.24, 0.22, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 4],
    # Glowing twin antlers
    [-0.34, 2.75,  0.86, 0.24, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 5],
    [-0.58, 3.12,  0.78, 0.26, ROLE_CREATURE_ACCENT, 1.15, MAT_GLOW, 5],
    [ 0.34, 2.75,  0.86, 0.24, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 6],
    [ 0.58, 3.12,  0.78, 0.26, ROLE_CREATURE_ACCENT, 1.15, MAT_GLOW, 6],
    # Wagging biolum tail
    [ 0.00, 1.62, -0.96, 0.30, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 7],
], dtype=np.float32)

_HOPPER_TPL = np.array([
    [-0.28, 0.24,  0.14, 0.22, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 0],
    [ 0.28, 0.24,  0.14, 0.22, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 0],
    [ 0.00, 0.72,  0.00, 0.66, ROLE_CREATURE_BODY,   1.08, MAT_CHAR, 0],
    [ 0.00, 1.08,  0.05, 0.56, ROLE_CREATURE_BODY,   1.15, MAT_CHAR, 0],
    [-0.22, 1.08,  0.52, 0.16, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 0],
    [ 0.22, 1.08,  0.52, 0.16, ROLE_CREATURE_DARK,   1.00, MAT_CHAR, 0],
    [ 0.00, 1.32,  0.44, 0.22, ROLE_CREATURE_ACCENT, 1.15, MAT_GLOW, 0],
    [-0.46, 1.48,  0.00, 0.28, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 8],
    [-0.72, 1.76, -0.08, 0.25, ROLE_CREATURE_ACCENT, 1.10, MAT_GLOW, 8],
    [ 0.46, 1.48,  0.00, 0.28, ROLE_CREATURE_ACCENT, 1.00, MAT_GLOW, 9],
    [ 0.72, 1.76, -0.08, 0.25, ROLE_CREATURE_ACCENT, 1.10, MAT_GLOW, 9],
], dtype=np.float32)


def gather_dancing_creatures(world: ExoplanetWorld, cam_pos: np.ndarray, cam_fwd: np.ndarray,
                             ark_pos: np.ndarray, variant_pal: np.ndarray, t: float, telem,
                             scan_excite: float = 0.0, max_dist: float = 100.0,
                             cam_right: np.ndarray | None = None, half_tan_x: float = 1.45):
    """Build fully vectorized articulated 3D disc clouds for streamed dancing ground creatures."""
    F32 = np.float32
    packed = world._pack_crits()
    if packed is None:
        return None
    ccx, ccy, ccz, csp, csc, _cyw, cph, ctn, cbi = packed

    cx, cz = float(cam_pos[0]), float(cam_pos[2])
    fx, fz = float(cam_fwd[0]), float(cam_fwd[2])
    dx = ccx - F32(cx)
    dz = ccz - F32(cz)
    dist2 = dx * dx + dz * dz
    fwd_dot = dx * F32(fx) + dz * F32(fz)
    mask = (dist2 < F32(max_dist * max_dist)) & (fwd_dot > F32(-5.0))
    if cam_right is not None:
        rx_c, rz_c = float(cam_right[0]), float(cam_right[2])
        mask &= np.abs(dx * F32(rx_c) + dz * F32(rz_c)) < np.maximum(fwd_dot, F32(4.0)) * F32(half_tan_x) + F32(8.0)
    vis = np.flatnonzero(mask)
    if not len(vis):
        return None

    kick = float(telem.kick_env)
    snare = float(telem.snare_env)
    pad = float(telem.pad_env)
    energy = float(telem.energy)
    beat_ph = float(telem.beat_phase)
    cyc = float(telem.cycle)
    drop_m = (1.45 if telem.is_drop else 1.0) * (1.0 + 0.40 * scan_excite)

    _, pals_eff = _get_blended_pals(world, variant_pal)
    ax, az = F32(ark_pos[0]), F32(ark_pos[2])
    glow_pulse = F32(0.82 + 0.34 * pad + 0.28 * kick)

    xs, ys, zs, rs, cs, ms = [], [], [], [], [], []
    sp_v = csp[vis]

    for sp_id, tpl in ((0, _STRIDER_TPL), (1, _HOPPER_TPL)):
        sel_loc = np.flatnonzero(sp_v == sp_id)
        if not len(sel_loc):
            continue
        ii = vis[sel_loc]
        n = len(ii)
        k = len(tpl)

        wx0 = ccx[ii]
        wy0 = ccy[ii]
        wz0 = ccz[ii]
        sc = csc[ii] * F32(1.18)
        ph = cph[ii]
        tint = ctn[ii]
        bi = cbi[ii]

        # Extra excited bounce when the Ark hovers right overhead!
        ark_d2 = (wx0 - ax) ** 2 + (wz0 - az) ** 2
        ark_ex = F32(1.0) + F32(0.45) * np.exp(-ark_d2 * F32(1.0 / 320.0))

        to_ark = np.arctan2(ax - wx0, az - wz0)
        sway_yaw = to_ark + F32(0.42) * np.sin(F32(cyc * math.tau) + ph)
        cyw = np.cos(sway_yaw)[:, None]
        syw = np.sin(sway_yaw)[:, None]

        beat_hop = np.abs(np.sin(F32(cyc * math.tau * 2.0) + ph))
        hop_h = (F32(0.38) * beat_hop + F32(1.05 * kick * drop_m + 0.38 * snare) * ark_ex) * sc
        groove_x = F32(0.35) * np.sin(F32(cyc * math.tau * 2.0) + ph) * sc
        squash_y = F32(1.0) + F32(0.28 * kick * drop_m) * ark_ex - F32(0.12 * math.cos(beat_ph * math.tau))
        squash_xz = F32(1.0) / np.sqrt(np.maximum(squash_y, F32(0.65)))

        # Grounded drop shadow discs
        pals_i = pals_eff[bi]  # (n, 9, 3)
        xs.append(wx0 + groove_x)
        ys.append(wy0 + F32(0.14))
        zs.append(wz0)
        rs.append(F32(0.72) * sc * np.maximum(F32(0.55), F32(1.0) - F32(0.16) * hop_h))
        cs.append(pals_i[:, ROLE_CREATURE_DARK, :] * F32(0.45))
        ms.append(np.full(n, MAT_TERRAIN, dtype=np.uint8))

        # Local template coordinates broadcast to (n, k)
        lx = np.broadcast_to(tpl[None, :, 0], (n, k)).copy()
        ly = np.broadcast_to(tpl[None, :, 1], (n, k)).copy()
        lz = np.broadcast_to(tpl[None, :, 2], (n, k)).copy()
        tags = tpl[:, 7].astype(np.int32)

        if sp_id == 0:
            leg_kick = F32(0.32 * (0.4 + energy)) * np.sin(F32(cyc * math.tau * 4.0) + ph)
            neck_sway = F32(0.22) * np.sin(F32(cyc * math.tau * 2.0 + 0.6) + ph)
            ant_wave = F32(0.20) * np.cos(F32(cyc * math.tau * 4.0) + ph)
            tail_w = F32(0.28) * np.sin(F32(t * 11.0) + ph)
            m1 = tags == 1
            m2 = tags == 2
            ly[:, m1] += np.maximum(F32(0.0), leg_kick * F32(0.6))[:, None]
            lz[:, m1] += leg_kick[:, None]
            ly[:, m2] += np.maximum(F32(0.0), -leg_kick * F32(0.6))[:, None]
            lz[:, m2] -= leg_kick[:, None]
            lx[:, tags == 3] += (neck_sway * F32(0.5))[:, None]
            lx[:, tags == 4] += neck_sway[:, None]
            lx[:, tags == 5] += (neck_sway - ant_wave * F32(0.45))[:, None]
            lx[:, tags == 6] += (neck_sway + ant_wave * F32(0.45))[:, None]
            lx[:, tags == 7] += tail_w[:, None]
        else:
            ear_flap = F32(0.26) * np.sin(F32(cyc * math.tau * 4.0) + ph) + F32(0.30 * kick)
            lx[:, tags == 8] -= (ear_flap * F32(0.55))[:, None]
            ly[:, tags == 8] += (ear_flap * F32(0.22))[:, None]
            lx[:, tags == 9] += (ear_flap * F32(0.55))[:, None]
            ly[:, tags == 9] += (ear_flap * F32(0.22))[:, None]

        sc_xz = (sc * squash_xz)[:, None]
        sc_y = (sc * squash_y)[:, None]
        rx_l = (lx * cyw + lz * syw) * sc_xz
        rz_l = (lz * cyw - lx * syw) * sc_xz

        wx = (wx0 + groove_x)[:, None] + rx_l
        wy = (wy0 + hop_h)[:, None] + ly * sc_y
        wz = wz0[:, None] + rz_l
        rad = (tpl[None, :, 3] * sc[:, None]).ravel()

        roles = tpl[:, 4].astype(np.int32)
        gains = tpl[None, :, 5]
        mats = tpl[:, 6].astype(np.uint8)
        is_gl = (mats == MAT_GLOW)[None, :]
        col_g = np.where(is_gl, gains * glow_pulse, gains)[:, :, None]
        col = pals_i[:, roles, :] * col_g * tint[:, None, :]
        np.clip(col, F32(0.0), F32(1.4), out=col)

        xs.append(wx.ravel())
        ys.append(wy.ravel())
        zs.append(wz.ravel())
        rs.append(rad)
        cs.append(col.reshape(-1, 3))
        ms.append(np.broadcast_to(mats[None, :], (n, k)).ravel())

    if not xs:
        return None
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(zs),
        np.concatenate(rs),
        np.concatenate(cs),
        np.concatenate(ms),
    )


# Precomputed glider orbital parameters (14 graceful sky manta-gliders!)
_GLIDER_I = np.arange(14, dtype=np.float32)
_GLIDER_PH = (_GLIDER_I * np.float32(2.39996) + np.float32(0.4)).astype(np.float32)
_GLIDER_ORBIT_R = (np.float32(16.0) + np.float32(13.0) * ((_GLIDER_I % 5) / np.float32(4.0))).astype(np.float32)
_GLIDER_OMEGA = (np.float32(0.34) + np.float32(0.04) * (_GLIDER_I % 3)).astype(np.float32)
_GLIDER_FLAP_F = (np.float32(4.8) + np.float32(0.5) * (_GLIDER_I % 4)).astype(np.float32)


def gather_sky_gliders(ark_pos: np.ndarray, t: float, telem,
                       body_col=(0.86, 0.94, 1.00), tip_col=(0.40, 0.98, 1.00)):
    """Vectorized 3D discs for 14 graceful alien sky manta-gliders with glowing ribbon tails."""
    F32 = np.float32
    ax, ay, az = F32(ark_pos[0]), F32(ark_pos[1]), F32(ark_pos[2])
    bc = np.asarray(body_col, dtype=F32)
    tc = np.asarray(tip_col, dtype=F32) * F32(0.95 + 0.45 * float(telem.lead_env) + 0.30 * float(telem.pad_env))

    ft = F32(t)
    ang = ft * _GLIDER_OMEGA + _GLIDER_PH
    ca = np.cos(ang)
    sa = np.sin(ang)
    bx = ax + ca * _GLIDER_ORBIT_R + F32(4.5) * np.sin(ft * F32(0.5) + _GLIDER_PH)
    bz = az + sa * (_GLIDER_ORBIT_R * F32(1.25)) + F32(4.0)
    by = ay - F32(3.0) + F32(6.5) * np.sin(ft * F32(0.42) + _GLIDER_PH * F32(1.3)) + F32(1.8) * np.cos(ang * F32(2.0))

    tx_d, tz_d = -sa, ca
    rx_d, rz_d = tz_d, -tx_d
    flap = np.sin(ft * _GLIDER_FLAP_F + _GLIDER_PH * F32(2.1))
    wing_dy = F32(0.62) * flap

    # 8 discs per glider: head/body, inner tail, outer luminous tail tip, left/right mid-wings, left/right wingtips, dorsal crest
    # Stack (14, 7) vectorized
    px = np.stack((
        bx,
        bx - tx_d * F32(0.75),
        bx - tx_d * F32(1.55),
        bx - rx_d * F32(0.72) - tx_d * F32(0.18),
        bx + rx_d * F32(0.72) - tx_d * F32(0.18),
        bx - rx_d * F32(1.48) - tx_d * F32(0.55),
        bx + rx_d * F32(1.48) - tx_d * F32(0.55),
    ), axis=1).ravel()
    py = np.stack((
        by,
        by - F32(0.08) - wing_dy * F32(0.12),
        by - F32(0.16) - wing_dy * F32(0.25),
        by + wing_dy * F32(0.45),
        by + wing_dy * F32(0.45),
        by + wing_dy * F32(1.08),
        by + wing_dy * F32(1.08),
    ), axis=1).ravel()
    pz = np.stack((
        bz,
        bz - tz_d * F32(0.75),
        bz - tz_d * F32(1.55),
        bz - rz_d * F32(0.72) - tz_d * F32(0.18),
        bz + rz_d * F32(0.72) - tz_d * F32(0.18),
        bz - rz_d * F32(1.48) - tz_d * F32(0.55),
        bz + rz_d * F32(1.48) - tz_d * F32(0.55),
    ), axis=1).ravel()

    r_tpl = np.array([0.48, 0.34, 0.24, 0.40, 0.40, 0.32, 0.32], dtype=F32)
    c_tpl = np.clip(np.stack((
        bc,
        tc * F32(0.85),
        tc * F32(0.55),
        bc * F32(0.92),
        bc * F32(0.92),
        tc,
        tc,
    ), axis=0), F32(0.0), F32(1.4))
    m_tpl = np.array([MAT_CHAR, MAT_GLOW, MAT_GLOW, MAT_CHAR, MAT_CHAR, MAT_GLOW, MAT_GLOW], dtype=np.uint8)

    n = 14
    rs = np.tile(r_tpl, n)
    cs = np.tile(c_tpl, (n, 1))
    ms = np.tile(m_tpl, n)
    return px, py, pz, rs, cs, ms
