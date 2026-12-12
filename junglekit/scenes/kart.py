# SPDX-License-Identifier: AGPL-3.0-or-later
"""Starlight Grand Prix — First-Person Mario Kart 64-inspired 3D race with Gemma, Neon & Claude.

Wave 2 endless forward-streaming procedural Grand Prix:
  - True seeded forward-streaming track generator (`StreamingTrack`) with generous fast
    straightaways (~48% of track), balanced LEFT and RIGHT sweeping curves, banked bends,
    S-chicanes, rolling hill crests with exact Z-buffer occlusion, and evolving landmarks!
  - Active slipstreaming, drafting ribbons, boost-pad drag duels, and wheel-to-wheel
    side-by-side overtaking across `#1ST`..`#4TH` against Gemma-chan, Neon-chan & Claude!
  - First-person player cockpit with painted cherry-red kart nose, spinning-tread turning
    front wheels, live RPM/turbo dash gauge, rotating steering wheel & racing-gloved hands,
    and 3 nostalgic track variants:
      1. Starlight Rainbow Road
      2. Sunset Koopa Coast
      3. Royal Meadow Circuit
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .base import Scene
from ._characters import CLAUDE, GEMMA, NEON, draw_claude_3d, draw_gemma_3d, draw_neon_3d
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    draw_ellipsoid_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .kart_world import (
    StreamingTrack,
    build_boost_pad_mesh,
    build_castle_mesh,
    build_constellations,
    build_gantry_mesh,
    build_item_box_mesh,
    build_kart_template,
    build_rock_arch_mesh,
    build_track_mesh,
    build_trunk_segment_mesh,
)


# ---------------------------------------------------------------------------
# Fast vectorized cockpit SDFs & batched 3D line rasterizer
# ---------------------------------------------------------------------------
def _aa(dist: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(F32(0.5) - dist / F32(max(scale, 1e-4)), F32(0.0), F32(1.0))


def _sd_box(x: np.ndarray, y: np.ndarray, cx: float, cy: float, hx: float, hy: float, r: float = 0.0) -> np.ndarray:
    qx = np.abs(x - F32(cx)) - F32(max(hx - r, 1e-4))
    qy = np.abs(y - F32(cy)) - F32(max(hy - r, 1e-4))
    return np.hypot(np.maximum(qx, F32(0.0)), np.maximum(qy, F32(0.0))) + np.minimum(np.maximum(qx, qy), F32(0.0)) - F32(r)


def _sd_capsule(x: np.ndarray, y: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float) -> np.ndarray:
    dx = F32(bx - ax)
    dy = F32(by - ay)
    denom = max(float(dx * dx + dy * dy), 1e-6)
    u = np.clip(((x - F32(ax)) * dx + (y - F32(ay)) * dy) / F32(denom), F32(0.0), F32(1.0))
    return np.hypot(x - (F32(ax) + u * dx), y - (F32(ay) + u * dy)) - F32(r)


def _draw_lines_fast(
    fb: FrameBuffer3D,
    cam: Camera3D,
    p0: np.ndarray,
    p1: np.ndarray,
    colors: np.ndarray,
    *,
    mat_id: int = MAT_GLOW,
    additive: bool = True,
    depth_test: bool = True,
    thick: bool = False,
    halo: float = 0.0,
) -> None:
    """Fully vectorized batched 3D line rasterizer (eliminates Python per-segment loops)."""
    a = np.asarray(p0, F32)
    b = np.asarray(p1, F32)
    if a.ndim == 1:
        a = a.reshape(1, 3)
        b = b.reshape(1, 3)
    N = len(a)
    if N == 0:
        return
    c_arr = np.asarray(colors, F32)
    if c_arr.ndim == 1:
        c_arr = np.broadcast_to(c_arr.reshape(1, 3), (N, 3))

    ax, ay, az = cam.world_to_cam(a)
    bx, by, bz = cam.world_to_cam(b)
    nr = F32(cam.near)

    vis = (az > nr) | (bz > nr)
    if not vis.any():
        return
    if not vis.all():
        iv = np.flatnonzero(vis)
        ax, ay, az = ax[iv], ay[iv], az[iv]
        bx, by, bz = bx[iv], by[iv], bz[iv]
        c_arr = c_arr[iv]

    # Vectorized near-plane clip
    ca = az < nr
    if ca.any():
        t = (nr - az[ca]) / np.maximum(bz[ca] - az[ca], F32(1e-6))
        ax = ax.copy()
        ay = ay.copy()
        az = az.copy()
        ax[ca] = ax[ca] + t * (bx[ca] - ax[ca])
        ay[ca] = ay[ca] + t * (by[ca] - ay[ca])
        az[ca] = nr
    cb = bz < nr
    if cb.any():
        t = (nr - bz[cb]) / np.maximum(az[cb] - bz[cb], F32(1e-6))
        bx = bx.copy()
        by = by.copy()
        bz = bz.copy()
        bx[cb] = bx[cb] + t * (ax[cb] - bx[cb])
        by[cb] = by[cb] + t * (ay[cb] - by[cb])
        bz[cb] = nr

    W, H = fb.W, fb.H
    f, cx, cy = cam.f, cam.cx, cam.cy
    iza = F32(1.0) / az
    izb = F32(1.0) / bz
    sxa = cx + f * ax * iza
    sya = cy - f * ay * iza
    sxb = cx + f * bx * izb
    syb = cy - f * by * izb

    # 2D Liang-Barsky screen clip + exact DDA step count (continuous lines, zero beaded double-adds)
    pad = F32(2.0 if (thick or halo > 0.0) else 1.0)
    dx0 = sxb - sxa
    dy0 = syb - sya
    n_seg = len(sxa)
    t_lo = np.zeros(n_seg, F32)
    t_hi = np.ones(n_seg, F32)
    in_scr = np.ones(n_seg, bool)
    lo_x, hi_x = -pad, F32(W) + pad
    lo_y, hi_y = -pad, F32(H) + pad
    nzx = np.abs(dx0) > F32(1e-6)
    if nzx.any():
        idx = np.flatnonzero(nzx)
        inv = F32(1.0) / dx0[idx]
        tx0 = (lo_x - sxa[idx]) * inv
        tx1 = (hi_x - sxa[idx]) * inv
        t_lo[idx] = np.maximum(t_lo[idx], np.minimum(tx0, tx1))
        t_hi[idx] = np.minimum(t_hi[idx], np.maximum(tx0, tx1))
    zx = ~nzx
    if zx.any():
        in_scr[zx] &= (sxa[zx] >= lo_x) & (sxa[zx] <= hi_x)
    nzy = np.abs(dy0) > F32(1e-6)
    if nzy.any():
        idy = np.flatnonzero(nzy)
        inv = F32(1.0) / dy0[idy]
        ty0 = (lo_y - sya[idy]) * inv
        ty1 = (hi_y - sya[idy]) * inv
        t_lo[idy] = np.maximum(t_lo[idy], np.minimum(ty0, ty1))
        t_hi[idy] = np.minimum(t_hi[idy], np.maximum(ty0, ty1))
    zy = ~nzy
    if zy.any():
        in_scr[zy] &= (sya[zy] >= lo_y) & (sya[zy] <= hi_y)
    in_scr &= t_lo <= t_hi
    if not in_scr.any():
        return
    if not in_scr.all():
        ii = np.flatnonzero(in_scr)
        sxa, sya, iza = sxa[ii], sya[ii], iza[ii]
        dx0, dy0, izb = dx0[ii], dy0[ii], izb[ii]
        t_lo, t_hi = t_lo[ii], t_hi[ii]
        c_arr = c_arr[ii]

    diz = izb - iza
    sxb = sxa + dx0 * t_hi
    syb = sya + dy0 * t_hi
    izb = iza + diz * t_hi
    sxa = sxa + dx0 * t_lo
    sya = sya + dy0 * t_lo
    iza = iza + diz * t_lo

    xa_f = np.floor(sxa)
    xb_f = np.floor(sxb)
    ya_f = np.floor(sya)
    yb_f = np.floor(syb)
    dx = xb_f - xa_f
    dy = yb_f - ya_f
    steps = np.minimum(np.maximum(np.abs(dx), np.abs(dy)).astype(I32) + 1, 512)
    tot = int(steps.sum())
    if tot <= 0:
        return

    ns = len(steps)
    sid = np.repeat(np.arange(ns, dtype=I32), steps)
    offs = np.arange(tot, dtype=I32) - np.repeat(np.cumsum(steps, dtype=I32) - steps, steps)
    u = offs.astype(F32) / np.maximum((steps[sid] - 1).astype(F32), F32(1.0))

    px = (xa_f[sid] + F32(0.5)) + dx[sid] * u
    py = (ya_f[sid] + F32(0.5)) + dy[sid] * u
    ix = np.floor(px).astype(I32)
    iy = np.floor(py).astype(I32)
    inb = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    if not inb.any():
        return
    if not inb.all():
        ib = np.flatnonzero(inb)
        ix, iy, sid, u = ix[ib], iy[ib], sid[ib], u[ib]

    iz = (F32(1.0) - u) * iza[sid] + u * izb[sid]
    z = F32(1.0) / np.maximum(iz, F32(1e-6))

    rgb_flat = fb.rgb.reshape(-1, 3)
    zflat = fb.zbuf.reshape(-1)
    mat_flat = fb.matbuf.reshape(-1)
    lin = iy * W + ix

    if depth_test:
        front = z < zflat[lin] + F32(0.18)
        if not front.any():
            return
        if not front.all():
            fi = np.flatnonzero(front)
            lin, z, sid = lin[fi], z[fi], sid[fi]
            ix, iy = ix[fi], iy[fi]

    cols = c_arr[sid]
    if additive:
        np.add.at(rgb_flat, lin, cols)
        if halo > 0.0 or thick:
            is_h = np.abs(dx[sid]) >= np.abs(dy[sid])
            h_col = cols * F32(halo if halo > 0.0 else 0.42)
            for sgn in (-1, 1):
                nx = np.where(is_h, ix, ix + sgn)
                ny = np.where(is_h, iy + sgn, iy)
                ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
                if ok.any():
                    oi = np.flatnonzero(ok)
                    nlin = ny[oi] * W + nx[oi]
                    if depth_test:
                        fk = z[oi] < zflat[nlin] + F32(0.25)
                        if not fk.any():
                            continue
                        fi2 = np.flatnonzero(fk)
                        oi = oi[fi2]
                        nlin = nlin[fi2]
                    np.add.at(rgb_flat, nlin, h_col[oi])
        bright = cols.max(axis=-1) > F32(0.22)
        if bright.any():
            mat_flat[lin[bright]] = U8(mat_id)
    else:
        rgb_flat[lin] = cols
        zflat[lin] = z
        mat_flat[lin] = U8(mat_id)


def _fast_norm_vec3(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    n = math.sqrt(x * x + y * y + z * z)
    if n > 1e-7:
        inv = 1.0 / n
        return np.array([x * inv, y * inv, z * inv], F32)
    return np.zeros(3, F32)


def _fast_cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(a[1]) * float(b[2]) - float(a[2]) * float(b[1]),
            float(a[2]) * float(b[0]) - float(a[0]) * float(b[2]),
            float(a[0]) * float(b[1]) - float(a[1]) * float(b[0]),
        ],
        F32,
    )


# ---------------------------------------------------------------------------
# Precomputed module-level static templates & color constants (ZERO loop hex_rgb!)
# ---------------------------------------------------------------------------
_KART_TEMPLATES = {
    "gemma": build_kart_template("gemma"),
    "neon": build_kart_template("neon"),
    "claude": build_kart_template("claude"),
}
_CONSTELLATIONS = build_constellations()
_CONSTELLATION_CENTERS = [normalize3(dstars.mean(axis=0)) for _, _, dstars, _ in _CONSTELLATIONS]

# Pre-generated starry cosmos directions for Rainbow Road (240 crisp stars on unit sphere)
_STAR_RNG = np.random.default_rng(6464)
_STAR_DIRS = normalize3(_STAR_RNG.normal(0.0, 1.0, (240, 3)).astype(F32))
_STAR_PHASE = _STAR_RNG.uniform(0.0, math.tau, 240).astype(F32)
_STAR_SIZE = _STAR_RNG.uniform(0.55, 1.35, 240).astype(F32)
_STAR_PAL = np.array(
    [
        hex_rgb("#ffffff"),
        hex_rgb("#c4ebff"),
        hex_rgb("#ffebb8"),
        hex_rgb("#ffc8f4"),
        hex_rgb("#9ee8ff"),
    ],
    F32,
)
_STAR_COLS = _STAR_PAL[_STAR_RNG.integers(0, 5, 240)]

# Precomputed Saturn ring unit circle & colors
_RING_ANG = np.linspace(0.0, math.tau, 44, endpoint=False, dtype=F32)
_RING_COS = np.cos(_RING_ANG)[:, None]
_RING_SIN = np.sin(_RING_ANG)[:, None]
_RING_SPECS = (
    (F32(20.5), hex_rgb("#ffe086")),
    (F32(24.6), hex_rgb("#78ecff")),
    (F32(29.8), hex_rgb("#e088ff")),
)
_RING_COLS_ALL = np.concatenate(
    [np.broadcast_to(rc.reshape(1, 3), (len(_RING_ANG), 3)) for _, rc in _RING_SPECS],
    axis=0,
)

# Precomputed sky, foliage, landmark & cockpit colors
_C_NEB_A = hex_rgb("#542098")
_C_NEB_B = hex_rgb("#12588c")
_C_NEB_C = hex_rgb("#9c2678")
_C_SATURN_HALO = hex_rgb("#5c38c8") * F32(0.42)
_C_SATURN_BASE = hex_rgb("#6e84ec")
_C_SATURN_BAND1 = hex_rgb("#c4b2ff")
_C_SATURN_BAND2 = hex_rgb("#f0c888")
_C_SATURN_BAND3 = hex_rgb("#3e448c")
_C_SATURN_LGT = hex_rgb("#ffeed0")
_C_SATURN_SKY = hex_rgb("#322870")
_C_SATURN_GND = hex_rgb("#1c1444")
_C_SATURN_RIM = hex_rgb("#7ceeff")
_C_METEOR = hex_rgb("#e8f8ff")

_C_SUN_HALO = hex_rgb("#ffb85c")
_C_SUN_DISC = hex_rgb("#fff6d4")
_C_SEA_FAR = hex_rgb("#26bcc8")
_C_SEA_NEAR = hex_rgb("#0d7c9e")
_C_SEA_FOAM = hex_rgb("#a6f6ff")
_C_SEA_SHIM = hex_rgb("#ffda84")
_C_ISLAND_FAR = hex_rgb("#5c3052")
_C_ISLAND_NEAR = hex_rgb("#783e54")
_C_KOOPA_CLOUD = hex_rgb("#ffc89e")
_C_GULL = hex_rgb("#522444")

# Precomputed 11-ray starburst angles matching Claude's official silhouette for fast mid/far LOD
_CL_RNG = np.random.default_rng(5)
_CL_ANG = (np.arange(11) / 11.0 * math.tau + _CL_RNG.uniform(-0.12, 0.12, 11) + 0.35).astype(F32)
_CL_LEN = _CL_RNG.uniform(0.82, 1.02, 11).astype(F32)
_CL_COS = np.cos(_CL_ANG)
_CL_SIN = np.sin(_CL_ANG)
_CL_ZTILT = np.array([((-1) ** i) * 0.24 for i in range(11)], F32)
_CL_RAY_COLS = np.broadcast_to(CLAUDE["color"].reshape(1, 3), (11, 3))
_CL_CORE_EM = CLAUDE["core"] * F32(1.08)

_C_ROYAL_CLOUD_TOP = hex_rgb("#ffffff")
_C_ROYAL_CLOUD_BOT = hex_rgb("#c8dcfa")
_C_ROYAL_SUN_GLOW = hex_rgb("#fff8d6")
_C_HILL_FAR = hex_rgb("#56ba74")
_C_HILL_NEAR = hex_rgb("#2ea244")

_C_SIGN_YEL = hex_rgb("#f5cd32")
_C_SIGN_RED = hex_rgb("#ea303a")
_C_SIGN_CYN = hex_rgb("#36e4ff")
_C_SIGN_MAG = hex_rgb("#f242be")
_C_SIGN_POST = hex_rgb("#cfd6e2")
_C_Q_GLOW = hex_rgb("#fff6a8") * F32(0.92)
_C_STAR_GOLD = hex_rgb("#ffda58")
_C_STAR_CYAN = hex_rgb("#4eeeff")

_C_TRUNK_PALM = hex_rgb("#905e3a")
_C_TRUNK_ROYAL = hex_rgb("#6d4832")
_C_COCONUT = hex_rgb("#54301c")
_C_PALM_TOP = hex_rgb("#52cf50")
_C_PALM_MID = hex_rgb("#34b24c")
_C_PALM_LOW = hex_rgb("#24883e")
_C_PALM_SUN = hex_rgb("#ffbc60")
_C_SAKURA_HI = hex_rgb("#ffcce2")
_C_SAKURA_MID = hex_rgb("#ff9ec4")
_C_SAKURA_LO = hex_rgb("#d96e98")
_C_LEAF_HI = hex_rgb("#68de60")
_C_LEAF_MID = hex_rgb("#3cb84c")
_C_LEAF_LO = hex_rgb("#247e36")
_C_PETAL_A = hex_rgb("#ffcce2")
_C_PETAL_B = hex_rgb("#fff0f6")

_C_SHADOW = hex_rgb("#060710")
_C_ZERO = np.zeros(3, F32)
_C_ONE = np.ones(3, F32)
_C_DRAFT_RIB = hex_rgb("#9af4ff")
_C_SPARK_HOT = hex_rgb("#ff9224")
_C_SPARK_BLU = hex_rgb("#28ccff")
_C_SPARK_CL_HOT = hex_rgb("#ffc04c")
_C_SPARK_CL_LO = hex_rgb("#f2763a")
_C_FLAME_CL_A = hex_rgb("#ffac3c")
_C_FLAME_CL_B = hex_rgb("#f26828")
_C_FLAME_GM_A = hex_rgb("#38dcff")
_C_FLAME_GM_B = hex_rgb("#ff9a2a")

_C_STREAK_CYN = hex_rgb("#74f4ff")
_C_STREAK_GLD = hex_rgb("#ffe288")
_C_EDGE_CYN = hex_rgb("#42e4ff")
_C_EDGE_ORG = hex_rgb("#ff9836")
_C_SURGE_RIM = hex_rgb("#6cf4ff") * F32(0.65) + hex_rgb("#ffe066") * F32(0.35)
_C_FENDER_LO = hex_rgb("#161922")
_C_FENDER_HI = hex_rgb("#3c445a")
_C_TREAD_DARK = hex_rgb("#0c0e14")
_C_HOOD_LO = hex_rgb("#861420")
_C_HOOD_HI = hex_rgb("#e62a38")
_C_HOOD_STRIPE = hex_rgb("#f2f6fc")
_C_HOOD_GOLD = hex_rgb("#f8cc3c")
_C_HOOD_SPEC = hex_rgb("#ffccd4")
_C_DASH_BG = hex_rgb("#101420")
_C_DASH_OFF = hex_rgb("#262d40")
_C_LED_CYN = hex_rgb("#4ef0ff")
_C_LED_YEL = hex_rgb("#ffd840")
_C_LED_PNK = hex_rgb("#ff4e82")
_C_LED_GRN = hex_rgb("#3cf288")
_C_SPOKE = hex_rgb("#b8c4da")
_C_RIM_OUT = hex_rgb("#0c0f18")
_C_GRIP_LO = hex_rgb("#1a202e")
_C_GRIP_HI = hex_rgb("#46526e")
_C_TDC_GOLD = hex_rgb("#ffe24c")
_C_TDC_RED = hex_rgb("#f43042")
_C_HUB_RING = hex_rgb("#dce6f4")
_C_HUB_RED = hex_rgb("#d82436")
_C_HUB_CORE = hex_rgb("#ffe45c")
_C_GLOVE_HI = hex_rgb("#f6f4ee")
_C_GLOVE_LO = hex_rgb("#beb8b0")
_C_CUFF_RED = hex_rgb("#e0283a")
_C_SLEEVE_DK = hex_rgb("#1e2436")
_C_HAND_OUT = hex_rgb("#141824")

# Precomputed palm frond droop geometry (6 radial directions x 4 stepped spheres curving outward & DOWN!)
_PALM_FROND_STEPS = (
    (0.65, 0.42, 0.56, _C_PALM_TOP * F32(0.86) + _C_PALM_SUN * F32(0.14)),
    (1.38, 0.36, 0.48, _C_PALM_MID * F32(0.84) + _C_PALM_SUN * F32(0.16)),
    (2.05, -0.02, 0.40, _C_PALM_MID * F32(0.88) + _C_PALM_SUN * F32(0.12)),
    (2.58, -0.58, 0.30, _C_PALM_LOW * F32(0.90) + _C_PALM_SUN * F32(0.10)),
)
# Precomputed speed streak ray angles (12 peripheral radial streaks)
_STREAK_SPEC = tuple(
    (
        -1.0 if (k % 2 == 0) else 1.0,
        math.cos((0.10 + 0.14 * ((k // 2) % 6)) * (1.0 if (k % 4 < 2) else -1.0)),
        math.sin((0.10 + 0.14 * ((k // 2) % 6)) * (1.0 if (k % 4 < 2) else -1.0)),
        3.8 + 0.45 * (k % 3),
        k * 0.27,
    )
    for k in range(12)
)

# Precomputed Royal Raceway tree canopy puff offsets (upper sunlit puffs + deeper lower puffs)
_TREE_PUFFS_SAKURA = (
    (0.0, 1.38, 0.0, 1.24, _C_SAKURA_HI),
    (-0.88, 0.58, 0.36, 1.06, _C_SAKURA_MID),
    (0.90, 0.62, -0.34, 1.08, _C_SAKURA_HI * F32(0.55) + _C_SAKURA_MID * F32(0.45)),
    (0.24, 0.32, 0.84, 0.96, _C_SAKURA_LO),
    (-0.28, 0.40, -0.82, 0.98, _C_SAKURA_LO * F32(0.5) + _C_SAKURA_MID * F32(0.5)),
)
_TREE_PUFFS_EMERALD = (
    (0.0, 1.38, 0.0, 1.24, _C_LEAF_HI),
    (-0.88, 0.58, 0.36, 1.06, _C_LEAF_MID),
    (0.90, 0.62, -0.34, 1.08, _C_LEAF_HI * F32(0.50) + _C_LEAF_MID * F32(0.50)),
    (0.24, 0.32, 0.84, 0.96, _C_LEAF_LO),
    (-0.28, 0.40, -0.82, 0.98, _C_LEAF_LO * F32(0.5) + _C_LEAF_MID * F32(0.5)),
)


def _saturn_surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
    """Banded gas-giant cloud stripes & warm equatorial belt for Rainbow Road's ringed planet."""
    b1 = F32(0.5) + F32(0.5) * np.sin(ly * F32(11.0) + lx * F32(1.4))
    b2 = np.exp(-np.square((ly + F32(0.14)) * F32(5.2)))
    pole = np.clip((np.abs(ly) - F32(0.55)) * F32(2.2), F32(0.0), F32(1.0))
    out = _C_SATURN_BASE[None, :] * (F32(1.0) - b1[:, None] * F32(0.55)) + _C_SATURN_BAND1[None, :] * (b1[:, None] * F32(0.55))
    out = out * (F32(1.0) - b2[:, None] * F32(0.52)) + _C_SATURN_BAND2[None, :] * (b2[:, None] * F32(0.52))
    out = out * (F32(1.0) - pole[:, None] * F32(0.55)) + _C_SATURN_BAND3[None, :] * (pole[:, None] * F32(0.55))
    return out, None


@dataclass
class _RacerState:
    name: str
    s: float
    lat: float
    lat_vel: float
    speed: float
    lean: float
    drift_dir: float
    boost_t: float
    overtake_t: float
    draft_charge: float
    pref_lat: float
    pace_phase: float
    pace_freq: float
    pass_side: float


# Track-specific atmosphere & lighting presets
_TRACK_THEMES = {
    "rainbow_road": {
        "sky_top": hex_rgb("#030414"),
        "sky_mid": hex_rgb("#0b0828"),
        "sky_hor": hex_rgb("#221252"),
        "sky_low": hex_rgb("#060418"),
        "fog": hex_rgb("#10082c"),
        "fog_dist": 165.0,
        "light_dir": normalize3(v3(0.32, 0.78, -0.54)),
        "light_col": hex_rgb("#e8e0ff"),
        "amb_sky": hex_rgb("#483e82"),
        "amb_gnd": hex_rgb("#241b46"),
        "rim_base": hex_rgb("#68dcff"),
        "bloom_th": 0.84,
        "bloom_str": 0.24,
        "hud_accent": (0.45, 0.92, 1.0),
    },
    "koopa_coast": {
        "sky_top": hex_rgb("#22184c"),
        "sky_mid": hex_rgb("#ab4a70"),
        "sky_hor": hex_rgb("#ffa258"),
        "sky_low": hex_rgb("#0e7d9e"),
        "fog": hex_rgb("#df936c"),
        "fog_dist": 165.0,
        "light_dir": normalize3(v3(0.60, 0.56, -0.55)),
        "light_col": hex_rgb("#ffdfb6"),
        "amb_sky": hex_rgb("#734f64"),
        "amb_gnd": hex_rgb("#354248"),
        "rim_base": hex_rgb("#ffae66"),
        "bloom_th": 0.84,
        "bloom_str": 0.22,
        "hud_accent": (1.0, 0.82, 0.36),
    },
    "royal_raceway": {
        "sky_top": hex_rgb("#1e6ce0"),
        "sky_mid": hex_rgb("#58b0ff"),
        "sky_hor": hex_rgb("#c8eeff"),
        "sky_low": hex_rgb("#349646"),
        "fog": hex_rgb("#9bd6f5"),
        "fog_dist": 175.0,
        "light_dir": normalize3(v3(0.38, 0.78, -0.49)),
        "light_col": hex_rgb("#fff6e4"),
        "amb_sky": hex_rgb("#5a8ec4"),
        "amb_gnd": hex_rgb("#2e5834"),
        "rim_base": hex_rgb("#b0e4ff"),
        "bloom_th": 0.86,
        "bloom_str": 0.18,
        "hud_accent": (1.0, 0.88, 0.32),
    },
}


class KartScene(Scene):
    key = "kart"
    title = "Starlight Grand Prix"
    subtitle = "first-person kart race with Gemma, Neon & Claude"
    default_genre = "breakcore"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.28
    gamma = 0.92
    floor = 0.06
    edges = False
    variants = ("rainbow_road", "koopa_coast", "royal_raceway")
    variant_labels = ("Starlight Rainbow Road", "Sunset Koopa Coast", "Royal Meadow Circuit")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tracks: dict[str, StreamingTrack] = {}
        self._fb: FrameBuffer3D | None = None
        self._cam: Camera3D | None = None
        self._held = None
        self._cockpit_grid: tuple[int, int, int, np.ndarray, np.ndarray] | None = None
        self._edge_glow_cache: tuple[int, int, int, np.ndarray] | None = None

        # Player kart physics & active drafting / passing state
        self._player_s: float = 0.0
        self._player_lat: float = 0.0
        self._player_lat_v: float = 0.0
        self._player_speed: float = 31.0
        self._steer_angle: float = 0.0
        self._cam_roll: float = 0.0
        self._boost_t: float = 0.0
        self._overtake_t: float = 0.0
        self._draft_charge: float = 0.0
        self._draft_target_name: str | None = None
        self._pass_lane_bias: float = 0.0
        self._kick_jolt: float = 0.0
        self._snare_spark: float = 0.0
        self._fov_warp: float = 0.0
        self._place: int = 3
        self._lap: int = 1
        self._item_idx: int = 0
        self._item_flash: float = 0.0
        self._last_drop: bool = False

        self._racers: list[_RacerState] = []
        self._reset_race()

    def _get_track(self) -> StreamingTrack:
        vname = self.variants[self.variant % len(self.variants)]
        tr = self._tracks.get(vname)
        if tr is None:
            tr_seed = int(self.rng.integers(0, 1_000_000_000))
            tr = StreamingTrack(vname, seed=tr_seed)
            self._tracks[vname] = tr
        return tr

    def _reset_race(self) -> None:
        self._player_s = 8.0
        self._player_lat = 0.4
        self._player_lat_v = 0.0
        self._player_speed = 31.0
        self._steer_angle = 0.0
        self._cam_roll = 0.0
        self._boost_t = 0.0
        self._overtake_t = 0.0
        self._draft_charge = 0.0
        self._draft_target_name = None
        self._pass_lane_bias = 0.0
        self._kick_jolt = 0.0
        self._snare_spark = 0.0
        self._fov_warp = 0.0
        self._racers = [
            _RacerState("gemma", s=18.5, lat=-2.35, lat_vel=0.0, speed=31.0, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=-2.35,
                        pace_phase=0.4, pace_freq=0.31, pass_side=-1.0),
            _RacerState("claude", s=14.8, lat=1.55, lat_vel=0.0, speed=30.6, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=2.25,
                        pace_phase=2.5, pace_freq=0.27, pass_side=1.0),
            _RacerState("neon", s=24.0, lat=0.10, lat_vel=0.0, speed=31.2, lean=0.0, drift_dir=0.0,
                        boost_t=0.0, overtake_t=0.0, draft_charge=0.0, pref_lat=-0.10,
                        pace_phase=4.6, pace_freq=0.35, pass_side=1.0),
        ]
        self._place = 4
        self._lap = 1

    # -- lifecycle ---------------------------------------------------------
    def on_enter(self) -> None:
        self._held = None

    def on_variant(self) -> None:
        self._held = None
        tr = self._get_track()
        tr.ensure_ahead(self._player_s, horizon=220.0)

    def resize(self, w: int, h: int) -> None:
        self._held = None
        self._cockpit_grid = None
        self._edge_glow_cache = None

    def on_exit(self) -> None:
        self._held = None
        self._cockpit_grid = None
        self._edge_glow_cache = None
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._cam = None
        self._tracks.clear()

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 36 or self.h < 16:
            return None
        cx0 = int(self.w * 0.28)
        cy0 = int(self.h * 0.45)
        return (cx0, cy0, max(16, int(self.w * 0.44)), max(6, int(self.h * 0.50)))

    # -- race physics, active slipstreaming & wheel-to-wheel passing -------
    def update(self, dt: float, telem=None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt

        track = self._get_track()
        track.ensure_ahead(self._player_s, horizon=225.0)

        kick_env = float(np.clip(getattr(telem, "kick_env", 0.25), 0.0, 1.2)) if telem else 0.25
        snare_env = float(np.clip(getattr(telem, "snare_env", 0.20), 0.0, 1.2)) if telem else 0.20
        sub_env = float(np.clip(getattr(telem, "sub_env", 0.30), 0.0, 1.2)) if telem else 0.30
        energy = float(np.clip(getattr(telem, "energy", 0.50), 0.0, 1.2)) if telem else 0.50
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem else False

        self._kick_jolt = max(self._kick_jolt * math.exp(-dt * 15.0), kick_env)
        self._snare_spark = max(self._snare_spark * math.exp(-dt * 9.0), snare_env)
        self._boost_t = max(0.0, self._boost_t - dt)
        self._overtake_t = max(0.0, self._overtake_t - dt)
        self._item_flash = max(0.0, self._item_flash - dt * 1.4)

        if is_drop and not self._last_drop and self.t > 2.5:
            self._overtake_t = max(self._overtake_t, 1.45)
        self._last_drop = is_drop

        for ps, plat, pw, plen in track.boost_pads:
            if abs(ps - self._player_s) < plen * 0.55 and abs(self._player_lat - plat) < pw * 1.05:
                self._boost_t = max(self._boost_t, 1.35)
        for is_s, _ in track.item_rows:
            if abs(is_s - self._player_s) < 1.45:
                if self._item_flash <= 0.1:
                    self._item_idx = (self._item_idx + 1) % 4
                    self._item_flash = 1.0

        _, _, _, _, curv_now, bank_now = track.sample(self._player_s)
        _, _, _, _, curv_ahead, _ = track.sample(self._player_s + 15.0)
        on_straight = abs(curv_now) < 0.004 and abs(curv_ahead) < 0.005

        lead_rival = None
        best_dz = 15.5
        for r in self._racers:
            dz = r.s - self._player_s
            if 2.4 < dz < best_dz:
                best_dz = dz
                lead_rival = r

        self._draft_target_name = None
        if lead_rival is not None and self._overtake_t <= 0.0:
            dlat = abs(lead_rival.lat - self._player_lat)
            if dlat < 2.25 and best_dz < 14.0:
                self._draft_target_name = lead_rival.name
                charge_rate = 0.85 if on_straight else 0.52
                self._draft_charge = min(1.0, self._draft_charge + dt * charge_rate)
                if self._draft_charge >= 0.85:
                    self._overtake_t = 2.15
                    self._draft_charge = 0.0
                    if lead_rival.lat >= 0.2:
                        self._pass_lane_bias = max(-3.1, lead_rival.lat - 2.85)
                    else:
                        self._pass_lane_bias = min(3.1, lead_rival.lat + 2.85)
            else:
                self._draft_charge = max(0.0, self._draft_charge - dt * 0.45)
        else:
            self._draft_charge = max(0.0, self._draft_charge - dt * 0.55)

        base_cruise = 26.5 if is_breakdown else (30.0 + 5.0 * energy + 2.2 * sub_env)
        surge_v = 0.0
        if self._boost_t > 0.0:
            surge_v += 6.2
        if self._overtake_t > 0.0:
            surge_v += 5.8
        if self._draft_target_name is not None:
            surge_v += 2.4 * self._draft_charge
        if is_drop:
            surge_v += 1.6
        ahead_now = sum(1 for r in self._racers if r.s > self._player_s + 0.2)
        if ahead_now == 0:
            surge_v = min(surge_v, 1.5) - 3.6

        target_spd = min(46.0, base_cruise + surge_v)
        self._player_speed += (target_spd - self._player_speed) * min(1.0, dt * 4.8)
        self._player_s += self._player_speed * dt
        self._lap = (int(self._player_s / track.lap_length) % 3) + 1

        fov_target = (
            0.16 * energy
            + 0.20 * sub_env
            + (0.22 if is_drop else 0.0)
            + (0.48 if self._boost_t > 0.0 else 0.0)
            + (0.34 if self._overtake_t > 0.0 else 0.0)
        )
        self._fov_warp += (fov_target - self._fov_warp) * min(1.0, dt * 7.0)

        if self._overtake_t > 0.0:
            want_lat = self._pass_lane_bias
        elif lead_rival is not None and on_straight and self._draft_charge < 0.85 and best_dz < 14.0:
            want_lat = lead_rival.lat * 0.85
        elif not on_straight:
            want_lat = max(-2.6, min(2.6, curv_ahead * 115.0))
        else:
            want_lat = 0.75 * math.sin(self.t * 0.55)
            for ps, plat, _, _ in track.boost_pads:
                if 4.0 < ps - self._player_s < 32.0:
                    want_lat = plat
                    break

        for r in self._racers:
            dz_r = r.s - self._player_s
            if -3.6 < dz_r < 4.4 and abs(r.lat - want_lat) < 2.45:
                push = 1.0 if (self._player_lat >= r.lat) else -1.0
                if abs(r.lat + push * 2.65) > 3.4:
                    push = -push
                want_lat = max(-3.3, min(3.3, r.lat + push * 2.65))

        lat_acc = (want_lat - self._player_lat) * 14.5 - self._player_lat_v * 6.2
        self._player_lat_v += lat_acc * dt
        self._player_lat = max(-3.4, min(3.4, self._player_lat + self._player_lat_v * dt))

        steer_target = max(-0.76, min(0.76, curv_ahead * 30.0 + self._player_lat_v * 0.13))
        self._steer_angle += (steer_target - self._steer_angle) * min(1.0, dt * 7.8)

        roll_target = max(-0.17, min(0.17, bank_now * 0.68 - self._steer_angle * 0.09))
        self._cam_roll += (roll_target - self._cam_roll) * min(1.0, dt * 6.8)

        for idx, r in enumerate(self._racers):
            r.boost_t = max(0.0, r.boost_t - dt)
            r.overtake_t = max(0.0, r.overtake_t - dt)

            for ps, plat, pw, plen in track.boost_pads:
                if abs(ps - r.s) < plen * 0.55 and abs(r.lat - plat) < pw * 1.05:
                    r.boost_t = max(r.boost_t, 1.15)

            dz_p = r.s - self._player_s
            _, _, _, _, r_curv, _ = track.sample(r.s + 10.0)

            rhythm = math.sin(self.t * r.pace_freq + r.pace_phase) + 0.45 * math.cos(self.t * (r.pace_freq * 1.73) + r.pace_phase)
            desired_spd = base_cruise + 3.4 * rhythm

            if r.boost_t > 0.0:
                desired_spd += 7.5
            if abs(r_curv) > 0.012:
                r.draft_charge = min(1.0, r.draft_charge + dt * 0.45)
            elif r.draft_charge > 0.65:
                r.overtake_t = max(r.overtake_t, 1.35)
                r.draft_charge = 0.0
            if r.overtake_t > 0.0:
                desired_spd += 4.5

            if dz_p < -1.8:
                desired_spd += min(15.0, (-dz_p - 1.5) * 2.6 + 6.0)
                if dz_p < -5.5:
                    desired_spd += 6.5
            elif dz_p > 15.0:
                desired_spd -= min(10.0, (dz_p - 15.0) * 1.35)
            if ahead_now == 0 and dz_p > -6.0:
                desired_spd += 6.0

            r.speed += (desired_spd - r.speed) * min(1.0, dt * 4.5)
            r.speed = max(20.0, min(52.0, r.speed))
            r.s += r.speed * dt

            r_want_lat = r.pref_lat * 0.72 + 1.35 * math.sin(self.t * (0.48 + 0.11 * idx) + r.pace_phase) + r_curv * 58.0

            dz_now = r.s - self._player_s
            if -4.8 < dz_now < 5.2:
                if abs(r_want_lat - self._player_lat) < 2.65:
                    side = r.pass_side
                    cand = self._player_lat + side * 2.85
                    if abs(cand) > 3.65:
                        side = -side
                        cand = self._player_lat + side * 2.85
                    r_want_lat = max(-3.65, min(3.65, cand))

            for j, other in enumerate(self._racers):
                if j == idx:
                    continue
                if abs(r.s - other.s) < 5.2:
                    dlat = r_want_lat - other.lat
                    if abs(dlat) < 2.65:
                        r_want_lat += (2.75 - abs(dlat)) * (1.0 if dlat >= 0.0 else -1.0)

            r_want_lat = max(-3.7, min(3.7, r_want_lat))
            la = (r_want_lat - r.lat) * 11.5 - r.lat_vel * 5.2
            r.lat_vel += la * dt
            r.lat = max(-3.75, min(3.75, r.lat + r.lat_vel * dt))

            lean_t = max(-0.26, min(0.26, -r_curv * 14.0 - r.lat_vel * 0.08))
            r.lean += (lean_t - r.lean) * min(1.0, dt * 8.0)
            r.drift_dir = max(-1.0, min(1.0, r_curv * 48.0 + r.lat_vel * 0.22))

        ahead_count = sum(1 for r in self._racers if r.s > self._player_s + 0.25)
        self._place = 1 + ahead_count

    # -- rendering pipeline ------------------------------------------------
    def _ensure_buffers(self, W: int, H: int) -> tuple[FrameBuffer3D, Camera3D]:
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        else:
            self._fb.resize(H, W)
        if self._cam is None:
            self._cam = Camera3D(W=W, H=H, fov_deg=56.0, near=0.25)
        return self._fb, self._cam

    def _render_frame_3d(self, W: int, H: int, telem) -> FrameBuffer3D:
        fb, cam = self._ensure_buffers(W, H)
        track = self._get_track()
        track.ensure_ahead(self._player_s, horizon=225.0)
        vname = track.variant
        theme = _TRACK_THEMES[vname]

        kick_env = float(np.clip(getattr(telem, "kick_env", 0.25), 0.0, 1.2)) if telem else 0.25
        snare_env = float(np.clip(getattr(telem, "snare_env", 0.20), 0.0, 1.2)) if telem else 0.20
        energy = float(np.clip(getattr(telem, "energy", 0.50), 0.0, 1.2)) if telem else 0.50
        beat_phase = float(getattr(telem, "beat_phase", 0.0)) if telem else 0.0
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False
        fft_bands = getattr(telem, "fft_bands", None) if telem else None
        if fft_bands is None or len(fft_bands) == 0:
            fft_bands = np.full(16, 0.35, F32)

        origin = track.sample_pos64(self._player_s)

        # 1. Sweeping Driver's-Seat First-Person Camera
        p_pos, _, p_right, p_up, _, _ = track.sample(self._player_s, origin)
        jounce = 0.040 * self._kick_jolt + 0.015 * math.sin(self.t * 28.0) * (1.0 if (self._boost_t > 0.0 or self._overtake_t > 0.0) else 0.25)
        cam_pos = p_pos + p_right * F32(self._player_lat) + p_up * F32(1.90 + jounce)

        a_pos, _, a_right, a_up, _, _ = track.sample(self._player_s + 24.0, origin)
        cam_target = a_pos + a_right * F32(self._player_lat * 0.45) + a_up * F32(1.42)
        fov = 56.0 + 11.5 * self._fov_warp
        cam.update(pos=cam_pos, target=cam_target, up=(0.0, 1.0, 0.0), fov_deg=fov, roll=self._cam_roll, W=W, H=H)

        # 2. Sky Backdrop, Banded Ringed Saturn/Constellations, Sunset Ocean & Seagulls, or Bluebird Meadow
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))
        self._draw_sky(fb, cam, vname, theme, energy, kick_env)

        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]

        # 3. Endless Procedural Track Ribbon, Curbs & Evolving Flanking Terrain/Beach/Ocean
        r_verts, r_tris, r_cols, r_mats, r_em = build_track_mesh(
            track, self._player_s, origin, self.t, fft_bands, energy, kick_env
        )
        rasterize_triangles(
            fb, cam, r_verts, r_tris, r_cols,
            mat_ids=r_mats, emissive=r_em,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            fog_col=fog_col, fog_dist=fog_dist,
            cull_back=(vname != "rainbow_road"),
            spec_strength=0.12,
        )

        # 4. Streamed Landmarks & Props (Castles, Rock Arches, Gantries, Boost Pads, `?` Boxes, Trees)
        self._draw_landmarks_and_props(fb, cam, track, origin, theme, beat_phase, energy, kick_env)

        # 5. All 3 AI Companions in Crisp 3D Karts + Slipstream Ribbons + Drift Sparks & Flames
        self._draw_companion_karts(fb, cam, track, origin, theme, energy, kick_env, snare_env, is_drop)

        # 6. First-Person Cockpit (Painted Kart Nose, Spinning Wheels, Live Gauge, Steering Wheel & Hands)
        self._draw_cockpit_and_speed_fx(fb, vname, theme, energy, kick_env, is_drop)

        # 7. Crisp Bloom, Filmic Tonemapping & Vignette
        rgb = add_bloom(fb.rgb, threshold=theme["bloom_th"], strength=theme["bloom_str"], radius=2)
        rgb = tonemap_soft(rgb, exposure=1.02)
        rgb = apply_vignette(rgb, strength=0.16)
        fb.rgb[:] = rgb
        return fb

    # ----------------------------------------------------------------------
    # Sky, Banded Ringed Saturn, Constellations, Sunset Ocean & Meadow Vista
    # ----------------------------------------------------------------------
    def _draw_sky(self, fb: FrameBuffer3D, cam: Camera3D, vname: str, theme: dict, energy: float, kick_env: float) -> None:
        rx, ry, rz = cam.ray_dirs()
        H, W = fb.H, fb.W
        sky = fb.rgb

        # Fast piecewise sky gradient directly into fb.rgb (avoids allocating 3 full-frame temporaries!)
        up_m = ry >= F32(0.0)
        up_t = np.clip(ry * F32(1.85), F32(0.0), F32(1.0))
        lo_t = np.clip(-ry * F32(3.5), F32(0.0), F32(1.0))

        hor = theme["sky_hor"]
        mid = theme["sky_mid"]
        top = theme["sky_top"]
        low = theme["sky_low"]

        d_hm = mid - hor
        d_mt = top - mid
        d_hl = low - hor

        # Blend lower sky first, then upper bands
        sky[:] = hor + d_hl * lo_t[..., None]
        if up_m.any():
            ry_u = up_t[up_m]
            hi = ry_u >= F32(0.5)
            out_u = np.empty((len(ry_u), 3), F32)
            lo_u = ~hi
            if lo_u.any():
                out_u[lo_u] = hor + d_hm * (ry_u[lo_u] * F32(2.0))[:, None]
            if hi.any():
                out_u[hi] = mid + d_mt * ((ry_u[hi] - F32(0.5)) * F32(2.0))[:, None]
            sky[up_m] = out_u

        if vname == "rainbow_road":
            # Compute cosmic nebula & aurora ribbon only in visible sky region (ry > -0.18)
            vis_sky = ry > F32(-0.18)
            if vis_sky.any():
                rxs, rys, rzs = rx[vis_sky], ry[vis_sky], rz[vis_sky]
                az = np.arctan2(rxs, rzs)
                d1 = (rys - F32(0.16) * np.sin(az * F32(2.0) + F32(0.8))) * F32(4.2)
                d2 = (rys + F32(0.16) * np.cos(az * F32(3.0) - F32(0.5))) * F32(4.8)
                neb1 = F32(1.0) / (F32(1.0) + d1 * d1)
                neb2 = F32(1.0) / (F32(1.0) + d2 * d2)
                aur_y = F32(0.24) + F32(0.09) * np.sin(az * F32(2.5) + F32(self.t * 0.22))
                da = (rys - aur_y) * F32(8.5)
                aur = (F32(1.0) / (F32(1.0) + da * da)) * (F32(0.55) + F32(0.45) * np.sin(az * F32(6.0) - F32(self.t * 0.65)))
                sky[vis_sky] += (
                    _C_NEB_A * (neb1 * F32(0.25 + 0.13 * energy))[:, None]
                    + _C_NEB_B * (neb2 * F32(0.21 + 0.11 * energy))[:, None]
                    + _C_NEB_C * (aur * F32(0.16 + 0.12 * energy))[:, None]
                )

            # Giant glowing Banded Gas-Giant Ringed Saturn Planet + Stars + Constellations (batched splats!)
            stamper = fb.get_stamper()
            planet_dir = _fast_norm_vec3(cam.fwd * F32(0.84) + cam.right * F32(0.36) + np.array([0.0, 0.30, 0.0], F32))
            planet_pos = cam.pos + planet_dir * F32(185.0)
            p_sx, p_sy, p_d, p_ok = cam.project(planet_pos)

            # Collect all background depth_test=False additive splats (stars, constellations, Saturn halo & back rings)
            bg_sx, bg_sy, bg_sd, bg_sr, bg_sc = [], [], [], [], []

            star_pts = cam.pos[None, :] + _STAR_DIRS * F32(240.0)
            sx, sy, sd, ok = cam.project(star_pts)
            if ok.any():
                idx = np.flatnonzero(ok)
                tw = (0.55 + 0.45 * np.sin(self.t * 3.2 + _STAR_PHASE[idx])).astype(F32)
                bg_sx.append(sx[idx])
                bg_sy.append(sy[idx])
                bg_sd.append(sd[idx])
                bg_sr.append(_STAR_SIZE[idx])
                bg_sc.append(_STAR_COLS[idx] * (tw * F32(0.92 + 0.24 * kick_env))[:, None])

            # Giant glowing MK64-style Neon Constellations (lines batched + vertex stars merged into bg splat!)
            c_pa, c_pb, c_cols = [], [], []
            s_pts, s_cols = [], []
            pulse = F32(0.70 + 0.28 * math.sin(self.t * 2.2) + 0.18 * kick_env)
            for (da, db, dstars, ccol), c_dir in zip(_CONSTELLATIONS, _CONSTELLATION_CENTERS):
                if float(np.dot(c_dir, planet_dir)) > 0.90:
                    continue
                c_pa.append(cam.pos[None, :] + da * F32(210.0))
                c_pb.append(cam.pos[None, :] + db * F32(210.0))
                c_cols.append(np.broadcast_to((ccol * pulse).reshape(1, 3), (len(da), 3)))
                s_pts.append(cam.pos[None, :] + dstars * F32(210.0))
                s_cols.append(np.broadcast_to(ccol.reshape(1, 3), (len(dstars), 3)))
            if c_pa:
                _draw_lines_fast(
                    fb, cam,
                    np.concatenate(c_pa, axis=0),
                    np.concatenate(c_pb, axis=0),
                    np.concatenate(c_cols, axis=0),
                    mat_id=MAT_STAR, additive=True, depth_test=False, halo=0.36,
                )
                ps = np.concatenate(s_pts, axis=0)
                csx, csy, csd, cok = cam.project(ps)
                if cok.any():
                    ci = np.flatnonzero(cok)
                    sc_all = np.concatenate(s_cols, axis=0)
                    bg_sx.append(csx[ci])
                    bg_sy.append(csy[ci])
                    bg_sd.append(csd[ci])
                    bg_sr.append(np.full(len(ci), F32(1.5), F32))
                    bg_sc.append(sc_all[ci])

            # Periodic cosmic shooting star streaking gently across upper cosmos
            m_cycle = self.t * 0.34
            m_frac = m_cycle - math.floor(m_cycle)
            if m_frac < 0.28:
                m_prog = m_frac / 0.28
                m_fade = math.sin(m_prog * math.pi)
                m_side = 1.0 if (int(m_cycle) % 2 == 0) else -1.0
                m_head = cam.pos + (
                    cam.fwd * F32(180.0)
                    + cam.right * F32(m_side * (-65.0 + 135.0 * m_prog))
                    + cam.up * F32(58.0 - 24.0 * m_prog)
                )
                m_tail = m_head - cam.right * F32(m_side * 16.0) + cam.up * F32(3.2)
                _draw_lines_fast(fb, cam, m_tail, m_head, _C_METEOR * F32(0.85 * m_fade), mat_id=MAT_STAR, additive=True, depth_test=False, halo=0.35)

            front_ring_data = None
            if bool(p_ok):
                pr_px = float(cam.pixel_radius(14.5, p_d))
                bg_sx.append(np.array([p_sx], F32))
                bg_sy.append(np.array([p_sy], F32))
                bg_sd.append(np.array([p_d], F32))
                bg_sr.append(np.array([max(4.0, pr_px * 1.85)], F32))
                bg_sc.append(_C_SATURN_HALO.reshape(1, 3))

                r_right = _fast_norm_vec3(cam.right * F32(0.92) + cam.up * F32(0.38))
                r_back = _fast_norm_vec3(cam.fwd * F32(0.85) - cam.up * F32(0.52))
                ring_unit = _RING_COS * r_right[None, :] + _RING_SIN * r_back[None, :]
                r_all = np.concatenate([planet_pos[None, :] + ring_unit * rr for rr, _ in _RING_SPECS], axis=0)
                rsx, rsy, rsd, rok = cam.project(r_all)
                back_m = rok & (rsd >= p_d)
                front_m = rok & (rsd < p_d)
                if back_m.any():
                    nb = int(back_m.sum())
                    bg_sx.append(rsx[back_m])
                    bg_sy.append(rsy[back_m])
                    bg_sd.append(rsd[back_m])
                    bg_sr.append(np.full(nb, max(1.0, pr_px * 0.13), F32))
                    bg_sc.append(_RING_COLS_ALL[back_m] * F32(0.54))
                if front_m.any():
                    nf = int(front_m.sum())
                    front_ring_data = (
                        rsx[front_m], rsy[front_m], rsd[front_m],
                        np.full(nf, max(1.1, pr_px * 0.14), F32),
                        _RING_COLS_ALL[front_m] * F32(0.76),
                    )

            if bg_sx:
                stamper.soft_splat(
                    fb,
                    np.concatenate(bg_sx),
                    np.concatenate(bg_sy),
                    np.concatenate(bg_sd),
                    np.concatenate(bg_sr),
                    np.concatenate(bg_sc, axis=0),
                    additive=True, mat_id=MAT_STAR, depth_test=False,
                )

            if bool(p_ok):
                p_light = _fast_norm_vec3(-cam.fwd * F32(0.6) - cam.right * F32(0.5) + cam.up * F32(0.6))
                draw_ellipsoid_3d(
                    fb, cam, planet_pos, 13.5, _C_SATURN_BASE,
                    mat_id=MAT_GLOW, light_dir=p_light,
                    light_col=_C_SATURN_LGT, amb_sky=_C_SATURN_SKY, amb_gnd=_C_SATURN_GND,
                    emissive=0.22, surface_fn=_saturn_surface_fn, rim_color=_C_SATURN_RIM, rim_strength=0.48,
                )
                fb.zbuf.fill(F32(1e6))
                if front_ring_data is not None:
                    stamper.soft_splat(fb, *front_ring_data, additive=True, mat_id=MAT_GLOW, depth_test=False)

        elif vname == "koopa_coast":
            sun_dir = _fast_norm_vec3(cam.fwd * F32(0.84) + cam.right * F32(0.28) + np.array([0.0, 0.20, 0.0], F32))
            sun_az = F32(math.atan2(float(sun_dir[0]), float(sun_dir[2])))
            az = np.arctan2(rx, rz)

            # Sun disc + warm sunset halo only above/near horizon
            above_hor = ry > F32(-0.04)
            if above_hor.any():
                rxa, rya, rza = rx[above_hor], ry[above_hor], rz[above_hor]
                sd = rxa * sun_dir[0] + rya * sun_dir[1] + rza * sun_dir[2]
                sun_ang = np.arccos(np.clip(sd, F32(-1.0), F32(1.0)))
                sun_halo = np.exp(-np.square(sun_ang * F32(3.55))) * F32(0.54 + 0.14 * energy)
                sun_disc = np.clip((F32(0.082) - sun_ang) * F32(75.0), F32(0.0), F32(1.0)) * (rya > F32(-0.012))
                s_a = sky[above_hor] + _C_SUN_HALO * sun_halo[:, None]
                s_a = s_a * (F32(1.0) - sun_disc[:, None]) + _C_SUN_DISC * (sun_disc * F32(1.16))[:, None]

                # Warm sunset cloud streaks
                aza = az[above_hor]
                cb = np.exp(-np.square((rya - F32(0.22)) * F32(10.0))) * (rya > F32(0.02))
                cw = np.clip(np.sin(aza * F32(5.0) + F32(self.t * 0.08)) * np.cos(aza * F32(9.0) - rya * F32(12.0)) * F32(0.5) + F32(0.32), F32(0.0), F32(1.0))
                s_a += _C_KOOPA_CLOUD * (cb * cw * F32(0.30))[:, None]

                # Distant tropical volcanic island silhouettes along sunset horizon!
                isl_far = F32(0.052) * np.power(np.maximum(F32(0.0), np.sin(aza * F32(3.5) + F32(0.9))), F32(2.0)) + F32(0.022) * np.maximum(F32(0.0), np.cos(aza * F32(7.0) - F32(1.4)))
                in_isl = (rya >= F32(-0.004)) & (rya < isl_far)
                if in_isl.any():
                    s_a[in_isl] = _C_ISLAND_FAR * F32(0.62) + hor * F32(0.38)
                sky[above_hor] = s_a

            # Ocean shimmer computed ONLY on ocean pixels (`ry < 0`)
            ocean_m = ry < F32(0.0)
            if ocean_m.any():
                ryo = ry[ocean_m]
                azo = az[ocean_m]
                depth_t = np.clip(-ryo * F32(4.2), F32(0.0), F32(1.0))[:, None]
                sea_col = _C_SEA_FAR * (F32(1.0) - depth_t) + _C_SEA_NEAR * depth_t
                az_diff = np.abs(azo - sun_az)
                az_diff = np.minimum(az_diff, F32(math.tau) - az_diff)
                shimmer = np.exp(-np.square(az_diff * F32(5.4))) * np.exp(-np.square((ryo + F32(0.07)) * F32(6.2)))
                wave_rip = F32(0.5) + F32(0.5) * np.sin(F32(36.0) / np.maximum(-ryo, F32(0.018)) - F32(self.t * 4.2))
                foam_line = np.clip((wave_rip - F32(0.82)) * F32(5.0), F32(0.0), F32(1.0)) * np.clip(-ryo * F32(6.0), F32(0.0), F32(1.0))
                sea_col += _C_SEA_FOAM * (foam_line * F32(0.28))[:, None]
                sea_col += _C_SEA_SHIM * (shimmer * wave_rip * F32(0.74))[:, None]
                sky[ocean_m] = sea_col
                fb.matbuf[ocean_m] = U8(MAT_WATER)

            # Soaring coastal seagulls silhouetted cleanly against the sunset sky
            g_pa, g_pb = [], []
            for gi in range(3):
                gp = (self.t * (0.08 + 0.02 * gi) + gi * 0.31) % 1.0
                gx_off = -56.0 + 112.0 * gp
                gy_off = 24.0 + 6.5 * math.sin(self.t * 0.75 + gi * 2.0)
                flap = 0.85 * math.sin(self.t * 6.0 + gi * 2.2)
                center = cam.pos + cam.fwd * F32(115.0) + cam.right * F32(gx_off) + cam.up * F32(gy_off)
                wing_l = center - cam.right * F32(3.0) + cam.up * F32(0.75 + flap)
                wing_r = center + cam.right * F32(3.0) + cam.up * F32(0.75 + flap)
                g_pa.extend((wing_l, center))
                g_pb.extend((center, wing_r))
            _draw_lines_fast(fb, cam, np.array(g_pa, F32), np.array(g_pb, F32), _C_GULL, mat_id=MAT_SKY, additive=False, depth_test=False)

        else:
            # Royal Raceway: sunlit azure sky, puffy 2-tone cumulus clouds & rolling emerald hills!
            az = np.arctan2(rx, rz)

            # Clouds computed strictly on sky pixels (`ry > 0.03`)
            sky_c = ry > F32(0.03)
            if sky_c.any():
                ryc = ry[sky_c]
                azc = az[sky_c]
                # Subtle warm sunlit upper-right glow
                sun_dir = _fast_norm_vec3(cam.fwd * F32(0.78) + cam.right * F32(0.42) + np.array([0.0, 0.44, 0.0], F32))
                sdot = np.clip(rx[sky_c] * sun_dir[0] + ryc * sun_dir[1] + rz[sky_c] * sun_dir[2], F32(0.0), F32(1.0))
                s_gl = np.power(sdot, F32(8.0)) * F32(0.28)
                cloud_band = np.exp(-np.square((ryc - F32(0.24)) * F32(7.0)))
                c1 = np.sin(azc * F32(4.0) + F32(self.t * 0.05)) * np.cos(azc * F32(7.0) + F32(0.9))
                c2 = np.sin(azc * F32(11.0) - ryc * F32(14.0) + F32(1.5)) * F32(0.45)
                puff = np.clip((c1 + c2 - F32(0.08)) * F32(1.50), F32(0.0), F32(1.0)) * cloud_band
                # Bright white sunlit cloud tops, soft periwinkle undersides
                ct_w = np.clip((ryc - F32(0.16)) * F32(5.5), F32(0.0), F32(1.0))[:, None]
                c_col = _C_ROYAL_CLOUD_BOT * (F32(1.0) - ct_w) + _C_ROYAL_CLOUD_TOP * ct_w
                sc_rgb = sky[sky_c] + _C_ROYAL_SUN_GLOW * s_gl[:, None]
                sky[sky_c] = sc_rgb * (F32(1.0) - puff[:, None] * F32(0.72)) + c_col * (puff * F32(0.80))[:, None]

            # Distant & near rolling emerald hills computed only below max hill crest (`ry < 0.16`)
            hill_band = ry < F32(0.16)
            if hill_band.any():
                ryh = ry[hill_band]
                azh = az[hill_band]
                hill_far = F32(0.078) + F32(0.044) * np.sin(azh * F32(4.0) + F32(0.6)) + F32(0.020) * np.cos(azh * F32(9.0))
                hill_near = F32(0.034) + F32(0.026) * np.sin(azh * F32(6.0) - F32(0.8)) + F32(0.012) * np.cos(azh * F32(13.0))
                in_far = ryh < hill_far
                in_near = ryh < hill_near
                h_rgb = sky[hill_band]
                if in_far.any():
                    c_far = _C_HILL_FAR * F32(0.74) + hor * F32(0.26)
                    h_rgb[in_far] = c_far
                if in_near.any():
                    shade_g = np.clip(F32(0.95) + ryh[in_near] * F32(1.7), F32(0.58), F32(0.98))[:, None]
                    h_rgb[in_near] = _C_HILL_NEAR * shade_g
                sky[hill_band] = h_rgb
                if in_near.any():
                    hy_i, hx_i = np.nonzero(hill_band)
                    fb.matbuf[hy_i[in_near], hx_i[in_near]] = U8(MAT_TERRAIN)

    # ----------------------------------------------------------------------
    # Streamed Landmarks & Props (Castles, Rock Arches, Gantries, Boost Pads, `?` Boxes, Trees)
    # ----------------------------------------------------------------------
    def _draw_landmarks_and_props(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        track: StreamingTrack,
        origin: np.ndarray,
        theme: dict,
        beat_phase: float,
        energy: float,
        kick_env: float,
    ) -> None:
        s_cam = self._player_s
        W, H = fb.W, fb.H
        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]

        verts_b, tris_b, cols_b, mats_b, em_b = [], [], [], [], []
        vb = 0

        def push_mesh(v, t_i, c, m, e):
            nonlocal vb
            verts_b.append(v)
            tris_b.append(t_i + vb)
            cols_b.append(c)
            mats_b.append(m)
            em_b.append(e)
            vb += len(v)

        # 1. Streamed Fairytale Princess Castles overlooking Royal Raceway hills!
        #    Rasterized with wider fog_dist so Peach's Castle shines crisply on the hilltop!
        if track.variant == "royal_raceway":
            c_v, c_t, c_c, c_m, c_e = [], [], [], [], []
            cvb = 0
            for c_s, c_pos64, c_sc in track.castles:
                if -20.0 < (c_s - s_cam) < 195.0:
                    c_rel = (c_pos64 - origin).astype(F32)
                    sx_c, _, cz, cok = cam.project(c_rel)
                    if bool(cok) and 18.0 < float(cz) < 220.0 and -48.0 < float(sx_c) < W + 48.0:
                        mv, mt, mc, mm, me = build_castle_mesh(c_rel, scale=c_sc)
                        c_v.append(mv)
                        c_t.append(mt + cvb)
                        c_c.append(mc)
                        c_m.append(mm)
                        c_e.append(me)
                        cvb += len(mv)
            if c_v:
                rasterize_triangles(
                    fb, cam,
                    np.concatenate(c_v, axis=0),
                    np.concatenate(c_t, axis=0),
                    np.concatenate(c_c, axis=0),
                    mat_ids=np.concatenate(c_m, axis=0),
                    emissive=np.concatenate(c_e, axis=0),
                    light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                    fog_col=fog_col, fog_dist=fog_dist * 3.6, cull_back=True, spec_strength=0.18,
                )

        # 2. Checkered Start/Finish & Sector Checkpoint Gantries
        for gs in track.gantries:
            dz = gs - s_cam
            if 1.0 < dz < 145.0:
                gpos, gfwd, gright, gup, _, _ = track.sample(gs, origin)
                sx_g, _, _, gok = cam.project(gpos + gup * F32(3.0))
                if bool(gok) and -60.0 < float(sx_g) < W + 60.0:
                    push_mesh(*build_gantry_mesh(gpos, gfwd, gright, gup, track.half_w, track.variant, self.t))

        # 3. Koopa Coast Dramatic 3D Sandstone Rock Arches
        for rs in track.rock_arches:
            dz = rs - s_cam
            if 1.0 < dz < 145.0:
                rpos, rfwd, rright, rup, _, _ = track.sample(rs, origin)
                sx_r, _, _, rok = cam.project(rpos + rup * F32(4.0))
                if bool(rok) and -70.0 < float(sx_r) < W + 70.0:
                    push_mesh(*build_rock_arch_mesh(rpos, rfwd, rright, rup, track.half_w))

        # 4. Glowing Animated Chevron Turbo Boost Pads
        for ps, plat, pw, plen in track.boost_pads:
            dz = ps - s_cam
            if 1.0 < dz < 120.0:
                bpos, bfwd, bright, bup, _, _ = track.sample(ps, origin)
                sx_b, _, _, bok = cam.project(bpos + bright * F32(plat))
                if bool(bok) and -32.0 < float(sx_b) < W + 32.0:
                    push_mesh(*build_boost_pad_mesh(bpos, bfwd, bright, bup, plat, pw, plen, self.t, beat_phase))

        # 5. Roadside Curve Chevron Signs
        col_board = _C_SIGN_CYN if track.variant == "rainbow_road" else _C_SIGN_YEL
        col_acc = _C_SIGN_MAG if track.variant == "rainbow_road" else _C_SIGN_RED
        t_sign = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], I32)
        c_sign = np.array([col_board, col_acc, _C_SIGN_POST, _C_SIGN_POST], F32)
        m_sign = np.array([MAT_GLOW, MAT_GLOW, MAT_METAL, MAT_METAL], U8)
        e_sign = np.array([col_board * F32(0.32), col_acc * F32(0.36), _C_ZERO, _C_ZERO], F32)

        vis_signs = [(ss, slat, sdir) for ss, slat, sdir in track.signs if 2.0 < (ss - s_cam) < 105.0]
        if vis_signs:
            s_arr = np.array([x[0] for x in vis_signs], dtype=np.float64)
            s_pos, _, s_right, s_up, _ = track.sample_batch(s_arr, origin)
            for idx_s, (_, slat, _) in enumerate(vis_signs):
                sright, sup = s_right[idx_s], s_up[idx_s]
                base = s_pos[idx_s] + sright * F32(slat)
                c_b = base + sup * F32(1.90)
                sx_s, _, _, sok = cam.project(c_b)
                if not (bool(sok) and -16.0 < float(sx_s) < W + 16.0):
                    continue
                top = base + sup * F32(2.40)
                w_b, h_b = F32(0.90), F32(0.68)
                v_s = np.array(
                    [
                        c_b - sright * w_b - sup * h_b,
                        c_b + sright * w_b - sup * h_b,
                        c_b + sright * w_b + sup * h_b,
                        c_b - sright * w_b + sup * h_b,
                        base - sright * F32(0.10),
                        base + sright * F32(0.10),
                        top + sright * F32(0.10),
                        top - sright * F32(0.10),
                    ],
                    F32,
                )
                push_mesh(v_s, t_sign, c_sign, m_sign, e_sign)

        # 6. Batched 3D Tree Trunks (ZERO draw_capsule_3d calls!) + Foliage Discs!
        stamper = fb.get_stamper()
        fol_pts, fol_r, fol_cols = [], [], []
        if track.variant != "rainbow_road":
            vis_trees = [(ts, tlat, tsc, tstyle) for ts, tlat, tsc, tstyle in track.trees if 2.8 < (ts - s_cam) < 115.0]
            if vis_trees:
                ts_arr = np.array([x[0] for x in vis_trees], dtype=np.float64)
                t_pos, _, t_right, _, _ = track.sample_batch(ts_arr, origin)
                lats = np.array([x[1] for x in vis_trees], F32)
                bases = t_pos + t_right * lats[:, None]
                sea_y_rel = float(-origin[1])
                if track.variant == "koopa_coast":
                    bases[:, 1] = np.maximum(F32(sea_y_rel + 0.28), bases[:, 1] - F32(0.5))

                # Frustum cull ALL trees in one vectorized cam.project!
                tsx, _, tsd, tok = cam.project(bases + np.array([0.0, 3.0, 0.0], F32))
                keep_t = tok & (tsx > F32(-28.0)) & (tsx < F32(W + 28.0))
                trunk_col = _C_TRUNK_PALM if track.variant == "koopa_coast" else _C_TRUNK_ROYAL

                for idx_t in np.flatnonzero(keep_t).tolist():
                    ts, tlat, tsc, tstyle = vis_trees[idx_t]
                    dz = ts - s_cam
                    base = bases[idx_t]
                    tright = t_right[idx_t]
                    sway = 0.24 * math.sin(self.t * 2.1 + ts * 0.25) * tsc
                    if tstyle == 0:
                        lean_s = -1.0 if tlat > 0 else 1.0
                        mid = base + np.array([sway * 0.4, 2.6 * tsc, 0.0], F32) + tright * F32(0.45 * tsc * lean_s)
                        top = base + np.array([sway, 5.2 * tsc, 0.0], F32) + tright * F32(1.05 * tsc * lean_s)
                        if dz < 88.0:
                            push_mesh(*build_trunk_segment_mesh(base, mid, 0.26 * tsc, 0.20 * tsc, trunk_col))
                            push_mesh(*build_trunk_segment_mesh(mid, top, 0.20 * tsc, 0.14 * tsc, trunk_col * F32(1.08)))
                        # Cute coconuts tucked right beneath the tropical palm crown!
                        if dz < 56.0:
                            for cs in (-0.28, 0.28):
                                fol_pts.append(top + np.array([cs * tsc, -0.22 * tsc, 0.14 * tsc], F32))
                                fol_r.append(0.24 * tsc)
                                fol_cols.append(_C_COCONUT)
                        # 6 gracefully drooping arching palm fronds with sunset rim-lighting!
                        for fi in range(6):
                            fa = fi * (math.tau / 6.0) + ts * 0.3
                            fx, fz = math.cos(fa) * tsc, math.sin(fa) * tsc
                            for step_r, dy_f, rad_f, fcol in _PALM_FROND_STEPS:
                                fol_pts.append(top + np.array([fx * step_r, dy_f * tsc, fz * step_r], F32))
                                fol_r.append(rad_f * tsc)
                                fol_cols.append(fcol)
                    else:
                        top = base + np.array([sway * 0.5, 3.6 * tsc, 0.0], F32)
                        if dz < 86.0:
                            push_mesh(*build_trunk_segment_mesh(base, top, 0.29 * tsc, 0.18 * tsc, trunk_col))
                        puffs = _TREE_PUFFS_SAKURA if tstyle == 1 else _TREE_PUFFS_EMERALD
                        for ox, oy, oz, rr, pcol in puffs:
                            fol_pts.append(top + np.array([ox * tsc, oy * tsc, oz * tsc], F32))
                            fol_r.append(rr * tsc)
                            fol_cols.append(pcol)

        # Rasterize ALL solid landmarks + batched tree trunks in ONE vectorized call!
        if verts_b:
            rasterize_triangles(
                fb, cam,
                np.concatenate(verts_b, axis=0),
                np.concatenate(tris_b, axis=0),
                np.concatenate(cols_b, axis=0),
                mat_ids=np.concatenate(mats_b, axis=0),
                emissive=np.concatenate(em_b, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=False, spec_strength=0.20,
            )

        # Stamp foliage canopy discs AFTER trunks so canopies cleanly overlap upper trunks
        if fol_pts:
            fp_a = np.array(fol_pts, F32)
            fr_a = np.array(fol_r, F32)
            fc_a = np.array(fol_cols, F32)
            fsx, fsy, fsd, fok = cam.project(fp_a)
            if fok.any():
                fi = np.flatnonzero(fok)
                ft = F32(1.0) - np.exp(-np.power(fsd[fi] / F32(fog_dist), F32(1.45)))
                fc_f = fc_a[fi] + (fog_col[None, :] - fc_a[fi]) * ft[:, None]
                pr = cam.pixel_radius(fr_a[fi], fsd[fi])
                stamper.stamp_discs(fb, fsx[fi], fsy[fi], fsd[fi], pr, fc_f, mat_id=MAT_FOLIAGE, dome=0.28)

        # 7. Hovering Rotating Translucent Iridescent `?` Item Boxes
        ib_v, ib_t, ib_c, ib_m, ib_e = [], [], [], [], []
        ib_vb = 0
        q_centers = []
        for idx_r, (is_s, lats) in enumerate(track.item_rows):
            dz = is_s - s_cam
            if 5.0 < dz < 105.0:
                ipos, _, iright, iup, _, _ = track.sample(is_s, origin)
                for j, lat in enumerate(lats):
                    bob = 1.08 + 0.14 * math.sin(self.t * 4.2 + idx_r + j * 1.1)
                    cen = ipos + iright * F32(lat) + iup * F32(bob)
                    sx_i, _, _, iok = cam.project(cen)
                    if not (bool(iok) and -12.0 < float(sx_i) < W + 12.0):
                        continue
                    v_i, t_i, c_i, m_i, e_i = build_item_box_mesh(cen, self.t, idx_r * 1.3 + j * 0.9)
                    ib_v.append(v_i)
                    ib_t.append(t_i + ib_vb)
                    ib_c.append(c_i)
                    ib_m.append(m_i)
                    ib_e.append(e_i)
                    ib_vb += len(v_i)
                    q_centers.append(cen)

        if ib_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(ib_v, axis=0),
                np.concatenate(ib_t, axis=0),
                np.concatenate(ib_c, axis=0),
                mat_ids=np.concatenate(ib_m, axis=0),
                emissive=np.concatenate(ib_e, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=True, alpha=0.68, spec_strength=0.45,
            )
            qc = np.array(q_centers, F32)
            qsx, qsy, qsd, qok = cam.project(qc)
            if qok.any():
                qi = np.flatnonzero(qok)
                qr = cam.pixel_radius(0.26, qsd[qi])
                qcol = np.broadcast_to(_C_Q_GLOW.reshape(1, 3), (len(qi), 3))
                stamper.soft_splat(fb, qsx[qi], qsy[qi], qsd[qi] - F32(0.15), qr, qcol, additive=True, mat_id=MAT_GLOW, depth_test=True)

        # 8. Rainbow Road Floating Starlight Posts & Royal Raceway Drifting Sakura Petals (batched!)
        if track.variant == "rainbow_road":
            base_k = int(math.floor(s_cam / 6.5))
            ks = np.arange(base_k, base_k + 22, dtype=I32)
            ps_arr = ks.astype(np.float64) * 6.5
            dz_m = (ps_arr - s_cam > 2.0) & (ps_arr - s_cam < 130.0)
            if dz_m.any():
                ks_v = ks[dz_m]
                p0, _, pr, pu, _ = track.sample_batch(ps_arr[dz_m], origin)
                bob = (1.45 + 0.24 * np.sin(self.t * 3.5 + ks_v.astype(F32) * F32(0.8)))[:, None]
                off_w = F32(track.half_w + track.curb_w + 0.55)
                p_l = p0 - pr * off_w + pu * bob
                p_r = p0 + pr * off_w + pu * bob
                sp = np.concatenate((p_l, p_r), axis=0)
                c_l = np.where(((ks_v & 1) == 0)[:, None], _C_STAR_GOLD, _C_STAR_CYAN)
                c_r = np.where((((ks_v + 1) & 1) == 0)[:, None], _C_STAR_GOLD, _C_STAR_CYAN)
                sc = np.concatenate((c_l, c_r), axis=0) * F32(0.80 + 0.26 * kick_env)
                ssx, ssy, ssd, sok = cam.project(sp)
                if sok.any():
                    si = np.flatnonzero(sok)
                    sr = cam.pixel_radius(0.40, ssd[si])
                    stamper.soft_splat(fb, ssx[si], ssy[si], ssd[si], sr, sc[si], additive=True, mat_id=MAT_STAR, depth_test=True)

        elif track.variant == "royal_raceway":
            ks = np.arange(24, dtype=F32)
            pz = 4.5 + ((ks * F32(2.9) - F32(self.t * 12.5)) % F32(42.0))
            px_o = F32(5.6) * np.sin(ks * F32(2.3) + F32(self.t * 1.4))
            py_o = F32(1.0) + F32(2.6) * (F32(0.5) + F32(0.5) * np.cos(ks * F32(1.7) + F32(self.t * 2.1)))
            p_pos, _, pr, pu, _ = track.sample_batch(s_cam + pz.astype(np.float64), origin)
            pp = p_pos + pr * px_o[:, None] + pu * py_o[:, None]
            psx, psy, psd, pok = cam.project(pp)
            if pok.any():
                pi = np.flatnonzero(pok)
                p_cols = np.where((pi & 1)[:, None] == 0, _C_PETAL_A, _C_PETAL_B)
                stamper.soft_splat(fb, psx[pi], psy[pi], psd[pi], np.full(len(pi), 0.92, F32), p_cols, additive=False, mat_id=MAT_GLOW, depth_test=True)

    # ----------------------------------------------------------------------
    # All 3 Companion 3D Karts, Drivers, Slipstream Ribbons, Sparks & Flames
    # ----------------------------------------------------------------------
    def _draw_companion_karts(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        track: StreamingTrack,
        origin: np.ndarray,
        theme: dict,
        energy: float,
        kick_env: float,
        snare_env: float,
        is_drop: bool,
    ) -> None:
        light_dir = theme["light_dir"]
        light_col = theme["light_col"]
        amb_sky = theme["amb_sky"]
        amb_gnd = theme["amb_gnd"]
        fog_col = theme["fog"]
        fog_dist = theme["fog_dist"]
        stamper = fb.get_stamper()
        W = fb.W

        visible_racers = []
        for r in self._racers:
            dz = r.s - self._player_s
            if 1.95 < dz < 110.0:
                visible_racers.append((dz, r))
        if not visible_racers:
            return
        visible_racers.sort(key=lambda pair: pair[0], reverse=True)

        sh_v, sh_t, sh_c, sh_m = [], [], [], []
        sh_vb = 0
        kt_v, kt_t, kt_c, kt_m, kt_e = [], [], [], [], []
        kt_vb = 0
        racer_frames = []

        sv_base = np.array([[-1.18, 0.0, -1.42], [1.18, 0.0, -1.42], [1.18, 0.0, 1.48], [-1.18, 0.0, 1.48]], F32)
        st_base = np.array([[0, 2, 1], [0, 3, 2]], I32)
        sc_base = np.stack((_C_SHADOW, _C_SHADOW), axis=0)
        sm_base = np.full(2, U8(MAT_ROAD), U8)

        for dz, r in visible_racers:
            tpos, tfwd, tright, tup, _, _ = track.sample(r.s, origin)
            bounce = 0.04 * math.sin(self.t * 16.0 + r.pace_phase) + 0.03 * kick_env
            kpos = tpos + tright * F32(r.lat) + tup * F32(0.04 + bounce)

            # Frustum cull completely off-screen rivals BEFORE transforming meshes or invoking draw_*_3d!
            ksx, _, ksd, kok = cam.project(kpos + tup * F32(0.9))
            if not bool(kok):
                continue
            r_bound = float(cam.pixel_radius(2.2, ksd))
            if float(ksx) + r_bound < -8.0 or float(ksx) - r_bound > W + 8.0:
                continue

            slip = r.drift_dir * 0.22
            cs, ss = F32(math.cos(slip)), F32(math.sin(slip))
            kfwd = _fast_norm_vec3(tfwd * cs + tright * ss)
            kright = _fast_norm_vec3(_fast_cross3(kfwd, tup))
            kup = _fast_norm_vec3(_fast_cross3(kright, kfwd))

            cl, sl = F32(math.cos(r.lean)), F32(math.sin(r.lean))
            kright_l = _fast_norm_vec3(kright * cl + kup * sl)
            kup_l = _fast_norm_vec3(_fast_cross3(kright_l, kfwd))

            R_kart = np.stack((-kright_l, kup_l, kfwd), axis=1).astype(F32)

            s_base = tpos + tright * F32(r.lat) + tup * F32(0.045)
            R_flat = np.stack((-kright, tup, kfwd), axis=1).astype(F32)
            sh_v.append((sv_base @ R_flat.T) + s_base)
            sh_t.append(st_base + sh_vb)
            sh_c.append(sc_base)
            sh_m.append(sm_base)
            sh_vb += 4

            tv, tt, tc, tm, te = _KART_TEMPLATES[r.name]
            kt_v.append((tv @ R_kart.T) + kpos)
            kt_t.append(tt + kt_vb)
            kt_c.append(tc)
            kt_m.append(tm)
            kt_e.append(te)
            kt_vb += len(tv)

            racer_frames.append((dz, r, kpos, kfwd, kright_l, kup_l))

        if not racer_frames:
            return

        if sh_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(sh_v, axis=0),
                np.concatenate(sh_t, axis=0),
                np.concatenate(sh_c, axis=0),
                mat_ids=np.concatenate(sh_m, axis=0),
                light_dir=light_dir, light_col=_C_ZERO,
                amb_sky=_C_ONE, amb_gnd=_C_ONE,
                cull_back=False, alpha=0.62, spec_strength=0.0,
            )

        # Collect all companion glow splats (underglow + exhaust glows) into ONE batched soft_splat!
        splat_pts, splat_r, splat_cols = [], [], []
        for dz, r, kpos, _, kright_l, kup_l in racer_frames:
            if r.name == "neon":
                ug_l = kpos + kright_l * F32(0.58) + kup_l * F32(0.09)
                ug_r = kpos - kright_l * F32(0.58) + kup_l * F32(0.09)
                g_mul = F32(0.36 + 0.18 * energy)
                splat_pts.extend((ug_l, ug_r))
                splat_r.extend((0.72, 0.72))
                splat_cols.extend((NEON["cyan"] * g_mul, NEON["pink"] * g_mul))

        if kt_v:
            rasterize_triangles(
                fb, cam,
                np.concatenate(kt_v, axis=0),
                np.concatenate(kt_t, axis=0),
                np.concatenate(kt_c, axis=0),
                mat_ids=np.concatenate(kt_m, axis=0),
                emissive=np.concatenate(kt_e, axis=0),
                light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
                fog_col=fog_col, fog_dist=fog_dist, cull_back=True, spec_strength=0.32, spec_power=26.0,
            )

        # Companion drivers (smart distance LOD!) + batched slipstream ribbons, sparks & exhaust flames!
        line_pa, line_pb, line_cols = [], [], []
        proxy_pts, proxy_r, proxy_cols = [], [], []
        cl_ray_pa, cl_ray_pb, cl_ray_cols = [], [], []

        for dz, r, kpos, kfwd, kright_l, kup_l in racer_frames:
            kart_yaw = math.atan2(float(kfwd[0]), float(kfwd[2]))
            kart_pitch = -math.asin(max(-0.75, min(0.75, float(kfwd[1]))))
            hair_sway = r.drift_dir * 0.50 + 0.22 * math.sin(self.t * 8.5 + r.pace_phase)
            bob = 0.035 * math.sin(self.t * 11.0 + r.pace_phase) + 0.03 * kick_env
            seat_pos = kpos + kup_l * F32(0.26) - kfwd * F32(0.06)

            if dz > 9.5 or (r.name == "claude" and dz > 4.8):
                # Crisp multi-part 3D silhouette driver for mid/far rivals (<10px tall -> 50x faster than 30 capsules!)
                if r.name == "gemma":
                    h_pos = seat_pos + kup_l * F32(1.38 + bob)
                    t_pos_p = seat_pos + kup_l * F32(0.95)
                    sw_v = kright_l * F32(hair_sway * 0.22)
                    # Sailor blouse torso, collar bow, flowing sky-cyan hair locks, head, beret & 4-color G badge!
                    proxy_pts.extend((
                        t_pos_p,
                        t_pos_p + kup_l * F32(0.18) - kfwd * F32(0.16),
                        h_pos - kfwd * F32(0.16) - kup_l * F32(0.16) + sw_v,
                        h_pos - kfwd * F32(0.14) - kup_l * F32(0.24) + kright_l * F32(0.22) + sw_v,
                        h_pos - kfwd * F32(0.14) - kup_l * F32(0.24) - kright_l * F32(0.22) + sw_v,
                        h_pos,
                        h_pos + kup_l * F32(0.17) - kfwd * F32(0.05),
                        h_pos + kup_l * F32(0.12) + kright_l * F32(0.22) + kfwd * F32(0.14),
                    ))
                    proxy_r.extend((0.26, 0.22, 0.28, 0.21, 0.21, 0.29, 0.33, 0.10))
                    proxy_cols.extend((
                        GEMMA["white"], GEMMA["beret"], GEMMA["hair"], GEMMA["hair_hi"], GEMMA["hair_sh"],
                        GEMMA["skin"], GEMMA["beret"], GEMMA["pin_y"],
                    ))
                elif r.name == "neon":
                    h_pos = seat_pos + kup_l * F32(1.42 + bob * 0.7)
                    t_pos_p = seat_pos + kup_l * F32(0.98)
                    sw_v = kright_l * F32(hair_sway * 0.24)
                    proxy_pts.extend((
                        t_pos_p,
                        h_pos - kfwd * F32(0.16) - kup_l * F32(0.22) + sw_v,
                        h_pos - kfwd * F32(0.12) - kup_l * F32(0.28) + kright_l * F32(0.28) + sw_v,
                        h_pos - kfwd * F32(0.12) - kup_l * F32(0.28) - kright_l * F32(0.28) + sw_v,
                        h_pos,
                        h_pos + kup_l * F32(0.10) - kfwd * F32(0.04),
                    ))
                    proxy_r.extend((0.26, 0.28, 0.16, 0.16, 0.28, 0.30))
                    proxy_cols.extend((
                        NEON["jacket_hi"], NEON["hair"], NEON["cyan"], NEON["pink"],
                        NEON["skin"], NEON["hair_hi"],
                    ))
                else:
                    # Crisp 11-ray rotating terracotta starburst Claude + warm aura + stick shoulders!
                    c_cen = kpos + kup_l * F32(1.62 + bob) - kfwd * F32(0.10)
                    proxy_pts.extend((kpos + kup_l * F32(1.06) - kfwd * F32(0.10), c_cen))
                    proxy_r.extend((0.18, 0.26))
                    proxy_cols.extend((CLAUDE["stick"], _CL_CORE_EM))
                    spin = 0.32 * self.t + 0.22 * math.sin(self.t * 0.7)
                    cs_s, sn_s = F32(math.cos(spin)), F32(math.sin(spin))
                    rx_l = _CL_COS * cs_s - _CL_SIN * sn_s
                    ry_l = _CL_COS * sn_s + _CL_SIN * cs_s
                    ray_sc = F32(0.66 * (1.0 + 0.05 * math.sin(self.t * 2.4) + 0.10 * kick_env))
                    dirs = (
                        (-kright_l)[None, :] * rx_l[:, None]
                        + kup_l[None, :] * ry_l[:, None]
                        + kfwd[None, :] * _CL_ZTILT[:, None]
                    )
                    cl_ray_pa.append(c_cen[None, :] + dirs * F32(0.14))
                    cl_ray_pb.append(c_cen[None, :] + dirs * (_CL_LEN[:, None] * ray_sc))
                    cl_ray_cols.append(_CL_RAY_COLS)
                    splat_pts.append(c_cen)
                    splat_r.append(0.72)
                    splat_cols.append(CLAUDE["color"] * F32(0.42 + 0.20 * energy))
            else:
                char_lod = 1 if dz <= 6.5 else 0
                if r.name == "gemma":
                    cheeky = (dz < 6.0) or (math.sin(self.t * 1.15) > 0.30)
                    glance_yaw = (0.72 if r.lat < self._player_lat else -0.72) * (0.85 if dz < 6.0 else 0.55 * math.sin(self.t * 1.7)) if cheeky else 0.0
                    arm_r = "wave" if (dz < 5.5) else ("cheer" if is_drop else "steer")
                    expr = "wink" if cheeky else ("hype" if is_drop else "smug")
                    draw_gemma_3d(
                        fb, cam, seat_pos,
                        yaw=kart_yaw + glance_yaw, pitch=kart_pitch, roll=r.lean,
                        scale=1.32, outfit="kart", expr=expr,
                        arm_l="steer", arm_r=arm_r,
                        head_bob=bob, hair_sway=hair_sway,
                        light_dir=light_dir, t=self.t, seated=True, lod=char_lod,
                    )
                elif r.name == "neon":
                    expr = "happy" if (is_drop or r.overtake_t > 0.0) else "focused"
                    draw_neon_3d(
                        fb, cam, seat_pos,
                        yaw=kart_yaw, pitch=kart_pitch, roll=r.lean * 1.12,
                        scale=1.30, outfit="kart", expr=expr,
                        arm_l="steer", arm_r="steer",
                        head_bob=bob * 0.7, hair_sway=hair_sway * 1.15,
                        light_dir=light_dir, t=self.t, seated=True, lod=char_lod,
                    )
                else:
                    claude_seat = kpos + kup_l * F32(0.22) - kfwd * F32(0.10)
                    being_passed = (self._overtake_t > 0.0 and dz < 5.5)
                    c_yaw = kart_yaw + ((0.62 if r.lat < self._player_lat else -0.62) if being_passed else 0.45 * math.sin(self.t * 1.3 + 0.8))
                    c_expr = "sweat" if being_passed else ("focused" if r.overtake_t > 0.0 else "happy")
                    draw_claude_3d(
                        fb, cam, claude_seat,
                        yaw=c_yaw, pitch=kart_pitch, roll=r.lean,
                        scale=1.32, pulse=min(0.65, max(kick_env * 0.55, 0.5 if r.boost_t > 0.0 else 0.0)),
                        energy=min(0.85, energy), light_dir=light_dir, t=self.t,
                        visor=False, expr=c_expr,
                        stick_body=True, seated=True,
                        arm_l="steer", arm_r="wave" if (r.boost_t > 0.2 and not being_passed) else "steer",
                        sweat=0.65 if being_passed else 0.0, lod=char_lod,
                    )

            # Active Slipstream Drafting Ribbons streaming off the leading rival right toward player!
            if self._draft_target_name == r.name and self._draft_charge > 0.15 and 3.0 < dz < 14.5:
                rib_col = _C_DRAFT_RIB * F32(0.50 + 0.48 * self._draft_charge)
                for side in (-1.0, 1.0):
                    anchor = kpos + kright_l * F32(side * 0.82) - kfwd * F32(1.05) + kup_l * F32(0.82)
                    p_end = cam.pos + cam.right * F32(side * 0.65) - cam.up * F32(0.55) + cam.fwd * F32(1.2)
                    for seg in range(3):
                        u0 = ((self.t * 2.8 + seg * 0.33) % 1.0)
                        u1 = min(1.0, u0 + 0.24)
                        wob = math.sin(self.t * 14.0 + seg * 2.0 + side) * 0.14
                        q0 = anchor * F32(1.0 - u0) + p_end * F32(u0) + kup_l * F32(wob)
                        q1 = anchor * F32(1.0 - u1) + p_end * F32(u1) + kup_l * F32(-wob)
                        line_pa.append(q0)
                        line_pb.append(q1)
                        line_cols.append(rib_col)

            # Crisp N64 Blue & Orange Mini-Turbo Drift Sparks spraying outward in curves & on snares
            spark_lvl = max(abs(r.drift_dir) * 0.82, snare_env * 0.72, 0.50 if is_drop else 0.0)
            if spark_lvl > 0.34 and dz < 42.0:
                hot_orange = (spark_lvl > 0.65) or (snare_env > 0.50)
                if r.name == "claude":
                    s_col = (_C_SPARK_CL_HOT if hot_orange else _C_SPARK_CL_LO) * F32(0.76)
                else:
                    s_col = (_C_SPARK_HOT if hot_orange else _C_SPARK_BLU) * F32(0.76)
                for side in (-1.0, 1.0):
                    wheel_base = kpos + kright_l * F32(side * 1.04) - kfwd * F32(0.88) + kup_l * F32(0.14)
                    for k in range(3):
                        ang = 0.68 + k * 0.28 + 0.22 * math.sin(self.t * 28.0 + k * 2.1 + side + r.pace_phase)
                        slen = (0.38 + 0.46 * spark_lvl) * (0.65 + 0.35 * ((self.t * 7.0 + k * 0.37) % 1.0))
                        out_dir = -kfwd * F32(math.cos(ang) * 0.65) + kright_l * F32(side * math.sin(ang)) + kup_l * F32(0.24 + 0.18 * k)
                        line_pa.append(wheel_base)
                        line_pb.append(wheel_base + out_dir * F32(slen))
                        line_cols.append(s_col)

            # Compact Twin Exhaust Boost Flames
            flame_lvl = max(kick_env * 0.75, 0.90 if (r.boost_t > 0.0 or r.overtake_t > 0.0) else 0.0, 0.52 if is_drop else 0.0)
            if flame_lvl > 0.36 and dz < 46.0:
                if r.name == "neon":
                    f_cols = (NEON["cyan"], NEON["pink"])
                elif r.name == "claude":
                    f_cols = (_C_FLAME_CL_A, _C_FLAME_CL_B)
                else:
                    f_cols = (_C_FLAME_GM_A, _C_FLAME_GM_B)
                for si, side in enumerate((-1.0, 1.0)):
                    ex_p = kpos + kright_l * F32(side * 0.30) - kfwd * F32(1.40) + kup_l * F32(0.56)
                    flen = (0.34 + 0.50 * flame_lvl) * (0.85 + 0.18 * math.sin(self.t * 42.0 + side + r.pace_phase))
                    ex_tip = ex_p - kfwd * F32(flen)
                    fc = f_cols[si]
                    line_pa.append(ex_p)
                    line_pb.append(ex_tip)
                    line_cols.append(fc * F32(0.76))
                    splat_pts.append(ex_p - kfwd * F32(0.14))
                    splat_r.append(0.21 * flame_lvl)
                    splat_cols.append(fc * F32(0.48))

        if cl_ray_pa:
            _draw_lines_fast(
                fb, cam,
                np.concatenate(cl_ray_pa, axis=0),
                np.concatenate(cl_ray_pb, axis=0),
                np.concatenate(cl_ray_cols, axis=0),
                mat_id=MAT_CHAR, additive=False, depth_test=True,
            )

        if proxy_pts:
            pp = np.array(proxy_pts, F32)
            pr = np.array(proxy_r, F32)
            pc = np.array(proxy_cols, F32)
            psx, psy, psd, pok = cam.project(pp)
            if pok.any():
                pi = np.flatnonzero(pok)
                stamper.stamp_discs(fb, psx[pi], psy[pi], psd[pi], cam.pixel_radius(pr[pi], psd[pi]), pc[pi], mat_id=MAT_CHAR, dome=0.30)

        if line_pa:
            _draw_lines_fast(
                fb, cam,
                np.array(line_pa, F32),
                np.array(line_pb, F32),
                np.array(line_cols, F32),
                mat_id=MAT_FLAME, additive=True, depth_test=True, halo=0.35,
            )

        if splat_pts:
            sp = np.array(splat_pts, F32)
            sr = np.array(splat_r, F32)
            sc = np.array(splat_cols, F32)
            ssx, ssy, ssd, sok = cam.project(sp)
            if sok.any():
                si = np.flatnonzero(sok)
                stamper.soft_splat(fb, ssx[si], ssy[si], ssd[si], cam.pixel_radius(sr[si], ssd[si]), sc[si], additive=True, mat_id=MAT_GLOW, depth_test=True)

    # ----------------------------------------------------------------------
    # First-Person Player Kart Cockpit (Tight-BBox Vectorized -> 10x Faster & Richer!)
    # ----------------------------------------------------------------------
    def _ensure_cockpit_grid(self, H: int, W: int):
        y0 = max(0, int(H * 0.54))
        if self._cockpit_grid is None or self._cockpit_grid[0] != H or self._cockpit_grid[1] != W or self._cockpit_grid[2] != y0:
            xs = np.arange(W, dtype=F32) + F32(0.5)
            ys = np.arange(y0, H, dtype=F32) + F32(0.5)
            gy, gx = np.meshgrid(ys, xs, indexing="ij")
            self._cockpit_grid = (H, W, y0, gx, gy)
        return self._cockpit_grid

    def _draw_cockpit_and_speed_fx(
        self,
        fb: FrameBuffer3D,
        vname: str,
        theme: dict,
        energy: float,
        kick_env: float,
        is_drop: bool,
    ) -> None:
        H, W = fb.H, fb.W
        if H < 10 or W < 12:
            return

        # 1. Periphery-Only Chromatic Speed-Warp Edge Streaks & Turbo Edge Glow
        boost_fx = max(
            1.0 if self._boost_t > 0.0 else 0.0,
            0.85 if self._overtake_t > 0.0 else 0.0,
            0.65 if is_drop else 0.0,
            kick_env * 0.42,
        )
        if boost_fx > 0.40 and W >= 36 and H >= 18:
            cx_s, cy_s = W * 0.5, H * 0.42
            streak_col = _C_STREAK_CYN if (vname == "rainbow_road" or self._overtake_t > 0.0 or self._boost_t > 0.0) else _C_STREAK_GLD
            bf_gain = (boost_fx - 0.35) * 0.58
            for side, ca_s, sa_s, spd_s, ph_s in _STREAK_SPEC:
                prog = (self.t * spd_s + ph_s) % 1.0
                r0 = (0.39 + 0.15 * prog) * W
                r1 = r0 + (0.065 + 0.065 * boost_fx) * W
                ax = cx_s + side * ca_s * r0
                ay = cy_s + sa_s * r0 * 0.44
                bx = cx_s + side * ca_s * r1
                by = cy_s + sa_s * r1 * 0.44
                if ay > H * 0.72 and by > H * 0.72:
                    continue
                x0 = max(0, int(min(ax, bx)) - 1)
                x1 = min(W, int(max(ax, bx)) + 2)
                y0_s = max(0, int(min(ay, by)) - 1)
                y1_s = min(H, int(max(ay, by)) + 2)
                if x0 >= x1 or y0_s >= y1_s:
                    continue
                lx = np.arange(x0, x1, dtype=F32)[None, :] + F32(0.5)
                ly = np.arange(y0_s, y1_s, dtype=F32)[:, None] + F32(0.5)
                d = _sd_capsule(lx, ly, ax, ay, bx, by, 0.46)
                a = _aa(d, 0.85) * F32(bf_gain * (1.0 - prog * 0.35))
                m = a > F32(0.015)
                if m.any():
                    sub = fb.rgb[y0_s:y1_s, x0:x1]
                    sub[m] += streak_col * a[m, None]

            if boost_fx > 0.55:
                edge_w = max(2, W // 10)
                if self._edge_glow_cache is None or self._edge_glow_cache[0] != H or self._edge_glow_cache[1] != W:
                    ex = np.linspace(1.0, 0.0, edge_w, dtype=F32)[None, :]
                    ey = np.linspace(0.0, 1.0, H, dtype=F32)[:, None]
                    self._edge_glow_cache = (H, W, edge_w, (ex * ex) * (ey * ey))
                _, _, edge_w, base_glow = self._edge_glow_cache
                g_scale = F32((boost_fx - 0.45) * 0.36)
                gcol = _C_EDGE_CYN if (vname == "rainbow_road" or self._boost_t > 0.0 or self._overtake_t > 0.0) else _C_EDGE_ORG
                gm = (base_glow * g_scale)[..., None]
                fb.rgb[:, :edge_w] += gcol * gm
                fb.rgb[:, W - edge_w :] += gcol * gm[:, ::-1]

        # 2. First-Person Player Kart Nose, Spinning Front Tires, Live Gauge, Wheel & Gloved Hands
        _, _, y0, gx_full, gy_full = self._ensure_cockpit_grid(H, W)
        sub_rgb_full = fb.rgb[y0:H, :]
        sub_z_full = fb.zbuf[y0:H, :]
        sub_mat_full = fb.matbuf[y0:H, :]
        sub_H = H - y0

        active_surge = (self._boost_t > 0.0) or (self._overtake_t > 0.0)
        vib_x = math.sin(self.t * 44.0) * (0.30 if active_surge else 0.10)
        vib_y = (0.55 * self._kick_jolt + 0.28 * math.sin(self.t * 36.0) * (1.0 if active_surge else 0.22)) * (H / 88.0)

        scale = min(H / 88.0, W / 112.0)
        cx = W * 0.5 + vib_x + self._steer_angle * (2.8 * scale)
        cy = H * 0.885 + vib_y
        R_wheel = max(4.0, 16.2 * scale)
        R_tube = max(1.0, 2.35 * scale)
        px_aa = 0.85

        rim_col = _C_SURGE_RIM if (active_surge or is_drop) else theme["rim_base"]
        rim_gain = F32(0.22 + 0.32 * energy + (0.36 if active_surge else 0.0) + 0.18 * kick_env)

        def paint_roi(x_a: int, x_b: int, y_a: int, y_b: int, mask_a: np.ndarray, col, mat_id: int):
            m = mask_a > F32(0.02)
            if not m.any():
                return
            roi_rgb = sub_rgb_full[y_a:y_b, x_a:x_b]
            a = mask_a[m, None]
            c_m = col[m] if (isinstance(col, np.ndarray) and col.ndim == 3) else col
            roi_rgb[m] = roi_rgb[m] * (F32(1.0) - a) + c_m * a
            solid = mask_a > F32(0.45)
            if solid.any():
                sub_z_full[y_a:y_b, x_a:x_b][solid] = F32(0.05)
                sub_mat_full[y_a:y_b, x_a:x_b][solid] = U8(mat_id)

        def clamp_roi(fx0: float, fx1: float, fy0: float, fy1: float):
            xa = max(0, int(math.floor(fx0)))
            xb = min(W, int(math.ceil(fx1)))
            ya = max(0, int(math.floor(fy0)) - y0)
            yb = min(sub_H, int(math.ceil(fy1)) - y0)
            return xa, xb, ya, yb

        # --- A. Animated Spinning Front Rubber Wheels (tight per-wheel ROI!) ---
        steer_shift = self._steer_angle * (3.6 * scale)
        tread_phase = self._player_s * 1.45
        for side in (-1.0, 1.0):
            fx = cx + side * (34.0 * scale) + steer_shift * 0.6
            fy = cy + 6.0 * scale
            hx_f, hy_f = 6.9 * scale, 10.0 * scale
            xa, xb, ya, yb = clamp_roi(fx - hx_f - 2.0, fx + hx_f + 2.0, fy - hy_f - 2.0, fy + hy_f + 2.0)
            if xa >= xb or ya >= yb:
                continue
            gx = gx_full[ya:yb, xa:xb]
            gy = gy_full[ya:yb, xa:xb]
            # Subtle steering skew on front tires when turning!
            skew_x = gx - F32(fx) - (gy - F32(fy)) * F32(self._steer_angle * 0.16)
            d_fend = _sd_box(skew_x, gy - F32(fy), 0.0, 0.0, hx_f, hy_f, 3.0 * scale)
            fa = _aa(d_fend, px_aa)
            if (fa > F32(0.02)).any():
                f_sh = np.clip((F32(fy + 5.5 * scale) - gy) / F32(13.0 * scale), F32(0.0), F32(1.0))
                # Rolling rubber tread grooves animated with world progress!
                tread = (np.sin((gy - F32(fy)) / F32(max(1.1 * scale, 0.45)) - F32(tread_phase)) > F32(0.45)).astype(F32)
                edge_c = np.clip(F32(1.0) - np.abs(skew_x) / F32(max(hx_f, 1.0)), F32(0.0), F32(1.0))
                fc = _C_FENDER_LO * (F32(1.0) - f_sh[..., None] * F32(0.48)) + _C_FENDER_HI * (f_sh[..., None] * F32(0.48))
                fc = fc * (F32(1.0) - tread[..., None] * edge_c[..., None] * F32(0.42)) + _C_TREAD_DARK * (tread[..., None] * edge_c[..., None] * F32(0.42))
                fc = fc + rim_col * (f_sh * rim_gain * F32(0.22))[..., None]
                paint_roi(xa, xb, ya, yb, fa, fc, MAT_CHAR)

        # --- B. Glossy Clearcoat Cherry-Red Kart Cowling + Live RPM/Turbo Dash Gauge (tight hood ROI!) ---
        hxa, hxb, hya, hyb = clamp_roi(cx - 31.0 * scale, cx + 31.0 * scale, cy - 12.0 * scale, H + 1.0)
        if hxa < hxb and hya < hyb:
            gx = gx_full[hya:hyb, hxa:hxb]
            gy = gy_full[hya:hyb, hxa:hxb]
            dx_c = gx - F32(cx)
            dy_c = gy - F32(cy)
            taper = np.where(dy_c < F32(0.0), F32(1.0) + F32(0.028 / max(scale, 0.2)) * (-dy_c), F32(1.0))
            d_hood = _sd_box(dx_c * taper, dy_c, 0.0, 7.0 * scale, 27.5 * scale, 16.2 * scale, 8.2 * scale)
            hood_a = _aa(d_hood, px_aa)
            if (hood_a > F32(0.02)).any():
                top_g = np.clip((F32(9.0 * scale) - dy_c) / F32(20.0 * scale), F32(0.0), F32(1.0))
                edge_rim = np.exp(-np.square(np.maximum(d_hood + F32(1.4 * scale), F32(0.0)) / F32(max(2.0 * scale, 0.8))))
                # Clearcoat specular streak that slides smoothly across the cherry-red nose as you turn!
                spec_x = F32(-self._steer_angle * 12.0 * scale)
                spec_band = np.exp(-np.square((dx_c - spec_x - dy_c * F32(0.25)) / F32(max(4.5 * scale, 1.2)))) * top_g * F32(0.24)
                hood_col = _C_HOOD_LO * (F32(1.0) - top_g[..., None]) + _C_HOOD_HI * top_g[..., None]

                abs_dx = np.abs(dx_c)
                in_stripe = abs_dx < F32(4.0 * scale)
                in_pin = (abs_dx >= F32(4.0 * scale)) & (abs_dx < F32(5.1 * scale))
                white_c = _C_HOOD_STRIPE * (F32(0.76) + F32(0.24) * top_g[..., None])
                hood_col = np.where(in_stripe[..., None], white_c, np.where(in_pin[..., None], _C_HOOD_GOLD, hood_col))
                hood_col = hood_col + _C_HOOD_SPEC * spec_band[..., None] + rim_col * (edge_rim * top_g * rim_gain * F32(0.46))[..., None]
                paint_roi(hxa, hxb, hya, hyb, hood_a, hood_col, MAT_METAL)

                # Recessed carbon dashboard housing + live 5-segment RPM / Slipstream / Turbo LED gauge (tight dash ROI!)
                dxa, dxb, dya, dyb = clamp_roi(cx - 13.0 * scale, cx + 13.0 * scale, cy - 11.2 * scale, cy - 3.2 * scale)
                if dxa < dxb and dya < dyb:
                    ddx = gx_full[dya:dyb, dxa:dxb] - F32(cx)
                    ddy = gy_full[dya:dyb, dxa:dxb] - F32(cy)
                    d_dash = _sd_box(ddx, ddy, 0.0, -7.2 * scale, 11.4 * scale, 2.7 * scale, 1.2 * scale)
                    dash_a = _aa(d_dash, px_aa)
                    if (dash_a > F32(0.02)).any():
                        paint_roi(dxa, dxb, dya, dyb, dash_a, _C_DASH_BG, MAT_CHAR)
                        # Vectorized 5-LED bar (zero inner-loop SDF calls!)
                        in_row = np.abs(ddy + F32(7.2 * scale)) < F32(1.15 * scale)
                        if in_row.any():
                            fill_frac = 1.0 if active_surge else max(self._draft_charge, min(1.0, (self._player_speed - 24.0) / 18.0))
                            led_cols = (_C_LED_GRN, _C_LED_CYN, _C_LED_YEL, _C_LED_YEL, _C_LED_PNK)
                            slot_f = (ddx + F32(9.0 * scale)) / F32(max(3.6 * scale, 0.5))
                            slot_i = np.floor(slot_f).astype(I32)
                            in_cell = in_row & (slot_i >= 0) & (slot_i < 5) & (np.abs((slot_f - slot_i) - F32(0.5)) < F32(0.36))
                            if in_cell.any():
                                iy_l, ix_l = np.nonzero(in_cell)
                                si_l = slot_i[iy_l, ix_l]
                                led_rgb = np.empty((len(si_l), 3), F32)
                                led_mat = np.full(len(si_l), U8(MAT_CHAR), U8)
                                phase_t = int(self.t * 14.0)
                                for li in range(5):
                                    lm = si_l == li
                                    if not lm.any():
                                        continue
                                    lit = active_surge or (fill_frac >= (li + 0.4) / 5.0) or (li == 4 and (is_drop or kick_env > 0.55))
                                    if active_surge:
                                        led_rgb[lm] = (_C_LED_CYN if ((phase_t + li) % 2 == 0) else _C_LED_YEL) * F32(1.15)
                                    else:
                                        led_rgb[lm] = led_cols[li] * F32(1.05) if lit else _C_DASH_OFF
                                    if lit:
                                        led_mat[lm] = U8(MAT_GLOW)
                                sub_rgb_full[dya:dyb, dxa:dxb][iy_l, ix_l] = led_rgb
                                sub_mat_full[dya:dyb, dxa:dxb][iy_l, ix_l] = led_mat

        # --- C. Rotating Steering Wheel, Spokes, Hub & Gloved Hands (tight wheel ROI!) ---
        rad_tot = R_wheel + R_tube + 18.0 * scale
        wxa, wxb, wya, wyb = clamp_roi(cx - rad_tot, cx + rad_tot, cy - R_wheel - R_tube - 4.0 * scale, H + 1.0)
        if wxa >= wxb or wya >= wyb:
            return
        gx = gx_full[wya:wyb, wxa:wxb]
        gy = gy_full[wya:wyb, wxa:wxb]
        dx_c = gx - F32(cx)
        dy_c = gy - F32(cy)

        ca = F32(math.cos(self._steer_angle))
        sa = F32(math.sin(self._steer_angle))
        wx = dx_c * ca + dy_c * sa
        wy = -dx_c * sa + dy_c * ca

        r_inner = R_wheel - R_tube * 0.45
        d_sp_l = _sd_capsule(wx, wy, 0.0, 0.0, -r_inner * 0.94, r_inner * 0.16, max(0.75, 1.65 * scale))
        d_sp_r = _sd_capsule(wx, wy, 0.0, 0.0, r_inner * 0.94, r_inner * 0.16, max(0.75, 1.65 * scale))
        d_sp_b = _sd_capsule(wx, wy, 0.0, 0.0, 0.0, r_inner * 0.95, max(0.75, 1.80 * scale))
        d_spokes = np.minimum(np.minimum(d_sp_l, d_sp_r), d_sp_b)
        sp_a = _aa(d_spokes, px_aa)
        if (sp_a > F32(0.02)).any():
            sp_sh = np.clip(F32(0.80) - wy / F32(max(R_wheel * 1.4, 1.0)), F32(0.35), F32(1.0))[..., None]
            paint_roi(wxa, wxb, wya, wyb, sp_a, _C_SPOKE * sp_sh + rim_col * (rim_gain * F32(0.18)), MAT_METAL)

        r_dist = np.hypot(wx, wy)
        d_rim_outer = np.abs(r_dist - F32(R_wheel)) - F32(R_tube + 0.65 * scale)
        paint_roi(wxa, wxb, wya, wyb, _aa(d_rim_outer, px_aa) * F32(0.78), _C_RIM_OUT, MAT_CHAR)

        d_rim = np.abs(r_dist - F32(R_wheel)) - F32(R_tube)
        rim_a = _aa(d_rim, px_aa)
        if (rim_a > F32(0.02)).any():
            tube_n = np.clip(F32(1.0) - np.abs(r_dist - F32(R_wheel)) / F32(max(R_tube, 0.5)), F32(0.0), F32(1.0))
            top_light = np.clip(F32(0.68) - dy_c / F32(max(R_wheel * 1.6, 1.0)), F32(0.22), F32(1.0))
            grip_base = _C_GRIP_LO + _C_GRIP_HI * (tube_n * top_light)[..., None]

            top_band = (wy < F32(-R_wheel * 0.55)) & (np.abs(wx) < F32(2.4 * scale))
            band_gold = (wy < F32(-R_wheel * 0.55)) & (np.abs(wx) < F32(1.0 * scale))
            wheel_col = np.where(
                band_gold[..., None],
                _C_TDC_GOLD,
                np.where(top_band[..., None], _C_TDC_RED, grip_base),
            )
            wheel_col = wheel_col + rim_col * (tube_n * top_light * rim_gain * F32(0.36))[..., None]
            paint_roi(wxa, wxb, wya, wyb, rim_a, wheel_col, MAT_CHAR)

        R_hub = max(2.0, 5.2 * scale)
        d_hub = r_dist - F32(R_hub)
        hub_a = _aa(d_hub, px_aa)
        if (hub_a > F32(0.02)).any():
            hub_ring = r_dist > F32(R_hub * 0.78)
            paint_roi(wxa, wxb, wya, wyb, hub_a, np.where(hub_ring[..., None], _C_HUB_RING, _C_HUB_RED), MAT_METAL)
            paint_roi(wxa, wxb, wya, wyb, _aa(r_dist - F32(R_hub * 0.44), px_aa), _C_HUB_CORE * F32(0.95 + 0.28 * kick_env), MAT_GLOW)

        # Racing-Gloved Hands gripping at 9:30 & 2:30 (tight per-hand ROI!)
        ca_f, sa_f = float(ca), float(sa)
        for side in (-1.0, 1.0):
            ang_grip = side * 1.32
            lx_h = math.sin(ang_grip) * R_wheel
            ly_h = -math.cos(ang_grip) * R_wheel
            hx = cx + lx_h * ca_f - ly_h * sa_f
            hy = cy + lx_h * sa_f + ly_h * ca_f
            wx_w = hx + side * (4.8 * scale)
            wy_w = hy + (4.6 * scale)
            ax_arm = hx + side * (15.5 * scale)
            ay_arm = H + 5.0 * scale

            h_xa, h_xb, h_ya, h_yb = clamp_roi(
                min(hx, ax_arm) - 5.0 * scale,
                max(hx, ax_arm) + 5.0 * scale,
                hy - 5.5 * scale,
                H + 1.0,
            )
            if h_xa >= h_xb or h_ya >= h_yb:
                continue
            hgx = gx_full[h_ya:h_yb, h_xa:h_xb]
            hgy = gy_full[h_ya:h_yb, h_xa:h_xb]

            paint_roi(h_xa, h_xb, h_ya, h_yb, _aa(_sd_capsule(hgx, hgy, wx_w, wy_w, ax_arm, ay_arm, max(1.3, 3.3 * scale)), px_aa), _C_SLEEVE_DK, MAT_CHAR)
            paint_roi(h_xa, h_xb, h_ya, h_yb, _aa(_sd_capsule(hgx, hgy, hx + side * (2.4 * scale), hy + (2.2 * scale), wx_w, wy_w, max(1.2, 3.0 * scale)), px_aa), _C_CUFF_RED, MAT_CHAR)

            d_palm = _sd_capsule(
                hgx, hgy,
                hx - side * (0.7 * scale), hy - (1.8 * scale),
                hx + side * (1.6 * scale), hy + (2.1 * scale),
                max(1.2, 2.95 * scale),
            )
            d_thumb = _sd_capsule(
                hgx, hgy,
                hx - side * (0.4 * scale), hy - (0.5 * scale),
                hx - side * (2.3 * scale), hy - (1.6 * scale),
                max(0.85, 1.60 * scale),
            )
            d_hand = np.minimum(d_palm, d_thumb)
            paint_roi(h_xa, h_xb, h_ya, h_yb, _aa(d_hand - F32(0.65 * scale), px_aa) * F32(0.72), _C_HAND_OUT, MAT_CHAR)
            ha = _aa(d_hand, px_aa)
            if (ha > F32(0.02)).any():
                h_sh = np.clip(F32(0.88) - (hgy - F32(hy)) / F32(max(8.5 * scale, 1.0)), F32(0.35), F32(1.0))[..., None]
                h_col = _C_GLOVE_LO * (F32(1.0) - h_sh) + _C_GLOVE_HI * h_sh + rim_col * (rim_gain * F32(0.14))
                paint_roi(h_xa, h_xb, h_ya, h_yb, ha, h_col, MAT_CHAR)

    # ----------------------------------------------------------------------
    # Scene Render Entrypoints
    # ----------------------------------------------------------------------
    def draw_pixels(self, px: np.ndarray, telem=None) -> np.ndarray:
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        fb = self._render_frame_3d(W, H, telem)
        px[:] = np.clip(fb.rgb, F32(0.0), F32(1.0))
        return px

    def render(self, cv, mode: str = "ascii", telem=None) -> None:
        if telem is None:
            from ..telemetry import Telemetry
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        W, H = max(1, cv.w), max(2, cv.h * 2)
        fb = self._render_frame_3d(W, H, telem)
        self._held = blit_semantic(
            cv,
            fb,
            mode=mode,
            held=self._held,
            edge_strength=0.34,
            gamma=self.gamma,
            floor=self.floor,
            bgfill=self.bgfill,
        )
        self.draw_overlay(cv, telem)

    # ----------------------------------------------------------------------
    # Clean, Nostalgic Mario Kart 64 Minimal Corner HUD Overlay
    # ----------------------------------------------------------------------
    def draw_overlay(self, cv, telem=None) -> None:
        w, h = cv.w, cv.h
        if w < 64 or h < 16:
            return

        vname = self.variants[self.variant % len(self.variants)]
        theme = _TRACK_THEMES[vname]
        acc = theme["hud_accent"]
        is_drop = bool(getattr(telem, "is_drop", False)) if telem else False

        place_info = {
            1: ("1ST", (1.00, 0.88, 0.28)),
            2: ("2ND", (0.68, 0.92, 1.00)),
            3: ("3RD", (1.00, 0.64, 0.34)),
            4: ("4TH", (1.00, 0.44, 0.48)),
        }
        p_txt, p_col = place_info.get(self._place, ("3RD", (1.0, 0.64, 0.34)))

        lx, ly = 2, 2
        cv.shade(lx, ly, 21, 2, 0.32)
        cv.fill(lx, ly, 21, 2, " ")
        cv.text(lx + 1, ly, f"#{p_txt}", p_col)
        cv.text(lx + 7, ly, f"LAP {self._lap}/3", (0.96, 0.97, 1.0))

        kmh = int(min(264, self._player_speed * 5.2 + 20.0 * self._fov_warp))
        if self._boost_t > 0.0:
            cv.text(lx + 1, ly + 1, ">> TURBO BOOST! <<", (0.42, 0.98, 1.0))
        elif self._overtake_t > 0.0:
            cv.text(lx + 1, ly + 1, ">>  OVERTAKE!!  <<", (1.0, 0.88, 0.34))
        elif self._draft_target_name is not None and self._draft_charge > 0.2:
            cv.text(lx + 1, ly + 1, ">> SLIPSTREAM!  <<", (0.62, 0.96, 1.0))
        elif is_drop:
            cv.text(lx + 1, ly + 1, ">> MINI-TURBO!  <<", (1.0, 0.86, 0.32))
        else:
            cv.text(lx + 1, ly + 1, f"150cc · {kmh:3d} KM/H", acc)

        rx = w - 21
        if rx > lx + 23:
            cv.shade(rx, ly, 19, 2, 0.32)
            cv.fill(rx, ly, 19, 2, " ")
            items = (
                ("[*] STARMAN", (1.00, 0.90, 0.34)),
                ("[>] MUSHROOM", (0.45, 0.96, 1.00)),
                ("[o] GRN SHELL", (0.38, 0.94, 0.56)),
                ("[+] GOLD TURBO", (1.00, 0.58, 0.90)),
            )
            it_txt, it_col = items[self._item_idx % len(items)]
            if self._item_flash > 0.25:
                it_txt, it_col = ("[?] ITEM BOX!", (1.0, 0.98, 0.55))
            cv.text(rx + 1, ly, it_txt, it_col)
            track_short = {"rainbow_road": "RAINBOW RD", "koopa_coast": "KOOPA CST", "royal_raceway": "ROYAL CIR"}[vname]
            cv.text(rx + 1, ly + 1, f"GP · {track_short}", (0.86, 0.90, 0.96))
