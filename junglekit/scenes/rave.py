# SPDX-License-Identifier: AGPL-3.0-or-later
"""DJ Gemma-chan Rave 3D — procedural multi-cam club booth, decks & breakbeat rave.

True Z-buffered 3D underground rave club built on `_gfx3d.py` and `_characters.py`:
  - Official reference-accurate 3D DJ Gemma-chan (flowing wavy sky-cyan hair with
    NO twin-tails, deep navy beret + white-rimmed 4-color Google `G` badge, half-lidded
    smug/happy sky-blue eyes, crisp white sailor blouse + big navy bow + navy pleated
    suspender skirt with gold diamond buttons, bass-pulsing LED DJ headphones, and
    procedural DJ performance choreography: vinyl scratching, crossfading, rhythmic
    clapping, conducting, and her iconic smug pointing hype pose!).
  - Raised 3D stage riser with beat-chasing runway LEDs, beveled DJ booth console with
    dual-trace live 3D front oscilloscope waveform panel, twin analytic 3D spinning vinyl
    turntables (grooves, anisotropic specular sheen, strobe pitch dots, rotating cue marks
    synced to `break_speed` & `break_reversed`, scratch spark glints, colored labels,
    chrome tonearms) & live L/R VU meter + animated crossfader mixer.
  - Towering curved 16-band 3D segmented LED Equalizer monolith wall responding live to
    `fft_bands` & `fft_peaks` with per-track evolving neon accent palettes.
  - Flanking angled 3D bass subwoofer speaker stacks with neon edge trims, physically
    flexing analytic ribbed 3D woofer cones on `sub_env`/`kick_env`, and expanding 3D
    kick shockwaves.
  - Overhead 3D steel lighting truss rig with emitter spotlight pods and 5 procedurally
    choreographed volumetric 3D laser show modes (fan sweeps, crisscross cages, tunnel
    cones, beat strobe chases, liquid-sky sheets) framing Gemma heroically and casting
    live glowing spots onto the misty reflective 3D neon dancefloor grid, plus drop/mix
    stage spark & confetti cannons!
  - Depth-sorted 3D bouncing rave crowd with sleek backlit silhouettes, angled cheering
    arms, procedural wave choreography & waving neon glowsticks with motion trails.
  - Seeded Procedural Multi-Cam & Lighting Director driven by `self.rng` + live music
    telemetry (`track_index`, `section`, `bar_index`, `is_drop`, `is_breakdown`, `chaos`,
    `energy`, `snare_hits`) — non-looped cinematography across all 5 camera families.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ..telemetry import Telemetry
from ._characters import GEMMA, draw_gemma_3d
from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    U8,
    Camera3D,
    FrameBuffer3D,
    add_bloom,
    apply_vignette,
    blit_semantic,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    tonemap_soft,
    v3,
)
from .base import Scene


# -----------------------------------------------------------------------------
# Club color palettes + per-track procedural lighting accent shifts
# -----------------------------------------------------------------------------
_PALETTES = {
    "warehouse": {
        "sky_top": hex_rgb("#03040c"),
        "sky_bot": hex_rgb("#0d081c"),
        "haze": hex_rgb("#221044"),
        "floor_base": hex_rgb("#070611"),
        "grid": hex_rgb("#1c689c"),
        "laser_l": hex_rgb("#00e4ff"),
        "laser_r": hex_rgb("#ff2a98"),
        "laser_c": hex_rgb("#3cf280"),
        "eq_lo": hex_rgb("#00b8f0"),
        "eq_mid": hex_rgb("#7c3ef2"),
        "eq_hi": hex_rgb("#f02c96"),
        "eq_peak": hex_rgb("#e8f6ff"),
        "booth_trim": hex_rgb("#2ce8ff"),
        "booth_trim2": hex_rgb("#ff3eb0"),
        "strobe": hex_rgb("#cceeff"),
        "rim": hex_rgb("#4cd8f8"),
        "crowd_rim": hex_rgb("#f03ea8"),
        "amb_sky": np.array([0.16, 0.18, 0.30], F32),
        "amb_gnd": np.array([0.06, 0.05, 0.11], F32),
    },
    "cyberpunk": {
        "sky_top": hex_rgb("#040210"),
        "sky_bot": hex_rgb("#18062a"),
        "haze": hex_rgb("#380b58"),
        "floor_base": hex_rgb("#080513"),
        "grid": hex_rgb("#9626a6"),
        "laser_l": hex_rgb("#2cecff"),
        "laser_r": hex_rgb("#ff40d0"),
        "laser_c": hex_rgb("#ffb426"),
        "eq_lo": hex_rgb("#18d8f5"),
        "eq_mid": hex_rgb("#ee32be"),
        "eq_hi": hex_rgb("#ffbe30"),
        "eq_peak": hex_rgb("#fff4cc"),
        "booth_trim": hex_rgb("#ff46cc"),
        "booth_trim2": hex_rgb("#2cecff"),
        "strobe": hex_rgb("#f6dcff"),
        "rim": hex_rgb("#f864d8"),
        "crowd_rim": hex_rgb("#2cecff"),
        "amb_sky": np.array([0.19, 0.13, 0.32], F32),
        "amb_gnd": np.array([0.08, 0.04, 0.13], F32),
    },
    "sunset_fest": {
        "sky_top": hex_rgb("#0b0620"),
        "sky_bot": hex_rgb("#4a1532"),
        "haze": hex_rgb("#9c342e"),
        "floor_base": hex_rgb("#0e0814"),
        "grid": hex_rgb("#b04c36"),
        "laser_l": hex_rgb("#ff962e"),
        "laser_r": hex_rgb("#24e8da"),
        "laser_c": hex_rgb("#ff427e"),
        "eq_lo": hex_rgb("#20d6ca"),
        "eq_mid": hex_rgb("#ee4278"),
        "eq_hi": hex_rgb("#ffbc38"),
        "eq_peak": hex_rgb("#fff2d6"),
        "booth_trim": hex_rgb("#ff9c38"),
        "booth_trim2": hex_rgb("#2ee6da"),
        "strobe": hex_rgb("#ffe6c4"),
        "rim": hex_rgb("#ffa852"),
        "crowd_rim": hex_rgb("#f25a7c"),
        "amb_sky": np.array([0.24, 0.14, 0.24], F32),
        "amb_gnd": np.array([0.11, 0.05, 0.08], F32),
    },
}

_SHOW_ACCENTS = (
    (
        hex_rgb("#00e4ff"), hex_rgb("#ff2a98"), hex_rgb("#3cf280"),
        hex_rgb("#00b8f0"), hex_rgb("#7c3ef2"), hex_rgb("#f02c96"),
        hex_rgb("#2ce8ff"), hex_rgb("#ff3eb0"), hex_rgb("#1f0f3d"), hex_rgb("#f03ea8"),
    ),
    (
        hex_rgb("#2cf89c"), hex_rgb("#5e64ff"), hex_rgb("#00e8ff"),
        hex_rgb("#18d888"), hex_rgb("#2294ff"), hex_rgb("#9a4eff"),
        hex_rgb("#2cf89c"), hex_rgb("#6874ff"), hex_rgb("#0c243a"), hex_rgb("#28e8a8"),
    ),
    (
        hex_rgb("#ffaa2e"), hex_rgb("#e838ff"), hex_rgb("#2ef0e8"),
        hex_rgb("#26dcd4"), hex_rgb("#d23eff"), hex_rgb("#ffb430"),
        hex_rgb("#ffaa32"), hex_rgb("#e842ff"), hex_rgb("#381236"), hex_rgb("#ff7854"),
    ),
    (
        hex_rgb("#ff3062"), hex_rgb("#28ecff"), hex_rgb("#ffe048"),
        hex_rgb("#20d0f5"), hex_rgb("#ff2e74"), hex_rgb("#ff8a30"),
        hex_rgb("#28ecff"), hex_rgb("#ff3868"), hex_rgb("#360b24"), hex_rgb("#ff3a70"),
    ),
    (
        hex_rgb("#a858ff"), hex_rgb("#38ffd0"), hex_rgb("#ff54b8"),
        hex_rgb("#32e8c4"), hex_rgb("#7852ff"), hex_rgb("#ff52c0"),
        hex_rgb("#b064ff"), hex_rgb("#38ffd0"), hex_rgb("#220e44"), hex_rgb("#64f4dc"),
    ),
)
_ACCENT_KEYS = (
    "laser_l", "laser_r", "laser_c",
    "eq_lo", "eq_mid", "eq_hi",
    "booth_trim", "booth_trim2", "haze", "crowd_rim",
)

_LASER_MODES = ("fan_sweep", "crisscross_cage", "tunnel_cones", "strobe_chase", "liquid_sky")
_CROWD_MODES = ("beat_sync", "stadium_wave", "ripple_out", "drop_frenzy")

_C_WHITE = np.array([1.0, 1.0, 1.0], F32)
_C_CHROME = np.array([0.78, 0.82, 0.90], F32)
_C_TRUSS = np.array([0.22, 0.25, 0.34], F32)
_C_TRUSS_HI = np.array([0.34, 0.38, 0.50], F32)
_C_VU_G = np.array([0.12, 0.92, 0.42], F32)
_C_VU_Y = np.array([0.96, 0.82, 0.14], F32)
_C_VU_R = np.array([0.98, 0.20, 0.30], F32)
_C_PLINTH_RIM = np.array([0.16, 0.18, 0.25], F32)
_C_VINYL_BASE = np.array([0.04, 0.045, 0.075], F32)
_C_VINYL_GRV = np.array([0.06, 0.07, 0.11], F32)
_C_MIXER_BG = np.array([0.075, 0.085, 0.14], F32)
_C_MIXER_DIM = np.array([0.035, 0.05, 0.07], F32)
_C_MIXER_KNOB = np.array([0.14, 0.16, 0.22], F32)
_C_MIXER_SLOT = np.array([0.02, 0.02, 0.04], F32)
_C_SIL_DARK = np.array([0.020, 0.018, 0.044], F32)
_C_SPK_DISH = np.array([0.05, 0.06, 0.10], F32)
_C_SPK_RIB = np.array([0.09, 0.105, 0.16], F32)
_C_SPK_CAP = np.array([0.24, 0.28, 0.40], F32)
_C_ARCH_LGT = np.array([0.72, 0.76, 0.90], F32)
_C_EQ_LGT = np.array([0.22, 0.22, 0.28], F32)
_C_EQ_SKY = np.array([0.08, 0.08, 0.12], F32)
_C_EQ_GND = np.array([0.04, 0.04, 0.06], F32)
_STAGE_DIR = normalize3(np.array([0.0, 0.16, -1.0], F32))
_ARCH_LIGHT_DIR = normalize3(np.array([0.28, 0.80, 0.54], F32))
_GEMMA_LIGHT_DIR = normalize3(np.array([-0.36, 0.66, 0.66], F32))

# Sunset festival open-air stars high above the truss
_FEST_RNG = np.random.default_rng(7070)
_FEST_STAR_DIRS = normalize3(
    np.column_stack(
        (
            _FEST_RNG.uniform(-1.0, 1.0, 48),
            _FEST_RNG.uniform(0.24, 0.92, 48),
            _FEST_RNG.uniform(-1.0, 1.0, 48),
        )
    ).astype(F32)
)
_FEST_STAR_PH = _FEST_RNG.uniform(0.0, math.tau, 48).astype(F32)

# Unit cube topology (strictly CCW outward-facing triangles)
_BOX_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],  # 0 back-bot-left
        [+1.0, -1.0, -1.0],  # 1 back-bot-right
        [+1.0, +1.0, -1.0],  # 2 back-top-right
        [-1.0, +1.0, -1.0],  # 3 back-top-left
        [-1.0, -1.0, +1.0],  # 4 front-bot-left
        [+1.0, -1.0, +1.0],  # 5 front-bot-right
        [+1.0, +1.0, +1.0],  # 6 front-top-right
        [-1.0, +1.0, +1.0],  # 7 front-top-left
    ],
    dtype=F32,
)
_BOX_FACE_TRIS = (
    ([4, 5, 6], [4, 6, 7]),  # 0: +Z front
    ([1, 0, 3], [1, 3, 2]),  # 1: -Z back
    ([7, 6, 2], [7, 2, 3]),  # 2: +Y top
    ([0, 1, 5], [0, 5, 4]),  # 3: -Y bottom
    ([5, 1, 2], [5, 2, 6]),  # 4: +X right
    ([0, 4, 7], [0, 7, 3]),  # 5: -X left
)
# Curved LED EQ wall panels: front-facing 2-tri tiles flush on the dark monoliths (4x fewer tris than 8-tri bricks!)
_EQ_TILE_CORNERS = _BOX_CORNERS[4:8].copy()
_EQ_TILE_TRIS = np.array([[0, 1, 2], [0, 2, 3]], dtype=I32)

# Camera labels for subtle overlay
_CAM_LABELS = (
    "CAM 1 · FRONT HERO",
    "CAM 2 · BOOTH POV",
    "CAM 3 · STAGE CRANE",
    "CAM 4 · DECK CLOSE-UP",
    "CAM 5 · RAFTERS AERIAL",
)

# Architectural coordinates (meters, right-handed Y-up)
_STAGE_Y = 0.45
_BOOTH_TOP_Y = 1.24
_DECK_Y = 1.275
_DECK_Z = 0.56
_DECK_X = 0.88
_GEMMA_Y = 0.22
_GEMMA_Z = -0.34
_GEMMA_SCALE = 1.26

_SPK_SPECS = (
    (-3.08, _STAGE_Y, 0.28, +0.28, -1.0),
    (+3.08, _STAGE_Y, 0.28, -0.28, +1.0),
)
_EQ_N = 16
_EQ_SEGMENTS = 10
_EQ_FRACS = ((np.arange(_EQ_SEGMENTS, dtype=F32) + F32(0.5)) / F32(_EQ_SEGMENTS))

# Precomputed booth front & stage trim endpoints
_BOOTH_TRIM_A = np.array(
    [
        [-1.58, _BOOTH_TOP_Y, 1.06],
        [-1.44, _STAGE_Y + 0.03, 1.00],
        [-1.58, _BOOTH_TOP_Y, 0.06],
        [-1.58, _BOOTH_TOP_Y, 0.06],
        [+1.58, _BOOTH_TOP_Y, 0.06],
        [-4.65, _STAGE_Y, 1.66],
        [-4.25, 0.22, 1.96],
        # Front LED waveform screen corner brackets
        [-1.38, 1.12, 1.065],
        [+1.38, 1.12, 1.065],
        [-1.38, 0.58, 1.065],
        [+1.38, 0.58, 1.065],
    ],
    dtype=F32,
)
_BOOTH_TRIM_B = np.array(
    [
        [+1.58, _BOOTH_TOP_Y, 1.06],
        [+1.44, _STAGE_Y + 0.03, 1.00],
        [+1.58, _BOOTH_TOP_Y, 0.06],
        [-1.58, _BOOTH_TOP_Y, 1.06],
        [+1.58, _BOOTH_TOP_Y, 1.06],
        [+4.65, _STAGE_Y, 1.66],
        [+4.25, 0.22, 1.96],
        [-1.38, 0.58, 1.065],
        [+1.38, 0.58, 1.065],
        [-1.12, 0.58, 1.065],
        [+1.12, 0.58, 1.065],
    ],
    dtype=F32,
)
_STAGE_LED_X = np.linspace(-4.1, 4.1, 16, dtype=F32)
_STAGE_LED_PTS = np.column_stack(
    (
        _STAGE_LED_X,
        np.full(16, F32(_STAGE_Y - 0.03), F32),
        np.full(16, F32(1.67), F32),
    )
)
_WF_N = 32
_WF_X = np.linspace(-1.32, 1.32, _WF_N, dtype=F32)
_WF_Z = np.full(_WF_N, F32(1.085), F32)
_WF_U = np.linspace(0.0, 1.0, _WF_N - 1, dtype=F32)[:, None]


# -----------------------------------------------------------------------------
# Fast Vectorized 3D Line & Strip-Oriented Volumetric Beam Rasterizers
# -----------------------------------------------------------------------------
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
    width2: bool = False,
    halo: float = 0.0,
) -> None:
    """Fully vectorized batched 3D line rasterizer (replaces 300+ Python loop calls/frame)."""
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

    ca = az < nr
    if ca.any():
        t = (nr - az[ca]) / np.maximum(bz[ca] - az[ca], F32(1e-6))
        ax, ay, az = ax.copy(), ay.copy(), az.copy()
        ax[ca] = ax[ca] + t * (bx[ca] - ax[ca])
        ay[ca] = ay[ca] + t * (by[ca] - ay[ca])
        az[ca] = nr
    cb = bz < nr
    if cb.any():
        t = (nr - bz[cb]) / np.maximum(az[cb] - bz[cb], F32(1e-6))
        bx, by, bz = bx.copy(), by.copy(), bz.copy()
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

    pad = F32(2.0 if (width2 or halo > 0.0) else 1.0)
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
    # Exact clipped DDA step count: hits every pixel along major axis exactly once (zero beading!)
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
        front = z < zflat[lin] + F32(0.16)
        if not front.any():
            return
        if not front.all():
            fi = np.flatnonzero(front)
            lin, z, sid = lin[fi], z[fi], sid[fi]
            ix, iy = ix[fi], iy[fi]

    cols = c_arr[sid]
    if additive:
        np.add.at(rgb_flat, lin, cols)
        if halo > 0.0:
            # Soft perpendicular 2-neighbor glow (avoids double-stacking along the line axis!)
            is_h = np.abs(dx[sid]) >= np.abs(dy[sid])
            h_col = cols * F32(halo)
            for sgn in (-1, 1):
                nx = np.where(is_h, ix, ix + sgn)
                ny = np.where(is_h, iy + sgn, iy)
                ok = (nx >= 0) & (nx < W) & (ny >= 0) & (ny < H)
                if ok.any():
                    oi = np.flatnonzero(ok)
                    nlin = ny[oi] * W + nx[oi]
                    if depth_test:
                        fk = z[oi] < zflat[nlin] + F32(0.24)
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
        # Opaque Z-buffered write (supports 2px width for sleek crowd arms & tonearms)
        if width2:
            # Expand to 2x1 horizontal neighbor for continuous bold strokes
            nx = np.minimum(ix + 1, W - 1)
            lin2 = iy * W + nx
            if depth_test:
                f2 = z < zflat[lin2] + F32(0.16)
                if f2.any():
                    fi2 = np.flatnonzero(f2)
                    l2 = lin2[fi2]
                    rgb_flat[l2] = cols[fi2]
                    zflat[l2] = z[fi2]
                    mat_flat[l2] = U8(mat_id)
            else:
                rgb_flat[lin2] = cols
                zflat[lin2] = z
                mat_flat[lin2] = U8(mat_id)
        rgb_flat[lin] = cols
        zflat[lin] = z
        mat_flat[lin] = U8(mat_id)


def _draw_volumetric_beam_fast(
    fb: FrameBuffer3D,
    cam: Camera3D,
    origin: np.ndarray,
    target: np.ndarray,
    r_start: float,
    r_end: float,
    color: np.ndarray,
    intensity: float,
    *,
    with_core: bool = True,
    mat_id: int = MAT_GLOW,
) -> None:
    """Strip-oriented volumetric 3D laser beam + fused crisp inner core (~8x faster than full-bbox)."""
    if intensity <= 0.02:
        return
    ax, ay, az = cam.world_to_cam(origin)
    bx, by, bz = cam.world_to_cam(target)
    za, zb = float(az), float(bz)
    nr = float(cam.near)
    if za <= nr and zb <= nr:
        return
    xa, ya = float(ax), float(ay)
    xb, yb = float(bx), float(by)
    ra, rb = max(float(r_start), 0.02), max(float(r_end), 0.02)
    u0, u1 = 0.0, 1.0
    if za < nr:
        s = (nr - za) / max(zb - za, 1e-6)
        xa, ya, za = xa + s * (xb - xa), ya + s * (yb - ya), nr
        ra = ra + s * (rb - ra)
        u0 = s
    elif zb < nr:
        s = (nr - zb) / max(za - zb, 1e-6)
        xb, yb, zb = xb + s * (xa - xb), yb + s * (ya - yb), nr
        rb = rb + s * (ra - rb)
        u1 = 1.0 - s

    W, H = fb.W, fb.H
    f, cx, cy = float(cam.f), float(cam.cx), float(cam.cy)
    sxa, sya = cx + f * xa / za, cy - f * ya / za
    sxb, syb = cx + f * xb / zb, cy - f * yb / zb
    rpa = min(ra * f / za, float(max(W, H)) * 0.45)
    rpb = min(rb * f / zb, float(max(W, H)) * 0.45)

    x0 = max(0, int(math.floor(min(sxa - rpa, sxb - rpb))))
    x1 = min(W - 1, int(math.ceil(max(sxa + rpa, sxb + rpb))))
    y0 = max(0, int(math.floor(min(sya - rpa, syb - rpb))))
    y1 = min(H - 1, int(math.ceil(max(sya + rpa, syb + rpb))))
    if x1 < x0 or y1 < y0:
        return

    dx = sxb - sxa
    dy = syb - sya
    len2 = max(dx * dx + dy * dy, 1e-4)
    inv_len = 1.0 / math.sqrt(len2)
    bbox_area = (x1 - x0 + 1) * (y1 - y0 + 1)
    max_r = max(rpa, rpb)

    # Choose tight centerline-oriented strip whenever diagonal bbox wastes pixels!
    use_y_strip = abs(dy) >= abs(dx)
    if bbox_area > 700 and max_r < 28.0:
        if use_y_strip:
            ny = y1 - y0 + 1
            ys_1d = np.arange(y0, y1 + 1, dtype=F32) + F32(0.5)
            slope = dx / (dy if abs(dy) > 1e-4 else 1e-4)
            sec = min(math.sqrt(1.0 + slope * slope), 3.0)
            xc_row = F32(sxa) + (ys_1d - F32(sya)) * F32(slope)
            hw_max = min(int(math.ceil(max_r * sec)) + 1, 34)
            offs = np.arange(-hw_max, hw_max + 1, dtype=I32)[None, :]
            ix = np.rint(xc_row).astype(I32)[:, None] + offs
            # y0..y1 is already clamped to [0, H-1], so only check x bounds!
            inb = (ix >= 0) & (ix < W)
            if not inb.any():
                return
            ry_i, rx_i = np.nonzero(inb)
            iy_v = ry_i.astype(I32) + I32(y0)
            ix_v = ix[ry_i, rx_i]
        else:
            xs_1d = np.arange(x0, x1 + 1, dtype=F32) + F32(0.5)
            slope = dy / (dx if abs(dx) > 1e-4 else 1e-4)
            sec = min(math.sqrt(1.0 + slope * slope), 3.0)
            yc_col = F32(sya) + (xs_1d - F32(sxa)) * F32(slope)
            hw_max = min(int(math.ceil(max_r * sec)) + 1, 34)
            offs = np.arange(-hw_max, hw_max + 1, dtype=I32)[:, None]
            iy = np.rint(yc_col).astype(I32)[None, :] + offs
            # x0..x1 is already clamped to [0, W-1], so only check y bounds!
            inb = (iy >= 0) & (iy < H)
            if not inb.any():
                return
            ry_i, rx_i = np.nonzero(inb)
            ix_v = rx_i.astype(I32) + I32(x0)
            iy_v = iy[ry_i, rx_i]
    else:
        ys_g, xs_g = np.mgrid[y0 : y1 + 1, x0 : x1 + 1]
        iy_v = ys_g.ravel().astype(I32)
        ix_v = xs_g.ravel().astype(I32)

    xs = ix_v.astype(F32) + F32(0.5)
    ys = iy_v.astype(F32) + F32(0.5)
    dx_p = xs - F32(sxa)
    dy_p = ys - F32(sya)
    u = (dx_p * F32(dx) + dy_p * F32(dy)) * F32(1.0 / len2)
    dist = np.abs(dx_p * F32(dy) - dy_p * F32(dx)) * F32(inv_len)
    r_loc = np.maximum(F32(rpa) + u * F32(rpb - rpa), F32(0.85))
    # Single fused mask pass instead of 3 sequential masks!
    inside = (u >= F32(0.0)) & (u <= F32(1.0)) & (dist < r_loc)
    if not inside.any():
        return

    u_i = u[inside]
    dist_i = dist[inside]
    rn_i = dist_i / r_loc[inside]
    ix_i = ix_v[inside]
    iy_i = iy_v[inside]

    iz = (F32(1.0) - u_i) * F32(1.0 / za) + u_i * F32(1.0 / zb)
    z = F32(1.0) / np.maximum(iz, F32(1e-6))
    z_sub = fb.zbuf[iy_i, ix_i]

    r_world = F32(ra) + u_i * F32(rb - ra)
    df = np.clip((z_sub - (z - r_world * F32(0.6))) / np.maximum(r_world * F32(1.6), F32(0.35)), F32(0.0), F32(1.0))

    # Smooth algebraic radial falloff (avoids sqrt/pow!)
    q = F32(1.0) - rn_i * rn_i
    radial = q * q
    u_orig = F32(u0) + u_i * F32(u1 - u0)
    axial = (F32(1.0) - F32(0.64) * u_orig) * np.minimum(u_orig * F32(8.0) + F32(0.25), F32(1.0))
    w = radial * axial * df * F32(intensity)

    # Fused razor-sharp inner laser core (replaces separate draw_line_3d pass!)
    if with_core:
        core_cov = np.clip(F32(1.0) - dist_i * F32(1.05), F32(0.0), F32(1.0)) * (z < z_sub + F32(0.16))
        active = (w > F32(0.012)) | (core_cov > F32(0.04))
    else:
        core_cov = None
        active = w > F32(0.012)

    if not active.any():
        return
    if not active.all():
        ia = np.flatnonzero(active)
        iy_i, ix_i, w = iy_i[ia], ix_i[ia], w[ia]
        if core_cov is not None:
            core_cov = core_cov[ia]

    add_rgb = color[None, :] * w[:, None]
    if core_cov is not None:
        c_gain = (core_cov * F32(intensity))[:, None]
        add_rgb = add_rgb + (color * F32(0.66) + _C_WHITE * F32(0.18))[None, :] * c_gain
    fb.rgb[iy_i, ix_i] += add_rgb
    bright = w > F32(0.26)
    if core_cov is not None:
        bright = bright | (core_cov > F32(0.45))
    if bright.any():
        fb.matbuf[iy_i[bright], ix_i[bright]] = U8(mat_id)


# -----------------------------------------------------------------------------
# Compact Mesh Builder & Precomputed Static Club Geometry (Hidden Faces Pruned!)
# -----------------------------------------------------------------------------
class _MeshBuilder:
    """Lightweight helper to pack static 3D boxes/prisms into contiguous arrays."""

    def __init__(self) -> None:
        self._verts: list[np.ndarray] = []
        self._tris: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._mats: list[np.ndarray] = []
        self._vcount = 0

    def add_box(
        self,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        color,
        yaw: float = 0.0,
        mat: int = MAT_METAL,
        top_scale_x: float = 1.0,
        top_scale_z: float = 1.0,
        face_tint: Sequence[float] | None = None,
        skip_faces: tuple[int, ...] = (3,),  # skip -Y floor-resting bottom face by default!
    ) -> None:
        v = _BOX_CORNERS.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if top_scale_x != 1.0 or top_scale_z != 1.0:
            top = v[:, 1] > F32(0.0)
            v[top, 0] *= F32(top_scale_x)
            v[top, 2] *= F32(top_scale_z)
        if abs(yaw) > 1e-6:
            cyw, syw = F32(math.cos(yaw)), F32(math.sin(yaw))
            vx = v[:, 0] * cyw + v[:, 2] * syw
            vz = -v[:, 0] * syw + v[:, 2] * cyw
            v[:, 0] = vx
            v[:, 2] = vz
        v[:, 0] += F32(cx)
        v[:, 1] += F32(cy)
        v[:, 2] += F32(cz)

        base = self._vcount
        c = v3(color)
        tris_l = []
        cols_l = []
        for fi in range(6):
            if fi in skip_faces:
                continue
            t0, t1 = _BOX_FACE_TRIS[fi]
            tris_l.append(t0)
            tris_l.append(t1)
            fc = c * F32(face_tint[fi]) if face_tint is not None else c
            cols_l.append(fc)
            cols_l.append(fc)
        if not tris_l:
            return
        self._verts.append(v)
        self._tris.append(np.array(tris_l, I32) + I32(base))
        self._cols.append(np.array(cols_l, F32))
        self._mats.append(np.full(len(tris_l), int(mat), U8))
        self._vcount += 8

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self._verts, axis=0).astype(F32),
            np.concatenate(self._tris, axis=0).astype(I32),
            np.concatenate(self._cols, axis=0).astype(F32),
            np.concatenate(self._mats, axis=0).astype(U8),
        )


def _rot_y_vec(x: float, y: float, z: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x * c + z * s, y, -x * s + z * c], F32)


def _rot_y_mat(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def _build_club_geometry():
    """Precompute static 3D club architecture, pre-baked EQ brick bank, speakers & truss rig."""
    mb = _MeshBuilder()
    stage_col = np.array([0.075, 0.08, 0.13], F32)
    step_col = np.array([0.06, 0.065, 0.11], F32)
    booth_col = np.array([0.085, 0.095, 0.155], F32)
    plinth_col = np.array([0.12, 0.135, 0.20], F32)
    spk_col = np.array([0.08, 0.09, 0.145], F32)
    mon_col = np.array([0.10, 0.11, 0.17], F32)
    eq_frame = np.array([0.045, 0.05, 0.085], F32)
    pillar_col = np.array([0.065, 0.07, 0.12], F32)

    # 1. Raised Stage Riser & Front Step
    mb.add_box(0.0, _STAGE_Y * 0.5, -0.88, 4.65, _STAGE_Y * 0.5, 2.52, stage_col,
               face_tint=(0.95, 0.75, 1.25, 0.5, 0.9, 0.9))
    mb.add_box(0.0, 0.11, 1.79, 4.25, 0.11, 0.16, step_col,
               face_tint=(1.0, 0.7, 1.2, 0.5, 0.9, 0.9))

    # 2. Beveled DJ Booth Console (cantilevered slightly wider at deck top)
    booth_h = _BOOTH_TOP_Y - _STAGE_Y
    mb.add_box(0.0, _STAGE_Y + booth_h * 0.5, 0.56, 1.44, booth_h * 0.5, 0.44, booth_col,
               top_scale_x=1.10, top_scale_z=1.12,
               face_tint=(0.88, 0.85, 1.28, 0.4, 1.05, 1.05))
    # Recessed dark front LED waveform screen backing (front + sides only)
    mb.add_box(0.0, 0.85, 1.035, 1.38, 0.27, 0.03, np.array([0.018, 0.022, 0.046], F32), skip_faces=(1, 3))
    # Twin Turntable Plinths + Center Mixer Chassis
    for sx in (-_DECK_X, +_DECK_X):
        mb.add_box(sx, _BOOTH_TOP_Y + 0.017, _DECK_Z, 0.46, 0.017, 0.41, plinth_col,
                   face_tint=(1.0, 0.9, 1.25, 0.5, 1.0, 1.0))
    mb.add_box(0.0, _BOOTH_TOP_Y + 0.019, _DECK_Z, 0.34, 0.019, 0.39, np.array([0.10, 0.115, 0.175], F32),
               face_tint=(1.0, 0.9, 1.25, 0.5, 1.0, 1.0))

    # Flanking DJ booth monitor speakers angled inward toward Gemma
    for side in (-1.0, 1.0):
        mb.add_box(side * 1.98, _STAGE_Y + 0.42, 0.02, 0.055, 0.42, 0.055, pillar_col)
        mb.add_box(side * 1.98, _STAGE_Y + 0.94, 0.02, 0.19, 0.22, 0.19, mon_col, yaw=-side * 0.56,
                   face_tint=(1.1, 0.8, 1.2, 0.6, 0.95, 0.95))

    # 3. Flanking Angled 3D Bass Subwoofer Speaker Stacks
    for sx, sy, sz, syaw, _ in _SPK_SPECS:
        mb.add_box(sx, sy + 0.68, sz, 0.64, 0.68, 0.52, spk_col, yaw=syaw,
                   face_tint=(0.95, 0.72, 1.25, 0.5, 0.95, 0.95))
        mb.add_box(sx, sy + 1.96, sz, 0.58, 0.56, 0.46, spk_col, yaw=syaw,
                   face_tint=(1.00, 0.75, 1.30, 0.5, 0.95, 0.95))
        mb.add_box(sx, sy + 2.66, sz, 0.52, 0.14, 0.38, plinth_col, yaw=syaw)

    # 4. Curved 16-Band EQ Wall Backing Monoliths + Pre-baked 16x10 LED Panel Tiles (2 tris/tile -> 4x fewer tris!)
    eq_verts_list: list[np.ndarray] = []
    eq_tris_list: list[np.ndarray] = []
    eq_band_of_tri: list[int] = []
    eq_seg_of_tri: list[int] = []
    eq_center_dim_of_tri: list[float] = []
    eq_vc = 0

    y_base = _STAGE_Y + 0.14
    seg_step = 0.365
    seg_hy = 0.130

    for i in range(_EQ_N):
        u = (i - (_EQ_N - 1) * 0.5) / ((_EQ_N - 1) * 0.5)
        ex = u * 4.25
        ez = -3.02 + 0.78 * (u * u)
        eyaw = -u * 0.24
        mb.add_box(ex, _STAGE_Y + 1.96, ez - 0.08, 0.21, 1.96, 0.14, eq_frame, yaw=eyaw,
                   face_tint=(0.85, 0.70, 1.10, 0.4, 0.90, 0.90), skip_faces=(1, 3, 4, 5))

        cyw, syw = F32(math.cos(eyaw)), F32(math.sin(eyaw))
        in_gemma_x = abs(u) < 0.26

        for k in range(_EQ_SEGMENTS):
            yc = y_base + k * seg_step + seg_hy
            v = _EQ_TILE_CORNERS.copy()
            v[:, 0] *= F32(0.172)
            v[:, 1] *= F32(seg_hy)
            v[:, 2] *= F32(0.115)
            vx = v[:, 0] * cyw + v[:, 2] * syw
            vz = -v[:, 0] * syw + v[:, 2] * cyw
            v[:, 0] = vx + F32(ex)
            v[:, 1] += F32(yc)
            v[:, 2] = vz + F32(ez + 0.03)

            eq_verts_list.append(v)
            eq_tris_list.append(_EQ_TILE_TRIS + I32(eq_vc))
            dim = 0.20 if (in_gemma_x and 1.25 <= yc <= 2.90) else (0.52 if (abs(u) < 0.34 and 1.35 <= yc <= 2.75) else 1.0)
            eq_band_of_tri.extend((i, i))
            eq_seg_of_tri.extend((k, k))
            eq_center_dim_of_tri.extend((dim, dim))
            eq_vc += 4

    eq_bank = (
        np.concatenate(eq_verts_list, axis=0).astype(F32),
        np.concatenate(eq_tris_list, axis=0).astype(I32),
        np.array(eq_band_of_tri, dtype=I32),
        np.array(eq_seg_of_tri, dtype=I32),
        np.array(eq_center_dim_of_tri, dtype=F32),
    )

    # 5. Club Structural Side Pillars
    for side in (-1.0, 1.0):
        for pz in (-2.55, 2.65, 7.60):
            px_c = side * (4.75 if pz < 0 else 5.45)
            mb.add_box(px_c, 2.45, pz, 0.18, 2.45, 0.18, pillar_col,
                       face_tint=(0.95, 0.85, 1.1, 0.5, 1.0, 1.0))

    static_mesh = mb.build()

    # 6. Overhead 3D Steel Lighting Truss Rig
    truss_a: list[list[float]] = []
    truss_b: list[list[float]] = []

    def add_truss_span(p0, p1, half_h=0.16, half_d=0.14, bays=7):
        a = np.asarray(p0, F32)
        b = np.asarray(p1, F32)
        d = b - a
        perp = np.array([0.0, 0.0, half_d], F32) if abs(float(d[0])) >= abs(float(d[2])) else np.array([half_d, 0.0, 0.0], F32)
        up = np.array([0.0, half_h, 0.0], F32)
        for s_u in (-1.0, 1.0):
            for s_p in (-1.0, 1.0):
                off = up * F32(s_u) + perp * F32(s_p)
                truss_a.append((a + off).tolist())
                truss_b.append((b + off).tolist())
        for k in range(bays):
            q0 = a + d * F32(k / bays)
            q1 = a + d * F32((k + 1) / bays)
            if k % 2 == 0:
                truss_a.append((q0 - up + perp).tolist())
                truss_b.append((q1 + up + perp).tolist())
            else:
                truss_a.append((q0 + up + perp).tolist())
                truss_b.append((q1 - up + perp).tolist())

    add_truss_span((-4.8, 4.58, -1.65), (+4.8, 4.58, -1.65), bays=8)
    add_truss_span((-5.5, 4.95, 2.65), (+5.5, 4.95, 2.65), bays=8)
    add_truss_span((-5.5, 4.95, 7.60), (+5.5, 4.95, 7.60), bays=6)
    add_truss_span((-4.85, 4.78, -2.55), (-5.45, 4.95, 7.60), bays=6)
    add_truss_span((+4.85, 4.78, -2.55), (+5.45, 4.95, 7.60), bays=6)

    truss_segs = (
        np.array(truss_a, dtype=F32),
        np.array(truss_b, dtype=F32),
    )

    # 7. Precomputed speaker stack frame data (rotation matrices, plane normals, corner points & trims!)
    spk_precomp = []
    for sx, sy, sz, syaw, side in _SPK_SPECS:
        R = _rot_y_mat(syaw)
        base_c = np.array([sx, sy, sz], F32)
        # Front-face normal in world space = R @ (0, 0, 1)
        fwd_w = R[:, 2].copy()
        right_w = R[:, 0].copy()
        # Local corners of front woofer plane (covering both lower and upper cones)
        local_corners = np.array(
            [
                [-0.64, 0.04, 0.545],
                [+0.64, 0.04, 0.545],
                [+0.64, 2.54, 0.545],
                [-0.64, 2.54, 0.545],
            ],
            F32,
        )
        world_corners = base_c[None, :] + (local_corners @ R.T)
        # Neon vertical & divider trims on speaker front
        ta = np.array(
            [
                base_c + _rot_y_vec(-0.63, 0.04, 0.535, syaw),
                base_c + _rot_y_vec(+0.63, 0.04, 0.535, syaw),
                base_c + _rot_y_vec(-0.60, 1.38, 0.535, syaw),
            ],
            F32,
        )
        tb = np.array(
            [
                base_c + _rot_y_vec(-0.63, 2.52, 0.535, syaw),
                base_c + _rot_y_vec(+0.63, 2.52, 0.535, syaw),
                base_c + _rot_y_vec(+0.60, 1.38, 0.535, syaw),
            ],
            F32,
        )
        spk_precomp.append((base_c, R, fwd_w, right_w, world_corners, ta, tb, side))

    # 8. Precomputed 20-gon unit ring for 3D kick shockwaves
    ang = np.linspace(0.0, math.tau, 21, dtype=F32)
    ring_xy = np.stack((np.cos(ang), np.sin(ang)), axis=-1)

    return static_mesh, eq_bank, truss_segs, ring_xy, tuple(spk_precomp)


_STATIC_MESH, _EQ_BANK, _TRUSS_SEGS, _RING_XY, _SPK_PRECOMP = _build_club_geometry()


# -----------------------------------------------------------------------------
# RaveScene (Procedural Multi-Cam 3D Club Show)
# -----------------------------------------------------------------------------
class RaveScene(Scene):
    key = "rave"
    title = "DJ Gemma-chan Rave"
    subtitle = "3D club booth, multi-cam decks & breakbeat rave"
    default_genre = "jungle"
    kind = "pixels"
    ramp = "classic"
    bgfill = 0.28
    gamma = 0.90
    floor = 0.055
    edges = False
    variants = ("warehouse", "cyberpunk", "sunset_fest", "booth_pov", "stage_orbit")
    variant_labels = (
        "Warehouse · Multi-Cam",
        "Cyberpunk · Multi-Cam",
        "Sunset Fest · Multi-Cam",
        "Booth POV · Decks",
        "Stage Orbit · 3D Crane",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._fb: FrameBuffer3D | None = None
        self._held = None
        self._cam = Camera3D(pos=(0.0, 2.28, 4.55), target=(0.0, 1.58, -0.25), fov_deg=52.0)

        # Animation & audio-reactive state
        self._vinyl_angle: float = 0.0
        self._laser_snap: float = 0.0
        self._laser_seed: float = 0.35
        self._last_snare_hits: int = -1
        self._last_kick_hits: int = -1
        self._shock_phase: float = 1.4
        self._wink_timer: float = 0.0
        self._blink_timer: float = 2.6
        self._strobe_env: float = 0.0
        self._hand_fader: float = 0.0
        self._hype_arm: float = 0.0
        self._energy_bar: float = 0.45
        self._energy_high: bool = False
        self._drop_flash: float = 0.0
        self._was_drop: bool = False
        self._was_breakdown: bool = False
        self._was_mix_in: bool = False
        self._cam_shake: float = 0.0
        self._scratch_flash: float = 0.0

        # ---- Seeded Procedural Show, Camera, Lighting & DJ Director State ----
        self._last_bar: int = -1
        self._last_track: int = -1
        self._last_section: str = ""
        self._shot_bar_start: int = 0
        self._shot_bar_len: int = 5
        self._shot_t: float = 0.0
        self._shot_dur: float = 7.5

        self._cam_idx: int = 0
        self._shot_side: float = 1.0
        self._shot_fov: float = 52.0
        self._shot_dutch: float = 0.0
        self._shot_dolly_dir: float = 1.0
        self._shot_dolly_spd: float = 0.35
        self._shot_ang0: float = 0.38
        self._shot_elev: float = 2.65
        self._shot_push: float = 0.32

        self._orbit_ph = self.rng.uniform(0.0, math.tau, 5).astype(F32)

        self._laser_mode_idx: int = 0
        self._crowd_mode_idx: int = 0
        self._accent_cur_idx: int = 0
        self._accent_tgt_idx: int = 0
        self._accent_blend: float = 1.0
        self._pal_cache: dict[str, np.ndarray] = {}

        self._dj_pose: str = "scratch"
        self._dj_pose_bars_left: int = 3
        self._gemma_look_target: float = 0.0
        self._gemma_look_yaw: float = 0.0

        # 3D Pyro Spark / Confetti Cannon Particle Pool (max 72 active particles, < 4 KB RAM!)
        self._n_conf = 72
        self._conf_pos = np.zeros((self._n_conf, 3), F32)
        self._conf_vel = np.zeros((self._n_conf, 3), F32)
        self._conf_life = np.zeros(self._n_conf, F32)
        self._conf_max = np.ones(self._n_conf, F32)
        self._conf_col = np.ones((self._n_conf, 3), F32)
        self._conf_ph = self.rng.uniform(0.0, math.tau, self._n_conf).astype(F32)

        # Deterministic 3D bouncing crowd (46 clubbers across z = 2.35..9.6)
        rng_c = np.random.default_rng(707)
        cx_list, cz_list, ch_list, cph_list, cal_list, car_list, cgl_list = [], [], [], [], [], [], []
        row_specs = (
            (2.45, 9, 4.10, True),
            (3.45, 9, 4.45, True),
            (4.95, 10, 4.95, False),
            (6.55, 10, 5.30, False),
            (8.35, 8, 5.50, False),
        )
        for rz, cnt, half_w, part_center in row_specs:
            xs = np.linspace(-half_w, half_w, cnt)
            for bx in xs:
                x = float(bx + rng_c.uniform(-0.20, 0.20))
                if part_center and abs(x) < 0.85:
                    x = math.copysign(0.92 + abs(x) * 0.30, x if abs(x) > 1e-3 else 1.0)
                z = float(rz + rng_c.uniform(-0.22, 0.22))
                cx_list.append(x)
                cz_list.append(z)
                ch_list.append(float(rng_c.uniform(0.82, 1.04)))
                cph_list.append(float(rng_c.uniform(0.0, math.tau)))
                cal_list.append(float(rng_c.uniform(0.25, 1.0)))
                car_list.append(float(rng_c.uniform(0.25, 1.0)))
                cgl_list.append(int(rng_c.choice([0, 1, 2, 3], p=[0.38, 0.24, 0.22, 0.16])))
        self._crowd_x = np.array(cx_list, F32)
        self._crowd_z = np.array(cz_list, F32)
        self._crowd_h = np.array(ch_list, F32)
        self._crowd_ph = np.array(cph_list, F32)
        self._crowd_al = np.array(cal_list, F32)
        self._crowd_ar = np.array(car_list, F32)
        self._crowd_gl = np.array(cgl_list, I32)

        # Floating atmospheric haze dust motes (42 subtle 3D sparkles in club air)
        self._mote_pos = np.column_stack(
            (
                rng_c.uniform(-4.8, 4.8, 42),
                rng_c.uniform(0.7, 4.5, 42),
                rng_c.uniform(-2.6, 8.2, 42),
            )
        ).astype(F32)
        self._mote_ph = rng_c.uniform(0.0, math.tau, 42).astype(F32)
        self._mote_col_i = rng_c.integers(0, 3, 42)

        self._init_variant_show()

    # ------------------------------------------------------------------ lifecycle
    def _init_variant_show(self) -> None:
        vkey = self._variant_key()
        self._shot_t = 0.0
        self._accent_cur_idx = 0
        self._accent_tgt_idx = 0
        self._accent_blend = 1.0
        self._laser_mode_idx = 0
        self._crowd_mode_idx = 0
        self._dj_pose = "scratch"
        self._dj_pose_bars_left = 2
        if vkey == "booth_pov":
            self._pick_next_shot(forced_cam=1, is_drop=False, is_breakdown=False, chaos=0.2, section="")
        elif vkey == "stage_orbit":
            self._cam_idx = 2
        else:
            self._pick_next_shot(forced_cam=0, is_drop=False, is_breakdown=False, chaos=0.2, section="")

    def resize(self, w: int, h: int) -> None:
        self._held = None
        if self._fb is not None:
            self._fb.resize(max(2, h * 2), max(1, w))

    def on_variant(self) -> None:
        self._held = None
        self._last_bar = -1
        self._init_variant_show()

    def on_exit(self) -> None:
        if self._fb is not None:
            self._fb.release()
            self._fb = None
        self._held = None

    def keep_clear(self) -> tuple[int, int, int, int] | None:
        if self.w < 28 or self.h < 14:
            return None
        cx0 = int(self.w * 0.30)
        cy0 = int(self.h * 0.16)
        cw = max(12, int(self.w * 0.40))
        ch = max(6, int(self.h * 0.56))
        return (cx0, cy0, cw, ch)

    def _variant_key(self) -> str:
        return self.variants[self.variant % len(self.variants)]

    def _base_palette(self) -> dict[str, np.ndarray]:
        v = self._variant_key()
        if v == "cyberpunk":
            return _PALETTES["cyberpunk"]
        if v == "sunset_fest":
            return _PALETTES["sunset_fest"]
        if v == "stage_orbit":
            return _PALETTES["cyberpunk"]
        return _PALETTES["warehouse"]

    def _palette(self) -> dict[str, np.ndarray]:
        """Return live blended club palette incorporating per-track/section procedural accent shifts."""
        base = self._base_palette()
        vkey = self._variant_key()
        mix_amt = 0.38 if vkey == "sunset_fest" else 0.72
        a0 = _SHOW_ACCENTS[self._accent_cur_idx % len(_SHOW_ACCENTS)]
        a1 = _SHOW_ACCENTS[self._accent_tgt_idx % len(_SHOW_ACCENTS)]
        bt = F32(max(0.0, min(1.0, self._accent_blend)))
        inv_bt = F32(1.0) - bt
        m_a = F32(mix_amt)
        inv_m = F32(1.0 - mix_amt)

        out = self._pal_cache
        for k, val in base.items():
            out[k] = val
        for idx, key in enumerate(_ACCENT_KEYS):
            shifted = a0[idx] * inv_bt + a1[idx] * bt
            out[key] = (base[key] * inv_m + shifted * m_a).astype(F32)
        return out

    # ------------------------------------------------------------------ procedural show director
    def _pick_next_shot(
        self,
        *,
        forced_cam: int | None,
        is_drop: bool,
        is_breakdown: bool,
        chaos: float,
        section: str,
        break_reversed: bool = False,
    ) -> None:
        rng = self.rng
        vkey = self._variant_key()
        prev = self._cam_idx

        if forced_cam is not None:
            cam = int(forced_cam) % 5
        elif vkey == "booth_pov":
            cam = 3 if (prev == 1 and (chaos > 0.42 or rng.random() < 0.55)) else (1 if prev != 1 else 3)
        elif vkey == "stage_orbit":
            cam = 2
        else:
            weights = np.array([1.2, 1.15, 1.15, 1.15, 1.0], dtype=np.float64)
            sec_l = section.lower()
            if is_breakdown or "breakdown" in sec_l or "outro" in sec_l:
                weights = np.array([0.55, 1.45, 1.55, 0.45, 1.85], dtype=np.float64)
            elif "build" in sec_l:
                weights = np.array([1.75, 0.60, 0.70, 2.10, 0.45], dtype=np.float64)
            elif chaos > 0.54 or break_reversed:
                weights = np.array([0.85, 1.25, 0.90, 2.35, 0.75], dtype=np.float64)
            elif is_drop:
                weights = np.array([1.45, 1.25, 1.30, 1.10, 1.15], dtype=np.float64)
            if 0 <= prev < 5:
                weights[prev] *= 0.05
            probs = weights / weights.sum()
            cam = int(rng.choice(5, p=probs))

        self._cam_idx = cam
        self._held = None
        self._shot_t = 0.0

        if is_breakdown:
            self._shot_bar_len = int(rng.integers(6, 10))
            self._shot_dur = float(rng.uniform(8.5, 13.5))
        elif is_drop or chaos > 0.55:
            self._shot_bar_len = int(rng.integers(4, 7))
            self._shot_dur = float(rng.uniform(5.5, 9.5))
        else:
            self._shot_bar_len = int(rng.integers(5, 8))
            self._shot_dur = float(rng.uniform(7.0, 11.0))

        self._shot_side = -1.0 if rng.random() < 0.5 else 1.0
        self._shot_dolly_dir = -1.0 if rng.random() < 0.5 else 1.0
        self._shot_dolly_spd = float(rng.uniform(0.24, 0.46)) * (0.72 if is_breakdown else 1.0)
        self._shot_push = float(rng.uniform(0.20, 0.55)) * (1.25 if "build" in section.lower() else 1.0)
        self._shot_ang0 = float(rng.uniform(-0.82, 0.82))
        self._shot_elev = float(rng.uniform(2.55, 3.35))

        if cam == 0:
            self._shot_fov = float(rng.uniform(49.0, 55.0))
        elif cam == 1:
            self._shot_fov = float(rng.uniform(54.0, 60.0))
        elif cam == 2:
            self._shot_fov = float(rng.uniform(48.0, 54.0))
        elif cam == 3:
            if rng.random() < 0.62:
                self._shot_side = -1.0
            self._shot_fov = float(rng.uniform(43.0, 48.0))
        else:
            self._shot_fov = float(rng.uniform(54.0, 60.0))

        if is_drop and rng.random() < 0.65:
            self._shot_dutch = float(rng.uniform(0.025, 0.068)) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            self._shot_dutch = float(rng.uniform(-0.018, 0.018))

    def _pick_dj_pose(self, is_drop: bool, is_breakdown: bool, section: str, chaos: float) -> None:
        rng = self.rng
        sec_l = section.lower()
        if "build" in sec_l:
            self._dj_pose = "clap_build" if rng.random() < 0.62 else "point_hype"
            self._dj_pose_bars_left = int(rng.integers(1, 3))
        elif is_breakdown:
            self._dj_pose = "clap_build" if rng.random() < 0.45 else "scratch"
            self._dj_pose_bars_left = int(rng.integers(2, 5))
        elif is_drop:
            r = rng.random()
            if r < 0.42:
                self._dj_pose = "point_hype"
            elif r < 0.72:
                self._dj_pose = "conduct_drop"
            else:
                self._dj_pose = "scratch"
            self._dj_pose_bars_left = int(rng.integers(2, 5))
        elif chaos > 0.52:
            self._dj_pose = "scratch"
            self._dj_pose_bars_left = int(rng.integers(2, 4))
        else:
            self._dj_pose = "point_hype" if rng.random() < 0.30 else "scratch"
            self._dj_pose_bars_left = int(rng.integers(2, 5))

        if self._dj_pose == "scratch":
            self._gemma_look_target = float(rng.uniform(-0.22, 0.22))
        elif self._dj_pose == "point_hype":
            self._gemma_look_target = float(rng.uniform(-0.14, 0.14))
        else:
            self._gemma_look_target = float(rng.uniform(-0.10, 0.10))

    def _spawn_confetti_burst(self, count: int, pal: dict[str, np.ndarray], high_energy: bool = True) -> None:
        dead = np.flatnonzero(self._conf_life <= F32(0.01))
        if len(dead) == 0:
            order = np.argsort(self._conf_life)
            slots = order[: min(count, self._n_conf)]
        else:
            slots = dead[: min(count, len(dead))]
        n = len(slots)
        if n == 0:
            return

        rng = self.rng
        sides = np.where(np.arange(n) % 2 == 0, F32(-1.0), F32(1.0))
        self._conf_pos[slots, 0] = sides * F32(2.15) + rng.uniform(-0.25, 0.25, n).astype(F32)
        self._conf_pos[slots, 1] = F32(0.55) + rng.uniform(0.0, 0.25, n).astype(F32)
        self._conf_pos[slots, 2] = F32(1.58) + rng.uniform(-0.18, 0.18, n).astype(F32)

        spd = 1.15 if high_energy else 0.85
        self._conf_vel[slots, 0] = (-sides * rng.uniform(0.4, 2.2, n) + rng.uniform(-0.8, 0.8, n)).astype(F32) * F32(spd)
        self._conf_vel[slots, 1] = rng.uniform(3.2, 5.4, n).astype(F32) * F32(spd)
        self._conf_vel[slots, 2] = rng.uniform(0.4, 2.8, n).astype(F32) * F32(spd)

        life = rng.uniform(2.0, 3.8, n).astype(F32)
        self._conf_life[slots] = life
        self._conf_max[slots] = life

        c_bank = np.stack((pal["laser_l"], pal["laser_r"], pal["laser_c"], GEMMA["gold"], _C_WHITE), axis=0)
        self._conf_col[slots] = c_bank[rng.integers(0, len(c_bank), n)]

    # ------------------------------------------------------------------ update
    def update(self, dt: float, telem: Telemetry | None = None) -> None:
        dt = max(0.0, min(float(dt), 0.1))
        self.t += dt
        self._shot_t += dt

        alive = self._conf_life > F32(0.0)
        if np.any(alive):
            ia = np.flatnonzero(alive)
            self._conf_life[ia] = np.maximum(F32(0.0), self._conf_life[ia] - F32(dt))
            self._conf_vel[ia, 1] -= F32(2.55 * dt)
            drag = F32(math.exp(-dt * 1.15))
            self._conf_vel[ia] *= drag
            swirl = np.sin(F32(self.t * 4.5) + self._conf_ph[ia]) * F32(0.55 * dt)
            self._conf_pos[ia, 0] += self._conf_vel[ia, 0] * F32(dt) + swirl
            self._conf_pos[ia, 1] = np.maximum(F32(0.04), self._conf_pos[ia, 1] + self._conf_vel[ia, 1] * F32(dt))
            self._conf_pos[ia, 2] += self._conf_vel[ia, 2] * F32(dt)

        if self._accent_blend < 1.0:
            self._accent_blend = min(1.0, self._accent_blend + dt * 0.42)
            if self._accent_blend >= 1.0:
                self._accent_cur_idx = self._accent_tgt_idx

        if telem is None:
            return

        rev = bool(getattr(telem, "break_reversed", False))
        spd = float(getattr(telem, "break_speed", 1.0))
        if not math.isfinite(spd):
            spd = 1.0
        direction = -1.0 if (rev or spd < 0.0) else 1.0
        self._vinyl_angle = (self._vinyl_angle + dt * 4.2 * max(0.25, min(3.0, abs(spd))) * direction) % math.tau
        if rev or abs(spd) > 1.35:
            self._scratch_flash = min(1.0, self._scratch_flash + dt * 6.5)
        else:
            self._scratch_flash = max(0.0, self._scratch_flash - dt * 4.5)

        snare_hits = int(getattr(telem, "snare_hits", 0))
        fx_env = float(np.clip(getattr(telem, "fx_env", 0.0), 0.0, 1.0))
        if self._last_snare_hits >= 0 and snare_hits != self._last_snare_hits:
            self._laser_snap = 1.0
            self._laser_seed = ((snare_hits * 1.6180339) % 1.0) * 0.85 + 0.15
            if snare_hits % 4 == 0:
                self._wink_timer = 0.30
        self._last_snare_hits = snare_hits
        self._laser_snap = max(0.0, self._laser_snap - dt * 4.2)
        if fx_env > 0.65 and self._wink_timer <= 0.0:
            self._wink_timer = 0.25
        self._wink_timer = max(0.0, self._wink_timer - dt)

        self._blink_timer -= dt
        if self._blink_timer <= -0.14:
            self._blink_timer = 2.2 + float(self.rng.uniform(0.6, 2.6))

        kick_hits = int(getattr(telem, "kick_hits", 0))
        kick_env = float(np.clip(getattr(telem, "kick_env", 0.0), 0.0, 1.0))
        if self._last_kick_hits >= 0 and kick_hits != self._last_kick_hits:
            self._shock_phase = 0.0
            self._cam_shake = min(1.0, self._cam_shake + 0.48)
        elif kick_env > 0.72 and self._shock_phase > 0.45:
            self._shock_phase = 0.0
            self._cam_shake = min(1.0, self._cam_shake + 0.28)
        self._last_kick_hits = kick_hits
        self._shock_phase = min(1.5, self._shock_phase + dt * 2.3)
        self._cam_shake *= math.exp(-dt * 12.0)

        is_drop = bool(getattr(telem, "is_drop", False))
        is_breakdown = bool(getattr(telem, "is_breakdown", False))
        mix_in = bool(getattr(telem, "mix_in", False))
        energy = float(np.clip(getattr(telem, "energy", 0.45), 0.0, 1.0))
        chaos = float(np.clip(getattr(telem, "chaos", 0.25), 0.0, 1.0))
        section = str(getattr(telem, "section", "") or "")
        track_idx = int(getattr(telem, "track_index", 0))
        bar_idx = int(getattr(telem, "bar_index", 0))

        self._energy_bar += (energy - self._energy_bar) * min(1.0, dt / 1.4)
        if self._energy_bar > 0.68:
            self._energy_high = True
        elif self._energy_bar < 0.52:
            self._energy_high = False
        target_hype = 1.0 if (is_drop or self._energy_high) else 0.0
        self._hype_arm += (target_hype - self._hype_arm) * min(1.0, dt * 7.5)

        drop_onset = is_drop and not self._was_drop and self.t > 1.2
        break_onset = is_breakdown and not self._was_breakdown and self.t > 1.2
        mix_onset = mix_in and not self._was_mix_in and self.t > 2.0
        self._was_drop = is_drop
        self._was_breakdown = is_breakdown
        self._was_mix_in = mix_in

        if is_drop:
            beat_p = float(getattr(telem, "beat_phase", 0.0)) % 1.0
            strobe_gate = 1.0 if ((beat_p * 4.0) % 1.0) < 0.22 else 0.0
            self._strobe_env = max(self._strobe_env * math.exp(-dt * 14.0), strobe_gate * 0.62)
            self._drop_flash = min(1.0, self._drop_flash + dt * 5.0)
        else:
            self._strobe_env *= math.exp(-dt * 12.0)
            self._drop_flash = max(0.0, self._drop_flash - dt * 3.0)

        slice_idx = int(getattr(telem, "break_slice_idx", 0))
        target_fader = math.sin(self.t * 1.9 + slice_idx * 0.65) * 0.78
        self._hand_fader += (target_fader - self._hand_fader) * min(1.0, dt * 10.0)
        self._gemma_look_yaw += (self._gemma_look_target - self._gemma_look_yaw) * min(1.0, dt * 3.5)

        new_track = (self._last_track >= 0 and track_idx != self._last_track)
        new_section = (self._last_section != "" and section != "" and section != self._last_section)
        bar_valid = 0 <= bar_idx < 500_000
        new_bar = bar_valid and (bar_idx != self._last_bar)

        if self._last_track < 0:
            self._last_track = track_idx
        if self._last_section == "" and section:
            self._last_section = section
        if self._last_bar < 0 and bar_valid:
            self._last_bar = bar_idx
            self._shot_bar_start = bar_idx

        if new_track:
            self._last_track = track_idx
            self._accent_cur_idx = self._accent_tgt_idx
            cand = [i for i in range(len(_SHOW_ACCENTS)) if i != self._accent_cur_idx]
            self._accent_tgt_idx = int(self.rng.choice(cand))
            self._accent_blend = 0.0
            self._laser_mode_idx = int(self.rng.integers(0, len(_LASER_MODES)))
            self._crowd_mode_idx = int(self.rng.integers(0, len(_CROWD_MODES)))
            self._spawn_confetti_burst(44, self._palette(), high_energy=True)

        if new_section:
            self._last_section = section
            l_cand = [i for i in range(len(_LASER_MODES)) if i != self._laser_mode_idx]
            self._laser_mode_idx = int(self.rng.choice(l_cand))
            if is_drop:
                self._crowd_mode_idx = int(self.rng.choice([0, 2, 3]))
            elif is_breakdown:
                self._crowd_mode_idx = 1
            else:
                self._crowd_mode_idx = int(self.rng.integers(0, len(_CROWD_MODES)))
            if self.rng.random() < 0.65:
                self._accent_cur_idx = self._accent_tgt_idx
                cand = [i for i in range(len(_SHOW_ACCENTS)) if i != self._accent_cur_idx]
                self._accent_tgt_idx = int(self.rng.choice(cand))
                self._accent_blend = 0.0
            self._pick_dj_pose(is_drop, is_breakdown, section, chaos)

        if drop_onset or mix_onset:
            self._spawn_confetti_burst(48 if drop_onset else 32, self._palette(), high_energy=drop_onset)

        if new_bar:
            self._last_bar = bar_idx
            self._dj_pose_bars_left -= 1
            if self._dj_pose_bars_left <= 0:
                self._pick_dj_pose(is_drop, is_breakdown, section, chaos)

            if bar_idx > 0 and bar_idx % 8 == 0:
                l_cand = [i for i in range(len(_LASER_MODES)) if i != self._laser_mode_idx]
                self._laser_mode_idx = int(self.rng.choice(l_cand))
                if self.rng.random() < 0.45:
                    self._accent_cur_idx = self._accent_tgt_idx
                    cand = [i for i in range(len(_SHOW_ACCENTS)) if i != self._accent_cur_idx]
                    self._accent_tgt_idx = int(self.rng.choice(cand))
                    self._accent_blend = 0.0

        bars_elapsed = (bar_idx - self._shot_bar_start) if bar_valid else int(self._shot_t // 1.45)
        time_due = (bars_elapsed >= self._shot_bar_len) if bar_valid else (self._shot_t >= self._shot_dur)
        musical_cut = (drop_onset or break_onset or new_section or new_track) and (self._shot_t >= 2.2)

        if musical_cut or time_due:
            self._shot_bar_start = bar_idx if bar_valid else 0
            self._pick_next_shot(
                forced_cam=None,
                is_drop=is_drop,
                is_breakdown=is_breakdown,
                chaos=chaos,
                section=section,
                break_reversed=rev,
            )

    # ------------------------------------------------------------------ procedural camera rig
    def _configure_camera(self, W: int, H: int, is_drop: bool) -> int:
        t = self.t
        vkey = self._variant_key()
        cam_idx = 2 if vkey == "stage_orbit" else self._cam_idx

        punch = self._cam_shake * (0.036 if is_drop else 0.018)
        sh_y = punch * math.sin(t * 26.0)
        u = min(1.0, self._shot_t / max(self._shot_dur, 1.0))
        ease_u = u * u * (3.0 - 2.0 * u)
        d_dir = self._shot_dolly_dir
        side = self._shot_side

        if vkey == "stage_orbit":
            p = self._orbit_ph
            ang = 0.56 * math.sin(t * 0.27 + float(p[0])) + 0.40 * math.sin(t * 0.17 + float(p[1]))
            ang = max(-0.96, min(0.96, ang))
            rad = 4.82 + 0.38 * math.sin(t * 0.21 + float(p[2])) + 0.18 * math.cos(t * 0.13 + float(p[3]))
            cy = 2.68 + 0.58 * math.sin(t * 0.31 + float(p[4])) + 0.42 * math.cos(t * 0.19 + float(p[0])) + sh_y
            cy = max(2.38, min(3.75, cy))
            pos = (rad * math.sin(ang), cy, 0.45 + rad * math.cos(ang))
            target = (0.12 * math.sin(t * 0.15 + float(p[1])), 1.54, 0.02)
            fov = 51.5 + 2.5 * math.sin(t * 0.16 + float(p[2]))
            roll = -0.024 * math.sin(ang)
        elif cam_idx == 0:
            sway_x = d_dir * (0.52 * (ease_u - 0.5)) + 0.20 * math.sin(t * 0.42)
            z_pos = 4.78 - self._shot_push * ease_u + 0.12 * math.cos(t * 0.35)
            pos = (sway_x, 2.26 + 0.14 * (ease_u - 0.5) + sh_y, z_pos)
            target = (0.0, 1.58, -0.25)
            fov = self._shot_fov - 1.5 * self._drop_flash
            roll = self._shot_dutch + 0.010 * math.sin(t * 0.45)
        elif cam_idx == 1:
            sh_x = side * (1.16 + 0.14 * (ease_u - 0.5))
            pos = (sh_x, 2.74 + 0.10 * math.cos(t * 0.50) + sh_y * 0.5, -2.02 - 0.12 * ease_u)
            target = (-side * 0.24, 1.18, 3.25)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.6 - side * 0.015
        elif cam_idx == 2:
            ang = self._shot_ang0 + d_dir * (0.58 * (ease_u - 0.5))
            ang = max(-0.92, min(0.92, ang))
            rad = 4.82 - 0.30 * ease_u
            cy = self._shot_elev + 0.36 * math.sin(ease_u * math.pi) + sh_y
            pos = (rad * math.sin(ang), cy, 0.45 + rad * math.cos(ang))
            target = (0.0, 1.54, 0.04)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.7 - 0.018 * math.sin(ang)
        elif cam_idx == 3:
            ang_drift = 0.16 * (ease_u - 0.5) * d_dir
            pos = (
                side * (1.28 + ang_drift),
                1.72 + 0.08 * ease_u + sh_y * 0.35,
                1.92 - 0.16 * ease_u,
            )
            target = (-side * 0.08, 1.62, -0.02)
            fov = self._shot_fov
            roll = side * 0.018 + self._shot_dutch * 0.4
        else:
            ang = self._shot_ang0 * 1.1 + d_dir * 0.55 * ease_u
            pos = (2.75 * math.sin(ang), 5.55 + 0.35 * (0.5 - ease_u) + sh_y * 0.4, 5.05 + 0.55 * math.cos(ang))
            target = (0.0, 1.05, 1.15)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.5 + 0.015 * math.cos(ang)

        self._cam.update(pos=pos, target=target, up=(0.0, 1.0, 0.0), fov_deg=fov, roll=roll, W=W, H=H)
        return cam_idx

    # ------------------------------------------------------------------ 5 concert-sculpted laser modes
    def _compute_lasers(
        self,
        pal: dict[str, np.ndarray],
        stereo_w: float,
        snare_env: float,
        fx_env: float,
        beat_index: int,
        beat_phase: float,
        is_drop: bool,
        is_breakdown: bool,
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]]:
        """Compute 3D volumetric laser beams sculpted to frame DJ Gemma heroically!"""
        t = self.t
        spread = 0.52 + 0.52 * stereo_w
        gain = (0.28 if is_breakdown else 0.54) + 0.28 * snare_env + 0.24 * fx_env + 0.20 * self._laser_snap
        if is_drop:
            gain += 0.12 + 0.16 * self._strobe_env
        gain = min(gain, 0.90)

        lmode = _LASER_MODES[self._laser_mode_idx % len(_LASER_MODES)]
        beams: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []

        if lmode == "crisscross_cage":
            phase = math.sin(t * 1.15 + self._laser_seed * 3.0) * 1.35 * spread
            for idx, (ox, ck_l, ck_r, tz) in enumerate((
                (4.15, "laser_l", "laser_r", 4.8),
                (2.65, "laser_r", "laser_l", 6.8),
                (1.65, "laser_c", "laser_c", 8.4),
            )):
                sw = phase * (1.0 if idx % 2 == 0 else -1.0)
                for side, ck in ((-1.0, ck_l), (1.0, ck_r)):
                    orig = np.array([side * ox, 4.44, -1.65], F32)
                    # Cross diagonally high above/beside Gemma out over opposite crowd wing
                    targ = np.array([-side * (ox * 0.78) + sw, 0.0, tz], F32)
                    beams.append((orig, targ, pal[ck], 0.042, 0.36, gain * 0.42))
            for side, ck in ((-1.0, "laser_c"), (1.0, "laser_l")):
                orig = np.array([side * 4.40, 4.82, 2.65], F32)
                targ = np.array([-side * 2.8 + phase * 0.6, 0.0, 2.8 + 3.2 * (0.5 + 0.5 * math.cos(t * 1.3))], F32)
                beams.append((orig, targ, pal[ck], 0.044, 0.42, gain * 0.38))

        elif lmode == "tunnel_cones":
            rad_pulse = 2.0 + 2.4 * spread + 0.8 * math.sin(beat_phase * math.tau)
            for k in range(6):
                a = (k / 6.0) * math.tau + t * 0.55 + self._laser_seed
                # Push emitters slightly outward from center so tunnel frames Gemma cleanly
                ox = 2.85 * math.cos(a)
                if abs(ox) < 1.1:
                    ox = math.copysign(1.15, ox if abs(ox) > 1e-3 else 1.0)
                orig = np.array([ox, 4.44, -1.65], F32)
                tx = ox + rad_pulse * math.cos(a)
                tz = 4.8 + 2.6 * (0.5 + 0.5 * math.sin(a))
                ck = ("laser_l", "laser_r", "laser_c")[k % 3]
                beams.append((orig, np.array([tx, 0.0, tz], F32), pal[ck], 0.044, 0.45, gain * 0.42))
            for side, ck in ((-1.0, "laser_l"), (1.0, "laser_r")):
                orig = np.array([side * 4.20, 4.80, 2.65], F32)
                targ = np.array([side * (1.8 + 1.4 * math.sin(t * 1.8)), 0.0, 6.8], F32)
                beams.append((orig, targ, pal[ck], 0.044, 0.44, gain * 0.38))

        elif lmode == "strobe_chase":
            slots = (-4.0, -2.75, -1.55, +1.55, +2.75, +4.0)
            active_slot = (beat_index * 2 + int(beat_phase * 2.0)) % len(slots)
            for idx, ox in enumerate(slots):
                dist = min(abs(idx - active_slot), len(slots) - abs(idx - active_slot))
                chase_w = 1.0 if dist == 0 else (0.55 if dist == 1 else 0.22)
                ang = math.sin(t * 2.1 + idx * 0.9) * 1.6 * spread
                orig = np.array([ox, 4.44, -1.65], F32)
                targ = np.array([ox * 1.32 + ang, 0.0, 5.4 + 1.8 * math.cos(t * 1.5 + idx)], F32)
                ck = ("laser_l", "laser_c", "laser_r")[idx % 3]
                beams.append((orig, targ, pal[ck], 0.042, 0.40, gain * 0.50 * chase_w))
            for side, ck in ((-1.0, "laser_r"), (1.0, "laser_l")):
                orig = np.array([side * 4.25, 4.80, 2.65], F32)
                targ = np.array([side * 1.9, 0.0, 6.4], F32)
                beams.append((orig, targ, pal[ck], 0.044, 0.44, gain * 0.38))

        elif lmode == "liquid_sky":
            sheet_y = 2.25 + 0.52 * math.sin(t * 1.15)
            for idx, (ox, ck) in enumerate(((-4.0, "laser_l"), (-1.8, "laser_c"), (+1.8, "laser_c"), (+4.0, "laser_r"))):
                sw = math.sin(t * (1.2 + 0.3 * idx) + idx) * 2.1 * spread
                orig = np.array([ox, 4.44, -1.65], F32)
                targ = np.array([ox * 1.38 + sw, sheet_y, 9.2], F32)
                beams.append((orig, targ, pal[ck], 0.048, 0.54, gain * 0.42))
            for side, ck in ((-1.0, "laser_l"), (1.0, "laser_r")):
                orig = np.array([side * 3.55, 4.80, 2.65], F32)
                targ = np.array([side * (1.8 + 1.6 * math.sin(t * 1.3)), 0.0, 5.6], F32)
                beams.append((orig, targ, pal[ck], 0.044, 0.44, gain * 0.42))

        else:
            # Classic mirrored stereo wing-fan sweeps framing Gemma heroically on left & right!
            stage_pairs = (
                (3.70, 0.36, 1.25, "laser_l", "laser_r", 5.6),
                (2.25, 0.22, -1.75, "laser_c", "laser_c", 7.0),
                (1.45, 0.48, 2.20, "laser_r", "laser_l", 8.2),
            )
            for idx, (ox, base_a, freq, ck_l, ck_r, reach_z) in enumerate(stage_pairs):
                sweep = math.sin(t * freq + self._laser_seed * 4.2 + idx * 1.35) * 0.44 * spread
                snap = self._laser_snap * (0.22 if idx % 2 == 0 else -0.20)
                az = base_a * spread + sweep + snap
                pitch_z = reach_z + 2.0 * math.cos(t * (0.9 + 0.35 * idx) + idx)
                for side, ckey in ((-1.0, ck_l), (1.0, ck_r)):
                    orig = np.array([side * ox, 4.44, -1.65], F32)
                    # Sweep gracefully inward toward the booth flanks while staying clear of center x=0!
                    tx = side * max(1.25, ox * 0.76 - math.sin(az) * 1.65)
                    tz = -1.65 + max(3.6, pitch_z)
                    targ = np.array([tx, 0.0, tz], F32)
                    beams.append((orig, targ, pal[ckey], 0.042, 0.38, gain * 0.44))
            for side, ckey, ph in ((-1.0, "laser_l", 0.0), (1.0, "laser_r", 1.8)):
                orig = np.array([side * 4.25, 4.80, 2.65], F32)
                sw_x = side * (1.8 + 1.8 * math.sin(t * 1.45 + ph) * spread)
                sw_z = 5.4 + 2.6 * math.cos(t * 1.15 + ph)
                targ = np.array([sw_x, 0.0, sw_z], F32)
                beams.append((orig, targ, pal[ckey], 0.046, 0.46, gain * 0.42))

        # Soft stage backlight halo shaft behind Gemma (never washes out face!)
        spot_int = 0.11 + 0.07 * self._drop_flash + 0.08 * self._strobe_env
        beams.append(
            (
                np.array([0.0, 4.46, -1.75], F32),
                np.array([0.0, 0.45, -1.25], F32),
                pal["rim"],
                0.22,
                1.28,
                spot_int,
            )
        )

        # Extra drop strobe laser fan sweeping outward over crowd flanks
        if self._strobe_env > 0.12:
            for k in (-2.4, -1.45, 1.45, 2.4):
                orig = np.array([k * 1.25, 4.46, -1.65], F32)
                targ = np.array([k * 2.6 + math.sin(t * 7.0 + k) * 0.9, 0.2, 7.8], F32)
                beams.append((orig, targ, pal["strobe"], 0.032, 0.28, self._strobe_env * 0.24))

        return beams

    # ------------------------------------------------------------------ sky & misty reflective dancefloor
    def _render_backdrop_and_floor(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        vkey: str,
        beams: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]],
        *,
        sub_env: float,
        kick_env: float,
        pad_env: float,
        energy: float,
        eq_avg: float,
    ) -> None:
        """Analytic club ceiling/sky dome + misty reflective 3D neon dancefloor grid & laser pools."""
        cam = self._cam
        rx, ry, rz = cam.ray_dirs()

        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        # Compute floor hit mask FIRST so we only shade sky where floor doesn't cover it!
        has_floor = float(cam.pos[1]) > 0.02
        hit = None
        if has_floor:
            down = ry < F32(-1e-4)
            if down.any():
                ray_fwd = rx * cam.fwd[0] + ry * cam.fwd[1] + rz * cam.fwd[2]
                t_ray = np.where(down, -cam.pos[1] / np.minimum(ry, F32(-1e-4)), F32(1e9))
                zc = t_ray * ray_fwd
                hit = down & (zc > F32(cam.near)) & (t_ray < F32(46.0))
                if not hit.any():
                    hit = None

        # 1. Shade sky ONLY on non-floor pixels (~55% of screen -> nearly 2x faster!)
        sky_mask = (~hit) if hit is not None else None
        if sky_mask is None:
            rxs, rys, rzs = rx, ry, rz
            up_t = np.clip((rys + F32(0.18)) * F32(1.0526), F32(0.0), F32(1.0))[..., None]
            sky = pal["sky_bot"] * (F32(1.0) - up_t) + pal["sky_top"] * up_t
            s_dot = np.clip(rxs * _STAGE_DIR[0] + rys * _STAGE_DIR[1] + rzs * _STAGE_DIR[2], F32(0.0), F32(1.0))
            s2 = s_dot * s_dot
            haze_w = (s2 * s2) * F32(0.24 + 0.26 * pad_env + 0.16 * energy)
            sky += pal["haze"] * haze_w[..., None]
            if vkey == "sunset_fest":
                hd = (rys - F32(0.06)) * F32(5.2)
                hor = F32(1.0) / (F32(1.0) + hd * hd)
                sky += pal["haze"] * (hor * F32(0.36 + 0.20 * pad_env))[..., None]
            elif vkey == "cyberpunk":
                cd = (rys - F32(0.03)) * F32(6.5)
                c_wash = (F32(1.0) / (F32(1.0) + cd * cd)) * F32(0.14 + 0.09 * pad_env)
                sky += pal["booth_trim"] * c_wash[..., None]
            if self._strobe_env > 0.04:
                sky += pal["strobe"] * F32(self._strobe_env * 0.05)
            fb.rgb[:] = sky
        elif sky_mask.any():
            rxs, rys, rzs = rx[sky_mask], ry[sky_mask], rz[sky_mask]
            up_t = np.clip((rys + F32(0.18)) * F32(1.0526), F32(0.0), F32(1.0))[:, None]
            sky_1d = pal["sky_bot"] * (F32(1.0) - up_t) + pal["sky_top"] * up_t
            s_dot = np.clip(rxs * _STAGE_DIR[0] + rys * _STAGE_DIR[1] + rzs * _STAGE_DIR[2], F32(0.0), F32(1.0))
            s2 = s_dot * s_dot
            haze_w = (s2 * s2) * F32(0.24 + 0.26 * pad_env + 0.16 * energy)
            sky_1d += pal["haze"] * haze_w[:, None]
            if vkey == "sunset_fest":
                hd = (rys - F32(0.06)) * F32(5.2)
                hor = F32(1.0) / (F32(1.0) + hd * hd)
                sky_1d += pal["haze"] * (hor * F32(0.36 + 0.20 * pad_env))[:, None]
            elif vkey == "cyberpunk":
                cd = (rys - F32(0.03)) * F32(6.5)
                c_wash = (F32(1.0) / (F32(1.0) + cd * cd)) * F32(0.14 + 0.09 * pad_env)
                sky_1d += pal["booth_trim"] * c_wash[:, None]
            if self._strobe_env > 0.04:
                sky_1d += pal["strobe"] * F32(self._strobe_env * 0.05)
            fb.rgb[sky_mask] = sky_1d

        # Twinkling open-air festival stars high above Sunset Fest!
        if vkey == "sunset_fest":
            s_pts = cam.pos[None, :] + _FEST_STAR_DIRS * F32(42.0)
            ssx, ssy, ssd, sok = cam.project(s_pts)
            if sok.any():
                si = np.flatnonzero(sok)
                tw = (F32(0.45) + F32(0.55) * np.sin(F32(self.t * 2.6) + _FEST_STAR_PH[si])) * F32(0.70)
                sc = pal["strobe"][None, :] * tw[:, None]
                fb.get_stamper().soft_splat(fb, ssx[si], ssy[si], ssd[si], np.full(len(si), F32(0.85), F32), sc, additive=True, mat_id=MAT_STAR, depth_test=False)

        if hit is None:
            return

        # 2. Shade reflective neon dancefloor + dry-ice mist + laser floor pools (algebraic rational falloffs -> zero exp!)
        hy, hx = np.nonzero(hit)
        tr = t_ray[hy, hx]
        zv = zc[hy, hx]
        wx = cam.pos[0] + rx[hy, hx] * tr
        wz = cam.pos[2] + rz[hy, hx] * tr

        tr_s = tr * F32(0.052)
        tr_s2 = tr_s * tr_s
        dist_fade = F32(1.0) / (F32(1.0) + tr_s2 * (F32(1.0) + F32(0.5) * tr_s2))
        col = np.broadcast_to(pal["floor_base"].reshape(1, 3), (len(tr), 3)).copy()

        tile = ((np.floor(wx * F32(0.85)).astype(I32) + np.floor(wz * F32(0.85)).astype(I32)) & 1).astype(F32)
        col *= (F32(0.86) + F32(0.26) * tile)[:, None]

        gx = np.abs(((wx * F32(0.8) + F32(0.5)) % F32(1.0)) - F32(0.5))
        gz = np.abs(((wz * F32(0.8) + F32(0.5)) % F32(1.0)) - F32(0.5))
        inv_lw = F32(1.0) / np.minimum(F32(0.022) + tr * F32(0.0028), F32(0.14))
        grid_line = np.maximum(
            np.clip(F32(1.0) - gx * inv_lw, F32(0.0), F32(1.0)),
            np.clip(F32(1.0) - gz * inv_lw, F32(0.0), F32(1.0)),
        )
        grid_str = (F32(0.24) + F32(0.24) * sub_env + F32(0.14) * pad_env) * dist_fade / (F32(1.0) + tr * F32(0.045))
        col += pal["grid"] * (grid_line * grid_str)[:, None]

        d_booth2 = ((wx * F32(0.45)) ** 2 + ((wz - F32(2.6)) * F32(0.32)) ** 2) * F32(1.1)
        booth_pool = (F32(1.0) / (F32(1.0) + d_booth2 * (F32(1.0) + F32(0.5) * d_booth2))) * F32(0.26 + 0.24 * kick_env + 0.16 * energy)
        side_blend = np.clip((wx + F32(2.6)) * F32(0.1923), F32(0.0), F32(1.0))[:, None]
        b_col = pal["booth_trim"] * (F32(1.0) - side_blend) + pal["booth_trim2"] * side_blend
        col += b_col * booth_pool[:, None]

        # Subtle drifting low-lying stage dry-ice mist glowing softly around the stage lip & crowd!
        md = (wz - F32(3.1)) * F32(0.34)
        md2 = md * md
        mist_band = F32(1.0) / (F32(1.0) + md2 * (F32(1.0) + F32(0.5) * md2))
        mist_swirl = F32(0.5) + F32(0.5) * np.sin(wx * F32(0.85) + F32(self.t * 0.75)) * np.cos(wz * F32(0.65) - F32(self.t * 0.45))
        mist_amt = mist_band * mist_swirl * F32(0.10 + 0.12 * pad_env + 0.08 * energy)
        col += (pal["haze"] * F32(0.55) + b_col * F32(0.45)) * mist_amt[:, None]

        d_eq2 = (wx * F32(0.22)) ** 2 + ((wz - F32(4.2)) * F32(0.18)) ** 2
        col += pal["eq_mid"] * (F32(0.14 + 0.18 * eq_avg) / (F32(1.0) + d_eq2 * (F32(1.0) + F32(0.5) * d_eq2)))[:, None]

        # Laser floor pools (tight range pre-filter + fast quadratic falloff, zero exp!)
        for _, targ, lcol, _, r_end, lint in beams[:8]:
            if float(targ[1]) <= 0.15 and lint > 0.08:
                inv_r2 = F32(1.0 / max(r_end * r_end * 3.6, 0.50))
                cut = F32(math.sqrt(1.0 / float(inv_r2)))
                dx_l = wx - targ[0]
                dz_l = wz - targ[2]
                near_m = (np.abs(dx_l) < cut) & (np.abs(dz_l) < cut)
                if near_m.any():
                    ni = np.flatnonzero(near_m)
                    q_l = np.maximum(F32(1.0) - (dx_l[ni] * dx_l[ni] + dz_l[ni] * dz_l[ni]) * inv_r2, F32(0.0))
                    spot = (q_l * q_l) * F32(lint * 0.44)
                    col[ni] += lcol * spot[:, None]

        stage_dx = np.maximum(np.abs(wx) - F32(4.7), F32(0.0))
        stage_dz = np.maximum(np.maximum(F32(-3.5) - wz, wz - F32(1.98)), F32(0.0))
        sd2 = stage_dx * stage_dx + stage_dz * stage_dz
        ao = F32(0.32) + F32(0.68) * np.minimum(np.sqrt(sd2) * F32(1.0526), F32(1.0))
        col *= ao[:, None]

        col = col * dist_fade[:, None] + pal["sky_bot"] * (F32(1.0) - dist_fade)[:, None]

        fb.rgb[hy, hx] = col
        fb.zbuf[hy, hx] = zv
        bright_spot = (grid_line * grid_str > F32(0.28)) | (booth_pool > F32(0.36))
        fb.matbuf[hy, hx] = np.where(bright_spot, U8(MAT_GLOW), U8(MAT_ROAD))

    # ------------------------------------------------------------------ 3D EQ wall bricks (LUT-accelerated!)
    def _render_eq_wall(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        fft_bands: np.ndarray,
        fft_peaks: np.ndarray,
        energy: float,
    ) -> None:
        """Render towering curved 16-band 3D segmented LED EQ bricks + peak-hold caps."""
        # Skip EQ wall completely on Booth POV looking away toward the dancefloor!
        if float(self._cam.pos[2]) < -1.1 and float(self._cam.fwd[2]) > 0.25:
            return
        eq_v, eq_t, band_t, seg_t, dim_t = _EQ_BANK

        b_vals = np.clip(fft_bands * F32(0.86 + 0.22 * energy), F32(0.05), F32(1.0))
        p_vals = np.clip(np.maximum(fft_peaks, b_vals), F32(0.05), F32(1.0))
        n_lit = np.clip(np.ceil(b_vals * F32(_EQ_SEGMENTS)).astype(I32), 1, _EQ_SEGMENTS)
        peak_k = np.clip((p_vals * F32(_EQ_SEGMENTS - 0.01)).astype(I32), 0, _EQ_SEGMENTS - 1)

        is_lit = seg_t < n_lit[band_t]
        is_peak = (seg_t == peak_k[band_t]) & (p_vals[band_t] > F32(0.10))
        active = is_lit | is_peak
        if not np.any(active):
            return

        # Precompute 10-row gradient LUT once per frame instead of per-triangle!
        t_lo = np.clip(_EQ_FRACS * F32(2.0), F32(0.0), F32(1.0))[:, None]
        t_hi = np.clip((_EQ_FRACS - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[:, None]
        seg_lut = np.where(
            _EQ_FRACS[:, None] < F32(0.5),
            pal["eq_lo"] * (F32(1.0) - t_lo) + pal["eq_mid"] * t_lo,
            pal["eq_mid"] * (F32(1.0) - t_hi) + pal["eq_hi"] * t_hi,
        )

        sel = np.flatnonzero(active)
        tris_s = eq_t[sel]
        sg = seg_t[sel]
        dm = dim_t[sel]
        pk = is_peak[sel]

        bar_col = seg_lut[sg]
        gain = (F32(0.60 + 0.16 * energy) * dm)[:, None]
        em = np.where(pk[:, None], pal["eq_peak"] * (F32(0.86) * dm)[:, None], bar_col * gain)
        alb = bar_col * F32(0.18)

        rasterize_triangles(
            fb,
            self._cam,
            eq_v,
            tris_s,
            alb,
            mat_ids=MAT_GLOW,
            light_dir=_ARCH_LIGHT_DIR,
            light_col=_C_EQ_LGT,
            amb_sky=_C_EQ_SKY,
            amb_gnd=_C_EQ_GND,
            point_lights=(),
            emissive=em,
            cull_back=True,
            spec_strength=0.0,
        )

    # ------------------------------------------------------------------ analytic 3D decks, mixer & waveform
    def _plane_bbox(self, x0: float, x1: float, y: float, z0: float, z1: float):
        corners = np.array(
            [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]],
            dtype=F32,
        )
        sx, sy, _, valid = self._cam.project(corners)
        if not np.any(valid):
            return None
        if not np.all(valid):
            return (0, self._cam.W - 1, 0, self._cam.H - 1)
        px0 = max(0, int(math.floor(float(np.min(sx)))) - 2)
        px1 = min(self._cam.W - 1, int(math.ceil(float(np.max(sx)))) + 2)
        py0 = max(0, int(math.floor(float(np.min(sy)))) - 2)
        py1 = min(self._cam.H - 1, int(math.ceil(float(np.max(sy)))) + 2)
        if px1 < px0 or py1 < py0:
            return None
        return (px0, px1, py0, py1)

    def _render_decks_and_mixer(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
        l_rms: float,
        r_rms: float,
        kick_env: float,
        sub_env: float,
        energy: float,
        beat_phase: float,
        waveform: np.ndarray,
    ) -> None:
        """Render analytic 3D spinning vinyl turntables, chrome tonearms, live VU mixer & dual-trace waveform."""
        cam = self._cam
        stamper = fb.get_stamper()

        if float(cam.pos[1]) > _DECK_Y + 0.01:
            ux, uy, uz = cam.unnorm_rays()
            tone_pa, tone_pb = [], []
            tip_pts, tip_cols, tip_r = [], [], []

            inv_rv = F32(1.0 / 0.37)
            for side, label_col, trim_col in (
                (-1.0, GEMMA["accent"], pal["booth_trim"]),
                (1.0, GEMMA["accent2"], pal["booth_trim2"]),
            ):
                dcx = side * _DECK_X
                dcz = _DECK_Z
                bbox = self._plane_bbox(dcx - 0.44, dcx + 0.44, _DECK_Y, dcz - 0.44, dcz + 0.44)
                if bbox is not None:
                    px0, px1, py0, py1 = bbox
                    dx = ux[py0 : py1 + 1, px0 : px1 + 1]
                    dy = uy[py0 : py1 + 1, px0 : px1 + 1]
                    dz = uz[py0 : py1 + 1, px0 : px1 + 1]

                    down = dy < F32(-1e-4)
                    t = np.where(down, (F32(_DECK_Y) - cam.pos[1]) / np.minimum(dy, F32(-1e-4)), F32(1e9))
                    z_sub = fb.zbuf[py0 : py1 + 1, px0 : px1 + 1]
                    wx = cam.pos[0] + t * dx
                    wz = cam.pos[2] + t * dz
                    vx = (wx - F32(dcx)) * inv_rv
                    vz = (wz - F32(dcz)) * inv_rv

                    # Cheap box pre-reject before hypot/arctan2!
                    cand = down & (t > F32(cam.near)) & (t < z_sub + F32(0.02)) & (np.abs(vx) <= F32(1.13)) & (np.abs(vz) <= F32(1.13))
                    if cand.any():
                        cy_c, cx_c = np.nonzero(cand)
                        vx_c, vz_c = vx[cy_c, cx_c], vz[cy_c, cx_c]
                        vr_c = np.hypot(vx_c, vz_c)
                        in_disc = vr_c <= F32(1.13)
                        if in_disc.any():
                            hy, hx = cy_c[in_disc], cx_c[in_disc]
                            vr_h = vr_c[in_disc]
                            vang = np.arctan2(vz_c[in_disc], vx_c[in_disc])
                            tv = t[hy, hx]

                            col = np.broadcast_to(_C_PLINTH_RIM.reshape(1, 3), (len(tv), 3)).copy()
                            mat = np.full(len(tv), U8(MAT_METAL), U8)

                            in_v = vr_h <= F32(1.02)
                            if in_v.any():
                                vrv = vr_h[in_v]
                                vav = vang[in_v]
                                grooves = F32(0.5) + F32(0.5) * np.sin(vrv * F32(44.0))
                                cs_s = np.maximum(F32(0.0), np.cos(F32(2.0) * (vav - F32(0.62))))
                                sheen = cs_s * cs_s * cs_s
                                col[in_v] = (
                                    _C_VINYL_BASE
                                    + _C_VINYL_GRV * grooves[:, None]
                                    + trim_col * (F32(0.40) * sheen * np.clip(vrv, F32(0.25), F32(1.0)))[:, None]
                                )

                            rot_ang = vang - F32(self._vinyl_angle * (1.0 if side < 0 else -0.94))
                            strobe_ring = np.exp(-np.square((vr_h - F32(0.99)) * F32(14.3)))
                            cd = np.maximum(F32(0.0), np.cos(rot_ang * F32(14.0)))
                            cd2 = cd * cd
                            dots = cd2 * cd2 * cd2
                            st_amt = strobe_ring * dots * F32(0.84)
                            col += _C_WHITE * st_amt[:, None]

                            cue_ang = ((rot_ang + F32(math.pi)) % F32(math.tau)) - F32(math.pi)
                            cue = (np.abs(cue_ang) < F32(0.13)) & (vr_h > F32(0.35)) & (vr_h < F32(0.90))
                            if cue.any():
                                col[cue] = col[cue] * F32(0.2) + _C_WHITE * F32(0.96)
                                mat[cue] = U8(MAT_GLOW)

                            in_lbl = vr_h <= F32(0.35)
                            if in_lbl.any():
                                notch = (np.abs(cue_ang[in_lbl]) < F32(0.22)) & (vr_h[in_lbl] > F32(0.14))
                                col[in_lbl] = np.where(notch[:, None], _C_WHITE * F32(0.92), label_col * F32(0.94))
                                mat[in_lbl] = U8(MAT_GLOW)
                            in_sp = vr_h <= F32(0.09)
                            if in_sp.any():
                                col[in_sp] = _C_WHITE * F32(0.96)
                                mat[in_sp] = U8(MAT_GLOW)

                            rim_glow = np.exp(-np.square((vr_h - F32(1.07)) * F32(18.2))) * F32(0.40 + 0.30 * kick_env)
                            col += trim_col * rim_glow[:, None]
                            mat = np.where((st_amt > F32(0.35)) | (rim_glow > F32(0.32)), U8(MAT_GLOW), mat)

                            gy, gx = hy + py0, hx + px0
                            fb.rgb[gy, gx] = col
                            fb.zbuf[gy, gx] = tv
                            fb.matbuf[gy, gx] = mat

                # Sleek chrome tonearm (batched into fast line pass instead of 4 draw_capsule_3d calls!)
                piv = np.array([dcx + side * 0.39, _DECK_Y + 0.055, dcz - 0.31], F32)
                mid = np.array([dcx + side * 0.35, _DECK_Y + 0.050, dcz - 0.06], F32)
                tip = np.array([dcx + side * 0.21, _DECK_Y + 0.018, dcz + 0.12], F32)
                tone_pa.extend((piv, mid))
                tone_pb.extend((mid, tip))
                tip_pts.append(tip)
                # Bright stylus needle glow + extra vinyl scratch glint when backspinning/scratching!
                sc_boost = 1.0 + 0.85 * self._scratch_flash
                tip_cols.append((trim_col * F32(0.75) + _C_WHITE * F32(0.35 * self._scratch_flash)) * F32(sc_boost))
                tip_r.append(0.045 + 0.030 * self._scratch_flash)

            if tone_pa:
                _draw_lines_fast(
                    fb, cam, np.array(tone_pa, F32), np.array(tone_pb, F32), _C_CHROME,
                    mat_id=MAT_METAL, additive=False, depth_test=True, width2=True,
                )
            if tip_pts:
                tsx, tsy, tdz, tok = cam.project(np.array(tip_pts, F32))
                if tok.any():
                    ti = np.flatnonzero(tok)
                    tr_arr = np.maximum(F32(1.0), cam.pixel_radius(np.array(tip_r, F32)[ti], tdz[ti]))
                    stamper.soft_splat(fb, tsx[ti], tsy[ti], tdz[ti], tr_arr, np.array(tip_cols, F32)[ti], additive=True, mat_id=MAT_GLOW, depth_test=True)

            # Center 3D DJ Mixer Faceplate
            mx_y = _DECK_Y + 0.005
            mbbox = self._plane_bbox(-0.34, 0.34, mx_y, _DECK_Z - 0.38, _DECK_Z + 0.38)
            if mbbox is not None:
                px0, px1, py0, py1 = mbbox
                dx = ux[py0 : py1 + 1, px0 : px1 + 1]
                dy = uy[py0 : py1 + 1, px0 : px1 + 1]
                dz = uz[py0 : py1 + 1, px0 : px1 + 1]
                down = dy < F32(-1e-4)
                t = np.where(down, (F32(mx_y) - cam.pos[1]) / np.minimum(dy, F32(-1e-4)), F32(1e9))
                z_sub = fb.zbuf[py0 : py1 + 1, px0 : px1 + 1]
                wx = cam.pos[0] + t * dx
                wz = cam.pos[2] + t * dz
                lu = wx * F32(1.0 / 0.34)
                lv = (wz - F32(_DECK_Z)) * F32(1.0 / 0.38)
                hit = down & (t > F32(cam.near)) & (t < z_sub + F32(0.025)) & (np.abs(lu) <= F32(1.0)) & (np.abs(lv) <= F32(1.0))
                if hit.any():
                    hy, hx = np.nonzero(hit)
                    uh = lu[hy, hx]
                    vh = lv[hy, hx]
                    tv = t[hy, hx]
                    col = np.broadcast_to(_C_MIXER_BG.reshape(1, 3), (len(tv), 3)).copy()
                    mat = np.full(len(tv), U8(MAT_METAL), U8)

                    border = (np.abs(uh) > F32(0.92)) | (np.abs(vh) > F32(0.92))
                    col[border] += pal["booth_trim"] * F32(0.24)

                    in_vu_v = (vh >= F32(-0.78)) & (vh <= F32(0.36))
                    v_prog = np.clip((F32(0.36) - vh) * F32(1.0 / 1.14), F32(0.0), F32(1.0))
                    seg = ((v_prog * F32(8.0)) % F32(1.0)) > F32(0.18)
                    for side_u, level in ((-0.22, l_rms), (+0.22, r_rms)):
                        in_bar = in_vu_v & (np.abs(uh - F32(side_u)) < F32(0.14))
                        lit = in_bar & seg & (v_prog <= F32(min(1.0, level * 1.48 + 0.16)))
                        dim = in_bar & seg & (~lit)
                        if dim.any():
                            col[dim] = _C_MIXER_DIM
                        if lit.any():
                            vp = v_prog[lit][:, None]
                            vc = np.where(vp < F32(0.55), _C_VU_G, np.where(vp < F32(0.82), _C_VU_Y, _C_VU_R))
                            col[lit] = vc * F32(0.96)
                            mat[lit] = U8(MAT_GLOW)

                    # Glowing rotary EQ knobs only on outer strips (|uh| > 0.45)
                    knob_zone = np.abs(uh) > F32(0.45)
                    if knob_zone.any():
                        ki = np.flatnonzero(knob_zone)
                        uh_k, vh_k = uh[ki], vh[ki]
                        for side_u, kcol in ((-0.68, pal["booth_trim"]), (+0.68, pal["booth_trim2"])):
                            du_k = uh_k - F32(side_u)
                            if not (np.abs(du_k) < F32(0.20)).any():
                                continue
                            for kv in (-0.58, -0.22, +0.14):
                                kd = np.hypot(du_k, (vh_k - F32(kv)) * F32(1.1))
                                k_in = kd <= F32(0.09)
                                k_ring = (kd > F32(0.09)) & (kd < F32(0.16))
                                if k_in.any():
                                    col[ki[k_in]] = _C_MIXER_KNOB
                                if k_ring.any():
                                    col[ki[k_ring]] = kcol * F32(0.70 + 0.25 * energy)
                                    mat[ki[k_ring]] = U8(MAT_GLOW)

                    # Beat-synced BPM pulse cue indicator LED at top center of mixer
                    bpm_on = beat_phase < 0.28
                    if bpm_on:
                        cue_led = (np.abs(uh) < F32(0.14)) & (np.abs(vh + F32(0.86)) < F32(0.07))
                        if cue_led.any():
                            col[cue_led] = pal["laser_c"] * F32(1.1)
                            mat[cue_led] = U8(MAT_GLOW)

                    cf_v = F32(0.68)
                    slot = (np.abs(uh) < F32(0.72)) & (np.abs(vh - cf_v) < F32(0.07))
                    col[slot] = _C_MIXER_SLOT
                    knob_u = F32(self._hand_fader * 0.56)
                    knob = (np.abs(uh - knob_u) < F32(0.11)) & (np.abs(vh - cf_v) < F32(0.16))
                    if knob.any():
                        col[knob] = _C_WHITE * F32(0.96)
                        mat[knob] = U8(MAT_GLOW)

                    gy, gx = hy + py0, hx + px0
                    fb.rgb[gy, gx] = col
                    fb.zbuf[gy, gx] = tv
                    fb.matbuf[gy, gx] = mat

        # Front Booth Crisp Neon Trims + Dual-Trace Oscilloscope Waveform (all batched!)
        k_pulse = F32(0.58 + 0.32 * kick_env)
        s_pulse = F32(0.48 + 0.30 * sub_env)
        trim_c = np.stack(
            [
                pal["booth_trim"] * k_pulse,
                pal["booth_trim2"] * s_pulse,
                pal["booth_trim"] * F32(0.54 + 0.20 * kick_env),
                pal["booth_trim"] * F32(0.52),
                pal["booth_trim2"] * F32(0.52),
                pal["booth_trim"] * F32(0.48 + 0.24 * sub_env),
                pal["booth_trim2"] * F32(0.42 + 0.24 * sub_env),
                pal["booth_trim"] * F32(0.45 + 0.25 * energy),
                pal["booth_trim2"] * F32(0.45 + 0.25 * energy),
                pal["booth_trim"] * F32(0.45 + 0.25 * energy),
                pal["booth_trim2"] * F32(0.45 + 0.25 * energy),
            ],
            axis=0,
        )

        if float(cam.pos[2]) > 0.98:
            idx_wf = np.linspace(0, len(waveform) - 1, _WF_N).astype(I32)
            wf_vals = np.clip(waveform[idx_wf], F32(-1.0), F32(1.0))
            amp = F32(0.20 * (0.76 + 0.44 * energy))
            wy_wf = F32(0.85) + wf_vals * amp
            # Mirrored soft ghost bass reflection trace for pro club LED console depth!
            wy_ghost = F32(0.85) - wf_vals * (amp * F32(0.52))
            pts_wf = np.stack((_WF_X, wy_wf, _WF_Z), axis=-1)
            pts_gh = np.stack((_WF_X, wy_ghost, _WF_Z), axis=-1)
            grad = pal["booth_trim"] * (F32(1.0) - _WF_U) + pal["booth_trim2"] * _WF_U
            wf_col = grad * F32(0.88 + 0.24 * kick_env)
            gh_col = grad * F32(0.32 + 0.16 * sub_env)
            all_a = np.concatenate((_BOOTH_TRIM_A, pts_wf[:-1], pts_gh[:-1]), axis=0)
            all_b = np.concatenate((_BOOTH_TRIM_B, pts_wf[1:], pts_gh[1:]), axis=0)
            all_c = np.concatenate((trim_c, wf_col, gh_col), axis=0)
        else:
            all_a, all_b, all_c = _BOOTH_TRIM_A, _BOOTH_TRIM_B, trim_c

        _draw_lines_fast(fb, cam, all_a, all_b, all_c, mat_id=MAT_GLOW, additive=True, depth_test=True, halo=0.38)

        # Beat-chasing stage front runway LED pips!
        if float(cam.pos[2]) > 1.5:
            lsx, lsy, lsd, lok = cam.project(_STAGE_LED_PTS)
            if lok.any():
                li = np.flatnonzero(lok)
                chase_pos = (beat_phase * 8.0) % 8.0
                dist_c = np.abs(np.abs(li.astype(F32) - F32(7.5)) - F32(chase_pos))
                pip_w = np.clip(F32(1.0) - dist_c * F32(0.45), F32(0.18), F32(1.0)) * F32(0.65 + 0.35 * kick_env)
                pip_col = np.where((li < 8)[:, None], pal["booth_trim"], pal["booth_trim2"]) * pip_w[:, None]
                pr = np.minimum(F32(2.2), np.maximum(F32(0.9), cam.pixel_radius(F32(0.08), lsd[li])))
                stamper.soft_splat(fb, lsx[li], lsy[li], lsd[li] - F32(0.05), pr, pip_col, additive=True, mat_id=MAT_GLOW, depth_test=True)

    # ------------------------------------------------------------------ analytic 3D ribbed speakers & shockwaves
    def _render_speakers_and_shockwaves(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
        sub_env: float,
        kick_env: float,
    ) -> None:
        """Analytic ray-plane ribbed 3D subwoofer cones (23x faster than 12 ellipsoids!) + shockwaves."""
        cam = self._cam
        ux, uy, uz = cam.unnorm_rays()
        W, H = fb.W, fb.H
        flex_scale = F32(1.0 + 0.13 * sub_env + 0.13 * kick_env)
        pump_z = F32(0.06 * sub_env + 0.10 * kick_env)
        trim_gain = F32(0.56 + 0.36 * sub_env)
        ring_glow_gain = F32(0.88 + 0.42 * kick_env)

        trim_a_l, trim_b_l, trim_c_l = [], [], []

        for base_c, R, fwd_w, right_w, world_corners, ta, tb, side in _SPK_PRECOMP:
            tcol = pal["booth_trim"] if side < 0 else pal["booth_trim2"]
            tcol_p = tcol * trim_gain
            trim_a_l.append(ta)
            trim_b_l.append(tb)
            trim_c_l.append(np.broadcast_to(tcol_p.reshape(1, 3), (len(ta), 3)))

            # Check camera faces speaker front face
            to_cam = cam.pos - base_c
            if float(np.dot(to_cam, fwd_w)) > 0.10:
                csx, csy, _, cok = cam.project(world_corners)
                if np.any(cok):
                    if np.all(cok):
                        px0 = max(0, int(math.floor(float(np.min(csx)))) - 2)
                        px1 = min(W - 1, int(math.ceil(float(np.max(csx)))) + 2)
                        py0 = max(0, int(math.floor(float(np.min(csy)))) - 2)
                        py1 = min(H - 1, int(math.ceil(float(np.max(csy)))) + 2)
                    else:
                        px0, px1, py0, py1 = 0, W - 1, 0, H - 1

                    if px1 >= px0 and py1 >= py0:
                        dx = ux[py0 : py1 + 1, px0 : px1 + 1]
                        dy = uy[py0 : py1 + 1, px0 : px1 + 1]
                        dz = uz[py0 : py1 + 1, px0 : px1 + 1]

                        denom = dx * fwd_w[0] + dy * fwd_w[1] + dz * fwd_w[2]
                        # Plane passes through base_c + fwd_w * (0.535 + pump_z * 0.5)
                        p_origin = base_c + fwd_w * (F32(0.535) + pump_z * F32(0.5))
                        num = F32(float(np.dot(p_origin - cam.pos, fwd_w)))
                        valid_r = denom < F32(-1e-4)
                        t = np.where(valid_r, num / np.minimum(denom, F32(-1e-4)), F32(1e9))
                        z_sub = fb.zbuf[py0 : py1 + 1, px0 : px1 + 1]

                        # Project hit points into speaker-front local (lx, ly) coords!
                        rx_w = cam.pos[0] + t * dx - base_c[0]
                        ry_w = cam.pos[1] + t * dy - base_c[1]
                        rz_w = cam.pos[2] + t * dz - base_c[2]
                        lx = rx_w * right_w[0] + rz_w * right_w[2]
                        ly = ry_w

                        # Evaluate BOTH lower woofer (y=0.68, r=0.46) and upper woofer (y=1.96, r=0.38)!
                        r_lo = F32(0.46) * flex_scale
                        r_hi = F32(0.38) * flex_scale
                        d_lo = np.hypot(lx, ly - F32(0.68)) / r_lo
                        d_hi = np.hypot(lx, ly - F32(1.96)) / r_hi
                        rn = np.minimum(d_lo, d_hi)

                        hit = valid_r & (t > F32(cam.near)) & (t < z_sub + F32(0.06)) & (rn <= F32(1.12))
                        if hit.any():
                            hy, hx = np.nonzero(hit)
                            r_h = rn[hy, hx]
                            lx_h = lx[hy, hx]
                            ly_h = ly[hy, hx]
                            is_lo = d_lo[hy, hx] <= d_hi[hy, hx]
                            yc_h = np.where(is_lo, F32(0.68), F32(1.96))
                            r_act = np.where(is_lo, r_lo, r_hi)
                            tv = t[hy, hx]

                            # Smooth ribbed speaker cone + glossy central dome dust cap + pulsing neon ring!
                            col = np.empty((len(tv), 3), F32)
                            mat = np.full(len(tv), U8(MAT_METAL), U8)

                            # Base ribbed cone shading
                            ribs = F32(0.5) + F32(0.5) * np.sin(r_h * F32(28.0))
                            depth_sh = F32(0.55) + F32(0.45) * np.clip(r_h, F32(0.0), F32(1.0))
                            col[:] = (_C_SPK_DISH * (F32(1.0) - ribs[:, None]) + _C_SPK_RIB * ribs[:, None]) * depth_sh[:, None]

                            # Glossy central dome cap (r <= 0.36) with 3D spherical specular highlight!
                            in_cap = r_h <= F32(0.36)
                            if in_cap.any():
                                u_x = lx_h[in_cap] / (r_act[in_cap] * F32(0.36))
                                u_y = (ly_h[in_cap] - yc_h[in_cap]) / (r_act[in_cap] * F32(0.36))
                                u_z = np.sqrt(np.maximum(F32(0.0), F32(1.0) - u_x * u_x - u_y * u_y))
                                ndl = np.maximum(F32(0.0), u_x * F32(0.28) + u_y * F32(0.55) + u_z * F32(0.78))
                                sp = np.power(ndl, F32(6.0)) * F32(0.55)
                                col[in_cap] = _C_SPK_CAP * (F32(0.45) + F32(0.75) * ndl)[:, None] + _C_WHITE * sp[:, None] + tcol * (F32(0.14) * (F32(1.0) - u_z))[:, None]

                            # Bright glowing neon LED surround ring (0.86 <= r <= 1.12)
                            ring_w = np.exp(-np.square((r_h - F32(0.98)) * F32(10.5)))
                            ring_mask = ring_w > F32(0.22)
                            if ring_mask.any():
                                rw = ring_w[ring_mask][:, None]
                                col[ring_mask] = col[ring_mask] * (F32(1.0) - rw * F32(0.82)) + tcol * (rw * ring_glow_gain)
                                mat[ring_mask] = U8(MAT_GLOW)

                            gy, gx = hy + py0, hx + px0
                            fb.rgb[gy, gx] = col
                            fb.zbuf[gy, gx] = tv - F32(0.02)
                            fb.matbuf[gy, gx] = mat

            # Expanding 3D kick shockwave rings pulsing forward from lower woofer!
            if self._shock_phase < 1.25:
                sh_r = 0.42 + self._shock_phase * 1.38
                sh_z = 0.62 + self._shock_phase * 1.55
                fade = max(0.0, 1.0 - self._shock_phase / 1.25) * (0.44 + 0.45 * sub_env)
                if fade > 0.04:
                    local_pts = np.empty((len(_RING_XY), 3), F32)
                    local_pts[:, 0] = _RING_XY[:, 0] * F32(sh_r)
                    local_pts[:, 1] = _RING_XY[:, 1] * F32(sh_r) + F32(0.68)
                    local_pts[:, 2] = F32(sh_z)
                    w_pts = base_c[None, :] + (local_pts @ R.T)
                    sh_col = tcol * F32(fade * 0.80)
                    trim_a_l.append(w_pts[:-1])
                    trim_b_l.append(w_pts[1:])
                    trim_c_l.append(np.broadcast_to(sh_col.reshape(1, 3), (len(w_pts) - 1, 3)))

        if trim_a_l:
            _draw_lines_fast(
                fb, cam,
                np.concatenate(trim_a_l, axis=0),
                np.concatenate(trim_b_l, axis=0),
                np.concatenate(trim_c_l, axis=0),
                mat_id=MAT_GLOW, additive=True, depth_test=True, halo=0.40,
            )

    # ------------------------------------------------------------------ Reference-Accurate 3D DJ Gemma-chan
    def _render_gemma(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
        cam_idx: int,
        beat_phase: float,
        kick_env: float,
        snare_env: float,
        sub_env: float,
        energy: float,
        is_drop: bool,
        is_breakdown: bool,
    ) -> None:
        """Render official reference-accurate 3D DJ Gemma-chan with procedural DJ choreography!"""
        t = self.t
        beat_bounce = math.exp(-beat_phase * 5.2) * (0.45 + 0.55 * kick_env)
        head_bob = 0.038 * beat_bounce - 0.014 * math.sin(beat_phase * math.tau)
        hair_sway = math.sin(t * 4.2 + beat_phase * math.tau) * (0.12 + 0.16 * energy)

        if self._blink_timer < 0.0:
            expr = "blink"
        elif self._wink_timer > 0.0:
            expr = "wink"
        elif is_drop and self._dj_pose == "point_hype":
            expr = "tease"
        elif is_drop and (self._drop_flash > 0.35 and energy > 0.65):
            expr = "happy"
        elif snare_env > 0.68:
            expr = "talk"
        else:
            expr = "smug"

        pose = self._dj_pose
        if pose == "point_hype":
            arm_l = "decks" if (cam_idx == 3 or not is_drop) else "fist"
            # Bent-elbow hype fist-pump / crowd wave reads much more naturally than straight javelin "point"!
            arm_r = "hype" if is_drop else "wave"
        elif pose == "clap_build":
            arm_l = "clap"
            arm_r = "clap"
        elif pose == "conduct_drop":
            arm_l = "decks"
            arm_r = "conduct"
        else:
            scratch_spd = 13.5 if self._scratch_flash > 0.25 else 8.2
            scratch_spread = 0.52 + 0.15 * math.sin(t * scratch_spd)
            scratch_pitch = 0.96 + 0.08 * math.cos(t * scratch_spd)
            arm_l = (scratch_pitch, scratch_spread, 0.38)

            h = self._hype_arm * 0.65
            fader_pitch = 0.94 + 0.06 * math.sin(t * 6.5)
            fader_spread = max(0.02, 0.16 + 0.20 * self._hand_fader)
            fader_bend = 0.44
            pump = 0.20 * abs(math.sin(beat_phase * math.pi))
            hype_pitch = 2.40 + pump
            hype_spread = 0.48 + 0.12 * math.sin(beat_phase * math.tau)
            hype_bend = 0.36
            arm_r = (
                fader_pitch * (1.0 - h) + hype_pitch * h,
                fader_spread * (1.0 - h) + hype_spread * h,
                fader_bend * (1.0 - h) + hype_bend * h,
            )

        # Gemma stands behind the solid DJ booth (legs/shoes below y=0.85 are hidden behind the booth
        # and on CAM 2 Booth POV seated=True prevents her standing white sock from peeking under her skirt!).
        gemma_pos = np.array([0.0, _GEMMA_Y + 0.34 * _GEMMA_SCALE, _GEMMA_Z], F32)
        gemma_scale = _GEMMA_SCALE
        gemma_yaw = self._gemma_look_yaw + 0.06 * math.sin(t * 1.45)
        gemma_roll = 0.028 * math.sin(beat_phase * math.tau)

        # Full lod=1 on close-up (CAM 4) & over-the-shoulder hair showcase (CAM 2);
        # sleek lod=0 on wide front/crane/aerial stage shots (CAM 1, 3, 5 -> 2x faster character shading!).
        if cam_idx == 3:
            rim_mix = (pal["booth_trim"] * F32(0.5) + pal["booth_trim2"] * F32(0.5)) * F32(0.20 + 0.12 * energy) + pal["rim"] * F32(0.14)
            gemma_rim_lights = ((np.array([0.0, 2.6, -1.6], F32), rim_mix, 5.2),)
            gemma_lod = 1
        elif cam_idx == 1:
            gemma_rim_lights = ()
            gemma_lod = 1
        else:
            gemma_rim_lights = ()
            gemma_lod = 0

        draw_gemma_3d(
            fb,
            self._cam,
            pos=gemma_pos,
            yaw=gemma_yaw,
            pitch=0.032 * beat_bounce,
            roll=gemma_roll,
            scale=gemma_scale,
            outfit="dj",
            expr=expr,
            arm_l=arm_l,
            arm_r=arm_r,
            head_bob=head_bob,
            hair_sway=hair_sway,
            light_dir=_GEMMA_LIGHT_DIR,
            point_lights=gemma_rim_lights,
            headphones=True,
            goggles=False,
            glowstick=None,
            t=t,
            seated=True,
            backpack=False,
            lod=gemma_lod,
        )

        # Bass-pulsing neon LED halo locked onto Gemma's DJ headphone earcups (exact compensated head_y!)
        head_y_world = _GEMMA_Y + (1.43 + head_bob) * gemma_scale
        R_g = _rot_y_mat(gemma_yaw)
        pulse_l = 0.24 + 0.36 * sub_env + 0.20 * kick_env
        cup_pts = np.stack(
            (
                np.array([0.0, head_y_world - 0.02 * gemma_scale, _GEMMA_Z], F32) + F32(gemma_scale) * (R_g @ np.array([-0.318, 0.0, 0.01], F32)),
                np.array([0.0, head_y_world - 0.02 * gemma_scale, _GEMMA_Z], F32) + F32(gemma_scale) * (R_g @ np.array([+0.318, 0.0, 0.01], F32)),
            ),
            axis=0,
        )
        csx, csy, cz, cok = self._cam.project(cup_pts)
        if cok.any():
            ci = np.flatnonzero(cok)
            r_px = np.clip(self._cam.pixel_radius(F32(0.115 * gemma_scale), cz[ci]), F32(1.3), F32(5.8))
            c_cols = np.stack((GEMMA["accent"], GEMMA["accent2"]), axis=0)[ci] * F32(pulse_l)
            fb.get_stamper().soft_splat(
                fb, csx[ci], csy[ci], cz[ci] - F32(0.05), r_px, c_cols,
                additive=True, mat_id=MAT_GLOW, depth_test=True,
            )

    # ------------------------------------------------------------------ sleek 3D bouncing crowd & glowsticks
    def _render_crowd(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
        beat_phase: float,
        kick_env: float,
        energy: float,
        is_drop: bool,
    ) -> None:
        """Render sleek backlit 3D bouncing crowd with procedural waves, cheering arms & glowstick trails."""
        cam = self._cam
        n = len(self._crowd_x)
        if n == 0:
            return

        dx_cam = self._crowd_x - cam.pos[0]
        dz_cam = self._crowd_z - cam.pos[2]
        cam_dist2 = dx_cam * dx_cam + dz_cam * dz_cam
        # Keep immediate lens clear so foreground clubbers never turn into giant blobs
        min_d = 2.95 if float(cam.pos[2]) > 2.0 else 1.85
        vis_p = cam_dist2 > F32(min_d * min_d)
        if not np.any(vis_p):
            return

        iv = np.flatnonzero(vis_p)
        cx = self._crowd_x[iv]
        cz = self._crowd_z[iv]
        h = self._crowd_h[iv]
        ph = self._crowd_ph[iv]
        al_p = self._crowd_al[iv]
        ar_p = self._crowd_ar[iv]
        gl_p = self._crowd_gl[iv]

        t = self.t
        beat_ang = beat_phase * math.tau
        drop_boost = 0.11 if is_drop else 0.0
        cmode = _CROWD_MODES[self._crowd_mode_idx % len(_CROWD_MODES)]

        if cmode == "stadium_wave":
            hop = np.maximum(F32(0.0), np.sin(F32(t * 4.2) - cx * F32(0.75))) * F32(0.16 + 0.12 * kick_env + drop_boost)
            wave = np.sin(F32(t * 4.2) - cx * F32(0.75)) * F32(0.14)
        elif cmode == "ripple_out":
            rad_d = np.hypot(cx * F32(0.6), cz - F32(1.8))
            hop = np.abs(np.sin(F32(beat_ang * 0.5) - rad_d * F32(0.85))) * F32(0.12 + 0.16 * kick_env + drop_boost)
            wave = np.sin(F32(t * 6.0) - rad_d * F32(0.7)) * F32(0.12)
        elif cmode == "drop_frenzy":
            hop = np.abs(np.sin(F32(beat_ang) + ph * F32(0.5))) * F32(0.14 + 0.16 * kick_env + drop_boost)
            wave = np.sin(F32(t * 8.4) + ph) * F32(0.13)
        else:
            hop = np.abs(np.sin(F32(beat_ang * 0.5) + ph * F32(0.4))) * F32(0.10 + 0.13 * kick_env + drop_boost)
            wave = np.sin(F32(t * 6.2) + ph) * F32(0.10)

        # Subtle rhythmic head/shoulder groove sway
        groove = np.sin(F32(t * 3.8) + ph) * F32(0.045)
        stage_prox = np.clip(F32(1.0) - (cz - F32(2.2)) * F32(1.0 / 8.5), F32(0.24), F32(1.0))
        rim_gain = stage_prox * F32(0.34 + 0.44 * energy + 0.16 * kick_env)
        side_t = np.clip((cx + F32(4.5)) * F32(1.0 / 9.0), F32(0.0), F32(1.0))[:, None]
        rim_col = pal["crowd_rim"] * (F32(1.0) - side_t) + pal["booth_trim"] * side_t

        # Sleeker stylized clubber silhouettes (tighter proportions -> zero snowman blobs!)
        pts_list = [
            np.stack((cx, F32(0.46) * h + hop * F32(0.45), cz), axis=-1),
            np.stack((cx + groove * F32(0.4), F32(0.74) * h + hop * F32(0.66), cz), axis=-1),
            np.stack((cx + groove * F32(0.7), F32(0.98) * h + hop * F32(0.84), cz), axis=-1),
            np.stack((cx - F32(0.15) * h + groove * F32(0.7), F32(1.02) * h + hop * F32(0.86), cz), axis=-1),
            np.stack((cx + F32(0.15) * h + groove * F32(0.7), F32(1.02) * h + hop * F32(0.86), cz), axis=-1),
            np.stack((cx + groove, F32(1.27) * h + hop, cz), axis=-1),
        ]
        rad_list = [
            F32(0.175) * h,
            F32(0.185) * h,
            F32(0.175) * h,
            F32(0.115) * h,
            F32(0.115) * h,
            F32(0.132) * h,
        ]
        col_list = [
            _C_SIL_DARK + rim_col * (rim_gain * F32(0.12))[:, None],
            _C_SIL_DARK + rim_col * (rim_gain * F32(0.22))[:, None],
            _C_SIL_DARK + rim_col * (rim_gain * F32(0.36))[:, None],
            _C_SIL_DARK + rim_col * (rim_gain * F32(0.48))[:, None],
            _C_SIL_DARK + rim_col * (rim_gain * F32(0.48))[:, None],
            _C_SIL_DARK * F32(1.15) + rim_col * (rim_gain * F32(0.76))[:, None],
        ]

        all_pts = np.concatenate(pts_list, axis=0)
        all_rad = np.concatenate(rad_list, axis=0)
        all_col = np.concatenate(col_list, axis=0)

        sx, sy, dep, ok = cam.project(all_pts)
        if np.any(ok):
            sel = np.flatnonzero(ok)
            r_px = np.minimum(cam.pixel_radius(all_rad[sel], dep[sel]), F32(5.4))
            fb.get_stamper().stamp_discs(
                fb, sx[sel], sy[sel], dep[sel], r_px, all_col[sel], mat_id=MAT_CHAR, dome=0.38,
            )

        # Batched vectorized cheering arms (90x faster than Python-loop draw_line_3d!)
        arm_l_up = (al_p > F32(0.50)) | is_drop
        arm_r_up = (ar_p > F32(0.44)) | is_drop
        arm_top_y = F32(1.52 + 0.13 * energy + drop_boost) * h + hop
        sh_y = F32(1.03) * h + hop * F32(0.86)
        arm_p0_l, arm_p1_l, arm_col_l = [], [], []
        for is_up, side_s, w_mul in ((arm_l_up, -1.0, 1.0), (arm_r_up, +1.0, -1.0)):
            if not np.any(is_up):
                continue
            ia = np.flatnonzero(is_up)
            gr = groove[ia]
            p_sh = np.stack((cx[ia] + F32(side_s * 0.16) * h[ia] + gr * F32(0.7), sh_y[ia], cz[ia]), axis=-1)
            p_el = np.stack(
                (
                    cx[ia] + F32(side_s * 0.25) * h[ia] + wave[ia] * F32(w_mul * 0.45) + gr,
                    (sh_y[ia] + arm_top_y[ia]) * F32(0.5),
                    cz[ia] - F32(0.02),
                ),
                axis=-1,
            )
            p_hn = np.stack(
                (
                    cx[ia] + F32(side_s * 0.22) * h[ia] + wave[ia] * F32(w_mul) + gr,
                    arm_top_y[ia] + (F32(0.04) if side_s > 0 else F32(0.0)),
                    cz[ia] - F32(0.04),
                ),
                axis=-1,
            )
            c_up = _C_SIL_DARK + rim_col[ia] * (rim_gain[ia] * F32(0.52))[:, None]
            c_hi = _C_SIL_DARK + rim_col[ia] * (rim_gain[ia] * F32(0.70))[:, None]
            arm_p0_l.extend((p_sh, p_el))
            arm_p1_l.extend((p_el, p_hn))
            arm_col_l.extend((c_up, c_hi))
        if arm_p0_l:
            _draw_lines_fast(
                fb, cam,
                np.concatenate(arm_p0_l, axis=0),
                np.concatenate(arm_p1_l, axis=0),
                np.concatenate(arm_col_l, axis=0),
                mat_id=MAT_CHAR, additive=False, depth_test=True, width2=True,
            )

        # Neon crowd glowsticks + energetic drop motion-blur trails!
        has_gl = arm_r_up & (gl_p > 0)
        if np.any(has_gl):
            ig = np.flatnonzero(has_gl)
            gx0 = cx[ig] + F32(0.22) * h[ig] - wave[ig] + groove[ig]
            gy0 = arm_top_y[ig] + F32(0.04)
            gz0 = cz[ig] - F32(0.04)
            gx1 = gx0 - wave[ig] * F32(1.35) + F32(0.04)
            gy1 = gy0 + F32(0.32) * h[ig]
            gz1 = gz0 - F32(0.03)
            p0 = np.stack((gx0, gy0, gz0), axis=-1)
            p1 = np.stack((gx1, gy1, gz1), axis=-1)
            g_pal = np.stack((pal["laser_l"], pal["laser_r"], pal["laser_c"]), axis=0)
            g_col = g_pal[(gl_p[ig] - 1) % 3] * F32(0.84 + 0.24 * energy)

            if is_drop or energy > 0.65:
                # Subtle curved waving glowstick light-trail arc!
                p_trail = p1.copy()
                p_trail[:, 0] += wave[ig] * F32(1.6)
                p_trail[:, 1] -= F32(0.06) * h[ig]
                gl_a = np.concatenate((p0, p1), axis=0)
                gl_b = np.concatenate((p1, p_trail), axis=0)
                gl_c = np.concatenate((g_col, g_col * F32(0.45)), axis=0)
            else:
                gl_a, gl_b, gl_c = p0, p1, g_col

            _draw_lines_fast(fb, cam, gl_a, gl_b, gl_c, mat_id=MAT_GLOW, additive=True, depth_test=True, halo=0.45)

            tsx, tsy, tdep, tok = cam.project(p1)
            if np.any(tok):
                ti = np.flatnonzero(tok)
                fb.get_stamper().soft_splat(
                    fb, tsx[ti], tsy[ti], tdep[ti],
                    np.clip(cam.pixel_radius(F32(0.11), tdep[ti]), F32(1.2), F32(3.6)),
                    g_col[ti] * F32(0.45), additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

    # ------------------------------------------------------------------ lasers, truss, motes & confetti
    def _render_truss_lasers_and_fx(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        beams: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]],
        *,
        hat_env: float,
        energy: float,
    ) -> None:
        """Render overhead 3D truss, strip-oriented volumetric lasers, emitter flares, dust motes & confetti."""
        cam = self._cam
        stamper = fb.get_stamper()

        # 1. Overhead 3D steel lighting truss (fully vectorized batched line pass!)
        t_col = _C_TRUSS + _C_TRUSS_HI * F32(0.22 + 0.30 * self._strobe_env)
        _draw_lines_fast(fb, cam, _TRUSS_SEGS[0], _TRUSS_SEGS[1], t_col, mat_id=MAT_METAL, additive=False, depth_test=True)

        # 2. Strip-Oriented Volumetric 3D Laser Beams with Fused Inner Laser Cores!
        em_pts, em_cols = [], []
        em_gain = F32(0.72 + 0.28 * hat_env)
        for orig, targ, col, r_s, r_e, inten in beams:
            if inten <= 0.02:
                continue
            has_core = r_s <= 0.08
            _draw_volumetric_beam_fast(
                fb, cam, orig, targ, r_start=r_s, r_end=r_e, color=col,
                intensity=inten, with_core=has_core, mat_id=MAT_GLOW,
            )
            if has_core:
                em_pts.append(orig)
                em_cols.append((col * F32(0.52) + _C_WHITE * F32(0.58)) * em_gain)

        # 3. Combine emitter spotlight flares, pyro confetti/sparks & haze dust motes into ONE soft_splat!
        sp_sx, sp_sy, sp_sd, sp_sr, sp_sc = [], [], [], [], []

        if em_pts:
            esx, esy, edep, eok = cam.project(np.array(em_pts, F32))
            if np.any(eok):
                ei = np.flatnonzero(eok)
                sp_sx.append(esx[ei])
                sp_sy.append(esy[ei])
                sp_sd.append(edep[ei] - F32(0.1))
                sp_sr.append(np.clip(cam.pixel_radius(F32(0.18), edep[ei]), F32(1.3), F32(5.5)))
                sp_sc.append(np.array(em_cols, F32)[ei])

        alive = self._conf_life > F32(0.02)
        if np.any(alive):
            ia = np.flatnonzero(alive)
            csx, csy, cdep, cok = cam.project(self._conf_pos[ia])
            if np.any(cok):
                ci = np.flatnonzero(cok)
                idx = ia[ci]
                fade = np.clip(self._conf_life[idx] / np.maximum(self._conf_max[idx], F32(0.2)), F32(0.0), F32(1.0))
                shimmer = F32(0.65) + F32(0.35) * np.sin(F32(self.t * 14.0) + self._conf_ph[idx])
                sp_sx.append(csx[ci])
                sp_sy.append(csy[ci])
                sp_sd.append(cdep[ci])
                sp_sr.append(np.clip(cam.pixel_radius(F32(0.055), cdep[ci]), F32(0.75), F32(2.2)))
                sp_sc.append(self._conf_col[idx] * (fade * shimmer * F32(0.88))[:, None])

        t = self.t
        mpos = self._mote_pos.copy()
        mpos[:, 0] += np.sin(F32(t * 0.45) + self._mote_ph) * F32(0.35)
        mpos[:, 1] += np.cos(F32(t * 0.38) + self._mote_ph * F32(1.3)) * F32(0.25)
        msx, msy, mdep, mok = cam.project(mpos)
        if np.any(mok):
            mi = np.flatnonzero(mok)
            mpal = np.stack((pal["laser_l"], pal["laser_r"], pal["strobe"]), axis=0)
            twinkle = (F32(0.45) + F32(0.55) * np.sin(F32(t * 2.2) + self._mote_ph[mi])) * F32(0.32 + 0.22 * energy)
            sp_sx.append(msx[mi])
            sp_sy.append(msy[mi])
            sp_sd.append(mdep[mi])
            sp_sr.append(np.full(len(mi), F32(0.82), F32))
            sp_sc.append(mpal[self._mote_col_i[mi]] * twinkle[:, None])

        if sp_sx:
            stamper.soft_splat(
                fb,
                np.concatenate(sp_sx),
                np.concatenate(sp_sy),
                np.concatenate(sp_sd),
                np.concatenate(sp_sr),
                np.concatenate(sp_sc, axis=0),
                additive=True, mat_id=MAT_STAR, depth_test=True,
            )

    # ------------------------------------------------------------------ core 3D render pipeline
    def _render_3d(self, fb: FrameBuffer3D, telem: Telemetry, mode: str) -> None:
        H, W = fb.H, fb.W
        if H < 2 or W < 1:
            return
        pal = self._palette()
        vkey = self._variant_key()

        def _f(name: str, default: float) -> float:
            v = float(getattr(telem, name, default)) if telem is not None else default
            return default if not math.isfinite(v) else max(0.0, min(1.0, v))

        beat_phase = _f("beat_phase", (self.t * 2.75) % 1.0)
        beat_index = int(getattr(telem, "beat_index", 0)) if telem is not None else 0
        kick_env = _f("kick_env", 0.3)
        snare_env = _f("snare_env", 0.2)
        hat_env = _f("hat_env", 0.2)
        sub_env = _f("sub_env", 0.35)
        pad_env = _f("pad_env", 0.3)
        fx_env = _f("fx_env", 0.12)
        energy = _f("energy", 0.5)
        stereo_w = _f("stereo_width", 0.45)
        l_rms = _f("l_rms", 0.42)
        r_rms = _f("r_rms", 0.42)
        is_drop = bool(getattr(telem, "is_drop", False)) if telem is not None else False
        is_breakdown = bool(getattr(telem, "is_breakdown", False)) if telem is not None else False

        fft_bands = getattr(telem, "fft_bands", None) if telem is not None else None
        if fft_bands is None or len(fft_bands) < _EQ_N:
            fft_bands = np.full(_EQ_N, 0.35, dtype=F32)
        else:
            fft_bands = np.clip(np.nan_to_num(np.asarray(fft_bands[:_EQ_N], F32), nan=0.0), F32(0.0), F32(1.0))

        fft_peaks = getattr(telem, "fft_peaks", None) if telem is not None else None
        if fft_peaks is None or len(fft_peaks) < _EQ_N:
            fft_peaks = np.clip(fft_bands + F32(0.10), F32(0.0), F32(1.0))
        else:
            fft_peaks = np.clip(np.nan_to_num(np.asarray(fft_peaks[:_EQ_N], F32), nan=0.0), F32(0.0), F32(1.0))

        waveform = getattr(telem, "waveform", None) if telem is not None else None
        if waveform is None or len(waveform) < 8:
            waveform = np.zeros(64, dtype=F32)
        else:
            waveform = np.clip(np.nan_to_num(np.asarray(waveform, F32), nan=0.0), F32(-1.0), F32(1.0))

        # 1. Configure active procedural 3D camera
        cam_idx = self._configure_camera(W, H, is_drop)

        # 2. Compute concert-sculpted procedural 3D volumetric laser rig
        beams = self._compute_lasers(pal, stereo_w, snare_env, fx_env, beat_index, beat_phase, is_drop, is_breakdown)

        # 3. Architectural club lighting rig (2 combined dynamic lights -> 2x faster static mesh shading!)
        eq_avg = float(np.mean(fft_bands))
        arch_lights = (
            (np.array([-2.6, 2.0, 0.85], F32), pal["booth_trim"] * F32(0.58 + 0.42 * sub_env), 6.2),
            (np.array([+2.6, 2.2, 0.85], F32), pal["booth_trim2"] * F32(0.58 + 0.42 * kick_env) + pal["strobe"] * F32(0.24 + 0.60 * self._strobe_env), 6.8),
        )

        # 4. Backdrop sky dome + misty reflective 3D neon dancefloor grid & laser spots
        self._render_backdrop_and_floor(
            fb, pal, vkey, beams,
            sub_env=sub_env, kick_env=kick_env, pad_env=pad_env, energy=energy, eq_avg=eq_avg,
        )

        # 5. Static 3D club architecture (pruned hidden faces!)
        sv, st, sc, sm = _STATIC_MESH
        rasterize_triangles(
            fb, self._cam, sv, st, sc, mat_ids=sm,
            light_dir=_ARCH_LIGHT_DIR, light_col=_C_ARCH_LGT,
            amb_sky=pal["amb_sky"], amb_gnd=pal["amb_gnd"],
            point_lights=arch_lights, fog_col=pal["sky_bot"], fog_dist=36.0,
            cull_back=True, spec_strength=0.25, spec_power=28.0,
        )

        # 6. Towering 3D 16-Band Segmented LED Equalizer Wall
        self._render_eq_wall(fb, pal, fft_bands, fft_peaks, energy)

        # 7. Flanking 3D Subwoofer Analytic Ribbed Woofers, Neon Trims & Kick Shockwave Rings
        self._render_speakers_and_shockwaves(fb, pal, sub_env=sub_env, kick_env=kick_env)

        # 8. Analytic 3D Spinning Vinyl Turntables, Tonearms, Live VU Mixer & Dual-Trace Waveform
        self._render_decks_and_mixer(
            fb, pal, l_rms=l_rms, r_rms=r_rms, kick_env=kick_env, sub_env=sub_env,
            energy=energy, beat_phase=beat_phase, waveform=waveform,
        )

        # 9. Official Reference-Accurate 3D DJ Gemma-chan
        self._render_gemma(
            fb, pal, cam_idx=cam_idx, beat_phase=beat_phase, kick_env=kick_env, snare_env=snare_env,
            sub_env=sub_env, energy=energy, is_drop=is_drop, is_breakdown=is_breakdown,
        )

        # 10. Sleek 3D Bouncing Rave Crowd with Procedural Waves, Rim-Light & Glowstick Trails
        self._render_crowd(
            fb, pal, beat_phase=beat_phase, kick_env=kick_env, energy=energy, is_drop=is_drop,
        )

        # 11. Overhead 3D Steel Lighting Truss + Strip-Oriented Volumetric Lasers + Confetti/Sparks + Motes
        self._render_truss_lasers_and_fx(fb, pal, beams, hat_env=hat_env, energy=energy)

        # 12. Post-Processing
        blocks = mode == "blocks"
        fb.rgb[:] = add_bloom(fb.rgb, threshold=0.78, strength=0.28 if blocks else 0.12, radius=2)
        fb.rgb[:] = apply_vignette(fb.rgb, strength=0.20)
        fb.rgb[:] = tonemap_soft(fb.rgb, exposure=0.98 if blocks else 1.00)

    # ------------------------------------------------------------------ Scene render entrypoints
    def render(self, cv, mode: str = "ascii", telem: Telemetry | None = None) -> None:
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        self.ensure_size(cv.w, cv.h)
        H = max(2, cv.h * 2)
        W = max(1, cv.w)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        elif self._fb.H != H or self._fb.W != W:
            self._fb.resize(H, W)
            self._held = None

        self._render_3d(self._fb, telem, mode)
        self._held = blit_semantic(
            cv,
            self._fb,
            mode=mode,
            held=self._held,
            edge_strength=0.0,
            gamma=0.92,
            floor=0.055,
            bgfill=0.30,
        )
        self.draw_overlay(cv, telem)

    def draw_pixels(self, px: np.ndarray, telem: Telemetry | None = None) -> np.ndarray:
        """Fallback pixel entrypoint if invoked directly by tests."""
        H, W = px.shape[0], px.shape[1]
        if H < 2 or W < 1:
            return px
        if telem is None:
            telem = Telemetry.synthetic(self.t, self.default_genre)
        if self._fb is None:
            self._fb = FrameBuffer3D(H, W)
        elif self._fb.H != H or self._fb.W != W:
            self._fb.resize(H, W)
        self._render_3d(self._fb, telem, "blocks")
        px[:] = self._fb.rgb
        return px

    # ------------------------------------------------------------------ Minimal crisp camera/deck overlay
    def draw_overlay(self, cv, telem: Telemetry | None = None) -> None:
        w, h = cv.w, cv.h
        if w < 64 or h < 18 or telem is None:
            return
        row = h - 3
        if row < 2:
            return
        vkey = self._variant_key()
        cam_idx = 2 if vkey == "stage_orbit" else self._cam_idx
        cam_tag = "CAM · 3D CRANE ORBIT" if vkey == "stage_orbit" else _CAM_LABELS[cam_idx % len(_CAM_LABELS)]
        is_drop = bool(getattr(telem, "is_drop", False))
        rev = bool(getattr(telem, "break_reversed", False))
        spd = float(getattr(telem, "break_speed", 1.0))
        if not math.isfinite(spd):
            spd = 1.0

        cv.text(2, row, f"◉ {cam_tag}", (0.58, 0.86, 1.0), alpha=0.72)

        if is_drop:
            badge = "◆ DROP ◆"
            col = (1.0, 0.92, 0.48) if int(self.t * 8) % 2 == 0 else (1.0, 0.45, 0.82)
            cv.text(w - len(badge) - 2, row, badge, col, alpha=0.88)
        elif w >= 88:
            deck_tag = f"<A {spd:+.1f}x" if rev else f"A> {spd:.1f}x"
            cv.text(w - len(deck_tag) - 2, row, deck_tag, (0.98, 0.62, 0.84), alpha=0.70)
