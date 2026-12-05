# SPDX-License-Identifier: AGPL-3.0-or-later
"""DJ Gemma-chan Rave 3D — procedural multi-cam club booth, decks & breakbeat rave.

True Z-buffered 3D underground rave club built on `_gfx3d.py` and `_characters.py`:
  - Official reference-accurate 3D DJ Gemma-chan (flowing wavy sky-cyan hair with
    NO twin-tails, deep navy beret + white-rimmed 4-color Google `G` badge, half-lidded
    smug/happy sky-blue eyes, crisp white sailor blouse + big navy bow + navy pleated
    suspender skirt with gold diamond buttons, bass-pulsing LED DJ headphones, and
    procedural DJ performance choreography: vinyl scratching, crossfading, rhythmic
    clapping, conducting, and her iconic smug pointing hype pose!).
  - Raised 3D stage riser, beveled DJ booth console with live 3D front waveform panel,
    twin analytic 3D spinning vinyl turntables (grooves, anisotropic specular sheen,
    strobe pitch dots, rotating cue marks synced to `break_speed` & `break_reversed`,
    colored labels, 3D chrome tonearms) & live L/R VU meter + animated crossfader mixer.
  - Towering curved 16-band 3D segmented LED Equalizer monolith wall responding live to
    `fft_bands` & `fft_peaks` with per-track evolving neon accent palettes.
  - Flanking angled 3D bass subwoofer speaker stacks with neon edge trims, physically
    flexing 3D woofer cones on `sub_env`/`kick_env`, and expanding 3D kick shockwaves.
  - Overhead 3D steel lighting truss rig with emitter spotlights and 5 procedurally
    choreographed volumetric 3D laser show modes (fan sweeps, crisscross cages, tunnel
    cones, beat strobe chases, liquid-sky sheets) casting live glowing spots onto the
    reflective 3D neon dancefloor grid, plus drop/mix stage spark & confetti cannons!
  - Depth-sorted 3D bouncing rave crowd with sleek backlit silhouettes, smooth raised
    cheering arms, procedural wave choreography & waving neon glowsticks.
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
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    draw_volumetric_beam_3d,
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
        "haze": hex_rgb("#1f0f3d"),
        "floor_base": hex_rgb("#070611"),
        "grid": hex_rgb("#1c6494"),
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
        "haze": hex_rgb("#340a50"),
        "floor_base": hex_rgb("#080513"),
        "grid": hex_rgb("#8e249c"),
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
        "sky_top": hex_rgb("#09061a"),
        "sky_bot": hex_rgb("#3e122c"),
        "haze": hex_rgb("#882e2a"),
        "floor_base": hex_rgb("#0e0814"),
        "grid": hex_rgb("#a84834"),
        "laser_l": hex_rgb("#ff922e"),
        "laser_r": hex_rgb("#24e4d6"),
        "laser_c": hex_rgb("#ff407c"),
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

# Curated procedural lighting accent shifts cycled/blended across tracks & phrases
# Each tuple: (laser_l, laser_r, laser_c, eq_lo, eq_mid, eq_hi, booth_trim, booth_trim2, haze, crowd_rim)
_SHOW_ACCENTS = (
    # 0: Electric Cyan & Hot Magenta (classic warehouse)
    (
        hex_rgb("#00e4ff"), hex_rgb("#ff2a98"), hex_rgb("#3cf280"),
        hex_rgb("#00b8f0"), hex_rgb("#7c3ef2"), hex_rgb("#f02c96"),
        hex_rgb("#2ce8ff"), hex_rgb("#ff3eb0"), hex_rgb("#1f0f3d"), hex_rgb("#f03ea8"),
    ),
    # 1: Acid Emerald & Deep Cobalt Ultraviolet (jungle dubplate)
    (
        hex_rgb("#2cf89c"), hex_rgb("#5e64ff"), hex_rgb("#00e8ff"),
        hex_rgb("#18d888"), hex_rgb("#2294ff"), hex_rgb("#9a4eff"),
        hex_rgb("#2cf89c"), hex_rgb("#6874ff"), hex_rgb("#0c243a"), hex_rgb("#28e8a8"),
    ),
    # 2: Amber Gold & Electric Orchid (festival peak)
    (
        hex_rgb("#ffaa2e"), hex_rgb("#e838ff"), hex_rgb("#2ef0e8"),
        hex_rgb("#26dcd4"), hex_rgb("#d23eff"), hex_rgb("#ffb430"),
        hex_rgb("#ffaa32"), hex_rgb("#e842ff"), hex_rgb("#381236"), hex_rgb("#ff7854"),
    ),
    # 3: Crimson Ruby & Ice Aqua (techstep 3 AM)
    (
        hex_rgb("#ff3062"), hex_rgb("#28ecff"), hex_rgb("#ffe048"),
        hex_rgb("#20d0f5"), hex_rgb("#ff2e74"), hex_rgb("#ff8a30"),
        hex_rgb("#28ecff"), hex_rgb("#ff3868"), hex_rgb("#360b24"), hex_rgb("#ff3a70"),
    ),
    # 4: Synth Violet & Mint Laser (atmospheric liquid)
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
_C_CHROME = np.array([0.74, 0.78, 0.86], F32)
_C_TRUSS = np.array([0.22, 0.25, 0.34], F32)
_C_TRUSS_HI = np.array([0.34, 0.38, 0.50], F32)
_C_VU_G = np.array([0.12, 0.90, 0.40], F32)
_C_VU_Y = np.array([0.96, 0.80, 0.12], F32)
_C_VU_R = np.array([0.96, 0.18, 0.28], F32)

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
_BOX_TRIS = np.array(
    [
        [4, 5, 6], [4, 6, 7],  # +Z front
        [1, 0, 3], [1, 3, 2],  # -Z back
        [7, 6, 2], [7, 2, 3],  # +Y top
        [0, 1, 5], [0, 5, 4],  # -Y bottom
        [5, 1, 2], [5, 2, 6],  # +X right
        [0, 4, 7], [0, 7, 3],  # -X left
    ],
    dtype=I32,
)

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
# Gemma stands in a recessed DJ platform pit so her waist/elbows align naturally with the decks
_GEMMA_Y = 0.22
_GEMMA_Z = -0.34
_GEMMA_SCALE = 1.26

_SPK_SPECS = (
    (-3.08, _STAGE_Y, 0.28, +0.28, -1.0),
    (+3.08, _STAGE_Y, 0.28, -0.28, +1.0),
)
_EQ_N = 16
_EQ_SEGMENTS = 10


# -----------------------------------------------------------------------------
# Compact Mesh Builder & Precomputed Static Club Geometry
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
        self._verts.append(v)
        self._tris.append(_BOX_TRIS + I32(base))
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        if face_tint is not None:
            for fi in range(6):
                cols[2 * fi : 2 * fi + 2] *= F32(face_tint[fi])
        self._cols.append(cols)
        self._mats.append(np.full(12, int(mat), U8))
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
    """Precompute static 3D club architecture, pre-baked EQ brick bank & truss rig."""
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
    # Recessed dark front LED waveform screen backing
    mb.add_box(0.0, 0.85, 1.035, 1.38, 0.27, 0.03, np.array([0.02, 0.025, 0.05], F32))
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

    # 4. Curved 16-Band EQ Wall Backing Monoliths + Pre-baked 16x10 LED Brick Bank
    eq_verts_list: list[np.ndarray] = []
    eq_tris_list: list[np.ndarray] = []
    eq_band_of_tri: list[int] = []
    eq_seg_of_tri: list[int] = []
    eq_frac_of_tri: list[float] = []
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
                   face_tint=(0.85, 0.70, 1.10, 0.4, 0.90, 0.90))

        cyw, syw = F32(math.cos(eyaw)), F32(math.sin(eyaw))
        in_gemma_x = abs(u) < 0.26

        for k in range(_EQ_SEGMENTS):
            yc = y_base + k * seg_step + seg_hy
            v = _BOX_CORNERS.copy()
            v[:, 0] *= F32(0.172)
            v[:, 1] *= F32(seg_hy)
            v[:, 2] *= F32(0.115)
            vx = v[:, 0] * cyw + v[:, 2] * syw
            vz = -v[:, 0] * syw + v[:, 2] * cyw
            v[:, 0] = vx + F32(ex)
            v[:, 1] += F32(yc)
            v[:, 2] = vz + F32(ez + 0.03)

            eq_verts_list.append(v)
            eq_tris_list.append(_BOX_TRIS + I32(eq_vc))
            frac = (k + 0.5) / _EQ_SEGMENTS
            # Recessed silhouette contrast zone behind Gemma so her cyan hair & white sailor blouse pop!
            dim = 0.20 if (in_gemma_x and 1.25 <= yc <= 2.90) else (0.52 if (abs(u) < 0.34 and 1.35 <= yc <= 2.75) else 1.0)
            eq_band_of_tri.extend([i] * 12)
            eq_seg_of_tri.extend([k] * 12)
            eq_frac_of_tri.extend([frac] * 12)
            eq_center_dim_of_tri.extend([dim] * 12)
            eq_vc += 8

    eq_bank = (
        np.concatenate(eq_verts_list, axis=0).astype(F32),
        np.concatenate(eq_tris_list, axis=0).astype(I32),
        np.array(eq_band_of_tri, dtype=I32),
        np.array(eq_seg_of_tri, dtype=I32),
        np.array(eq_frac_of_tri, dtype=F32),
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

    # 7. Precomputed 20-gon unit ring for 3D kick shockwaves
    ang = np.linspace(0.0, math.tau, 21, dtype=F32)
    ring_xy = np.stack((np.cos(ang), np.sin(ang)), axis=-1)

    return static_mesh, eq_bank, truss_segs, ring_xy


_STATIC_MESH, _EQ_BANK, _TRUSS_SEGS, _RING_XY = _build_club_geometry()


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

        # ---- Seeded Procedural Show, Camera, Lighting & DJ Director State ----
        # Uses `self.rng` so every run & every musical phrase evolves organically without fixed loops!
        self._last_bar: int = -1
        self._last_track: int = -1
        self._last_section: str = ""
        self._shot_bar_start: int = 0
        self._shot_bar_len: int = 5
        self._shot_t: float = 0.0
        self._shot_dur: float = 7.5

        self._cam_idx: int = 0
        self._shot_side: float = 1.0          # left/right shoulder or left/right deck
        self._shot_fov: float = 52.0
        self._shot_dutch: float = 0.0         # subtle Dutch roll on high-energy drops
        self._shot_dolly_dir: float = 1.0
        self._shot_dolly_spd: float = 0.35
        self._shot_ang0: float = 0.38         # starting crane azimuth
        self._shot_elev: float = 2.65         # crane/aerial altitude offset
        self._shot_push: float = 0.32         # smooth push-in distance over the shot

        # Non-repeating multi-harmonic orbit seed phases for `stage_orbit`
        self._orbit_ph = self.rng.uniform(0.0, math.tau, 5).astype(F32)

        # Procedural laser show, crowd wave, and accent palette morph state
        self._laser_mode_idx: int = 0
        self._crowd_mode_idx: int = 0
        self._accent_cur_idx: int = 0
        self._accent_tgt_idx: int = 0
        self._accent_blend: float = 1.0
        self._pal_cache: dict[str, np.ndarray] = {}

        # Procedural DJ Gemma-chan performance choreography state
        # Modes: "scratch", "point_hype", "clap_build", "conduct_drop"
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
                cgl_list.append(int(rng_c.choice([0, 1, 2, 3], p=[0.42, 0.22, 0.21, 0.15])))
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

        # Initialize opening shot & palette cleanly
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
        # Keep Sunset Fest anchored in warm amber/teal while subtly shifting secondary laser/EQ accents
        mix_amt = 0.38 if vkey == "sunset_fest" else 0.72
        a0 = _SHOW_ACCENTS[self._accent_cur_idx % len(_SHOW_ACCENTS)]
        a1 = _SHOW_ACCENTS[self._accent_tgt_idx % len(_SHOW_ACCENTS)]
        bt = F32(np.clip(self._accent_blend, 0.0, 1.0))

        out = self._pal_cache
        for k, val in base.items():
            out[k] = val
        for idx, key in enumerate(_ACCENT_KEYS):
            shifted = a0[idx] * (F32(1.0) - bt) + a1[idx] * bt
            out[key] = (base[key] * F32(1.0 - mix_amt) + shifted * F32(mix_amt)).astype(F32)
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
        """Procedurally pick the next camera shot & cinematic motion params from `self.rng` + music."""
        rng = self.rng
        vkey = self._variant_key()
        prev = self._cam_idx

        if forced_cam is not None:
            cam = int(forced_cam) % 5
        elif vkey == "booth_pov":
            # Procedurally alternate intimate Over-the-Shoulder Booth POV & Deck Close-Up
            cam = 3 if (prev == 1 and (chaos > 0.42 or rng.random() < 0.55)) else (1 if prev != 1 else 3)
        elif vkey == "stage_orbit":
            cam = 2
        else:
            # Music-context-weighted procedural shot selection (never repeating the same shot twice!)
            weights = np.array([1.2, 1.15, 1.15, 1.15, 1.0], dtype=np.float64)
            sec_l = section.lower()
            if is_breakdown or "breakdown" in sec_l or "outro" in sec_l:
                # Atmospheric sweeping cranes, rafters aerial & misty Booth POV on breakdowns
                weights = np.array([0.55, 1.45, 1.55, 0.45, 1.85], dtype=np.float64)
            elif "build" in sec_l:
                # Dramatic push-in onto Gemma & decks during tension builds!
                weights = np.array([1.75, 0.60, 0.70, 2.10, 0.45], dtype=np.float64)
            elif chaos > 0.54 or break_reversed:
                # Showcase scratching / reversing vinyl close-up during busy break edits!
                weights = np.array([0.85, 1.25, 0.90, 2.35, 0.75], dtype=np.float64)
            elif is_drop:
                # Dynamic energetic cuts across all 5 iconic angles on drops
                weights = np.array([1.45, 1.25, 1.30, 1.10, 1.15], dtype=np.float64)
            if 0 <= prev < 5:
                weights[prev] *= 0.05  # strongly avoid repeating the identical angle back-to-back
            probs = weights / weights.sum()
            cam = int(rng.choice(5, p=probs))

        self._cam_idx = cam
        self._held = None
        self._shot_t = 0.0

        # Varied musical shot duration (shorter on chaotic drops, languid on breakdowns)
        if is_breakdown:
            self._shot_bar_len = int(rng.integers(6, 10))
            self._shot_dur = float(rng.uniform(8.5, 13.5))
        elif is_drop or chaos > 0.55:
            self._shot_bar_len = int(rng.integers(4, 7))
            self._shot_dur = float(rng.uniform(5.5, 9.5))
        else:
            self._shot_bar_len = int(rng.integers(5, 8))
            self._shot_dur = float(rng.uniform(7.0, 11.0))

        # Randomized per-shot cinematography parameters (focal length, shoulder/deck side, Dutch tilt, dolly)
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
            # Close-up: often favor viewer-left (-1.0) so Gemma's white-rimmed G badge shines clearly!
            if rng.random() < 0.62:
                self._shot_side = -1.0
            self._shot_fov = float(rng.uniform(43.0, 48.0))
        else:
            self._shot_fov = float(rng.uniform(54.0, 60.0))

        # Subtle Dutch roll on energetic drops (calm & level during breakdowns)
        if is_drop and rng.random() < 0.65:
            self._shot_dutch = float(rng.uniform(0.025, 0.068)) * (1.0 if rng.random() < 0.5 else -1.0)
        else:
            self._shot_dutch = float(rng.uniform(-0.018, 0.018))

    def _pick_dj_pose(self, is_drop: bool, is_breakdown: bool, section: str, chaos: float) -> None:
        """Procedurally transition Gemma-chan's DJ performance choreography."""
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
                self._dj_pose = "point_hype"   # Iconic ref #2 smug pointing hype!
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

        # Subtle expressive glance left/right toward active turntable or straight out at the crowd
        if self._dj_pose == "scratch":
            self._gemma_look_target = float(rng.uniform(-0.22, 0.22))
        elif self._dj_pose == "point_hype":
            self._gemma_look_target = float(rng.uniform(-0.14, 0.14))
        else:
            self._gemma_look_target = float(rng.uniform(-0.10, 0.10))

    def _spawn_confetti_burst(self, count: int, pal: dict[str, np.ndarray], high_energy: bool = True) -> None:
        """Launch 3D neon spark & metallic confetti burst from twin stage cannons!"""
        dead = np.flatnonzero(self._conf_life <= F32(0.01))
        if len(dead) == 0:
            # Recycle oldest particles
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

        # Advance 3D confetti/spark cannon physics
        alive = self._conf_life > F32(0.0)
        if np.any(alive):
            ia = np.flatnonzero(alive)
            self._conf_life[ia] = np.maximum(F32(0.0), self._conf_life[ia] - F32(dt))
            # Gentle gravity + aerodynamic drag + papery flutter
            self._conf_vel[ia, 1] -= F32(2.55 * dt)
            drag = F32(math.exp(-dt * 1.15))
            self._conf_vel[ia] *= drag
            swirl = np.sin(F32(self.t * 4.5) + self._conf_ph[ia]) * F32(0.55 * dt)
            self._conf_pos[ia, 0] += self._conf_vel[ia, 0] * F32(dt) + swirl
            self._conf_pos[ia, 1] = np.maximum(F32(0.04), self._conf_pos[ia, 1] + self._conf_vel[ia, 1] * F32(dt))
            self._conf_pos[ia, 2] += self._conf_vel[ia, 2] * F32(dt)

        # Smooth accent palette morph
        if self._accent_blend < 1.0:
            self._accent_blend = min(1.0, self._accent_blend + dt * 0.42)
            if self._accent_blend >= 1.0:
                self._accent_cur_idx = self._accent_tgt_idx

        if telem is None:
            return

        # Vinyl platter rotation synced to break_speed & break_reversed
        rev = bool(getattr(telem, "break_reversed", False))
        spd = float(getattr(telem, "break_speed", 1.0))
        if not math.isfinite(spd):
            spd = 1.0
        direction = -1.0 if (rev or spd < 0.0) else 1.0
        self._vinyl_angle = (self._vinyl_angle + dt * 4.2 * max(0.25, min(3.0, abs(spd))) * direction) % math.tau

        # Snare/FX laser snap + playful wink trigger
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

        # Natural blink cycle
        self._blink_timer -= dt
        if self._blink_timer <= -0.14:
            self._blink_timer = 2.2 + float(self.rng.uniform(0.6, 2.6))

        # Kick subwoofer shockwave ring & subtle bass camera punch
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

        # Drop / breakdown / track-mix event detection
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

        # Crossfader & expressive Gemma look smoothing
        slice_idx = int(getattr(telem, "break_slice_idx", 0))
        target_fader = math.sin(self.t * 1.9 + slice_idx * 0.65) * 0.78
        self._hand_fader += (target_fader - self._hand_fader) * min(1.0, dt * 10.0)
        self._gemma_look_yaw += (self._gemma_look_target - self._gemma_look_yaw) * min(1.0, dt * 3.5)

        # ---- Procedural Music-Driven Show Director Transitions ----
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

        # 1. Track change or major phrase change -> morph stage accent palette, laser mode, crowd wave + confetti!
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
            # Shift laser choreography & crowd wave organically on musical section boundaries
            l_cand = [i for i in range(len(_LASER_MODES)) if i != self._laser_mode_idx]
            self._laser_mode_idx = int(self.rng.choice(l_cand))
            if is_drop:
                self._crowd_mode_idx = int(self.rng.choice([0, 2, 3]))
            elif is_breakdown:
                self._crowd_mode_idx = 1  # atmospheric stadium wave on breakdowns
            else:
                self._crowd_mode_idx = int(self.rng.integers(0, len(_CROWD_MODES)))
            # Subtle accent palette shift on every other section change for continuous visual evolution!
            if self.rng.random() < 0.65:
                self._accent_cur_idx = self._accent_tgt_idx
                cand = [i for i in range(len(_SHOW_ACCENTS)) if i != self._accent_cur_idx]
                self._accent_tgt_idx = int(self.rng.choice(cand))
                self._accent_blend = 0.0
            self._pick_dj_pose(is_drop, is_breakdown, section, chaos)

        if drop_onset or mix_onset:
            self._spawn_confetti_burst(48 if drop_onset else 32, self._palette(), high_energy=drop_onset)

        # 2. Bar-level procedural DJ pose & camera director checks
        if new_bar:
            self._last_bar = bar_idx
            self._dj_pose_bars_left -= 1
            if self._dj_pose_bars_left <= 0:
                self._pick_dj_pose(is_drop, is_breakdown, section, chaos)

            # Rotate laser rig every 8 bars even within long drops so light show never stagnates
            if bar_idx > 0 and bar_idx % 8 == 0:
                l_cand = [i for i in range(len(_LASER_MODES)) if i != self._laser_mode_idx]
                self._laser_mode_idx = int(self.rng.choice(l_cand))
                if self.rng.random() < 0.45:
                    self._accent_cur_idx = self._accent_tgt_idx
                    cand = [i for i in range(len(_SHOW_ACCENTS)) if i != self._accent_cur_idx]
                    self._accent_tgt_idx = int(self.rng.choice(cand))
                    self._accent_blend = 0.0

        # 3. Procedural Camera Cuts (triggered by musical drop/breakdown/section OR varied shot duration)
        bars_elapsed = (bar_idx - self._shot_bar_start) if bar_valid else int(self._shot_t // 1.45)
        time_due = (bars_elapsed >= self._shot_bar_len) if bar_valid else (self._shot_t >= self._shot_dur)
        # Allow punchy cut on major musical transitions (provided current shot held at least 2.0s)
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
        """Compute active procedural 3D camera pose and update `self._cam`."""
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
            # Non-repeating multi-harmonic front-hemisphere 3D crane flight (strictly forward of speakers!)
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
            # (a) Front Crowd Hero with smooth procedural dolly/push-in & subtle Dutch tilt
            sway_x = d_dir * (0.52 * (ease_u - 0.5)) + 0.20 * math.sin(t * 0.42)
            z_pos = 4.78 - self._shot_push * ease_u + 0.12 * math.cos(t * 0.35)
            pos = (sway_x, 2.26 + 0.14 * (ease_u - 0.5) + sh_y, z_pos)
            target = (0.0, 1.58, -0.25)
            fov = self._shot_fov - 1.5 * self._drop_flash
            roll = self._shot_dutch + 0.010 * math.sin(t * 0.45)
        elif cam_idx == 1:
            # (b) Over-the-Shoulder Booth POV (procedurally left OR right shoulder!)
            #     Looking past Gemma's navy beret & flowing wavy sky-cyan hair over BOTH decks & crowd!
            sh_x = side * (1.16 + 0.14 * (ease_u - 0.5))
            pos = (sh_x, 2.74 + 0.10 * math.cos(t * 0.50) + sh_y * 0.5, -2.02 - 0.12 * ease_u)
            target = (-side * 0.24, 1.18, 3.25)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.6 - side * 0.015
        elif cam_idx == 2:
            # (c) Side-Stage Crane Orbit: procedurally varied front-arc sweep (NEVER clips behind speakers!)
            ang = self._shot_ang0 + d_dir * (0.58 * (ease_u - 0.5))
            ang = max(-0.92, min(0.92, ang))
            rad = 4.82 - 0.30 * ease_u
            cy = self._shot_elev + 0.36 * math.sin(ease_u * math.pi) + sh_y
            pos = (rad * math.sin(ang), cy, 0.45 + rad * math.cos(ang))
            target = (0.0, 1.54, 0.04)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.7 - 0.018 * math.sin(ang)
        elif cam_idx == 3:
            # (d) Close-Up Turntable & DJ: intimate low-angle across left OR right spinning vinyl up at Gemma!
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
            # (e) High Rafters Laser Aerial: sweeping overhead angle through truss down onto booth & crowd!
            ang = self._shot_ang0 * 1.1 + d_dir * 0.55 * ease_u
            pos = (2.75 * math.sin(ang), 5.55 + 0.35 * (0.5 - ease_u) + sh_y * 0.4, 5.05 + 0.55 * math.cos(ang))
            target = (0.0, 1.05, 1.15)
            fov = self._shot_fov
            roll = self._shot_dutch * 0.5 + 0.015 * math.cos(ang)

        self._cam.update(pos=pos, target=target, up=(0.0, 1.0, 0.0), fov_deg=fov, roll=roll, W=W, H=H)
        return cam_idx

    # ------------------------------------------------------------------ 5 procedural laser choreographies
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
        """Compute 3D volumetric laser beams across 5 distinct procedural choreography modes!"""
        t = self.t
        spread = 0.52 + 0.52 * stereo_w
        gain = (0.28 if is_breakdown else 0.54) + 0.28 * snare_env + 0.24 * fx_env + 0.20 * self._laser_snap
        if is_drop:
            gain += 0.12 + 0.16 * self._strobe_env
        gain = min(gain, 0.92)

        lmode = _LASER_MODES[self._laser_mode_idx % len(_LASER_MODES)]
        beams: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = []

        if lmode == "crisscross_cage":
            # Intersecting architectural diamond laser cage crossing diagonally across booth & crowd
            phase = math.sin(t * 1.15 + self._laser_seed * 3.0) * 1.45 * spread
            for idx, (ox, ck_l, ck_r, tz) in enumerate((
                (4.10, "laser_l", "laser_r", 4.8),
                (2.35, "laser_r", "laser_l", 6.8),
                (0.90, "laser_c", "laser_c", 8.4),
            )):
                sw = phase * (1.0 if idx % 2 == 0 else -1.0)
                for side, ck in ((-1.0, ck_l), (1.0, ck_r)):
                    orig = np.array([side * ox, 4.44, -1.65], F32)
                    # Cross cleanly over to the opposite side of the club!
                    targ = np.array([-side * (ox * 0.72) + sw, 0.0, tz], F32)
                    beams.append((orig, targ, pal[ck], 0.042, 0.38, gain * 0.44))
            # Front truss cross-bars completing the cage
            for side, ck in ((-1.0, "laser_c"), (1.0, "laser_l")):
                orig = np.array([side * 4.40, 4.82, 2.65], F32)
                targ = np.array([-side * 2.6 + phase * 0.7, 0.0, 2.2 + 3.2 * (0.5 + 0.5 * math.cos(t * 1.3))], F32)
                beams.append((orig, targ, pal[ck], 0.045, 0.44, gain * 0.40))

        elif lmode == "tunnel_cones":
            # Converging rhythmic volumetric tunnel beams pulsing outward radially from stage truss
            rad_pulse = 1.6 + 2.4 * spread + 0.9 * math.sin(beat_phase * math.tau)
            for k in range(6):
                a = (k / 6.0) * math.tau + t * 0.55 + self._laser_seed
                ox = 2.6 * math.cos(a)
                orig = np.array([ox, 4.44, -1.65], F32)
                tx = ox + rad_pulse * math.cos(a)
                tz = 4.6 + 2.6 * (0.5 + 0.5 * math.sin(a))
                ck = ("laser_l", "laser_r", "laser_c")[k % 3]
                beams.append((orig, np.array([tx, 0.0, tz], F32), pal[ck], 0.046, 0.48, gain * 0.44))
            for side, ck in ((-1.0, "laser_l"), (1.0, "laser_r")):
                orig = np.array([side * 4.20, 4.80, 2.65], F32)
                targ = np.array([side * (1.2 + 1.4 * math.sin(t * 1.8)), 0.0, 6.8], F32)
                beams.append((orig, targ, pal[ck], 0.046, 0.46, gain * 0.38))

        elif lmode == "strobe_chase":
            # Rapid sequential left-to-right / center-outward chase synced to beat_index & snare hits
            slots = (-3.8, -2.4, -1.0, +1.0, +2.4, +3.8)
            active_slot = (beat_index * 2 + int(beat_phase * 2.0)) % len(slots)
            for idx, ox in enumerate(slots):
                dist = min(abs(idx - active_slot), len(slots) - abs(idx - active_slot))
                chase_w = 1.0 if dist == 0 else (0.55 if dist == 1 else 0.22)
                ang = math.sin(t * 2.1 + idx * 0.9) * 1.8 * spread
                orig = np.array([ox, 4.44, -1.65], F32)
                targ = np.array([ox * 1.25 + ang, 0.0, 5.2 + 1.8 * math.cos(t * 1.5 + idx)], F32)
                ck = ("laser_l", "laser_c", "laser_r")[idx % 3]
                beams.append((orig, targ, pal[ck], 0.044, 0.42, gain * 0.52 * chase_w))
            for side, ck in ((-1.0, "laser_r"), (1.0, "laser_l")):
                orig = np.array([side * 4.25, 4.80, 2.65], F32)
                targ = np.array([-side * 1.5, 0.0, 6.2], F32)
                beams.append((orig, targ, pal[ck], 0.046, 0.46, gain * 0.40))

        elif lmode == "liquid_sky":
            # Wide sweeping horizontal liquid-sky laser sheet slicing right over the cheering crowd!
            sheet_y = 2.15 + 0.55 * math.sin(t * 1.15)
            for idx, (ox, ck) in enumerate(((-3.9, "laser_l"), (-1.5, "laser_c"), (+1.5, "laser_c"), (+3.9, "laser_r"))):
                sw = math.sin(t * (1.2 + 0.3 * idx) + idx) * 2.2 * spread
                orig = np.array([ox, 4.44, -1.65], F32)
                targ = np.array([ox * 1.35 + sw, sheet_y, 9.2], F32)
                beams.append((orig, targ, pal[ck], 0.050, 0.58, gain * 0.42))
            # Downward crowd anchor beams so the floor still catches vibrant specular pools
            for side, ck in ((-1.0, "laser_l"), (1.0, "laser_r")):
                orig = np.array([side * 3.40, 4.80, 2.65], F32)
                targ = np.array([side * (1.4 + 1.8 * math.sin(t * 1.3)), 0.0, 5.5], F32)
                beams.append((orig, targ, pal[ck], 0.045, 0.46, gain * 0.44))

        else:
            # Classic mirrored stereo fan sweeps
            stage_pairs = (
                (3.75, 0.44, 1.25, "laser_l", "laser_r", 5.8),
                (2.05, 0.26, -1.75, "laser_c", "laser_c", 7.4),
                (0.95, 0.60, 2.25, "laser_r", "laser_l", 8.6),
            )
            for idx, (ox, base_a, freq, ck_l, ck_r, reach_z) in enumerate(stage_pairs):
                sweep = math.sin(t * freq + self._laser_seed * 4.2 + idx * 1.35) * 0.56 * spread
                snap = self._laser_snap * (0.28 if idx % 2 == 0 else -0.24)
                az = base_a * spread + sweep + snap
                pitch_z = reach_z + 2.2 * math.cos(t * (0.9 + 0.35 * idx) + idx)
                for side, ckey in ((-1.0, ck_l), (1.0, ck_r)):
                    orig = np.array([side * ox, 4.44, -1.65], F32)
                    tx = side * ox - side * math.sin(az) * 5.6
                    tz = -1.65 + max(3.0, pitch_z)
                    targ = np.array([tx, 0.0, tz], F32)
                    beams.append((orig, targ, pal[ckey], 0.044, 0.40, gain * 0.44))
            for side, ckey, ph in ((-1.0, "laser_l", 0.0), (1.0, "laser_r", 1.8)):
                orig = np.array([side * 4.25, 4.80, 2.65], F32)
                sw_x = -side * (1.8 + 2.4 * math.sin(t * 1.45 + ph) * spread)
                sw_z = 5.4 + 2.8 * math.cos(t * 1.15 + ph)
                targ = np.array([sw_x, 0.0, sw_z], F32)
                beams.append((orig, targ, pal[ckey], 0.048, 0.48, gain * 0.42))

        # Subtle stage backlight haze shaft BEHIND Gemma (frames silhouette without washing out face!)
        spot_int = 0.12 + 0.08 * self._drop_flash + 0.09 * self._strobe_env
        beams.append(
            (
                np.array([0.0, 4.46, -1.70], F32),
                np.array([0.0, 0.45, -1.15], F32),
                pal["rim"],
                0.20,
                1.30,
                spot_int,
            )
        )

        # Extra drop strobe laser fan burst sweeping outward over crowd
        if self._strobe_env > 0.12:
            for k in (-2, -1, 1, 2):
                orig = np.array([k * 1.25, 4.46, -1.65], F32)
                targ = np.array([k * 3.0 + math.sin(t * 7.0 + k) * 1.1, 0.2, 7.6], F32)
                beams.append((orig, targ, pal["strobe"], 0.032, 0.30, self._strobe_env * 0.25))

        return beams

    # ------------------------------------------------------------------ sky & reflective dancefloor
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
        """Analytic club ceiling/sky dome + reflective 3D neon dancefloor grid & laser pools."""
        cam = self._cam
        rx, ry, rz = cam.ray_dirs()

        up_t = np.clip((ry + F32(0.18)) / F32(0.95), F32(0.0), F32(1.0))[..., None]
        sky = pal["sky_bot"] * (F32(1.0) - up_t) + pal["sky_top"] * up_t

        stage_dir = normalize3(np.array([0.0, 0.16, -1.0], F32))
        s_dot = np.clip(rx * stage_dir[0] + ry * stage_dir[1] + rz * stage_dir[2], F32(0.0), F32(1.0))
        haze_w = np.power(s_dot, F32(3.5)) * F32(0.22 + 0.26 * pad_env + 0.16 * energy)
        sky += pal["haze"] * haze_w[..., None]

        if vkey == "sunset_fest":
            hor = np.exp(-np.square((ry - F32(0.06)) * F32(5.2)))
            sky += pal["haze"] * (hor * F32(0.30 + 0.18 * pad_env))[..., None]
        elif vkey == "cyberpunk":
            c_wash = np.exp(-np.square((ry - F32(0.03)) * F32(6.5))) * F32(0.12 + 0.08 * pad_env)
            sky += pal["booth_trim"] * c_wash[..., None]

        if self._strobe_env > 0.04:
            sky += pal["strobe"] * F32(self._strobe_env * 0.05)

        fb.rgb[:] = sky
        fb.zbuf.fill(F32(1e6))
        fb.matbuf.fill(U8(MAT_SKY))

        if float(cam.pos[1]) <= 0.02:
            return
        down = ry < F32(-1e-4)
        if not down.any():
            return

        ray_fwd = rx * cam.fwd[0] + ry * cam.fwd[1] + rz * cam.fwd[2]
        t_ray = np.where(down, -cam.pos[1] / np.minimum(ry, F32(-1e-4)), F32(1e9))
        zc = t_ray * ray_fwd
        hit = down & (zc > F32(cam.near)) & (t_ray < F32(46.0))
        if not hit.any():
            return

        hy, hx = np.nonzero(hit)
        tr = t_ray[hy, hx]
        zv = zc[hy, hx]
        wx = cam.pos[0] + rx[hy, hx] * tr
        wz = cam.pos[2] + rz[hy, hx] * tr

        dist_fade = np.exp(-np.square(tr * F32(0.052)))
        col = np.broadcast_to(pal["floor_base"].reshape(1, 3), (len(tr), 3)).copy()

        tile = ((np.floor(wx * F32(0.85)).astype(I32) + np.floor(wz * F32(0.85)).astype(I32)) & 1).astype(F32)
        col *= (F32(0.86) + F32(0.26) * tile)[:, None]

        cell = F32(1.25)
        gx = np.abs(((wx / cell + F32(0.5)) % F32(1.0)) - F32(0.5))
        gz = np.abs(((wz / cell + F32(0.5)) % F32(1.0)) - F32(0.5))
        lw = np.minimum(F32(0.022) + tr * F32(0.0028), F32(0.14))
        grid_line = np.maximum(
            np.clip(F32(1.0) - gx / lw, F32(0.0), F32(1.0)),
            np.clip(F32(1.0) - gz / lw, F32(0.0), F32(1.0)),
        )
        grid_str = (F32(0.24) + F32(0.24) * sub_env + F32(0.14) * pad_env) * dist_fade * np.exp(-tr * F32(0.04))
        col += pal["grid"] * (grid_line * grid_str)[:, None]

        d_booth2 = (wx * F32(0.45)) ** 2 + ((wz - F32(2.6)) * F32(0.32)) ** 2
        booth_pool = np.exp(-d_booth2 * F32(1.1)) * F32(0.24 + 0.24 * kick_env + 0.16 * energy)
        side_blend = np.clip((wx + F32(2.6)) / F32(5.2), F32(0.0), F32(1.0))[:, None]
        b_col = pal["booth_trim"] * (F32(1.0) - side_blend) + pal["booth_trim2"] * side_blend
        col += b_col * booth_pool[:, None]

        d_eq2 = (wx * F32(0.22)) ** 2 + ((wz - F32(4.2)) * F32(0.18)) ** 2
        col += pal["eq_mid"] * (np.exp(-d_eq2) * F32(0.14 + 0.18 * eq_avg))[:, None]

        for _, targ, lcol, _, r_end, lint in beams[:8]:
            if float(targ[1]) <= 0.15 and lint > 0.08:
                dx_l = wx - targ[0]
                dz_l = wz - targ[2]
                r2_l = (dx_l * dx_l + dz_l * dz_l) / F32(max(r_end * r_end * 2.4, 0.35))
                spot = np.exp(-r2_l) * F32(lint * 0.38)
                col += lcol * spot[:, None]

        stage_dx = np.maximum(np.abs(wx) - F32(4.7), F32(0.0))
        stage_dz = np.maximum(np.maximum(F32(-3.5) - wz, wz - F32(1.98)), F32(0.0))
        stage_dist = np.hypot(stage_dx, stage_dz)
        ao = F32(0.32) + F32(0.68) * np.clip(stage_dist / F32(0.95), F32(0.0), F32(1.0))
        col *= ao[:, None]

        col = col * dist_fade[:, None] + pal["sky_bot"] * (F32(1.0) - dist_fade)[:, None]

        fb.rgb[hy, hx] = col
        fb.zbuf[hy, hx] = zv
        bright_spot = (grid_line * grid_str > F32(0.28)) | (booth_pool > F32(0.36))
        fb.matbuf[hy, hx] = np.where(bright_spot, U8(MAT_GLOW), U8(MAT_ROAD))

    # ------------------------------------------------------------------ 3D EQ wall bricks
    def _render_eq_wall(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        fft_bands: np.ndarray,
        fft_peaks: np.ndarray,
        energy: float,
        light_dir: np.ndarray,
    ) -> None:
        """Render towering curved 16-band 3D segmented LED EQ bricks + peak-hold caps."""
        eq_v, eq_t, band_t, seg_t, frac_t, dim_t = _EQ_BANK

        b_vals = np.clip(fft_bands * F32(0.86 + 0.22 * energy), F32(0.05), F32(1.0))
        p_vals = np.clip(np.maximum(fft_peaks, b_vals), F32(0.05), F32(1.0))
        n_lit = np.clip(np.ceil(b_vals * F32(_EQ_SEGMENTS)).astype(I32), 1, _EQ_SEGMENTS)
        peak_k = np.clip((p_vals * F32(_EQ_SEGMENTS - 0.01)).astype(I32), 0, _EQ_SEGMENTS - 1)

        is_lit = seg_t < n_lit[band_t]
        is_peak = (seg_t == peak_k[band_t]) & (p_vals[band_t] > F32(0.10))
        active = is_lit | is_peak
        if not np.any(active):
            return

        sel = np.flatnonzero(active)
        tris_s = eq_t[sel]
        fr = frac_t[sel]
        dm = dim_t[sel]
        pk = is_peak[sel]

        t_lo = np.clip(fr * F32(2.0), F32(0.0), F32(1.0))[:, None]
        t_hi = np.clip((fr - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[:, None]
        bar_col = np.where(
            fr[:, None] < F32(0.5),
            pal["eq_lo"] * (F32(1.0) - t_lo) + pal["eq_mid"] * t_lo,
            pal["eq_mid"] * (F32(1.0) - t_hi) + pal["eq_hi"] * t_hi,
        )
        gain = (F32(0.58 + 0.16 * energy) * dm)[:, None]
        em = np.where(pk[:, None], pal["eq_peak"] * (F32(0.82) * dm)[:, None], bar_col * gain)
        alb = bar_col * F32(0.18)

        rasterize_triangles(
            fb,
            self._cam,
            eq_v,
            tris_s,
            alb,
            mat_ids=MAT_GLOW,
            light_dir=light_dir,
            light_col=np.array([0.25, 0.25, 0.30], F32),
            amb_sky=np.array([0.08, 0.08, 0.12], F32),
            amb_gnd=np.array([0.04, 0.04, 0.06], F32),
            point_lights=(),
            emissive=em,
            cull_back=True,
            spec_strength=0.05,
        )

    # ------------------------------------------------------------------ analytic 3D decks & mixer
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
        waveform: np.ndarray,
        light_dir: np.ndarray,
        point_lights,
    ) -> None:
        """Render analytic 3D spinning vinyl turntables, chrome tonearms, live VU mixer & front waveform."""
        cam = self._cam
        if float(cam.pos[1]) > _DECK_Y + 0.01:
            ux, uy, uz = cam.unnorm_rays()

            r_vinyl = F32(0.37)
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
                    vx = (wx - F32(dcx)) / r_vinyl
                    vz = (wz - F32(dcz)) / r_vinyl
                    vr = np.hypot(vx, vz)

                    hit = down & (t > F32(cam.near)) & (t < z_sub + F32(0.02)) & (vr <= F32(1.13))
                    if hit.any():
                        hy, hx = np.nonzero(hit)
                        vr_h = vr[hy, hx]
                        vang = np.arctan2(vz[hy, hx], vx[hy, hx])
                        tv = t[hy, hx]

                        col = np.broadcast_to(np.array([0.16, 0.18, 0.25], F32).reshape(1, 3), (len(tv), 3)).copy()
                        mat = np.full(len(tv), U8(MAT_METAL), U8)

                        in_v = vr_h <= F32(1.02)
                        if in_v.any():
                            vrv = vr_h[in_v]
                            vav = vang[in_v]
                            grooves = F32(0.5) + F32(0.5) * np.sin(vrv * F32(44.0))
                            sheen = np.power(np.maximum(F32(0.0), np.cos(F32(2.0) * (vav - F32(0.62)))), F32(3.0))
                            vcol = (
                                np.array([0.04, 0.045, 0.075], F32)
                                + np.array([0.06, 0.07, 0.11], F32) * grooves[:, None]
                                + trim_col * (F32(0.38) * sheen * np.clip(vrv, F32(0.25), F32(1.0)))[:, None]
                            )
                            col[in_v] = vcol

                        rot_ang = vang - F32(self._vinyl_angle * (1.0 if side < 0 else -0.94))
                        strobe_ring = np.exp(-np.square((vr_h - F32(0.99)) / F32(0.07)))
                        dots = np.power(np.maximum(F32(0.0), np.cos(rot_ang * F32(14.0))), F32(6.0))
                        st_amt = strobe_ring * dots * F32(0.82)
                        col += _C_WHITE * st_amt[:, None]

                        cue_ang = ((rot_ang + F32(math.pi)) % F32(math.tau)) - F32(math.pi)
                        cue = (np.abs(cue_ang) < F32(0.13)) & (vr_h > F32(0.35)) & (vr_h < F32(0.90))
                        if cue.any():
                            col[cue] = col[cue] * F32(0.2) + _C_WHITE * F32(0.95)
                            mat[cue] = U8(MAT_GLOW)

                        in_lbl = vr_h <= F32(0.35)
                        if in_lbl.any():
                            notch = (np.abs(cue_ang[in_lbl]) < F32(0.22)) & (vr_h[in_lbl] > F32(0.14))
                            col[in_lbl] = np.where(notch[:, None], _C_WHITE * F32(0.90), label_col * F32(0.92))
                            mat[in_lbl] = U8(MAT_GLOW)
                        in_sp = vr_h <= F32(0.09)
                        if in_sp.any():
                            col[in_sp] = _C_WHITE * F32(0.95)
                            mat[in_sp] = U8(MAT_GLOW)

                        rim_glow = np.exp(-np.square((vr_h - F32(1.07)) / F32(0.055))) * F32(0.38 + 0.28 * kick_env)
                        col += trim_col * rim_glow[:, None]
                        mat = np.where((st_amt > F32(0.35)) | (rim_glow > F32(0.32)), U8(MAT_GLOW), mat)

                        gy, gx = hy + py0, hx + px0
                        fb.rgb[gy, gx] = col
                        fb.zbuf[gy, gx] = tv
                        fb.matbuf[gy, gx] = mat

                piv = np.array([dcx + side * 0.39, _DECK_Y + 0.055, dcz - 0.31], F32)
                mid = np.array([dcx + side * 0.35, _DECK_Y + 0.050, dcz - 0.06], F32)
                tip = np.array([dcx + side * 0.21, _DECK_Y + 0.018, dcz + 0.12], F32)
                draw_capsule_3d(fb, cam, piv, mid, 0.018, _C_CHROME, r1=0.014,
                                mat_id=MAT_METAL, light_dir=light_dir, point_lights=point_lights, spec=0.65)
                draw_capsule_3d(fb, cam, mid, tip, 0.014, _C_CHROME, r1=0.012,
                                mat_id=MAT_METAL, light_dir=light_dir, point_lights=point_lights, spec=0.65)
                sx, sy, dz_s, ok = cam.project(tip)
                if bool(ok):
                    fb.get_stamper().soft_splat(
                        fb, sx, sy, dz_s, max(1.0, float(cam.pixel_radius(0.045, dz_s))), trim_col * F32(0.75),
                        additive=True, mat_id=MAT_GLOW,
                    )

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
                lu = wx / F32(0.34)
                lv = (wz - F32(_DECK_Z)) / F32(0.38)
                hit = down & (t > F32(cam.near)) & (t < z_sub + F32(0.025)) & (np.abs(lu) <= F32(1.0)) & (np.abs(lv) <= F32(1.0))
                if hit.any():
                    hy, hx = np.nonzero(hit)
                    uh = lu[hy, hx]
                    vh = lv[hy, hx]
                    tv = t[hy, hx]
                    col = np.broadcast_to(np.array([0.075, 0.085, 0.14], F32).reshape(1, 3), (len(tv), 3)).copy()
                    mat = np.full(len(tv), U8(MAT_METAL), U8)

                    border = (np.abs(uh) > F32(0.92)) | (np.abs(vh) > F32(0.92))
                    col[border] += pal["booth_trim"] * F32(0.24)

                    in_vu_v = (vh >= F32(-0.78)) & (vh <= F32(0.36))
                    v_prog = np.clip((F32(0.36) - vh) / F32(1.14), F32(0.0), F32(1.0))
                    seg = ((v_prog * F32(8.0)) % F32(1.0)) > F32(0.18)
                    for side_u, level in ((-0.22, l_rms), (+0.22, r_rms)):
                        in_bar = in_vu_v & (np.abs(uh - F32(side_u)) < F32(0.14))
                        lit = in_bar & seg & (v_prog <= F32(min(1.0, level * 1.48 + 0.16)))
                        dim = in_bar & seg & (~lit)
                        if dim.any():
                            col[dim] = np.array([0.035, 0.05, 0.07], F32)
                        if lit.any():
                            vp = v_prog[lit][:, None]
                            vc = np.where(vp < F32(0.55), _C_VU_G, np.where(vp < F32(0.82), _C_VU_Y, _C_VU_R))
                            col[lit] = vc * F32(0.96)
                            mat[lit] = U8(MAT_GLOW)

                    for side_u, kcol in ((-0.68, pal["booth_trim"]), (+0.68, pal["booth_trim2"])):
                        for kv in (-0.58, -0.22, +0.14):
                            kd = np.hypot(uh - F32(side_u), (vh - F32(kv)) * F32(1.1))
                            k_ring = (kd > F32(0.09)) & (kd < F32(0.16))
                            k_in = kd <= F32(0.09)
                            col[k_in] = np.array([0.14, 0.16, 0.22], F32)
                            if k_ring.any():
                                col[k_ring] = kcol * F32(0.68 + 0.25 * energy)
                                mat[k_ring] = U8(MAT_GLOW)

                    cf_v = F32(0.68)
                    slot = (np.abs(uh) < F32(0.72)) & (np.abs(vh - cf_v) < F32(0.07))
                    col[slot] = np.array([0.02, 0.02, 0.04], F32)
                    knob_u = F32(self._hand_fader * 0.56)
                    knob = (np.abs(uh - knob_u) < F32(0.11)) & (np.abs(vh - cf_v) < F32(0.16))
                    if knob.any():
                        col[knob] = _C_WHITE * F32(0.96)
                        mat[knob] = U8(MAT_GLOW)

                    gy, gx = hy + py0, hx + px0
                    fb.rgb[gy, gx] = col
                    fb.zbuf[gy, gx] = tv
                    fb.matbuf[gy, gx] = mat

        # Front Booth Live 3D Oscilloscope Waveform Panel & Crisp Neon Console Trims
        trim_a = np.array(
            [
                [-1.58, _BOOTH_TOP_Y, 1.06],
                [-1.44, _STAGE_Y + 0.03, 1.00],
                [-1.58, _BOOTH_TOP_Y, 0.06],
                [-1.58, _BOOTH_TOP_Y, 0.06],
                [+1.58, _BOOTH_TOP_Y, 0.06],
                [-4.65, _STAGE_Y, 1.66],
                [-4.25, 0.22, 1.96],
            ],
            dtype=F32,
        )
        trim_b = np.array(
            [
                [+1.58, _BOOTH_TOP_Y, 1.06],
                [+1.44, _STAGE_Y + 0.03, 1.00],
                [+1.58, _BOOTH_TOP_Y, 0.06],
                [-1.58, _BOOTH_TOP_Y, 1.06],
                [+1.58, _BOOTH_TOP_Y, 1.06],
                [+4.65, _STAGE_Y, 1.66],
                [+4.25, 0.22, 1.96],
            ],
            dtype=F32,
        )
        k_pulse = F32(0.58 + 0.30 * kick_env)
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
            ],
            axis=0,
        )
        draw_line_3d(fb, cam, trim_a, trim_b, trim_c, width_px=1.25, mat_id=MAT_GLOW, additive=True, glow=0.45)

        if float(cam.pos[2]) > 0.98:
            n_wf = 32
            idx_wf = np.linspace(0, len(waveform) - 1, n_wf).astype(I32)
            wf_vals = np.clip(waveform[idx_wf], F32(-1.0), F32(1.0))
            wx_wf = np.linspace(-1.32, 1.32, n_wf, dtype=F32)
            wy_wf = F32(0.85) + wf_vals * F32(0.20 * (0.76 + 0.44 * energy))
            wz_wf = np.full(n_wf, F32(1.085), F32)
            pts_wf = np.stack((wx_wf, wy_wf, wz_wf), axis=-1)
            u_seg = np.linspace(0.0, 1.0, n_wf - 1, dtype=F32)[:, None]
            wf_col = (pal["booth_trim"] * (F32(1.0) - u_seg) + pal["booth_trim2"] * u_seg) * F32(0.82 + 0.22 * kick_env)
            draw_line_3d(fb, cam, pts_wf[:-1], pts_wf[1:], wf_col, width_px=1.25, mat_id=MAT_GLOW, additive=True, glow=0.38)

    # ------------------------------------------------------------------ 3D speakers & shockwaves
    def _render_speakers_and_shockwaves(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
        sub_env: float,
        kick_env: float,
        light_dir: np.ndarray,
        point_lights,
    ) -> None:
        """Render glowing speaker trims, physically flexing 3D woofer cones & kick shockwaves."""
        cam = self._cam
        flex_scale = 1.0 + 0.13 * sub_env + 0.13 * kick_env
        pump_z = 0.06 * sub_env + 0.10 * kick_env

        trim_a, trim_b, trim_c = [], [], []
        for sx, sy, sz, syaw, side in _SPK_SPECS:
            R = _rot_y_mat(syaw)
            tcol = pal["booth_trim"] if side < 0 else pal["booth_trim2"]
            tcol_p = tcol * F32(0.56 + 0.36 * sub_env)
            base_c = np.array([sx, sy, sz], F32)

            for lx in (-0.63, +0.63):
                trim_a.append(base_c + _rot_y_vec(lx, 0.04, 0.535, syaw))
                trim_b.append(base_c + _rot_y_vec(lx, 2.52, 0.535, syaw))
                trim_c.append(tcol_p)
            trim_a.append(base_c + _rot_y_vec(-0.60, 1.38, 0.535, syaw))
            trim_b.append(base_c + _rot_y_vec(+0.60, 1.38, 0.535, syaw))
            trim_c.append(tcol_p)

            for wy, base_r, hz_off in ((0.68, 0.45, 0.525), (1.96, 0.37, 0.465)):
                r_cone = base_r * flex_scale
                ring_c = base_c + _rot_y_vec(0.0, wy, hz_off + pump_z * 0.45, syaw)
                draw_ellipsoid_3d(
                    fb, cam, ring_c, (r_cone * 1.04, r_cone * 1.04, 0.06), tcol * F32(0.82), rot=R,
                    mat_id=MAT_GLOW, light_dir=light_dir, point_lights=point_lights,
                    emissive=0.40 + 0.35 * kick_env, spec=0.18,
                )
                dish_c = base_c + _rot_y_vec(0.0, wy, hz_off + 0.03 + pump_z * 0.70, syaw)
                draw_ellipsoid_3d(
                    fb, cam, dish_c, (r_cone * 0.88, r_cone * 0.88, 0.07), np.array([0.05, 0.06, 0.10], F32), rot=R,
                    mat_id=MAT_METAL, light_dir=light_dir, point_lights=point_lights, spec=0.25,
                )
                cap_c = base_c + _rot_y_vec(0.0, wy, hz_off + 0.08 + pump_z * 1.15, syaw)
                draw_ellipsoid_3d(
                    fb, cam, cap_c, (r_cone * 0.34, r_cone * 0.34, 0.10), np.array([0.22, 0.26, 0.36], F32), rot=R,
                    mat_id=MAT_METAL, light_dir=light_dir, point_lights=point_lights, spec=0.55,
                )

            if self._shock_phase < 1.25:
                sh_r = 0.42 + self._shock_phase * 1.38
                sh_z = 0.62 + self._shock_phase * 1.55
                fade = max(0.0, 1.0 - self._shock_phase / 1.25) * (0.42 + 0.45 * sub_env)
                if fade > 0.04:
                    local_pts = np.empty((len(_RING_XY), 3), F32)
                    local_pts[:, 0] = _RING_XY[:, 0] * F32(sh_r)
                    local_pts[:, 1] = _RING_XY[:, 1] * F32(sh_r) + F32(0.68)
                    local_pts[:, 2] = F32(sh_z)
                    w_pts = base_c[None, :] + (local_pts @ R.T)
                    sh_col = tcol * F32(fade * 0.78)
                    draw_line_3d(fb, cam, w_pts[:-1], w_pts[1:], sh_col, width_px=1.25, mat_id=MAT_GLOW, additive=True, glow=0.45)

        if trim_a:
            draw_line_3d(
                fb, cam, np.array(trim_a, F32), np.array(trim_b, F32), np.array(trim_c, F32),
                width_px=1.25, mat_id=MAT_GLOW, additive=True, glow=0.48,
            )

    # ------------------------------------------------------------------ Reference-Accurate 3D DJ Gemma-chan
    def _render_gemma(
        self,
        fb: FrameBuffer3D,
        pal: dict[str, np.ndarray],
        *,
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

        # Official smug/happy anime expressions
        if self._blink_timer < 0.0:
            expr = "blink"
        elif self._wink_timer > 0.0:
            expr = "wink"
        elif is_drop and self._dj_pose == "point_hype":
            expr = "tease"     # iconic half-lidded smug eyes + open cheeky grin (ref #2!)
        elif is_drop and (self._drop_flash > 0.35 and energy > 0.65):
            expr = "happy"     # joyful ^ ^ eyes on peak drop!
        elif snare_env > 0.68:
            expr = "talk"
        else:
            expr = "smug"      # signature half-lidded sky-blue smug grin (ref #1!)

        # Procedural DJ arm choreography (scratching decks / iconic ref #2 smug point / clap / conduct)
        pose = self._dj_pose
        if pose == "point_hype":
            # Iconic Ref #2 smug pointing hype arm raised high (+X) while left hand cues deck or fist!
            arm_l = "decks" if (self._cam_idx == 3 or not is_drop) else "fist"
            arm_r = "point"
        elif pose == "clap_build":
            arm_l = "clap"
            arm_r = "clap"
        elif pose == "conduct_drop":
            arm_l = "decks"
            arm_r = "conduct"
        else:
            # Active vinyl scratching (left arm over Deck A) + crossfading / beat-pumping right arm
            scratch_spread = 0.52 + 0.14 * math.sin(t * 8.2)
            scratch_pitch = 0.96 + 0.08 * math.cos(t * 8.2)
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

        gemma_pos = np.array([0.0, _GEMMA_Y, _GEMMA_Z], F32)
        gemma_scale = _GEMMA_SCALE
        gemma_yaw = self._gemma_look_yaw + 0.06 * math.sin(t * 1.45)
        gemma_roll = 0.028 * math.sin(beat_phase * math.tau)

        # Studio-balanced key + subtle club side/back rim lights (keeps white sailor blouse,
        # flowing sky-cyan hair, smug blue eyes & white-rimmed G badge crisp with zero blowout!)
        gemma_light_dir = normalize3(np.array([-0.36, 0.66, 0.66], F32))
        gemma_rim_lights = (
            (np.array([-2.2, 2.0, 0.3], F32), pal["booth_trim"] * F32(0.15 + 0.10 * sub_env), 4.2),
            (np.array([+2.2, 2.0, 0.3], F32), pal["booth_trim2"] * F32(0.15 + 0.10 * kick_env), 4.2),
            (np.array([0.0, 2.8, -2.0], F32), pal["rim"] * F32(0.22 + 0.08 * energy), 4.8),
        )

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
            light_dir=gemma_light_dir,
            point_lights=gemma_rim_lights,
            headphones=True,
            goggles=False,
            glowstick=None,
            t=t,
            seated=False,
            backpack=False,
        )

        # Bass-pulsing subtle neon LED halo locked onto upgraded Gemma's DJ headphone earcups!
        head_y = 1.43 + head_bob
        R_g = _rot_y_mat(gemma_yaw)
        pulse_l = 0.22 + 0.34 * sub_env + 0.20 * kick_env
        stamper = fb.get_stamper()
        for sx, led_col in ((-0.318, GEMMA["accent"]), (+0.318, GEMMA["accent2"])):
            cup_w = gemma_pos + F32(gemma_scale) * (R_g @ np.array([sx, head_y - 0.02, 0.01], F32))
            psx, psy, pz, ok = self._cam.project(cup_w)
            if bool(ok):
                r_px = max(1.3, min(5.8, float(self._cam.pixel_radius(0.115 * gemma_scale, pz))))
                stamper.soft_splat(
                    fb, psx, psy, float(pz) - 0.05, r_px, led_col * F32(pulse_l),
                    additive=True, mat_id=MAT_GLOW, depth_test=True,
                )

    # ------------------------------------------------------------------ 3D bouncing crowd & procedural waves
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
        """Render depth-sorted 3D bouncing crowd with procedural wave choreography & waving glowsticks."""
        cam = self._cam
        n = len(self._crowd_x)
        if n == 0:
            return

        dx_cam = self._crowd_x - cam.pos[0]
        dz_cam = self._crowd_z - cam.pos[2]
        cam_dist2 = dx_cam * dx_cam + dz_cam * dz_cam
        min_d = 2.65 if float(cam.pos[2]) > 2.0 else 1.85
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
            # Sweeping horizontal wave rolling left-to-right across the dancefloor!
            hop = np.maximum(F32(0.0), np.sin(F32(t * 4.2) - cx * F32(0.75))) * F32(0.16 + 0.12 * kick_env + drop_boost)
            wave = np.sin(F32(t * 4.2) - cx * F32(0.75)) * F32(0.13)
        elif cmode == "ripple_out":
            # Bass shockwave rippling outward from the DJ booth across the crowd!
            rad_d = np.hypot(cx * F32(0.6), cz - F32(1.8))
            hop = np.abs(np.sin(F32(beat_ang * 0.5) - rad_d * F32(0.85))) * F32(0.12 + 0.16 * kick_env + drop_boost)
            wave = np.sin(F32(t * 6.0) - rad_d * F32(0.7)) * F32(0.11)
        elif cmode == "drop_frenzy":
            hop = np.abs(np.sin(F32(beat_ang) + ph * F32(0.5))) * F32(0.14 + 0.16 * kick_env + drop_boost)
            wave = np.sin(F32(t * 8.4) + ph) * F32(0.12)
        else:
            hop = np.abs(np.sin(F32(beat_ang * 0.5) + ph * F32(0.4))) * F32(0.10 + 0.13 * kick_env + drop_boost)
            wave = np.sin(F32(t * 6.2) + ph) * F32(0.09)

        stage_prox = np.clip(F32(1.0) - (cz - F32(2.2)) / F32(8.5), F32(0.24), F32(1.0))
        rim_gain = stage_prox * F32(0.32 + 0.42 * energy + 0.16 * kick_env)
        sil_dark = np.array([0.020, 0.018, 0.044], F32)
        side_t = np.clip((cx + F32(4.5)) / F32(9.0), F32(0.0), F32(1.0))[:, None]
        rim_col = pal["crowd_rim"] * (F32(1.0) - side_t) + pal["booth_trim"] * side_t

        pts_list: list[np.ndarray] = []
        rad_list: list[np.ndarray] = []
        col_list: list[np.ndarray] = []

        pts_list.append(np.stack((cx, F32(0.45) * h + hop * F32(0.45), cz), axis=-1))
        rad_list.append(F32(0.21) * h)
        col_list.append(sil_dark + rim_col * (rim_gain * F32(0.12))[:, None])

        pts_list.append(np.stack((cx, F32(0.72) * h + hop * F32(0.65), cz), axis=-1))
        rad_list.append(F32(0.22) * h)
        col_list.append(sil_dark + rim_col * (rim_gain * F32(0.22))[:, None])

        pts_list.append(np.stack((cx, F32(0.96) * h + hop * F32(0.82), cz), axis=-1))
        rad_list.append(F32(0.21) * h)
        col_list.append(sil_dark + rim_col * (rim_gain * F32(0.34))[:, None])

        for s_sh in (-1.0, 1.0):
            pts_list.append(np.stack((cx + F32(s_sh * 0.16) * h, F32(1.02) * h + hop * F32(0.85), cz), axis=-1))
            rad_list.append(F32(0.135) * h)
            col_list.append(sil_dark + rim_col * (rim_gain * F32(0.48))[:, None])

        head_y = F32(1.28) * h + hop
        pts_list.append(np.stack((cx, head_y, cz), axis=-1))
        rad_list.append(F32(0.142) * h)
        col_list.append(sil_dark * F32(1.15) + rim_col * (rim_gain * F32(0.72))[:, None])

        all_pts = np.concatenate(pts_list, axis=0)
        all_rad = np.concatenate(rad_list, axis=0)
        all_col = np.concatenate(col_list, axis=0)

        sx, sy, dep, ok = cam.project(all_pts)
        if np.any(ok):
            sel = np.flatnonzero(ok)
            r_px = np.minimum(cam.pixel_radius(all_rad[sel], dep[sel]), F32(6.2))
            fb.get_stamper().stamp_discs(
                fb, sx[sel], sy[sel], dep[sel], r_px, all_col[sel], mat_id=MAT_CHAR, dome=0.35,
            )

        # Sleek continuous raised cheering arms
        arm_l_up = (al_p > F32(0.50)) | is_drop
        arm_r_up = (ar_p > F32(0.44)) | is_drop
        arm_top_y = F32(1.52 + 0.13 * energy + drop_boost) * h + hop
        sh_y = F32(1.03) * h + hop * F32(0.85)
        arm_p0_l, arm_p1_l, arm_col_l = [], [], []
        for is_up, side_s, w_mul in ((arm_l_up, -1.0, 1.0), (arm_r_up, +1.0, -1.0)):
            if not np.any(is_up):
                continue
            ia = np.flatnonzero(is_up)
            p_sh = np.stack((cx[ia] + F32(side_s * 0.18) * h[ia], sh_y[ia], cz[ia]), axis=-1)
            p_el = np.stack(
                (
                    cx[ia] + F32(side_s * 0.25) * h[ia] + wave[ia] * F32(w_mul * 0.45),
                    (sh_y[ia] + arm_top_y[ia]) * F32(0.5),
                    cz[ia] - F32(0.02),
                ),
                axis=-1,
            )
            p_hn = np.stack(
                (
                    cx[ia] + F32(side_s * 0.24) * h[ia] + wave[ia] * F32(w_mul),
                    arm_top_y[ia] + (F32(0.04) if side_s > 0 else F32(0.0)),
                    cz[ia] - F32(0.04),
                ),
                axis=-1,
            )
            c_up = sil_dark + rim_col[ia] * (rim_gain[ia] * F32(0.52))[:, None]
            c_hi = sil_dark + rim_col[ia] * (rim_gain[ia] * F32(0.68))[:, None]
            arm_p0_l.extend((p_sh, p_el))
            arm_p1_l.extend((p_el, p_hn))
            arm_col_l.extend((c_up, c_hi))
        if arm_p0_l:
            draw_line_3d(
                fb, cam,
                np.concatenate(arm_p0_l, axis=0),
                np.concatenate(arm_p1_l, axis=0),
                np.concatenate(arm_col_l, axis=0),
                width_px=2.1, mat_id=MAT_CHAR, additive=False,
            )

        has_gl = arm_r_up & (gl_p > 0)
        if np.any(has_gl):
            ig = np.flatnonzero(has_gl)
            gx0 = cx[ig] + F32(0.24) * h[ig] - wave[ig]
            gy0 = arm_top_y[ig] + F32(0.04)
            gz0 = cz[ig] - F32(0.04)
            gx1 = gx0 - wave[ig] * F32(1.35) + F32(0.04)
            gy1 = gy0 + F32(0.32) * h[ig]
            gz1 = gz0 - F32(0.03)
            p0 = np.stack((gx0, gy0, gz0), axis=-1)
            p1 = np.stack((gx1, gy1, gz1), axis=-1)
            g_pal = np.stack((pal["laser_l"], pal["laser_r"], pal["laser_c"]), axis=0)
            g_col = g_pal[(gl_p[ig] - 1) % 3] * F32(0.80 + 0.24 * energy)
            draw_line_3d(fb, cam, p0, p1, g_col, width_px=1.35, mat_id=MAT_GLOW, additive=True, glow=0.50)

            tsx, tsy, tdep, tok = cam.project(p1)
            if np.any(tok):
                ti = np.flatnonzero(tok)
                fb.get_stamper().soft_splat(
                    fb, tsx[ti], tsy[ti], tdep[ti], np.minimum(F32(3.6), np.maximum(F32(1.2), cam.pixel_radius(F32(0.11), tdep[ti]))),
                    g_col[ti] * F32(0.42), additive=True, mat_id=MAT_GLOW, depth_test=True,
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
        """Render overhead 3D truss, volumetric lasers, emitter flares, dust motes & drop confetti/sparks."""
        cam = self._cam
        stamper = fb.get_stamper()

        # 1. Overhead 3D steel lighting truss
        t_col = _C_TRUSS + _C_TRUSS_HI * F32(0.22 + 0.30 * self._strobe_env)
        draw_line_3d(fb, cam, _TRUSS_SEGS[0], _TRUSS_SEGS[1], t_col, width_px=1.1, mat_id=MAT_METAL, additive=False)

        # 2. Volumetric 3D Laser Beams + Crisp Inner Laser Cores
        core_a, core_b, core_c = [], [], []
        em_pts, em_cols = [], []
        for orig, targ, col, r_s, r_e, inten in beams:
            if inten <= 0.02:
                continue
            draw_volumetric_beam_3d(
                fb, cam, orig, targ, r_start=r_s, r_end=r_e, color=col,
                intensity=inten, mat_id=MAT_GLOW, depth_fade=True,
            )
            if r_s <= 0.08:
                core_a.append(orig)
                core_b.append(targ)
                core_c.append(col * F32(inten * 0.64) + _C_WHITE * F32(inten * 0.14))
                em_pts.append(orig)
                em_cols.append((col * F32(0.50) + _C_WHITE * F32(0.58)) * F32(0.70 + 0.26 * hat_env))

        if core_a:
            draw_line_3d(
                fb, cam, np.array(core_a, F32), np.array(core_b, F32), np.array(core_c, F32),
                width_px=0.95, mat_id=MAT_GLOW, additive=True, glow=0.28,
            )

        # 3. Emitter spotlight lens flares along truss
        if em_pts:
            esx, esy, edep, eok = cam.project(np.array(em_pts, F32))
            if np.any(eok):
                ei = np.flatnonzero(eok)
                er = np.minimum(F32(5.5), np.maximum(F32(1.3), cam.pixel_radius(F32(0.18), edep[ei])))
                stamper.soft_splat(
                    fb, esx[ei], esy[ei], edep[ei] - F32(0.1), er, np.array(em_cols, F32)[ei],
                    additive=True, mat_id=MAT_STAR, depth_test=True,
                )

        # 4. 3D Pyro Sparks & Fluttering Confetti Bursts (on drops & track mix-ins!)
        alive = self._conf_life > F32(0.02)
        if np.any(alive):
            ia = np.flatnonzero(alive)
            csx, csy, cdep, cok = cam.project(self._conf_pos[ia])
            if np.any(cok):
                ci = np.flatnonzero(cok)
                idx = ia[ci]
                fade = np.clip(self._conf_life[idx] / np.maximum(self._conf_max[idx], F32(0.2)), F32(0.0), F32(1.0))
                shimmer = F32(0.65) + F32(0.35) * np.sin(F32(self.t * 14.0) + self._conf_ph[idx])
                ccol = self._conf_col[idx] * (fade * shimmer * F32(0.85))[:, None]
                crad = np.minimum(F32(2.2), np.maximum(F32(0.75), cam.pixel_radius(F32(0.055), cdep[ci])))
                stamper.soft_splat(
                    fb, csx[ci], csy[ci], cdep[ci], crad, ccol,
                    additive=True, mat_id=MAT_STAR, depth_test=True,
                )

        # 5. Subtle drifting club haze dust motes
        t = self.t
        mpos = self._mote_pos.copy()
        mpos[:, 0] += np.sin(F32(t * 0.45) + self._mote_ph) * F32(0.35)
        mpos[:, 1] += np.cos(F32(t * 0.38) + self._mote_ph * F32(1.3)) * F32(0.25)
        msx, msy, mdep, mok = cam.project(mpos)
        if np.any(mok):
            mi = np.flatnonzero(mok)
            mpal = np.stack((pal["laser_l"], pal["laser_r"], pal["strobe"]), axis=0)
            twinkle = (F32(0.45) + F32(0.55) * np.sin(F32(t * 2.2) + self._mote_ph[mi])) * F32(0.30 + 0.20 * energy)
            mcol = mpal[self._mote_col_i[mi]] * twinkle[:, None]
            stamper.soft_splat(
                fb, msx[mi], msy[mi], mdep[mi], np.full(len(mi), F32(0.80), F32), mcol,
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
            return default if not math.isfinite(v) else float(np.clip(v, 0.0, 1.0))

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
        self._configure_camera(W, H, is_drop)

        # 2. Compute procedural 3D volumetric laser rig
        beams = self._compute_lasers(pal, stereo_w, snare_env, fx_env, beat_index, beat_phase, is_drop, is_breakdown)

        # 3. Architectural club lighting rig
        light_dir = normalize3(np.array([0.28, 0.80, 0.54], F32))
        eq_avg = float(np.mean(fft_bands))
        arch_lights = (
            (np.array([-2.8, 1.85, 0.85], F32), pal["booth_trim"] * F32(0.55 + 0.40 * sub_env), 5.5),
            (np.array([+2.8, 1.85, 0.85], F32), pal["booth_trim2"] * F32(0.55 + 0.40 * kick_env), 5.5),
            (np.array([0.0, 2.55, -2.15], F32), pal["eq_mid"] * F32(0.50 + 0.45 * eq_avg), 6.5),
            (np.array([0.0, 4.35, 1.40], F32), pal["strobe"] * F32(0.28 + 0.70 * self._strobe_env), 8.0),
        )

        # 4. Backdrop sky dome + reflective 3D neon dancefloor grid & laser spots
        self._render_backdrop_and_floor(
            fb, pal, vkey, beams,
            sub_env=sub_env, kick_env=kick_env, pad_env=pad_env, energy=energy, eq_avg=eq_avg,
        )

        # 5. Static 3D club architecture
        sv, st, sc, sm = _STATIC_MESH
        rasterize_triangles(
            fb, self._cam, sv, st, sc, mat_ids=sm,
            light_dir=light_dir, light_col=np.array([0.72, 0.76, 0.90], F32),
            amb_sky=pal["amb_sky"], amb_gnd=pal["amb_gnd"],
            point_lights=arch_lights, fog_col=pal["sky_bot"], fog_dist=36.0,
            cull_back=True, spec_strength=0.25, spec_power=28.0,
        )

        # 6. Towering 3D 16-Band Segmented LED Equalizer Wall
        self._render_eq_wall(fb, pal, fft_bands, fft_peaks, energy, light_dir)

        # 7. Flanking 3D Subwoofer Flexing Woofers, Neon Trims & Kick Shockwave Rings
        self._render_speakers_and_shockwaves(
            fb, pal, sub_env=sub_env, kick_env=kick_env, light_dir=light_dir, point_lights=arch_lights,
        )

        # 8. Analytic 3D Spinning Vinyl Turntables, Tonearms, Live VU Mixer & Front Waveform
        self._render_decks_and_mixer(
            fb, pal, l_rms=l_rms, r_rms=r_rms, kick_env=kick_env, sub_env=sub_env,
            energy=energy, waveform=waveform, light_dir=light_dir, point_lights=arch_lights,
        )

        # 9. Official Reference-Accurate 3D DJ Gemma-chan
        self._render_gemma(
            fb, pal, beat_phase=beat_phase, kick_env=kick_env, snare_env=snare_env,
            sub_env=sub_env, energy=energy, is_drop=is_drop, is_breakdown=is_breakdown,
        )

        # 10. 3D Bouncing Rave Crowd with Procedural Waves, Rim-Light & Glowsticks
        self._render_crowd(
            fb, pal, beat_phase=beat_phase, kick_env=kick_env, energy=energy, is_drop=is_drop,
        )

        # 11. Overhead 3D Steel Lighting Truss + Volumetric Lasers + Confetti/Sparks + Dust Motes
        self._render_truss_lasers_and_fx(fb, pal, beams, hat_env=hat_env, energy=energy)

        # 12. StasisKit-grade Post-Processing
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
