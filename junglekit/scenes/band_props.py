# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D concert stage, venue worlds, lighting rigs, batched 7-musician rig, and instruments for BandScene.

Provides:
  - Three richly detailed live-concert venue looks:
      * "jazz_lounge"      — Velvet Jazz Club (fluted mahogany, indigo velvet, vintage truss cans, candlelit pit)
      * "rooftop_twilight" — Starlight Rooftop Live (twilight gradient, crescent moon, 1D-LUT city skyline, fairy garlands)
      * "festival_dome"    — Prism Arena Live (vaulted prism dome, peak-hold LED EQ wall, laser fans, glowstick crowd)
  - Ultra-fast batched 3D musician rig (`BandMusicians3D`) rendering all 7 LLM-tans
    (Gemma, Neon, Mini, Inky, Chonk, Kimi, Dipsy) with expressive rockstar stances, beat-synced
    knee bounce, instrument-aligned IK arms, flowing hair/ribbons, and crisp analytic anime faces
    in ONE batched triangle call + 7 head ellipsoids (8x faster than per-capsule dispatch!).
  - Batched static concert stage + open-lid Grand Piano (with individual golden harp strings) +
    Dual-Tier Synth rig + Drum hardware + Mic stand + 3D Overhead Truss & Spotlight Cans.
  - Pre-allocated zero-concat dynamic instrument batches (flexing kick with fiery paw emblem,
    chrome snare, toms, wobbling cymbals, guitar, bass, keytar, electric violin + bow + ink ripples).
  - Vectorized screen-space music notes (♪ and ♫), holographic synth waveform, and deferred 3D stage lighting.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ._characters import CHONK, DIPSY, GEMMA, INKY, KIMI, MINI, NEON
from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    U8,
    Camera3D,
    FrameBuffer3D,
    draw_ellipsoid_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Shared Tiered Stage Elevations & Unobstructed 7-Lane Concert Formation
# -----------------------------------------------------------------------------
STAGE_Y = 0.34
WING_Y = 0.56
SYNTH_Y = 0.78
DRUM_Y = 0.96

# Musician anchor points: (pos3, base_yaw, scale, seated)
STAGE_SLOTS = {
    "dipsy": (np.array([-3.58, WING_Y + 0.08, -0.50], F32), 0.76, 1.02, True),
    "mini":  (np.array([-2.04, STAGE_Y, 0.78], F32), 0.26, 1.04, False),
    "chonk": (np.array([-0.82, DRUM_Y + 0.06, -1.66], F32), 0.10, 1.02, True),
    "gemma": (np.array([0.16, STAGE_Y, 1.08], F32), -0.04, 1.08, False),
    "neon":  (np.array([1.40, SYNTH_Y, -1.34], F32), -0.22, 1.02, False),
    "kimi":  (np.array([2.14, STAGE_Y, 0.74], F32), -0.28, 1.04, False),
    "inky":  (np.array([3.52, WING_Y, -0.44], F32), -0.48, 1.04, False),
}

# Instrument world anchors linked to stage slots
PIANO_ORIGIN = np.array([-3.04, WING_Y, -0.92], F32)
PIANO_YAW = 0.76
KIT_ORIGIN = np.array([-0.77, DRUM_Y, -1.14], F32)
KIT_YAW = 0.10
SYNTH_ORIGIN = np.array([1.28, SYNTH_Y, -0.84], F32)
SYNTH_YAW = -0.22
MIC_POS = np.array([0.64, STAGE_Y, 1.38], F32)
INK_POOL_POS = np.array([3.52, WING_Y + 0.004, -0.44], F32)

# Venue architectural bounds
ROOM_BACK_Z = -3.85
ROOM_SIDE_X = 6.40
ROOM_CEIL_Y = 5.40


# -----------------------------------------------------------------------------
# 3 Live Concert Venue Palettes & Looks
# -----------------------------------------------------------------------------
LOOKS = {
    "jazz_lounge": {
        "name": "Velvet Jazz Club",
        "style": "jazz",
        "sky_top": hex_rgb("#070610"),
        "sky_mid": hex_rgb("#130d20"),
        "sky_hor": hex_rgb("#241420"),
        "wall_base": hex_rgb("#1a0f09"),
        "wall_slat": hex_rgb("#4a2915"),
        "wall_groove": hex_rgb("#090503"),
        "curtain_a": hex_rgb("#0e132e"),
        "curtain_b": hex_rgb("#242b5e"),
        "trim_col": hex_rgb("#e0a642"),
        "stage_top": hex_rgb("#2d1911"),
        "stage_side": hex_rgb("#180d08"),
        "stage_lip": hex_rgb("#f0a63a"),
        "stage_lip2": hex_rgb("#30b8d4"),
        "floor_a": hex_rgb("#160e0a"),
        "floor_b": hex_rgb("#0f0907"),
        "spot_a": np.array([1.22, 0.84, 0.40], F32),   # warm golden tungsten
        "spot_b": np.array([0.30, 0.86, 1.16], F32),   # cool jazz club cyan
        "spot_c": np.array([1.06, 0.46, 0.90], F32),   # velvet rose-violet
        "spot_d": np.array([1.10, 0.95, 0.70], F32),   # warm crisp front hero key
        "char_tint": np.array([1.05, 0.97, 0.90], F32),
        "eq_lo": hex_rgb("#e49430"),
        "eq_mid": hex_rgb("#e86074"),
        "eq_hi": hex_rgb("#36d4f2"),
        "drum_shell": hex_rgb("#96241a"),
        "drum_head": hex_rgb("#e6d8be"),
        "cymbal": hex_rgb("#e6bc4e"),
        "cymbal_hi": hex_rgb("#fff0a2"),
        "chrome": hex_rgb("#c8d0dc"),
        "amb_sky": np.array([0.22, 0.19, 0.25], F32),
        "amb_gnd": np.array([0.11, 0.08, 0.08], F32),
        "exposure": 1.10,
        "vignette": 0.24,
        "has_confetti": False,
    },
    "rooftop_twilight": {
        "name": "Starlight Rooftop Live",
        "style": "rooftop",
        "sky_top": hex_rgb("#06071c"),
        "sky_mid": hex_rgb("#1d184a"),
        "sky_hor": hex_rgb("#883e54"),
        "sunset_glow": hex_rgb("#eb844c"),
        "wall_base": hex_rgb("#0b0c1c"),
        "wall_slat": hex_rgb("#161a32"),
        "wall_groove": hex_rgb("#060712"),
        "curtain_a": hex_rgb("#141930"),
        "curtain_b": hex_rgb("#242e52"),
        "trim_col": hex_rgb("#ffd078"),
        "stage_top": hex_rgb("#261c18"),
        "stage_side": hex_rgb("#16121a"),
        "stage_lip": hex_rgb("#f0b052"),
        "stage_lip2": hex_rgb("#48c0ec"),
        "floor_a": hex_rgb("#141524"),
        "floor_b": hex_rgb("#0e0f1c"),
        "spot_a": np.array([1.18, 0.84, 0.48], F32),   # warm twilight amber
        "spot_b": np.array([0.44, 0.82, 1.22], F32),   # starlight sky-blue
        "spot_c": np.array([1.12, 0.52, 0.78], F32),   # sunset coral-pink
        "spot_d": np.array([1.10, 0.94, 0.76], F32),   # warm fairy-light key
        "char_tint": np.array([1.04, 0.96, 1.00], F32),
        "eq_lo": hex_rgb("#ff9848"),
        "eq_mid": hex_rgb("#f05898"),
        "eq_hi": hex_rgb("#52d4ff"),
        "drum_shell": hex_rgb("#b03a24"),
        "drum_head": hex_rgb("#e8dec8"),
        "cymbal": hex_rgb("#e8c056"),
        "cymbal_hi": hex_rgb("#fff2a6"),
        "chrome": hex_rgb("#ced8e8"),
        "amb_sky": np.array([0.23, 0.21, 0.32], F32),
        "amb_gnd": np.array([0.11, 0.09, 0.12], F32),
        "exposure": 1.11,
        "vignette": 0.21,
        "has_confetti": False,
    },
    "festival_dome": {
        "name": "Prism Arena Live",
        "style": "arena",
        "sky_top": hex_rgb("#040514"),
        "sky_mid": hex_rgb("#100b2b"),
        "sky_hor": hex_rgb("#221046"),
        "wall_base": hex_rgb("#080a1c"),
        "wall_slat": hex_rgb("#151a3a"),
        "wall_groove": hex_rgb("#040510"),
        "curtain_a": hex_rgb("#120d2c"),
        "curtain_b": hex_rgb("#281a58"),
        "trim_col": hex_rgb("#34ecff"),
        "stage_top": hex_rgb("#13162c"),
        "stage_side": hex_rgb("#0a0c1b"),
        "stage_lip": hex_rgb("#24daf2"),
        "stage_lip2": hex_rgb("#ee42ba"),
        "floor_a": hex_rgb("#0a0c1c"),
        "floor_b": hex_rgb("#060814"),
        "spot_a": np.array([0.26, 0.94, 1.30], F32),   # prism electric cyan
        "spot_b": np.array([1.26, 0.34, 0.94], F32),   # prism hot magenta
        "spot_c": np.array([1.20, 0.86, 0.28], F32),   # prism solar gold
        "spot_d": np.array([0.94, 0.98, 1.18], F32),   # crisp concert white-blue
        "char_tint": np.array([0.97, 0.99, 1.06], F32),
        "eq_lo": hex_rgb("#22dcff"),
        "eq_mid": hex_rgb("#a046ff"),
        "eq_hi": hex_rgb("#ff40b4"),
        "drum_shell": hex_rgb("#d64420"),
        "drum_head": hex_rgb("#e6eaf6"),
        "cymbal": hex_rgb("#f0c654"),
        "cymbal_hi": hex_rgb("#fff4ae"),
        "chrome": hex_rgb("#d2deee"),
        "amb_sky": np.array([0.21, 0.22, 0.35], F32),
        "amb_gnd": np.array([0.09, 0.09, 0.16], F32),
        "exposure": 1.12,
        "vignette": 0.22,
        "has_confetti": True,
    },
}


# -----------------------------------------------------------------------------
# Rotation & Compact Mesh Building Helpers
# -----------------------------------------------------------------------------
def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], F32)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], F32)


def rot_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
            [cp * sr, cp * cr, -sp],
            [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
        ],
        F32,
    )


_BOX_VERTS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [+1.0, -1.0, -1.0],
        [+1.0, +1.0, -1.0],
        [-1.0, +1.0, -1.0],
        [-1.0, -1.0, +1.0],
        [+1.0, -1.0, +1.0],
        [+1.0, +1.0, +1.0],
        [-1.0, +1.0, +1.0],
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


class MeshPack:
    """Packs multiple boxes, cylinders, and prisms into a single fast rasterize_triangles batch."""

    def __init__(self) -> None:
        self._v: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._e: list[np.ndarray] = []
        self._vc = 0

    def add_mesh(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        cols: np.ndarray,
        mats: np.ndarray,
        emissive=None,
    ) -> None:
        n_t = len(tris)
        self._v.append(np.asarray(verts, F32))
        self._t.append(np.asarray(tris, I32) + I32(self._vc))
        self._c.append(np.asarray(cols, F32))
        self._m.append(np.asarray(mats, U8))
        if emissive is None:
            self._e.append(np.zeros((n_t, 3), F32))
        else:
            ea = np.asarray(emissive, F32)
            if ea.ndim == 0:
                self._e.append(np.asarray(cols, F32) * ea)
            elif ea.ndim == 1:
                self._e.append(np.broadcast_to(ea.reshape(1, 3), (n_t, 3)).copy())
            else:
                self._e.append(ea)
        self._vc += len(verts)

    def add_pack_transformed(self, pack, origin: np.ndarray, R: np.ndarray | None = None, scale: float = 1.0) -> None:
        v, t, c, m, e = pack
        vw = v * F32(scale) if scale != 1.0 else v
        if R is not None:
            vw = vw @ R.T
        vw = (vw + origin[None, :]).astype(F32)
        self.add_mesh(vw, t, c, m, emissive=e)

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
        pitch: float = 0.0,
        roll: float = 0.0,
        mat: int = MAT_METAL,
        face_tint: Sequence[float] | None = None,
        emissive=None,
    ) -> None:
        v = _BOX_VERTS.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if abs(yaw) > 1e-6 or abs(pitch) > 1e-6 or abs(roll) > 1e-6:
            R = rot_euler(yaw, pitch, roll)
            v = v @ R.T
        v[:, 0] += F32(cx)
        v[:, 1] += F32(cy)
        v[:, 2] += F32(cz)
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        if face_tint is not None:
            for fi in range(6):
                cols[2 * fi : 2 * fi + 2] *= F32(face_tint[fi])
        mats = np.full(12, int(mat), U8)
        self.add_mesh(v, _BOX_TRIS, cols, mats, emissive=emissive)

    def add_beam(self, p0, p1, half_w: float, color, mat: int = MAT_METAL, emissive=None) -> None:
        """Add a crisp 3D oriented beam between p0 and p1 (replaces slow draw_line_3d trusses/cords!)."""
        a = v3(p0)
        b = v3(p1)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-5:
            return
        ax = d / F32(ln)
        up = np.array([0.0, 1.0, 0.0], F32) if abs(float(ax[1])) < 0.92 else np.array([1.0, 0.0, 0.0], F32)
        u = np.cross(ax, up)
        u /= F32(max(float(np.linalg.norm(u)), 1e-6))
        w = np.cross(ax, u)
        R = np.column_stack((u, ax, w)).astype(F32)
        v = _BOX_VERTS.copy()
        v[:, 0] *= F32(half_w)
        v[:, 1] *= F32(ln * 0.5)
        v[:, 2] *= F32(half_w)
        mid = (a + b) * F32(0.5)
        v = (v @ R.T + mid[None, :]).astype(F32)
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        mats = np.full(12, int(mat), U8)
        self.add_mesh(v, _BOX_TRIS, cols, mats, emissive=emissive)

    def add_cylinder(
        self,
        cx: float,
        cy: float,
        cz: float,
        radius: float,
        height: float,
        n_seg: int = 8,
        axis: str = "y",
        shell_col=(0.5, 0.5, 0.5),
        top_col=None,
        bot_col=None,
        mat: int = MAT_METAL,
        head_mat: int | None = None,
        emissive=None,
        rot: np.ndarray | None = None,
    ) -> None:
        v, t, c, m = build_cylinder_mesh(
            radius=radius,
            height=height,
            n_seg=n_seg,
            axis=axis,
            shell_col=shell_col,
            top_col=shell_col if top_col is None else top_col,
            bot_col=shell_col if bot_col is None else bot_col,
            shell_mat=mat,
            head_mat=mat if head_mat is None else head_mat,
            add_rims=False,
        )
        if rot is not None:
            v = v @ rot.T
        v = v + np.array([cx, cy, cz], F32)[None, :]
        self.add_mesh(v, t, c, m, emissive=emissive)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self._v, axis=0).astype(F32),
            np.concatenate(self._t, axis=0).astype(I32),
            np.concatenate(self._c, axis=0).astype(F32),
            np.concatenate(self._m, axis=0).astype(U8),
            np.concatenate(self._e, axis=0).astype(F32),
        )


def build_cylinder_mesh(
    radius: float,
    height: float,
    n_seg: int = 10,
    axis: str = "y",
    cap_top: bool = True,
    cap_bot: bool = True,
    shell_col=(0.6, 0.2, 0.2),
    top_col=(0.94, 0.90, 0.80),
    bot_col=(0.82, 0.78, 0.68),
    rim_col=(0.80, 0.84, 0.90),
    shell_mat: int = MAT_WOOD,
    head_mat: int = MAT_TERRAIN,
    rim_mat: int = MAT_METAL,
    add_rims: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp CCW-outward cylinder mesh centered at origin."""
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    hy = F32(height * 0.5)
    r = F32(radius)

    verts: list[list[float]] = []
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    mats: list[int] = []

    sc, tc, bc, rc = v3(shell_col), v3(top_col), v3(bot_col), v3(rim_col)

    def _pt(u: float, v_ax: float, w: float) -> list[float]:
        return [u, w, v_ax] if axis == "z" else [u, v_ax, w]

    b0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(-hy), float(sa[i] * r)))
    t0 = len(verts)
    for i in range(n_seg):
        verts.append(_pt(float(ca[i] * r), float(hy), float(sa[i] * r)))

    for i in range(n_seg):
        j = (i + 1) % n_seg
        if axis == "z":
            tris.extend(([b0 + i, b0 + j, t0 + j], [b0 + i, t0 + j, t0 + i]))
        else:
            tris.extend(([b0 + i, t0 + i, t0 + j], [b0 + i, t0 + j, b0 + j]))
        sh = F32(0.92 + 0.14 * (1 if i % 2 == 0 else 0))
        cols.extend((sc * sh, sc * sh))
        mats.extend((shell_mat, shell_mat))

    if add_rims:
        rr = F32(radius * 1.052)
        rh = F32(min(height * 0.15, 0.032))
        for sign in (-1.0, 1.0):
            y_hi = float(hy + rh * 0.35) if sign > 0 else float(-hy + rh * 0.85)
            y_lo = float(hy - rh * 0.85) if sign > 0 else float(-hy - rh * 0.35)
            rb0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_lo, float(sa[i] * rr)))
            rt0 = len(verts)
            for i in range(n_seg):
                verts.append(_pt(float(ca[i] * rr), y_hi, float(sa[i] * rr)))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                if axis == "z":
                    tris.extend(([rb0 + i, rb0 + j, rt0 + j], [rb0 + i, rt0 + j, rt0 + i]))
                else:
                    tris.extend(([rb0 + i, rt0 + i, rt0 + j], [rb0 + i, rt0 + j, rb0 + j]))
                cols.extend((rc, rc))
                mats.extend((rim_mat, rim_mat))

    if cap_top:
        ct = len(verts)
        verts.append(_pt(0.0, float(hy + 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([ct, t0 + i, t0 + j] if axis == "z" else [ct, t0 + j, t0 + i])
            cols.append(tc)
            mats.append(head_mat)

    if cap_bot:
        cb = len(verts)
        verts.append(_pt(0.0, float(-hy - 0.004), 0.0))
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.append([cb, b0 + j, b0 + i] if axis == "z" else [cb, b0 + i, b0 + j])
            cols.append(bc)
            mats.append(head_mat)

    return (
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
    )


def build_cymbal_mesh(
    radius: float,
    n_seg: int = 10,
    bow_col=(0.90, 0.72, 0.30),
    bell_col=(1.00, 0.92, 0.56),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shallow conical brass cymbal mesh with raised bell dome (local Y-up)."""
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    r_bell, r_out = float(radius * 0.28), float(radius)

    verts: list[list[float]] = [[0.0, 0.042, 0.0]]
    r1 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_bell), 0.014, float(sa[i] * r_bell)])
    r2 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_out), -0.012, float(sa[i] * r_out)])

    tris, cols, mats = [], [], []
    bc, bl = v3(bow_col), v3(bell_col)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([0, r1 + j, r1 + i])
        cols.append(bl)
        mats.append(MAT_METAL)
        tris.extend(([r1 + i, r1 + j, r2 + j], [r1 + i, r2 + j, r2 + i]))
        sh = F32(0.88 + 0.16 * math.sin(i * 1.4))
        cols.extend((bc * sh, bc * sh))
        mats.extend((MAT_METAL, MAT_METAL))
    return (
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
    )


# -----------------------------------------------------------------------------
# Precomputed Static Instrument Sub-Packs (baked into 1 fast static stage mesh!)
# -----------------------------------------------------------------------------
def _build_grand_piano_local():
    """Glossy ebony concert grand piano with open lid, brushed gold harp & individual golden strings!"""
    mp = MeshPack()
    ebony = hex_rgb("#11131d")
    ebony_hi = hex_rgb("#242a40")
    gold_plate = hex_rgb("#8a6620")
    gold_string = hex_rgb("#ffe276")
    royal_velvet = hex_rgb("#1d4cc0")
    ivory = hex_rgb("#eee8dc")

    # 3 tapered legs + golden brass pedal lyre
    for lx, lz in ((-0.52, -0.22), (0.52, -0.22), (0.04, 0.88)):
        mp.add_cylinder(lx, 0.34, lz, 0.040, 0.68, n_seg=6, shell_col=ebony_hi, mat=MAT_WOOD)
        mp.add_cylinder(lx, 0.03, lz, 0.026, 0.06, n_seg=6, shell_col=gold_string, mat=MAT_METAL)
    mp.add_box(0.0, 0.28, -0.14, 0.08, 0.22, 0.020, ebony_hi, mat=MAT_WOOD)
    mp.add_box(0.0, 0.08, -0.16, 0.10, 0.024, 0.050, gold_string, mat=MAT_METAL)

    # Sculpted 3-tier curved glossy ebony soundbox
    mp.add_box(0.00, 0.78, 0.04, 0.62, 0.135, 0.32, ebony, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.38, 0.5, 1.05, 1.05))
    mp.add_box(-0.08, 0.78, 0.50, 0.48, 0.130, 0.28, ebony, yaw=0.08, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.35, 0.5, 1.05, 1.05))
    mp.add_box(-0.18, 0.78, 0.88, 0.32, 0.125, 0.20, ebony, yaw=0.16, mat=MAT_METAL, face_tint=(1.0, 0.85, 1.35, 0.5, 1.05, 1.05))

    # Brushed cast-iron gold harp plate (controlled luminance so strings pop cleanly without bloom blowout!)
    mp.add_box(-0.02, 0.922, 0.14, 0.52, 0.016, 0.26, gold_plate, mat=MAT_METAL, emissive=0.06)
    mp.add_box(-0.10, 0.922, 0.56, 0.38, 0.016, 0.24, gold_plate * F32(1.12), mat=MAT_METAL, emissive=0.05)
    mp.add_box(0.00, 0.938, -0.06, 0.54, 0.015, 0.04, royal_velvet, mat=MAT_TERRAIN)

    # 8 crisp gleaming individual golden harp strings baked directly into the soundbox!
    for k in range(8):
        u = k / 7.0
        p0 = np.array([-0.44 + u * 0.86, 0.948, -0.02], F32)
        p1 = np.array([-0.34 + u * 0.52, 0.948, 0.84 - u * 0.38], F32)
        mp.add_beam(p0, p1, 0.009, gold_string, mat=MAT_GLOW, emissive=0.35)

    # Keyboard cheek blocks, keybed & crisp ivory + ebony keys strip
    mp.add_box(0.0, 0.68, -0.34, 0.63, 0.040, 0.14, ebony_hi, mat=MAT_METAL)
    mp.add_box(0.0, 0.732, -0.36, 0.56, 0.020, 0.105, ivory, mat=MAT_TERRAIN, emissive=0.08)
    for bk in (-0.42, -0.28, -0.10, 0.04, 0.18, 0.36):
        mp.add_box(bk, 0.754, -0.32, 0.036, 0.011, 0.042, ebony, mat=MAT_METAL)

    # Music desk with crisp ivory sheet music
    mp.add_box(0.0, 1.03, -0.22, 0.34, 0.12, 0.016, ebony_hi, pitch=0.28, mat=MAT_WOOD)
    mp.add_box(0.0, 1.04, -0.24, 0.25, 0.09, 0.012, ivory, pitch=0.28, mat=MAT_TERRAIN, emissive=0.10)

    # Open Glossy Ebony Lid HINGED on back (+X), PROPPED OPEN toward audience (-X)!
    mp.add_box(
        0.04, 1.24, 0.26, 0.58, 0.022, 0.52, ebony_hi,
        roll=-0.52, mat=MAT_METAL, face_tint=(1.0, 0.9, 1.38, 1.25, 1.0, 1.0),
    )
    mp.add_box(
        -0.04, 1.28, 0.76, 0.38, 0.020, 0.26, ebony_hi,
        yaw=0.12, roll=-0.52, mat=MAT_METAL, face_tint=(1.0, 0.9, 1.35, 1.25, 1.0, 1.0),
    )
    mp.add_cylinder(-0.44, 1.22, 0.16, 0.016, 0.58, n_seg=6, shell_col=gold_string, mat=MAT_METAL, emissive=0.15)

    # Royal-blue cushioned piano bench for Dipsy
    mp.add_box(0.0, 0.45, -0.76, 0.35, 0.046, 0.15, royal_velvet, mat=MAT_TERRAIN)
    for bx in (-0.29, 0.29):
        mp.add_cylinder(bx, 0.22, -0.76, 0.024, 0.44, n_seg=6, shell_col=ebony_hi, mat=MAT_WOOD)
    return mp.build()


def _build_synth_station_local():
    """Neon-chan's dual-tier glowing cyan/magenta synthesizer rig + side holographic wave frame."""
    mp = MeshPack()
    frame = hex_rgb("#161a2c")
    chassis = hex_rgb("#1e2340")
    cyan = hex_rgb("#24e0f5")
    pink = hex_rgb("#f044c8")
    key_w = hex_rgb("#dceef8")

    # Sleek X-stand legs + crossbar
    for sx in (-0.42, 0.42):
        mp.add_box(sx, 0.38, 0.00, 0.028, 0.44, 0.030, frame, pitch=0.38, mat=MAT_METAL)
        mp.add_box(sx, 0.38, 0.00, 0.028, 0.44, 0.030, frame, pitch=-0.38, mat=MAT_METAL)
    mp.add_box(0.0, 0.40, 0.0, 0.46, 0.022, 0.022, frame, mat=MAT_METAL)

    # Lower 61-key cyan synth tier
    mp.add_box(0.0, 0.76, 0.04, 0.58, 0.044, 0.20, chassis, mat=MAT_METAL)
    mp.add_box(0.0, 0.81, 0.09, 0.52, 0.015, 0.115, key_w, mat=MAT_TERRAIN, emissive=0.12)
    mp.add_box(0.0, 0.76, 0.245, 0.58, 0.018, 0.014, cyan, mat=MAT_GLOW, emissive=0.72)

    # Upper tilted magenta synth tier
    mp.add_box(0.0, 1.00, -0.06, 0.50, 0.038, 0.15, chassis, pitch=-0.26, mat=MAT_METAL)
    mp.add_box(0.0, 1.05, -0.03, 0.44, 0.014, 0.090, key_w, pitch=-0.26, mat=MAT_TERRAIN, emissive=0.12)
    mp.add_box(0.0, 1.00, 0.098, 0.50, 0.016, 0.014, pink, pitch=-0.26, mat=MAT_GLOW, emissive=0.72)

    # Side holographic synth wave frame on stage-right edge
    mp.add_box(0.66, 1.18, -0.06, 0.23, 0.15, 0.012, hex_rgb("#0b1830"), yaw=-0.36, mat=MAT_GLOW, emissive=0.18)
    mp.add_box(0.66, 1.33, -0.06, 0.24, 0.012, 0.016, cyan, yaw=-0.36, mat=MAT_GLOW, emissive=0.78)
    mp.add_box(0.66, 1.03, -0.06, 0.24, 0.012, 0.016, pink, yaw=-0.36, mat=MAT_GLOW, emissive=0.78)
    return mp.build()


def _build_drum_stands_local():
    """Chonk's static chrome drum stands & throne."""
    mp = MeshPack()
    ch = hex_rgb("#c8d0dc")
    ch_d = hex_rgb("#7e8898")
    for lx, ly0, ly1, lz, rad in (
        (-0.38, 0.02, 0.59, -0.22, 0.018),
        (-0.72, 0.02, 0.96, -0.18, 0.016),
        (-0.82, 0.02, 1.24, 0.12, 0.017),
        (0.82, 0.02, 1.12, 0.04, 0.017),
        (0.00, 0.64, 0.80, 0.02, 0.018),
        (0.36, 0.02, 0.48, -0.30, 0.014),
        (0.68, 0.02, 0.48, -0.16, 0.014),
    ):
        mp.add_cylinder(lx, 0.5 * (ly0 + ly1), lz, rad, ly1 - ly0, n_seg=6, shell_col=ch, mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.22, -0.62, 0.024, 0.42, n_seg=6, shell_col=ch_d, mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.45, -0.62, 0.17, 0.075, n_seg=8, shell_col=hex_rgb("#261c1c"), top_col=hex_rgb("#382828"), mat=MAT_TERRAIN)
    for bx, bz in ((-0.38, -0.22), (-0.72, -0.18), (-0.82, 0.12), (0.82, 0.04)):
        mp.add_box(bx, 0.03, bz, 0.18, 0.014, 0.015, ch_d, yaw=0.4, mat=MAT_METAL)
        mp.add_box(bx, 0.03, bz, 0.18, 0.014, 0.015, ch_d, yaw=-0.8, mat=MAT_METAL)
    return mp.build()


def _build_mic_stand_local():
    """Gemma-chan's sleek chrome concert mic stand angled gracefully toward her."""
    mp = MeshPack()
    ch = hex_rgb("#96a2b6")
    dk = hex_rgb("#1c202c")
    cyan = hex_rgb("#48d8ff")
    mp.add_cylinder(0.0, 0.020, 0.0, 0.14, 0.036, n_seg=8, shell_col=dk, top_col=hex_rgb("#2a3040"), mat=MAT_METAL)
    mp.add_cylinder(0.0, 0.66, 0.0, 0.016, 1.28, n_seg=6, shell_col=ch, mat=MAT_METAL)
    mp.add_box(-0.18, 1.32, -0.09, 0.22, 0.012, 0.012, ch, yaw=-0.42, pitch=0.14, mat=MAT_METAL)
    mp.add_cylinder(-0.37, 1.35, -0.16, 0.032, 0.078, n_seg=8, axis="z", shell_col=ch, top_col=cyan, mat=MAT_METAL)
    return mp.build()


# -----------------------------------------------------------------------------
# Precomputed Rooftop Skyline (with 512-entry 1D Azimuth LUT!), Stars & Fairy Lights
# -----------------------------------------------------------------------------
def _build_rooftop_skyline():
    rng = np.random.default_rng(2026)
    n_b = 30
    b_u0 = np.linspace(-1.32, 1.22, n_b, dtype=F32)
    b_w = rng.uniform(0.062, 0.125, n_b).astype(F32)
    b_h = rng.uniform(0.09, 0.27, n_b).astype(F32)
    center_dip = np.clip(np.abs(b_u0 + b_w * F32(0.5)) * F32(0.85), F32(0.32), F32(1.0))
    b_h = (b_h * (F32(0.58) + F32(0.72) * center_dip)).astype(F32)

    # Precompute 512-entry 1D azimuth LUT in [-pi, pi] -> O(1) skyline height & spire lookup!
    lut_n = 512
    lut_az = np.linspace(-math.pi, math.pi, lut_n, endpoint=False, dtype=F32)
    lut_h = np.full(lut_n, F32(-1.0), F32)
    lut_bid = np.full(lut_n, -1, I32)
    for bi in range(n_b):
        m = (lut_az >= b_u0[bi]) & (lut_az <= b_u0[bi] + b_w[bi])
        higher = m & (b_h[bi] > lut_h)
        lut_h[higher] = b_h[bi]
        lut_bid[higher] = bi
        # Add subtle radio spire on tall buildings
        if b_h[bi] > 0.21:
            mid_az = b_u0[bi] + b_w[bi] * F32(0.5)
            sp_m = np.abs(lut_az - mid_az) < F32(0.007)
            lut_h[sp_m] = np.maximum(lut_h[sp_m], b_h[bi] + F32(0.055))

    # Background silhouette ridge so there is NEVER a flat salmon gap behind the stage!
    lut_h_far = (F32(0.055) + F32(0.025) * np.sin(lut_az * F32(7.0) + F32(0.6))).astype(F32)
    lut_h = np.maximum(lut_h, np.where(np.abs(lut_az) < F32(1.55), lut_h_far, F32(-1.0)))

    star_az = rng.uniform(-1.35, 1.35, 90).astype(F32)
    star_el = rng.uniform(0.18, 0.70, 90).astype(F32)
    star_dirs = np.stack(
        (np.sin(star_az) * np.cos(star_el), np.sin(star_el), -np.cos(star_az) * np.cos(star_el)),
        axis=-1,
    ).astype(F32)
    star_br = rng.uniform(0.45, 1.0, 90).astype(F32)
    star_ph = rng.uniform(0.0, math.tau, 90).astype(F32)
    star_tint = rng.choice(3, 90)

    bokeh_az = rng.uniform(-1.08, 1.08, 32).astype(F32)
    bokeh_el = rng.uniform(-0.01, 0.14, 32).astype(F32)
    bokeh_pos = np.stack(
        (np.sin(bokeh_az) * F32(28.0), F32(1.2) + bokeh_el * F32(18.0), -np.cos(bokeh_az) * F32(28.0)),
        axis=-1,
    ).astype(F32)
    bokeh_r = rng.uniform(0.32, 0.72, 32).astype(F32)
    bokeh_col_i = rng.integers(0, 4, 32)
    bokeh_ph = rng.uniform(0.0, math.tau, 32).astype(F32)

    fairy_pts, fairy_ph = [], []
    spans = (
        (np.array([-5.1, 4.08, -2.55], F32), np.array([5.1, 4.08, -2.55], F32), 0.70, 16),
        (np.array([-5.1, 3.94, -0.35], F32), np.array([5.1, 3.94, -0.35], F32), 0.62, 14),
        (np.array([-4.8, 3.86, 1.95], F32), np.array([4.8, 3.86, 1.95], F32), 0.54, 12),
    )
    for p0, p1, sag, cnt in spans:
        for k in range(1, cnt):
            u = k / cnt
            pt = p0 * F32(1.0 - u) + p1 * F32(u)
            pt[1] -= F32(4.0 * sag * u * (1.0 - u))
            fairy_pts.append(pt)
            fairy_ph.append(float(rng.uniform(0.0, math.tau)))

    return (
        (lut_h, lut_bid, lut_n),
        (star_dirs, star_br, star_ph, star_tint),
        (bokeh_pos, bokeh_r, bokeh_col_i, bokeh_ph),
        (np.asarray(fairy_pts, F32), np.asarray(fairy_ph, F32), spans),
    )


_ROOFTOP_LUT, _ROOFTOP_STARS, _ROOFTOP_BOKEH, _ROOFTOP_FAIRY = _build_rooftop_skyline()


# -----------------------------------------------------------------------------
# Precomputed Combined Static Concert Stage + Fixed Instruments + 3D Truss + Cans!
# -----------------------------------------------------------------------------
def _build_stage_meshes() -> tuple[dict[str, tuple], tuple]:
    """Bake tiered stage + piano + synth + drum stands + mic stand + 3D overhead truss/cans into 1 mesh per venue!"""
    piano_local = _build_grand_piano_local()
    synth_local = _build_synth_station_local()
    drum_stands_local = _build_drum_stands_local()
    mic_local = _build_mic_stand_local()
    R_piano = rot_y(PIANO_YAW)
    R_synth = rot_y(SYNTH_YAW)
    R_kit = rot_y(KIT_YAW)

    stages: dict[str, tuple] = {}
    for key, look in LOOKS.items():
        mp = MeshPack()
        st_top, st_side = look["stage_top"], look["stage_side"]
        lip1, lip2, trim = look["stage_lip"], look["stage_lip2"], look["trim_col"]
        dark_cab, grille = hex_rgb("#13151e"), hex_rgb("#262b38")
        riser_top, riser_side = st_top * F32(1.12), st_side * F32(1.10)
        style = look["style"]

        # 1. Main Wide Stage Deck + Front Step + Glowing Stage Lip
        mp.add_box(0.0, STAGE_Y * 0.5, -0.25, 4.60, STAGE_Y * 0.5, 2.10, st_side,
                   mat=MAT_WOOD if style != "arena" else MAT_METAL,
                   face_tint=(0.95, 0.72, 1.38, 0.5, 0.88, 0.88))
        mp.add_box(0.0, STAGE_Y - 0.02, -0.25, 4.62, 0.022, 2.12, st_top,
                   mat=MAT_WOOD if style != "arena" else MAT_ROAD,
                   face_tint=(1.0, 0.8, 1.18, 0.5, 0.92, 0.92))
        mp.add_box(0.0, 0.09, 1.98, 4.38, 0.09, 0.16, st_side * F32(0.92), mat=MAT_WOOD)
        mp.add_box(0.0, STAGE_Y - 0.018, 1.88, 4.50, 0.020, 0.025, lip1, mat=MAT_GLOW, emissive=0.58)

        # 2. Drum Riser (Chonk) & Synth Riser (Neon-chan)
        dh = DRUM_Y - STAGE_Y
        mp.add_box(-0.76, STAGE_Y + dh * 0.5, -1.42, 1.06, dh * 0.5, 0.80, riser_side,
                   mat=MAT_WOOD if style != "arena" else MAT_METAL,
                   face_tint=(1.0, 0.72, 1.32, 0.5, 0.90, 0.90))
        mp.add_box(-0.76, DRUM_Y - 0.015, -0.61, 1.04, 0.018, 0.022, lip1, mat=MAT_GLOW, emissive=0.58)

        sh = SYNTH_Y - STAGE_Y
        mp.add_box(1.28, STAGE_Y + sh * 0.5, -1.16, 0.82, sh * 0.5, 0.68, riser_side,
                   mat=MAT_METAL, face_tint=(1.0, 0.72, 1.32, 0.5, 0.90, 0.90))
        # Subtle recessed synth riser edge (avoids crossing Gemma's mic stand brightly!)
        mp.add_box(1.28, SYNTH_Y - 0.015, -0.47, 0.76, 0.015, 0.018, lip2, mat=MAT_GLOW, emissive=0.48)

        # 3. Left Piano Wing (Dipsy) & Right Violin Wing (Inky)
        wh = WING_Y - STAGE_Y
        mp.add_box(-3.16, STAGE_Y + wh * 0.5, -0.70, 1.32, wh * 0.5, 0.96, riser_top,
                   mat=MAT_WOOD, face_tint=(1.0, 0.75, 1.28, 0.5, 0.92, 0.92))
        mp.add_box(-3.16, WING_Y - 0.014, 0.27, 1.28, 0.016, 0.020, lip1 * F32(0.88), mat=MAT_GLOW, emissive=0.50)

        mp.add_box(3.35, STAGE_Y + wh * 0.5, -0.52, 0.96, wh * 0.5, 0.84, riser_top,
                   mat=MAT_WOOD if style != "arena" else MAT_METAL,
                   face_tint=(1.0, 0.75, 1.28, 0.5, 0.92, 0.92))
        mp.add_box(3.35, WING_Y - 0.014, 0.33, 0.92, 0.016, 0.020, hex_rgb("#9b59ff"), mat=MAT_GLOW, emissive=0.60)

        # 4. Inky's Glossy Outer Liquid-Ink Puddle Disc
        mp.add_cylinder(
            float(INK_POOL_POS[0]), float(INK_POOL_POS[1]), float(INK_POOL_POS[2]),
            radius=0.58, height=0.016, n_seg=12, shell_col=hex_rgb("#07060d"),
            top_col=hex_rgb("#0a0816"), mat=MAT_WATER, head_mat=MAT_WATER,
        )

        # 5. Front Stage Wedge Monitors & Side Tube Amp Stacks
        for wx, wyaw in ((-2.45, 0.14), (-0.75, 0.05), (0.88, -0.05), (2.48, -0.14)):
            mp.add_box(wx, STAGE_Y + 0.11, 1.56, 0.25, 0.10, 0.16, dark_cab, yaw=wyaw, pitch=-0.34, mat=MAT_METAL)
            mp.add_box(wx, STAGE_Y + 0.13, 1.50, 0.20, 0.075, 0.02, grille, yaw=wyaw, pitch=-0.34, mat=MAT_METAL)
        for sx, ayaw, accent_c in ((-4.32, 0.42, hex_rgb("#26e6da")), (4.30, -0.42, hex_rgb("#eef2ff"))):
            mp.add_box(sx, STAGE_Y + 0.38, 0.48, 0.29, 0.38, 0.23, dark_cab, yaw=ayaw, mat=MAT_METAL)
            mp.add_box(sx, STAGE_Y + 0.38, 0.52, 0.23, 0.30, 0.21, grille, yaw=ayaw, mat=MAT_TERRAIN)
            mp.add_box(sx, STAGE_Y + 0.84, 0.48, 0.27, 0.11, 0.20, dark_cab * F32(1.2), yaw=ayaw, mat=MAT_METAL)
            mp.add_box(sx, STAGE_Y + 0.84, 0.68, 0.15, 0.026, 0.02, accent_c, yaw=ayaw, mat=MAT_GLOW, emissive=0.72)

        # 6. Venue Pillars, Rooftop Parapet Wall, 3D Truss Beams & Overhead Spotlight Cans!
        pillar_c = hex_rgb("#222634") if style != "jazz" else hex_rgb("#2d1b12")
        for sx in (-4.95, 4.95):
            mp.add_box(sx, 2.15, -2.55, 0.14, 2.15, 0.14, pillar_c, mat=MAT_METAL)
            if style == "rooftop":
                mp.add_box(sx, 2.05, 1.95, 0.07, 2.05, 0.07, pillar_c, mat=MAT_METAL)

        if style == "rooftop":
            # Solid dark stone/slate rooftop parapet wall (eliminates awkward flat pink horizon gap!)
            mp.add_box(0.0, 0.44, -2.72, 6.20, 0.44, 0.12, hex_rgb("#141728"), mat=MAT_METAL,
                       face_tint=(1.0, 0.8, 1.2, 0.5, 0.9, 0.9))
            mp.add_box(0.0, 0.96, -2.62, 5.10, 0.032, 0.032, hex_rgb("#3c445c"), mat=MAT_METAL)
            for rx in (-3.6, -1.8, 0.0, 1.8, 3.6):
                mp.add_box(rx, 0.66, -2.62, 0.028, 0.30, 0.028, hex_rgb("#343c52"), mat=MAT_METAL)
            mp.add_box(0.0, 0.99, -2.60, 4.85, 0.015, 0.016, lip1, mat=MAT_GLOW, emissive=0.58)
            # Bake subtle warm-bronze fairy light wires into static stage mesh
            _, _, spans = _ROOFTOP_FAIRY
            cord_c = hex_rgb("#2e2638")
            for p0, p1, sag, cnt in spans[:2]:
                prev_pt = p0
                for k in range(1, cnt + 1):
                    u = k / cnt
                    pt = p0 * F32(1.0 - u) + p1 * F32(u)
                    pt[1] -= F32(4.0 * sag * u * (1.0 - u))
                    mp.add_beam(prev_pt, pt, 0.011, cord_c, mat=MAT_METAL)
                    prev_pt = pt
        else:
            # Crisp 3D overhead lighting truss + theatrical spotlight cans (replaces 44 draw_line_3d calls!)
            truss_c = hex_rgb("#242a3d") if style == "arena" else hex_rgb("#342419")
            for tz in (-2.45, 0.95):
                mp.add_box(0.0, 4.46, tz, 4.95, 0.045, 0.055, truss_c, mat=MAT_METAL)
                mp.add_box(0.0, 4.22, tz, 4.95, 0.040, 0.055, truss_c, mat=MAT_METAL)
            if style == "jazz":
                mp.add_box(0.0, 4.18, -2.55, 5.10, 0.09, 0.14, trim * F32(0.82), mat=MAT_METAL)
                # 5 vintage brass spotlight cans along front & back truss
                for cx_l, lcol in ((-3.4, look["spot_a"]), (-1.7, look["spot_d"]), (0.0, look["spot_b"]), (1.7, look["spot_d"]), (3.4, look["spot_c"])):
                    mp.add_cylinder(cx_l, 4.02, -2.30, 0.11, 0.18, n_seg=6, shell_col=hex_rgb("#241b16"), bot_col=lcol, mat=MAT_METAL, head_mat=MAT_GLOW, emissive=0.35)
            else:
                # Prism Arena LED totems + glowing prism overhead arch accents + spotlight pods!
                for sx in (-4.75, 4.75):
                    mp.add_box(sx, 2.25, -2.35, 0.08, 1.95, 0.08, lip1 if sx < 0 else lip2, mat=MAT_GLOW, emissive=0.72)
                for cx_l, lcol in ((-3.6, look["spot_a"]), (-1.2, look["spot_c"]), (1.2, look["spot_b"]), (3.6, look["spot_d"])):
                    mp.add_cylinder(cx_l, 4.10, -2.28, 0.12, 0.18, n_seg=6, shell_col=hex_rgb("#161a2c"), bot_col=lcol, mat=MAT_METAL, head_mat=MAT_GLOW, emissive=0.50)

        # 7. Foreground Jazz Bistro Tables (positioned cleanly in wide-shot bottom corners!)
        if style == "jazz":
            tbl_c = hex_rgb("#160e0a")
            for tx, tz in ((-2.35, 3.85), (2.35, 3.85)):
                mp.add_cylinder(tx, 0.24, tz, 0.032, 0.48, n_seg=6, shell_col=tbl_c, mat=MAT_WOOD)
                mp.add_cylinder(tx, 0.50, tz, 0.36, 0.036, n_seg=8, shell_col=tbl_c, top_col=hex_rgb("#281710"), mat=MAT_WOOD)
                mp.add_cylinder(tx, 0.56, tz, 0.032, 0.085, n_seg=6, shell_col=hex_rgb("#eed8b2"), top_col=hex_rgb("#ffc04c"), mat=MAT_GLOW, head_mat=MAT_GLOW, emissive=0.72)

        # 8. Bake Fixed Concert Instruments right into the single static mesh
        mp.add_pack_transformed(piano_local, PIANO_ORIGIN, R_piano)
        mp.add_pack_transformed(synth_local, SYNTH_ORIGIN, R_synth)
        mp.add_pack_transformed(drum_stands_local, KIT_ORIGIN, R_kit)
        mp.add_pack_transformed(mic_local, MIC_POS)

        stages[key] = mp.build()

    # Shared 16-band reactive backdrop EQ wall using 2-triangle front-facing LED quads (6x fewer tris than 12-tri boxes!)
    eq_n, eq_segs = 16, 8
    eq_v, eq_t, eq_band, eq_frac, eq_dim = [], [], [], [], []
    vc = 0
    y0, step_y, seg_hy = 0.72, 0.34, 0.112
    quad_local = np.array([[-0.165, -seg_hy, 0.0], [0.165, -seg_hy, 0.0], [0.165, seg_hy, 0.0], [-0.165, seg_hy, 0.0]], F32)
    quad_t = np.array([[0, 1, 2], [0, 2, 3]], I32)
    for i in range(eq_n):
        u = (i - (eq_n - 1) * 0.5) / ((eq_n - 1) * 0.5)
        ex = u * 4.55
        ez = -3.45 + 0.58 * (u * u)
        eyaw = -u * 0.22
        cyw, syw = F32(math.cos(eyaw)), F32(math.sin(eyaw))
        for k in range(eq_segs):
            yc = y0 + k * step_y + seg_hy
            v = quad_local.copy()
            vx = v[:, 0] * cyw + v[:, 2] * syw
            vz = -v[:, 0] * syw + v[:, 2] * cyw
            v[:, 0] = vx + F32(ex)
            v[:, 1] += F32(yc)
            v[:, 2] = vz + F32(ez)
            eq_v.append(v)
            eq_t.append(quad_t + I32(vc))
            frac = (k + 0.5) / eq_segs
            dim = 0.18 if (1.55 <= yc <= 2.75 and abs(u) < 0.80) else 0.92
            eq_band.extend([i, i])
            eq_frac.extend([frac, frac])
            eq_dim.extend([dim, dim])
            vc += 4

    eq_bank = (
        np.concatenate(eq_v, axis=0).astype(F32),
        np.concatenate(eq_t, axis=0).astype(I32),
        np.array(eq_band, I32),
        np.array(eq_frac, F32),
        np.array(eq_dim, F32),
    )
    return stages, eq_bank


_STAGE_MESHES, _EQ_BANK = _build_stage_meshes()


# -----------------------------------------------------------------------------
# Fast Analytic Live Venue Backdrop & Glossy Concert Floor Renderer
# -----------------------------------------------------------------------------
_MOON_COL = np.array([1.08, 0.97, 0.74], F32)
_MOON_HALO = np.array([0.40, 0.36, 0.50], F32)
_CITY_BASE = np.array([0.044, 0.046, 0.115], F32)
_CITY_WARM = np.array([1.00, 0.80, 0.44], F32)
_CITY_COOL = np.array([0.46, 0.88, 1.00], F32)
_STAR_PAL = np.array([[1.00, 0.97, 0.90], [0.76, 0.90, 1.00], [1.00, 0.86, 0.92]], F32)
_BOKEH_PAL = np.array([[1.00, 0.72, 0.34], [0.42, 0.86, 1.00], [1.00, 0.48, 0.72], [0.96, 0.88, 0.56]], F32)
_CANDLE_GLOW = np.array([1.15, 0.72, 0.28], F32)
_BOW_COL = hex_rgb("#e6d0ff")
_RIPPLE_COL = hex_rgb("#b472ff")
_VIOLIN_SPARK = hex_rgb("#c484ff")


def render_venue_backdrop(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    kick_env: float,
    pad_env: float,
    energy: float,
    mode: str = "blocks",
) -> None:
    """Ultra-fast 1D flat-indexed analytic concert venue background + glossy stage-lit floor."""
    style = look["style"]
    ux_2, uy_2, uz_2 = cam.unnorm_rays()
    ux = ux_2.ravel()
    uy = uy_2.ravel()
    uz = uz_2.ravel()
    rgb_f = fb.rgb.reshape(-1, 3)
    zbuf_f = fb.zbuf.ravel()
    mat_f = fb.matbuf.ravel()
    cx, cy, cz = float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])

    zbuf_f.fill(F32(1e6))

    if style == "rooftop":
        rx_2, ry_2, rz_2 = cam.ray_dirs()
        rx = rx_2.ravel()
        ry = ry_2.ravel()
        rz = rz_2.ravel()

        rgb_f[:] = look["sky_hor"]
        mat_f.fill(U8(MAT_SKY))

        # Only evaluate twilight gradient, crescent moon & 360-deg skyline on sky-visible rays!
        sky_idx = np.flatnonzero(ry > F32(-0.22))
        if len(sky_idx) > 0:
            rxs, rys, rzs = rx[sky_idx], ry[sky_idx], rz[sky_idx]
            up_t = np.clip((rys + F32(0.06)) * F32(1.0 / 0.72), F32(0.0), F32(1.0))
            low_m = np.clip(up_t * F32(2.1), F32(0.0), F32(1.0))
            hi_m = np.clip((up_t - F32(0.30)) * F32(1.0 / 0.70), F32(0.0), F32(1.0))
            sky = look["sky_hor"] * (F32(1.0) - low_m)[:, None] + look["sky_mid"] * low_m[:, None]
            sky = sky * (F32(1.0) - hi_m)[:, None] + look["sky_top"] * hi_m[:, None]
            dy_s = (rys - F32(0.06)) * F32(7.0)
            dx_s = (rxs + F32(0.24)) * F32(1.40)
            sky += look["sunset_glow"] * (np.exp(-(dy_s * dy_s + dx_s * dx_s)) * F32(0.42 + 0.08 * pad_env))[:, None]

            # Sleek crescent moon tucked cleanly below top frame edge with generous twilight sky above!
            dm_x = rxs - F32(0.42)
            dm_y = rys - F32(0.165)
            dm2 = dm_x * dm_x + dm_y * dm_y
            dm_cut = (dm_x - F32(0.015)) ** 2 + (dm_y - F32(0.009)) ** 2
            in_moon_hemi = rzs < F32(-0.25)
            moon_disc = (dm2 < F32(0.00105)) & (dm_cut > F32(0.00072)) & in_moon_hemi
            if moon_disc.any():
                sky[moon_disc] = _MOON_COL
            moon_halo = np.exp(-dm2 * F32(88.0)) * in_moon_hemi
            sky += _MOON_HALO * (moon_halo * F32(0.44))[:, None]
            rgb_f[sky_idx] = sky

            # Ultra-fast O(1) 1D 360-degree azimuth LUT city skyline (wraps cleanly on side-angle shots too!)
            lut_h, lut_bid, lut_n = _ROOFTOP_LUT
            az = np.arctan2(rxs, -rzs)
            lut_i = np.clip(((az + F32(math.pi)) * F32(lut_n / math.tau)).astype(I32), 0, lut_n - 1)
            skyline_h = lut_h[lut_i]
            hit_city = (rys < skyline_h) & (rys > F32(-0.18))
            if hit_city.any():
                ci_local = np.flatnonzero(hit_city)
                ci = sky_idx[ci_local]
                au, el, sh = az[ci_local], rys[ci_local], skyline_h[ci_local]
                bid = lut_bid[lut_i[ci_local]]
                edge = np.exp(-np.maximum(sh - el, F32(0.0)) * F32(42.0)) * F32(0.24)
                depth_tint = F32(0.80) + F32(0.28) * ((bid & 1).astype(F32))
                col = _CITY_BASE[None, :] * depth_tint[:, None] + look["sunset_glow"][None, :] * edge[:, None]
                au115 = au * F32(115.0)
                el115 = el * F32(115.0)
                wx_g = np.floor(au115).astype(I32)
                wy_g = np.floor(el115).astype(I32)
                fx_w = au115 - wx_g.astype(F32)
                fy_w = el115 - wy_g.astype(F32)
                in_win = (fx_w > F32(0.24)) & (fx_w < F32(0.74)) & (fy_w > F32(0.28)) & (fy_w < F32(0.76)) & (el > F32(0.01))
                h_hash = ((wx_g * I32(374761393) + wy_g * I32(668265263)) ^ (wx_g * I32(1274126177))) & I32(0xFF)
                lit_w = in_win & (h_hash < I32(74))
                if lit_w.any():
                    warm = (h_hash[lit_w] & I32(3)) != 0
                    w_col = np.where(warm[:, None], _CITY_WARM[None, :], _CITY_COOL[None, :])
                    col[lit_w] += w_col * F32(0.46 + 0.14 * math.sin(t * 1.4))
                rgb_f[ci] = col
                zbuf_f[ci] = F32(42.0)
                mat_f[ci] = np.where(lit_w, U8(MAT_GLOW), U8(MAT_TERRAIN))

        st = fb.get_stamper()
        s_dirs, s_br, s_ph, s_tint = _ROOFTOP_STARS
        sx, sy, sd, sok = cam.project(cam.pos[None, :] + s_dirs * F32(65.0))
        if sok.any():
            si = np.flatnonzero(sok)
            tw = F32(0.62) + F32(0.38) * np.sin(F32(t * 2.1) + s_ph[si])
            st.soft_splat(fb, sx[si], sy[si], sd[si], np.full(len(si), F32(0.75), F32),
                          _STAR_PAL[s_tint[si]] * (s_br[si] * tw * F32(0.88))[:, None], additive=True, mat_id=MAT_STAR)

        b_pos, b_r, b_ci, b_ph = _ROOFTOP_BOKEH
        bx, by, bd, bok = cam.project(b_pos)
        if bok.any():
            bi = np.flatnonzero(bok)
            pulse = F32(0.24) + F32(0.12) * np.sin(F32(t * 1.6) + b_ph[bi]) + F32(0.10 * pad_env)
            r_px = np.clip(cam.pixel_radius(b_r[bi], bd[bi]), F32(1.4), F32(4.0))
            st.soft_splat(fb, bx[bi], by[bi], bd[bi], r_px, _BOKEH_PAL[b_ci[bi]] * pulse[:, None], additive=True, mat_id=MAT_GLOW, depth_test=False)
    else:
        rgb_f[:] = look["sky_top"]
        mat_f.fill(U8(MAT_SKY))

        if style == "arena":
            ti = np.flatnonzero(uy > F32(0.05))
            if len(ti) > 0:
                u_x, u_y = ux[ti], uy[ti]
                up_t = np.clip(u_y * F32(1.4), F32(0.0), F32(1.0))
                ribs = np.power(np.abs(np.sin(u_x * F32(8.5))), F32(14.0)) * up_t
                rgb_f[ti] = (
                    look["sky_hor"] * (F32(1.0) - up_t)[:, None]
                    + look["sky_top"] * up_t[:, None]
                    + look["spot_a"] * (ribs * F32(0.16))[:, None]
                )

        idx_b = np.flatnonzero(uz < F32(-1e-4))
        if len(idx_b) > 0:
            tb = F32(ROOM_BACK_Z - cz) / uz[idx_b]
            valid = tb > F32(cam.near)
            if valid.any():
                idx_v, tb_v = idx_b[valid], tb[valid]
                px = F32(cx) + tb_v * ux[idx_v]
                py = F32(cy) + tb_v * uy[idx_v]
                in_b = (py >= F32(-0.02)) & (py <= F32(ROOM_CEIL_Y)) & (np.abs(px) <= F32(ROOM_SIDE_X))
                if in_b.any():
                    ii = idx_v[in_b]
                    px, py, zb = px[in_b], py[in_b], tb_v[in_b]
                    if style == "jazz":
                        is_curt = np.abs(px) > F32(3.35)
                        slat_p = (px * F32(4.6)) % F32(1.0)
                        groove = (slat_p < F32(0.22)) | (slat_p > F32(0.92))
                        s_rnd = np.sin(np.clip((slat_p - F32(0.22)) * F32(1.0 / 0.70), F32(0.0), F32(1.0)) * F32(math.pi))
                        wood_c = np.where(
                            groove[:, None],
                            look["wall_groove"][None, :],
                            look["wall_base"][None, :] * F32(0.66) + look["wall_slat"][None, :] * (F32(0.76) * s_rnd[:, None]),
                        )
                        if is_curt.any():
                            ci_c = np.flatnonzero(is_curt)
                            pleat = F32(0.5) + F32(0.5) * np.sin(px[ci_c] * F32(5.2 * math.pi) + F32(0.25) * np.sin(py[ci_c] * F32(1.2)))
                            wood_c[ci_c] = look["curtain_a"][None, :] * (F32(1.0) - pleat)[:, None] + look["curtain_b"][None, :] * (pleat * F32(1.18))[:, None]
                        dx_c = px * F32(0.38)
                        dy_c = (py - F32(2.40)) * F32(0.65)
                        halo = np.exp(-(dx_c * dx_c + dy_c * dy_c) * F32(0.65)) * F32(0.84 + 0.16 * energy)
                        sc_l = np.exp(-(((px + F32(3.0)) * F32(0.92)) ** 2 + ((py - F32(2.75)) * F32(0.92)) ** 2)) * F32(0.54)
                        sc_r = np.exp(-(((px - F32(3.0)) * F32(0.92)) ** 2 + ((py - F32(2.75)) * F32(0.92)) ** 2)) * F32(0.54)
                        lit = wood_c * (look["amb_sky"] + look["spot_b"] * F32(0.28) + look["spot_a"] * halo[:, None])
                        lit += look["spot_a"] * ((sc_l + sc_r) * F32(0.46))[:, None]
                        rail = (np.abs(py - F32(3.82)) < F32(0.055)) & (~is_curt)
                        lit[rail] = look["trim_col"] * F32(0.72)
                        mat_f[ii] = np.where(rail, U8(MAT_METAL), U8(MAT_WOOD))
                    else:
                        grid_u = np.abs(((px * F32(1.8)) % F32(1.0)) - F32(0.5)) * F32(2.0)
                        grid_v = np.abs(((py * F32(1.8)) % F32(1.0)) - F32(0.5)) * F32(2.0)
                        seam = np.maximum(grid_u, grid_v) > F32(0.88)
                        alb = np.where(seam[:, None], look["wall_groove"][None, :], look["wall_slat"][None, :])
                        aura_l = np.exp(-(((px + F32(2.8)) * F32(0.48)) ** 2 + ((py - F32(2.4)) * F32(0.55)) ** 2))
                        aura_r = np.exp(-(((px - F32(2.8)) * F32(0.48)) ** 2 + ((py - F32(2.4)) * F32(0.55)) ** 2))
                        arch_r = np.abs(np.sqrt((px * F32(0.28)) ** 2 + ((py - F32(0.6)) * F32(0.32)) ** 2) - F32(1.0))
                        arch = np.exp(-(arch_r * F32(16.0)) ** 2) * F32(0.55 + 0.35 * kick_env)
                        lit = alb * (look["amb_sky"] + look["spot_a"] * (aura_l * F32(1.12))[:, None] + look["spot_b"] * (aura_r * F32(1.12))[:, None])
                        lit += (look["spot_a"] * F32(0.55) + look["spot_b"] * F32(0.55)) * arch[:, None]
                        mat_f[ii] = U8(MAT_METAL)
                    edge_v = np.clip(F32(1.0) - (px * F32(0.115)) ** 2, F32(0.24), F32(1.0))
                    rgb_f[ii] = lit * edge_v[:, None]
                    zbuf_f[ii] = zb

    # 3. Glossy Reflective Concert Venue Floor (y = 0) — flat 1D masked!
    idx_f = np.flatnonzero(uy < F32(-1e-4))
    if len(idx_f) > 0:
        tf = F32(-cy) / uy[idx_f]
        valid_f = (tf > F32(cam.near)) & (tf < zbuf_f[idx_f])
        if valid_f.any():
            idx_v, tf_v = idx_f[valid_f], tf[valid_f]
            px = F32(cx) + tf_v * ux[idx_v]
            pz = F32(cz) + tf_v * uz[idx_v]
            in_f = (np.abs(px) <= F32(12.5)) & (pz >= F32(ROOM_BACK_Z - 1.5)) & (pz <= F32(14.0))
            if in_f.any():
                ii = idx_v[in_f]
                px, pz, zt = px[in_f], pz[in_f], tf_v[in_f]
                plank = (np.floor(px * F32(2.4)).astype(I32) & 1) == 0
                base = np.where(plank[:, None], look["floor_a"][None, :], look["floor_b"][None, :])
                sw = F32(0.45 * math.sin(t * 0.72))
                sp1 = np.exp(-(((px + F32(2.2) - sw) * F32(0.44)) ** 2 + ((pz - F32(2.4)) * F32(0.36)) ** 2))
                sp2 = np.exp(-(((px - F32(0.1) + sw * F32(0.5)) * F32(0.44)) ** 2 + ((pz - F32(2.6)) * F32(0.34)) ** 2))
                sp3 = np.exp(-(((px - F32(2.3) + sw) * F32(0.44)) ** 2 + ((pz - F32(2.4)) * F32(0.36)) ** 2))
                refl = (
                    look["spot_a"][None, :] * (sp1 * F32(0.42))[:, None]
                    + look["spot_d"][None, :] * (sp2 * F32(0.46 + 0.16 * kick_env))[:, None]
                    + look["spot_b"][None, :] * (sp3 * F32(0.42))[:, None]
                )
                if style == "arena":
                    gx = np.abs(((px * F32(0.9)) % F32(1.0)) - F32(0.5))
                    gz = np.abs(((pz * F32(0.9)) % F32(1.0)) - F32(0.5))
                    grid = ((gx > F32(0.47)) | (gz > F32(0.47))).astype(F32) * np.exp(-np.maximum(pz - F32(1.8), F32(0.0)) * F32(0.22))
                    refl += look["stage_lip"][None, :] * (grid * F32(0.24))[:, None]
                elif style == "jazz":
                    c_l = np.exp(-((px + F32(2.35)) ** 2 + (pz - F32(3.85)) ** 2) * F32(1.5))
                    c_r = np.exp(-((px - F32(2.35)) ** 2 + (pz - F32(3.85)) ** 2) * F32(1.5))
                    refl += _CANDLE_GLOW[None, :] * ((c_l + c_r) * F32(0.42))[:, None]
                fade = np.exp(-np.maximum(zt - F32(5.5), F32(0.0)) * F32(0.09))
                rgb_f[ii] = (base * (look["amb_gnd"] * F32(2.4) + F32(0.55) * refl) + refl * F32(0.40)) * fade[:, None]
                zbuf_f[ii] = zt
                mat_f[ii] = U8(MAT_ROAD)


# -----------------------------------------------------------------------------
# Combined Static Stage + Reactive Peak-Hold EQ Wall + Rooftop Fairy Bulbs
# -----------------------------------------------------------------------------
def draw_concert_stage(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look_key: str,
    look: dict,
    light_dir: np.ndarray,
    light_col: np.ndarray,
    fft_bands: np.ndarray,
    energy: float,
    kick_env: float,
    t: float,
    mode: str = "blocks",
) -> None:
    """Single batched draw for tiered stage + piano + synth + drum stands + mic stand + 3D truss, plus EQ & fairy bulbs."""
    vs, ts, cs, ms, es = _STAGE_MESHES[look_key]
    rasterize_triangles(
        fb, cam, vs, ts, cs, mat_ids=ms,
        light_dir=light_dir, light_col=light_col,
        amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
        emissive=es, spec_strength=0.42,
    )

    style = look["style"]
    if style != "rooftop":
        ev, et, e_band, e_frac, e_dim = _EQ_BANK
        gain = 0.50 if style == "jazz" else 0.96
        bands = np.asarray(fft_bands, F32)
        if bands.size < 16:
            bands = np.resize(bands, 16)
        levels = np.clip(bands[e_band] * F32(0.86 + 0.28 * energy), F32(0.08), F32(1.0))
        lit_mask = e_frac <= levels + F32(0.04)
        if lit_mask.any():
            sel = np.flatnonzero(lit_mask)
            fr = e_frac[sel]
            c_lo, c_mid, c_hi = look["eq_lo"][None, :], look["eq_mid"][None, :], look["eq_hi"][None, :]
            t1 = np.clip(fr * F32(2.0), F32(0.0), F32(1.0))[:, None]
            t2 = np.clip((fr - F32(0.5)) * F32(2.0), F32(0.0), F32(1.0))[:, None]
            bar_c = np.where((fr < F32(0.5))[:, None], c_lo * (F32(1.0) - t1) + c_mid * t1, c_mid * (F32(1.0) - t2) + c_hi * t2)
            # Crisp peak-cap boost on top active tile of each band!
            is_top = (levels[sel] - fr) < F32(0.11)
            peak_mul = np.where(is_top, F32(1.32), F32(1.0))[:, None]
            bar_c = bar_c * (e_dim[sel, None] * peak_mul * F32(gain * (0.86 + 0.24 * kick_env)))
            rasterize_triangles(
                fb, cam, ev, et[sel], bar_c, mat_ids=MAT_GLOW,
                light_dir=light_dir, light_col=light_col,
                amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
                emissive=bar_c * F32(0.80), spec_strength=0.0,
            )
    else:
        # Glowing warm Edison fairy string light bulbs draped across the starlight rooftop!
        f_pts, f_ph, _ = _ROOFTOP_FAIRY
        pts = f_pts.copy()
        pts[:, 0] += F32(0.045) * np.sin(F32(t * 1.45) + f_ph)
        pts[:, 1] += F32(0.020) * np.cos(F32(t * 1.85) + f_ph)
        fx, fy, fd, fok = cam.project(pts)
        if fok.any():
            fi = np.flatnonzero(fok)
            tw = F32(0.84) + F32(0.20) * np.sin(F32(t * 2.8) + f_ph[fi]) + F32(0.14 * energy)
            warm_bulb = np.array([1.15, 0.86, 0.42], F32)[None, :] * tw[:, None]
            st = fb.get_stamper()
            st.soft_splat(fb, fx[fi], fy[fi], fd[fi] - F32(0.02), np.clip(cam.pixel_radius(F32(0.115), fd[fi]), F32(1.0), F32(2.4)), warm_bulb * F32(0.76), additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Ultra-Fast Vectorized Batched 3D Musician Rig (All 7 LLM-tans in 1 Mesh Call!)
# -----------------------------------------------------------------------------
def _build_unit_prim_templates():
    """Build reusable compact unit sphere (14v/24t), 6-sided tube, and 10-pleat skirt templates."""
    # 6-sided tube along local +Y (0..1), 12 verts, 12 tris
    n_t = 6
    ang = np.linspace(0.0, math.tau, n_t, endpoint=False, dtype=F32)
    t_ca, t_sa = np.cos(ang), np.sin(ang)
    t_tris = []
    for i in range(n_t):
        j = (i + 1) % n_t
        t_tris.append([i, n_t + i, n_t + j])
        t_tris.append([i, n_t + j, j])
    tube_tris = np.asarray(t_tris, I32)

    # Compact 14-vertex, 24-triangle UV-sphere (rings at -1, -0.5, +0.5, +1)
    s_verts = [[0.0, -1.0, 0.0]]
    for lat in (-0.55, 0.55):
        rr = math.sqrt(max(1.0 - lat * lat, 0.0))
        for k in range(6):
            a = k * (math.tau / 6.0) + (0.52 if lat > 0 else 0.0)
            s_verts.append([math.cos(a) * rr, lat, math.sin(a) * rr])
    s_verts.append([0.0, 1.0, 0.0])
    s_tris = []
    for k in range(6):
        kn = (k + 1) % 6
        s_tris.append([0, 1 + k, 1 + kn])
        s_tris.append([1 + k, 7 + k, 7 + kn])
        s_tris.append([1 + k, 7 + kn, 1 + kn])
        s_tris.append([13, 7 + kn, 7 + k])
    sph_v = np.asarray(s_verts, F32)
    sph_t = np.asarray(s_tris, I32)

    # 12-pleat A-line skirt frustum (bottom y=0 r=1.0, mid stripe y=0.14, top y=1.0 r=0.52)
    n_sk = 12
    sk_ang = np.linspace(0.0, math.tau, n_sk, endpoint=False, dtype=F32)
    sk_ca, sk_sa = np.cos(sk_ang), np.sin(sk_ang)
    # 3 rings: bottom hem (0..11), stripe top (12..23), waist (24..35)
    sk_v = []
    for y_r, r_base in ((0.0, 1.0), (0.15, 0.93), (1.0, 0.50)):
        for i in range(n_sk):
            pl = 1.0 + (0.065 if (i & 1) == 0 else -0.045) * (1.0 - 0.65 * y_r)
            sk_v.append([float(sk_ca[i] * r_base * pl), y_r, float(sk_sa[i] * r_base * pl)])
    sk_t, sk_kind = [], []  # kind: 0=stripe, 1=light pleat, 2=dark pleat
    for i in range(n_sk):
        j = (i + 1) % n_sk
        # Hem stripe ring
        sk_t.extend(([i, n_sk + i, n_sk + j], [i, n_sk + j, j]))
        sk_kind.extend((0, 0))
        # Upper pleated body
        b = n_sk
        sk_t.extend(([b + i, b + n_sk + i, b + n_sk + j], [b + i, b + n_sk + j, b + j]))
        pk = 1 if (i & 1) == 0 else 2
        sk_kind.extend((pk, pk))
    # 16-vertex / 28-triangle smooth beret/dome sphere + 14-vertex compact sphere
    b_verts = [[0.0, -1.0, 0.0]]
    for lat in (-0.50, 0.0, 0.55):
        rr = math.sqrt(max(1.0 - lat * lat, 0.0))
        for k in range(8):
            a = k * (math.tau / 8.0)
            b_verts.append([math.cos(a) * rr, lat, math.sin(a) * rr])
    b_verts.append([0.0, 1.0, 0.0])
    b_tris = []
    for k in range(8):
        kn = (k + 1) % 8
        b_tris.append([0, 1 + k, 1 + kn])
        b_tris.append([1 + k, 9 + k, 9 + kn])
        b_tris.append([1 + k, 9 + kn, 1 + kn])
        b_tris.append([9 + k, 17 + k, 17 + kn])
        b_tris.append([9 + k, 17 + kn, 9 + kn])
        b_tris.append([25, 17 + kn, 17 + k])
    return (t_ca, t_sa, tube_tris), (sph_v, sph_t), (np.asarray(sk_v, F32), np.asarray(sk_t, I32), np.asarray(sk_kind, I32)), (np.asarray(b_verts, F32), np.asarray(b_tris, I32))


_TUBE_TMPL, _SPH_TMPL, _SKIRT_TMPL, _BERET_TMPL = _build_unit_prim_templates()


# Cached anime head shaders using ONLY public palette constants from _characters.py!
_HEAD_SHADER_CACHE: dict[tuple[str, str], object] = {}
_G_BADGE_SHADER = None


def _get_g_badge_shader():
    global _G_BADGE_SHADER
    if _G_BADGE_SHADER is not None:
        return _G_BADGE_SHADER
    wht = GEMMA["white"]
    pr, py, pg, pb = GEMMA["pin_r"], GEMMA["pin_y"], GEMMA["pin_g"], GEMMA["pin_b"]

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        out = np.broadcast_to(wht.reshape(1, 3), (len(lx), 3)).copy()
        em = np.zeros((len(lx), 3), F32)
        front = lz > F32(0.05)
        r = np.hypot(lx, ly)
        ring = front & (r >= F32(0.32)) & (r <= F32(0.76))
        if ring.any():
            ang = np.arctan2(ly, lx)
            bar = front & (lx > F32(0.0)) & (lx <= F32(0.76)) & (np.abs(ly) < F32(0.16))
            gap = (ang > F32(0.14)) & (ang < F32(0.72))
            arc = ring & (~gap)
            m_r = arc & (ang >= F32(0.72)) & (ang < F32(2.35))
            m_y = arc & ((ang >= F32(2.35)) | (ang < F32(-2.25)))
            m_g = arc & (ang >= F32(-2.25)) & (ang < F32(-0.62))
            m_b = (arc & (ang >= F32(-0.62)) & (ang <= F32(0.14))) | bar
            out[m_r] = pr
            out[m_y] = py
            out[m_g] = pg
            out[m_b] = pb
            em[m_r | m_y | m_g | m_b] = out[m_r | m_y | m_g | m_b] * F32(0.28)
        return out, em

    _G_BADGE_SHADER = surface_fn
    return surface_fn


def _get_head_shader(who: str, expr: str):
    key = (who, expr)
    fn = _HEAD_SHADER_CACHE.get(key)
    if fn is not None:
        return fn

    if who == "gemma":
        pal = GEMMA
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["hair_sh"]
        hr = hr_hi = hr_sh = None
        glasses = None
        eye_em = 0.26
        cool_lids = True
        mouth_def = pal["mouth"]
    elif who == "neon":
        pal = NEON
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["hair_dark"]
        hr = hr_hi = hr_sh = None
        glasses = None
        eye_em = 0.42
        cool_lids = True
        mouth_def = pal["mouth"]
    elif who == "mini":
        pal = MINI
        hl, hhi, hsh = pal["hair_black"], pal["hair_black_hi"], pal["hair_black"]
        hr, hr_hi, hr_sh = pal["hair_white"], pal["white"], pal["hair_white_sh"]
        glasses = None
        eye_em = 0.36
        cool_lids = True
        mouth_def = pal["mouth"]
    elif who == "inky":
        pal = INKY
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["ink"]
        hr = hr_hi = hr_sh = None
        glasses = None
        eye_em = 0.42
        cool_lids = False
        mouth_def = pal["mouth"]
    elif who == "chonk":
        pal = CHONK
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["hair_sh"]
        hr = hr_hi = hr_sh = None
        glasses = None
        eye_em = 0.35
        cool_lids = False
        mouth_def = pal["mouth"]
    elif who == "kimi":
        pal = KIMI
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["hair_sh"]
        hr = hr_hi = hr_sh = None
        glasses = None
        eye_em = 0.16
        cool_lids = False
        mouth_def = pal["mouth"]
    else:  # dipsy
        pal = DIPSY
        hl, hhi, hsh = pal["hair"], pal["hair_hi"], pal["hair"]
        hr = hr_hi = hr_sh = None
        glasses = pal["glasses"]
        eye_em = 0.14
        cool_lids = False
        mouth_def = pal["mouth"]

    skin, skin_sh, blush = pal["skin"], pal["skin_sh"], pal["blush"]
    eye_hi, eye_lo, eye_dark, white = pal["eye_hi"], pal["eye_lo"], pal["eye_dark"], pal["white"]
    mouth_deep = pal["mouth_deep"]
    split_hair = hr is not None
    ex_k = expr
    use_lids = cool_lids or ex_k in ("smug", "tease", "focused")

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = np.clip((-ly - F32(0.38)) * F32(1.5), F32(0.0), F32(0.45))
        out[:] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]

        bangs_y = F32(0.16) + F32(0.060) * np.cos(lx * F32(8.8)) - F32(0.05) * (lx * lx)
        side_lock_x = F32(0.67) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )

        if is_hair.any():
            hi = np.nonzero(is_hair)[0]
            lxh, lyh, lzh = lx[hi], ly[hi], lz[hi]
            ring = np.exp(-((lyh - F32(0.38)) * F32(4.5)) ** 2) * F32(0.55)
            low_sh = np.clip((-lyh - F32(0.04)) * F32(1.4), F32(0.0), F32(0.60))
            if split_hair:
                is_r = (lxh >= F32(0.0))[:, None]
                hb = np.where(is_r, hr, hl)
                h_hi = np.where(is_r, hr_hi, hhi)
                h_sh = np.where(is_r, hr_sh, hsh)
                hc = hb * (F32(1.0) - low_sh[:, None]) + h_sh * low_sh[:, None]
                hc = hc * (F32(1.0) - ring[:, None]) + h_hi * ring[:, None]
            else:
                hc = hl * (F32(1.0) - low_sh[:, None]) + hsh * low_sh[:, None]
                hc = hc * (F32(1.0) - ring[:, None]) + hhi * ring[:, None]
            out[hi] = hc

        face = (~is_hair) & (lz > F32(0.28))
        fi = np.flatnonzero(face)
        if len(fi) == 0:
            return out, em

        lxf, lyf = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]

        # Soft rosy blush (computed ONLY on front-face pixels!)
        b_l = ((lxf + F32(0.42)) * F32(6.2)) ** 2 + ((lyf + F32(0.24)) * F32(10.0)) ** 2
        b_r = ((lxf - F32(0.42)) * F32(6.2)) ** 2 + ((lyf + F32(0.24)) * F32(10.0)) ** 2
        bw = np.exp(-np.minimum(b_l, b_r) * F32(1.4)) * F32(0.54)
        fout = fout * (F32(1.0) - bw[:, None]) + blush * bw[:, None]

        # Crisp readable anime eyes
        for side_x in (-0.30, 0.30):
            ex = lxf - F32(side_x)
            ey = lyf + F32(0.05)
            if ex_k == "blink":
                arc = (np.abs(ex) < F32(0.16)) & (np.abs(ey - (F32(-0.04) + F32(1.7) * ex * ex)) < F32(0.040))
                fout[arc] = eye_dark
            elif ex_k in ("happy", "hype") or (ex_k == "wink" and side_x > 0.0):
                arc = (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.044))
                fout[arc] = eye_dark
            else:
                ew = F32(0.180)
                eh = F32(0.140) if use_lids else F32(0.170)
                lid_y = F32(0.058) if use_lids else F32(0.115)
                r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
                in_eye = (r2_e < F32(1.08)) & (ey < lid_y)
                if in_eye.any():
                    fout[in_eye] = white
                    ir2 = (ex / F32(0.122)) ** 2 + ((ey + F32(0.01)) / F32(0.130)) ** 2
                    iris = in_eye & (ir2 < F32(1.0))
                    if iris.any():
                        gt = np.clip((ey[iris] + F32(0.12)) * F32(1.0 / 0.22), F32(0.0), F32(1.0))[:, None]
                        ic = eye_hi * (F32(1.0) - gt * F32(0.68)) + eye_lo * (gt * F32(0.68))
                        pupil = iris & (((ex / F32(0.052)) ** 2 + ((ey + F32(0.005)) / F32(0.058)) ** 2) < F32(1.0))
                        fout[iris] = ic
                        fout[pupil] = eye_dark
                        if eye_em > 0.0:
                            fem[iris] = eye_hi * F32(eye_em)
                    spark = in_eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.02)) ** 2) < F32(0.046 ** 2))
                    fout[spark] = white
                    fem[spark] = white * F32(0.32)
                lash = (np.abs(ex) < F32(0.20)) & (ey >= lid_y - F32(0.025)) & (ey <= lid_y + F32(0.048))
                fout[lash] = eye_dark

            if glasses is not None:
                gr2 = ex * ex + ey * ey
                ring_g = (gr2 >= F32(0.185 * 0.185)) & (gr2 <= F32(0.235 * 0.235))
                fout[ring_g] = glasses

        if glasses is not None:
            bridge = (np.abs(lxf) <= F32(0.12)) & (np.abs(lyf + F32(0.04)) < F32(0.026))
            fout[bridge] = glasses

        # Expressive mouth (sing / hype / smile)
        mx = lxf
        my = lyf + F32(0.35)
        if ex_k in ("hype", "happy", "sing"):
            in_m = ((mx / F32(0.135)) ** 2 + (my / F32(0.095)) ** 2) < F32(1.0)
            if in_m.any():
                fout[in_m] = mouth_def
                fout[in_m & (my > F32(0.01))] = mouth_deep
        else:
            s_curve = F32(0.036) * (mx / F32(0.125)) ** 2 - F32(0.012)
            m_line = (np.abs(mx) < F32(0.13)) & (np.abs(my - s_curve) < F32(0.028))
            fout[m_line] = mouth_def
        out[fi] = fout
        em[fi] = fem
        return out, em

    _HEAD_SHADER_CACHE[key] = surface_fn
    return surface_fn


class BandMusicians3D:
    """Ultra-fast batched 3D musician renderer for all 7 LLM-tans!

    Packs ALL 7 visible musicians' rockstar legs, shoes, pleated skirts, qipao, pixel-mosaic
    shorts, sailor blouse/bow/suspenders, glowing lapels, articulated instrument-aligned arms,
    flowing hair cascades, beret, cat ears, twin buns, ribbons, and Chonk's wooden drumsticks
    into ONE single vectorized `rasterize_triangles` call + 7 crisp analytic head ellipsoids!
    """

    def __init__(self) -> None:
        self._p0: list[np.ndarray] = []
        self._p1: list[np.ndarray] = []
        self._r0: list[float] = []
        self._r1: list[float] = []
        self._c0: list[np.ndarray] = []
        self._c1: list[np.ndarray] = []
        self._tm: list[int] = []
        self._te: list[float] = []

        self._sc: list[np.ndarray] = []
        self._sr: list[tuple[float, float, float]] = []
        self._sR: list[np.ndarray] = []
        self._scol: list[np.ndarray] = []
        self._sm: list[int] = []
        self._se: list[float] = []

        self._sk_v: list[np.ndarray] = []
        self._sk_t: list[np.ndarray] = []
        self._sk_c: list[np.ndarray] = []
        self._sk_m: list[np.ndarray] = []
        self._sk_e: list[np.ndarray] = []

        self._heads: list[tuple] = []
        self._badges: list[tuple] = []

    def begin(self) -> None:
        self._p0.clear()
        self._p1.clear()
        self._r0.clear()
        self._r1.clear()
        self._c0.clear()
        self._c1.clear()
        self._tm.clear()
        self._te.clear()

        self._sc.clear()
        self._sr.clear()
        self._sR.clear()
        self._scol.clear()
        self._sm.clear()
        self._se.clear()

        self._sk_v.clear()
        self._sk_t.clear()
        self._sk_c.clear()
        self._sk_m.clear()
        self._sk_e.clear()

        self._heads.clear()
        self._badges.clear()

    def _tube(self, a: np.ndarray, b: np.ndarray, r0: float, r1: float, c0: np.ndarray, c1: np.ndarray | None = None, mat: int = MAT_CHAR, em: float = 0.0) -> None:
        self._p0.append(a)
        self._p1.append(b)
        self._r0.append(r0)
        self._r1.append(r1)
        self._c0.append(c0)
        self._c1.append(c0 if c1 is None else c1)
        self._tm.append(mat)
        self._te.append(em)

    def _sph(self, c: np.ndarray, rad, R: np.ndarray, col: np.ndarray, mat: int = MAT_CHAR, em: float = 0.0) -> None:
        self._sc.append(c)
        self._sr.append((rad, rad, rad) if isinstance(rad, (int, float)) else rad)
        self._sR.append(R)
        self._scol.append(col)
        self._sm.append(mat)
        self._se.append(em)

    def _skirt(self, p: np.ndarray, R: np.ndarray, sc: float, y_bot: float, y_top: float, r_bot: float, r_top: float, base_c, dark_c, stripe_c) -> None:
        sk_v, sk_t, sk_kind = _SKIRT_TMPL
        v = sk_v.copy()
        # Remap unit skirt: y in [0,1] -> [y_bot, y_top], radius linearly interpolates r_bot -> r_top
        y_u = v[:, 1]
        r_ratio = (F32(r_bot) * (F32(1.0) - y_u) + F32(r_top) * y_u) / (F32(1.0) - F32(0.50) * y_u)
        v[:, 0] *= r_ratio * F32(sc)
        v[:, 2] *= r_ratio * F32(sc)
        v[:, 1] = (F32(y_bot) + y_u * F32(y_top - y_bot)) * F32(sc)
        vw = (v @ R.T + p[None, :]).astype(F32)
        pal = np.stack((stripe_c, base_c, dark_c), axis=0)
        cols = pal[sk_kind]
        self._sk_v.append(vw)
        self._sk_t.append(sk_t)
        self._sk_c.append(cols)
        self._sk_m.append(np.full(len(sk_t), MAT_CHAR, U8))
        self._sk_e.append(np.zeros((len(sk_t), 3), F32))

    def _add_qipao(self, p: np.ndarray, R: np.ndarray, sc: float, y_off: float) -> None:
        """Dipsy's royal-blue qipao dress with golden brocade accents, collar & undulating white wave hem."""
        sk_v, sk_t, sk_kind = _SKIRT_TMPL
        v = sk_v.copy()
        y_u = v[:, 1]
        r_bot, r_top = 0.215, 0.145
        r_ratio = (F32(r_bot) * (F32(1.0) - y_u) + F32(r_top) * y_u) / (F32(1.0) - F32(0.50) * y_u)
        v[:, 0] *= r_ratio * F32(sc)
        v[:, 2] *= r_ratio * F32(sc)
        v[:, 1] = (F32(0.64 + y_off) + y_u * F32(0.58)) * F32(sc)
        vw = (v @ R.T + p[None, :]).astype(F32)
        pal = np.stack((DIPSY["white"], DIPSY["blue_hi"], DIPSY["blue"]), axis=0)
        cols = pal[sk_kind].copy()
        # Gold brocade sparkles on alternating mid-panels
        cols[26::6] = DIPSY["gold"]
        self._sk_v.append(vw)
        self._sk_t.append(sk_t)
        self._sk_c.append(cols)
        self._sk_m.append(np.full(len(sk_t), MAT_CHAR, U8))
        self._sk_e.append(np.zeros((len(sk_t), 3), F32))

    def _add_standing_legs(self, p: np.ndarray, R: np.ndarray, sc: float, leg_c, shoe_c, stance: float, bop: float, sway_x: float, sock_c=None, shoe_em: float = 0.0) -> None:
        """Expressive rockstar standing stance with dynamic knee bend & weight shift on the beat!"""
        dip = max(0.0, -bop) * 0.045
        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        r00, r01, r02 = float(R[0, 0]) * sc, float(R[0, 1]) * sc, float(R[0, 2]) * sc
        r10, r11, r12 = float(R[1, 0]) * sc, float(R[1, 1]) * sc, float(R[1, 2]) * sc
        r20, r21, r22 = float(R[2, 0]) * sc, float(R[2, 1]) * sc, float(R[2, 2]) * sc
        for sx in (-1.0, 1.0):
            hx = sx * (stance * 0.72) + sway_x * 0.35
            kx = sx * (stance * 0.94) + sway_x * 0.20
            fx = sx * (stance * 1.05)
            hy, ky, kz = 0.68 - dip, 0.36 - dip * 0.6, 0.055 + dip * 0.8
            hip = (px + r00 * hx + r01 * hy, py + r10 * hx + r11 * hy, pz + r20 * hx + r21 * hy)
            knee = (px + r00 * kx + r01 * ky + r02 * kz, py + r10 * kx + r11 * ky + r12 * kz, pz + r20 * kx + r21 * ky + r22 * kz)
            ank = (px + r00 * fx + r01 * 0.075 + r02 * 0.01, py + r10 * fx + r11 * 0.075 + r12 * 0.01, pz + r20 * fx + r21 * 0.075 + r22 * 0.01)
            self._tube(hip, knee, 0.058 * sc, 0.048 * sc, leg_c, leg_c)
            self._tube(knee, ank, 0.047 * sc, 0.039 * sc, leg_c if sock_c is None else sock_c, sock_c or leg_c)
            shoe_p = (px + r00 * fx + r01 * 0.045 + r02 * 0.065, py + r10 * fx + r11 * 0.045 + r12 * 0.065, pz + r20 * fx + r21 * 0.045 + r22 * 0.065)
            self._sph(shoe_p, (0.056 * sc, 0.042 * sc, 0.092 * sc), R, shoe_c, mat=MAT_GLOW if shoe_em > 0 else MAT_CHAR, em=shoe_em)

    def add_musician(
        self,
        who: str,
        pos: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float,
        expr: str,
        bop: float,
        head_bob: float,
        hair_sway: float,
        t: float,
        *,
        seated: bool = False,
        hype_now: bool = False,
        hit_l: bool = False,
        hit_r: bool = False,
        stick_tips: tuple[np.ndarray, np.ndarray] | None = None,
        hand_targets: tuple[np.ndarray, np.ndarray] | None = None,
        wave_r: bool = False,
        lead_env: float = 0.0,
        pad_env: float = 0.0,
    ) -> None:
        p = v3(pos)
        sc = float(scale)
        R = rot_euler(yaw, pitch, roll)
        dip = 0.0 if seated else (max(0.0, -bop) * 0.042)
        y_off = (-0.34 if seated else -dip)

        px, py, pz = float(p[0]), float(p[1]), float(p[2])
        r00, r01, r02 = float(R[0, 0]) * sc, float(R[0, 1]) * sc, float(R[0, 2]) * sc
        r10, r11, r12 = float(R[1, 0]) * sc, float(R[1, 1]) * sc, float(R[1, 2]) * sc
        r20, r21, r22 = float(R[2, 0]) * sc, float(R[2, 1]) * sc, float(R[2, 2]) * sc

        def xf(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (
                px + r00 * lx + r01 * ly + r02 * lz,
                py + r10 * lx + r11 * ly + r12 * lz,
                pz + r20 * lx + r21 * ly + r22 * lz,
            )

        if who == "gemma":
            head_y = 1.43 + y_off + head_bob
            self._add_standing_legs(p, R, sc, GEMMA["tights"], GEMMA["shoe"], stance=0.135, bop=bop, sway_x=0.035 * math.sin(t * 2.3))
            self._skirt(p, R, sc, 0.56 + y_off, 0.96 + y_off, 0.30, 0.145, GEMMA["beret"], GEMMA["navy_dark"], GEMMA["white"])
            self._tube(xf(0.0, 0.95 + y_off, 0.0), xf(0.0, 1.20 + y_off, 0.0), 0.136 * sc, 0.152 * sc, GEMMA["white"], GEMMA["collar_sh"])
            # Navy sailor collar + suspender straps + gold buttons + big navy chest bow!
            self._sph(xf(0.0, 1.19 + y_off, -0.015), (0.185 * sc, 0.055 * sc, 0.150 * sc), R, GEMMA["beret"])
            for sx in (-0.078, 0.078):
                self._tube(xf(sx, 0.95 + y_off, 0.120), xf(sx * 1.15, 1.19 + y_off, 0.106), 0.019 * sc, 0.018 * sc, GEMMA["navy_dark"])
                self._sph(xf(sx, 0.95 + y_off, 0.145), 0.025 * sc, R, GEMMA["gold"], mat=MAT_GLOW, em=0.28)
            self._sph(xf(0.0, 1.11 + y_off, 0.155), (0.115 * sc, 0.048 * sc, 0.038 * sc), R, GEMMA["beret"])
            self._tube(xf(0.0, 1.19 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.052 * sc, 0.048 * sc, GEMMA["skin_sh"])

            # Arms: left on keytar neck, right either playing keys or sweeping high in drop hype point!
            sh_l = xf(-0.18, 1.16 + y_off, 0.0)
            sh_r = xf(0.18, 1.16 + y_off, 0.0)
            fr = 0.04 * math.sin(t * 6.5)
            el_l = xf(-0.30, 0.99 + y_off, 0.14)
            hn_l = xf(-0.40 - fr, 0.98 + y_off, 0.25)
            if hype_now:
                wag = 0.05 * math.sin(t * 8.5)
                el_r = xf(0.39, 1.32 + y_off + wag * 0.4, 0.11)
                hn_r = xf(0.57, 1.54 + y_off + wag, 0.20)
                f_tip = xf(0.64, 1.63 + y_off + wag, 0.24)
                self._tube(hn_r, f_tip, 0.019 * sc, 0.012 * sc, GEMMA["skin"])
            else:
                st_m = 0.06 * math.sin(t * 13.0)
                el_r = xf(0.27, 0.99 + y_off, 0.14)
                hn_r = xf(0.12, 0.95 + y_off + st_m, 0.27)
            for sh_w, el_w, hn_w in ((sh_l, el_l, hn_l), (sh_r, el_r, hn_r)):
                self._tube(sh_w, el_w, 0.058 * sc, 0.062 * sc, GEMMA["white"], GEMMA["collar_sh"])
                self._tube(el_w, hn_w, 0.060 * sc, 0.044 * sc, GEMMA["white"], GEMMA["collar_sh"])
                self._sph(hn_w, 0.042 * sc, R, GEMMA["skin"])

            # Flowing wavy sky-cyan hair cascade
            for idx_s, (sx, zr, ly, fl) in enumerate(((-0.20, -0.08, 0.45, -0.14), (-0.09, -0.18, 0.48, -0.04), (0.09, -0.18, 0.48, 0.04), (0.20, -0.08, 0.45, 0.14))):
                sw = hair_sway + 0.045 * math.sin(t * 3.0 + idx_s * 0.9)
                self._tube(xf(sx, head_y + 0.06, zr), xf(sx * 1.18 + fl + sw * 0.45, head_y - ly, zr - 0.05),
                           0.095 * sc, 0.048 * sc, GEMMA["hair_hi"] if idx_s in (1, 2) else GEMMA["hair"], GEMMA["hair_sh"])

            # Deep navy beret (smooth 8-seg dome) + white inner headband + top nib + Google G badge!
            R_ber = R @ rot_euler(0.0, -0.24, 0.14)
            self._sph(xf(0.01, head_y + 0.175, -0.025), (0.285 * sc, 0.072 * sc, 0.265 * sc), R_ber, GEMMA["white"])
            bv_u, bt_u = _BERET_TMPL
            bc_w = np.asarray(xf(0.015, head_y + 0.210, -0.055), F32)
            b_local = bv_u * np.array([0.342 * sc, 0.140 * sc, 0.320 * sc], F32)[None, :]
            self._sk_v.append((b_local @ R_ber.T + bc_w[None, :]).astype(F32))
            self._sk_t.append(bt_u)
            self._sk_c.append(np.broadcast_to(GEMMA["beret"].reshape(1, 3), (len(bt_u), 3)).copy())
            self._sk_m.append(np.full(len(bt_u), MAT_CHAR, U8))
            self._sk_e.append(np.zeros((len(bt_u), 3), F32))
            self._sph(xf(0.03, head_y + 0.330, -0.105), 0.034 * sc, R, GEMMA["navy_dark"])
            self._heads.append(("gemma", xf(0.0, head_y, 0.0), (0.258 * sc, 0.244 * sc, 0.242 * sc), R, expr, GEMMA["hair_hi"]))
            self._badges.append((xf(-0.235, head_y + 0.148, 0.178), (0.088 * sc, 0.088 * sc, 0.032 * sc), R @ rot_euler(-0.28, -0.08, 0.10)))

        elif who == "mini":
            head_y = 1.44 + y_off + head_bob
            self._add_standing_legs(p, R, sc, MINI["skin"], MINI["jacket"], stance=0.145, bop=bop, sway_x=-0.03 * math.sin(t * 2.6))
            self._skirt(p, R, sc, 0.60 + y_off, 0.96 + y_off, 0.26, 0.138, MINI["jacket_hi"], MINI["jacket"], MINI["teal"])
            self._tube(xf(0.0, 0.95 + y_off, 0.0), xf(0.0, 1.21 + y_off, 0.0), 0.136 * sc, 0.155 * sc, MINI["jacket"], MINI["jacket_hi"])
            for sx in (-0.095, 0.095):
                self._tube(xf(sx, 0.96 + y_off, 0.128), xf(sx * 0.90, 1.19 + y_off, 0.124), 0.024 * sc, 0.022 * sc, MINI["teal"], MINI["white"], mat=MAT_GLOW, em=0.30)
            self._tube(xf(0.0, 1.20 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.050 * sc, 0.048 * sc, MINI["skin_sh"])

            # Guitar-aligned fretting & dynamic strumming arms!
            fr = 0.05 * math.sin(t * 7.2)
            st_m = (0.065 + 0.035 * lead_env) * math.sin(t * 15.0)
            for sh_w, el_w, hn_w in (
                (xf(-0.18, 1.18 + y_off, 0.0), xf(-0.31, 1.00 + y_off, 0.15), xf(-0.42 - fr, 1.03 + y_off, 0.24)),
                (xf(0.18, 1.18 + y_off, 0.0), xf(0.28, 1.00 + y_off, 0.14), xf(0.10, 0.93 + y_off + st_m, 0.26)),
            ):
                self._tube(sh_w, el_w, 0.056 * sc, 0.054 * sc, MINI["jacket"], MINI["white"])
                self._tube(el_w, hn_w, 0.052 * sc, 0.042 * sc, MINI["jacket_hi"], MINI["jacket"])
                self._sph(hn_w, 0.040 * sc, R, MINI["skin"])

            # Iconic split black/white short bob
            for idx_s, (sx, zr, ly, c1, c2) in enumerate((
                (-0.21, -0.04, 0.27, MINI["hair_black"], MINI["hair_black_hi"]),
                (-0.09, -0.18, 0.29, MINI["hair_black"], MINI["hair_black_hi"]),
                (0.09, -0.18, 0.29, MINI["hair_white"], MINI["hair_white_sh"]),
                (0.21, -0.04, 0.27, MINI["hair_white"], MINI["hair_white_sh"]),
            )):
                sw = hair_sway * 0.4 + 0.02 * math.sin(t * 3.4 + idx_s)
                self._tube(xf(sx, head_y + 0.06, zr), xf(sx * 0.96 + sw, head_y - ly, zr - 0.01), 0.088 * sc, 0.056 * sc, c1, c2)
            self._heads.append(("mini", xf(0.0, head_y, 0.0), (0.254 * sc, 0.242 * sc, 0.240 * sc), R, expr, MINI["teal"]))

        elif who == "kimi":
            head_y = 1.47 + y_off + head_bob
            self._add_standing_legs(p, R, sc, KIMI["skin"], KIMI["black"], stance=0.145, bop=bop, sway_x=0.03 * math.sin(t * 2.2 + 1.2))
            self._skirt(p, R, sc, 0.61 + y_off, 0.97 + y_off, 0.26, 0.138, KIMI["charcoal"], KIMI["black"], KIMI["white"])
            # Flowing monochrome side sash ribbon
            sw_s = hair_sway * 0.35 + 0.06 * math.sin(t * 3.4)
            self._tube(xf(0.16, 0.90 + y_off, 0.06), xf(0.34 + sw_s, 0.42 + y_off, -0.02), 0.050 * sc, 0.028 * sc, KIMI["white"], KIMI["black"])
            self._tube(xf(0.0, 0.96 + y_off, 0.0), xf(0.0, 1.22 + y_off, 0.0), 0.134 * sc, 0.150 * sc, KIMI["black"], KIMI["charcoal"])
            self._sph(xf(0.08, 1.12 + y_off, 0.148), 0.034 * sc, R, KIMI["white"], mat=MAT_GLOW, em=0.25)
            self._tube(xf(0.0, 1.21 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.050 * sc, 0.048 * sc, KIMI["skin_sh"])

            # Bass-aligned left fretting + right plucking groove arms
            fr = 0.06 * math.sin(t * 5.0 + 0.8)
            plk = 0.055 * math.sin(t * 11.0)
            for sh_w, el_w, hn_w in (
                (xf(-0.175, 1.19 + y_off, 0.0), xf(-0.32, 1.02 + y_off, 0.15), xf(-0.46 - fr, 1.04 + y_off, 0.24)),
                (xf(0.175, 1.19 + y_off, 0.0), xf(0.27, 1.01 + y_off, 0.14), xf(0.10, 0.93 + y_off + plk, 0.26)),
            ):
                self._tube(sh_w, el_w, 0.045 * sc, 0.040 * sc, KIMI["skin"])
                self._tube(el_w, hn_w, 0.040 * sc, 0.035 * sc, KIMI["skin"], KIMI["skin_sh"])
                self._sph(hn_w, 0.038 * sc, R, KIMI["skin"])

            # Long sweeping platinum silver hair cascade
            for idx_s, (sx, zr, ly, swx) in enumerate(((-0.20, -0.09, 0.68, -0.14), (-0.08, -0.18, 0.74, -0.02), (0.08, -0.18, 0.76, 0.10), (0.20, -0.09, 0.68, 0.20))):
                sw = hair_sway + 0.06 * math.sin(t * 2.9 + idx_s * 0.75)
                self._tube(xf(sx, head_y + 0.05, zr), xf(sx * 1.12 + swx + sw * 0.55, head_y - ly, zr - 0.06),
                           0.095 * sc, 0.044 * sc, KIMI["hair_hi"] if idx_s in (1, 2) else KIMI["hair"], KIMI["hair_sh"])
            self._heads.append(("kimi", xf(0.0, head_y, 0.0), (0.252 * sc, 0.244 * sc, 0.242 * sc), R, expr, KIMI["white"]))

        elif who == "neon":
            head_y = 1.47 + y_off + head_bob
            self._add_standing_legs(p, R, sc, NEON["jacket"], NEON["cyan"], stance=0.115, bop=bop, sway_x=0.025 * math.sin(t * 2.4), shoe_em=0.35)
            self._skirt(p, R, sc, 0.61 + y_off, 0.98 + y_off, 0.255, 0.135, NEON["jacket_hi"], NEON["skirt"], NEON["cyan"])
            self._tube(xf(0.0, 0.97 + y_off, 0.0), xf(0.0, 1.23 + y_off, 0.0), 0.132 * sc, 0.152 * sc, NEON["jacket"], NEON["jacket_hi"])
            # Glowing electric cyan & hot-magenta jacket lapels!
            self._tube(xf(-0.115, 1.23 + y_off, 0.098), xf(-0.025, 1.02 + y_off, 0.150), 0.025 * sc, 0.022 * sc, NEON["cyan"], mat=MAT_GLOW, em=0.55)
            self._tube(xf(0.115, 1.23 + y_off, 0.098), xf(0.025, 1.02 + y_off, 0.150), 0.025 * sc, 0.022 * sc, NEON["pink"], mat=MAT_GLOW, em=0.55)
            self._tube(xf(0.0, 1.22 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.050 * sc, 0.048 * sc, NEON["skin_sh"])

            # Dual-tier synth playing arms (right hand raises in hype wave or works upper magenta tier!)
            tap_l = 0.04 * math.sin(t * 11.0)
            tap_r = 0.04 * math.cos(t * 9.5)
            drift_l = 0.07 * math.sin(t * 3.1)
            sh_l = xf(-0.175, 1.20 + y_off, 0.0)
            el_l = xf(-0.25, 1.02 + y_off, 0.16)
            hn_l = xf(-0.20 + drift_l, 0.95 + y_off + tap_l, 0.36)
            sh_r = xf(0.175, 1.20 + y_off, 0.0)
            if wave_r:
                sw_w = 0.11 * math.sin(t * 7.5)
                el_r = xf(0.34, 1.30 + y_off, 0.12)
                hn_r = xf(0.40 + sw_w, 1.52 + y_off, 0.21)
            else:
                el_r = xf(0.26, 1.08 + y_off, 0.16)
                hn_r = xf(0.20 - drift_l * 0.8, 1.12 + y_off + tap_r, 0.36)
            for sh_w, el_w, hn_w, cuff in ((sh_l, el_l, hn_l, NEON["cyan"]), (sh_r, el_r, hn_r, NEON["pink"])):
                self._tube(sh_w, el_w, 0.050 * sc, 0.045 * sc, NEON["jacket_hi"])
                self._tube(el_w, hn_w, 0.044 * sc, 0.039 * sc, NEON["jacket"], cuff)
                self._sph(hn_w, 0.040 * sc, R, NEON["skin"])

            # Layered indigo hair + luminous cyan/magenta streaming ribbons!
            for idx_s, (sx, zr, ly, fl) in enumerate(((-0.19, -0.09, 0.62, -0.10), (0.0, -0.19, 0.70, 0.0), (0.19, -0.09, 0.62, 0.10))):
                sw = hair_sway + 0.045 * math.sin(t * 2.8 + idx_s * 0.8)
                self._tube(xf(sx, head_y + 0.04, zr), xf(sx * 1.14 + fl + sw * 0.50, head_y - ly, zr - 0.05),
                           0.096 * sc, 0.044 * sc, NEON["hair_hi"] if idx_s == 1 else NEON["hair"], NEON["hair_dark"])
            for sx, rcol, rhi in ((-1.0, NEON["cyan"], NEON["cyan_hi"]), (1.0, NEON["pink"], NEON["pink_hi"])):
                sw = hair_sway + 0.065 * math.sin(t * 3.5 + sx * 1.2)
                self._tube(xf(sx * 0.25, head_y + 0.05, -0.04), xf(sx * 0.33 + sw * 0.48, head_y - 0.60, -0.12),
                           0.045 * sc, 0.024 * sc, rhi, rcol, mat=MAT_GLOW, em=0.52)
            self._sph(xf(0.20, head_y + 0.13, 0.16), 0.042 * sc, R, NEON["cyan_hi"], mat=MAT_GLOW, em=0.55)
            self._heads.append(("neon", xf(0.0, head_y, 0.0), (0.252 * sc, 0.244 * sc, 0.242 * sc), R, expr, NEON["cyan"]))

        elif who == "chonk":
            head_y = 1.44 + y_off + head_bob
            # Seated athletic drumming legs
            for sx in (-1.0, 1.0):
                self._tube(xf(sx * 0.11, 0.68 + y_off, 0.02), xf(sx * 0.16, 0.63 + y_off, 0.30), 0.064 * sc, 0.058 * sc, CHONK["skin"])
            # Energetic orange/gold/crimson pixel-mosaic shorts & crop top!
            self._tube(xf(0.0, 0.64 + y_off, 0.0), xf(0.0, 0.90 + y_off, 0.0), 0.20 * sc, 0.148 * sc, CHONK["crimson"], CHONK["orange"])
            self._tube(xf(0.0, 0.89 + y_off, 0.0), xf(0.0, 1.01 + y_off, 0.0), 0.126 * sc, 0.132 * sc, CHONK["skin"])
            self._tube(xf(0.0, 1.00 + y_off, 0.0), xf(0.0, 1.19 + y_off, 0.0), 0.144 * sc, 0.158 * sc, CHONK["orange"], CHONK["gold"])
            self._tube(xf(0.0, 1.18 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.052 * sc, 0.048 * sc, CHONK["skin_sh"])
            # Red collar & gleaming golden bell!
            self._sph(xf(0.0, 1.24 + y_off, 0.01), (0.075 * sc, 0.030 * sc, 0.072 * sc), R, CHONK["red"])
            self._sph(xf(0.0, 1.205 + y_off, 0.098), 0.040 * sc, R, CHONK["gold"], mat=MAT_GLOW, em=0.45)

            # Expressive drumming arms + real 3D wooden drumsticks hitting the kit!
            hand_l = xf(-0.24, (0.72 if hit_l else 1.02) + y_off + 0.34, 0.34)
            hand_r = xf(0.24, (0.72 if hit_r else 1.02) + y_off + 0.34, 0.34)
            el_l = xf(-0.29, (0.98 if hit_l else 1.18) + y_off, 0.18)
            el_r = xf(0.29, (0.98 if hit_r else 1.18) + y_off, 0.18)
            for sh_w, el_w, hn_w, wb_c in (
                (xf(-0.185, 1.16 + y_off, 0.0), el_l, hand_l, CHONK["red"]),
                (xf(0.185, 1.16 + y_off, 0.0), el_r, hand_r, CHONK["skin_sh"]),
            ):
                self._tube(sh_w, el_w, 0.048 * sc, 0.044 * sc, CHONK["skin"])
                self._tube(el_w, hn_w, 0.044 * sc, 0.038 * sc, CHONK["skin"], wb_c)
                self._sph(hn_w, 0.042 * sc, R, CHONK["skin"])
            if stick_tips is not None:
                stick_c = hex_rgb("#f6e4ba")
                tip_c = hex_rgb("#fff6dd")
                self._tube(hand_l, stick_tips[0], 0.016 * sc, 0.010 * sc, stick_c, tip_c, mat=MAT_WOOD)
                self._tube(hand_r, stick_tips[1], 0.016 * sc, 0.010 * sc, stick_c, tip_c, mat=MAT_WOOD)

            # Iconic pointed orange cat ears + spiky ginger hair tufts!
            for sx in (-1.0, 1.0):
                self._tube(xf(sx * 0.145, head_y + 0.18, 0.01), xf(sx * 0.26, head_y + 0.44, 0.03), 0.084 * sc, 0.016 * sc, CHONK["hair"], CHONK["hair_sh"])
                self._tube(xf(sx * 0.155, head_y + 0.20, 0.065), xf(sx * 0.235, head_y + 0.36, 0.072), 0.042 * sc, 0.010 * sc, CHONK["ear_inner"])
                self._tube(xf(sx * 0.20, head_y + 0.02, -0.06), xf(sx * 0.33 + hair_sway * 0.2, head_y - 0.16, -0.10), 0.074 * sc, 0.028 * sc, CHONK["hair"], CHONK["hair_hi"])
            self._heads.append(("chonk", xf(0.0, head_y, 0.0), (0.254 * sc, 0.242 * sc, 0.240 * sc), R, expr, CHONK["hair_hi"]))

        elif who == "dipsy":
            head_y = 1.46 + y_off + head_bob
            # Cleanly seated legs tucked neatly beneath the grand piano keybed (zero bench clipping!)
            for sx in (-1.0, 1.0):
                hip = xf(sx * 0.095, 0.64 + y_off, 0.02)
                knee = xf(sx * 0.105, 0.61 + y_off, 0.26)
                foot = xf(sx * 0.105, 0.10, 0.29)
                self._tube(hip, knee, 0.056 * sc, 0.048 * sc, DIPSY["skin"])
                self._tube(knee, foot, 0.046 * sc, 0.036 * sc, DIPSY["skin"], DIPSY["blue_dark"])
            self._add_qipao(p, R, sc, y_off)
            self._tube(xf(0.0, 1.22 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.050 * sc, 0.048 * sc, DIPSY["skin_sh"])
            # Royal-blue/gold waist tassel
            sw_t = hair_sway * 0.25 + 0.04 * math.sin(t * 3.0)
            self._tube(xf(-0.18, 0.86 + y_off, 0.05), xf(-0.25 + sw_t, 0.50 + y_off, 0.02), 0.032 * sc, 0.022 * sc, DIPSY["gold"], DIPSY["blue_hi"])

            # Hands gliding expressively across the actual piano keyboard!
            glide = 0.08 * math.sin(t * 2.6)
            tap_l = 0.032 * math.sin(t * 10.5)
            tap_r = 0.032 * math.cos(t * 11.8)
            for sh_w, el_w, hn_w in (
                (xf(-0.175, 1.18 + y_off, 0.0), xf(-0.24, 0.99 + y_off, 0.16), xf(-0.21 + glide, 0.98 + y_off + tap_l, 0.40)),
                (xf(0.175, 1.18 + y_off, 0.0), xf(0.24, 0.99 + y_off, 0.16), xf(0.21 + glide * 0.8, 0.98 + y_off + tap_r, 0.40)),
            ):
                self._tube(sh_w, el_w, 0.044 * sc, 0.040 * sc, DIPSY["skin"])
                self._tube(el_w, hn_w, 0.040 * sc, 0.035 * sc, DIPSY["skin"], DIPSY["skin_sh"])
                self._sph(hn_w, 0.038 * sc, R, DIPSY["skin"])

            # Iconic twin Chinese buns + royal-blue/white hair flowers + swaying gold/blue tassels!
            for sx in (-1.0, 1.0):
                self._sph(xf(sx * 0.24, head_y + 0.22, -0.02), (0.128 * sc, 0.128 * sc, 0.118 * sc), R, DIPSY["hair"])
                self._sph(xf(sx * 0.23, head_y + 0.16, 0.095), (0.070 * sc, 0.064 * sc, 0.045 * sc), R, DIPSY["blue_hi"], mat=MAT_GLOW, em=0.30)
                sw_b = hair_sway * 0.3 + 0.038 * math.sin(t * 3.8 + sx)
                self._tube(xf(sx * 0.29, head_y + 0.10, 0.02), xf(sx * 0.32 + sw_b, head_y - 0.14, 0.00), 0.025 * sc, 0.032 * sc, DIPSY["gold"], DIPSY["blue_hi"], mat=MAT_GLOW, em=0.25)
            self._heads.append(("dipsy", xf(0.0, head_y, 0.0), (0.252 * sc, 0.242 * sc, 0.240 * sc), R, expr, DIPSY["blue_hi"]))

        else:  # inky
            head_y = 1.45 + y_off + head_bob
            # Glossy dripping black-ink legs merging seamlessly into her ink puddle + falling droplets!
            for sx in (-1.0, 1.0):
                self._tube(xf(sx * 0.095, 0.65 + y_off, 0.0), xf(sx * 0.042, 0.32 + y_off * 0.5, 0.01), 0.074 * sc, 0.046 * sc, INKY["ink"], INKY["ink_hi"])
                self._tube(xf(sx * 0.042, 0.32 + y_off * 0.5, 0.01), xf(sx * 0.024, 0.02, 0.0), 0.045 * sc, 0.028 * sc, INKY["ink"])
            for di in range(3):
                ang = -0.8 + di * 0.8
                dx = 0.21 * math.sin(ang) * (1.0 if di % 2 == 0 else -1.0)
                dz = 0.14 * math.cos(ang)
                ph = (t * 0.85 + di * 0.33) % 1.0
                drop_y = max(0.05, 0.58 - ph * 0.52)
                self._tube(xf(dx, 0.60 + y_off, dz), xf(dx * 0.88, max(0.32, 0.54 - 0.16 * ph), dz * 0.9), 0.022 * sc, 0.014 * sc, INKY["ink"])
                self._sph(xf(dx * 0.82, drop_y, dz * 0.85), (0.024 * sc, 0.034 * sc, 0.024 * sc), R, INKY["ink_hi"])

            self._skirt(p, R, sc, 0.58 + y_off, 0.96 + y_off, 0.28, 0.138, INKY["charcoal"], INKY["skirt"], INKY["violet"])
            self._tube(xf(0.0, 0.96 + y_off, 0.0), xf(0.0, 1.22 + y_off, 0.0), 0.136 * sc, 0.152 * sc, INKY["top"], INKY["top_sh"])
            self._tube(xf(0.0, 1.07 + y_off, 0.148), xf(0.0, 1.24 + y_off, 0.114), 0.019 * sc, 0.018 * sc, INKY["violet"], mat=MAT_GLOW, em=0.45)
            self._tube(xf(0.0, 1.21 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.050 * sc, 0.048 * sc, INKY["skin_sh"])

            # Expressive violin-playing arms: left neck vibrato + right sweeping bow arm!
            vib = 0.02 * math.sin(t * 16.0)
            bow_sw = 0.16 * math.sin(t * (3.5 + 2.4 * lead_env))
            for sh_w, el_w, hn_w in (
                (xf(-0.175, 1.18 + y_off, 0.0), xf(-0.24, 1.06 + y_off, 0.22), xf(-0.22 + vib, 1.18 + y_off, 0.36)),
                (xf(0.175, 1.18 + y_off, 0.0), xf(0.32 + bow_sw * 0.45, 1.10 + y_off, 0.16), xf(0.20 + bow_sw * 0.75, 1.12 + y_off + 0.04 * math.cos(t * 4.5), 0.32)),
            ):
                self._tube(sh_w, el_w, 0.052 * sc, 0.044 * sc, INKY["top"], INKY["skin"])
                self._tube(el_w, hn_w, 0.042 * sc, 0.036 * sc, INKY["skin"], INKY["skin_sh"])
                self._sph(hn_w, 0.038 * sc, R, INKY["skin"])

            # Glossy jet-black shoulder-length hair curtain
            for idx_s, (sx, zr, ly) in enumerate(((-0.20, -0.08, 0.44), (-0.09, -0.18, 0.48), (0.09, -0.18, 0.48), (0.20, -0.08, 0.44))):
                sw = hair_sway * 0.6 + 0.03 * math.sin(t * 2.8 + idx_s)
                self._tube(xf(sx, head_y + 0.05, zr), xf(sx * 1.06 + sw, head_y - ly, zr - 0.02), 0.082 * sc, 0.042 * sc, INKY["hair"], INKY["hair_hi"])
            self._heads.append(("inky", xf(0.0, head_y, 0.0), (0.252 * sc, 0.242 * sc, 0.240 * sc), R, expr, INKY["violet"]))

    def flush(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, char_light_dir: np.ndarray) -> None:
        """Rasterize ALL 7 musicians' bodies/limbs/skirts/hair in ONE batched draw + 7 crisp head ellipsoids!"""
        v_parts, t_parts, c_parts, m_parts, e_parts = [], [], [], [], []
        vc = 0

        # 1. Vectorized batch build for ALL tapered tubes (limbs, sleeves, torsos, hair, ribbons, sticks!)
        if self._p0:
            t_ca, t_sa, tube_tris = _TUBE_TMPL
            M = len(self._p0)
            p0 = np.asarray(self._p0, F32)
            p1 = np.asarray(self._p1, F32)
            r0 = np.asarray(self._r0, F32)[:, None]
            r1 = np.asarray(self._r1, F32)[:, None]
            c0 = np.asarray(self._c0, F32)
            c1 = np.asarray(self._c1, F32)
            mats = np.asarray(self._tm, U8)
            ems = np.asarray(self._te, F32)

            ax = p1 - p0
            ln = np.maximum(np.sqrt(np.sum(ax * ax, axis=-1, keepdims=True)), F32(1e-5))
            ax = ax / ln
            use_x = np.abs(ax[:, 1:2]) > F32(0.92)
            ref = np.where(use_x, np.array([[1.0, 0.0, 0.0]], F32), np.array([[0.0, 1.0, 0.0]], F32))
            u = np.cross(ax, ref)
            un = np.maximum(np.sqrt(np.sum(u * u, axis=-1, keepdims=True)), F32(1e-5))
            u = u / un
            w = np.cross(ax, u)

            # Ring offsets (M, 6, 3)
            ring = u[:, None, :] * t_ca[None, :, None] + w[:, None, :] * t_sa[None, :, None]
            v_bot = p0[:, None, :] + ring * r0[:, :, None]
            v_top = p1[:, None, :] + ring * r1[:, :, None]
            verts_t = np.concatenate((v_bot, v_top), axis=1).reshape(M * 12, 3)

            offs = (np.arange(M, dtype=I32) * I32(12) + I32(vc))[:, None, None]
            tris_t = (tube_tris[None, :, :] + offs).reshape(M * 12, 3)
            cmid = (c0 + c1) * F32(0.5)
            # Even tris lean toward c0, odd tris lean toward c1 -> smooth gradient along limbs & hair!
            cols_pair = np.stack((c0 * F32(0.65) + c1 * F32(0.35), c0 * F32(0.35) + c1 * F32(0.65)), axis=1)
            cols_t = np.tile(cols_pair, (1, 6, 1)).reshape(M * 12, 3)
            mats_t = np.repeat(mats, 12)
            ems_t = np.repeat(cmid * ems[:, None], 12, axis=0)

            v_parts.append(verts_t)
            t_parts.append(tris_t)
            c_parts.append(cols_t)
            m_parts.append(mats_t)
            e_parts.append(ems_t)
            vc += M * 12

        # 2. Vectorized batch build for ALL ellipsoids (shoes, hands, beret, buns, hair flowers, collar bell!)
        if self._sc:
            sph_v, sph_t = _SPH_TMPL
            K = len(self._sc)
            sc = np.asarray(self._sc, F32)
            sr = np.asarray(self._sr, F32)
            sR = np.asarray(self._sR, F32)
            scol = np.asarray(self._scol, F32)
            sm = np.asarray(self._sm, U8)
            se = np.asarray(self._se, F32)

            local = sph_v[None, :, :] * sr[:, None, :]
            # Rotate (K, 14, 3) by sR (K, 3, 3): world = local @ R^T + sc
            verts_s = np.einsum("kvi,kji->kvj", local, sR) + sc[:, None, :]
            verts_s = verts_s.reshape(K * 14, 3).astype(F32)
            offs = (np.arange(K, dtype=I32) * I32(14) + I32(vc))[:, None, None]
            tris_s = (sph_t[None, :, :] + offs).reshape(K * 24, 3)
            cols_s = np.repeat(scol, 24, axis=0)
            mats_s = np.repeat(sm, 24)
            ems_s = np.repeat(scol * se[:, None], 24, axis=0)

            v_parts.append(verts_s)
            t_parts.append(tris_s)
            c_parts.append(cols_s)
            m_parts.append(mats_s)
            e_parts.append(ems_s)
            vc += K * 14

        # 3. Append pleated skirts & qipao
        for sv, st_i, sc_i, sm_i, se_i in zip(self._sk_v, self._sk_t, self._sk_c, self._sk_m, self._sk_e):
            v_parts.append(sv)
            t_parts.append(st_i + I32(vc))
            c_parts.append(sc_i)
            m_parts.append(sm_i)
            e_parts.append(se_i)
            vc += len(sv)

        if v_parts:
            rasterize_triangles(
                fb, cam,
                np.concatenate(v_parts, axis=0),
                np.concatenate(t_parts, axis=0),
                np.concatenate(c_parts, axis=0),
                mat_ids=np.concatenate(m_parts, axis=0),
                light_dir=char_light_dir,
                light_col=(0.98, 0.95, 0.92),
                amb_sky=(0.30, 0.33, 0.42),
                amb_gnd=(0.15, 0.13, 0.17),
                emissive=np.concatenate(e_parts, axis=0),
                spec_strength=0.16,
            )

        # 4. Crisp analytic anime heads (only 7 calls, 0 point lights -> ~1.1ms total!)
        for who, h_cen, h_rad, R, expr, rim_c in self._heads:
            draw_ellipsoid_3d(
                fb, cam, h_cen, h_rad, (1.0, 0.95, 0.92), rot=R,
                mat_id=MAT_CHAR, light_dir=char_light_dir,
                amb_sky=(0.30, 0.33, 0.42), amb_gnd=(0.16, 0.14, 0.18),
                spec=0.08, surface_fn=_get_head_shader(who, expr),
                rim_color=rim_c, rim_strength=0.14,
            )
        for b_cen, b_rad, R_b in self._badges:
            draw_ellipsoid_3d(
                fb, cam, b_cen, b_rad, GEMMA["white"], rot=R_b,
                mat_id=MAT_GLOW, light_dir=char_light_dir,
                spec=0.30, surface_fn=_get_g_badge_shader(),
            )


# -----------------------------------------------------------------------------
# Dynamic Drum Kit (1 Batched Mesh Call for Kick+Snare+Toms + 1 for Cymbals!)
# -----------------------------------------------------------------------------
class BandDrumKit3D:
    """Ultra-fast batched 3D drum kit with crisp non-blown-out fiery cat-paw kick emblem."""

    def __init__(self) -> None:
        self.origin = KIT_ORIGIN.copy()
        self.R_kit = rot_y(KIT_YAW)
        self.loc = {
            "kick": np.array([0.00, 0.34, 0.06], F32),
            "snare": np.array([-0.38, 0.66, -0.22], F32),
            "tom_hi": np.array([-0.18, 0.80, -0.02], F32),
            "tom_mid": np.array([0.18, 0.78, 0.00], F32),
            "tom_floor": np.array([0.52, 0.48, -0.20], F32),
            "hihat": np.array([-0.72, 0.90, -0.18], F32),
            "crash": np.array([-0.68, 1.28, 0.08], F32),
            "ride": np.array([0.68, 1.16, 0.02], F32),
        }
        self._R_snare = rot_x(-0.10)
        self._R_toms = (rot_euler(0.14, -0.24, -0.08), rot_euler(-0.14, -0.22, 0.08), rot_x(-0.05))

        self._meshes: dict[str, dict] = {}
        for key, look in LOOKS.items():
            sh, hd, ch_c, cy, cy_hi = look["drum_shell"], look["drum_head"], look["chrome"], look["cymbal"], look["cymbal_hi"]
            # Kick drum + crisp fiery orange/crimson cat-paw crest (never blows out to flat white!)
            kmp = MeshPack()
            vk, tk, ck, mk = build_cylinder_mesh(0.33, 0.40, n_seg=10, axis="z", shell_col=sh, top_col=hd, bot_col=hd * F32(0.8), rim_col=ch_c)
            kmp.add_mesh(vk, tk, ck, mk)
            # Outer crimson ring + warm orange paw pad + 3 little toe beans (clean Z separation!)
            kmp.add_cylinder(0.0, 0.01, 0.214, 0.165, 0.014, n_seg=8, axis="z", shell_col=hex_rgb("#c42e18"), top_col=hex_rgb("#d63a1c"), mat=MAT_TERRAIN, emissive=0.08)
            kmp.add_cylinder(0.0, -0.02, 0.232, 0.078, 0.014, n_seg=8, axis="z", shell_col=hex_rgb("#ff982c"), top_col=hex_rgb("#ffb43a"), mat=MAT_GLOW, emissive=0.22)
            for tx_p, ty_p in ((-0.082, 0.072), (0.0, 0.098), (0.082, 0.072)):
                kmp.add_cylinder(tx_p, ty_p, 0.232, 0.032, 0.014, n_seg=6, axis="z", shell_col=hex_rgb("#ffd24c"), top_col=hex_rgb("#ffd24c"), mat=MAT_GLOW, emissive=0.24)

            self._meshes[key] = {
                "kick": kmp.build(),
                "snare": build_cylinder_mesh(0.185, 0.135, n_seg=10, axis="y", shell_col=ch_c, top_col=hd * F32(1.02), rim_col=ch_c, shell_mat=MAT_METAL),
                "tom_hi": build_cylinder_mesh(0.145, 0.16, n_seg=8, axis="y", shell_col=sh * F32(1.08), top_col=hd, rim_col=ch_c),
                "tom_mid": build_cylinder_mesh(0.155, 0.175, n_seg=8, axis="y", shell_col=sh, top_col=hd, rim_col=ch_c),
                "tom_floor": build_cylinder_mesh(0.20, 0.34, n_seg=8, axis="y", shell_col=sh * F32(0.95), top_col=hd, rim_col=ch_c),
                "hihat": build_cymbal_mesh(0.195, n_seg=10, bow_col=cy, bell_col=cy_hi),
                "crash": build_cymbal_mesh(0.285, n_seg=10, bow_col=cy * F32(1.06), bell_col=cy_hi),
                "ride": build_cymbal_mesh(0.305, n_seg=10, bow_col=cy * F32(0.98), bell_col=cy_hi),
            }

        self.crash_wobble = 0.0
        self.crash_vel = 0.0
        self.ride_wobble = 0.0
        self.ride_vel = 0.0
        self.crash_flash = 0.0
        self.snare_flash = 0.0
        self.tom_flash = 0.0

    def to_world(self, local_pt) -> np.ndarray:
        return (self.origin + self.R_kit @ v3(local_pt)).astype(F32)

    def strike(self, crash: float = 0.0, ride: float = 0.0, snare: float = 0.0, tom: float = 0.0) -> None:
        if crash > 0.0:
            self.crash_vel += 5.2 * crash
            self.crash_flash = max(self.crash_flash, min(1.0, crash))
        if ride > 0.0:
            self.ride_vel += 3.8 * ride
        if snare > 0.0:
            self.snare_flash = max(self.snare_flash, min(1.0, snare))
        if tom > 0.0:
            self.tom_flash = max(self.tom_flash, min(1.0, tom))

    def step(self, dt: float) -> None:
        dt_c = min(0.05, max(0.0, float(dt)))
        self.crash_vel += (-48.0 * self.crash_wobble - 4.4 * self.crash_vel) * dt_c
        self.crash_wobble = max(-0.38, min(0.38, self.crash_wobble + self.crash_vel * dt_c))
        self.ride_vel += (-44.0 * self.ride_wobble - 4.8 * self.ride_vel) * dt_c
        self.ride_wobble = max(-0.30, min(0.30, self.ride_wobble + self.ride_vel * dt_c))
        dec = math.exp(-dt_c * 9.5)
        self.crash_flash *= math.exp(-dt_c * 6.5)
        self.snare_flash *= dec
        self.tom_flash *= dec

    def pack_into(
        self,
        bp: MeshPack,
        cp: MeshPack,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        kick_env: float,
        snare_env: float,
        hat_env: float,
        break_env: float,
        t: float,
    ) -> None:
        """Pack drum shells into opaque batch `bp` and cymbals into double-sided batch `cp` (merges with handhelds!)."""
        sx_c, _, _, ok = cam.project(self.origin + np.array([0.0, 0.75, 0.0], F32))
        if not bool(ok) or float(sx_c) < -fb.W * 0.40 or float(sx_c) > fb.W * 1.40:
            return

        m = self._meshes[look_key]
        R_k = self.R_kit
        orig = self.origin

        def _xf(verts, lp, R_loc=None, s_xyz=None):
            v = verts * np.asarray(s_xyz, F32)[None, :] if s_xyz is not None else verts
            if R_loc is not None:
                v = v @ R_loc.T
            return ((v + lp[None, :]) @ R_k.T + orig[None, :]).astype(F32)

        vk, tk, ck, mk, ek = m["kick"]
        kf, ks = 1.0 + 0.08 * kick_env, 1.0 - 0.025 * kick_env
        bp.add_mesh(_xf(vk, self.loc["kick"], s_xyz=(kf, kf, ks)), tk, ck, mk, emissive=ek * F32(1.0 + 0.35 * kick_env))

        vs, ts, cs, ms = m["snare"]
        sn_p = self.loc["snare"] + np.array([0.0, -0.020 * snare_env + 0.010 * snare_env * math.sin(t * 70.0), 0.0], F32)
        bp.add_mesh(_xf(vs, sn_p, R_loc=self._R_snare), ts, cs, ms, emissive=F32(0.18 * max(self.snare_flash, snare_env * 0.55)))

        for (tname, trot) in zip(("tom_hi", "tom_mid", "tom_floor"), self._R_toms):
            vt, tt, ct, mt = m[tname]
            tp = self.loc[tname] + np.array([0.0, -0.018 * self.tom_flash, 0.0], F32)
            bp.add_mesh(_xf(vt, tp, R_loc=trot), tt, ct, mt, emissive=F32(0.16 * self.tom_flash))

        vh, th_i, ch_c, mh = m["hihat"]
        cp.add_mesh(_xf(vh, self.loc["hihat"] + np.array([0.0, 0.012 + 0.036 * hat_env, 0.0], F32)), th_i, ch_c, mh, emissive=F32(0.10 + 0.25 * hat_env))
        vc, tc_i, cc, mc = m["crash"]
        cp.add_mesh(_xf(vc, self.loc["crash"], R_loc=rot_euler(0.0, -0.14 + self.crash_wobble, 0.14 + 0.45 * self.crash_wobble)), tc_i, cc, mc, emissive=F32(0.10 + 0.42 * self.crash_flash))
        vr, tr_i, cr_c, mr = m["ride"]
        cp.add_mesh(_xf(vr, self.loc["ride"], R_loc=rot_euler(0.0, -0.14 + self.ride_wobble, -0.14 - 0.40 * self.ride_wobble)), tr_i, cr_c, mr, emissive=F32(0.08 + 0.22 * break_env))

        if self.crash_flash > 0.20 or snare_env > 0.54:
            st = fb.get_stamper()
            if self.crash_flash > 0.20:
                cx_s, cy_s, cd_s, cok = cam.project(self.to_world(self.loc["crash"]))
                if bool(cok):
                    st.soft_splat(fb, cx_s, cy_s, cd_s - F32(0.05), cam.pixel_radius(0.19, cd_s),
                                  look["cymbal_hi"] * F32(self.crash_flash * 0.70), additive=True, mat_id=MAT_GLOW)
            if snare_env > 0.54:
                sx_s, sy_s, sd_s, sok = cam.project(self.to_world(self.loc["snare"] + np.array([0.0, 0.08, 0.0], F32)))
                if bool(sok):
                    st.soft_splat(fb, sx_s, sy_s, sd_s - F32(0.05), cam.pixel_radius(0.14, sd_s),
                                  np.array([1.10, 0.90, 0.56], F32) * F32(snare_env * 0.52), additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Fast Vectorized Pixel Line / Note Stamp Helpers (Zero Python Segment Loops!)
# -----------------------------------------------------------------------------
def _stamp_polyline_fast(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pts3d: np.ndarray,
    color: np.ndarray,
    samples_per_seg: int = 4,
    additive: bool = True,
) -> None:
    """Ultra-fast vectorized 3D polyline stamp directly onto fb (replaces slow draw_line_3d loops!)."""
    sx, sy, sd, ok = cam.project(pts3d)
    if not ok.all():
        return
    u = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False, dtype=F32)[None, :]
    x0, x1 = sx[:-1, None], sx[1:, None]
    y0, y1 = sy[:-1, None], sy[1:, None]
    z0, z1 = sd[:-1, None], sd[1:, None]
    px = np.rint(x0 + (x1 - x0) * u).astype(I32).ravel()
    py = np.rint(y0 + (y1 - y0) * u).astype(I32).ravel()
    pz = (z0 + (z1 - z0) * u).ravel()
    H, W = fb.H, fb.W
    m = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    if not m.any():
        return
    px, py, pz = px[m], py[m], pz[m]
    front = pz < fb.zbuf[py, px] + F32(0.18)
    if not front.any():
        return
    px, py = px[front], py[front]
    if additive:
        fb.rgb[py, px] += color
    else:
        fb.rgb[py, px] = color
    fb.matbuf[py, px] = U8(MAT_GLOW)


# -----------------------------------------------------------------------------
# Dynamic FX for Grand Piano (Rippling Keys) & Synth (Holographic Wave + Pads)
# -----------------------------------------------------------------------------
class PianoAndSynthFX3D:
    """Lightweight audio-reactive rippling piano keys, synth wave & pulsing pads."""

    def __init__(self) -> None:
        R_p = rot_y(PIANO_YAW)
        kpts = []
        for k in range(12):
            kx = -0.48 + (k / 11.0) * 0.96
            kpts.append(PIANO_ORIGIN + R_p @ np.array([kx, 0.766, -0.37], F32))
        self._key_pts = np.asarray(kpts, F32)

        R_s = rot_y(SYNTH_YAW)
        self._R_pan = R_s @ rot_y(-0.36)
        self._pan_c = SYNTH_ORIGIN + R_s @ np.array([0.66, 1.18, -0.045], F32)
        self._wf_xs = np.linspace(-0.19, 0.19, 12, dtype=F32)
        self._wf_zeros = np.zeros(12, F32)
        lpts = []
        for k in range(5):
            lpts.append(SYNTH_ORIGIN + R_s @ np.array([-0.40 + k * 0.20, 0.835, 0.10], F32))
        for k in range(5):
            lpts.append(SYNTH_ORIGIN + R_s @ np.array([-0.34 + k * 0.17, 1.075, -0.02], F32))
        self._pad_pts = np.asarray(lpts, F32)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        chord_root_midi: int,
        waveform: np.ndarray,
        lead_env: float,
        pad_env: float,
        fx_env: float,
        t: float,
    ) -> None:
        st = fb.get_stamper()
        # 1. Piano illuminated rippling chord keys (golden harp strings are baked cleanly into piano mesh!)
        sx_p, _, _, ok_p = cam.project(PIANO_ORIGIN + np.array([0.0, 0.85, 0.0], F32))
        if bool(ok_p) and -fb.W * 0.40 <= float(sx_p) <= fb.W * 1.40:
            root = int(chord_root_midi) % 12
            chord_tones = (root, (root + 3) % 12, (root + 7) % 12, (root + 10) % 12)
            sweep = int((t * 6.5) % 12)
            kx, ky, kd, kok = cam.project(self._key_pts)
            sel_k = [i for i in range(12) if bool(kok[i]) and (i in chord_tones or (i == sweep and lead_env > 0.18))]
            if sel_k:
                gain = F32(0.42 + 0.48 * max(lead_env, pad_env))
                cols = np.array(
                    [([0.40, 0.78, 1.25] if i in chord_tones else [1.18, 0.90, 0.42]) for i in sel_k],
                    F32,
                ) * gain
                ia = np.array(sel_k, I32)
                st.soft_splat(fb, kx[ia], ky[ia], kd[ia] - F32(0.03), cam.pixel_radius(F32(0.075), kd[ia]), cols, additive=True, mat_id=MAT_GLOW)

        # 2. Neon-chan's holographic synth waveform & pulsing cyan/magenta pads (zero draw_line_3d!)
        sx_s, _, _, ok_s = cam.project(SYNTH_ORIGIN + np.array([0.0, 0.95, 0.0], F32))
        if bool(ok_s) and -fb.W * 0.40 <= float(sx_s) <= fb.W * 1.40:
            wf = np.asarray(waveform, F32)
            n_w = 12
            if wf.size >= n_w:
                ys = wf[np.linspace(0, wf.size - 1, n_w).astype(I32)] * F32(0.10 * (0.65 + 0.85 * pad_env + 0.55 * fx_env))
            else:
                ys = np.sin(self._wf_xs * F32(18.0) + F32(t * 9.0)) * F32(0.08)
            w_pts = self._pan_c[None, :] + (np.stack((self._wf_xs, ys, self._wf_zeros), axis=-1) @ self._R_pan.T)
            _stamp_polyline_fast(fb, cam, w_pts, hex_rgb("#48f8ff") * F32(0.90 + 0.45 * pad_env), samples_per_seg=4, additive=True)

            px, py, pd, pok = cam.project(self._pad_pts)
            a_lo, a_hi = int((t * 5.2) % 5), int((t * 3.8 + 2.0) % 5)
            sel_p = [i for i in range(10) if bool(pok[i]) and (i == a_lo or i - 5 == a_hi or pad_env > 0.48)]
            if sel_p:
                gain = F32(0.42 + 0.52 * max(pad_env, fx_env))
                cols = np.array([([1.15, 0.40, 1.08] if i >= 5 else [0.30, 1.05, 1.25]) for i in sel_p], F32) * gain
                ia = np.array(sel_p, I32)
                st.soft_splat(fb, px[ia], py[ia], pd[ia] - F32(0.03), cam.pixel_radius(F32(0.075), pd[ia]), cols, additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Batched Handheld Instruments + Bow + Ink Ripples (1 Single Triangle Batch!)
# -----------------------------------------------------------------------------
class HandheldInstruments3D:
    """Packs Guitar (Mini), Keytar (Gemma), Bass (Kimi), Violin + Bow + Ink Ripples into ONE single draw call!"""

    def __init__(self) -> None:
        self._guitar = self._build_electric_guitar()
        self._bass = self._build_electric_bass()
        self._keytar = self._build_keytar()
        self._violin = self._build_electric_violin()
        # Precompute unit ring ribbon template (14 quads = 28 tris) for Inky's glowing ink ripples!
        n_r = 14
        ang = np.linspace(0.0, math.tau, n_r, endpoint=False, dtype=F32)
        self._ring_ca = np.cos(ang)
        self._ring_sa = np.sin(ang)
        rt = []
        for i in range(n_r):
            j = (i + 1) % n_r
            rt.append([i, n_r + i, n_r + j])
            rt.append([i, n_r + j, j])
        self._ring_tris = np.asarray(rt, I32)

    def _build_electric_guitar(self):
        """Mini-chan's sleek Black/White/Teal electric lead guitar (crisp contrast, zero bloom washout!)."""
        mp = MeshPack()
        blk = hex_rgb("#111520")
        wht = hex_rgb("#d8e4f0")
        teal = hex_rgb("#1ee8dc")
        ebony = hex_rgb("#191b26")
        chrome = hex_rgb("#c4d0de")

        mp.add_box(0.05, -0.02, 0.0, 0.19, 0.135, 0.026, blk, mat=MAT_METAL)
        mp.add_box(-0.07, 0.07, 0.004, 0.10, 0.068, 0.022, wht, roll=0.20, mat=MAT_METAL, emissive=0.05)
        mp.add_box(0.08, -0.08, 0.004, 0.13, 0.058, 0.024, wht, roll=-0.10, mat=MAT_METAL, emissive=0.05)
        mp.add_box(0.02, 0.00, 0.032, 0.026, 0.082, 0.010, teal, mat=MAT_GLOW, emissive=0.68)
        mp.add_box(0.10, -0.01, 0.032, 0.025, 0.078, 0.010, teal, mat=MAT_GLOW, emissive=0.65)
        mp.add_box(0.17, -0.01, 0.031, 0.022, 0.070, 0.012, chrome, mat=MAT_METAL)
        mp.add_box(-0.36, 0.01, 0.002, 0.25, 0.028, 0.016, ebony, mat=MAT_WOOD)
        mp.add_beam(np.array([0.14, 0.00, 0.036], F32), np.array([-0.60, 0.02, 0.020], F32), 0.007, hex_rgb("#8ef8f0"), mat=MAT_GLOW, emissive=0.45)
        mp.add_box(-0.65, 0.028, 0.004, 0.082, 0.038, 0.014, blk, roll=0.16, mat=MAT_METAL)
        mp.add_box(-0.69, 0.045, 0.012, 0.042, 0.015, 0.012, teal, roll=0.16, mat=MAT_GLOW, emissive=0.72)
        return mp.build()

    def _build_electric_bass(self):
        """Kimi-chan's sleek monochrome jet-black & crisp silver-piped electric bass guitar."""
        mp = MeshPack()
        blk = hex_rgb("#11131b")
        wht = hex_rgb("#d6e0f0")
        silver = hex_rgb("#b8c6dc")
        ebony = hex_rgb("#1a1c26")

        mp.add_box(0.05, -0.02, 0.0, 0.21, 0.145, 0.028, blk, mat=MAT_METAL)
        mp.add_box(0.03, 0.00, 0.028, 0.15, 0.095, 0.010, wht, mat=MAT_TERRAIN, emissive=0.06)
        mp.add_box(0.05, 0.132, 0.004, 0.17, 0.014, 0.030, wht, mat=MAT_GLOW, emissive=0.18)
        mp.add_box(0.05, -0.170, 0.004, 0.17, 0.014, 0.030, wht, mat=MAT_GLOW, emissive=0.18)
        mp.add_box(0.02, 0.00, 0.042, 0.030, 0.086, 0.010, silver, mat=MAT_GLOW, emissive=0.35)
        mp.add_box(0.15, -0.01, 0.040, 0.026, 0.076, 0.012, silver, mat=MAT_METAL)
        mp.add_box(-0.42, 0.01, 0.002, 0.30, 0.030, 0.017, ebony, mat=MAT_WOOD)
        mp.add_beam(np.array([0.14, 0.00, 0.038], F32), np.array([-0.72, 0.02, 0.020], F32), 0.008, hex_rgb("#dce6fa"), mat=MAT_GLOW, emissive=0.38)
        mp.add_box(-0.77, 0.022, 0.004, 0.092, 0.044, 0.015, blk, roll=0.14, mat=MAT_METAL)
        mp.add_box(-0.77, 0.062, 0.010, 0.072, 0.014, 0.014, silver, roll=0.14, mat=MAT_METAL, emissive=0.10)
        return mp.build()

    def _build_keytar(self):
        """Gemma-chan's sleek navy-and-pearl concert keytar with vivid cyan/pink LED rails (zero white blowout!)."""
        mp = MeshPack()
        navy = hex_rgb("#1c2642")
        pearl = hex_rgb("#cdddf0")
        cyan = hex_rgb("#24d4ff")
        pink = hex_rgb("#ff48bc")

        mp.add_box(0.03, 0.00, 0.0, 0.25, 0.115, 0.028, navy, mat=MAT_METAL)
        mp.add_box(0.03, 0.035, 0.026, 0.23, 0.048, 0.012, pearl, mat=MAT_METAL, emissive=0.04)
        # Vivid glowing sky-cyan upper LED rail & hot-pink lower LED rail!
        mp.add_box(0.03, 0.118, 0.010, 0.25, 0.020, 0.026, cyan, mat=MAT_GLOW, emissive=0.72)
        mp.add_box(0.03, -0.115, 0.010, 0.24, 0.018, 0.024, pink, mat=MAT_GLOW, emissive=0.72)
        # Crisp illuminated keybed contrasting nicely against navy chassis!
        mp.add_box(0.05, -0.042, 0.034, 0.21, 0.042, 0.010, hex_rgb("#dff6ff"), mat=MAT_TERRAIN, emissive=0.16)
        # Ribbon controller grip neck
        mp.add_box(-0.34, 0.025, 0.0, 0.16, 0.038, 0.022, navy, roll=0.06, mat=MAT_METAL)
        mp.add_box(-0.34, 0.025, 0.022, 0.14, 0.016, 0.010, cyan, roll=0.06, mat=MAT_GLOW, emissive=0.74)
        return mp.build()

    def _build_electric_violin(self):
        """Inky's luminous amethyst-violet sculptural electric violin."""
        mp = MeshPack()
        ebony = hex_rgb("#13111c")
        violet = hex_rgb("#b068ff")
        violet_hi = hex_rgb("#e2c4ff")
        silver = hex_rgb("#dce2f4")

        mp.add_box(0.04, 0.00, 0.0, 0.15, 0.088, 0.020, ebony, mat=MAT_METAL)
        mp.add_box(0.04, 0.092, 0.006, 0.145, 0.016, 0.022, violet, mat=MAT_GLOW, emissive=0.76)
        mp.add_box(0.04, -0.092, 0.006, 0.145, 0.016, 0.022, violet, mat=MAT_GLOW, emissive=0.76)
        mp.add_box(0.13, 0.00, 0.022, 0.044, 0.026, 0.012, violet_hi, mat=MAT_GLOW, emissive=0.55)
        mp.add_box(0.03, 0.00, 0.026, 0.012, 0.050, 0.016, silver, mat=MAT_METAL)
        mp.add_box(-0.22, 0.00, 0.006, 0.18, 0.020, 0.014, ebony, mat=MAT_WOOD)
        mp.add_box(-0.42, 0.01, 0.006, 0.040, 0.026, 0.015, violet, mat=MAT_GLOW, emissive=0.72)
        return mp.build()

    def pack_into(
        self,
        bp: MeshPack,
        cp: MeshPack,
        fb: FrameBuffer3D,
        cam: Camera3D,
        items: list[tuple],
        inky_info: tuple | None,
        pad_env: float,
        lead_env: float,
        t: float,
    ) -> None:
        """Pack ALL visible handheld instruments + bow into opaque batch `bp`, and ink ripple rings into `cp`!"""
        for kind, anchor, yaw, tilt_roll, pitch, sc, glow_boost in items:
            mesh = self._guitar if kind == "guitar" else (self._bass if kind == "bass" else self._keytar)
            v, tr, c, m, e = mesh
            R = rot_euler(yaw, pitch, tilt_roll)
            vw = ((v * F32(sc)) @ R.T + anchor[None, :]).astype(F32)
            bp.add_mesh(vw, tr, c, m, emissive=e * F32(0.80 + 0.55 * glow_boost))

        if inky_info is not None:
            inky_pos, inky_yaw, sc_in = inky_info
            R_i = rot_y(inky_yaw)
            sway = 0.07 * math.sin(t * 2.8)
            v_anchor = inky_pos + F32(sc_in) * (R_i @ np.array([-0.22, 1.13 + 0.025 * math.sin(t * 4.0), 0.25], F32))
            R_v = R_i @ rot_euler(-0.48, -0.14 + sway, 0.22)
            vv, vt, vc, vm, ve = self._violin
            vw = ((vv * F32(sc_in * 0.96)) @ R_v.T + v_anchor[None, :]).astype(F32)
            bp.add_mesh(vw, vt, vc, vm, emissive=ve * F32(0.85 + 0.55 * max(pad_env, lead_env)))

            bow_slide = 0.22 * math.sin(t * (3.5 + 2.4 * lead_env))
            bridge_w = v_anchor + R_v @ (np.array([0.02, 0.0, 0.042], F32) * F32(sc_in))
            bow_dir = R_v @ normalize3((0.76, 0.50, 0.42))
            bp.add_beam(
                bridge_w + bow_dir * F32(-0.24 + bow_slide),
                bridge_w + bow_dir * F32(+0.32 + bow_slide),
                0.012,
                _BOW_COL * F32(0.95 + 0.30 * pad_env),
                mat=MAT_GLOW,
                emissive=0.72,
            )

            ca, sa = self._ring_ca, self._ring_sa
            y_r = INK_POOL_POS[1] + F32(0.016)
            for k in range(2):
                ph = (t * 0.62 + k * 0.5) % 1.0
                r_in = 0.20 + ph * 0.35
                r_out = r_in + 0.045
                fade = (1.0 - ph) * (0.65 + 0.50 * max(pad_env, lead_env))
                rcol = _RIPPLE_COL * F32(fade)
                v_in = np.stack((INK_POOL_POS[0] + ca * F32(r_in), np.full_like(ca, y_r), INK_POOL_POS[2] + sa * F32(r_in * 0.92)), axis=-1)
                v_out = np.stack((INK_POOL_POS[0] + ca * F32(r_out), np.full_like(ca, y_r), INK_POOL_POS[2] + sa * F32(r_out * 0.92)), axis=-1)
                rv = np.concatenate((v_in, v_out), axis=0).astype(F32)
                n_rt = len(self._ring_tris)
                cp.add_mesh(rv, self._ring_tris, np.broadcast_to(rcol.reshape(1, 3), (n_rt, 3)).copy(), np.full(n_rt, MAT_GLOW, U8), emissive=F32(0.85))

            if pad_env > 0.24 or lead_env > 0.24:
                bx, by, bd, bok = cam.project(bridge_w)
                if bool(bok):
                    fb.get_stamper().soft_splat(
                        fb, bx, by, bd - F32(0.03), cam.pixel_radius(0.09, bd),
                        _VIOLIN_SPARK * F32(0.50 + 0.42 * max(pad_env, lead_env)),
                        additive=True, mat_id=MAT_GLOW,
                    )


# -----------------------------------------------------------------------------
# Deferred Stage Lighting Pass, Spotlights, Vectorized Music Notes & Crowd Pit
# -----------------------------------------------------------------------------
def apply_concert_char_lighting(
    fb: FrameBuffer3D,
    look: dict,
    kick_env: float,
    energy: float,
    is_drop: bool,
) -> None:
    """Single ultra-fast (<0.15ms) deferred venue color wash on character pixels (replaces per-capsule point lights!)."""
    cm = fb.matbuf == U8(MAT_CHAR)
    if not cm.any():
        return
    tint = look["char_tint"]
    boost = F32(1.0 + 0.08 * kick_env + (0.06 if is_drop else 0.0))
    fb.rgb[cm] *= (tint * boost)


def draw_stage_spotlights(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    energy: float,
    kick_env: float,
    is_drop: bool,
    mode: str = "blocks",
) -> None:
    """Lush volumetric multi-color overhead spotlights sweeping gently over the live band!"""
    style = look["style"]
    sw1 = 0.56 * math.sin(t * 0.72)
    sw2 = 0.50 * math.cos(t * 0.64 + 1.1)
    boost = (1.16 if is_drop else 0.94) * (0.88 + 0.24 * energy + 0.14 * kick_env)
    base_i = (0.155 if mode == "blocks" else 0.090) * boost

    if style == "rooftop":
        beams = (
            ((-4.7, 3.95, 0.4), (-2.7 + sw1 * 0.5, 0.45, -0.5), 0.14, 1.45, look["spot_a"], base_i * 0.80),
            ((0.0, 4.20, -1.6), (0.1 + sw2 * 0.4, 0.35, 0.8), 0.16, 1.65, look["spot_d"], base_i * 0.84),
            ((4.7, 3.95, 0.4), (2.8 - sw1 * 0.5, 0.45, -0.4), 0.14, 1.45, look["spot_b"], base_i * 0.80),
        )
    elif style == "jazz":
        beams = (
            ((-3.4, 4.25, -2.0), (-3.1 + sw1 * 0.32, 0.55, -0.5), 0.15, 1.45, look["spot_a"], base_i * 0.98),
            ((-0.8, 4.25, -2.1), (-0.7 + sw2 * 0.30, 0.85, -1.3), 0.17, 1.55, look["spot_d"], base_i * 0.92),
            ((0.3, 4.35, 0.6), (0.15 + sw1 * 0.25, 0.35, 1.05), 0.15, 1.42, look["spot_b"], base_i * 0.88),
            ((3.3, 4.25, -2.0), (3.1 - sw2 * 0.32, 0.55, -0.4), 0.15, 1.45, look["spot_c"], base_i * 0.95),
        )
    else:
        beams = (
            ((-4.0, 4.40, -2.2), (-2.4 + sw1 * 1.15, 0.35, 0.4), 0.16, 1.75, look["spot_a"], base_i * 1.12),
            ((-1.2, 4.40, -2.3), (-0.4 + sw2 * 0.95, 0.55, -0.8), 0.18, 1.65, look["spot_c"], base_i * 1.04),
            ((1.4, 4.40, -2.3), (0.9 - sw1 * 0.95, 0.55, -0.4), 0.18, 1.65, look["spot_b"], base_i * 1.08),
            ((4.0, 4.40, -2.2), (2.7 - sw2 * 1.15, 0.35, 0.2), 0.16, 1.75, look["spot_d"], base_i * 1.04),
        )

    for o, tgt, r0, r1, col, inten in beams:
        draw_volumetric_beam_3d(
            fb, cam, o, tgt, r_start=r0, r_end=r1,
            color=col, intensity=inten, mat_id=MAT_GLOW, depth_fade=True,
        )


# Precomputed crisp pixel-art stencils for compact far eighth-note, single (♪), and beamed double-note (♫)!
_NOTE_FAR = np.array(
    [
        (-1, 0), (0, 0),
        (0, -1), (0, -2), (0, -3),
        (1, -3), (2, -2),
    ],
    dtype=I32,
)
_NOTE_SINGLE = np.array(
    [
        (-1, 0), (0, 0), (-1, 1), (0, 1),     # note head
        (1, 0), (1, -1), (1, -2), (1, -3), (1, -4),  # stem
        (2, -4), (2, -3), (3, -2),            # curved flag
    ],
    dtype=I32,
)
_NOTE_DOUBLE = np.array(
    [
        (-2, 1), (-1, 1), (-2, 0), (-1, 0),   # left head
        (2, 0), (3, 0), (2, -1), (3, -1),     # right head
        (0, 0), (0, -1), (0, -2), (0, -3),    # left stem
        (4, -1), (4, -2), (4, -3), (4, -4),   # right stem
        (0, -3), (1, -3), (2, -3), (3, -4), (4, -4),  # angled beam
    ],
    dtype=I32,
)


def draw_floating_music_notes(
    fb: FrameBuffer3D,
    cam: Camera3D,
    note_pos: np.ndarray,
    note_col: np.ndarray,
    note_alpha: np.ndarray,
) -> None:
    """Ultra-fast depth-adaptive vectorized 3D glowing eighth-note (♪) & beamed double-note (♫) stamper!"""
    active = note_alpha > F32(0.06)
    if not active.any():
        return
    idx = np.flatnonzero(active)
    pts = note_pos[idx]
    cols = note_col[idx] * note_alpha[idx, None]

    sx, sy, sd, ok = cam.project(pts)
    if not ok.any():
        return
    vi = np.flatnonzero(ok)
    ix = np.rint(sx[vi]).astype(I32)
    iy = np.rint(sy[vi]).astype(I32)
    zd = sd[vi]
    cv = cols[vi]
    orig_i = idx[vi]
    H, W = fb.H, fb.W
    rgb_f = fb.rgb
    zbuf = fb.zbuf
    mbuf = fb.matbuf

    is_far = zd > F32(5.7)
    for mask, stencil in (
        (is_far, _NOTE_FAR),
        ((~is_far) & ((orig_i & 1) == 0), _NOTE_SINGLE),
        ((~is_far) & ((orig_i & 1) == 1), _NOTE_DOUBLE),
    ):
        if not mask.any():
            continue
        si = np.flatnonzero(mask)
        px = ix[si, None] + stencil[None, :, 0]
        py = iy[si, None] + stencil[None, :, 1]
        inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not inb.any():
            continue
        ni, oi = np.nonzero(inb)
        pxv, pyv = px[ni, oi], py[ni, oi]
        front = zd[si[ni]] < zbuf[pyv, pxv] + F32(0.25)
        if not front.any():
            continue
        pxv, pyv, n_f = pxv[front], pyv[front], si[ni[front]]
        rgb_f[pyv, pxv] += cv[n_f] * F32(0.90)
        mbuf[pyv, pxv] = U8(MAT_GLOW)


def draw_foreground_concert_pit(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    beat_phase: float,
    energy: float,
    is_drop: bool,
) -> None:
    """Atmospheric venue foreground pit (glowstick crowd in Arena, candlelit bistro tables in Jazz, lanterns on Rooftop)."""
    style = look["style"]
    st = fb.get_stamper()

    if style == "arena":
        # Silhouetted cheering crowd bobbing cleanly in foreground pit + waving neon glowsticks!
        xs = np.linspace(-2.9, 2.9, 17, dtype=F32)
        ph = np.arange(17, dtype=F32) * F32(0.73)
        bop_c = np.abs(np.sin(F32(beat_phase * math.pi) + ph * F32(0.25))) * F32(0.08 + (0.07 if is_drop else 0.0))
        heads = np.stack((xs, F32(0.24) + bop_c, F32(3.85) + F32(0.24) * np.sin(ph)), axis=-1).astype(F32)
        hx, hy, hd, hok = cam.project(heads)
        if hok.any():
            hi = np.flatnonzero(hok)
            low = hy[hi] > F32(fb.H * 0.78)
            if low.any():
                li = hi[low]
                r_px = np.clip(cam.pixel_radius(F32(0.16), hd[li]), F32(2.0), F32(4.8))
                st.stamp_discs(fb, hx[li], hy[li], hd[li], r_px, np.array([0.04, 0.045, 0.09], F32), mat_id=MAT_CHAR, dome=0.25)
                g_sw = F32(0.14) * np.sin(F32(t * (7.5 if is_drop else 4.2)) + ph[li])
                g_pts = heads[li].copy()
                g_pts[:, 0] += g_sw
                g_pts[:, 1] += F32(0.30) + F32(0.05) * np.cos(F32(t * 7.5) + ph[li])
                gx, gy, gd, gok = cam.project(g_pts)
                if gok.any():
                    gi = np.flatnonzero(gok)
                    gpal = np.stack((look["spot_a"], look["spot_b"], look["spot_c"], hex_rgb("#3cf2a6")), axis=0)
                    gcols = gpal[li[gi] & 3] * F32(0.65 + 0.25 * energy)
                    st.soft_splat(fb, gx[gi], gy[gi], gd[gi] - F32(0.05), np.full(len(gi), F32(1.4), F32), gcols, additive=True, mat_id=MAT_GLOW)

    elif style == "jazz":
        # Flickering amber candle flames on the two foreground jazz bistro tables!
        c_pts = np.array([[-2.35, 0.62, 3.85], [2.35, 0.62, 3.85]], F32)
        cx_p, cy_p, cd_p, cok = cam.project(c_pts)
        if cok.any():
            ci = np.flatnonzero(cok)
            fl = F32(0.86 + 0.14 * math.sin(t * 11.0))
            st.soft_splat(fb, cx_p[ci], cy_p[ci], cd_p[ci] - F32(0.04), np.clip(cam.pixel_radius(F32(0.15), cd_p[ci]), F32(1.6), F32(3.6)),
                          np.array([1.25, 0.78, 0.28], F32) * fl, additive=True, mat_id=MAT_GLOW)

    else:  # rooftop
        # Warm glowing terrace paper lanterns framing the bottom corners of the rooftop deck
        l_pts = np.array([[-2.25, 0.42, 3.70], [2.25, 0.42, 3.70]], F32)
        lx_p, ly_p, ld_p, lok = cam.project(l_pts)
        if lok.any():
            li = np.flatnonzero(lok)
            fl = F32(0.86 + 0.12 * math.sin(t * 3.2))
            st.soft_splat(fb, lx_p[li], ly_p[li], ld_p[li] - F32(0.04), np.clip(cam.pixel_radius(F32(0.20), ld_p[li]), F32(1.8), F32(4.0)),
                          np.array([1.18, 0.76, 0.36], F32) * fl, additive=True, mat_id=MAT_GLOW)
