# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D studio room, batched acoustic drum kit, props, and cinema actors for WhiplashScene.

Provides:
  - Three moody studio lighting looks ("conservatory", "carnegie_stage", "midnight_practice").
  - Fast vectorized analytic studio room renderer (hardwood plank reflections, drum rug,
    acoustic wood slats / pleated velvet curtains / live beat-synced LED BPM studio wall).
  - Single-batch static studio hardware mesh (`_STATIC_STUDIO_MESHES`) baking the overhead
    truss & spotlight can, ALL drum chrome stands/tripods/throne, music stand, and side stool
    into ONE `rasterize_triangles` call (replacing 46 per-frame capsule calls!).
  - Ultra-fast batched dynamic drum kit & interactive Whiplash props (flexing kick with
    Shaffer starburst crest, vibrating snare, toms, wobbling cymbals, brushed-steel folding
    chair, walnut-and-brass ticking metronome, fluttering score pages & loose tumbling pages).
  - Ultra-fast batched 3D actor rig (`WhiplashActors3D`) for smug conductor Gemma-chan (with
    actual walking leg stride, bent-knee sass, exact chair/metronome hand alignment, and crisp
    analytic smug anime face + Google `G` badge) and stick-body Claude (11-ray terracotta
    starburst, 2-bone IK drumming sticks hitting real drumheads, and non-blown-out comic face!).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ._characters import CLAUDE, GEMMA
from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_GLOW,
    MAT_METAL,
    MAT_ROAD,
    MAT_SKY,
    MAT_TERRAIN,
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
# Variant visual looks & lighting palettes
# -----------------------------------------------------------------------------
LOOKS = {
    "conservatory": {
        "name": "Shaffer Studio · Gold",
        "wall_base": hex_rgb("#1c110a"),
        "wall_slat": hex_rgb("#4c2b15"),
        "wall_groove": hex_rgb("#090503"),
        "wall_trim": hex_rgb("#a87d3a"),
        "floor_a": hex_rgb("#1e120a"),
        "floor_b": hex_rgb("#140b06"),
        "ceiling": hex_rgb("#070504"),
        "rug_col": hex_rgb("#2e1214"),
        "rug_trim": hex_rgb("#a87b3c"),
        "spot_col": np.array([1.20, 0.86, 0.42], F32),
        "beam_col": np.array([1.08, 0.76, 0.34], F32),
        "fill_col": np.array([0.48, 0.30, 0.14], F32),
        "rim_col": np.array([0.90, 0.62, 0.28], F32),
        "amb_sky": np.array([0.17, 0.12, 0.07], F32),
        "amb_gnd": np.array([0.07, 0.04, 0.025], F32),
        "drum_shell": hex_rgb("#74181e"),
        "drum_shell_hi": hex_rgb("#a62b2c"),
        "drum_head": hex_rgb("#e5d7ba"),
        "cymbal": hex_rgb("#d8aa48"),
        "cymbal_hi": hex_rgb("#ffe086"),
        "chrome": hex_rgb("#bcc4d0"),
        "dust_col": np.array([1.00, 0.82, 0.46], F32),
        "caption_accent": (0.98, 0.78, 0.36),
        "wall_style": "slats",
        "accent_light": None,
        "exposure": 1.11,
        "vignette": 0.29,
    },
    "carnegie_stage": {
        "name": "Carnegie Spotlight",
        "wall_base": hex_rgb("#22070c"),
        "wall_slat": hex_rgb("#621220"),
        "wall_groove": hex_rgb("#100306"),
        "wall_trim": hex_rgb("#dca94a"),
        "floor_a": hex_rgb("#140f11"),
        "floor_b": hex_rgb("#0c080a"),
        "ceiling": hex_rgb("#050304"),
        "rug_col": hex_rgb("#1c0d11"),
        "rug_trim": hex_rgb("#d4a648"),
        "spot_col": np.array([1.30, 1.10, 0.72], F32),
        "beam_col": np.array([1.16, 0.96, 0.60], F32),
        "fill_col": np.array([0.62, 0.22, 0.20], F32),
        "rim_col": np.array([1.05, 0.86, 0.48], F32),
        "amb_sky": np.array([0.18, 0.13, 0.11], F32),
        "amb_gnd": np.array([0.08, 0.04, 0.04], F32),
        "drum_shell": hex_rgb("#822a16"),
        "drum_shell_hi": hex_rgb("#c84d26"),
        "drum_head": hex_rgb("#eadfc8"),
        "cymbal": hex_rgb("#e8bd56"),
        "cymbal_hi": hex_rgb("#ffefa4"),
        "chrome": hex_rgb("#ccd4e0"),
        "dust_col": np.array([1.05, 0.92, 0.62], F32),
        "caption_accent": (1.00, 0.88, 0.52),
        "wall_style": "curtains",
        "accent_light": np.array([0.85, 0.20, 0.26], F32),
        "exposure": 1.13,
        "vignette": 0.32,
    },
    "midnight_practice": {
        "name": "3 AM Shed · Neon",
        "wall_base": hex_rgb("#091022"),
        "wall_slat": hex_rgb("#172544"),
        "wall_groove": hex_rgb("#050812"),
        "wall_trim": hex_rgb("#26c2e2"),
        "floor_a": hex_rgb("#0c1222"),
        "floor_b": hex_rgb("#080c17"),
        "ceiling": hex_rgb("#04060d"),
        "rug_col": hex_rgb("#161b2e"),
        "rug_trim": hex_rgb("#2690b0"),
        "spot_col": np.array([1.20, 0.84, 0.42], F32),
        "beam_col": np.array([1.00, 0.70, 0.32], F32),
        "fill_col": np.array([0.36, 0.48, 0.66], F32),
        "rim_col": np.array([0.26, 0.86, 1.00], F32),
        "amb_sky": np.array([0.09, 0.15, 0.27], F32),
        "amb_gnd": np.array([0.04, 0.06, 0.12], F32),
        "drum_shell": hex_rgb("#24506e"),
        "drum_shell_hi": hex_rgb("#3e84b0"),
        "drum_head": hex_rgb("#e0dcd0"),
        "cymbal": hex_rgb("#d6ad4e"),
        "cymbal_hi": hex_rgb("#ffe28c"),
        "chrome": hex_rgb("#bccce0"),
        "dust_col": np.array([0.78, 0.92, 1.00], F32),
        "caption_accent": (0.36, 0.90, 1.00),
        "wall_style": "acoustic",
        "accent_light": np.array([0.22, 0.88, 1.00], F32),
        "exposure": 1.12,
        "vignette": 0.28,
    },
}

# Stage & drum kit placement constants
KIT_ORIGIN = np.array([-0.50, 0.0, -0.26], F32)
KIT_YAW = 0.20

# Studio architectural planes
ROOM_BACK_Z = -3.45
ROOM_LEFT_X = -4.55
ROOM_RIGHT_X = 4.55
ROOM_CEIL_Y = 4.25
SPOT_ORIGIN = np.array([-0.22, 3.62, -0.36], F32)
SPOT_TARGET = np.array([-0.22, 0.0, -0.42], F32)

# Static prop coordinates
STAND_POS = np.array([-1.84, 0.0, 0.34], F32)
STAND_YAW = 0.48
CHAIR_REST_POS = np.array([2.25, 0.0, -0.62], F32)
CHAIR_REST_YAW = -0.66
STOOL_POS = np.array([2.42, 0.0, -1.78], F32)

# Precomputed spotlight cone direction
_S_DIR = normalize3(SPOT_TARGET - SPOT_ORIGIN)
_SX0, _SY0, _SZ0 = float(SPOT_ORIGIN[0]), float(SPOT_ORIGIN[1]), float(SPOT_ORIGIN[2])
_SDX, _SDY, _SDZ = float(_S_DIR[0]), float(_S_DIR[1]), float(_S_DIR[2])


# -----------------------------------------------------------------------------
# Rotation & Compact Mesh Helpers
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


_R_KIT = rot_y(KIT_YAW)


def kit_to_world(local_pt) -> np.ndarray:
    return (KIT_ORIGIN + _R_KIT @ v3(local_pt)).astype(F32)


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
        [4, 5, 6], [4, 6, 7],
        [1, 0, 3], [1, 3, 2],
        [7, 6, 2], [7, 2, 3],
        [0, 1, 5], [0, 5, 4],
        [5, 1, 2], [5, 2, 6],
        [0, 4, 7], [0, 7, 3],
    ],
    dtype=I32,
)


class _MeshPack:
    """Packs boxes, tubes, cylinders, and sub-meshes into a single fast rasterize_triangles batch."""

    def __init__(self) -> None:
        self._v: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._e: list[np.ndarray] = []
        self._vc = 0

    def add_mesh(self, verts: np.ndarray, tris: np.ndarray, cols: np.ndarray, mats: np.ndarray, emissive=None) -> None:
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

    def add_pack_xf(self, pack, origin: np.ndarray, R: np.ndarray | None = None, scale: float = 1.0, em_scale: float = 1.0) -> None:
        v, t, c, m, e = pack
        vw = v * F32(scale) if scale != 1.0 else v
        if R is not None:
            vw = vw @ R.T
        vw = (vw + origin[None, :]).astype(F32)
        em = e * F32(em_scale) if em_scale != 1.0 else e
        self.add_mesh(vw, t, c, m, emissive=em)

    def add_box(
        self,
        cx: float, cy: float, cz: float,
        hx: float, hy: float, hz: float,
        color,
        yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0,
        mat: int = MAT_METAL,
        face_tint: Sequence[float] | None = None,
        emissive=None,
    ) -> None:
        v = _BOX_VERTS.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if abs(yaw) > 1e-6 or abs(pitch) > 1e-6 or abs(roll) > 1e-6:
            v = v @ rot_euler(yaw, pitch, roll).T
        v[:, 0] += F32(cx)
        v[:, 1] += F32(cy)
        v[:, 2] += F32(cz)
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        if face_tint is not None:
            for fi in range(6):
                cols[2 * fi : 2 * fi + 2] *= F32(face_tint[fi])
        self.add_mesh(v, _BOX_TRIS, cols, np.full(12, int(mat), U8), emissive=emissive)

    def add_tube(self, p0, p1, radius: float, color, r1: float | None = None, mat: int = MAT_METAL, n_seg: int = 6, emissive=None) -> None:
        """Crisp 6-sided metallic/wood tube from p0 to p1 (replaces slow per-stand draw_capsule_3d!)."""
        a = v3(p0)
        b = v3(p1)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-5:
            return
        ax = d / F32(ln)
        ref = np.array([1.0, 0.0, 0.0], F32) if abs(float(ax[1])) > 0.92 else np.array([0.0, 1.0, 0.0], F32)
        u = np.cross(ax, ref)
        u /= F32(max(float(np.linalg.norm(u)), 1e-6))
        w = np.cross(ax, u)
        rb = radius if r1 is None else r1
        ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
        ca, sa = np.cos(ang), np.sin(ang)
        ring = ca[:, None] * u[None, :] + sa[:, None] * w[None, :]
        v = np.concatenate((a[None, :] + ring * F32(radius), b[None, :] + ring * F32(rb)), axis=0).astype(F32)
        tris = []
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.extend(([i, n_seg + i, n_seg + j], [i, n_seg + j, j]))
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (len(tris), 3)).copy()
        self.add_mesh(v, np.asarray(tris, I32), cols, np.full(len(tris), int(mat), U8), emissive=emissive)

    def add_cylinder(
        self,
        cx: float, cy: float, cz: float,
        radius: float, height: float,
        n_seg: int = 10, axis: str = "y",
        shell_col=(0.5, 0.5, 0.5), top_col=None, bot_col=None,
        mat: int = MAT_METAL, head_mat: int | None = None,
        emissive=None, rot: np.ndarray | None = None,
    ) -> None:
        v, t, c, m = build_cylinder_mesh(
            radius=radius, height=height, n_seg=n_seg, axis=axis,
            shell_col=shell_col,
            top_col=shell_col if top_col is None else top_col,
            bot_col=shell_col if bot_col is None else bot_col,
            shell_mat=mat, head_mat=mat if head_mat is None else head_mat,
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
    n_seg: int = 12,
    axis: str = "y",
    cap_top: bool = True,
    cap_bot: bool = True,
    shell_col=(0.6, 0.2, 0.2),
    top_col=(0.90, 0.86, 0.76),
    bot_col=(0.78, 0.74, 0.64),
    rim_col=(0.75, 0.78, 0.84),
    shell_mat: int = MAT_WOOD,
    head_mat: int = MAT_TERRAIN,
    rim_mat: int = MAT_METAL,
    add_rims: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp CCW-outward cylinder mesh centered at origin with optional chrome hoops."""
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
        shade = F32(0.90 + 0.16 * (1 if i % 2 == 0 else 0))
        cols.extend((sc * shade, sc * shade))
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

    return np.asarray(verts, F32), np.asarray(tris, I32), np.asarray(cols, F32), np.asarray(mats, U8)


def build_cymbal_mesh(
    radius: float,
    n_seg: int = 12,
    bow_col=(0.86, 0.68, 0.28),
    bell_col=(1.00, 0.86, 0.46),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a shallow conical brass cymbal with raised central bell dome (local Y-up)."""
    ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
    ca, sa = np.cos(ang), np.sin(ang)
    r_bell, r_mid, r_out = float(radius * 0.26), float(radius * 0.64), float(radius)

    verts: list[list[float]] = [[0.0, 0.044, 0.0]]
    r1 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_bell), 0.018, float(sa[i] * r_bell)])
    r2 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_mid), 0.006, float(sa[i] * r_mid)])
    r3 = len(verts)
    for i in range(n_seg):
        verts.append([float(ca[i] * r_out), -0.014, float(sa[i] * r_out)])

    tris, cols, mats = [], [], []
    bc, bl = v3(bow_col), v3(bell_col)
    for i in range(n_seg):
        j = (i + 1) % n_seg
        tris.append([0, r1 + j, r1 + i])
        cols.append(bl)
        mats.append(MAT_METAL)
        sh = F32(0.92 + 0.14 * math.sin(i * 1.3))
        tris.extend(([r1 + i, r1 + j, r2 + j], [r1 + i, r2 + j, r2 + i]))
        cols.extend((bc * sh, bc * sh))
        mats.extend((MAT_METAL, MAT_METAL))
        sh2 = F32(0.84 + 0.16 * math.cos(i * 1.7))
        tris.extend(([r2 + i, r2 + j, r3 + j], [r2 + i, r3 + j, r3 + i]))
        cols.extend((bc * sh2, bc * sh2))
        mats.extend((MAT_METAL, MAT_METAL))
    return np.asarray(verts, F32), np.asarray(tris, I32), np.asarray(cols, F32), np.asarray(mats, U8)


def _build_metronome_pack():
    """Walnut-and-brass pyramid mechanical metronome with recessed dark tempo scale face."""
    bw, bd = 0.125, 0.105
    tw, td = 0.048, 0.045
    h = 0.44
    verts = np.array(
        [
            [-bw, 0.0, bd], [bw, 0.0, bd], [tw, h, td], [-tw, h, td],
            [-bw, 0.0, -bd], [bw, 0.0, -bd], [tw, h, -td], [-tw, h, -td],
            # Dark recessed face inset behind the gleaming brass tempo plate for razor-sharp pendulum contrast!
            [-0.072, 0.055, bd + 0.003], [0.072, 0.055, bd + 0.003],
            [0.036, h - 0.035, td + 0.007], [-0.036, h - 0.035, td + 0.007],
            # Brass center scale strip
            [-0.032, 0.075, bd + 0.007], [0.032, 0.075, bd + 0.007],
            [0.016, h - 0.055, td + 0.011], [-0.016, h - 0.055, td + 0.011],
        ],
        F32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7],
            [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7],
            [8, 9, 10], [8, 10, 11],
            [12, 13, 14], [12, 14, 15],
        ],
        I32,
    )
    walnut = hex_rgb("#4e2712")
    walnut_d = hex_rgb("#2e160a")
    walnut_hi = hex_rgb("#6e391c")
    recess = hex_rgb("#161012")
    brass = hex_rgb("#e8bd58")
    cols = np.array(
        [
            walnut_hi, walnut_hi, walnut_d, walnut_d,
            walnut, walnut, walnut, walnut,
            walnut_hi, walnut_hi, recess, recess, brass, brass,
        ],
        F32,
    )
    mats = np.array([MAT_WOOD] * 10 + [MAT_METAL] * 4, U8)
    em = np.zeros((len(tris), 3), F32)
    em[12:14] = brass * F32(0.18)
    return verts, tris, cols, mats, em


def _build_folding_chair_pack():
    """Crisp, sturdy brushed-steel tubular Whiplash folding chair in ONE local mesh!"""
    mp = _MeshPack()
    steel = hex_rgb("#96a4ba")
    steel_hi = hex_rgb("#c4d0e4")
    steel_d = hex_rgb("#6c788c")
    seat_c = hex_rgb("#68768c")
    back_c = hex_rgb("#7c8ba4")

    # Sturdy brushed-steel X-frame legs, cross-braces & top handle rail (unbroken silhouette!)
    for sx in (-0.21, 0.21):
        mp.add_tube((sx, 0.0, 0.22), (sx, 0.86, -0.22), 0.023, steel_hi, mat=MAT_METAL)
        mp.add_tube((sx, 0.0, -0.22), (sx, 0.45, 0.16), 0.021, steel, mat=MAT_METAL)
    mp.add_tube((-0.21, 0.86, -0.22), (0.21, 0.86, -0.22), 0.023, steel_hi, mat=MAT_METAL)
    mp.add_tube((-0.21, 0.16, 0.14), (0.21, 0.16, 0.14), 0.017, steel_d, mat=MAT_METAL)
    mp.add_tube((-0.21, 0.22, -0.10), (0.21, 0.22, -0.10), 0.017, steel_d, mat=MAT_METAL)

    # Contoured steel seat pan & backrest panel (pops clearly even against dark upper curtain!)
    mp.add_box(0.0, 0.44, 0.01, 0.225, 0.022, 0.205, seat_c, mat=MAT_METAL, emissive=0.06, face_tint=(1.0, 0.8, 1.25, 0.7, 0.9, 0.9))
    mp.add_box(0.0, 0.72, -0.17, 0.222, 0.132, 0.020, back_c, pitch=-0.18, mat=MAT_METAL, emissive=0.08, face_tint=(1.15, 0.9, 1.2, 0.8, 0.95, 0.95))
    return mp.build()


def _build_score_page_pack():
    """Crisp ivory sheet-music page with baked dark staff markings (zero draw_line_3d!)."""
    mp = _MeshPack()
    mp.add_box(0.0, 0.0, 0.0, 0.105, 0.145, 0.004, hex_rgb("#f0e6d0"), mat=MAT_TERRAIN, emissive=0.05)
    ink = hex_rgb("#2e2620")
    for row_y in (-0.085, -0.028, 0.030, 0.086):
        mp.add_box(0.0, row_y, 0.006, 0.078, 0.007, 0.002, ink, mat=MAT_TERRAIN)
    return mp.build()


# -----------------------------------------------------------------------------
# Precomputed Static Studio Hardware Mesh per Look (Replaces 46 Capsules + 8 Meshes!)
# -----------------------------------------------------------------------------
def _build_static_studio_meshes() -> dict[str, tuple]:
    """Bake overhead lighting rig + ALL drum stands/throne + music stand + side stool into 1 mesh per look!"""
    loc = {
        "throne": np.array([0.00, 0.49, -0.76], F32),
        "kick": np.array([0.00, 0.38, 0.06], F32),
        "snare": np.array([-0.42, 0.72, -0.26], F32),
        "tom_hi": np.array([-0.20, 0.90, -0.02], F32),
        "tom_mid": np.array([0.20, 0.87, 0.00], F32),
        "tom_floor": np.array([0.58, 0.54, -0.24], F32),
        "hihat": np.array([-0.79, 0.96, -0.22], F32),
        "crash": np.array([-0.70, 1.34, 0.08], F32),
        "ride": np.array([0.74, 1.18, -0.02], F32),
    }

    def kw(lx, ly, lz):
        return (KIT_ORIGIN + _R_KIT @ np.array([lx, ly, lz], F32)).astype(F32)

    R_stand = rot_y(STAND_YAW)

    def sw(lx, ly, lz):
        return (STAND_POS + R_stand @ np.array([lx, ly, lz], F32)).astype(F32)

    static_by_look: dict[str, tuple] = {}
    for key, look in LOOKS.items():
        mp = _MeshPack()
        ch = look["chrome"]
        ch_d = ch * F32(0.62)
        truss_c = hex_rgb("#262a34")
        brass_c = look["wall_trim"]

        # 1. Overhead Steel Rigging Batten + Hangers + Yoke + Theatrical Spotlight Can + Brass Ring!
        mp.add_tube((-3.8, 3.78, -0.36), (3.8, 3.78, -0.36), 0.060, truss_c, mat=MAT_METAL)
        mp.add_tube((-2.4, 3.78, -0.36), (-2.4, 4.18, -0.36), 0.032, truss_c, mat=MAT_METAL)
        mp.add_tube((2.4, 3.78, -0.36), (2.4, 4.18, -0.36), 0.032, truss_c, mat=MAT_METAL)
        mp.add_tube((SPOT_ORIGIN[0], 3.78, SPOT_ORIGIN[2]), (SPOT_ORIGIN[0], 3.58, SPOT_ORIGIN[2]), 0.034, truss_c, mat=MAT_METAL)
        mp.add_cylinder(
            float(SPOT_ORIGIN[0]), float(SPOT_ORIGIN[1]), float(SPOT_ORIGIN[2]),
            0.165, 0.34, n_seg=10, axis="y",
            shell_col=hex_rgb("#1c1e26"), top_col=hex_rgb("#14151c"), bot_col=look["spot_col"],
            mat=MAT_METAL, head_mat=MAT_GLOW, emissive=0.45,
        )
        # Subtle brass accent ring around lamp mouth
        mp.add_cylinder(
            float(SPOT_ORIGIN[0]), float(SPOT_ORIGIN[1]) - 0.16, float(SPOT_ORIGIN[2]),
            0.185, 0.04, n_seg=10, axis="y", shell_col=brass_c, top_col=brass_c, bot_col=look["spot_col"],
            mat=MAT_METAL, head_mat=MAT_GLOW, emissive=0.25,
        )

        # 2. Drum Kit Chrome Hardware, Tripods, Spurs, Tom Mount & Plush Drum Throne!
        th_l = loc["throne"]
        mp.add_tube(kw(th_l[0], 0.14, th_l[2]), kw(th_l[0], th_l[1] - 0.03, th_l[2]), 0.024, ch_d)
        for a in (0.3, 2.4, 4.5):
            mp.add_tube(kw(th_l[0], 0.16, th_l[2]), kw(th_l[0] + math.cos(a) * 0.24, 0.02, th_l[2] + math.sin(a) * 0.24), 0.018, ch)
        th_w = kw(th_l[0], th_l[1], th_l[2])
        mp.add_cylinder(float(th_w[0]), float(th_w[1]), float(th_w[2]), 0.19, 0.085, n_seg=10,
                        shell_col=hex_rgb("#1e1b20"), top_col=hex_rgb("#2c2730"), mat=MAT_TERRAIN)

        sn_l = loc["snare"]
        mp.add_tube(kw(sn_l[0], 0.12, sn_l[2]), kw(sn_l[0], sn_l[1] - 0.07, sn_l[2]), 0.020, ch)
        for a in (0.5, 2.6, 4.7):
            mp.add_tube(kw(sn_l[0], 0.14, sn_l[2]), kw(sn_l[0] + math.cos(a) * 0.22, 0.015, sn_l[2] + math.sin(a) * 0.22), 0.016, ch_d)

        ft_l = loc["tom_floor"]
        for a in (0.3, 2.4, 4.5):
            lx = float(ft_l[0]) + math.cos(a) * 0.21
            lz = float(ft_l[2]) + math.sin(a) * 0.21
            mp.add_tube(kw(lx, 0.01, lz), kw(lx, float(ft_l[1]) + 0.06, lz), 0.015, ch)

        hh_l = loc["hihat"]
        mp.add_tube(kw(hh_l[0], 0.02, hh_l[2]), kw(hh_l[0], hh_l[1] + 0.13, hh_l[2]), 0.018, ch)
        for a in (0.8, 2.9, 5.0):
            mp.add_tube(kw(hh_l[0], 0.14, hh_l[2]), kw(hh_l[0] + math.cos(a) * 0.22, 0.015, hh_l[2] + math.sin(a) * 0.22), 0.015, ch_d)

        # Kick spurs + twin rack-tom mount post
        mp.add_tube(kw(-0.28, 0.24, 0.14), kw(-0.42, 0.015, 0.24), 0.016, ch)
        mp.add_tube(kw(0.28, 0.24, 0.14), kw(0.42, 0.015, 0.24), 0.016, ch)
        mp.add_tube(kw(0.0, 0.72, 0.02), kw(0.0, 0.90, 0.00), 0.020, ch)
        mp.add_tube(kw(0.0, 0.88, 0.00), kw(-0.18, 0.89, -0.02), 0.016, ch)
        mp.add_tube(kw(0.0, 0.88, 0.00), kw(0.18, 0.86, 0.00), 0.016, ch)

        # Crash & Ride boom cymbal stands (sturdier radii -> crisp metallic silhouettes!)
        cr_l = loc["crash"]
        cr_b = (-0.90, 0.0, 0.14)
        mp.add_tube(kw(cr_b[0], 0.12, cr_b[2]), kw(cr_b[0], 1.18, cr_b[2]), 0.020, ch)
        mp.add_tube(kw(cr_b[0], 1.16, cr_b[2]), kw(float(cr_l[0]), float(cr_l[1]) - 0.02, float(cr_l[2])), 0.017, ch)
        for a in (0.4, 2.5, 4.6):
            mp.add_tube(kw(cr_b[0], 0.14, cr_b[2]), kw(cr_b[0] + math.cos(a) * 0.24, 0.015, cr_b[2] + math.sin(a) * 0.24), 0.015, ch_d)

        rd_l = loc["ride"]
        rd_b = (0.94, 0.0, 0.06)
        mp.add_tube(kw(rd_b[0], 0.12, rd_b[2]), kw(rd_b[0], 1.04, rd_b[2]), 0.020, ch)
        mp.add_tube(kw(rd_b[0], 1.02, rd_b[2]), kw(float(rd_l[0]), float(rd_l[1]) - 0.02, float(rd_l[2])), 0.017, ch)
        for a in (0.2, 2.3, 4.4):
            mp.add_tube(kw(rd_b[0], 0.14, rd_b[2]), kw(rd_b[0] + math.cos(a) * 0.24, 0.015, rd_b[2] + math.sin(a) * 0.24), 0.015, ch_d)

        # 3. Brass/Black Sheet-Music Stand Tripod + Shaft + Angled Music Desk!
        stand_c = hex_rgb("#28262e")
        mp.add_tube(sw(0.0, 0.14, 0.0), sw(0.0, 1.08, 0.0), 0.020, stand_c)
        for a in (0.4, 2.5, 4.6):
            mp.add_tube(sw(0.0, 0.16, 0.0), sw(math.cos(a) * 0.24, 0.015, math.sin(a) * 0.24), 0.016, brass_c * F32(0.72))
        desk_c = sw(0.0, 1.14, 0.03)
        mp.add_box(float(desk_c[0]), float(desk_c[1]), float(desk_c[2]), 0.26, 0.17, 0.014, hex_rgb("#1c1a20"), yaw=STAND_YAW, pitch=-0.56, mat=MAT_METAL)

        # 4. Walnut Studio Side Stool (holds metronome when resting)
        wood_d = hex_rgb("#3c2010")
        for a in (0.4, 2.5, 4.6):
            mp.add_tube(
                STOOL_POS + np.array([math.cos(a) * 0.16, 0.0, math.sin(a) * 0.16], F32),
                STOOL_POS + np.array([math.cos(a) * 0.11, 0.62, math.sin(a) * 0.11], F32),
                0.020, wood_d, mat=MAT_WOOD,
            )
        mp.add_cylinder(float(STOOL_POS[0]), 0.63, float(STOOL_POS[2]), 0.175, 0.048, n_seg=10,
                        shell_col=hex_rgb("#422412"), top_col=hex_rgb("#5a321c"), mat=MAT_WOOD)

        static_by_look[key] = mp.build()
    return static_by_look


_STATIC_STUDIO_MESHES = _build_static_studio_meshes()
_METRONOME_PACK = _build_metronome_pack()
_CHAIR_PACK = _build_folding_chair_pack()
_SCORE_PAGE_PACK = _build_score_page_pack()


# -----------------------------------------------------------------------------
# Analytic Rehearsal Studio Room Renderer (Optimized + Upgraded Wall Art!)
# -----------------------------------------------------------------------------
def _spot_factor_vec(wx: np.ndarray, wy: np.ndarray, wz: np.ndarray, cone_cos_in: float, cone_cos_out: float) -> np.ndarray:
    vx = wx - F32(_SX0)
    vy = wy - F32(_SY0)
    vz = wz - F32(_SZ0)
    d2 = vx * vx + vy * vy + vz * vz
    inv_d = F32(1.0) / np.sqrt(np.maximum(d2, F32(0.05)))
    ca = (vx * F32(_SDX) + vy * F32(_SDY) + vz * F32(_SDZ)) * inv_d
    cone = np.clip((ca - F32(cone_cos_out)) * F32(1.0 / max(cone_cos_in - cone_cos_out, 1e-4)), F32(0.0), F32(1.0))
    cone = cone * cone * (F32(3.0) - F32(2.0) * cone)
    return cone / (F32(1.0) + d2 * F32(0.055))


_VU_BG = hex_rgb("#07101f")
_VU_BEZ = hex_rgb("#1c3c5c")
_VU_CYAN = np.array([0.24, 0.92, 1.05], F32)
_VU_AMB = np.array([1.10, 0.72, 0.24], F32)
_VU_HOT = np.array([1.12, 0.32, 0.42], F32)
_SC_BULB = np.array([1.15, 0.90, 0.48], F32)
_BATON_GRIP_A = hex_rgb("#4c2814")
_BATON_GRIP_B = hex_rgb("#6c3b1c")
_BATON_WAND_A = hex_rgb("#fff6dc")
_BATON_WAND_B = hex_rgb("#ffffff")


def render_studio_room(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    t: float,
    spot_gain: float = 1.0,
    kick_env: float = 0.0,
    snare_env: float = 0.0,
    energy: float = 0.45,
    beat_phase: float = 0.0,
    gemma_pos: np.ndarray | None = None,
    mode: str = "blocks",
) -> None:
    """Ultra-fast 1D flat-indexed masked analytic ray-plane studio room (zero 2D fancy-index overhead!)."""
    fb.clear(look["ceiling"], mat=MAT_SKY)
    ux_2, uy_2, uz_2 = cam.unnorm_rays()
    ux = ux_2.ravel()
    uy = uy_2.ravel()
    uz = uz_2.ravel()
    rgb_f = fb.rgb.reshape(-1, 3)
    zbuf_f = fb.zbuf.ravel()
    mat_f = fb.matbuf.ravel()
    cx, cy, cz = float(cam.pos[0]), float(cam.pos[1]), float(cam.pos[2])

    spot_col = look["spot_col"] * F32(spot_gain)
    fill_col = look["fill_col"]
    wall_style = look["wall_style"]
    acc_col = look["accent_light"]

    # --- 1. Studio Floor (y = 0) — evaluate ONLY downward rays via flat 1D indices! ---
    idx_f = np.flatnonzero(uy < F32(-1e-4))
    if len(idx_f) > 0:
        tf = F32(-cy) / uy[idx_f]
        valid = tf > F32(cam.near)
        if valid.any():
            idx_v, tf_v = idx_f[valid], tf[valid]
            px = F32(cx) + tf_v * ux[idx_v]
            pz = F32(cz) + tf_v * uz[idx_v]
            in_f = (
                (px >= F32(ROOM_LEFT_X - 0.05))
                & (px <= F32(ROOM_RIGHT_X + 0.05))
                & (pz >= F32(ROOM_BACK_Z - 0.05))
                & (pz <= F32(7.5))
            )
            if in_f.any():
                ii = idx_v[in_f]
                px, pz, zt = px[in_f], pz[in_f], tf_v[in_f]

                px36 = px * F32(3.6)
                plank_id = np.floor(px36)
                plank_u = np.abs(px36 - plank_id - F32(0.5))
                seam_x = (plank_u > F32(0.46)).astype(F32)
                plank_v = np.abs(((pz * F32(0.85) + plank_id * F32(0.37)) % F32(1.0)) - F32(0.5))
                seam = np.maximum(seam_x, (plank_v > F32(0.485)).astype(F32) * F32(0.7))
                alt = ((plank_id.astype(I32) & 1) == 0).astype(F32)
                grain = F32(0.5) + F32(0.5) * np.sin(px * F32(17.0) + pz * F32(2.1) + plank_id * F32(1.9))
                base = look["floor_a"] * alt[:, None] + look["floor_b"] * (F32(1.0) - alt)[:, None]
                base = base * ((F32(0.88) + F32(0.20) * grain) * (F32(1.0) - F32(0.42) * seam))[:, None]

                # Circular studio drum rug beneath Claude & kit (using squared radius -> zero sqrt!)
                dr_x = px - F32(KIT_ORIGIN[0])
                dr_z = pz - F32(KIT_ORIGIN[2] - 0.22)
                rug_r2 = dr_x * dr_x + dr_z * dr_z
                in_rug = rug_r2 < F32(1.36 * 1.36)
                if in_rug.any():
                    ri = np.flatnonzero(in_rug)
                    rr2 = rug_r2[ri]
                    weave = F32(0.88) + F32(0.16) * np.sin(px[ri] * F32(22.0)) * np.cos(pz[ri] * F32(22.0))
                    rc = look["rug_col"][None, :] * weave[:, None]
                    rug_border = (rr2 > F32(1.25 * 1.25)) & (rr2 < F32(1.33 * 1.33))
                    rc[rug_border] = look["rug_trim"] * F32(0.62)
                    base[ri] = rc

                sp = _spot_factor_vec(px, np.zeros_like(px), pz, 0.87, 0.66)
                dsx = px - F32(SPOT_TARGET[0])
                dsz = pz - F32(SPOT_TARGET[2])
                d_spot2 = dsx * dsx + dsz * dsz
                pool = np.exp(-d_spot2 * F32(0.32)) * F32(0.76 + 0.14 * kick_env + 0.10 * snare_env)

                dkx = (px - F32(KIT_ORIGIN[0])) * F32(0.92)
                dkz = (pz - F32(KIT_ORIGIN[2] - 0.15)) * F32(1.05)
                ao = F32(1.0) - F32(0.46) * np.exp(-(dkx * dkx + dkz * dkz) * F32(1.85))
                if gemma_pos is not None:
                    dgx = px - F32(gemma_pos[0])
                    dgz = pz - F32(gemma_pos[2])
                    ao *= F32(1.0) - F32(0.44) * np.exp(-(dgx * dgx + dgz * dgz) * F32(6.5))

                gloss = (F32(1.0) - in_rug.astype(F32) * F32(0.85)) * np.exp(-d_spot2 * F32(0.55)) * F32(0.38)
                lit = base * (look["amb_gnd"] * F32(2.2) + spot_col * (sp * F32(2.8) + pool * F32(1.1))[:, None])
                lit += spot_col * (gloss * (F32(1.0) - F32(0.5) * seam))[:, None]

                if acc_col is not None:
                    if wall_style == "acoustic":
                        dax = px - F32(2.3)
                        daz = pz - F32(-2.2)
                        spill = np.exp(-(dax * dax + daz * daz) * F32(0.28)) * F32(0.30)
                    else:
                        spill = np.exp(-((pz - F32(1.8)) ** 2) * F32(0.45)) * F32(0.18)
                    lit += acc_col * spill[:, None]

                edge_fade = np.clip(F32(1.0) - (px * px * F32(0.025) + np.maximum(-pz - F32(1.0), F32(0.0)) * F32(0.12)), F32(0.22), F32(1.0))
                rgb_f[ii] = lit * (ao * edge_fade)[:, None]
                zbuf_f[ii] = zt
                mat_f[ii] = np.where(in_rug, U8(MAT_TERRAIN), U8(MAT_ROAD))

    # --- 2. Back Wall (z = ROOM_BACK_Z) ---
    idx_b = np.flatnonzero(uz < F32(-1e-4))
    if len(idx_b) > 0:
        tb = F32(ROOM_BACK_Z - cz) / uz[idx_b]
        valid = (tb > F32(cam.near)) & (tb < zbuf_f[idx_b])
        if valid.any():
            idx_v, tb_v = idx_b[valid], tb[valid]
            px = F32(cx) + tb_v * ux[idx_v]
            py = F32(cy) + tb_v * uy[idx_v]
            in_b = (py >= F32(-0.02)) & (py <= F32(ROOM_CEIL_Y + 0.05)) & (px >= F32(ROOM_LEFT_X - 0.05)) & (px <= F32(ROOM_RIGHT_X + 0.05))
            if in_b.any():
                ii = idx_v[in_b]
                px_b, py_b, zb = px[in_b], py[in_b], tb_v[in_b]
                _shade_wall_pixels(
                    rgb_f, zbuf_f, mat_f, ii, zb, px_b, py_b, np.full_like(px_b, F32(ROOM_BACK_Z)),
                    coord_u=px_b, look=look, spot_col=spot_col, fill_col=fill_col,
                    is_back=True, t=t, kick_env=kick_env, snare_env=snare_env, energy=energy, beat_phase=beat_phase,
                )

    # --- 3. Left & Right Side Walls ---
    for wall_x, sign in ((ROOM_LEFT_X, -1.0), (ROOM_RIGHT_X, 1.0)):
        idx_s = np.flatnonzero((ux < F32(-1e-4)) if sign < 0 else (ux > F32(1e-4)))
        if len(idx_s) == 0:
            continue
        ts = F32(wall_x - cx) / ux[idx_s]
        valid = (ts > F32(cam.near)) & (ts < zbuf_f[idx_s])
        if not valid.any():
            continue
        idx_v, ts_v = idx_s[valid], ts[valid]
        py = F32(cy) + ts_v * uy[idx_v]
        pz = F32(cz) + ts_v * uz[idx_v]
        in_s = (py >= F32(-0.02)) & (py <= F32(ROOM_CEIL_Y + 0.05)) & (pz >= F32(ROOM_BACK_Z - 0.05)) & (pz <= F32(6.5))
        if in_s.any():
            ii = idx_v[in_s]
            py_s, pz_s, zs = py[in_s], pz[in_s], ts_v[in_s]
            _shade_wall_pixels(
                rgb_f, zbuf_f, mat_f, ii, zs, np.full_like(py_s, F32(wall_x)), py_s, pz_s,
                coord_u=pz_s, look=look, spot_col=spot_col, fill_col=fill_col,
                is_back=False, t=t, kick_env=kick_env, snare_env=snare_env, energy=energy, beat_phase=beat_phase,
            )

    # --- 4. Dark Ceiling (y = ROOM_CEIL_Y) ---
    idx_c = np.flatnonzero(uy > F32(1e-4))
    if len(idx_c) > 0:
        tc = F32(ROOM_CEIL_Y - cy) / uy[idx_c]
        valid = (tc > F32(cam.near)) & (tc < zbuf_f[idx_c])
        if valid.any():
            ii, tc_v = idx_c[valid], tc[valid]
            px = F32(cx) + tc_v * ux[ii]
            pz = F32(cz) + tc_v * uz[ii]
            dlx = px - F32(SPOT_ORIGIN[0])
            dlz = pz - F32(SPOT_ORIGIN[2])
            glow = np.exp(-(dlx * dlx + dlz * dlz) * F32(0.85)) * F32(0.30)
            rgb_f[ii] = look["ceiling"] + spot_col * glow[:, None]
            zbuf_f[ii] = tc_v
            mat_f[ii] = U8(MAT_SKY)


def _shade_wall_pixels(
    rgb_f: np.ndarray,
    zbuf_f: np.ndarray,
    mat_f: np.ndarray,
    ii: np.ndarray,
    z: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
    coord_u: np.ndarray,
    look: dict,
    spot_col: np.ndarray,
    fill_col: np.ndarray,
    is_back: bool,
    t: float,
    kick_env: float,
    snare_env: float,
    energy: float,
    beat_phase: float,
) -> None:
    """Shade back or side studio walls via flat 1D writes (zero per-frame hex_rgb allocations!)."""
    style = look["wall_style"]
    wb, ws, wg, wt = look["wall_base"], look["wall_slat"], look["wall_groove"], look["wall_trim"]

    if style == "slats":
        slat_p = (coord_u * F32(5.4)) % F32(1.0)
        is_groove = (slat_p < F32(0.24)) | (slat_p > F32(0.92))
        slat_round = np.sin(np.clip((slat_p - F32(0.24)) * F32(1.0 / 0.68), F32(0.0), F32(1.0)) * F32(math.pi))
        albedo = np.where(
            is_groove[:, None],
            wg[None, :],
            wb[None, :] * (F32(0.60) + F32(0.40) * slat_round[:, None]) + ws[None, :] * (F32(0.78) * slat_round[:, None]),
        )
        baseboard = wy < F32(0.55)
        rail = (np.abs(wy - F32(0.56)) < F32(0.045)) | (np.abs(wy - F32(2.72)) < F32(0.04))
        albedo[baseboard] = wb * F32(0.85)
        albedo[rail] = wt * F32(0.90)
        mat = np.where(rail, U8(MAT_METAL), U8(MAT_WOOD))

    elif style == "curtains":
        fold_a = coord_u * F32(4.2) + F32(0.18) * np.sin(coord_u * F32(1.3) + wy * F32(0.4))
        pleat = F32(0.5) + F32(0.5) * np.sin(fold_a * F32(math.pi))
        velvet_sheen = pleat * pleat * np.sqrt(pleat)
        albedo = (
            wg[None, :] * (F32(1.0) - pleat)[:, None]
            + ws[None, :] * (F32(0.55) * pleat + F32(0.68) * velvet_sheen)[:, None]
        )
        swag_y = F32(3.52) - F32(0.08) * np.abs(np.sin(coord_u * F32(1.6)))
        valance = (wy > swag_y - F32(0.08)) & (wy < swag_y + F32(0.08))
        trim_low = wy < F32(0.24)
        if valance.any():
            albedo[valance] = wt[None, :] * (F32(0.78) + F32(0.35) * pleat[valance])[:, None]
        albedo[trim_low] = wb * F32(0.65)
        mat = np.where(valance, U8(MAT_METAL), U8(MAT_TERRAIN))

    else:
        tile_u = np.abs(((coord_u * F32(2.2)) % F32(1.0)) - F32(0.5)) * F32(2.0)
        tile_v = np.abs(((wy * F32(2.2)) % F32(1.0)) - F32(0.5)) * F32(2.0)
        pyr = F32(1.0) - np.maximum(tile_u, tile_v)
        albedo = wg[None, :] * (F32(1.0) - pyr)[:, None] + ws[None, :] * (F32(0.35) + F32(0.78) * pyr)[:, None]
        albedo[wy < F32(0.45)] = wb * F32(0.78)
        mat = np.full(len(wx), U8(MAT_WOOD), U8)

    sp = _spot_factor_vec(wx, wy, wz, 0.72, 0.35)
    dhx = (wx - F32(-0.15)) * F32(0.55)
    dhy = (wy - F32(1.55)) * F32(0.68)
    wall_halo = np.exp(-(dhx * dhx + dhy * dhy) * F32(0.45)) * F32(0.86 if is_back else 0.35)
    lit = albedo * (look["amb_sky"] * F32(1.15) + fill_col * F32(0.28) + spot_col * (sp * F32(0.95) + wall_halo * F32(1.45))[:, None])

    if style == "acoustic" and is_back:
        in_vu = ((wx > F32(-2.75)) & (wx < F32(-1.65)) | (wx > F32(1.65)) & (wx < F32(2.75))) & (wy > F32(2.00)) & (wy < F32(2.70))
        if in_vu.any():
            vi = np.flatnonzero(in_vu)
            vx_v, vy_v = wx[vi], wy[vi]
            lit[vi] = _VU_BG
            u_pan = np.where(vx_v < F32(0.0), (vx_v + F32(2.75)) * F32(1.0 / 1.10), (vx_v - F32(1.65)) * F32(1.0 / 1.10))
            v_pan = (vy_v - F32(2.00)) * F32(1.0 / 0.70)
            border = (u_pan < F32(0.04)) | (u_pan > F32(0.96)) | (v_pan < F32(0.06)) | (v_pan > F32(0.94))
            lit[vi[border]] = _VU_BEZ
            bar_id = np.clip(np.floor(u_pan * F32(6.0)).astype(I32), 0, 5)
            bar_f = (u_pan * F32(6.0)) % F32(1.0)
            seg_f = (v_pan * F32(6.0)) % F32(1.0)
            in_cell = (~border) & (bar_f > F32(0.18)) & (bar_f < F32(0.82)) & (seg_f > F32(0.20)) & (seg_f < F32(0.84))
            bh = np.array([
                min(0.95, 0.35 + 0.60 * kick_env),
                min(0.95, 0.30 + 0.55 * energy + 0.25 * math.sin(t * 7.0)),
                min(0.95, 0.32 + 0.62 * snare_env),
                min(0.95, 0.28 + 0.50 * energy + 0.25 * math.cos(t * 9.0)),
                min(0.95, 0.26 + 0.48 * kick_env + 0.30 * snare_env),
                min(0.95, 0.25 + 0.55 * (1.0 - beat_phase)),
            ], F32)
            on = in_cell & (v_pan <= bh[bar_id])
            if on.any():
                oi = vi[on]
                vp_o = v_pan[on]
                led_c = np.where((vp_o > F32(0.75))[:, None], _VU_HOT, np.where((vp_o > F32(0.45))[:, None], _VU_AMB, _VU_CYAN))
                lit[oi] = led_c * F32(0.92)
                mat[oi] = U8(MAT_GLOW)
        for px_c in (-2.20, 2.20):
            dx_p = (wx - F32(px_c)) * F32(0.85)
            dy_p = (wy - F32(2.35)) * F32(1.15)
            lit += look["wall_trim"] * (np.exp(-(dx_p * dx_p + dy_p * dy_p) * F32(2.4)) * F32(0.24))[:, None]

    elif style == "slats" and is_back:
        for sx_sc in (-2.75, 2.75):
            dx_s = (wx - F32(sx_sc)) * F32(1.1)
            dy_s = (wy - F32(2.42)) * F32(0.85)
            lit += spot_col * (np.exp(-(dx_s * dx_s + dy_s * dy_s) * F32(2.5)) * F32(0.36))[:, None]
            bulb = (np.abs(wx - F32(sx_sc)) < F32(0.08)) & (np.abs(wy - F32(2.42)) < F32(0.11))
            if bulb.any():
                lit[bulb] = _SC_BULB
                mat[bulb] = U8(MAT_GLOW)

    corner = np.clip(F32(1.0) - (wx * F32(0.18)) ** 2 - ((wy - F32(1.4)) * F32(0.19)) ** 2, F32(0.18), F32(1.0))
    rgb_f[ii] = lit * corner[:, None]
    zbuf_f[ii] = z
    mat_f[ii] = mat


# -----------------------------------------------------------------------------
# Full 3D Acoustic Drum Kit (Ultra-Fast Batched Dynamic Shells + Cymbals!)
# -----------------------------------------------------------------------------
class DrumKit3D:
    """Precomputed 3D acoustic drum kit with live audio-driven flex, wobble & exact world hit targets."""

    def __init__(self) -> None:
        self.R_kit = _R_KIT
        self.origin = KIT_ORIGIN.copy()
        self._R_snare = rot_x(-0.10)
        self._R_toms = (rot_euler(0.14, -0.26, -0.08), rot_euler(-0.14, -0.24, 0.08), rot_x(-0.06))
        self._R_hh_bot = rot_x(math.pi)

        self._meshes: dict[str, dict] = {}
        for key, look in LOOKS.items():
            sh, sh_hi, hd, ch = look["drum_shell"], look["drum_shell_hi"], look["drum_head"], look["chrome"]
            cy, cy_hi = look["cymbal"], look["cymbal_hi"]

            # Kick drum + baked Shaffer Starburst Crest + dark resonant mic port (ZERO separate draw_ellipsoid_3d!)
            kmp = _MeshPack()
            vk, tk, ck, mk = build_cylinder_mesh(
                0.37, 0.44, n_seg=14, axis="z",
                shell_col=sh, top_col=hd, bot_col=hd * F32(0.82), rim_col=ch,
                shell_mat=MAT_WOOD, head_mat=MAT_TERRAIN, rim_mat=MAT_METAL,
            )
            kmp.add_mesh(vk, tk, ck, mk)
            # Crisp crimson/gold conservatory crest + dark lower-right mic port baked on front resonant head!
            kmp.add_cylinder(0.0, 0.03, 0.228, 0.132, 0.012, n_seg=10, axis="z", shell_col=sh_hi, top_col=sh_hi, mat=MAT_METAL, emissive=0.04)
            kmp.add_cylinder(0.0, 0.03, 0.240, 0.072, 0.012, n_seg=10, axis="z", shell_col=cy_hi, top_col=cy_hi, mat=MAT_GLOW, emissive=0.14)
            kmp.add_cylinder(0.15, -0.12, 0.230, 0.058, 0.012, n_seg=8, axis="z", shell_col=hex_rgb("#0b080a"), top_col=hex_rgb("#0b080a"), mat=MAT_TERRAIN)

            self._meshes[key] = {
                "kick": kmp.build(),
                "snare": build_cylinder_mesh(0.195, 0.145, n_seg=12, axis="y", shell_col=ch * F32(0.95), top_col=hd * F32(1.02), bot_col=ch * F32(0.70), rim_col=ch * F32(1.08), shell_mat=MAT_METAL),
                "tom_hi": build_cylinder_mesh(0.15, 0.17, n_seg=10, axis="y", shell_col=sh * F32(1.06), top_col=hd, bot_col=hd * F32(0.75), rim_col=ch),
                "tom_mid": build_cylinder_mesh(0.165, 0.19, n_seg=10, axis="y", shell_col=sh, top_col=hd, bot_col=hd * F32(0.75), rim_col=ch),
                "tom_floor": build_cylinder_mesh(0.22, 0.36, n_seg=12, axis="y", shell_col=sh * F32(0.94), top_col=hd, bot_col=hd * F32(0.70), rim_col=ch),
                "hihat": build_cymbal_mesh(0.205, n_seg=12, bow_col=cy, bell_col=cy_hi),
                "crash": build_cymbal_mesh(0.285, n_seg=12, bow_col=cy * F32(1.04), bell_col=cy_hi),
                "ride": build_cymbal_mesh(0.31, n_seg=12, bow_col=cy * F32(0.96), bell_col=cy_hi),
            }

        self.loc = {
            "throne": np.array([0.00, 0.49, -0.76], F32),
            "kick": np.array([0.00, 0.38, 0.06], F32),
            "snare": np.array([-0.42, 0.72, -0.26], F32),
            "tom_hi": np.array([-0.20, 0.90, -0.02], F32),
            "tom_mid": np.array([0.20, 0.87, 0.00], F32),
            "tom_floor": np.array([0.58, 0.54, -0.24], F32),
            "hihat": np.array([-0.79, 0.96, -0.22], F32),
            "crash": np.array([-0.70, 1.34, 0.08], F32),
            "ride": np.array([0.74, 1.18, -0.02], F32),
            "kick_pedal": np.array([0.00, 0.05, -0.28], F32),
            "hat_pedal": np.array([-0.72, 0.05, -0.34], F32),
        }

        self.hit_targets = {
            "snare": self._to_w(self.loc["snare"] + np.array([0.00, 0.09, -0.01], F32)),
            "hihat": self._to_w(self.loc["hihat"] + np.array([0.06, 0.04, -0.02], F32)),
            "tom_hi": self._to_w(self.loc["tom_hi"] + np.array([0.00, 0.10, -0.03], F32)),
            "tom_mid": self._to_w(self.loc["tom_mid"] + np.array([0.00, 0.11, -0.03], F32)),
            "tom_floor": self._to_w(self.loc["tom_floor"] + np.array([-0.02, 0.20, -0.02], F32)),
            "crash": self._to_w(self.loc["crash"] + np.array([0.08, 0.02, -0.08], F32)),
            "ride": self._to_w(self.loc["ride"] + np.array([-0.08, 0.02, -0.07], F32)),
        }
        self.throne_world = self._to_w(np.array([0.0, 0.0, -0.76], F32))
        self.kick_pedal_world = self._to_w(self.loc["kick_pedal"])
        self.hat_pedal_world = self._to_w(self.loc["hat_pedal"])

        self.crash_wobble = 0.0
        self.crash_vel = 0.0
        self.crash_flash = 0.0
        self.ride_wobble = 0.0
        self.ride_vel = 0.0
        self.ride_flash = 0.0
        self.snare_flash = 0.0
        self.tom_flash = [0.0, 0.0, 0.0]
        self.hihat_shimmer = 0.0

    def _to_w(self, local_pt: np.ndarray) -> np.ndarray:
        return (self.origin + self.R_kit @ local_pt).astype(F32)

    def strike(self, piece: str, strength: float = 1.0) -> None:
        s = float(max(0.0, min(1.5, strength)))
        if piece == "crash":
            self.crash_vel += 5.5 * s
            self.crash_flash = max(self.crash_flash, min(1.0, 0.75 * s))
        elif piece == "ride":
            self.ride_vel += 4.2 * s
            self.ride_flash = max(self.ride_flash, min(1.0, 0.65 * s))
        elif piece == "snare":
            self.snare_flash = max(self.snare_flash, min(1.0, 0.90 * s))
        elif piece == "tom_hi":
            self.tom_flash[0] = max(self.tom_flash[0], min(1.0, 0.85 * s))
        elif piece == "tom_mid":
            self.tom_flash[1] = max(self.tom_flash[1], min(1.0, 0.85 * s))
        elif piece == "tom_floor":
            self.tom_flash[2] = max(self.tom_flash[2], min(1.0, 0.85 * s))
        elif piece == "hihat":
            self.hihat_shimmer = max(self.hihat_shimmer, min(1.0, 0.75 * s))

    def step(self, dt: float) -> None:
        dt_c = min(0.05, max(0.0, float(dt)))
        self.crash_vel += (-52.0 * self.crash_wobble - 4.6 * self.crash_vel) * dt_c
        self.crash_wobble = max(-0.42, min(0.42, self.crash_wobble + self.crash_vel * dt_c))
        self.ride_vel += (-46.0 * self.ride_wobble - 5.2 * self.ride_vel) * dt_c
        self.ride_wobble = max(-0.34, min(0.34, self.ride_wobble + self.ride_vel * dt_c))
        decay_fast = math.exp(-dt_c * 11.5)
        decay_med = math.exp(-dt_c * 7.2)
        self.crash_flash *= decay_med
        self.ride_flash *= decay_med
        self.snare_flash *= decay_fast
        self.hihat_shimmer *= decay_fast
        self.tom_flash[0] *= decay_fast
        self.tom_flash[1] *= decay_fast
        self.tom_flash[2] *= decay_fast

    def pack_into(self, dyn_mp: _MeshPack, cym_mp: _MeshPack, look_key: str, kick_env: float, snare_env: float, hat_env: float, t: float) -> None:
        """Pack dynamic drums into dyn_mp and double-sided cymbals into cym_mp (zero redundant rasterize calls!)."""
        m = self._meshes[look_key]
        R_k = self.R_kit
        orig = self.origin

        def _xf(verts, lp, R_loc=None, s_xyz=None):
            v = verts * np.asarray(s_xyz, F32)[None, :] if s_xyz is not None else verts
            if R_loc is not None:
                v = v @ R_loc.T
            return ((v + lp[None, :]) @ R_k.T + orig[None, :]).astype(F32)

        # 1. Bass Kick Drum (flexing on kick_env, controlled brightness -> crisp crest!)
        vk, tk, ck, mk, ek = m["kick"]
        kf, ks = 1.0 + 0.082 * kick_env, 1.0 - 0.024 * kick_env
        dyn_mp.add_mesh(_xf(vk, self.loc["kick"], s_xyz=(kf, kf, ks)), tk, ck, mk, emissive=ek * F32(1.0 + 0.45 * kick_env))

        # 2. Vibrating Chrome Snare Drum (controlled emissive so snare head stays crisp instead of white blob!)
        vs, ts, cs, ms = m["snare"]
        sn_p = self.loc["snare"] + np.array([0.0, -0.020 * snare_env + 0.012 * snare_env * math.sin(t * 74.0), 0.0], F32)
        dyn_mp.add_mesh(_xf(vs, sn_p, R_loc=self._R_snare), ts, cs, ms, emissive=F32(0.18 * max(self.snare_flash, snare_env * 0.55)))

        # 3. Three Toms
        for i, (tname, trot) in enumerate(zip(("tom_hi", "tom_mid", "tom_floor"), self._R_toms)):
            vt, tt, ct, mt = m[tname]
            tfl = self.tom_flash[i]
            tp = self.loc[tname] + np.array([0.0, -0.020 * tfl, 0.0], F32)
            dyn_mp.add_mesh(_xf(vt, tp, R_loc=trot), tt, ct, mt, emissive=F32(0.18 * tfl))

        # 4. Double-sided brass Cymbals (Hi-hat bottom/top + Crash + Ride)
        vh, th_i, ch_c, mh = m["hihat"]
        hh_l = self.loc["hihat"]
        hh_open = 0.008 + 0.042 * hat_env
        hh_jit = 0.03 * self.hihat_shimmer * math.sin(t * 58.0)
        cym_mp.add_mesh(_xf(vh, hh_l + np.array([0.0, -0.010, 0.0], F32), R_loc=self._R_hh_bot), th_i, ch_c * F32(0.85), mh)
        cym_mp.add_mesh(_xf(vh, hh_l + np.array([0.0, hh_open, 0.0], F32), R_loc=rot_z(hh_jit)), th_i, ch_c, mh, emissive=F32(0.24 * max(self.hihat_shimmer, hat_env * 0.50)))

        vc, tc_i, cc, mc = m["crash"]
        R_cr = rot_euler(0.0, -0.14 + self.crash_wobble, 0.12 + 0.55 * self.crash_wobble)
        cym_mp.add_mesh(_xf(vc, self.loc["crash"], R_loc=R_cr), tc_i, cc, mc, emissive=F32(0.10 + 0.40 * self.crash_flash))

        vr, tr_i, cr_c, mr = m["ride"]
        R_rd = rot_euler(0.0, -0.15 + self.ride_wobble, -0.13 - 0.50 * self.ride_wobble)
        cym_mp.add_mesh(_xf(vr, self.loc["ride"], R_loc=R_rd), tr_i, cr_c, mr, emissive=F32(0.08 + 0.34 * self.ride_flash))

    def draw_impact_flashes(self, fb: FrameBuffer3D, cam: Camera3D, look: dict) -> None:
        """Specular snare & cymbal impact glints (batched splats)."""
        st = fb.get_stamper()
        if self.snare_flash > 0.14:
            sx, sy, sd, ok = cam.project(self.hit_targets["snare"])
            if bool(ok):
                r_px = cam.pixel_radius(0.095 + 0.065 * (1.0 - self.snare_flash), sd)
                st.soft_splat(fb, sx, sy, sd - F32(0.08), r_px, np.array([1.08, 0.84, 0.42], F32) * F32(self.snare_flash * 0.40), additive=True, mat_id=MAT_GLOW)
        for piece, fl in (("crash", self.crash_flash), ("ride", self.ride_flash), ("hihat", self.hihat_shimmer * 0.65)):
            if fl > 0.12:
                sx, sy, sd, ok = cam.project(self.hit_targets[piece])
                if bool(ok):
                    r_px = cam.pixel_radius(0.15 + 0.11 * fl, sd)
                    st.soft_splat(fb, sx, sy, sd - F32(0.06), r_px, look["cymbal_hi"] * F32(fl * 0.72), additive=True, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Batched Studio Props Renderer (Static Rig + Dynamic Moving Props in 2 Calls!)
# -----------------------------------------------------------------------------
class StudioProps3D:
    """Renders static studio hardware (1 call) and packs dynamic chair/metronome/score pages into dynamic drum batch!"""

    def __init__(self) -> None:
        self._R_stand = rot_y(STAND_YAW)
        self._R_desk = self._R_stand @ rot_x(-0.56)
        self._desk_c = STAND_POS + self._R_stand @ np.array([0.0, 1.14, 0.03], F32)
        self._page_quad_v = np.array([[-0.09, -0.12, 0.0], [0.09, -0.12, 0.0], [0.09, 0.12, 0.0], [-0.09, 0.12, 0.0]], F32)
        self._page_quad_t = np.array([[0, 1, 2], [0, 2, 3]], I32)
        self._page_quad_c = np.array([hex_rgb("#f2ead6"), hex_rgb("#e5dbc4")], F32)
        self._page_quad_m = np.array([MAT_TERRAIN, MAT_TERRAIN], U8)
        self._page_quad_e = np.array([hex_rgb("#f2ead6") * F32(0.12), hex_rgb("#e5dbc4") * F32(0.12)], F32)

    def draw_static_studio(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look_key: str,
        look: dict,
        light_dir: np.ndarray,
        light_col: np.ndarray,
        spot_gain: float,
    ) -> None:
        """ONE single rasterize_triangles call for overhead rig, ALL drum stands/throne, music stand & stool!"""
        vs, ts, cs, ms, es = _STATIC_STUDIO_MESHES[look_key]
        rasterize_triangles(
            fb, cam, vs, ts, cs, mat_ids=ms,
            light_dir=light_dir, light_col=light_col,
            amb_sky=look["amb_sky"], amb_gnd=look["amb_gnd"],
            emissive=es * F32(spot_gain), spec_strength=0.42,
        )
        # Overhead lamp lens halo splat
        lens_pos = SPOT_ORIGIN + np.array([0.0, -0.18, 0.0], F32)
        sx, sy, sd, ok = cam.project(lens_pos)
        if bool(ok):
            fb.get_stamper().soft_splat(
                fb, sx, sy, sd - F32(0.05),
                cam.pixel_radius(0.28, sd),
                look["spot_col"] * F32(0.95 * spot_gain),
                additive=True, mat_id=MAT_GLOW, depth_test=True,
            )

    def pack_dynamic_props(
        self,
        dyn_mp: _MeshPack,
        cym_mp: _MeshPack,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        flutter: float,
        chair_pos: np.ndarray,
        chair_R: np.ndarray,
        metro_pos: np.ndarray,
        metro_R: np.ndarray,
        metro_scale: float,
        beat_index: int,
        beat_phase: float,
        pg_pos: np.ndarray,
        pg_rot: np.ndarray,
        pg_life: np.ndarray,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Pack fluttering music pages, folding chair, ticking metronome + wand, and flying pages into batches!"""
        # 1. Fluttering ivory score pages on music stand
        for side in (-1.0, 1.0):
            R_pg = self._R_desk @ rot_y(side * (-0.08 - 0.14 * flutter))
            pg_c = self._desk_c + self._R_desk @ np.array([side * 0.118, 0.01, 0.018], F32)
            dyn_mp.add_pack_xf(_SCORE_PAGE_PACK, pg_c, R_pg)

        # 2. Folding Metal Chair (resting on floor OR hoisted dramatically overhead by Gemma!)
        dyn_mp.add_pack_xf(_CHAIR_PACK, chair_pos, chair_R)

        # 3. Walnut & Brass Pyramid Metronome + Swinging Glowing Pendulum Wand + Weight!
        dyn_mp.add_pack_xf(_METRONOME_PACK, metro_pos, metro_R, scale=metro_scale)
        sign = 1.0 if (beat_index % 2 == 0) else -1.0
        pend_ang = sign * math.cos(beat_phase * math.pi) * 0.50
        pivot = metro_pos + (metro_R @ np.array([0.0, 0.075 * metro_scale, 0.115 * metro_scale], F32))
        tip = pivot + (metro_R @ np.array([math.sin(pend_ang) * 0.36 * metro_scale, math.cos(pend_ang) * 0.36 * metro_scale, 0.012 * metro_scale], F32))
        weight = pivot + (metro_R @ np.array([math.sin(pend_ang) * 0.25 * metro_scale, math.cos(pend_ang) * 0.25 * metro_scale, 0.016 * metro_scale], F32))
        is_downbeat = (beat_index % 4 == 0) and (beat_phase < 0.25)
        tick_flash = max(0.0, 1.0 - beat_phase * 5.0)
        if look["wall_style"] == "acoustic":
            led_col = np.array([0.28, 0.96, 1.00], F32) if not is_downbeat else np.array([1.00, 0.50, 0.26], F32)
        else:
            led_col = np.array([1.00, 0.80, 0.26], F32) if not is_downbeat else np.array([1.00, 0.34, 0.20], F32)
        dyn_mp.add_tube(pivot, tip, 0.011 * metro_scale, np.array([1.0, 0.95, 0.78], F32), mat=MAT_GLOW, emissive=0.65)
        dyn_mp.add_cylinder(float(weight[0]), float(weight[1]), float(weight[2]), 0.036 * metro_scale, 0.042 * metro_scale, n_seg=6, shell_col=led_col, top_col=led_col, mat=MAT_GLOW, emissive=0.65 + 0.55 * tick_flash)

        # 4. Loose tumbling 3D ivory sheet-music pages blown off the stand (double-sided -> cym_mp!)
        alive_pg = np.flatnonzero(pg_life > F32(0.0))
        for i in alive_pg.tolist():
            r = pg_rot[i]
            Rp = rot_euler(float(r[0]), float(r[1]), float(r[2]))
            vp = (self._page_quad_v @ Rp.T + pg_pos[i][None, :]).astype(F32)
            cym_mp.add_mesh(vp, self._page_quad_t, self._page_quad_c, self._page_quad_m, emissive=self._page_quad_e)

        return weight, tick_flash, led_col

    def draw_volumetric_spotlight(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        spot_gain: float,
        energy: float,
        mode: str,
    ) -> None:
        """Lush chiaroscuro overhead volumetric spotlight cone (dramatic backlit shaft!)."""
        base_int = (0.24 if mode == "blocks" else 0.135) * spot_gain * (0.92 + 0.16 * energy)
        draw_volumetric_beam_3d(
            fb, cam,
            SPOT_ORIGIN + np.array([0.0, -0.14, -0.10], F32),
            SPOT_TARGET + np.array([0.0, -0.05, -0.24], F32),
            r_start=0.22,
            r_end=2.35,
            color=look["beam_col"],
            intensity=base_int,
            mat_id=MAT_GLOW,
            depth_fade=True,
        )
        draw_volumetric_beam_3d(
            fb, cam,
            SPOT_ORIGIN + np.array([0.0, -0.14, -0.10], F32),
            SPOT_TARGET + np.array([-0.14, 0.55, -0.48], F32),
            r_start=0.14,
            r_end=1.12,
            color=look["spot_col"],
            intensity=base_int * 0.58,
            mat_id=MAT_GLOW,
            depth_fade=True,
        )


# -----------------------------------------------------------------------------
# Ultra-Fast Batched 3D Actor Rig for Smug Gemma-chan & Stick-Body Claude!
# -----------------------------------------------------------------------------
def _init_whiplash_templates():
    # 6-sided tapered tube
    n_t = 6
    ang = np.linspace(0.0, math.tau, n_t, endpoint=False, dtype=F32)
    t_ca, t_sa = np.cos(ang), np.sin(ang)
    t_tris = []
    for i in range(n_t):
        j = (i + 1) % n_t
        t_tris.extend(([i, n_t + i, n_t + j], [i, n_t + j, j]))

    # Smooth 8-segment sphere (26v/48t) for Gemma's beret, shoes, collar, bow & hands!
    s_verts = [[0.0, -1.0, 0.0]]
    for lat in (-0.52, 0.0, 0.52):
        rr = math.sqrt(max(1.0 - lat * lat, 0.0))
        for k in range(8):
            a = k * (math.tau / 8.0)
            s_verts.append([math.cos(a) * rr, lat, math.sin(a) * rr])
    s_verts.append([0.0, 1.0, 0.0])
    s_tris = []
    for k in range(8):
        kn = (k + 1) % 8
        s_tris.append([0, 1 + k, 1 + kn])
        s_tris.append([1 + k, 9 + k, 9 + kn])
        s_tris.append([1 + k, 9 + kn, 1 + kn])
        s_tris.append([9 + k, 17 + k, 17 + kn])
        s_tris.append([9 + k, 17 + kn, 9 + kn])
        s_tris.append([25, 17 + kn, 17 + k])

    # 12-pleat A-line skirt with crisp white hem stripe
    n_sk = 12
    sk_ang = np.linspace(0.0, math.tau, n_sk, endpoint=False, dtype=F32)
    sk_ca, sk_sa = np.cos(sk_ang), np.sin(sk_ang)
    sk_v = []
    for y_r, r_base in ((0.0, 1.0), (0.14, 0.93), (1.0, 0.48)):
        for i in range(n_sk):
            pl = 1.0 + (0.068 if (i & 1) == 0 else -0.048) * (1.0 - 0.65 * y_r)
            sk_v.append([float(sk_ca[i] * r_base * pl), y_r, float(sk_sa[i] * r_base * pl)])
    sk_t, sk_kind = [], []
    for i in range(n_sk):
        j = (i + 1) % n_sk
        sk_t.extend(([i, n_sk + i, n_sk + j], [i, n_sk + j, j]))
        sk_kind.extend((0, 0))
        b = n_sk
        sk_t.extend(([b + i, b + n_sk + i, b + n_sk + j], [b + i, b + n_sk + j, b + j]))
        pk = 1 if (i & 1) == 0 else 2
        sk_kind.extend((pk, pk))

    # Official 11-ray Claude starburst distribution (rays=11, seed=5, rotation=0.35)
    rs = np.random.default_rng(5)
    c_ang = (np.arange(11) / 11.0 * math.tau + rs.uniform(-0.12, 0.12, 11) + 0.35).astype(F32)
    c_len = rs.uniform(0.82, 1.02, 11).astype(F32)
    c_ph = rs.uniform(0.0, math.tau, 11).astype(F32)
    c_ztilt = np.array([((-1) ** i) * 0.24 for i in range(11)], F32)

    return (
        (t_ca, t_sa, np.asarray(t_tris, I32)),
        (np.asarray(s_verts, F32), np.asarray(s_tris, I32)),
        (np.asarray(sk_v, F32), np.asarray(sk_t, I32), np.asarray(sk_kind, I32)),
        (c_ang, c_len, c_ph, c_ztilt),
    )


_W_TUBE, _W_SPH, _W_SKIRT, _CLAUDE_RAYS = _init_whiplash_templates()

# Cached crisp analytic face shaders (zero per-frame closures!)
_GEMMA_HEAD_CACHE: dict[str, object] = {}
_CLAUDE_FACE_CACHE: dict[str, object] = {}
_W_G_BADGE_SHADER = None


def _get_w_g_badge_shader():
    global _W_G_BADGE_SHADER
    if _W_G_BADGE_SHADER is not None:
        return _W_G_BADGE_SHADER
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
            em[m_r | m_y | m_g | m_b] = out[m_r | m_y | m_g | m_b] * F32(0.24)
        return out, em

    _W_G_BADGE_SHADER = surface_fn
    return surface_fn


def _get_gemma_head_shader(expr: str):
    fn = _GEMMA_HEAD_CACHE.get(expr)
    if fn is not None:
        return fn
    hair, hair_hi, hair_sh = GEMMA["hair"], GEMMA["hair_hi"], GEMMA["hair_sh"]
    skin, skin_sh, blush = GEMMA["skin"], GEMMA["skin_sh"], GEMMA["blush"]
    eye_dark, eye_hi, eye_lo, white = GEMMA["eye_dark"], GEMMA["eye_hi"], GEMMA["eye_lo"], GEMMA["white"]
    mouth_col, mouth_deep, mouth_smug = GEMMA["mouth"], GEMMA["mouth_deep"], GEMMA["mouth_smug"]
    ex_k = expr

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)

        chin = np.clip((-ly - F32(0.38)) * F32(1.5), F32(0.0), F32(0.45))
        out[:] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]

        bangs_y = (
            F32(0.14)
            + F32(0.055) * np.exp(-((lx * F32(7.0)) ** 2))
            + F32(0.055) * np.cos(lx * F32(9.2))
            - F32(0.05) * (lx * lx)
        )
        side_lock_x = F32(0.66) - F32(0.10) * np.maximum(-ly, F32(0.0))
        is_hair = (
            (lz < F32(0.24))
            | (ly > bangs_y)
            | ((np.abs(lx) > side_lock_x) & (lz < F32(0.75)) & (ly > F32(-0.72)))
        )
        if is_hair.any():
            hi = np.nonzero(is_hair)[0]
            lxh, lyh = lx[hi], ly[hi]
            ring = np.exp(-((lyh - F32(0.38)) * F32(4.5)) ** 2) * F32(0.55)
            low_sh = np.clip((-lyh - F32(0.04)) * F32(1.4), F32(0.0), F32(0.55))
            hc = hair * (F32(1.0) - low_sh[:, None]) + hair_sh * low_sh[:, None]
            hc = hc * (F32(1.0) - ring[:, None]) + hair_hi * ring[:, None]
            out[hi] = hc

        face = (~is_hair) & (lz > F32(0.28))
        fi = np.flatnonzero(face)
        if len(fi) == 0:
            return out, em

        lxf, lyf = lx[fi], ly[fi]
        fout = out[fi]
        fem = em[fi]

        b_l = ((lxf + F32(0.42)) * F32(6.2)) ** 2 + ((lyf + F32(0.24)) * F32(10.0)) ** 2
        b_r = ((lxf - F32(0.42)) * F32(6.2)) ** 2 + ((lyf + F32(0.24)) * F32(10.0)) ** 2
        bw = np.exp(-np.minimum(b_l, b_r) * F32(1.4)) * F32(0.56)
        fout = fout * (F32(1.0) - bw[:, None]) + blush * bw[:, None]

        # Iconic half-lidded smug sky-blue eyes with dark lashes & wink/happy arcs!
        for side_x in (-0.30, 0.30):
            ex = lxf - F32(side_x)
            ey = lyf + F32(0.05)
            if ex_k == "happy" or (ex_k == "wink" and side_x > 0.0):
                arc = (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(0.05) - F32(2.2) * ex * ex)) < F32(0.044))
                fout[arc] = eye_dark
            else:
                ew, eh, lid_y = F32(0.185), F32(0.135), F32(0.052)
                in_eye = (((ex / ew) ** 2 + (ey / eh) ** 2) < F32(1.08)) & (ey < lid_y)
                if in_eye.any():
                    fout[in_eye] = white
                    iris = in_eye & (((ex / F32(0.120)) ** 2 + ((ey + F32(0.01)) / F32(0.125)) ** 2) < F32(1.0))
                    if iris.any():
                        gt = np.clip((ey[iris] + F32(0.12)) * F32(4.5), F32(0.0), F32(1.0))[:, None]
                        ic = eye_hi * (F32(1.0) - gt * F32(0.70)) + eye_lo * (gt * F32(0.70))
                        pupil = iris & (((ex / F32(0.052)) ** 2 + ((ey + F32(0.005)) / F32(0.056)) ** 2) < F32(1.0))
                        fout[iris] = ic
                        fout[pupil] = eye_dark
                        fem[iris] = eye_hi * F32(0.22)
                    spark = in_eye & (((ex + F32(0.048)) ** 2 + (ey - F32(0.015)) ** 2) < F32(0.044 ** 2))
                    fout[spark] = white
                    fem[spark] = white * F32(0.28)
                lash = (np.abs(ex) < F32(0.205)) & (ey >= lid_y - F32(0.025)) & (ey <= lid_y + F32(0.048))
                fout[lash] = eye_dark

        # Cheeky smug grin / teasing open laugh!
        mx = lxf
        my = lyf + F32(0.34)
        if ex_k in ("tease", "happy"):
            in_m = ((mx / F32(0.135)) ** 2 + (my / F32(0.095)) ** 2) < F32(1.0)
            if in_m.any():
                fout[in_m] = mouth_col
                fout[in_m & (my > F32(0.01))] = mouth_deep
        else:
            s_curve = F32(0.048) * (mx / F32(0.13)) ** 2 + F32(0.020) * (mx / F32(0.13)) - F32(0.014)
            m_line = (np.abs(mx) < F32(0.135)) & (np.abs(my - s_curve) < F32(0.030))
            fout[m_line] = mouth_smug
        out[fi] = fout
        em[fi] = fem
        return out, em

    _GEMMA_HEAD_CACHE[expr] = surface_fn
    return surface_fn


def _get_claude_face_shader(expr: str):
    """Crisp dark-espresso mascot face on Claude's warm peach-terracotta core (ZERO white blowout!)."""
    fn = _CLAUDE_FACE_CACHE.get(expr)
    if fn is not None:
        return fn
    # Richer warm apricot-terracotta core so Claude stays iconic warm terracotta under overhead spotlight!
    core = hex_rgb("#eea884")
    core_edge = CLAUDE["color"]
    dark = hex_rgb("#22100a")
    w = hex_rgb("#fff6ee")
    ex_k = expr

    def surface_fn(lx: np.ndarray, ly: np.ndarray, lz: np.ndarray, col: np.ndarray):
        n = len(lx)
        rim = np.clip(F32(1.0) - np.maximum(lz, F32(0.0)), F32(0.0), F32(1.0)) ** F32(1.5)
        out = core * (F32(1.0) - rim[:, None] * F32(0.56)) + core_edge * (rim[:, None] * F32(0.56))
        em = np.zeros((n, 3), F32)
        fi = np.flatnonzero(lz > F32(0.32))
        if len(fi) == 0:
            return out, em

        lxf, lyf = lx[fi], ly[fi]
        fout = out[fi]

        for sx in (-0.34, 0.34):
            ex = lxf - F32(sx)
            ey = lyf - F32(0.08)
            if ex_k == "happy":
                arc = (np.abs(ex) < F32(0.19)) & (np.abs(ey - (F32(0.06) - F32(2.4) * ex * ex)) < F32(0.060))
                fout[arc] = dark
            elif ex_k == "sweat":
                sgn = F32(1.0) if sx < 0 else F32(-1.0)
                line_hi = np.abs(ey - (F32(0.01) - F32(0.75) * sgn * ex)) < F32(0.056)
                line_lo = np.abs(ey - (F32(-0.01) + F32(0.75) * sgn * ex)) < F32(0.056)
                fout[(np.abs(ex) < F32(0.18)) & (line_hi | line_lo)] = dark
            elif ex_k == "panic":
                r2 = (ex / F32(0.20)) ** 2 + (ey / F32(0.22)) ** 2
                fout[r2 < F32(1.0)] = w
                rim_e = (r2 >= F32(0.58)) & (r2 < F32(1.08))
                pin = r2 < F32(0.22)
                fout[rim_e | pin] = dark
            else:
                r2 = (ex / F32(0.145)) ** 2 + (ey / F32(0.175)) ** 2
                eye = r2 < F32(1.0)
                brow = (np.abs(ex) < F32(0.20)) & (np.abs(ey - (F32(0.19) - F32(0.55) * (F32(sx) / F32(0.34)) * ex)) < F32(0.052))
                fout[brow | eye] = dark
                sp = eye & (((ex + F32(0.045)) ** 2 + (ey - F32(0.055)) ** 2) < F32(0.050 ** 2))
                fout[sp] = w

        mx = lxf
        my = lyf + F32(0.28)
        if ex_k == "panic":
            fout[((mx / F32(0.175)) ** 2 + (my / F32(0.195)) ** 2) < F32(1.0)] = dark
        elif ex_k == "sweat":
            fout[(np.abs(mx) < F32(0.24)) & (np.abs(my - F32(0.050) * np.sin(mx * F32(28.0))) < F32(0.048))] = dark
        elif ex_k == "focused":
            fout[(np.abs(mx) < F32(0.20)) & (np.abs(my) < F32(0.048))] = dark
        else:
            fout[(np.abs(mx) < F32(0.19)) & (np.abs(my - F32(0.05) * (mx / F32(0.18)) ** 2 + F32(0.02)) < F32(0.048))] = dark
        out[fi] = fout
        return out, em

    _CLAUDE_FACE_CACHE[expr] = surface_fn
    return surface_fn


class WhiplashActors3D:
    """Ultra-fast batched 3D character renderer for both Gemma-chan & Stick-Body Claude!

    Combines BOTH actors' articulated limbs, walking stride, 2-bone IK drumming sticks,
    11-ray terracotta starburst, pleated sailor outfit, flowing hair & beret into ONE
    single `rasterize_triangles` call + 3 crisp analytic ellipsoids (Gemma head, G badge, Claude face)!
    """

    def __init__(self) -> None:
        self._p0: list = []
        self._p1: list = []
        self._r0: list[float] = []
        self._r1: list[float] = []
        self._c0: list = []
        self._c1: list = []
        self._tm: list[int] = []
        self._te: list[float] = []

        self._sc: list = []
        self._sr: list[tuple[float, float, float]] = []
        self._sR: list[np.ndarray] = []
        self._scol: list = []
        self._sm: list[int] = []
        self._se: list[float] = []

        self._sk_v: list[np.ndarray] = []
        self._sk_t: list[np.ndarray] = []
        self._sk_c: list[np.ndarray] = []
        self._sk_m: list[np.ndarray] = []
        self._sk_e: list[np.ndarray] = []

        self._gemma_head = None
        self._gemma_badge = None
        self._claude_core = None

    def begin(self) -> None:
        self._p0.clear(); self._p1.clear(); self._r0.clear(); self._r1.clear()
        self._c0.clear(); self._c1.clear(); self._tm.clear(); self._te.clear()
        self._sc.clear(); self._sr.clear(); self._sR.clear(); self._scol.clear()
        self._sm.clear(); self._se.clear()
        self._sk_v.clear(); self._sk_t.clear(); self._sk_c.clear(); self._sk_m.clear(); self._sk_e.clear()
        self._gemma_head = None
        self._gemma_badge = None
        self._claude_core = None

    def _tube(self, a, b, r0: float, r1: float, c0, c1=None, mat: int = MAT_CHAR, em: float = 0.0) -> None:
        self._p0.append(a); self._p1.append(b)
        self._r0.append(r0); self._r1.append(r1)
        self._c0.append(c0); self._c1.append(c0 if c1 is None else c1)
        self._tm.append(mat); self._te.append(em)

    def _sph(self, c, rad, R: np.ndarray, col, mat: int = MAT_CHAR, em: float = 0.0) -> None:
        self._sc.append(c)
        self._sr.append((rad, rad, rad) if isinstance(rad, (int, float)) else rad)
        self._sR.append(R); self._scol.append(col); self._sm.append(mat); self._se.append(em)

    def add_claude(
        self,
        pos: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float,
        expr: str,
        pulse: float,
        energy: float,
        t: float,
        left_tip_world: np.ndarray,
        right_tip_world: np.ndarray,
        left_strike: float,
        right_strike: float,
        kick_env: float,
        hat_env: float,
        overdrive: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Add seated stick-body Claude + 11 terracotta rays + IK drumsticks hitting exact drumheads!"""
        sc = float(scale)
        R = rot_euler(yaw, pitch, roll)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        r00, r01, r02 = float(R[0, 0]) * sc, float(R[0, 1]) * sc, float(R[0, 2]) * sc
        r10, r11, r12 = float(R[1, 0]) * sc, float(R[1, 1]) * sc, float(R[1, 2]) * sc
        r20, r21, r22 = float(R[2, 0]) * sc, float(R[2, 1]) * sc, float(R[2, 2]) * sc

        def xf(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (
                px + r00 * lx + r01 * ly + r02 * lz,
                py + r10 * lx + r11 * ly + r12 * lz,
                pz + r20 * lx + r21 * ly + r22 * lz,
            )

        head_y = 1.06
        pelvis_y = 0.48
        sh_y = head_y - 0.28
        head_sc = sc * 0.76
        breathe = 1.0 + 0.04 * math.sin(t * 2.4) + 0.08 * pulse
        spin = 0.34 * t + 0.22 * math.sin(t * 0.7)

        # Spine, pelvis & shoulder bar
        self._tube(xf(0.0, pelvis_y, 0.0), xf(0.0, head_y - 0.12, 0.0), 0.042 * sc, 0.036 * sc, CLAUDE["stick"], CLAUDE["stick_hi"])
        self._tube(xf(-0.10, pelvis_y, 0.01), xf(0.10, pelvis_y, 0.01), 0.035 * sc, 0.035 * sc, CLAUDE["stick"])
        self._tube(xf(-0.145, sh_y, 0.0), xf(0.145, sh_y, 0.0), 0.034 * sc, 0.034 * sc, CLAUDE["stick"])

        # Pumping seated stick legs on kick & hi-hat pedals!
        for side in (-1.0, 1.0):
            pump = (0.10 * kick_env) if side > 0 else (0.06 * hat_env + 0.02 * math.sin(t * 9.0))
            hip = xf(side * 0.10, pelvis_y, 0.02)
            knee = xf(side * 0.18, pelvis_y + 0.03 + pump * 0.4, 0.30)
            foot = xf(side * 0.18, 0.07 + pump, 0.36)
            self._tube(hip, knee, 0.036 * sc, 0.034 * sc, CLAUDE["stick"])
            self._tube(knee, foot, 0.032 * sc, 0.030 * sc, CLAUDE["stick"])
            self._sph(xf(side * 0.18, 0.05 + pump, 0.41), (0.044 * sc, 0.032 * sc, 0.070 * sc), R, CLAUDE["edge"])

        # Articulated stick arms + real 3D wooden drumsticks hitting exact drumhead targets!
        stick_tips_out = []
        for side, tgt_w, stk in ((-1.0, left_tip_world, left_strike), (1.0, right_tip_world, right_strike)):
            sh = np.asarray(xf(side * 0.145, sh_y, 0.0), F32)
            # Lift tip cleanly during windup (stk 0=on drumhead, 1=high windup!)
            lift = (stk * stk) * 0.34
            tip_w = tgt_w + np.array([0.0, lift, 0.0], F32)
            # Position hand ~0.34m back from drumstick tip toward shoulder for crisp visible stick swing!
            to_sh = sh - tip_w
            dn = max(float(np.linalg.norm(to_sh)), 1e-4)
            u_back = to_sh / F32(dn)
            hand_w = tip_w + u_back * F32(0.36 * sc) + np.array([side * 0.04, 0.06 + 0.10 * stk, -0.04], F32)
            # Elbow bends naturally outward & slightly downward
            elb_w = (sh + hand_w) * F32(0.5) + R @ np.array([side * 0.14 * sc, -0.06 * sc + 0.08 * stk * sc, 0.04 * sc], F32)
            self._tube(sh, elb_w, 0.032 * sc, 0.029 * sc, CLAUDE["stick"], CLAUDE["stick_hi"])
            self._tube(elb_w, hand_w, 0.028 * sc, 0.026 * sc, CLAUDE["stick_hi"], CLAUDE["edge"])
            self._sph(hand_w, 0.040 * sc, R, CLAUDE["color"], em=0.14)
            # Tapered wooden drumstick from butt through hand to actual impact tip!
            s_dir = tip_w - hand_w
            butt_w = hand_w - s_dir * F32(0.24)
            self._tube(butt_w, tip_w, 0.017 * sc, 0.010 * sc, CLAUDE["wood"], CLAUDE["wood_tip"], mat=MAT_WOOD, em=0.10)
            self._sph(tip_w, 0.018 * sc, R, CLAUDE["wood_tip"], mat=MAT_GLOW, em=0.22)
            stick_tips_out.append(tip_w)

        # Eleven sculpted 3D terracotta starburst rays (warm saturated terracotta, ZERO white blowout!)
        cen = np.asarray(xf(0.0, head_y, 0.0), F32)
        core_r = 0.245 * head_sc * breathe
        c_ang, c_len, c_ph, c_ztilt = _CLAUDE_RAYS
        c_sp, s_sp = math.cos(spin), math.sin(spin)
        ray_em = 0.22 + 0.12 * energy + 0.10 * pulse
        for i in range(11):
            a = float(c_ang[i])
            ca, sa = math.cos(a), math.sin(a)
            lx = ca * c_sp - sa * s_sp
            ly = ca * s_sp + sa * c_sp
            lz = float(c_ztilt[i])
            inv_n = 1.0 / math.sqrt(lx * lx + ly * ly + lz * lz)
            lx *= inv_n; ly *= inv_n; lz *= inv_n
            ray_l = float(c_len[i]) * 0.62 * head_sc * breathe * (1.0 + 0.055 * math.sin(t * 5.0 + float(c_ph[i])))
            d_w = R @ np.array([lx, ly, lz], F32)
            p_in = cen + d_w * F32(core_r * 0.60)
            p_out = cen + d_w * F32(ray_l)
            self._tube(p_in, p_out, 0.072 * head_sc * breathe, 0.022 * head_sc, CLAUDE["color"], CLAUDE["edge"], mat=MAT_CHAR, em=ray_em)

        self._claude_core = (cen, core_r, R, expr, 0.12 + 0.06 * energy)
        return stick_tips_out[0], stick_tips_out[1]

    def add_gemma(
        self,
        pos: np.ndarray,
        yaw: float,
        pitch: float,
        roll: float,
        scale: float,
        state: str,
        expr: str,
        walk_phase: float,
        walk_speed: float,
        head_bob: float,
        hair_sway: float,
        beat_idx: int,
        beat_ph: float,
        bar_idx: int,
        t: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Add reference-accurate smug conductor Gemma-chan with real walking stride & exact prop-aligned hands!"""
        sc = float(scale)
        R = rot_euler(yaw, pitch, roll)
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        r00, r01, r02 = float(R[0, 0]) * sc, float(R[0, 1]) * sc, float(R[0, 2]) * sc
        r10, r11, r12 = float(R[1, 0]) * sc, float(R[1, 1]) * sc, float(R[1, 2]) * sc
        r20, r21, r22 = float(R[2, 0]) * sc, float(R[2, 1]) * sc, float(R[2, 2]) * sc

        def xf(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (
                px + r00 * lx + r01 * ly + r02 * lz,
                py + r10 * lx + r11 * ly + r12 * lz,
                pz + r20 * lx + r21 * ly + r22 * lz,
            )

        # Walking bounce or beat-synced sassy knee bend!
        w_amp = min(1.0, walk_speed * 0.55)
        y_off = abs(math.sin(walk_phase)) * 0.035 * w_amp
        head_y = 1.43 + y_off + head_bob

        # 1. Articulated White-Tights Legs & Mary Jane Shoes (REAL walking stride when pacing!)
        stance_w = 0.115 if state in ("chair_hoist", "lean_glare") else 0.098
        for side in (-1.0, 1.0):
            stride = math.sin(walk_phase + (0.0 if side < 0 else math.pi)) * 0.16 * w_amp
            lift = max(0.0, math.cos(walk_phase + (0.0 if side < 0 else math.pi))) * 0.07 * w_amp
            hip = xf(side * stance_w, 0.68 + y_off, 0.0)
            knee = xf(side * (stance_w + 0.008), 0.36 + y_off + lift * 0.5, 0.03 + stride * 0.55)
            ank = xf(side * (stance_w + 0.010), 0.08 + lift, 0.01 + stride)
            self._tube(hip, knee, 0.062 * sc, 0.052 * sc, GEMMA["tights"], GEMMA["tights_sh"])
            self._tube(knee, ank, 0.050 * sc, 0.042 * sc, GEMMA["tights"], GEMMA["tights_sh"])
            self._sph(xf(side * (stance_w + 0.010), 0.048 + lift, 0.065 + stride), (0.056 * sc, 0.045 * sc, 0.095 * sc), R, GEMMA["shoe"])

        # 2. Pleated Navy A-Line Suspender Skirt + Crisp White Hem Stripe
        sk_v, sk_t, sk_kind = _W_SKIRT
        v = sk_v.copy()
        y_u = v[:, 1]
        r_ratio = (F32(0.295) * (F32(1.0) - y_u) + F32(0.140) * y_u) / (F32(1.0) - F32(0.52) * y_u)
        v[:, 0] *= r_ratio * F32(sc)
        v[:, 2] *= r_ratio * F32(sc)
        v[:, 1] = (F32(0.56 + y_off) + y_u * F32(0.40)) * F32(sc)
        self._sk_v.append((v @ R.T + pos[None, :]).astype(F32))
        self._sk_t.append(sk_t)
        self._sk_c.append(np.stack((GEMMA["white"], GEMMA["beret"], GEMMA["navy_dark"]), axis=0)[sk_kind])
        self._sk_m.append(np.full(len(sk_t), MAT_CHAR, U8))
        self._sk_e.append(np.zeros((len(sk_t), 3), F32))

        # 3. White Sailor Blouse, Navy Collar Cape, Twin Suspenders + Gold Buttons, Big Navy Bow!
        self._tube(xf(0.0, 0.96 + y_off, 0.0), xf(0.0, 1.19 + y_off, 0.0), 0.132 * sc, 0.148 * sc, GEMMA["white"], GEMMA["collar_sh"])
        self._sph(xf(0.0, 1.19 + y_off, -0.02), (0.188 * sc, 0.058 * sc, 0.155 * sc), R, GEMMA["beret"])
        self._sph(xf(0.0, 1.20 + y_off, 0.00), (0.168 * sc, 0.052 * sc, 0.138 * sc), R, GEMMA["white"])
        for sx in (-0.078, 0.078):
            self._tube(xf(sx, 0.95 + y_off, 0.120), xf(sx * 1.15, 1.19 + y_off, 0.106), 0.020 * sc, 0.019 * sc, GEMMA["navy_dark"])
            self._sph(xf(sx, 0.94 + y_off, 0.145), 0.025 * sc, R, GEMMA["gold"], mat=MAT_GLOW, em=0.28)
        # Sculpted 3D sailor bow + twin tails
        self._sph(xf(0.0, 1.115 + y_off, 0.152), (0.040 * sc, 0.036 * sc, 0.034 * sc), R, GEMMA["navy_dark"])
        for sx in (-1.0, 1.0):
            self._sph(xf(sx * 0.068, 1.125 + y_off, 0.156), (0.066 * sc, 0.045 * sc, 0.030 * sc), R, GEMMA["beret"])
            self._tube(xf(sx * 0.018, 1.10 + y_off, 0.154), xf(sx * 0.044, 1.01 + y_off, 0.156), 0.022 * sc, 0.018 * sc, GEMMA["navy_dark"])
        self._tube(xf(0.0, 1.19 + y_off, 0.0), xf(0.0, head_y - 0.14, 0.0), 0.052 * sc, 0.048 * sc, GEMMA["skin_sh"])

        # 4. Expressive State-Specific Puffy Sailor Sleeves & Hands (exact prop grip!)
        sh_l = xf(-0.175, 1.16 + y_off, 0.0)
        sh_r = xf(0.175, 1.16 + y_off, 0.0)
        pt_l = pt_r = False

        if state == "point_count":
            bob = 0.025 * math.sin(t * 5.0)
            wag = 0.050 * math.sin(t * 7.8)
            el_l = xf(-0.30, 0.99 + y_off, 0.06)
            hn_l = xf(-0.28, 1.15 + y_off + bob, 0.19)
            el_r = xf(0.38, 1.31 + y_off + wag * 0.4, 0.10)
            hn_r = xf(0.57, 1.52 + y_off + wag, 0.20)
            pt_r = True
        elif state == "lean_glare":
            el_l = xf(-0.35, 1.02 + y_off, 0.02)
            hn_l = xf(-0.17, 0.92 + y_off, 0.09)
            el_r = xf(0.35, 1.02 + y_off, 0.02)
            hn_r = xf(0.17, 0.92 + y_off, 0.09)
        elif state == "pace_stalk":
            if beat_idx % 4 == 0:
                el_l = xf(-0.35, 1.02 + y_off, 0.02)
                hn_l = xf(-0.17, 0.92 + y_off, 0.09)
                wag = 0.04 * math.sin(t * 7.5)
                el_r = xf(0.38, 1.31 + y_off, 0.10)
                hn_r = xf(0.56, 1.50 + y_off + wag, 0.20)
                pt_r = True
            else:
                sw = 0.14 * math.sin(walk_phase)
                el_l = xf(-0.25, 0.96 + y_off, 0.05 + sw)
                hn_l = xf(-0.24, 0.78 + y_off, 0.14 + sw * 1.4)
                el_r = xf(0.25, 0.96 + y_off, 0.05 - sw)
                hn_r = xf(0.24, 0.78 + y_off, 0.14 - sw * 1.4)
        elif state == "beat_clap":
            if (bar_idx % 2) == 0:
                gap = 0.02 + 0.13 * (0.5 + 0.5 * math.sin(beat_ph * math.tau))
                el_l = xf(-0.26, 1.02 + y_off, 0.16)
                hn_l = xf(-gap, 1.08 + y_off, 0.32)
                el_r = xf(0.26, 1.02 + y_off, 0.16)
                hn_r = xf(gap, 1.08 + y_off, 0.32)
            else:
                sw_x = 0.12 * math.sin(t * 8.0)
                sw_y = 0.14 * math.cos(t * 8.0)
                el_l = xf(-0.32, 1.18 + y_off + sw_y * 0.4, 0.16)
                hn_l = xf(-0.40 + sw_x, 1.34 + y_off + sw_y, 0.32)
                el_r = xf(0.32, 1.18 + y_off + sw_y * 0.4, 0.16)
                hn_r = xf(0.40 + sw_x, 1.34 + y_off + sw_y, 0.32)
                pt_l = pt_r = True
        elif state == "metronome_shove":
            # Left hand holds metronome cleanly forward-center (clear of ride cymbal); right hand conducts with baton!
            el_l = xf(-0.24, 1.00 + y_off, 0.22)
            hn_l = xf(-0.14, 1.00 + y_off + 0.03 * math.sin(beat_ph * math.tau), 0.42)
            wag = 0.045 * math.sin(t * 8.0)
            el_r = xf(0.36, 1.30 + y_off, 0.10)
            hn_r = xf(0.52, 1.48 + y_off + wag, 0.20)
            pt_r = True
        elif state == "chair_hoist":
            # Both elbows flared out cleanly framing beret while hands grip hoisted steel chair rails!
            shk = 0.040 * math.sin(t * 14.0)
            el_l = xf(-0.37, 1.38 + y_off + shk, 0.08)
            hn_l = xf(-0.22, 1.62 + y_off + shk, 0.16)
            el_r = xf(0.37, 1.38 + y_off - shk, 0.08)
            hn_r = xf(0.22, 1.62 + y_off - shk, 0.16)
        else:  # impressed_nod
            sw = 0.10 * math.sin(t * 7.5)
            el_l = xf(-0.35, 1.02 + y_off, 0.02)
            hn_l = xf(-0.17, 0.92 + y_off, 0.09)
            el_r = xf(0.34, 1.26 + y_off, 0.12)
            hn_r = xf(0.40 + sw, 1.48 + y_off, 0.21)
            pt_r = True

        hand_worlds = []
        baton_r = state in ("point_count", "metronome_shove", "impressed_nod") or (state == "pace_stalk" and beat_idx % 4 == 0)
        for idx_arm, (sh_w, el_w, hn_w, is_pt) in enumerate(((sh_l, el_l, hn_l, pt_l), (sh_r, el_r, hn_r, pt_r))):
            sh_v = np.asarray(sh_w, F32)
            el_v = np.asarray(el_w, F32)
            hn_v = np.asarray(hn_w, F32)
            # Crisp puffy white short sailor sleeve + deep navy cuff + slender warm skin forearm!
            cuff_a = sh_v + (el_v - sh_v) * F32(0.76)
            self._tube(sh_v, cuff_a, 0.056 * sc, 0.062 * sc, GEMMA["white"], GEMMA["collar_sh"])
            self._tube(cuff_a, el_v, 0.060 * sc, 0.048 * sc, GEMMA["beret"], GEMMA["navy_dark"])
            self._tube(el_v, hn_v, 0.039 * sc, 0.031 * sc, GEMMA["skin"], GEMMA["skin_sh"])
            self._sph(hn_v, 0.040 * sc, R, GEMMA["skin"])
            if idx_arm == 1 and baton_r:
                # Gleaming Fletcher-style ivory conductor's baton sweeping on the beat!
                fd = hn_v - el_v
                fn = max(float(np.linalg.norm(fd)), 1e-4)
                b_dir = fd / F32(fn)
                grip_b = hn_v - b_dir * F32(0.045 * sc)
                grip_f = hn_v + b_dir * F32(0.055 * sc)
                b_tip = hn_v + b_dir * F32(0.39 * sc)
                self._tube(grip_b, grip_f, 0.020 * sc, 0.018 * sc, _BATON_GRIP_A, _BATON_GRIP_B, mat=MAT_WOOD)
                self._tube(grip_f, b_tip, 0.013 * sc, 0.007 * sc, _BATON_WAND_A, _BATON_WAND_B, mat=MAT_GLOW, em=0.45)
            elif is_pt:
                fd = hn_v - el_v
                fn = max(float(np.linalg.norm(fd)), 1e-4)
                f_tip = hn_v + (fd / F32(fn)) * F32(0.095 * sc)
                self._tube(hn_v, f_tip, 0.017 * sc, 0.012 * sc, GEMMA["skin"])
            hand_worlds.append(hn_v)

        # 5. Flowing 5-strand 2-segment wavy sky-cyan hair cascade
        for idx_s, (sx, zr, len_y, fl) in enumerate((
            (-0.20, -0.08, 0.44, -0.14),
            (-0.11, -0.17, 0.47, -0.05),
            (0.00, -0.20, 0.49, 0.00),
            (0.11, -0.17, 0.47, 0.05),
            (0.20, -0.08, 0.44, 0.14),
        )):
            sw = hair_sway + 0.045 * math.sin(t * 3.0 + idx_s * 0.85)
            h0 = xf(sx, head_y + 0.06, zr)
            h1 = xf(sx * 1.12 + sw * 0.22, head_y - len_y * 0.48, zr - 0.05)
            h2 = xf(sx * 1.18 + fl + sw * 0.48, head_y - len_y, zr - 0.07)
            c_top = GEMMA["hair_hi"] if idx_s in (1, 3) else GEMMA["hair"]
            self._tube(h0, h1, 0.082 * sc, 0.085 * sc, c_top, GEMMA["hair"])
            self._tube(h1, h2, 0.082 * sc, 0.042 * sc, GEMMA["hair"], GEMMA["hair_sh"])

        # 6. Deep Navy Beret + Crisp White Inner Headband + Nib + Google G Badge!
        R_ber = R @ rot_euler(0.0, -0.24, 0.14)
        self._sph(xf(0.01, head_y + 0.175, -0.025), (0.285 * sc, 0.075 * sc, 0.265 * sc), R_ber, GEMMA["white"])
        self._sph(xf(0.015, head_y + 0.205, -0.055), (0.338 * sc, 0.136 * sc, 0.318 * sc), R_ber, GEMMA["beret"])
        self._sph(xf(0.03, head_y + 0.325, -0.105), (0.032 * sc, 0.036 * sc, 0.032 * sc), R, GEMMA["navy_dark"])

        self._gemma_head = (np.asarray(xf(0.0, head_y, 0.0), F32), (0.256 * sc, 0.242 * sc, 0.240 * sc), R, expr)
        self._gemma_badge = (np.asarray(xf(-0.235, head_y + 0.145, 0.175), F32), (0.088 * sc, 0.088 * sc, 0.032 * sc), R @ rot_euler(-0.28, -0.08, 0.10))
        return hand_worlds[0], hand_worlds[1]

    def flush(self, fb: FrameBuffer3D, cam: Camera3D, look: dict, light_dir: np.ndarray, light_col: np.ndarray) -> None:
        """Render BOTH Gemma & Claude bodies/limbs/hair/rays in ONE rasterize call + 3 crisp face ellipsoids!"""
        v_parts, t_parts, c_parts, m_parts, e_parts = [], [], [], [], []
        vc = 0

        if self._p0:
            t_ca, t_sa, tube_tris = _W_TUBE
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
            ref = np.where(np.abs(ax[:, 1:2]) > F32(0.92), np.array([[1.0, 0.0, 0.0]], F32), np.array([[0.0, 1.0, 0.0]], F32))
            u = np.cross(ax, ref)
            u /= np.maximum(np.sqrt(np.sum(u * u, axis=-1, keepdims=True)), F32(1e-5))
            w = np.cross(ax, u)

            ring = u[:, None, :] * t_ca[None, :, None] + w[:, None, :] * t_sa[None, :, None]
            verts_t = np.concatenate((p0[:, None, :] + ring * r0[:, :, None], p1[:, None, :] + ring * r1[:, :, None]), axis=1).reshape(M * 12, 3)
            offs = (np.arange(M, dtype=I32) * I32(12) + I32(vc))[:, None, None]
            tris_t = (tube_tris[None, :, :] + offs).reshape(M * 12, 3)
            cmid = (c0 + c1) * F32(0.5)
            cols_pair = np.stack((c0 * F32(0.65) + c1 * F32(0.35), c0 * F32(0.35) + c1 * F32(0.65)), axis=1)
            cols_t = np.tile(cols_pair, (1, 6, 1)).reshape(M * 12, 3)
            v_parts.append(verts_t); t_parts.append(tris_t); c_parts.append(cols_t)
            m_parts.append(np.repeat(mats, 12)); e_parts.append(np.repeat(cmid * ems[:, None], 12, axis=0))
            vc += M * 12

        if self._sc:
            sph_v, sph_t = _W_SPH
            K = len(self._sc)
            sc_a = np.asarray(self._sc, F32)
            sr_a = np.asarray(self._sr, F32)
            sR_a = np.asarray(self._sR, F32)
            scol = np.asarray(self._scol, F32)
            sm = np.asarray(self._sm, U8)
            se = np.asarray(self._se, F32)
            local = sph_v[None, :, :] * sr_a[:, None, :]
            verts_s = (np.einsum("kvi,kji->kvj", local, sR_a) + sc_a[:, None, :]).reshape(K * 26, 3).astype(F32)
            offs = (np.arange(K, dtype=I32) * I32(26) + I32(vc))[:, None, None]
            tris_s = (sph_t[None, :, :] + offs).reshape(K * 48, 3)
            v_parts.append(verts_s); t_parts.append(tris_s); c_parts.append(np.repeat(scol, 48, axis=0))
            m_parts.append(np.repeat(sm, 48)); e_parts.append(np.repeat(scol * se[:, None], 48, axis=0))
            vc += K * 26

        for sv, st_i, sc_i, sm_i, se_i in zip(self._sk_v, self._sk_t, self._sk_c, self._sk_m, self._sk_e):
            v_parts.append(sv); t_parts.append(st_i + I32(vc)); c_parts.append(sc_i)
            m_parts.append(sm_i); e_parts.append(se_i); vc += len(sv)

        if v_parts:
            rasterize_triangles(
                fb, cam,
                np.concatenate(v_parts, axis=0),
                np.concatenate(t_parts, axis=0),
                np.concatenate(c_parts, axis=0),
                mat_ids=np.concatenate(m_parts, axis=0),
                light_dir=light_dir,
                light_col=light_col,
                amb_sky=(0.30, 0.30, 0.36),
                amb_gnd=(0.14, 0.12, 0.14),
                emissive=np.concatenate(e_parts, axis=0),
                spec_strength=0.16,
            )

        # Crisp analytic face ellipsoids (0 point lights -> zero white blowout & blazing fast!)
        if self._claude_core is not None:
            cen, core_r, R_c, expr_c, em_c = self._claude_core
            # Warm subtle terracotta halo behind Claude's starburst!
            sx, sy, sd, ok = cam.project(cen)
            if bool(ok):
                fb.get_stamper().soft_splat(
                    fb, sx, sy, sd + F32(0.16),
                    cam.pixel_radius(0.68 * (core_r / 0.245), sd),
                    CLAUDE["color"] * F32(0.28),
                    additive=True, mat_id=MAT_GLOW,
                )
            draw_ellipsoid_3d(
                fb, cam, cen, core_r, CLAUDE["core"], rot=R_c,
                mat_id=MAT_CHAR, light_dir=light_dir, light_col=(0.95, 0.88, 0.80),
                amb_sky=(0.28, 0.24, 0.24), amb_gnd=(0.14, 0.10, 0.10),
                spec=0.14, emissive=em_c,
                surface_fn=_get_claude_face_shader(expr_c),
            )

        if self._gemma_head is not None:
            hc, hr, R_g, expr_g = self._gemma_head
            draw_ellipsoid_3d(
                fb, cam, hc, hr, GEMMA["skin"], rot=R_g,
                mat_id=MAT_CHAR, light_dir=light_dir, light_col=(1.0, 0.96, 0.90),
                amb_sky=(0.30, 0.32, 0.40), amb_gnd=(0.15, 0.13, 0.16),
                spec=0.08, surface_fn=_get_gemma_head_shader(expr_g),
                rim_color=look["rim_col"], rim_strength=0.18,
            )
        if self._gemma_badge is not None:
            bc, br, R_b = self._gemma_badge
            draw_ellipsoid_3d(
                fb, cam, bc, br, GEMMA["white"], rot=R_b,
                mat_id=MAT_GLOW, light_dir=light_dir,
                spec=0.30, surface_fn=_get_w_g_badge_shader(),
            )


# -----------------------------------------------------------------------------
# Deferred 3D Chiaroscuro Spotlight Wash on Characters + Vectorized Comic Streaks
# -----------------------------------------------------------------------------
def apply_studio_char_lighting(
    fb: FrameBuffer3D,
    cam: Camera3D,
    look: dict,
    spot_gain: float,
) -> None:
    """Single ultra-fast (<0.2ms) deferred 3D chiaroscuro spotlight cone modulation on character pixels!"""
    cm = fb.matbuf == U8(MAT_CHAR)
    if not cm.any():
        return
    cy_i, cx_i = np.nonzero(cm)
    z = fb.zbuf[cy_i, cx_i]
    ux, uy, uz = cam.unnorm_rays()
    wx = F32(cam.pos[0]) + z * ux[cy_i, cx_i]
    wy = F32(cam.pos[1]) + z * uy[cy_i, cx_i]
    wz = F32(cam.pos[2]) + z * uz[cy_i, cx_i]
    sp = _spot_factor_vec(wx, wy, wz, 0.84, 0.56)
    # Characters inside the overhead spotlight glow warm tungsten; outside fall gently into studio chiaroscuro!
    tint = F32(0.76) + sp[:, None] * (look["spot_col"] * F32(0.32 * spot_gain))
    if look["wall_style"] == "acoustic":
        # Subtle 3 AM cyan side-bounce on right edge!
        cyan_k = np.clip((wx - F32(0.1)) * F32(0.35), F32(0.0), F32(0.28))[:, None]
        fb.rgb[cy_i, cx_i] = fb.rgb[cy_i, cx_i] * tint + look["rim_col"] * (cyan_k * F32(0.16))
    else:
        fb.rgb[cy_i, cx_i] *= tint


def stamp_3d_segments_fast(
    fb: FrameBuffer3D,
    cam: Camera3D,
    p0s: np.ndarray,
    p1s: np.ndarray,
    cols: np.ndarray,
    samples: int = 5,
    additive: bool = True,
) -> None:
    """Ultra-fast vectorized 3D line-segment stamper for sweat tails, clap shock rays & stick blur fans!"""
    if len(p0s) == 0:
        return
    x0, y0, z0, ok0 = cam.project(p0s)
    x1, y1, z1, ok1 = cam.project(p1s)
    ok = ok0 & ok1
    if not ok.any():
        return
    vi = np.flatnonzero(ok)
    u = np.linspace(0.0, 1.0, samples, dtype=F32)[None, :]
    px = np.rint(x0[vi, None] + (x1[vi] - x0[vi])[:, None] * u).astype(I32)
    py = np.rint(y0[vi, None] + (y1[vi] - y0[vi])[:, None] * u).astype(I32)
    pz = z0[vi, None] + (z1[vi] - z0[vi])[:, None] * u
    H, W = fb.H, fb.W
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    if not inb.any():
        return
    si, ui = np.nonzero(inb)
    pxv, pyv, pzv = px[si, ui], py[si, ui], pz[si, ui]
    front = pzv < fb.zbuf[pyv, pxv] + F32(0.18)
    if not front.any():
        return
    pxv, pyv = pxv[front], pyv[front]
    c_sel = cols[vi[si[front]]] if cols.ndim == 2 else cols
    if additive:
        fb.rgb[pyv, pxv] += c_sel
    else:
        fb.rgb[pyv, pxv] = fb.rgb[pyv, pxv] * F32(0.25) + c_sel * F32(0.75)
    fb.matbuf[pyv, pxv] = U8(MAT_GLOW)
