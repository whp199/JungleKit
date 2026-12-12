# SPDX-License-Identifier: AGPL-3.0-or-later
"""StasisKit-grade 3D Christmas props, setpieces & light banners for LLM-tan Christmas.

Pre-caches reusable float32 mesh templates for lean O(1) RAM and high FPS (>= 25 FPS
at 140x44 even alongside all 8 animated 3D friends). All overlay glyphs are strictly
Hack-native ASCII (`*`, `o`, `+`, `~`, `-`, `/lmg/`, etc. — zero Unicode >= U+2600).

Public API:
  1. `draw_holy_spirit_dove_3d`      — Radiant alabaster-white 3D Dove tree topper
  2. `draw_christmas_tree_3d`        — Sculpted 8-tier Christmas tree + ornaments + gifts + Dove
  3. `draw_nativity_set_3d`          — Illuminated wooden Nativity crèche (Jesus, Mary, Joseph, lambs, donkey)
  4. `draw_hearth_and_stockings_3d`  — Masonry fireplace hearth + crackling fire + 8 friend stockings
  5. `draw_gift_box_3d`              — Wrapped present with animated opening lid & 6 cute 3D surprises
  6. `draw_step_ladder_3d`           — Wobbling wooden A-frame step-ladder
  7. `draw_cocoa_mug_3d`             — Steaming marshmallow cocoa mug & golden holiday goblet
  8. `draw_tangled_lights_3d`        — Looping 3D fairy-light strand with glowing bulbs
  9. `draw_lmg_lights_3d`            — Overhead double-strand festive catenary lights
 10. `draw_lmg_lights_overlay`       — Glowing `"Merry Christmas /lmg/!"` ASCII light-bulb banner
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from ._gfx3d import (
    F32,
    I32,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    MAT_SNOW,
    MAT_STAR,
    MAT_TERRAIN,
    MAT_WOOD,
    U8,
    Camera3D,
    FrameBuffer3D,
    draw_capsule_3d,
    draw_ellipsoid_3d,
    draw_line_3d,
    draw_volumetric_beam_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Pre-Hoisted Color Constants & Transform Helpers (Zero Per-Frame hex_rgb!)
# -----------------------------------------------------------------------------
_COL_WHITE = np.ones(3, F32)
_COL_GOLD_SUN = hex_rgb("#f6b432")
_COL_GOLD_RAY = hex_rgb("#ffd662")
_COL_GOLD_HALO = hex_rgb("#ffe064")
_COL_GOLD_CORD = hex_rgb("#ffd658")
_COL_GOLD_GLINT = hex_rgb("#ffe888")
_COL_GOLD_MANGER = hex_rgb("#ffac38")
_COL_GOLD_STAR = hex_rgb("#ffe478")
_COL_GOLD_BABY = hex_rgb("#ffe880")
_COL_GOLD_CANDLE = hex_rgb("#ffe072")
_COL_CRIMSON_BAUBLE = hex_rgb("#e81c36")
_COL_GOLD_STRIPE = hex_rgb("#ffe060")
_COL_GOLD_CAP = hex_rgb("#f5c238")
_COL_SKIN_BABY = hex_rgb("#ffdfc8")
_COL_SWADDLE = hex_rgb("#fbf5e6")
_COL_SKIN_JOSEPH = hex_rgb("#ecc8ae")
_COL_BEARD_JOSEPH = hex_rgb("#543420")
_COL_FIRE_PL = hex_rgb("#ff8a34")
_COL_FIRE_GLOW = hex_rgb("#ff8a2e")
_COL_EMBER_HI = hex_rgb("#ffba44")
_COL_EMBER_LO = hex_rgb("#ff6e20")
_COL_MUG_DEF = hex_rgb("#d62b3b")
_COL_STEAM = hex_rgb("#f4f8ff")
_COL_WIRE_DARK = hex_rgb("#1c3c26")
_COL_WIRE_LMG_OFF = hex_rgb("#1c3424")
_COL_WIRE_LMG_ON = hex_rgb("#c49646")
_COL_GIFT_DEF_BOX = hex_rgb("#d62839")
_COL_GIFT_DEF_RIB = hex_rgb("#ffd152")
_COL_PLUSH_DARK = hex_rgb("#0c1414")
_COL_PLUSH_BLUSH = hex_rgb("#ff6896")
_COL_VRAM_FACE = hex_rgb("#48e482")
_COL_VRAM_GLOW = hex_rgb("#3cf080")
_COL_YARN_RED = hex_rgb("#dc2038")
_COL_YARN_BELL = hex_rgb("#ffe048")
_COL_YARN_STR = hex_rgb("#f0344c")
_COL_YARN_GLOW = hex_rgb("#ffbe48")
_COL_STICK_WOOD = hex_rgb("#f0cf96")
_COL_STICK_TIP = hex_rgb("#fff6de")
_COL_STICK_BOW = hex_rgb("#ec263c")
_COL_STICK_GLOW = hex_rgb("#ffd868")
_COL_TEAPOT_CEL = hex_rgb("#48d4c2")
_COL_TEAPOT_GOLD = hex_rgb("#ffe066")
_COL_TEAPOT_GLOW = hex_rgb("#60f8e8")
_COL_HP_BAND = hex_rgb("#242a44")
_COL_HP_CYAN = hex_rgb("#32f0ff")
_COL_HP_PINK = hex_rgb("#ff54d2")
_COL_HP_GLOW = hex_rgb("#96a8ff")
_COL_STAR_FACE = hex_rgb("#ffda54")
_COL_STAR_GLOW = hex_rgb("#ffe064")
_COL_TREE_WARM_GLOW = hex_rgb("#ffb848")
_COL_WREATH_LIGHT = hex_rgb("#ffdc68")
_COL_VELVET_TINT = np.array([0.16, 0.06, 0.08], F32)

_LIGHT_PALETTE = np.array(
    [
        hex_rgb("#ff3648"),  # festive ruby crimson
        hex_rgb("#ffd64a"),  # warm golden amber
        hex_rgb("#2ee872"),  # holly emerald
        hex_rgb("#48e6ff"),  # winter ice-cyan
        hex_rgb("#ff66b8"),  # candy rose-pink
        hex_rgb("#fff6dc"),  # warm snow-white
    ],
    dtype=F32,
)

# 8 signature stocking colors for all 8 friends (Gemma, Neon, Claude, Mini, Inky, Chonk, Kimi, Dipsy)
_STOCKING_COLORS = (
    hex_rgb("#5ecbff"),  # Gemma-chan: sky-cyan
    hex_rgb("#ff5cd6"),  # Neon-chan: neon-pink
    hex_rgb("#e88a48"),  # Claude: warm amber/terracotta
    hex_rgb("#26d9cf"),  # Mini-chan: bright teal
    hex_rgb("#9b59ff"),  # Inky: amethyst violet
    hex_rgb("#ff7a26"),  # Chonk: ginger-orange
    hex_rgb("#dfe6f6"),  # Kimi-chan: platinum-silver
    hex_rgb("#2864f0"),  # Dipsy: royal-blue
)


def _to_rgb(col, default: np.ndarray) -> np.ndarray:
    if col is None:
        return default
    if isinstance(col, str):
        return hex_rgb(col)
    return v3(col)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], F32)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], F32)


def _rot_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    return (_rot_y(yaw) @ _rot_x(pitch) @ _rot_z(roll)).astype(F32)


def _prep_lights(light_dir, point_lights):
    ldir = normalize3(light_dir)
    if not point_lights:
        return ldir, ()
    pls = []
    for pl in point_lights:
        if (
            isinstance(pl, tuple)
            and len(pl) == 3
            and isinstance(pl[0], np.ndarray)
            and isinstance(pl[1], np.ndarray)
            and isinstance(pl[2], float)
        ):
            pls.append(pl)
        elif isinstance(pl, dict):
            pls.append((v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3)))
        else:
            pls.append((v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3)))
    return ldir, tuple(pls)


def _xform_pt(origin: np.ndarray, R: np.ndarray, scale: float, p) -> np.ndarray:
    return (origin + F32(scale) * (R @ v3(p))).astype(F32)


def _xform_verts(verts: np.ndarray, origin: np.ndarray, R: np.ndarray | None, scale: float) -> np.ndarray:
    vw = verts * F32(scale) if abs(scale - 1.0) > 1e-6 else verts
    if R is not None:
        vw = vw @ R.T
    return (vw + origin[None, :]).astype(F32)


def _compute_tri_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Precompute unit outward triangle normals once at mesh build time."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    return normalize3(np.cross(v1 - v0, v2 - v0))


def _cull_front_mesh(
    verts: np.ndarray,
    tris: np.ndarray,
    cols: np.ndarray,
    mats: np.ndarray,
    em: np.ndarray,
    nrms: np.ndarray,
    nz_min: float = -0.52,
    ny_min: float = -0.88,
):
    """Drop triangles facing away from the front room hemisphere & compact vertex arrays."""
    keep = (nrms[:, 2] >= F32(nz_min)) & (nrms[:, 1] >= F32(ny_min))
    if keep.all() or not keep.any():
        return verts, tris, cols, mats, em, nrms
    kt = tris[keep]
    used, inv = np.unique(kt.ravel(), return_inverse=True)
    return (
        verts[used].copy(),
        inv.reshape(-1, 3).astype(I32),
        cols[keep].copy(),
        mats[keep].copy(),
        em[keep].copy(),
        nrms[keep].copy(),
    )


def _pos_key(origin: np.ndarray, yaw: float, scale: float) -> tuple:
    return (
        round(float(origin[0]), 4),
        round(float(origin[1]), 4),
        round(float(origin[2]), 4),
        round(float(yaw), 4),
        round(float(scale), 4),
    )


# -----------------------------------------------------------------------------
# Compact Float32 Mesh Builder (CCW outward winding)
# -----------------------------------------------------------------------------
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

# Unit octahedron (8 crisp triangles — awesome for glossy baubles, puffs & gems!)
_OCT_VERTS = np.array(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=F32,
)
_OCT_TRIS = np.array(
    [
        [0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4],
        [5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1],
    ],
    dtype=I32,
)


class _MeshPack:
    """Packs multiple boxes, frustums, gems, and sculpted forms into one fast float32 batch."""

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
        if n_t == 0:
            return
        v_a = np.asarray(verts, F32)
        t_a = np.asarray(tris, I32) + I32(self._vc)
        c_a = np.asarray(cols, F32)
        if c_a.ndim == 1:
            c_a = np.broadcast_to(c_a.reshape(1, 3), (n_t, 3)).copy()
        m_a = np.full(n_t, int(mats), U8) if np.ndim(mats) == 0 else np.asarray(mats, U8)
        if emissive is None:
            e_a = np.zeros((n_t, 3), F32)
        else:
            ea = np.asarray(emissive, F32)
            if ea.ndim == 0:
                e_a = c_a * ea
            elif ea.ndim == 1:
                e_a = np.broadcast_to(ea.reshape(1, 3), (n_t, 3)).copy()
            else:
                e_a = ea
        self._v.append(v_a)
        self._t.append(t_a)
        self._c.append(c_a)
        self._m.append(m_a)
        self._e.append(e_a)
        self._vc += len(v_a)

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
        mat: int = MAT_WOOD,
        face_tint: Sequence[float] | None = None,
        emissive=None,
    ) -> None:
        v = _BOX_VERTS.copy()
        v[:, 0] *= F32(hx)
        v[:, 1] *= F32(hy)
        v[:, 2] *= F32(hz)
        if abs(yaw) > 1e-6 or abs(pitch) > 1e-6 or abs(roll) > 1e-6:
            v = v @ _rot_euler(yaw, pitch, roll).T
        v[:, 0] += F32(cx)
        v[:, 1] += F32(cy)
        v[:, 2] += F32(cz)
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (12, 3)).copy()
        if face_tint is not None:
            for fi in range(6):
                cols[2 * fi : 2 * fi + 2] *= F32(face_tint[fi])
        self.add_mesh(v, _BOX_TRIS, cols, mat, emissive=emissive)

    def add_frustum(
        self,
        cx: float,
        y0: float,
        cz: float,
        r0: float,
        r1: float,
        height: float,
        n_seg: int = 8,
        shell_col=(0.5, 0.5, 0.5),
        top_col=None,
        bot_col=None,
        mat: int = MAT_WOOD,
        top_mat: int | None = None,
        cap_top: bool = True,
        cap_bot: bool = False,
        emissive=None,
        rot: np.ndarray | None = None,
    ) -> None:
        ang = np.linspace(0.0, math.tau, n_seg, endpoint=False, dtype=F32)
        ca, sa = np.cos(ang), np.sin(ang)
        verts: list[list[float]] = []
        for i in range(n_seg):
            verts.append([float(ca[i] * r0), 0.0, float(sa[i] * r0)])
        for i in range(n_seg):
            verts.append([float(ca[i] * r1), float(height), float(sa[i] * r1)])
        tris: list[list[int]] = []
        cols: list[np.ndarray] = []
        mats: list[int] = []
        sc = v3(shell_col)
        tc = sc if top_col is None else v3(top_col)
        bc = sc if bot_col is None else v3(bot_col)
        tmat = mat if top_mat is None else top_mat
        for i in range(n_seg):
            j = (i + 1) % n_seg
            tris.extend(([i, n_seg + i, n_seg + j], [i, n_seg + j, j]))
            sh = F32(0.93 + 0.12 * (i & 1))
            cols.extend((sc * sh, sc * sh))
            mats.extend((mat, mat))
        if cap_top and r1 > 1e-4:
            ct = len(verts)
            verts.append([0.0, float(height), 0.0])
            for i in range(n_seg):
                j = (i + 1) % n_seg
                tris.append([ct, n_seg + j, n_seg + i])
                cols.append(tc)
                mats.append(tmat)
        if cap_bot and r0 > 1e-4:
            cb = len(verts)
            verts.append([0.0, 0.0, 0.0])
            for i in range(n_seg):
                j = (i + 1) % n_seg
                tris.append([cb, i, j])
                cols.append(bc)
                mats.append(mat)
        va = np.asarray(verts, F32)
        if rot is not None:
            va = va @ rot.T
        va += np.array([cx, y0, cz], F32)[None, :]
        self.add_mesh(va, np.asarray(tris, I32), np.asarray(cols, F32), np.asarray(mats, U8), emissive=emissive)

    def add_octa(
        self,
        cx: float,
        cy: float,
        cz: float,
        rx: float,
        ry: float,
        rz: float,
        color,
        mat: int = MAT_METAL,
        emissive=None,
        yaw: float = 0.0,
    ) -> None:
        v = _OCT_VERTS.copy()
        v[:, 0] *= F32(rx)
        v[:, 1] *= F32(ry)
        v[:, 2] *= F32(rz)
        if abs(yaw) > 1e-5:
            v = v @ _rot_y(yaw).T
        v += np.array([cx, cy, cz], F32)[None, :]
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (8, 3)).copy()
        cols[:4] *= F32(1.08)
        cols[4:] *= F32(0.84)
        self.add_mesh(v, _OCT_TRIS, cols, mat, emissive=emissive)

    def add_star_3d(
        self,
        cx: float,
        cy: float,
        cz: float,
        r_outer: float,
        r_inner: float,
        depth: float,
        color,
        n_pts: int = 4,
        mat: int = MAT_STAR,
        emissive=0.72,
        yaw: float = 0.0,
    ) -> None:
        """Crisp double-sided 3D faceted star (4-point Bethlehem star or 5-point ornament)."""
        n2 = n_pts * 2
        verts: list[list[float]] = [[0.0, 0.0, depth], [0.0, 0.0, -depth]]
        for i in range(n2):
            ang = math.pi * 0.5 + i * (math.tau / n2)
            rad = r_outer if (i % 2 == 0) else r_inner
            if n_pts == 4 and i == 4:
                rad *= 1.15
            verts.append([math.cos(ang) * rad, math.sin(ang) * rad, 0.0])
        tris: list[list[int]] = []
        cols: list[np.ndarray] = []
        c = v3(color)
        for i in range(n2):
            j = (i + 1) % n2
            sh = F32(1.10 if (i % 2 == 0) else 0.88)
            tris.append([0, 2 + i, 2 + j])
            cols.append(c * sh)
            tris.append([1, 2 + j, 2 + i])
            cols.append(c * sh * F32(0.92))
        va = np.asarray(verts, F32)
        if abs(yaw) > 1e-5:
            va = va @ _rot_y(yaw).T
        va += np.array([cx, cy, cz], F32)[None, :]
        self.add_mesh(va, np.asarray(tris, I32), np.asarray(cols, F32), mat, emissive=emissive)

    def add_prism_seg(
        self,
        p0,
        p1,
        r0: float,
        r1: float,
        color,
        mat: int = MAT_WOOD,
        emissive=None,
    ) -> None:
        """Compact 4-sided tapered 3D tube segment (8 tris) between two points."""
        a, b = v3(p0), v3(p1)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-4:
            return
        dn = d / F32(ln)
        ref = v3(0.0, 1.0, 0.0) if abs(float(dn[1])) < 0.82 else v3(1.0, 0.0, 0.0)
        u = normalize3(np.cross(dn, ref))
        w = normalize3(np.cross(dn, u))
        offs = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
        verts = [a + (u * F32(ox) + w * F32(oz)) * F32(r0) for ox, oz in offs]
        verts += [b + (u * F32(ox) + w * F32(oz)) * F32(r1) for ox, oz in offs]
        tris = []
        for i in range(4):
            j = (i + 1) % 4
            tris.extend(([i, 4 + i, 4 + j], [i, 4 + j, j]))
        c = v3(color)
        cols = np.broadcast_to(c.reshape(1, 3), (8, 3)).copy()
        cols[0:4] *= F32(1.06)
        cols[4:8] *= F32(0.88)
        self.add_mesh(np.asarray(verts, F32), np.asarray(tris, I32), cols, mat, emissive=emissive)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.concatenate(self._v, axis=0).astype(F32),
            np.concatenate(self._t, axis=0).astype(I32),
            np.concatenate(self._c, axis=0).astype(F32),
            np.concatenate(self._m, axis=0).astype(U8),
            np.concatenate(self._e, axis=0).astype(F32),
        )


# -----------------------------------------------------------------------------
# 1. Radiant Sculpted Alabaster-White 3D Holy Spirit Dove (Tree Topper)
# -----------------------------------------------------------------------------
def _build_dove_wing_mesh(side: float):
    """Build one sculpted broad arched dove wing pitched gracefully toward camera so feathers read crisply!"""
    mp = _MeshPack()
    ivory_hi = hex_rgb("#ffffff")
    ivory_mid = hex_rgb("#f4f6fc")
    pearl_sh = hex_rgb("#ccd6ec")
    gold_tip = hex_rgb("#fff6d6")

    s = float(side)
    # Broad graceful sculpted wing fan: arched high along upper leading edge, scalloped feathers sweeping down-back!
    # Tuple: (x, y_top_lead, y_bot_trail, z_lead, z_trail, color_front, color_back)
    sec = [
        (0.00 * s, 0.08, -0.06,  0.05, -0.08, ivory_mid, pearl_sh),
        (0.18 * s, 0.24,  0.00,  0.05, -0.11, ivory_hi,  pearl_sh),
        (0.38 * s, 0.35,  0.06,  0.01, -0.14, ivory_hi,  ivory_mid),
        (0.56 * s, 0.38,  0.11, -0.05, -0.16, ivory_hi,  ivory_mid),
        (0.70 * s, 0.30,  0.15, -0.10, -0.16, gold_tip,  ivory_mid),
    ]
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []

    for x, yt, yb, zl, zt, _, _ in sec:
        # 3-point cambered feather airfoil section (leading ridge, mid belly, trailing scallop edge)
        verts.append([x, yt, zl])                                      # 0: top-leading edge
        verts.append([x, 0.55 * yt + 0.45 * yb, zl + 0.032])          # 1: sculpted front belly curve
        verts.append([x, yb, zt])                                      # 2: lower trailing feather edge

    for i in range(len(sec) - 1):
        a = i * 3
        b = (i + 1) * 3
        cf, cb = sec[i + 1][5], sec[i + 1][6]
        if s > 0:
            # Upper bright wing sweep (0-1)
            tris.extend(([a + 0, a + 1, b + 1], [a + 0, b + 1, b + 0]))
            # Lower sculpted feather fan (1-2)
            tris.extend(([a + 1, a + 2, b + 2], [a + 1, b + 2, b + 1]))
            # Soft pearl back face (0-2)
            tris.extend(([a + 0, b + 0, b + 2], [a + 0, b + 2, a + 2]))
        else:
            tris.extend(([a + 0, b + 1, a + 1], [a + 0, b + 0, b + 1]))
            tris.extend(([a + 1, b + 2, a + 2], [a + 1, b + 1, b + 2]))
            tris.extend(([a + 0, b + 2, b + 0], [a + 0, a + 2, b + 2]))
        cols.extend((cf, cf, cb, cb, cb * F32(0.95), cb * F32(0.95)))

    # 3 distinct fanned primary wingtip feather blades extending gracefully from outer rim!
    for fi, (fx, fy, fz, dx, dy) in enumerate(
        (
            (0.64, 0.33, -0.09, 0.16,  0.04),
            (0.62, 0.25, -0.12, 0.17, -0.03),
            (0.56, 0.17, -0.14, 0.15, -0.08),
        )
    ):
        base = len(verts)
        verts.append([s * fx, fy + 0.042, fz + 0.015])
        verts.append([s * fx, fy - 0.038, fz - 0.015])
        verts.append([s * (fx + dx), fy + dy, fz - 0.04])
        tris.append([base, base + 1, base + 2])
        cols.append(ivory_hi if fi < 2 else ivory_mid)

    mp.add_mesh(
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        MAT_CHAR,
        emissive=0.40,
    )
    return mp.build()


def _build_dove_tail_mesh():
    """Fanned 5-feather dove tail extending gracefully down & back so it frames the lower body."""
    mp = _MeshPack()
    ivory = hex_rgb("#f7f6f2")
    pearl = hex_rgb("#cfd8ec")
    verts = [[0.0, 0.18, -0.08], [0.0, 0.13, -0.10]]
    n_f = 5
    for i in range(n_f):
        u = (i / (n_f - 1)) * 2.0 - 1.0
        tx = u * 0.24
        ty = -0.02 + 0.055 * (1.0 - u * u)
        tz = -0.34 + 0.06 * (u * u)
        verts.append([tx, ty, tz])
    tris = []
    cols = []
    for i in range(n_f - 1):
        a, b = 2 + i, 2 + i + 1
        tris.append([0, b, a])
        cols.append(ivory)
        tris.append([1, a, b])
        cols.append(pearl)
    mp.add_mesh(np.asarray(verts, F32), np.asarray(tris, I32), np.asarray(cols, F32), MAT_CHAR, emissive=0.34)
    return mp.build()


def _build_dove_body_and_halo_meshes():
    """Sculpted alabaster-white dove body, neck, head with serene eyes, golden beak & floating halo!"""
    mp_b = _MeshPack()
    white = hex_rgb("#fdfcf8")
    ivory = hex_rgb("#f4f6fc")
    pearl = hex_rgb("#d6dff2")
    eye_col = hex_rgb("#1c2032")
    beak_col = hex_rgb("#ffba32")

    # Plump sculpted dove body (octahedron + breast swell) tilted slightly upward
    mp_b.add_octa(0.0, 0.20, 0.03, 0.135, 0.120, 0.200, white, mat=MAT_CHAR, emissive=0.42)
    mp_b.add_octa(0.0, 0.23, 0.09, 0.105, 0.105, 0.115, ivory, mat=MAT_CHAR, emissive=0.42)
    # Graceful upturned neck
    mp_b.add_prism_seg((0.0, 0.24, 0.11), (0.0, 0.37, 0.18), 0.078, 0.062, white, mat=MAT_CHAR, emissive=0.40)
    # Serene rounded head + two tiny gentle dark eyes + golden beak
    mp_b.add_octa(0.0, 0.42, 0.20, 0.094, 0.088, 0.102, white, mat=MAT_CHAR, emissive=0.44)
    mp_b.add_box(-0.056, 0.43, 0.260, 0.018, 0.018, 0.014, eye_col, mat=MAT_CHAR)
    mp_b.add_box(+0.056, 0.43, 0.260, 0.018, 0.018, 0.014, eye_col, mat=MAT_CHAR)
    mp_b.add_prism_seg((0.0, 0.415, 0.278), (0.0, 0.395, 0.395), 0.028, 0.008, beak_col, mat=MAT_GLOW, emissive=0.52)
    # Soft pearl breast shadow tuft
    mp_b.add_octa(0.0, 0.14, 0.02, 0.095, 0.055, 0.130, pearl, mat=MAT_CHAR, emissive=0.28)

    # Gleaming 8-segment 3D golden halo ring centered at origin (animated bob in draw!)
    mp_h = _MeshPack()
    gold_halo = hex_rgb("#ffe058")
    n_h = 8
    r_h = 0.160
    ang = np.linspace(0.0, math.tau, n_h, endpoint=False, dtype=F32)
    pts = [(float(math.cos(a) * r_h), 0.0, float(math.sin(a) * r_h)) for a in ang]
    for i in range(n_h):
        mp_h.add_prism_seg(pts[i], pts[(i + 1) % n_h], 0.019, 0.019, gold_halo, mat=MAT_STAR, emissive=0.88)

    # 8-ray delicate golden sunburst star flare behind the dove (single fast mesh, crisp even in wide shots!)
    mp_r = _MeshPack()
    ray_v: list[list[float]] = []
    ray_t: list[list[int]] = []
    ray_c: list[np.ndarray] = []
    c_hi = hex_rgb("#ffe678")
    c_lo = hex_rgb("#f6be3e")
    for i in range(8):
        a = i * (math.tau / 8.0) + 0.38
        r_len = 0.78 if (i % 2 == 0) else 0.58
        w_base = 0.080 if (i % 2 == 0) else 0.056
        ca, sa = math.cos(a), math.sin(a)
        px, py = -sa * w_base, ca * w_base
        b = len(ray_v)
        ray_v.append([px, py, 0.0])
        ray_v.append([-px, -py, 0.0])
        ray_v.append([ca * r_len, sa * r_len, 0.0])
        ray_t.append([b, b + 1, b + 2])
        ray_c.append(c_hi if (i % 2 == 0) else c_lo)
    mp_r.add_mesh(np.asarray(ray_v, F32), np.asarray(ray_t, I32), np.asarray(ray_c, F32), MAT_STAR, emissive=0.98)

    return mp_b.build(), mp_h.build(), mp_r.build()


_DOVE_WING_L = _build_dove_wing_mesh(-1.0)
_DOVE_WING_R = _build_dove_wing_mesh(+1.0)
_DOVE_TAIL = _build_dove_tail_mesh()
_DOVE_BODY, _DOVE_HALO, _DOVE_SUNBURST = _build_dove_body_and_halo_meshes()

# Precomputed static concatenated index/color/mat/emissive for single-call Dove batch!
_DOVE_BATCH_META = None


def _get_dove_batch_meta():
    global _DOVE_BATCH_META
    if _DOVE_BATCH_META is None:
        wl_v, wl_t, wl_c, wl_m, wl_e = _DOVE_WING_L
        wr_v, wr_t, wr_c, wr_m, wr_e = _DOVE_WING_R
        tl_v, tl_t, tl_c, tl_m, tl_e = _DOVE_TAIL
        bd_v, bd_t, bd_c, bd_m, bd_e = _DOVE_BODY
        hl_v, hl_t, hl_c, hl_m, hl_e = _DOVE_HALO
        o1 = len(wl_v)
        o2 = o1 + len(wr_v)
        o3 = o2 + len(tl_v)
        o4 = o3 + len(bd_v)
        tris = np.concatenate((wl_t, wr_t + I32(o1), tl_t + I32(o2), bd_t + I32(o3), hl_t + I32(o4)), axis=0)
        cols = np.concatenate((wl_c, wr_c, tl_c, bd_c, hl_c), axis=0)
        mats = np.concatenate((wl_m, wr_m, tl_m, bd_m, hl_m), axis=0)
        ems = np.concatenate((wl_e, wr_e, tl_e, bd_e, hl_e), axis=0)
        _DOVE_BATCH_META = (tris, cols, mats, ems)
    return _DOVE_BATCH_META


def draw_holy_spirit_dove_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    t: float = 0.0,
    energy: float = 0.5,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    splat_collector: list | None = None,
) -> None:
    """Radiant sculpted alabaster-white 3D Holy Spirit Dove crowning the Christmas tree."""
    sc = float(scale)
    if sc <= 1e-4:
        return
    origin = v3(pos)
    R = _rot_y(float(yaw))
    ldir, pls = _prep_lights(light_dir, point_lights)

    en = float(max(0.0, min(1.5, energy)))
    hover = 0.022 * math.sin(t * 2.1)
    flap = 0.105 * math.sin(t * 2.3) + 0.038 * en * math.sin(t * 4.6)
    aura_pulse = 0.92 + 0.12 * math.sin(t * 3.0) + 0.16 * en

    dove_base = origin + F32(sc) * (R @ v3(0.0, hover, 0.0))
    aura_center = _xform_pt(dove_base, R, sc, (0.0, 0.29, -0.14))

    # 1. Warm golden sunburst aura behind the dove (optionally batched into parent tree splat!)
    if splat_collector is not None:
        splat_collector.append(
            (aura_center.reshape(1, 3), np.array([1.08 * sc], F32), (_COL_GOLD_SUN * F32(0.32 * aura_pulse)).reshape(1, 3), F32(0.16), F32(2.6), F32(8.8))
        )
    else:
        st = fb.get_stamper()
        sx, sy, sd, ok = cam.project(aura_center)
        if bool(ok):
            st.soft_splat(
                fb, sx, sy, sd + F32(0.16),
                np.clip(cam.pixel_radius(1.08 * sc, sd), F32(2.6), F32(8.8)),
                _COL_GOLD_SUN * F32(0.32 * aura_pulse),
                additive=True, mat_id=MAT_GLOW, depth_test=True,
            )

    # Rotating 8-ray golden sunburst flare mesh behind the alabaster dove (1 fast translucent call!)
    sb_v, sb_t, sb_c, sb_m, sb_e = _DOVE_SUNBURST
    ray_sc = sc * (0.96 + 0.07 * math.sin(t * 3.0))
    R_sb = (R @ _rot_z(t * 0.22)).astype(F32)
    sb_w = _xform_verts(sb_v, aura_center, R_sb, ray_sc)
    rasterize_triangles(
        fb, cam, sb_w, sb_t, sb_c * F32(0.64 * aura_pulse), mat_ids=sb_m,
        light_dir=ldir, cull_back=False, emissive=sb_e * F32(0.66 * aura_pulse),
        alpha=0.64,
    )

    # 2. Single ultra-fast batched draw of outstretched wings, fanned tail, body, head, beak & golden halo!
    wl_v = _DOVE_WING_L[0]
    wr_v = _DOVE_WING_R[0]
    tl_v = _DOVE_TAIL[0]
    bd_v = _DOVE_BODY[0]
    hl_v = _DOVE_HALO[0]
    all_t, all_c, all_m, all_e = _get_dove_batch_meta()

    sh_l = _xform_pt(dove_base, R, sc, (-0.07, 0.23, 0.02))
    sh_r = _xform_pt(dove_base, R, sc, (+0.07, 0.23, 0.02))
    R_wl = (R @ _rot_z(-flap) @ _rot_y(-0.10)).astype(F32)
    R_wr = (R @ _rot_z(+flap) @ _rot_y(+0.10)).astype(F32)
    R_tl = (R @ _rot_x(0.06 * math.sin(t * 2.3 - 0.5))).astype(F32)
    halo_y = 0.585 + 0.016 * math.sin(t * 2.8)
    halo_c = _xform_pt(dove_base, R, sc, (0.0, halo_y, 0.19))
    R_halo = (R @ _rot_x(-0.22)).astype(F32)

    all_v = np.concatenate(
        (
            _xform_verts(wl_v, sh_l, R_wl, sc),
            _xform_verts(wr_v, sh_r, R_wr, sc),
            _xform_verts(tl_v, dove_base, R_tl, sc),
            _xform_verts(bd_v, dove_base, R, sc),
            _xform_verts(hl_v, halo_c, R_halo, sc),
        ),
        axis=0,
    )

    rasterize_triangles(
        fb, cam, all_v, all_t, all_c, mat_ids=all_m,
        light_dir=ldir, light_col=(1.0, 0.97, 0.90),
        amb_sky=(0.50, 0.52, 0.60), amb_gnd=(0.30, 0.28, 0.26),
        point_lights=pls, cull_back=False, emissive=all_e,
        spec_strength=0.26, spec_power=24.0,
    )


# -----------------------------------------------------------------------------
# 2. Lush Sculpted 8-Tier 3D Christmas Tree (Cached Per Variant)
# -----------------------------------------------------------------------------
_TREE_CACHE: dict[str, dict] = {}
_TREE_VARIANTS = ("cozy_lodge", "starlight_chapel", "snowy_courtyard")


def _add_fluted_pine_tier(
    mp: _MeshPack,
    y_bot: float,
    y_top: float,
    r_bot: float,
    r_top: float,
    n_lobes: int,
    phase: float,
    pine_deep: np.ndarray,
    pine_mid: np.ndarray,
    pine_hi: np.ndarray,
    snow_col: np.ndarray | None,
    frost_amt: float,
) -> None:
    """Sculpt one multi-lobe jagged evergreen pine bough skirt (top + shadowed underside)."""
    n_ring = n_lobes * 2
    verts: list[list[float]] = []

    for i in range(n_ring):
        ang = phase + i * (math.tau / n_ring)
        is_tip = (i % 2 == 0)
        r = r_top * (1.06 if is_tip else 0.88)
        verts.append([math.cos(ang) * r, y_top, math.sin(ang) * r])

    for i in range(n_ring):
        ang = phase + i * (math.tau / n_ring)
        is_tip = (i % 2 == 0)
        r = r_bot * (1.16 if is_tip else 0.74)
        y = y_bot + (-0.075 if is_tip else 0.065) * (y_top - y_bot)
        verts.append([math.cos(ang) * r, y, math.sin(ang) * r])

    c_bot = len(verts)
    verts.append([0.0, y_bot + 0.10 * (y_top - y_bot), 0.0])

    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    mats: list[int] = []
    ems: list[np.ndarray] = []

    zero_em = np.zeros(3, F32)
    for i in range(n_ring):
        j = (i + 1) % n_ring
        is_tip = (i % 2 == 0)
        tris.extend(([n_ring + i, i, j], [n_ring + i, j, n_ring + j]))
        w_hi = 0.55 + 0.45 * math.sin(i * 1.9 + phase)
        base_c = pine_mid * F32(1.0 - 0.35 * w_hi) + pine_hi * F32(0.35 * w_hi)
        if not is_tip:
            base_c = pine_deep * F32(0.55) + base_c * F32(0.45)

        if snow_col is not None and frost_amt > 0.02 and is_tip:
            # Keep upper facet deep pine emerald & kiss ONLY outer bough tip with cool alpine snow!
            c_upper = base_c * F32(1.0 - frost_amt * 0.18) + snow_col * F32(frost_amt * 0.18)
            c_lower = base_c * F32(1.0 - frost_amt) + snow_col * F32(frost_amt)
            cols.extend((c_upper, c_lower))
            mats.extend((MAT_FOLIAGE, MAT_SNOW if frost_amt >= 0.42 else MAT_FOLIAGE))
            ems.extend((zero_em, zero_em))
        else:
            cols.extend((base_c * F32(1.04), base_c * F32(0.90)))
            mats.extend((MAT_FOLIAGE, MAT_FOLIAGE))
            ems.extend((zero_em, zero_em))

        tris.append([c_bot, n_ring + i, n_ring + j])
        cols.append(pine_deep * F32(0.66))
        mats.append(MAT_FOLIAGE)
        ems.append(zero_em)

    mp.add_mesh(
        np.asarray(verts, F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(mats, U8),
        emissive=np.asarray(ems, F32),
    )


def _add_wrapped_present_to_pack(
    mp: _MeshPack,
    cx: float,
    cy: float,
    cz: float,
    sx: float,
    sy: float,
    sz: float,
    yaw: float,
    box_col: np.ndarray,
    rib_col: np.ndarray,
) -> None:
    """Compact wrapped present + crossed ribbons + tiny 3D bow baked into tree base mesh."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    mp.add_box(cx, cy + hy, cz, hx, hy, hz, box_col, yaw=yaw, mat=MAT_TERRAIN,
               face_tint=(1.04, 0.86, 1.12, 0.65, 0.96, 0.92))
    rw = min(hx, hz) * 0.24
    mp.add_box(cx, cy + hy + 0.004, cz, rw, hy + 0.008, hz + 0.010, rib_col, yaw=yaw, mat=MAT_GLOW, emissive=0.14)
    mp.add_box(cx, cy + hy + 0.004, cz, hx + 0.010, hy + 0.008, rw, rib_col, yaw=yaw, mat=MAT_GLOW, emissive=0.14)
    R = _rot_y(yaw)
    bow_y = cy + sy + 0.032
    for side in (-1.0, 1.0):
        off = R @ v3(side * rw * 1.15, 0.0, 0.0)
        mp.add_octa(cx + float(off[0]), bow_y, cz + float(off[2]), rw * 1.1, 0.036, rw * 0.85,
                    rib_col * F32(1.08), mat=MAT_GLOW, emissive=0.20, yaw=yaw)


def _add_baked_garland_ribbon(mp: _MeshPack, pts: np.ndarray, col: np.ndarray, half_h: float = 0.038) -> None:
    """Bake 3D spiraling golden tinsel ribbon right into the tree mesh (0 extra draw calls!)."""
    n = len(pts)
    verts: list[list[float]] = []
    for i in range(n):
        p = pts[i]
        out_xz = math.hypot(float(p[0]), float(p[2]))
        ox = float(p[0]) / max(out_xz, 1e-4) * 0.022
        oz = float(p[2]) / max(out_xz, 1e-4) * 0.022
        verts.append([float(p[0]) + ox, float(p[1]) + half_h, float(p[2]) + oz])
        verts.append([float(p[0]) + ox, float(p[1]) - half_h, float(p[2]) + oz])
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    for i in range(n - 1):
        # Skip segments deeply occluded on the rear (-Z) side of the tree
        mid_z = 0.5 * (float(pts[i][2]) + float(pts[i + 1][2]))
        mid_r = max(math.hypot(0.5 * (float(pts[i][0]) + float(pts[i + 1][0])), mid_z), 1e-4)
        if mid_z / mid_r < -0.42:
            continue
        a, b = i * 2, (i + 1) * 2
        # Outward facing double-sided shimmer ribbon
        tris.extend(([a, b, b + 1], [a, b + 1, a + 1]))
        sh = F32(0.92 + 0.16 * (i & 1))
        cols.extend((col * sh, col * sh * F32(0.90)))
    if tris:
        mp.add_mesh(np.asarray(verts, F32), np.asarray(tris, I32), np.asarray(cols, F32), MAT_METAL, emissive=0.38)


def _get_tree_template(variant: str) -> dict:
    key = variant if variant in _TREE_VARIANTS else "cozy_lodge"
    cached = _TREE_CACHE.get(key)
    if cached is not None:
        return cached

    mp = _MeshPack()
    if key == "starlight_chapel":
        pine_deep = hex_rgb("#0b3228")
        pine_mid = hex_rgb("#165644")
        pine_hi = hex_rgb("#267a62")
        snow_col = hex_rgb("#c8ddf6")
        frost_amt = 0.34
        garland_col = hex_rgb("#f5d98a")
    elif key == "snowy_courtyard":
        pine_deep = hex_rgb("#0c3420")
        pine_mid = hex_rgb("#165a34")
        pine_hi = hex_rgb("#267e48")
        snow_col = hex_rgb("#d2e4fa")
        frost_amt = 0.48
        garland_col = hex_rgb("#ffd04c")
    else:
        pine_deep = hex_rgb("#0c381f")
        pine_mid = hex_rgb("#186234")
        pine_hi = hex_rgb("#2c884a")
        snow_col = None
        frost_amt = 0.0
        garland_col = hex_rgb("#ffcd42")

    # 1. Quilted Crimson-and-Gold Tree Skirt
    skirt_r = 1.88
    n_sk = 12
    sk_ang = np.linspace(0.0, math.tau, n_sk, endpoint=False, dtype=F32)
    sk_verts = [[0.0, 0.065, 0.0]]
    for i in range(n_sk):
        a = float(sk_ang[i])
        sk_verts.append([math.cos(a) * skirt_r * 0.88, 0.032, math.sin(a) * skirt_r * 0.88])
    for i in range(n_sk):
        a = float(sk_ang[i])
        sk_verts.append([math.cos(a) * skirt_r, 0.015, math.sin(a) * skirt_r])
    sk_tris, sk_cols, sk_mats = [], [], []
    crim_a = hex_rgb("#a81c2c")
    crim_b = hex_rgb("#c82638")
    gold_trim = hex_rgb("#f4c442")
    for i in range(n_sk):
        j = (i + 1) % n_sk
        c_p = crim_a if (i % 2 == 0) else crim_b
        sk_tris.append([0, 1 + j, 1 + i])
        sk_cols.append(c_p)
        sk_mats.append(MAT_TERRAIN)
        sk_tris.extend(([1 + i, 1 + j, 1 + n_sk + j], [1 + i, 1 + n_sk + j, 1 + n_sk + i]))
        sk_cols.extend((gold_trim, gold_trim * F32(0.90)))
        sk_mats.extend((MAT_METAL, MAT_METAL))
    mp.add_mesh(np.asarray(sk_verts, F32), np.asarray(sk_tris, I32), np.asarray(sk_cols, F32), np.asarray(sk_mats, U8))

    # 2. Sturdy Cedar Trunk Base
    mp.add_frustum(0.0, 0.04, 0.0, 0.25, 0.17, 1.05, n_seg=7,
                   shell_col=hex_rgb("#5c361e"), mat=MAT_WOOD, cap_top=False)

    # 3. Eight Staggered Multi-Tier Sculpted Fluted Evergreen Pine Bough Skirts (y = 0.68 .. 4.92)
    tiers = (
        (0.68, 1.56, 1.78, 1.10, 10),
        (1.24, 2.08, 1.56, 0.94, 10),
        (1.78, 2.58, 1.36, 0.80, 9),
        (2.30, 3.06, 1.15, 0.66, 9),
        (2.80, 3.52, 0.96, 0.54, 8),
        (3.28, 3.96, 0.77, 0.40, 8),
        (3.74, 4.42, 0.56, 0.24, 7),
        (4.20, 4.94, 0.36, 0.04, 7),
    )
    for k, (yb, yt, rb, rt, nl) in enumerate(tiers):
        _add_fluted_pine_tier(
            mp, yb, yt, rb, rt, nl, phase=k * 0.51,
            pine_deep=pine_deep, pine_mid=pine_mid, pine_hi=pine_hi,
            snow_col=snow_col, frost_amt=frost_amt * (0.76 + 0.04 * k),
        )

    def _tree_surface_r(y: float) -> float:
        u = max(0.0, min(1.0, (y - 0.68) / (4.92 - 0.68)))
        return 1.80 * ((1.0 - u) ** 0.94) + 0.06

    # 4. Spiraling 3D Golden Tinsel Garland Baked Directly Into Static Tree Mesh (ultra-fast!)
    n_g = 72
    g_pts = np.empty((n_g, 3), F32)
    for i in range(n_g):
        u = i / (n_g - 1)
        ang = u * 4.5 * math.tau + 0.4
        scallop = 0.072 * abs(math.sin(ang * 3.5))
        gy = 0.95 + 3.68 * u - scallop
        gr = _tree_surface_r(gy) + 0.068
        g_pts[i] = [math.cos(ang) * gr, gy, math.sin(ang) * gr]
    _add_baked_garland_ribbon(mp, g_pts, garland_col, half_h=0.042)

    # 5. Glossy Multicolored 3D Glass Ornament Baubles + Specular Glints (front/side hemisphere!)
    bauble_pal = (
        hex_rgb("#ec2038"),  # crimson
        hex_rgb("#ffc836"),  # gold
        hex_rgb("#266ef2"),  # sapphire
        hex_rgb("#ff62a4"),  # rose-pink
        hex_rgb("#2ce296"),  # mint
        hex_rgb("#d6e2f8"),  # silver
    )
    rng = np.random.default_rng(1225)
    bauble_glints: list[list[float]] = []
    bauble_glint_cols: list[np.ndarray] = []
    n_baubles = 44
    for bi in range(n_baubles):
        u = (bi + 0.5) / n_baubles
        by = 0.90 + 3.62 * (u ** 0.88)
        ang = bi * 2.39996 + 0.35
        if by < 1.55 and abs(((ang - 0.92 + math.pi) % math.tau) - math.pi) < 0.44:
            ang += 0.72
        br = _tree_surface_r(by) + 0.055
        bx, bz = math.cos(ang) * br, math.sin(ang) * br
        rad = float(0.102 + 0.024 * (1.0 - u) + rng.uniform(-0.008, 0.010))
        bcol = bauble_pal[bi % len(bauble_pal)]
        # Skip baking baubles deeply occluded on the rear (-Z) side of the pine cone (never seen by camera!)
        if math.sin(ang) < -0.35:
            continue
        mp.add_octa(bx, by, bz, rad, rad * 1.05, rad, bcol, mat=MAT_METAL, emissive=0.28, yaw=ang)
        bauble_glints.append([bx + math.cos(ang) * rad * 0.55, by + rad * 0.35, bz + math.sin(ang) * rad * 0.55])
        bauble_glint_cols.append(bcol * F32(0.45) + hex_rgb("#ffffff") * F32(0.55))

    # 6. Hanging Striped Candy Canes & Small Golden Star Ornaments (visible front/side hemisphere!)
    candy_r = hex_rgb("#ec2438")
    candy_w = hex_rgb("#fff8f4")
    for ci in range(8):
        cy = 1.25 + ci * 0.38
        ang = ci * 2.15 + 1.10
        if math.sin(ang) < -0.28:
            ang = math.pi - ang  # wrap to lush visible front hemisphere!
        cr = _tree_surface_r(cy) + 0.075
        cx, cz = math.cos(ang) * cr, math.sin(ang) * cr
        out_x, out_z = math.cos(ang), math.sin(ang)
        tan_x, tan_z = -out_z, out_x
        p0 = v3(cx, cy - 0.14, cz)
        p1 = v3(cx, cy - 0.02, cz)
        p2 = v3(cx + tan_x * 0.04, cy + 0.06, cz + tan_z * 0.04)
        p3 = v3(cx + tan_x * 0.10, cy + 0.02, cz + tan_z * 0.10)
        mp.add_prism_seg(p0, p1, 0.025, 0.025, candy_r, mat=MAT_CHAR, emissive=0.18)
        mp.add_prism_seg(p1, p2, 0.025, 0.025, candy_w, mat=MAT_CHAR, emissive=0.22)
        mp.add_prism_seg(p2, p3, 0.025, 0.023, candy_r, mat=MAT_CHAR, emissive=0.18)

    star_gold = hex_rgb("#ffe060")
    for si in range(8):
        sy = 1.48 + si * 0.39
        ang = si * 2.55 + 0.25
        if math.sin(ang) < -0.28:
            ang = math.pi - ang
        sr = _tree_surface_r(sy) + 0.080
        mp.add_star_3d(
            math.cos(ang) * sr, sy, math.sin(ang) * sr,
            r_outer=0.122, r_inner=0.050, depth=0.028,
            color=star_gold, n_pts=4, mat=MAT_STAR, emissive=0.58, yaw=-ang + math.pi * 0.5,
        )

    # 7. Festive Ring of Varied Wrapped Presents Nested Under the Front/Side Lower Branches!
    gift_specs = (
        (0.18, 1.24, 0.44, 0.34, 0.40, "#d92638", "#ffd44c"),
        (0.76, 1.32, 0.38, 0.30, 0.36, "#2874e8", "#f6f8ff"),
        (1.32, 1.18, 0.48, 0.38, 0.42, "#24a862", "#ffd24a"),
        (1.86, 1.36, 0.36, 0.28, 0.34, "#ff6ea8", "#fff6d8"),
        (2.42, 1.24, 0.44, 0.34, 0.38, "#9654f0", "#5eeeff"),
        (2.98, 1.30, 0.42, 0.32, 0.38, "#f0942e", "#e8283c"),
        (5.76, 1.16, 0.36, 0.28, 0.34, "#e8edf8", "#e82c40"),
    )
    for gi, (ga, gr, gsx, gsy, gsz, bhex, rhex) in enumerate(gift_specs):
        _add_wrapped_present_to_pack(
            mp, math.cos(ga) * gr, 0.04, math.sin(ga) * gr,
            gsx, gsy, gsz, yaw=-ga + 0.45 * math.sin(gi),
            box_col=hex_rgb(bhex), rib_col=hex_rgb(rhex),
        )

    # 8. 64 Twinkling Multicolored Fairy-Light Bulbs Woven Through All 8 Bough Tiers
    n_bulbs = 64
    bulb_pts = np.empty((n_bulbs, 3), F32)
    bulb_cols = np.empty((n_bulbs, 3), F32)
    bulb_ph = np.empty(n_bulbs, F32)
    bulb_frq = np.empty(n_bulbs, F32)
    for i in range(n_bulbs):
        u = (i + 0.5) / n_bulbs
        by = 0.84 + 3.86 * (u ** 0.90)
        ang = i * 1.93 + 0.15
        br = _tree_surface_r(by) + 0.088
        bulb_pts[i] = [math.cos(ang) * br, by, math.sin(ang) * br]
        bulb_cols[i] = _LIGHT_PALETTE[i % len(_LIGHT_PALETTE)]
        bulb_ph[i] = float(rng.uniform(0.0, math.tau))
        bulb_frq[i] = float(rng.uniform(2.0, 3.8))

    mesh = mp.build()
    mv, mt, mc, mm, me = mesh
    mn = _compute_tri_normals(mv, mt)
    mesh_front = _cull_front_mesh(mv, mt, mc, mm, me, mn, nz_min=-0.56, ny_min=-0.92)

    g_arr = np.asarray(bauble_glints, F32)
    g_xz = g_arr[:, [0, 2]]
    g_xz = g_xz / np.maximum(np.linalg.norm(g_xz, axis=-1, keepdims=True), F32(1e-4))
    b_xz = bulb_pts[:, [0, 2]]
    b_xz = b_xz / np.maximum(np.linalg.norm(b_xz, axis=-1, keepdims=True), F32(1e-4))

    data = {
        "mesh": (mv, mt, mc, mm, me, mn),
        "mesh_front": mesh_front,
        "bulb_pts": bulb_pts,
        "bulb_xz": b_xz,
        "bulb_cols": bulb_cols,
        "bulb_ph": bulb_ph,
        "bulb_frq": bulb_frq,
        "glint_pts": g_arr,
        "glint_xz": g_xz,
        "glint_cols": np.asarray(bauble_glint_cols, F32),
        "world_cache": {},
    }
    _TREE_CACHE[key] = data
    return data


def _sway_bauble_surface(lx, ly, lz, base_col):
    """Crimson-and-gold striped glossy bauble pattern for Chonk's paw-batting ornament."""
    out = base_col.copy()
    band = np.abs(ly) < F32(0.18)
    zigzag = np.abs(ly - F32(0.32) * np.sin(np.arctan2(lx, lz) * F32(6.0))) < F32(0.11)
    m = band | zigzag
    if m.any():
        out[m] = _COL_GOLD_STRIPE
    cap = ly > F32(0.80)
    if cap.any():
        out[cap] = _COL_GOLD_CAP
    return out


def draw_christmas_tree_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    scale: float = 1.0,
    t: float = 0.0,
    beat: float = 0.0,
    energy: float = 0.5,
    variant: str = "cozy_lodge",
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    sway_bauble: float = 0.0,
    include_static: bool = True,
    include_dynamic: bool = True,
    front_cull: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Huge sculpted 8-tier Christmas tree with tinsel, baubles, gifts & Holy Spirit Dove topper.

    Returns `(dove_world_pos, bauble_world_pos)` as float32 `(3,)` vectors.
    """
    origin = v3(pos)
    sc = max(float(scale), 1e-4)
    ldir, pls = _prep_lights(light_dir, point_lights)
    tmpl = _get_tree_template(variant)

    # Cache world-transformed static tree vertices, bulb positions & glint positions!
    wcache = tmpl["world_cache"]
    wkey = (bool(front_cull),) + _pos_key(origin, 0.0, sc)
    wdata = wcache.get(wkey)
    mv, mt, mc, mm, me, mn = tmpl["mesh_front"] if front_cull else tmpl["mesh"]
    if wdata is None:
        if len(wcache) >= 8:
            wcache.clear()
        vw = _xform_verts(mv, origin, None, sc)
        gl_w = _xform_verts(tmpl["glint_pts"], origin, None, sc)
        b_w = _xform_verts(tmpl["bulb_pts"], origin, None, sc)
        core_w = np.stack(
            (
                origin + v3(0.0, 1.55 * sc, 0.45 * sc),
                origin + v3(0.0, 2.75 * sc, 0.35 * sc),
                origin + v3(0.0, 3.85 * sc, 0.22 * sc),
            ),
            axis=0,
        ).astype(F32)
        wdata = (vw, gl_w, b_w, core_w)
        wcache[wkey] = wdata
    else:
        vw, gl_w, b_w, core_w = wdata

    # 1. Single ultra-fast batched draw of skirt, trunk, 8 fluted pine tiers, 3D tinsel, baubles, canes, stars & gifts!
    if include_static:
        rasterize_triangles(
            fb, cam, vw, mt, mc, normals=mn, mat_ids=mm,
            light_dir=ldir, light_col=(0.98, 0.93, 0.84),
            amb_sky=(0.28, 0.32, 0.40), amb_gnd=(0.16, 0.13, 0.11),
            point_lights=pls, cull_back=True, emissive=me,
            spec_strength=0.34, spec_power=28.0,
        )

    sw = float(max(-1.05, min(1.05, sway_bauble)))
    anchor_w = origin + v3(1.02 * sc, 1.46 * sc, 1.30 * sc)
    cord_len = 0.30 * sc
    bauble_world_pos = (
        anchor_w
        + v3(
            math.sin(sw) * cord_len,
            -math.cos(sw) * cord_len,
            math.sin(sw * 0.6) * 0.35 * cord_len,
        )
    ).astype(F32)
    dove_world_pos = (origin + v3(0.0, 4.98 * sc, 0.0)).astype(F32)

    if not include_dynamic:
        return dove_world_pos, bauble_world_pos

    # 2. Prominent low front-right dangling shiny crimson-and-gold bauble (for Chonk to paw-bat!)
    draw_line_3d(fb, cam, anchor_w, bauble_world_pos, _COL_GOLD_CORD, width_px=0.95, mat_id=MAT_METAL)
    draw_ellipsoid_3d(
        fb, cam, bauble_world_pos, 0.150 * sc, _COL_CRIMSON_BAUBLE,
        rot=_rot_z(sw * 0.85), mat_id=MAT_METAL, light_dir=ldir,
        point_lights=pls, spec=0.88, spec_power=38.0, emissive=0.32,
        surface_fn=_sway_bauble_surface, rim_color=_COL_GOLD_GLINT, rim_strength=0.38,
    )

    # 3. Single Batched soft_splat: Bauble Glints + Inner Tree Glow + Twinkling Bulbs + Bauble Spark + Dove Aura!
    st = fb.get_stamper()
    bt = float(max(0.0, min(1.5, beat)))
    en = float(max(0.0, min(1.5, energy)))

    # 4. Radiant Holy Spirit Dove crowning the peak of the Christmas tree (~5.56u top)!
    dove_splats: list = []
    draw_holy_spirit_dove_3d(
        fb, cam, dove_world_pos, yaw=0.0, scale=sc * 1.06,
        t=t, energy=en, light_dir=ldir, point_lights=pls, splat_collector=dove_splats,
    )

    vx = float(cam.pos[0] - origin[0])
    vz = float(cam.pos[2] - origin[2])
    vn = max(math.hypot(vx, vz), 1e-4)
    cvx, cvz = F32(vx / vn), F32(vz / vn)

    s_pts_l: list[np.ndarray] = []
    s_rad_l: list[np.ndarray] = []
    s_col_l: list[np.ndarray] = []
    s_dz_l: list[np.ndarray] = []
    s_rlo_l: list[np.ndarray] = []
    s_rhi_l: list[np.ndarray] = []

    if dove_splats:
        dp, dr, dc, ddz, rlo, rhi = dove_splats[0]
        s_pts_l.append(dp)
        s_rad_l.append(dr)
        s_col_l.append(dc)
        s_dz_l.append(np.array([ddz], F32))
        s_rlo_l.append(np.array([rlo], F32))
        s_rhi_l.append(np.array([rhi], F32))

    # Warm inner golden holiday glow breathing softly through the pine boughs!
    s_pts_l.append(core_w)
    s_rad_l.append(np.array([1.25 * sc, 0.96 * sc, 0.68 * sc], F32))
    s_col_l.append(np.broadcast_to((_COL_TREE_WARM_GLOW * F32(0.13 + 0.05 * bt + 0.04 * en)).reshape(1, 3), (3, 3)))
    s_dz_l.append(np.full(3, F32(-0.18), F32))
    s_rlo_l.append(np.full(3, F32(2.2), F32))
    s_rhi_l.append(np.full(3, F32(8.5), F32))

    g_front = (tmpl["glint_xz"][:, 0] * cvx + tmpl["glint_xz"][:, 1] * cvz) > F32(-0.18)
    g_sel = np.flatnonzero(g_front)
    if len(g_sel) > 0:
        ng = len(g_sel)
        s_pts_l.append(gl_w[g_sel])
        s_rad_l.append(np.full(ng, F32(0.048 * sc), F32))
        s_col_l.append(tmpl["glint_cols"][g_sel] * F32(0.72 + 0.24 * bt))
        s_dz_l.append(np.full(ng, F32(-0.08), F32))
        s_rlo_l.append(np.full(ng, F32(0.45), F32))
        s_rhi_l.append(np.full(ng, F32(1.05), F32))

    b_front = (tmpl["bulb_xz"][:, 0] * cvx + tmpl["bulb_xz"][:, 1] * cvz) > F32(-0.18)
    b_sel = np.flatnonzero(b_front)
    if len(b_sel) > 0:
        nb = len(b_sel)
        t32 = F32(t)
        tw1 = np.sin(t32 * tmpl["bulb_frq"][b_sel] + tmpl["bulb_ph"][b_sel])
        tw2 = np.cos(t32 * F32(1.7) + tmpl["bulb_ph"][b_sel] * F32(1.9))
        tw = np.clip((F32(0.48) + F32(0.38) * tw1 + F32(0.18) * tw2) * F32(0.88 + 0.30 * bt + 0.22 * en), F32(0.24), F32(1.48))
        bcols = tmpl["bulb_cols"][b_sel] * tw[:, None]
        bw_sel = b_w[b_sel]
        # Halo + core merged into ONE single batched projection + soft_splat!
        s_pts_l.extend((bw_sel, bw_sel))
        s_rad_l.extend((np.full(nb, F32(0.170 * sc), F32), np.full(nb, F32(0.060 * sc), F32)))
        s_col_l.extend((bcols * F32(0.46), bcols * F32(0.78) + F32(0.32)))
        s_dz_l.extend((np.full(nb, F32(-0.06), F32), np.full(nb, F32(-0.10), F32)))
        s_rlo_l.extend((np.full(nb, F32(1.10), F32), np.full(nb, F32(0.55), F32)))
        s_rhi_l.extend((np.full(nb, F32(3.10), F32), np.full(nb, F32(1.30), F32)))

    if abs(sw) > 0.06:
        s_pts_l.append((bauble_world_pos + v3(0.0, 0.06 * sc, 0.08 * sc)).reshape(1, 3))
        s_rad_l.append(np.array([0.18 * sc], F32))
        s_col_l.append((_COL_GOLD_GLINT * F32(min(1.1, abs(sw) * 1.4))).reshape(1, 3))
        s_dz_l.append(np.array([-0.08], F32))
        s_rlo_l.append(np.array([0.95], F32))
        s_rhi_l.append(np.array([2.60], F32))

    all_pts = np.concatenate(s_pts_l, axis=0)
    sx, sy, sd, ok = cam.project(all_pts)
    if ok.any():
        vi = np.flatnonzero(ok)
        all_rad = np.concatenate(s_rad_l, axis=0)[vi]
        all_col = np.concatenate(s_col_l, axis=0)[vi]
        all_dz = np.concatenate(s_dz_l, axis=0)[vi]
        all_rlo = np.concatenate(s_rlo_l, axis=0)[vi]
        all_rhi = np.concatenate(s_rhi_l, axis=0)[vi]
        rpx = np.clip(cam.pixel_radius(all_rad, sd[vi]), all_rlo, all_rhi)
        st.soft_splat(fb, sx[vi], sy[vi], sd[vi] + all_dz, rpx, all_col, additive=True, mat_id=MAT_GLOW, depth_test=True)

    return dove_world_pos, bauble_world_pos


# -----------------------------------------------------------------------------
# 3. Loving 3D Nativity Set / Crèche (~2.6w x 2.0h at scale=1.0)
# -----------------------------------------------------------------------------
def _build_nativity_static_mesh(snow_dusted: bool = False):
    """Pre-cache table, stable, manger, Mary, Joseph, Baby Jesus, 2 lambs, donkey, Magi & Star in 1 mesh!"""
    mp = _MeshPack()

    wood_dark = hex_rgb("#482a16")
    wood_mid = hex_rgb("#6c4224")
    wood_warm = hex_rgb("#8a5832")
    wood_roof = hex_rgb("#54311b")
    wood_roof_hi = hex_rgb("#744628")
    straw = hex_rgb("#d6a642")
    straw_hi = hex_rgb("#ebc25e")
    runner_red = hex_rgb("#9a1b2b")
    runner_gold = hex_rgb("#e4b43e")

    # 1. Warm Timber Display Table / Crèche Platform (y = 0.0 .. 0.60, w = 2.60, d = 1.32)
    mp.add_box(0.0, 0.56, 0.0, 1.30, 0.045, 0.66, wood_mid, mat=MAT_WOOD,
               face_tint=(1.0, 0.85, 1.18, 0.6, 0.94, 0.94))
    mp.add_box(0.0, 0.49, 0.0, 1.20, 0.032, 0.58, wood_dark, mat=MAT_WOOD)
    mp.add_box(0.0, 0.608, 0.02, 1.24, 0.008, 0.60, runner_red, mat=MAT_TERRAIN)
    mp.add_box(0.0, 0.614, 0.58, 1.24, 0.008, 0.035, runner_gold, mat=MAT_METAL, emissive=0.12)
    for lx in (-1.12, 1.12):
        for lz in (-0.50, 0.50):
            mp.add_box(lx, 0.26, lz, 0.065, 0.26, 0.065, wood_dark, mat=MAT_WOOD)

    # 2. Golden Straw Floor Bed Inside the Stable
    mp.add_box(0.0, 0.632, 0.02, 1.08, 0.024, 0.48, straw, mat=MAT_TERRAIN,
               face_tint=(0.95, 0.85, 1.10, 0.6, 0.92, 0.92))
    for hx, hz, hyaw in ((-0.65, 0.20, 0.4), (0.62, 0.18, -0.5), (-0.15, 0.34, 0.2), (0.28, -0.18, 0.8)):
        mp.add_box(hx, 0.652, hz, 0.16, 0.015, 0.09, straw_hi, yaw=hyaw, mat=MAT_TERRAIN)

    # 3. Carved Open-Front Wooden Stable (4 Corner Posts, Back Plank Wall & Shingled Gable Roof)
    for px in (-1.04, 1.04):
        for pz in (-0.44, 0.42):
            mp.add_box(px, 1.07, pz, 0.055, 0.46, 0.055, wood_dark, mat=MAT_WOOD)
    for side in (-1.04, 1.04):
        mp.add_box(side, 1.50, -0.01, 0.052, 0.048, 0.48, wood_warm, mat=MAT_WOOD)
    for pi in range(5):
        py = 0.72 + pi * 0.18
        c_pl = wood_mid if (pi % 2 == 0) else wood_dark * F32(1.10)
        mp.add_box(0.0, py, -0.45, 1.04, 0.082, 0.032, c_pl, mat=MAT_WOOD)
    mp.add_box(0.0, 1.66, -0.45, 0.62, 0.10, 0.030, wood_mid, mat=MAT_WOOD)
    mp.add_box(0.0, 1.82, -0.45, 0.30, 0.08, 0.028, wood_mid, mat=MAT_WOOD)

    # Rustic pitched shingled gable roof (+ optional sparkling winter snow blanket in courtyard!)
    mp.add_box(-0.62, 1.72, 0.00, 0.72, 0.048, 0.62, wood_roof, roll=0.39, mat=MAT_WOOD,
               face_tint=(1.0, 0.88, 1.18, 0.68, 0.94, 0.94))
    mp.add_box(+0.62, 1.72, 0.00, 0.72, 0.048, 0.62, wood_roof, roll=-0.39, mat=MAT_WOOD,
               face_tint=(1.0, 0.88, 1.18, 0.68, 0.94, 0.94))
    for sy_off, sx_off in ((0.06, 0.42), (-0.11, 0.86)):
        mp.add_box(-sx_off, 1.76 + sy_off, 0.00, 0.22, 0.026, 0.635, wood_roof_hi, roll=0.39, mat=MAT_WOOD)
        mp.add_box(+sx_off, 1.76 + sy_off, 0.00, 0.22, 0.026, 0.635, wood_roof_hi, roll=-0.39, mat=MAT_WOOD)
    mp.add_box(0.0, 1.98, 0.00, 0.075, 0.062, 0.65, wood_warm, mat=MAT_WOOD)
    if snow_dusted:
        snow_c = hex_rgb("#edf5ff")
        mp.add_box(-0.60, 1.78, 0.00, 0.70, 0.032, 0.63, snow_c, roll=0.39, mat=MAT_SNOW, emissive=0.14)
        mp.add_box(+0.60, 1.78, 0.00, 0.70, 0.032, 0.63, snow_c, roll=-0.39, mat=MAT_SNOW, emissive=0.14)
        mp.add_box(0.0, 2.04, 0.00, 0.095, 0.038, 0.66, snow_c, mat=MAT_SNOW, emissive=0.16)

    # Tiny cozy hanging stable brass lantern under the gable peak
    mp.add_box(0.0, 1.70, 0.36, 0.045, 0.070, 0.045, hex_rgb("#ffe07c"), mat=MAT_GLOW, emissive=1.15)
    mp.add_box(0.0, 1.78, 0.36, 0.060, 0.016, 0.060, hex_rgb("#c8983c"), mat=MAT_METAL)

    # 4. Gleaming Radiant Star of Bethlehem Hovering Above Roof Peak!
    mp.add_star_3d(0.0, 2.24, 0.08, r_outer=0.26, r_inner=0.072, depth=0.046,
                   color=hex_rgb("#fff096"), n_pts=4, mat=MAT_STAR, emissive=0.92)

    # 5. Sculpted Dark-Walnut X-Leg Manger + Warm Golden Hay Bed + Baked Baby Jesus (for fast wide shots!)
    for mx in (-0.19, 0.19):
        mp.add_box(mx, 0.73, 0.10, 0.028, 0.135, 0.032, wood_dark, pitch=0.52, mat=MAT_WOOD)
        mp.add_box(mx, 0.73, 0.10, 0.028, 0.135, 0.032, wood_dark, pitch=-0.52, mat=MAT_WOOD)
    mp.add_box(0.0, 0.81, 0.19, 0.23, 0.060, 0.024, wood_mid, pitch=-0.38, mat=MAT_WOOD)
    mp.add_box(0.0, 0.81, 0.01, 0.23, 0.060, 0.024, wood_mid, pitch=+0.38, mat=MAT_WOOD)
    mp.add_box(0.0, 0.83, 0.10, 0.20, 0.042, 0.095, straw_hi, mat=MAT_TERRAIN, emissive=0.22)
    # Baked swaddled Baby Jesus + peaceful head (overdrawn smoothly with ellipsoids in close-up!)
    mp.add_octa(0.04, 0.87, 0.11, 0.115, 0.065, 0.072, _COL_SWADDLE, mat=MAT_CHAR, emissive=0.28)
    mp.add_octa(-0.07, 0.92, 0.14, 0.062, 0.062, 0.062, _COL_SKIN_BABY, mat=MAT_CHAR, emissive=0.28)

    # 6. Mary (Kneeling Gently Left of Manger: Rich Sky-Blue Veil & Mantle Over Cream Robe + Face)
    mary_x, mary_z, mary_yaw = -0.48, 0.02, 0.44
    cream = hex_rgb("#f0e6d2")
    mary_blue = hex_rgb("#266ed4")
    mary_blue_hi = hex_rgb("#4a98f2")
    mp.add_frustum(mary_x, 0.64, mary_z, 0.175, 0.115, 0.44, n_seg=8,
                   shell_col=cream, top_col=cream, mat=MAT_CHAR)
    mp.add_frustum(mary_x - 0.028, 0.64, mary_z - 0.025, 0.192, 0.126, 0.45, n_seg=7,
                   shell_col=mary_blue, top_col=mary_blue_hi, mat=MAT_CHAR, emissive=0.06)
    mp.add_box(mary_x - 0.02, 1.19, mary_z - 0.03, 0.114, 0.118, 0.104, mary_blue_hi,
               yaw=mary_yaw, pitch=0.18, mat=MAT_CHAR, emissive=0.08)
    mp.add_octa(-0.45, 1.18, 0.05, 0.086, 0.086, 0.086, _COL_SKIN_BABY, mat=MAT_CHAR, emissive=0.12)
    mp.add_prism_seg((mary_x + 0.05, 1.00, mary_z + 0.06), (mary_x + 0.14, 0.94, mary_z + 0.12),
                     0.040, 0.032, mary_blue_hi, mat=MAT_CHAR, emissive=0.06)

    # 7. Joseph (Kneeling Reverently Right of Manger: Rich Chestnut/Ochre Cloak + Face + Shepherd's Staff)
    jos_x, jos_z, jos_yaw = 0.49, -0.02, -0.46
    jos_tunic = hex_rgb("#683d20")
    jos_cloak = hex_rgb("#a8642c")
    jos_cloak_hi = hex_rgb("#c6803e")
    mp.add_frustum(jos_x, 0.64, jos_z, 0.185, 0.128, 0.54, n_seg=8,
                   shell_col=jos_tunic, top_col=jos_cloak, mat=MAT_CHAR)
    mp.add_frustum(jos_x + 0.028, 0.65, jos_z - 0.02, 0.195, 0.138, 0.52, n_seg=7,
                   shell_col=jos_cloak, top_col=jos_cloak_hi, mat=MAT_CHAR, emissive=0.05)
    mp.add_box(jos_x + 0.02, 1.30, jos_z - 0.02, 0.116, 0.112, 0.106, jos_cloak_hi,
               yaw=jos_yaw, pitch=0.16, mat=MAT_CHAR, emissive=0.05)
    mp.add_octa(0.46, 1.29, 0.02, 0.090, 0.090, 0.090, _COL_SKIN_JOSEPH, mat=MAT_CHAR, emissive=0.10)
    mp.add_octa(0.44, 1.23, 0.07, 0.070, 0.055, 0.060, _COL_BEARD_JOSEPH, mat=MAT_CHAR)
    # Rustic curved shepherd's staff
    staff_p0 = v3(jos_x + 0.22, 0.64, jos_z + 0.12)
    staff_p1 = v3(jos_x + 0.20, 1.34, jos_z + 0.14)
    staff_p2 = v3(jos_x + 0.15, 1.44, jos_z + 0.16)
    staff_p3 = v3(jos_x + 0.10, 1.39, jos_z + 0.17)
    mp.add_prism_seg(staff_p0, staff_p1, 0.024, 0.021, wood_dark, mat=MAT_WOOD)
    mp.add_prism_seg(staff_p1, staff_p2, 0.021, 0.018, wood_dark, mat=MAT_WOOD)
    mp.add_prism_seg(staff_p2, staff_p3, 0.018, 0.016, wood_dark, mat=MAT_WOOD)

    # 8. Two Adorable Fluffy Creamy-White Little Lambs Baked Right Into the Static Mesh!
    wool = hex_rgb("#f5f0e6")
    lamb_face = hex_rgb("#34251e")
    for lx, lz, fx in ((-0.82, 0.25, 1.0), (0.82, 0.26, -1.0)):
        mp.add_octa(lx, 0.74, lz, 0.145, 0.110, 0.105, wool, mat=MAT_SNOW, emissive=0.10)
        mp.add_octa(lx - fx * 0.06, 0.76, lz - 0.02, 0.105, 0.095, 0.095, wool * F32(0.96), mat=MAT_SNOW, emissive=0.10)
        mp.add_octa(lx + fx * 0.12, 0.80, lz + 0.04, 0.068, 0.064, 0.064, lamb_face, mat=MAT_CHAR)
        mp.add_octa(lx + fx * 0.10, 0.86, lz + 0.03, 0.045, 0.038, 0.042, wool, mat=MAT_SNOW, emissive=0.12)
        for ez in (-0.055, 0.055):
            mp.add_box(lx + fx * 0.10, 0.81, lz + 0.04 + ez, 0.022, 0.036, 0.018, lamb_face, mat=MAT_CHAR)

    # 9. Sweet Little Brown Donkey Peeking Affectionately from Right-Back Side!
    dk_body = hex_rgb("#5e3f2d")
    dk_dark = hex_rgb("#3e281c")
    dk_muzz = hex_rgb("#e0cdb8")
    mp.add_box(0.82, 0.80, -0.22, 0.17, 0.13, 0.11, dk_body, yaw=-0.55, mat=MAT_CHAR)
    mp.add_box(0.73, 0.96, -0.13, 0.088, 0.13, 0.078, dk_body, yaw=-0.55, pitch=0.24, mat=MAT_CHAR)
    mp.add_box(0.67, 1.06, -0.06, 0.078, 0.075, 0.098, dk_body, yaw=-0.58, mat=MAT_CHAR)
    mp.add_box(0.61, 1.04, 0.00, 0.058, 0.052, 0.056, dk_muzz, yaw=-0.58, mat=MAT_CHAR)
    mp.add_prism_seg((0.69, 1.12, -0.09), (0.64, 1.32, -0.12), 0.026, 0.015, dk_dark, mat=MAT_CHAR)
    mp.add_prism_seg((0.73, 1.12, -0.06), (0.78, 1.30, -0.04), 0.026, 0.015, dk_dark, mat=MAT_CHAR)

    # 10. Gleaming Golden / Emerald / Ruby Magi Gift Vessels Near Front of Manger!
    mp.add_frustum(-0.26, 0.64, 0.38, 0.058, 0.074, 0.12, n_seg=7,
                   shell_col=hex_rgb("#ffc838"), top_col=hex_rgb("#fff09c"),
                   mat=MAT_METAL, emissive=0.34)
    mp.add_octa(0.00, 0.71, 0.42, 0.072, 0.068, 0.072, hex_rgb("#24d87c"), mat=MAT_METAL, emissive=0.32)
    mp.add_frustum(0.26, 0.64, 0.38, 0.052, 0.068, 0.13, n_seg=7,
                   shell_col=hex_rgb("#e82c4e"), top_col=hex_rgb("#ffd24c"),
                   mat=MAT_METAL, emissive=0.32)

    mv, mt, mc, mm, me = mp.build()
    mn = _compute_tri_normals(mv, mt)
    # Pre-bake warm golden manger candlelight directly into emissive (zero per-frame point_lights loop!)
    tri_cen = (mv[mt[:, 0]] + mv[mt[:, 1]] + mv[mt[:, 2]]) * F32(1.0 / 3.0)
    dv_m = v3(0.0, 0.88, 0.11)[None, :] - tri_cen
    d2_m = np.sum(dv_m * dv_m, axis=-1, keepdims=True)
    d_m = np.sqrt(np.maximum(d2_m, F32(1e-6)))
    ndp_m = np.maximum(np.sum(mn * (dv_m / d_m), axis=-1, keepdims=True), F32(0.0))
    att_m = (F32(1.0) / (F32(1.0) + d2_m * F32(0.25))) * np.clip(F32(1.0) - d_m * F32(1.0 / 6.0), F32(0.0), F32(1.0))
    me = (me + mc * _COL_GOLD_MANGER[None, :] * (F32(0.84) * (F32(0.18) + F32(0.82) * ndp_m) * att_m)).astype(F32)
    return mv, mt, mc, mm, me, mn


def _build_star_flare_mesh():
    """Crisp 8-ray Star of Bethlehem golden flare mesh (wide-shot legible + zero draw_line_3d overhead!)."""
    mp = _MeshPack()
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    cols: list[np.ndarray] = []
    c_main = hex_rgb("#ffec8c")
    c_diag = hex_rgb("#ffd660")
    ray_specs = (
        (0.0, +0.68, 0.088, c_main),
        (0.0, -0.50, 0.082, c_main),
        (+0.58, 0.0, 0.082, c_main),
        (-0.58, 0.0, 0.082, c_main),
        (+0.34, +0.34, 0.052, c_diag),
        (-0.34, +0.34, 0.052, c_diag),
        (+0.34, -0.34, 0.052, c_diag),
        (-0.34, -0.34, 0.052, c_diag),
    )
    for rx, ry, hw, col in ray_specs:
        ln = math.hypot(rx, ry)
        px, py = -ry / ln * hw, rx / ln * hw
        b = len(verts)
        verts.append([px, py, 0.0])
        verts.append([-px, -py, 0.0])
        verts.append([rx, ry, 0.0])
        tris.append([b, b + 1, b + 2])
        cols.append(col)
    mp.add_mesh(np.asarray(verts, F32), np.asarray(tris, I32), np.asarray(cols, F32), MAT_STAR, emissive=1.12)
    return mp.build()


_NATIVITY_STATIC = _build_nativity_static_mesh(False)
_NATIVITY_STATIC_SNOW = _build_nativity_static_mesh(True)
_NATIVITY_STATIC_FRONT = _cull_front_mesh(*_NATIVITY_STATIC, nz_min=-0.52, ny_min=-0.86)
_NATIVITY_STATIC_SNOW_FRONT = _cull_front_mesh(*_NATIVITY_STATIC_SNOW, nz_min=-0.52, ny_min=-0.86)
_NATIVITY_STAR_FLARE = _build_star_flare_mesh()
_NATIVITY_WORLD_CACHE: dict[tuple, tuple] = {}


def draw_nativity_set_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    t: float = 0.0,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    snow_dusted: bool = False,
    include_static: bool = True,
    include_dynamic: bool = True,
    front_cull: bool = False,
) -> np.ndarray:
    """Loving 3D Nativity Set / Crèche with Baby Jesus, Mary, Joseph, lambs, donkey & Star.

    Returns `manger_world_pos` as a float32 `(3,)` vector.
    """
    origin = v3(pos)
    sc = max(float(scale), 1e-4)
    yw = float(yaw)
    ldir, pls = _prep_lights(light_dir, point_lights)

    if front_cull:
        nv, nt, nc, nm, ne, nn = _NATIVITY_STATIC_SNOW_FRONT if snow_dusted else _NATIVITY_STATIC_FRONT
    else:
        nv, nt, nc, nm, ne, nn = _NATIVITY_STATIC_SNOW if snow_dusted else _NATIVITY_STATIC
    wkey = (bool(snow_dusted), bool(front_cull)) + _pos_key(origin, yw, sc)
    wdata = _NATIVITY_WORLD_CACHE.get(wkey)
    if wdata is None:
        if len(_NATIVITY_WORLD_CACHE) >= 8:
            _NATIVITY_WORLD_CACHE.clear()
        R = _rot_y(yw)
        vw = _xform_verts(nv, origin, R, sc)
        wn = (nn @ R.T).astype(F32)
        manger_w = _xform_pt(origin, R, sc, (0.0, 0.88, 0.11))
        jesus_head_w = _xform_pt(origin, R, sc, (-0.07, 0.92, 0.14))
        star_w = _xform_pt(origin, R, sc, (0.0, 2.24, 0.08))
        lantern_w = _xform_pt(origin, R, sc, (0.0, 1.70, 0.36))
        glow_pts = np.stack((manger_w, jesus_head_w + v3(0.0, 0.02 * sc, -0.02 * sc), star_w, lantern_w), axis=0)
        wdata = (R, vw, wn, manger_w, jesus_head_w, star_w, glow_pts)
        _NATIVITY_WORLD_CACHE[wkey] = wdata
    else:
        R, vw, wn, manger_w, jesus_head_w, star_w, glow_pts = wdata

    candle_pulse = 0.92 + 0.08 * math.sin(t * 4.2) + 0.04 * math.sin(t * 7.1)
    manger_pl = (manger_w, _COL_GOLD_MANGER * F32(0.84 * candle_pulse), 2.1 * sc)

    # 1. Single batched draw of table, stable, roof, manger, Mary, Joseph, Baby Jesus, lambs, donkey, Magi & Star!
    # Warm manger candlelight is pre-baked into `ne` (scaled gently by candle_pulse -> zero point_lights loop!)
    if include_static:
        rasterize_triangles(
            fb, cam, vw, nt, nc, normals=wn, mat_ids=nm,
            light_dir=ldir, light_col=(0.95, 0.88, 0.78),
            amb_sky=(0.24, 0.25, 0.34), amb_gnd=(0.16, 0.12, 0.10),
            point_lights=pls, cull_back=True, emissive=ne * F32(candle_pulse),
            spec_strength=0.18, spec_power=22.0,
        )

    if not include_dynamic:
        return manger_w

    # 2. Close-up reverence polish (smooth ellipsoids + golden Starlight Beam onto Baby Jesus!)
    cam_dist = float(np.linalg.norm(cam.pos - manger_w))
    if cam_dist < 5.6:
        cr_pls = pls + (manger_pl,)
        R_baby = (R @ _rot_z(0.24)).astype(F32)
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(origin, R, sc, (0.04, 0.87, 0.11)),
            (0.120 * sc, 0.070 * sc, 0.076 * sc), _COL_SWADDLE, rot=R_baby,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=cr_pls,
            spec=0.14, emissive=0.26, rim_color=_COL_GOLD_HALO, rim_strength=0.38,
        )
        draw_ellipsoid_3d(
            fb, cam, jesus_head_w, 0.066 * sc, _COL_SKIN_BABY,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=cr_pls,
            spec=0.12, emissive=0.28, rim_color=_COL_GOLD_BABY, rim_strength=0.45,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(origin, R, sc, (-0.45, 1.18, 0.05)), 0.090 * sc, _COL_SKIN_BABY,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=cr_pls, spec=0.10, emissive=0.12,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(origin, R, sc, (0.46, 1.29, 0.02)), 0.094 * sc, _COL_SKIN_JOSEPH,
            mat_id=MAT_CHAR, light_dir=ldir, point_lights=cr_pls, spec=0.08, emissive=0.10,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(origin, R, sc, (0.44, 1.23, 0.07)), (0.074 * sc, 0.058 * sc, 0.064 * sc),
            _COL_BEARD_JOSEPH, mat_id=MAT_CHAR, light_dir=ldir, point_lights=cr_pls, spec=0.06,
        )
        # Soft sacred volumetric golden Starlight Beam descending gently from the Star onto Baby Jesus!
        beam_int = 0.24 + 0.04 * math.sin(t * 2.2)
        draw_volumetric_beam_3d(
            fb, cam, star_w, manger_w + v3(0.0, -0.05 * sc, 0.0),
            r_start=0.10 * sc, r_end=0.58 * sc,
            color=_COL_GOLD_STAR, intensity=beam_int, mat_id=MAT_GLOW, depth_fade=True,
        )

    # 3. Radiant Star of Bethlehem 8-ray golden flare mesh (1 fast translucent call!)
    star_pulse = 0.90 + 0.12 * math.sin(t * 2.6)
    sf_v, sf_t, sf_c, sf_m, sf_e = _NATIVITY_STAR_FLARE
    sf_sc = sc * (0.96 + 0.06 * math.sin(t * 2.6))
    sf_w = _xform_verts(sf_v, star_w, R, sf_sc)
    rasterize_triangles(
        fb, cam, sf_w, sf_t, sf_c * F32(0.72 * star_pulse), mat_ids=sf_m,
        light_dir=ldir, cull_back=False, emissive=sf_e * F32(0.75 * star_pulse),
        alpha=0.72,
    )

    # 4. Warm golden manger halo, Baby Jesus halo, Star of Bethlehem bloom & stable lantern glow!
    st = fb.get_stamper()
    gx, gy, gd, gok = cam.project(glow_pts)
    if gok.any():
        gi = np.flatnonzero(gok)
        rads = np.array([0.48 * sc, 0.24 * sc, 0.50 * sc, 0.28 * sc], F32)[gi]
        cols = np.stack(
            (
                _COL_GOLD_MANGER * F32(0.26 * candle_pulse),
                _COL_GOLD_BABY * F32(0.42 * candle_pulse),
                _COL_GOLD_STAR * F32(0.56 * star_pulse),
                _COL_GOLD_CANDLE * F32(0.32 * candle_pulse),
            ),
            axis=0,
        )[gi]
        st.soft_splat(
            fb, gx[gi], gy[gi], gd[gi] - F32(0.06),
            np.clip(cam.pixel_radius(rads, gd[gi]), F32(1.4), F32(6.5)),
            cols, additive=True, mat_id=MAT_GLOW, depth_test=True,
        )

    return manger_w


# -----------------------------------------------------------------------------
# 4. Warm Stone-Masonry Fireplace Hearth + Crackling Fire + 8 Friend Stockings
# -----------------------------------------------------------------------------
def _build_hearth_static_mesh(snow_dusted: bool = False):
    """Pre-cache stone-masonry hearth, cedar mantel, pine-holly garland, festive chimney wreath, logs & 8 stockings."""
    mp = _MeshPack()

    stone_a = hex_rgb("#5a4d47")
    stone_b = hex_rgb("#736156")
    stone_c = hex_rgb("#473e3a")
    stone_d = hex_rgb("#65554d")
    brick_in = hex_rgb("#301610")
    brick_glow = hex_rgb("#882d14")
    wood_mantel = hex_rgb("#683d20")
    wood_hi = hex_rgb("#824e2a")
    pine_a = hex_rgb("#165a30")
    pine_b = hex_rgb("#247842")
    berry_r = hex_rgb("#ef2438")
    bow_red = hex_rgb("#e02036")
    bow_hi = hex_rgb("#ff485e")
    cuff_w = hex_rgb("#faf6f0")
    log_col = hex_rgb("#3a2216")
    ember_col = hex_rgb("#ff6218")

    # 1. Hearthstone Floor Apron & Warm Glowing Firebox Interior
    mp.add_box(0.0, 0.07, 0.14, 1.50, 0.07, 0.68, stone_b, mat=MAT_TERRAIN,
               face_tint=(0.95, 0.80, 1.15, 0.5, 0.90, 0.90))
    mp.add_box(0.0, 0.74, -0.38, 0.82, 0.64, 0.10, brick_in, mat=MAT_TERRAIN, emissive=brick_glow * F32(0.42))
    mp.add_box(-0.82, 0.74, -0.02, 0.08, 0.64, 0.44, brick_in, mat=MAT_TERRAIN, emissive=brick_glow * F32(0.32))
    mp.add_box(+0.82, 0.74, -0.02, 0.08, 0.64, 0.44, brick_in, mat=MAT_TERRAIN, emissive=brick_glow * F32(0.32))

    # 2. Masonry Left/Right Pillars, Stone Keystone Lintel & Staggered Stone Chimney Breast!
    stones = (stone_a, stone_b, stone_c, stone_d)
    for row in range(5):
        ry = 0.28 + row * 0.255
        for side in (-1.0, 1.0):
            c_st = stones[(row + (0 if side < 0 else 2)) % 4]
            mp.add_box(side * 1.14, ry, 0.02, 0.32, 0.122, 0.48, c_st, mat=MAT_TERRAIN,
                       face_tint=(1.04, 0.82, 1.10, 0.60, 0.92, 0.92))
    for li, lx in enumerate((-0.78, -0.26, 0.26, 0.78)):
        mp.add_box(lx, 1.44, 0.04, 0.255, 0.120, 0.49, stones[(li + 1) % 4], mat=MAT_TERRAIN,
                   face_tint=(1.05, 0.82, 1.12, 0.65, 0.92, 0.92))
    # Staggered multi-block stone chimney masonry above mantel (y = 1.72 .. 3.16)
    chim_rows = (
        (1.88, 1.24, 0.42, (-0.82, 0.0, 0.82), (0.40, 0.40, 0.40)),
        (2.22, 1.16, 0.40, (-0.58, 0.58),      (0.56, 0.56)),
        (2.56, 1.08, 0.38, (-0.70, 0.0, 0.70), (0.35, 0.36, 0.35)),
        (2.90, 1.00, 0.36, (-0.50, 0.50),      (0.49, 0.49)),
    )
    for ri, (ry, _w, hz, cxs, hxs) in enumerate(chim_rows):
        for ci, (cx, hx) in enumerate(zip(cxs, hxs)):
            mp.add_box(cx, ry, -0.04 - ri * 0.015, hx, 0.162, hz, stones[(ri * 3 + ci) % 4],
                       mat=MAT_TERRAIN, face_tint=(1.04, 0.80, 1.10, 0.60, 0.90, 0.90))
    if snow_dusted:
        snow_c = hex_rgb("#eef6ff")
        mp.add_box(0.0, 3.09, -0.08, 1.02, 0.055, 0.39, snow_c, mat=MAT_SNOW, emissive=0.14)
        mp.add_box(0.0, 1.71, 0.18, 1.54, 0.025, 0.54, snow_c, mat=MAT_SNOW, emissive=0.12)

    # 3. Sculpted Lush Evergreen Christmas Wreath Mounted on the Chimney Breast (y=2.42, z=0.39)!
    wr_cy, wr_cz, wr_r = 2.42, 0.40, 0.44
    n_wr = 12
    for wi in range(n_wr):
        wa = wi * (math.tau / n_wr)
        wx = math.cos(wa) * wr_r
        wy = wr_cy + math.sin(wa) * wr_r
        wc = pine_a if (wi % 2 == 0) else pine_b
        mp.add_octa(wx, wy, wr_cz, 0.145, 0.145, 0.095, wc, mat=MAT_FOLIAGE, emissive=0.06, yaw=wa)
        if wi % 3 == 0:
            mp.add_octa(wx * 0.96, wy, wr_cz + 0.085, 0.042, 0.042, 0.042, berry_r, mat=MAT_GLOW, emissive=0.45)
    # Bright Crimson Satin Bow + Ribbon Tails at Top/Bottom of Wreath!
    bow_y = wr_cy - wr_r + 0.03
    mp.add_octa(0.0, bow_y, wr_cz + 0.09, 0.080, 0.068, 0.060, bow_hi, mat=MAT_GLOW, emissive=0.28)
    for side in (-1.0, 1.0):
        mp.add_octa(side * 0.15, bow_y + 0.03, wr_cz + 0.085, 0.135, 0.082, 0.052, bow_red, mat=MAT_CHAR, emissive=0.22)
        mp.add_box(side * 0.09, bow_y - 0.16, wr_cz + 0.075, 0.045, 0.155, 0.020, bow_red, roll=side * 0.24, mat=MAT_CHAR, emissive=0.18)

    # 4. Carved Cedar Timber Mantel Shelf (y = 1.54 .. 1.68)
    mp.add_box(0.0, 1.61, 0.12, 1.54, 0.075, 0.56, wood_mantel, mat=MAT_WOOD,
               face_tint=(1.08, 0.82, 1.22, 0.55, 0.95, 0.95))
    mp.add_box(0.0, 1.52, 0.14, 1.46, 0.028, 0.50, wood_hi * F32(0.85), mat=MAT_WOOD)

    # 5. Lush Pine-and-Holly Mantel Garland + Crimson Berries + 2 Mantel Candles
    for gi in range(9):
        u = (gi / 8.0) * 2.0 - 1.0
        gx = u * 1.32
        gy = 1.71 - 0.04 * abs(math.sin(u * math.pi * 2.0))
        gc = pine_a if (gi % 2 == 0) else pine_b
        mp.add_octa(gx, gy, 0.58, 0.19, 0.10, 0.13, gc, mat=MAT_FOLIAGE, yaw=u * 0.4)
        if gi % 2 == 0:
            mp.add_octa(gx + 0.04, gy + 0.04, 0.67, 0.044, 0.044, 0.044, berry_r, mat=MAT_GLOW, emissive=0.38)
            mp.add_octa(gx - 0.04, gy - 0.02, 0.67, 0.040, 0.040, 0.040, berry_r, mat=MAT_GLOW, emissive=0.38)
    for cx in (-1.30, 1.30):
        mp.add_frustum(cx, 1.685, 0.34, 0.072, 0.068, 0.26, n_seg=7,
                       shell_col=hex_rgb("#fbf2dc"), top_col=hex_rgb("#fff6e4"),
                       mat=MAT_CHAR, emissive=0.25)

    # 6. Eight Color-Coded Christmas Stockings Hung Neatly Along the Mantel (lean 2-box silhouette!)
    xs = np.linspace(-1.16, 1.16, 8)
    for si, (sx, scol) in enumerate(zip(xs, _STOCKING_COLORS)):
        tilt = 0.08 * math.sin(si * 1.4)
        mp.add_box(float(sx), 1.49, 0.62, 0.090, 0.054, 0.052, cuff_w, roll=tilt, mat=MAT_SNOW, emissive=0.18)
        mp.add_box(float(sx) + 0.022, 1.28, 0.62, 0.088, 0.165, 0.046, scol, roll=tilt - 0.10,
                   mat=MAT_CHAR, emissive=0.26)

    # 7. Three Crossed Crackling Firewood Logs Cradling the Flames (clearly visible in front!)
    mp.add_prism_seg((-0.52, 0.22, 0.16), (0.52, 0.24, 0.22), 0.088, 0.084, log_col, mat=MAT_WOOD)
    mp.add_prism_seg((0.46, 0.22, -0.02), (-0.40, 0.36, 0.24), 0.082, 0.078, log_col, mat=MAT_WOOD)
    mp.add_prism_seg((-0.34, 0.26, -0.10), (0.36, 0.42, 0.12), 0.076, 0.070, log_col, mat=MAT_WOOD)
    mp.add_box(0.0, 0.17, 0.08, 0.56, 0.055, 0.24, ember_col, mat=MAT_FLAME, emissive=1.08)

    mv, mt, mc, mm, me = mp.build()
    mn = _compute_tri_normals(mv, mt)
    # Pre-bake local fireplace glow directly into hearth emissive (scaled live by `flk` -> zero point_lights loop!)
    tri_cen = (mv[mt[:, 0]] + mv[mt[:, 1]] + mv[mt[:, 2]]) * F32(1.0 / 3.0)
    dv_f = v3(0.0, 0.60, 0.12)[None, :] - tri_cen
    d2_f = np.sum(dv_f * dv_f, axis=-1, keepdims=True)
    d_f = np.sqrt(np.maximum(d2_f, F32(1e-6)))
    ndp_f = np.maximum(np.sum(mn * (dv_f / d_f), axis=-1, keepdims=True), F32(0.0))
    att_f = (F32(1.0) / (F32(1.0) + d2_f * F32(1.0 / 11.56))) * np.clip(F32(1.0) - d_f * F32(1.0 / 10.2), F32(0.0), F32(1.0))
    me = (me + mc * _COL_FIRE_PL[None, :] * (F32(1.45) * (F32(0.18) + F32(0.82) * ndp_f) * att_f)).astype(F32)
    return mv, mt, mc, mm, me, mn


def _build_hearth_flame_template():
    """Precomputed vectorized arrays for 7 lively layered fireplace flame tongues & 8 wreath bulbs!"""
    specs = (
        (-0.38, -0.02, 0.20, 0.60, hex_rgb("#ff3e14"), 0.0),
        (+0.36,  0.00, 0.19, 0.58, hex_rgb("#ff4c18"), 1.5),
        (-0.18,  0.04, 0.22, 0.78, hex_rgb("#ff7a1e"), 2.7),
        (+0.18,  0.03, 0.21, 0.74, hex_rgb("#ff9624"), 3.9),
        (-0.04,  0.06, 0.20, 0.86, hex_rgb("#ffb832"), 5.1),
        (+0.06,  0.08, 0.16, 0.68, hex_rgb("#ffe26c"), 0.9),
        (0.00,   0.10, 0.12, 0.56, hex_rgb("#fff6b4"), 4.4),
    )
    nf = len(specs)
    base_v = np.empty((nf, 5, 3), F32)
    tris = np.empty((nf * 4, 3), I32)
    cols = np.empty((nf * 4, 3), F32)
    fxs = np.empty(nf, F32)
    fzs = np.empty(nf, F32)
    fhs = np.empty(nf, F32)
    fph = np.empty(nf, F32)
    for i, (fx, fz, fw, fh, fcol, ph) in enumerate(specs):
        base_v[i, 0] = (fx - fw, 0.25, fz)
        base_v[i, 1] = (fx + fw, 0.25, fz)
        base_v[i, 2] = (fx, 0.25, fz + fw * 0.68)
        base_v[i, 3] = (fx, 0.25, fz - fw * 0.68)
        base_v[i, 4] = (fx, 0.25 + fh, fz)
        b = i * 5
        tris[i * 4 + 0] = (b, b + 2, b + 4)
        tris[i * 4 + 1] = (b + 2, b + 1, b + 4)
        tris[i * 4 + 2] = (b + 1, b + 3, b + 4)
        tris[i * 4 + 3] = (b + 3, b, b + 4)
        cols[i * 4 + 0] = fcol
        cols[i * 4 + 1] = fcol * F32(1.08)
        cols[i * 4 + 2] = fcol * F32(0.92)
        cols[i * 4 + 3] = fcol
        fxs[i], fzs[i], fhs[i], fph[i] = fx, fz, fh, ph

    # 8 twinkling golden fairy lights embedded around the chimney wreath
    wr_ang = np.linspace(0.0, math.tau, 8, endpoint=False, dtype=F32) + F32(0.25)
    wr_pts = np.stack(
        (np.cos(wr_ang) * F32(0.44), F32(2.42) + np.sin(wr_ang) * F32(0.44), np.full(8, F32(0.50), F32)),
        axis=-1,
    ).astype(F32)
    em_idx = np.arange(12, dtype=F32)
    return base_v, tris, cols, fxs, fzs, fhs, fph, wr_pts, em_idx


_HEARTH_STATIC = _build_hearth_static_mesh(False)
_HEARTH_STATIC_SNOW = _build_hearth_static_mesh(True)
_HEARTH_STATIC_FRONT = _cull_front_mesh(*_HEARTH_STATIC, nz_min=-0.50, ny_min=-0.85)
_HEARTH_STATIC_SNOW_FRONT = _cull_front_mesh(*_HEARTH_STATIC_SNOW, nz_min=-0.50, ny_min=-0.85)
_HEARTH_FLAME_TMPL = _build_hearth_flame_template()
_HEARTH_WORLD_CACHE: dict[tuple, tuple] = {}


def draw_hearth_and_stockings_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    t: float = 0.0,
    kick: float = 0.0,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    snow_dusted: bool = False,
    include_static: bool = True,
    include_dynamic: bool = True,
    front_cull: bool = False,
) -> np.ndarray:
    """Warm stone fireplace hearth, crackling fire, chimney wreath, pine garland & 8 color-coded stockings.

    Returns `fire_world_pos` as a float32 `(3,)` vector.
    """
    origin = v3(pos)
    sc = max(float(scale), 1e-4)
    yw = float(yaw)
    ldir, pls = _prep_lights(light_dir, point_lights)
    kk = float(max(0.0, min(1.5, kick)))

    if front_cull:
        hv, ht, hc, hm, he, hn = _HEARTH_STATIC_SNOW_FRONT if snow_dusted else _HEARTH_STATIC_FRONT
    else:
        hv, ht, hc, hm, he, hn = _HEARTH_STATIC_SNOW if snow_dusted else _HEARTH_STATIC
    base_fv, f_tris, f_cols, fxs, fzs, fhs, fph, wr_local, em_idx = _HEARTH_FLAME_TMPL

    wkey = (bool(snow_dusted), bool(front_cull)) + _pos_key(origin, yw, sc)
    wdata = _HEARTH_WORLD_CACHE.get(wkey)
    if wdata is None:
        if len(_HEARTH_WORLD_CACHE) >= 8:
            _HEARTH_WORLD_CACHE.clear()
        R = _rot_y(yw)
        vw = _xform_verts(hv, origin, R, sc)
        wn = (hn @ R.T).astype(F32)
        fire_w = _xform_pt(origin, R, sc, (0.0, 0.60, 0.12))
        c_l = _xform_pt(origin, R, sc, (-1.30, 2.00, 0.34))
        c_r = _xform_pt(origin, R, sc, (+1.30, 2.00, 0.34))
        wr_w = _xform_verts(wr_local, origin, R, sc)
        static_splat_pts = np.concatenate((np.stack((fire_w, c_l, c_r), axis=0), wr_w), axis=0)
        wdata = (R, vw, wn, fire_w, static_splat_pts)
        _HEARTH_WORLD_CACHE[wkey] = wdata
    else:
        R, vw, wn, fire_w, static_splat_pts = wdata

    flk = 0.92 + 0.12 * math.sin(t * 9.5) + 0.08 * math.sin(t * 15.2) + 0.32 * kk

    # 1. Static masonry hearth, mantel, chimney wreath, pine garland, logs & 8 stockings (pre-baked firelight!)
    if include_static:
        rasterize_triangles(
            fb, cam, vw, ht, hc, normals=wn, mat_ids=hm,
            light_dir=ldir, light_col=(1.0, 0.93, 0.82),
            amb_sky=(0.26, 0.26, 0.34), amb_gnd=(0.20, 0.14, 0.10),
            point_lights=pls, cull_back=True, emissive=he * F32(flk),
            spec_strength=0.14, spec_power=16.0,
        )

    if not include_dynamic:
        return fire_w

    # 2. Vectorized 7-Tongue Animated Layered 3D Crackling Fire Flames!
    t32 = F32(t)
    fv = base_fv.copy()
    sway = F32(0.095) * np.sin(t32 * F32(8.0) + fph) + F32(0.045) * np.sin(t32 * F32(13.6) + fph * F32(1.7))
    h_dyn = fhs * (F32(0.88) + F32(0.22) * np.sin(t32 * F32(9.4) + fph) + F32(0.32 * kk))
    fv[:, 4, 0] = fxs + sway
    fv[:, 4, 1] = F32(0.25) + h_dyn
    fv[:, 4, 2] = fzs + sway * F32(0.30)
    fv_w = _xform_verts(fv.reshape(-1, 3), origin, R, sc)
    rasterize_triangles(
        fb, cam, fv_w, f_tris, f_cols,
        mat_ids=MAT_FLAME, light_dir=ldir, cull_back=False, emissive=1.10,
    )

    # 3. Single Batched soft_splat: Firebox Glow + 2 Mantel Candles + 8 Wreath Fairy Lights + 12 Rising Embers!
    st = fb.get_stamper()
    u_em = (t32 * F32(0.78) + em_idx * F32(1.0 / 12.0)) % F32(1.0)
    em_loc = np.stack(
        (
            F32(0.42) * np.sin(em_idx * F32(2.3) + t32 * F32(2.6)),
            F32(0.34) + F32(0.96) * u_em,
            F32(0.08) + F32(0.12) * np.cos(em_idx * F32(1.9) + t32 * F32(2.1)),
        ),
        axis=-1,
    )
    em_w = _xform_verts(em_loc, origin, R, sc)

    pts_a = np.concatenate((static_splat_pts, em_w), axis=0)
    sx, sy, sd, ok = cam.project(pts_a)
    if ok.any():
        r_stat = np.array([0.82 * sc, 0.14 * sc, 0.14 * sc] + [0.095 * sc] * 8, F32)
        r_em = (F32(0.052) * (F32(1.0) - F32(0.55) * u_em)) * F32(sc)
        rads_a = np.concatenate((r_stat, r_em), axis=0)

        tw_wr = F32(0.55) + F32(0.45) * np.sin(t32 * F32(3.6) + np.arange(8, dtype=F32) * F32(1.1))
        c_top = np.stack(
            (
                _COL_FIRE_GLOW * F32(0.54 * flk),
                _COL_GOLD_CANDLE * F32(1.05 * (0.9 + 0.1 * math.sin(t * 11.0))),
                _COL_GOLD_CANDLE * F32(1.05 * (0.9 + 0.1 * math.sin(t * 11.5 + 1.2))),
            ),
            axis=0,
        )
        c_wr = _COL_WREATH_LIGHT[None, :] * tw_wr[:, None]
        em_fade = np.sin(F32(math.pi) * u_em)
        c_em = _COL_EMBER_HI[None, :] * (F32(1.22) * em_fade)[:, None]
        cols_a = np.concatenate((c_top, c_wr, c_em), axis=0)

        vi = np.flatnonzero(ok)
        st.soft_splat(
            fb, sx[vi], sy[vi], sd[vi] - F32(0.08),
            np.clip(cam.pixel_radius(rads_a[vi], sd[vi]), F32(0.55), F32(7.0)),
            cols_a[vi], additive=True, mat_id=MAT_FLAME, depth_test=True,
        )

    return fire_w


# -----------------------------------------------------------------------------
# 5. Wrapped Gift Box with Opening Lid & 6 Adorable/Funny 3D Surprises
# -----------------------------------------------------------------------------
def _build_gift_unit_meshes():
    """Pre-cache unit-sized gift box base + hinged lid with sculpted 4-loop bow & masks."""
    mp_b = _MeshPack()
    white = np.ones(3, F32)
    dark_in = hex_rgb("#1c1018")
    mp_b.add_box(0.0, 0.41, 0.0, 0.50, 0.41, 0.50, white, mat=MAT_TERRAIN,
                 face_tint=(1.04, 0.86, 1.0, 0.65, 0.96, 0.92))
    mp_b.add_box(0.0, 0.805, 0.0, 0.44, 0.025, 0.44, dark_in, mat=MAT_TERRAIN)
    mp_b.add_box(0.0, 0.41, 0.0, 0.11, 0.415, 0.515, white, mat=MAT_GLOW)
    mp_b.add_box(0.0, 0.41, 0.0, 0.515, 0.415, 0.11, white, mat=MAT_GLOW)
    bv, bt, bc, bm, _ = mp_b.build()
    b_tag = np.zeros(len(bt), U8)
    b_tag[12:24] = U8(1)
    b_tag[24:] = U8(2)

    mp_l = _MeshPack()
    mp_l.add_box(0.0, 0.03, 0.50, 0.535, 0.11, 0.535, white, mat=MAT_TERRAIN,
                 face_tint=(1.05, 0.86, 1.14, 0.65, 0.96, 0.92))
    mp_l.add_box(0.0, 0.04, 0.50, 0.115, 0.118, 0.548, white, mat=MAT_GLOW)
    mp_l.add_box(0.0, 0.04, 0.50, 0.548, 0.118, 0.115, white, mat=MAT_GLOW)
    mp_l.add_octa(0.0, 0.19, 0.50, 0.090, 0.072, 0.090, white, mat=MAT_GLOW)
    for ang in (0.42, 2.72, -0.42, -2.72):
        lx = math.cos(ang) * 0.20
        lz = 0.50 + math.sin(ang) * 0.18
        mp_l.add_octa(lx, 0.23, lz, 0.155, 0.098, 0.100, white * F32(1.06), mat=MAT_GLOW, yaw=-ang)
    for side in (-1.0, 1.0):
        mp_l.add_box(side * 0.17, 0.155, 0.66, 0.060, 0.016, 0.14, white * F32(0.95),
                     yaw=side * 0.45, pitch=0.18, mat=MAT_GLOW)
    lv, lt, lc, lm, _ = mp_l.build()
    l_tag = np.zeros(len(lt), U8)
    l_tag[12:] = U8(2)
    return (bv, bt, bc, bm, b_tag), (lv, lt, lc, lm, l_tag)


def _build_surprise_templates():
    """Pre-cache static surprise meshes (VRAM PCB & golden star plush) so zero per-frame allocations!"""
    mp_v = _MeshPack()
    pcb = hex_rgb("#1ec85c")
    gold = hex_rgb("#ffd64a")
    chip = hex_rgb("#161e2a")
    mp_v.add_box(0.0, 0.0, 0.0, 0.42, 0.28, 0.16, pcb, mat=MAT_CHAR, emissive=0.16,
                 face_tint=(1.10, 0.88, 1.15, 0.72, 0.96, 0.96))
    mp_v.add_box(0.0, -0.31, 0.0, 0.30, 0.055, 0.075, gold, mat=MAT_METAL, emissive=0.35)
    for cx in (-0.22, 0.0, 0.22):
        mp_v.add_box(cx, 0.31, 0.0, 0.075, 0.050, 0.095, chip, mat=MAT_METAL)
        mp_v.add_box(cx, 0.35, 0.0, 0.055, 0.015, 0.075, gold, mat=MAT_GLOW, emissive=0.45)

    mp_s = _MeshPack()
    mp_s.add_star_3d(0.0, 0.02, 0.0, r_outer=0.42, r_inner=0.20, depth=0.14,
                     color=hex_rgb("#ffd242"), n_pts=5, mat=MAT_CHAR, emissive=0.24)
    return mp_v.build(), mp_s.build()


_GIFT_BASE_TMPL, _GIFT_LID_TMPL = _build_gift_unit_meshes()
_VRAM_PCB_TMPL, _STAR_PLUSH_TMPL = _build_surprise_templates()


def _plush_face_surface(lx, ly, lz, base_col):
    """Crisp kawaii smiley face with bold eyes, rosy cheeks & happy grin for VRAM & star plushies!"""
    out = base_col.copy()
    em = np.zeros_like(out)
    front = lz > F32(0.22)
    if front.any():
        # Bold cute dark eyes
        e_l = front & (((lx + F32(0.32)) ** 2 + (ly - F32(0.14)) ** 2) < F32(0.032))
        e_r = front & (((lx - F32(0.32)) ** 2 + (ly - F32(0.14)) ** 2) < F32(0.032))
        out[e_l | e_r] = _COL_PLUSH_DARK
        # Rosy pink cheek ovals
        bl = front & ((((lx + F32(0.52)) / F32(0.18)) ** 2 + ((ly + F32(0.06)) / F32(0.12)) ** 2) < F32(1.0))
        br = front & ((((lx - F32(0.52)) / F32(0.18)) ** 2 + ((ly + F32(0.06)) / F32(0.12)) ** 2) < F32(1.0))
        out[bl | br] = _COL_PLUSH_BLUSH
        em[bl | br] = _COL_PLUSH_BLUSH * F32(0.20)
        # Bold joyful smile arc
        sm = front & (np.abs(lx) < F32(0.26)) & (np.abs(ly - (F32(-0.22) + F32(1.6) * lx * lx)) < F32(0.072))
        out[sm] = _COL_PLUSH_DARK
    return out, em


def _yarn_ball_surface(lx, ly, lz, base_col):
    """Crisscross wrapped crimson wool yarn texture."""
    out = base_col.copy()
    stripe = np.sin((lx * F32(14.0) + ly * F32(9.0))) * np.sin((ly * F32(13.0) - lz * F32(11.0)))
    hi = stripe > F32(0.25)
    lo = stripe < F32(-0.25)
    out[hi] = out[hi] * F32(1.18)
    out[lo] = out[lo] * F32(0.74)
    return out


def _draw_gift_surprise(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center: np.ndarray,
    R: np.ndarray,
    u_sc: float,
    kind: str,
    t: float,
    ldir: np.ndarray,
    pls,
) -> None:
    """Render one of the 6 adorable/funny 3D gift surprises emerging from the opened box."""
    k = (kind or "").strip().lower()
    st = fb.get_stamper()

    if k == "vram_plush":
        sv, st_i, sc_a, sm_a, se_a = _VRAM_PCB_TMPL
        rasterize_triangles(
            fb, cam, _xform_verts(sv, center, R, u_sc), st_i, sc_a, mat_ids=sm_a,
            light_dir=ldir, point_lights=pls, emissive=se_a, spec_strength=0.24,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (0.0, 0.0, 0.14)),
            (0.29 * u_sc, 0.23 * u_sc, 0.12 * u_sc), _COL_VRAM_FACE,
            rot=R, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls,
            spec=0.16, emissive=0.14, surface_fn=_plush_face_surface,
        )
        glow_col = _COL_VRAM_GLOW

    elif k == "cat_yarn":
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (-0.06, 0.02, 0.0)), 0.30 * u_sc, _COL_YARN_RED,
            rot=(R @ _rot_y(t * 0.8)).astype(F32), mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls,
            spec=0.14, emissive=0.18, surface_fn=_yarn_ball_surface,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (0.25, -0.06, 0.14)), 0.135 * u_sc, _COL_YARN_BELL,
            mat_id=MAT_METAL, light_dir=ldir, point_lights=pls, spec=0.88, spec_power=36.0, emissive=0.36,
        )
        p0 = _xform_pt(center, R, u_sc, (-0.10, -0.18, 0.22))
        p1 = _xform_pt(center, R, u_sc, (0.08, -0.26, 0.38))
        p2 = _xform_pt(center, R, u_sc, (0.24, -0.34, 0.32))
        draw_line_3d(fb, cam, np.stack((p0, p1)), np.stack((p1, p2)), _COL_YARN_STR, width_px=1.6, mat_id=MAT_CHAR)
        glow_col = _COL_YARN_GLOW

    elif k == "drumsticks":
        for side in (-1.0, 1.0):
            a = _xform_pt(center, R, u_sc, (-side * 0.26, -0.26, 0.0))
            b = _xform_pt(center, R, u_sc, (+side * 0.30, +0.34, 0.04 * side))
            draw_capsule_3d(
                fb, cam, a, b, 0.048 * u_sc, _COL_STICK_WOOD, r1=0.030 * u_sc,
                mat_id=MAT_WOOD, light_dir=ldir, point_lights=pls, spec=0.35, emissive=0.24,
            )
            draw_ellipsoid_3d(
                fb, cam, b, 0.056 * u_sc, _COL_STICK_TIP, mat_id=MAT_GLOW, light_dir=ldir,
                point_lights=pls, spec=0.45, emissive=0.42,
            )
        for side in (-1.0, 1.0):
            draw_ellipsoid_3d(
                fb, cam, _xform_pt(center, R, u_sc, (side * 0.11, 0.04, 0.07)),
                (0.11 * u_sc, 0.07 * u_sc, 0.06 * u_sc), _COL_STICK_BOW,
                rot=R, mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, emissive=0.30,
            )
        glow_col = _COL_STICK_GLOW

    elif k == "teapot":
        draw_ellipsoid_3d(
            fb, cam, center, (0.28 * u_sc, 0.22 * u_sc, 0.26 * u_sc), _COL_TEAPOT_CEL,
            rot=R, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls,
            spec=0.72, spec_power=34.0, emissive=0.22,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (0.0, 0.24, 0.0)), 0.08 * u_sc, _COL_TEAPOT_GOLD,
            mat_id=MAT_METAL, light_dir=ldir, point_lights=pls, spec=0.80, emissive=0.34,
        )
        draw_capsule_3d(
            fb, cam, _xform_pt(center, R, u_sc, (0.20, -0.02, 0.0)),
            _xform_pt(center, R, u_sc, (0.40, 0.18, 0.0)),
            0.052 * u_sc, _COL_TEAPOT_CEL, r1=0.032 * u_sc, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, emissive=0.20,
        )
        draw_capsule_3d(
            fb, cam, _xform_pt(center, R, u_sc, (-0.22, 0.14, 0.0)),
            _xform_pt(center, R, u_sc, (-0.36, 0.00, 0.0)),
            0.038 * u_sc, _COL_TEAPOT_CEL, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, emissive=0.20,
        )
        draw_capsule_3d(
            fb, cam, _xform_pt(center, R, u_sc, (-0.36, 0.00, 0.0)),
            _xform_pt(center, R, u_sc, (-0.22, -0.14, 0.0)),
            0.038 * u_sc, _COL_TEAPOT_CEL, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls, emissive=0.20,
        )
        glow_col = _COL_TEAPOT_GLOW

    elif k == "headphones":
        pts_arc = [
            _xform_pt(center, R, u_sc, (-0.30, -0.02, 0.0)),
            _xform_pt(center, R, u_sc, (-0.22, 0.24, 0.0)),
            _xform_pt(center, R, u_sc, (0.0, 0.34, 0.0)),
            _xform_pt(center, R, u_sc, (0.22, 0.24, 0.0)),
            _xform_pt(center, R, u_sc, (0.30, -0.02, 0.0)),
        ]
        for i in range(len(pts_arc) - 1):
            draw_capsule_3d(
                fb, cam, pts_arc[i], pts_arc[i + 1], 0.050 * u_sc, _COL_HP_BAND,
                mat_id=MAT_METAL, light_dir=ldir, point_lights=pls, spec=0.45,
            )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (-0.31, -0.06, 0.0)),
            (0.12 * u_sc, 0.19 * u_sc, 0.16 * u_sc), _COL_HP_CYAN, rot=R,
            mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, spec=0.65, emissive=0.52,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (+0.31, -0.06, 0.0)),
            (0.12 * u_sc, 0.19 * u_sc, 0.16 * u_sc), _COL_HP_PINK, rot=R,
            mat_id=MAT_GLOW, light_dir=ldir, point_lights=pls, spec=0.65, emissive=0.52,
        )
        glow_col = _COL_HP_GLOW

    elif k == "star_plush":
        sv, st_i, sc_a, sm_a, se_a = _STAR_PLUSH_TMPL
        rasterize_triangles(
            fb, cam, _xform_verts(sv, center, R, u_sc), st_i, sc_a, mat_ids=sm_a,
            light_dir=ldir, point_lights=pls, emissive=se_a, spec_strength=0.20,
        )
        draw_ellipsoid_3d(
            fb, cam, _xform_pt(center, R, u_sc, (0.0, 0.0, 0.10)),
            (0.21 * u_sc, 0.19 * u_sc, 0.10 * u_sc), _COL_STAR_FACE,
            rot=R, mat_id=MAT_CHAR, light_dir=ldir, point_lights=pls,
            spec=0.14, emissive=0.16, surface_fn=_plush_face_surface,
        )
        glow_col = _COL_STAR_GLOW

    else:
        glow_col = _COL_GOLD_STAR

    sx, sy, sd, ok = cam.project(center)
    if bool(ok):
        st.soft_splat(
            fb, sx, sy, sd + F32(0.08),
            np.clip(cam.pixel_radius(0.56 * u_sc, sd), F32(1.3), F32(4.2)),
            glow_col * F32(0.32 + 0.10 * math.sin(t * 5.0)),
            additive=True, mat_id=MAT_GLOW, depth_test=True,
        )


def draw_gift_box_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    size=(0.55, 0.45, 0.55),
    box_col=None,
    ribbon_col=None,
    lid_open: float = 0.0,
    surprise_kind: str = "",
    t: float = 0.0,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
) -> None:
    """Crisp 3D wrapped present with ribbon straps, double-loop bow, animated lid & surprises."""
    origin = v3(pos)
    if np.ndim(size) == 0:
        sx = sy = sz = max(float(size), 0.05)
    else:
        sx, sy, sz = (max(float(v), 0.05) for v in size)
    bcol = _to_rgb(box_col, _COL_GIFT_DEF_BOX)
    rcol = _to_rgb(ribbon_col, _COL_GIFT_DEF_RIB)
    ldir, pls = _prep_lights(light_dir, point_lights)
    R = _rot_y(float(yaw))

    op = float(max(0.0, min(1.0, lid_open)))
    op_e = op * op * (3.0 - 2.0 * op)

    bv, bt, bc, bm, b_tag = _GIFT_BASE_TMPL
    lv, lt, lc, lm, l_tag = _GIFT_LID_TMPL

    sz_vec = np.array([sx, sy, sz], F32)
    b_vw = ((bv * sz_vec[None, :]) @ R.T + origin[None, :]).astype(F32)

    b_cols = np.where(
        (b_tag == U8(0))[:, None], bc * bcol[None, :],
        np.where((b_tag == U8(2))[:, None], bc * rcol[None, :], bc),
    ).astype(F32)
    b_em = np.where((b_tag == U8(2))[:, None], b_cols * F32(0.18), F32(0.0)).astype(F32)

    hinge_local = np.array([0.0, 0.82 * sy + 0.06 * sy * op_e, -0.50 * sz], F32)
    hinge_w = origin + (R @ hinge_local)
    R_lid = (R @ _rot_x(-op_e * 1.46)).astype(F32)
    l_vw = ((lv * sz_vec[None, :]) @ R_lid.T + hinge_w[None, :]).astype(F32)

    l_cols = np.where((l_tag == U8(2))[:, None], lc * rcol[None, :], lc * bcol[None, :]).astype(F32)
    l_em = np.where((l_tag == U8(2))[:, None], l_cols * F32(0.20), F32(0.0)).astype(F32)

    nb = len(b_vw)
    all_v = np.concatenate((b_vw, l_vw), axis=0)
    all_t = np.concatenate((bt, lt + I32(nb)), axis=0)
    all_c = np.concatenate((b_cols, l_cols), axis=0)
    all_m = np.concatenate((bm, lm), axis=0)
    all_e = np.concatenate((b_em, l_em), axis=0)

    rasterize_triangles(
        fb, cam, all_v, all_t, all_c, mat_ids=all_m,
        light_dir=ldir, light_col=(1.0, 0.96, 0.88),
        amb_sky=(0.34, 0.36, 0.44), amb_gnd=(0.18, 0.15, 0.14),
        point_lights=pls, cull_back=True, emissive=all_e,
        spec_strength=0.26, spec_power=26.0,
    )

    if op_e > 0.12:
        pop = min(1.0, (op_e - 0.12) / 0.88)
        bounce = 0.045 * sy * math.sin(t * 6.5) * pop
        u_sc = min(sx, sz) * (0.45 + 0.37 * pop)
        surp_local = v3(0.0, sy * (0.74 + 0.58 * pop) + bounce, 0.05 * sz)
        surp_w = origin + (R @ surp_local)
        _draw_gift_surprise(fb, cam, surp_w, R, u_sc, surprise_kind, t, ldir, pls)


# -----------------------------------------------------------------------------
# 6. Wobbling Wooden A-Frame Step-Ladder
# -----------------------------------------------------------------------------
def _build_ladder_static_mesh():
    """Pre-cache wooden A-frame step-ladder grounded at y=0, top step at y=1.30."""
    mp = _MeshPack()
    wood_a = hex_rgb("#c68a4a")
    wood_b = hex_rgb("#a86e34")
    wood_step = hex_rgb("#d89f5c")
    metal = hex_rgb("#b8c2d0")

    for sx in (-0.28, 0.28):
        mp.add_prism_seg((sx, 0.0, 0.34), (sx * 0.88, 1.28, 0.08), 0.032, 0.028, wood_a, mat=MAT_WOOD)
        mp.add_prism_seg((sx, 0.0, -0.34), (sx * 0.88, 1.28, -0.08), 0.028, 0.026, wood_b, mat=MAT_WOOD)
        mp.add_prism_seg((sx * 0.94, 0.58, 0.21), (sx * 0.94, 0.58, -0.21), 0.015, 0.015, metal, mat=MAT_METAL)
        mp.add_box(sx * 0.88, 1.26, 0.0, 0.025, 0.036, 0.11, metal, mat=MAT_METAL)

    for k in range(3):
        u = (k + 1) / 4.0
        sy = 1.28 * u
        sz = 0.34 * (1.0 - u) + 0.08 * u
        hw = 0.28 * (1.0 - 0.12 * u)
        mp.add_box(0.0, sy, sz, hw, 0.024, 0.068, wood_step, mat=MAT_WOOD,
                   face_tint=(1.0, 0.86, 1.18, 0.65, 0.92, 0.92))
        if k in (0, 2):
            rz = -0.34 * (1.0 - u) - 0.08 * u
            mp.add_box(0.0, sy, rz, hw, 0.020, 0.022, wood_b, mat=MAT_WOOD)

    mp.add_box(0.0, 1.285, 0.0, 0.275, 0.028, 0.155, wood_step * F32(1.04), mat=MAT_WOOD,
               face_tint=(1.04, 0.88, 1.20, 0.65, 0.94, 0.94))
    return mp.build()


_LADDER_STATIC = _build_ladder_static_mesh()


def draw_step_ladder_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    wobble: float = 0.0,
    scale: float = 1.0,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
) -> np.ndarray:
    """Wooden A-frame step-ladder tilting by `wobble` radians; returns `top_step_world_pos`."""
    origin = v3(pos)
    sc = max(float(scale), 1e-4)
    wb = float(max(-0.45, min(0.45, wobble)))
    R = (_rot_y(float(yaw)) @ _rot_z(wb) @ _rot_x(wb * 0.22)).astype(F32)
    ldir, pls = _prep_lights(light_dir, point_lights)

    lv, lt, lc, lm, le = _LADDER_STATIC
    vw = _xform_verts(lv, origin, R, sc)
    rasterize_triangles(
        fb, cam, vw, lt, lc, mat_ids=lm,
        light_dir=ldir, light_col=(1.0, 0.95, 0.86),
        amb_sky=(0.30, 0.32, 0.40), amb_gnd=(0.18, 0.14, 0.12),
        point_lights=pls, cull_back=True, emissive=le,
        spec_strength=0.16, spec_power=18.0,
    )
    return _xform_pt(origin, R, sc, (0.0, 1.31, 0.0))


# -----------------------------------------------------------------------------
# 7. Festive Steaming Cocoa Mug & Gleaming Golden Holiday Goblet
# -----------------------------------------------------------------------------
def _build_mug_and_goblet_meshes():
    mp_m = _MeshPack()
    white = np.ones(3, F32)
    cocoa = hex_rgb("#4c2412")
    marsh = hex_rgb("#fffaf2")
    mp_m.add_frustum(0.0, -0.078, 0.0, 0.076, 0.084, 0.156, n_seg=8,
                     shell_col=white, top_col=cocoa, mat=MAT_CHAR, top_mat=MAT_TERRAIN,
                     cap_top=True, cap_bot=True)
    n_body_tris = len(mp_m._t[0])
    mp_m.add_prism_seg((0.078, 0.045, 0.0), (0.128, 0.036, 0.0), 0.015, 0.015, white, mat=MAT_CHAR)
    mp_m.add_prism_seg((0.128, 0.036, 0.0), (0.128, -0.036, 0.0), 0.015, 0.015, white, mat=MAT_CHAR)
    mp_m.add_prism_seg((0.128, -0.036, 0.0), (0.076, -0.045, 0.0), 0.015, 0.015, white, mat=MAT_CHAR)
    mp_m.add_frustum(0.0, 0.062, 0.0, 0.086, 0.087, 0.020, n_seg=8,
                     shell_col=marsh, mat=MAT_SNOW, cap_top=False)
    for mx, mz in ((-0.028, 0.018), (0.026, 0.022), (0.002, -0.028)):
        mp_m.add_box(mx, 0.088, mz, 0.019, 0.015, 0.019, marsh, yaw=mx * 18.0, mat=MAT_SNOW, emissive=0.22)
    mv, mt, mc, mm, me = mp_m.build()
    tint_mask = np.zeros(len(mt), dtype=bool)
    # In add_frustum(n_seg=8): 0..15 side wall, 16..23 cocoa top, 24..31 bottom
    tint_mask[:16] = True
    tint_mask[24:n_body_tris] = True
    tint_mask[n_body_tris : n_body_tris + 24] = True

    mp_g = _MeshPack()
    gold = hex_rgb("#f7c838")
    gold_hi = hex_rgb("#ffea7c")
    cider = hex_rgb("#a81c2c")
    mp_g.add_frustum(0.0, -0.105, 0.0, 0.068, 0.022, 0.032, n_seg=8, shell_col=gold, mat=MAT_METAL, cap_top=False, emissive=0.26)
    mp_g.add_frustum(0.0, -0.075, 0.0, 0.019, 0.021, 0.078, n_seg=6, shell_col=gold_hi, mat=MAT_METAL, cap_top=False, emissive=0.28)
    mp_g.add_octa(0.0, -0.035, 0.0, 0.034, 0.024, 0.034, gold_hi, mat=MAT_METAL, emissive=0.30)
    # Tall gleaming golden bowl with gold rim & slightly recessed ruby cider inside!
    mp_g.add_frustum(0.0, 0.000, 0.0, 0.038, 0.090, 0.125, n_seg=8,
                     shell_col=gold, top_col=cider, mat=MAT_METAL, top_mat=MAT_GLOW,
                     cap_top=True, emissive=0.30)
    mp_g.add_frustum(0.0, 0.112, 0.0, 0.092, 0.094, 0.022, n_seg=8,
                     shell_col=gold_hi, mat=MAT_METAL, cap_top=False, emissive=0.34)
    return (mv, mt, mc, mm, me, tint_mask), mp_g.build()


_MUG_TMPL, _GOBLET_TMPL = _build_mug_and_goblet_meshes()


def draw_cocoa_mug_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    pos,
    yaw: float = 0.0,
    mug_col=None,
    t: float = 0.0,
    steam: bool = True,
    goblet: bool = False,
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    steam_collector: list | None = None,
) -> None:
    """Festive cocoa mug with marshmallows & rising steam (or golden holiday goblet)."""
    origin = v3(pos)
    R = _rot_y(float(yaw))
    ldir, pls = _prep_lights(light_dir, point_lights)

    if goblet:
        gv, gt, gc, gm, ge = _GOBLET_TMPL
        rasterize_triangles(
            fb, cam, _xform_verts(gv, origin, R, 1.08), gt, gc, mat_ids=gm,
            light_dir=ldir, point_lights=pls, cull_back=True,
            emissive=ge, spec_strength=0.80, spec_power=34.0,
        )
        steam_y = 0.14
    else:
        mv, mt, mc, mm, me, tint_mask = _MUG_TMPL
        col = _to_rgb(mug_col, _COL_MUG_DEF)
        cols = mc.copy()
        cols[tint_mask] = cols[tint_mask] * col[None, :]
        em = me.copy()
        em[tint_mask] = cols[tint_mask] * F32(0.24)
        rasterize_triangles(
            fb, cam, _xform_verts(mv, origin, R, 1.12), mt, cols, mat_ids=mm,
            light_dir=ldir, point_lights=pls, cull_back=True,
            emissive=em, spec_strength=0.45, spec_power=28.0,
        )
        steam_y = 0.10

    if steam:
        n_st = 3
        t32 = F32(t)
        ii = np.arange(n_st, dtype=F32)
        u = (t32 * F32(0.75) + ii * F32(1.0 / n_st)) % F32(1.0)
        s_pts = origin[None, :] + np.stack(
            (
                F32(0.040) * np.sin(t32 * F32(3.0) + ii * F32(2.1) + u * F32(5.0)),
                F32(steam_y) + F32(0.28) * u,
                F32(0.025) * np.cos(t32 * F32(2.5) + ii * F32(1.7)),
            ),
            axis=-1,
        )
        s_rad = F32(0.048) + F32(0.042) * u
        s_col = _COL_STEAM[None, :] * (F32(0.55) * np.sin(F32(math.pi) * u))[:, None]
        if steam_collector is not None:
            steam_collector.append((s_pts, s_rad, s_col))
            return
        sx, sy, sd, ok = cam.project(s_pts)
        if ok.any():
            vi = np.flatnonzero(ok)
            fb.get_stamper().soft_splat(
                fb, sx[vi], sy[vi], sd[vi] - F32(0.05),
                np.clip(cam.pixel_radius(s_rad[vi], sd[vi]), F32(0.70), F32(2.4)),
                s_col[vi], additive=True, mat_id=None, depth_test=True,
            )


def draw_cocoa_mugs_batch_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    mug_specs: Sequence[tuple[np.ndarray, float, np.ndarray, float, bool]],
    light_dir=(0.3, 0.85, 0.4),
    point_lights=None,
    steam_collector: list | None = None,
) -> None:
    """Render all held cocoa mugs & golden goblets in ONE batched `rasterize_triangles` call!

    Each entry in `mug_specs` is `(pos3, yaw, mug_col3, t_phase, is_goblet)`.
    """
    if not mug_specs:
        return
    ldir, pls = _prep_lights(light_dir, point_lights)
    mv, mt, mc, mm, me, tint_mask = _MUG_TMPL
    gv, gt, gc, gm, ge = _GOBLET_TMPL

    v_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    c_parts: list[np.ndarray] = []
    m_parts: list[np.ndarray] = []
    e_parts: list[np.ndarray] = []
    v_off = 0
    ii = np.arange(3, dtype=F32)

    for pos, yaw, mug_col, t_ph, is_gob in mug_specs:
        origin = v3(pos)
        R = _rot_y(float(yaw))
        if is_gob:
            v_parts.append(_xform_verts(gv, origin, R, 1.08))
            t_parts.append(gt + I32(v_off))
            c_parts.append(gc)
            m_parts.append(gm)
            e_parts.append(ge)
            v_off += len(gv)
            steam_y = 0.14
        else:
            col = _to_rgb(mug_col, _COL_MUG_DEF)
            cols = mc.copy()
            cols[tint_mask] = cols[tint_mask] * col[None, :]
            em = me.copy()
            em[tint_mask] = cols[tint_mask] * F32(0.24)
            v_parts.append(_xform_verts(mv, origin, R, 1.12))
            t_parts.append(mt + I32(v_off))
            c_parts.append(cols)
            m_parts.append(mm)
            e_parts.append(em)
            v_off += len(mv)
            steam_y = 0.10

        if steam_collector is not None:
            t32 = F32(t_ph)
            u = (t32 * F32(0.75) + ii * F32(1.0 / 3.0)) % F32(1.0)
            s_pts = origin[None, :] + np.stack(
                (
                    F32(0.040) * np.sin(t32 * F32(3.0) + ii * F32(2.1) + u * F32(5.0)),
                    F32(steam_y) + F32(0.28) * u,
                    F32(0.025) * np.cos(t32 * F32(2.5) + ii * F32(1.7)),
                ),
                axis=-1,
            )
            s_rad = F32(0.048) + F32(0.042) * u
            s_col = _COL_STEAM[None, :] * (F32(0.55) * np.sin(F32(math.pi) * u))[:, None]
            steam_collector.append((s_pts, s_rad, s_col))

    rasterize_triangles(
        fb, cam,
        np.concatenate(v_parts, axis=0),
        np.concatenate(t_parts, axis=0),
        np.concatenate(c_parts, axis=0),
        mat_ids=np.concatenate(m_parts, axis=0),
        light_dir=ldir, point_lights=pls, cull_back=True,
        emissive=np.concatenate(e_parts, axis=0),
        spec_strength=0.58, spec_power=30.0,
    )


# -----------------------------------------------------------------------------
# 8. Tangled 3D Fairy-Light Strand, Lush Ceiling Swag Garlands & Batched 3D Hearts
# -----------------------------------------------------------------------------
def draw_tangled_lights_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    points,
    t: float = 0.0,
    beat: float = 0.0,
    bulb_scale: float = 1.0,
    active: float = 1.0,
    draw_wire: bool = True,
) -> None:
    """Smooth vectorized 3D fairy-light wire connecting `points` with glowing multicolored bulbs."""
    pts = np.asarray(points, F32)
    if pts.ndim != 2 or len(pts) < 2 or pts.shape[1] != 3:
        return

    p0 = pts[:-1]
    p1 = pts[1:]
    spans = np.linalg.norm(p1 - p0, axis=-1)
    sags = np.minimum(F32(0.14), spans * F32(0.16))
    mids = (p0 + p1) * F32(0.5)
    mids[:, 1] -= sags

    if draw_wire:
        draw_line_3d(
            fb, cam, p0, p1, _COL_WIRE_DARK,
            width_px=1.0, mat_id=MAT_FOLIAGE, additive=False, alpha=0.88,
        )

    bulb_pts = mids
    nb = len(bulb_pts)
    act = float(max(0.0, min(1.5, active)))
    bt = float(max(0.0, min(1.5, beat)))
    bsc = max(float(bulb_scale), 0.15)

    idx_c = np.arange(nb) % len(_LIGHT_PALETTE)
    base_c = _LIGHT_PALETTE[idx_c]
    bx, by, bd, ok = cam.project(bulb_pts)
    if not ok.any():
        return
    vi = np.flatnonzero(ok)
    st = fb.get_stamper()

    if act <= 0.02:
        st.soft_splat(
            fb, bx[vi], by[vi], bd[vi] - F32(0.05),
            np.clip(cam.pixel_radius(0.045 * bsc, bd[vi]), F32(0.45), F32(1.1)),
            base_c[vi] * F32(0.22), additive=False, mat_id=MAT_METAL, depth_test=True,
        )
        return

    ph = np.arange(nb, dtype=F32)[vi] * F32(0.95)
    tw = (F32(0.62) + F32(0.38) * np.sin(F32(t * 4.4) - ph)) * F32(act * (0.96 + 0.36 * bt))
    bcol = base_c[vi] * tw[:, None]
    st.soft_splat(
        fb, bx[vi], by[vi], bd[vi] - F32(0.05),
        np.clip(cam.pixel_radius(0.175 * bsc, bd[vi]), F32(1.2), F32(3.6)),
        bcol * F32(0.56), additive=True, mat_id=MAT_GLOW, depth_test=True,
    )
    st.soft_splat(
        fb, bx[vi], by[vi], bd[vi] - F32(0.08),
        np.clip(cam.pixel_radius(0.068 * bsc, bd[vi]), F32(0.65), F32(1.60)),
        bcol * F32(0.88) + F32(0.34 * min(act, 1.0)),
        additive=True, mat_id=MAT_GLOW, depth_test=True,
    )


_GARLAND_SWAG_CACHE: dict[tuple, tuple] = {}


def _get_swag_garland(x0: float, x1: float, y_top: float, z: float, sag: float, n_swags: int, with_pine: bool):
    key = (round(x0, 2), round(x1, 2), round(y_top, 2), round(z, 2), round(sag, 2), int(n_swags), bool(with_pine))
    cached = _GARLAND_SWAG_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_GARLAND_SWAG_CACHE) >= 8:
        _GARLAND_SWAG_CACHE.clear()

    mp = _MeshPack()
    pine_a = hex_rgb("#16582e")
    pine_b = hex_rgb("#247840")
    bow_r = hex_rgb("#e02038")
    bow_hi = hex_rgb("#ff5268")
    gold_pin = hex_rgb("#ffd658")

    bulbs_list: list[list[float]] = []
    n_per = 10
    span_x = (x1 - x0) / n_swags
    for si in range(n_swags):
        sx0 = x0 + si * span_x
        sx1 = sx0 + span_x
        for k in range(n_per):
            u = k / n_per
            u_next = (k + 1) / n_per
            px0 = sx0 + span_x * u
            py0 = y_top - sag * 4.0 * u * (1.0 - u)
            px1 = sx0 + span_x * u_next
            py1 = y_top - sag * 4.0 * u_next * (1.0 - u_next)
            if with_pine:
                pc = pine_a if ((si * n_per + k) % 2 == 0) else pine_b
                mp.add_prism_seg((px0, py0, z), (px1, py1, z), 0.085, 0.085, pc, mat=MAT_FOLIAGE, emissive=0.08)
            else:
                mp.add_prism_seg((px0, py0, z), (px1, py1, z), 0.022, 0.022, _COL_WIRE_DARK, mat=MAT_METAL)
            if k % 2 == 1:
                bulbs_list.append([0.5 * (px0 + px1), 0.5 * (py0 + py1) - 0.05, z + 0.07])
        # Crimson bow at each interior & outer swag pin!
        if with_pine:
            for side in (-1.0, 1.0):
                mp.add_octa(sx0 + side * 0.13, y_top - 0.02, z + 0.08, 0.12, 0.075, 0.05, bow_r, mat=MAT_CHAR, emissive=0.22)
            mp.add_octa(sx0, y_top - 0.02, z + 0.10, 0.065, 0.065, 0.05, bow_hi, mat=MAT_GLOW, emissive=0.35)
    if with_pine:
        for side in (-1.0, 1.0):
            mp.add_octa(x1 + side * 0.13, y_top - 0.02, z + 0.08, 0.12, 0.075, 0.05, bow_r, mat=MAT_CHAR, emissive=0.22)
        mp.add_octa(x1, y_top - 0.02, z + 0.10, 0.065, 0.065, 0.05, gold_pin, mat=MAT_GLOW, emissive=0.35)

    mv, mt, mc, mm, me = mp.build()
    mn = _compute_tri_normals(mv, mt)
    mv, mt, mc, mm, me, mn = _cull_front_mesh(mv, mt, mc, mm, me, mn, nz_min=-0.50, ny_min=-0.95)
    bulbs = np.asarray(bulbs_list, F32)
    nb = len(bulbs)
    b_cols = _LIGHT_PALETTE[np.arange(nb) % len(_LIGHT_PALETTE)]
    b_ph = np.arange(nb, dtype=F32) * F32(0.85)
    res = (mv, mt, mc, mm, me, mn, bulbs, b_cols, b_ph)
    _GARLAND_SWAG_CACHE[key] = res
    return res


def draw_festive_garland_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    x0: float,
    x1: float,
    y_top: float,
    z: float,
    sag: float = 0.52,
    n_swags: int = 3,
    with_pine: bool = True,
    t: float = 0.0,
    beat: float = 0.0,
    active: float = 1.0,
    light_dir=(0.2, 0.8, 0.55),
    include_static: bool = True,
    include_dynamic: bool = True,
) -> None:
    """Lush pre-cached scalloped evergreen & glowing fairy-light swag garland (1 mesh + 1 splat!)."""
    mv, mt, mc, mm, me, mn, bulbs, b_cols, b_ph = _get_swag_garland(x0, x1, y_top, z, sag, n_swags, with_pine)
    if include_static:
        rasterize_triangles(
            fb, cam, mv, mt, mc, normals=mn, mat_ids=mm,
            light_dir=light_dir, light_col=(1.0, 0.94, 0.82),
            amb_sky=(0.30, 0.28, 0.34), amb_gnd=(0.18, 0.14, 0.12),
            cull_back=True, emissive=me, spec_strength=0.16,
        )
    if not include_dynamic or active <= 0.02:
        return
    bx, by, bd, ok = cam.project(bulbs)
    if not ok.any():
        return
    vi = np.flatnonzero(ok)
    tw = (F32(0.64) + F32(0.36) * np.sin(F32(t * 3.8) - b_ph[vi])) * F32(active * (0.98 + 0.32 * beat))
    cols = b_cols[vi] * tw[:, None]
    # Merge halo + bright core into ONE single soft_splat call!
    bxs = np.concatenate((bx[vi], bx[vi]), axis=0)
    bys = np.concatenate((by[vi], by[vi]), axis=0)
    bds = np.concatenate((bd[vi] - F32(0.06), bd[vi] - F32(0.10)), axis=0)
    r1 = np.clip(cam.pixel_radius(0.22, bd[vi]), F32(1.4), F32(3.8))
    r2 = np.clip(cam.pixel_radius(0.085, bd[vi]), F32(0.75), F32(1.65))
    c_all = np.concatenate((cols * F32(0.55), cols * F32(0.88) + F32(0.32 * min(active, 1.0))), axis=0)
    fb.get_stamper().soft_splat(
        fb, bxs, bys, bds, np.concatenate((r1, r2), axis=0),
        c_all, additive=True, mat_id=MAT_GLOW, depth_test=True,
    )


def _build_heart_unit_mesh():
    """Plump sculpted 3D heart template (24 tris) for ultra-fast single-batch floating hearts!"""
    mp = _MeshPack()
    white = np.ones(3, F32)
    mp.add_octa(-0.24, 0.14, 0.0, 0.28, 0.28, 0.20, white, mat=MAT_GLOW)
    mp.add_octa(+0.24, 0.14, 0.0, 0.28, 0.28, 0.20, white, mat=MAT_GLOW)
    mp.add_prism_seg((0.0, 0.10, 0.0), (0.0, -0.42, 0.0), 0.32, 0.04, white, mat=MAT_GLOW)
    return mp.build()


_HEART_UNIT = _build_heart_unit_mesh()


def draw_hearts_batch_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    hearts_spec: Sequence[tuple[np.ndarray, float, float, np.ndarray, float]],
    light_dir=(0.25, 0.72, 0.65),
) -> None:
    """Render all active 3D floating hearts in ONE batched `rasterize_triangles` call!

    Each item in `hearts_spec` is `(center3, scale, yaw, color3, emissive_gain)`.
    """
    if not hearts_spec:
        return
    hv, ht, hc, hm, _ = _HEART_UNIT
    nv = len(hv)
    nt = len(ht)
    v_parts = []
    t_parts = []
    c_parts = []
    e_parts = []
    v_off = 0
    for center, sc, yaw, col, em_g in hearts_spec:
        if sc < 0.04:
            continue
        R = _rot_y(float(yaw))
        v_parts.append(_xform_verts(hv, v3(center), R, float(sc)))
        t_parts.append(ht + I32(v_off))
        c_i = hc * v3(col)[None, :]
        c_parts.append(c_i)
        e_parts.append(c_i * F32(em_g))
        v_off += nv
    if not v_parts:
        return
    rasterize_triangles(
        fb, cam,
        np.concatenate(v_parts, axis=0),
        np.concatenate(t_parts, axis=0),
        np.concatenate(c_parts, axis=0),
        mat_ids=MAT_GLOW,
        light_dir=light_dir,
        cull_back=True,
        emissive=np.concatenate(e_parts, axis=0),
        spec_strength=0.45,
    )


# -----------------------------------------------------------------------------
# 9. Overhead Double-Strand Festive Catenary Lights (`draw_lmg_lights_3d`)
# -----------------------------------------------------------------------------
_LMG_U1_WIRE = np.linspace(0.0, 1.0, 11, dtype=F32)
_LMG_U2_WIRE = np.linspace(0.0, 1.0, 15, dtype=F32)
_LMG_U1_BULB = np.linspace(0.04, 0.96, 20, dtype=F32)
_LMG_U2_BULB = np.linspace(0.04, 0.96, 24, dtype=F32)
_LMG_Y1_WIRE = (-F32(1.84) * _LMG_U1_WIRE * (F32(1.0) - _LMG_U1_WIRE)).astype(F32)
_LMG_Y2_WIRE = (-(F32(0.22) + F32(0.54) * np.abs(np.sin(_LMG_U2_WIRE * F32(math.tau))))).astype(F32)
_LMG_Y1_BULB = (-F32(1.84) * _LMG_U1_BULB * (F32(1.0) - _LMG_U1_BULB)).astype(F32)
_LMG_Y2_BULB = (-(F32(0.22) + F32(0.54) * np.abs(np.sin(_LMG_U2_BULB * F32(math.tau))))).astype(F32)
_LMG_NB = len(_LMG_U1_BULB) + len(_LMG_U2_BULB)
_LMG_BASE_COLS = _LIGHT_PALETTE[np.arange(_LMG_NB) % len(_LIGHT_PALETTE)]
_LMG_PHASES = (np.arange(_LMG_NB, dtype=F32) * F32(0.62)).astype(F32)


def draw_lmg_lights_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    anchor_world,
    right_dir,
    width: float = 9.0,
    active_alpha: float = 1.0,
    t: float = 0.0,
    beat: float = 0.0,
) -> None:
    """Drapes a festive double-strand catenary fairy-light string across upper 3D eaves."""
    anc = v3(anchor_world)
    rdir = normalize3(right_dir)
    if float(np.linalg.norm(rdir)) < 1e-4:
        rdir = v3(1.0, 0.0, 0.0)
    w = max(float(width), 0.5)
    a = float(max(0.0, min(1.0, active_alpha)))
    bt = float(max(0.0, min(1.5, beat)))

    # Lean pre-indexed wire segments (zero per-frame sin/hex_rgb overhead!)
    s1 = anc[None, :] + rdir[None, :] * ((_LMG_U1_WIRE - F32(0.5)) * F32(w))[:, None]
    s1[:, 1] += _LMG_Y1_WIRE

    s2 = anc[None, :] + rdir[None, :] * ((_LMG_U2_WIRE - F32(0.5)) * F32(w))[:, None]
    s2[:, 1] += _LMG_Y2_WIRE

    wire_col = _COL_WIRE_LMG_OFF * F32(1.0 - 0.5 * a) + _COL_WIRE_LMG_ON * F32(0.5 * a)
    p0 = np.concatenate((s1[:-1], s2[:-1]), axis=0)
    p1 = np.concatenate((s1[1:], s2[1:]), axis=0)
    draw_line_3d(
        fb, cam, p0, p1, wire_col,
        width_px=1.0, mat_id=MAT_FOLIAGE, additive=False, alpha=0.68 + 0.24 * a,
    )

    if a <= 0.02:
        return

    b1 = anc[None, :] + rdir[None, :] * ((_LMG_U1_BULB - F32(0.5)) * F32(w))[:, None]
    b1[:, 1] += _LMG_Y1_BULB
    b2 = anc[None, :] + rdir[None, :] * ((_LMG_U2_BULB - F32(0.5)) * F32(w))[:, None]
    b2[:, 1] += _LMG_Y2_BULB

    bulbs = np.concatenate((b1, b2), axis=0)
    bx, by, bd, ok = cam.project(bulbs)
    if not ok.any():
        return
    vi = np.flatnonzero(ok)

    chase = F32(0.52) + F32(0.48) * np.sin(F32(t * 4.6) - _LMG_PHASES[vi])
    gain = chase * F32(a * (0.94 + 0.36 * bt))
    bcol = _LMG_BASE_COLS[vi] * gain[:, None]

    st = fb.get_stamper()
    st.soft_splat(
        fb, bx[vi], by[vi], bd[vi] - F32(0.06),
        np.clip(cam.pixel_radius(0.25, bd[vi]), F32(1.4), F32(4.2)),
        bcol * F32(0.48), additive=True, mat_id=MAT_GLOW, depth_test=True,
    )
    st.soft_splat(
        fb, bx[vi], by[vi], bd[vi] - F32(0.10),
        np.clip(cam.pixel_radius(0.095, bd[vi]), F32(0.75), F32(1.85)),
        bcol * F32(0.86) + F32(0.32 * a), additive=True, mat_id=MAT_STAR, depth_test=True,
    )


# -----------------------------------------------------------------------------
# 10. Glowing ASCII Christmas-Light Banner Overlay: `"Merry Christmas /lmg/!"`
# -----------------------------------------------------------------------------
_OVERLAY_COLORS = (
    hex_rgb("#ff4256"),  # crimson bulb
    hex_rgb("#ffdc52"),  # warm gold bulb
    hex_rgb("#3cf080"),  # holly emerald bulb
    hex_rgb("#54ecff"),  # winter ice-cyan bulb
    hex_rgb("#fff6dc"),  # snow-white bulb
)
_TEXT_GOLD = hex_rgb("#ffe678")
_TEXT_WHITE = hex_rgb("#fffaf2")
_TEXT_CRIMSON = hex_rgb("#ff7080")
_TEXT_EMERALD = hex_rgb("#74f6a4")
_TEXT_CYAN = hex_rgb("#7cf2ff")
_WIRE_DIM = hex_rgb("#826c3c")


def draw_lmg_lights_overlay(canvas, active_alpha: float, t: float, beat: float) -> None:
    """Render glowing `"Merry Christmas /lmg/!"` Christmas-light bulb banner at rows 4..6.

    Strictly Hack-native ASCII (`*`, `o`, `+`, `~`, `-`, letters, `/`, `!` — ZERO tofu!).
    Safely shrinks for narrow widths and skips when `canvas.w < 38` or `canvas.h < 16`.
    """
    a = float(max(0.0, min(1.0, active_alpha)))
    if a <= 0.05 or canvas.w < 38 or canvas.h < 16:
        return

    a_s = a * a * (3.0 - 2.0 * a)
    bt = float(max(0.0, min(1.5, beat)))

    msg = "Merry Christmas /lmg/!"
    if canvas.w >= 50:
        left_pad = "* ~ o ~ +  "
        right_pad = "  + ~ o ~ *"
    else:
        left_pad = "* o  "
        right_pad = "  o *"

    mid_line = left_pad + msg + right_pad
    bw = len(mid_line)
    x0 = max(1, (canvas.w - bw) // 2)
    y_top, y_mid, y_bot = 4, 5, 6

    # Soft feathered dark velvet backing (gentler on outer rows 4 & 6, deeper behind row 5 text!)
    tint = _COL_VELVET_TINT
    canvas.shade(x0, y_top, bw, 1, factor=1.0 - 0.42 * a_s, tint=tint, tint_amt=0.07 * a_s)
    canvas.shade(x0, y_bot, bw, 1, factor=1.0 - 0.42 * a_s, tint=tint, tint_amt=0.07 * a_s)
    canvas.shade(x0 - 2, y_mid, 2, 1, factor=1.0 - 0.36 * a_s, tint=tint, tint_amt=0.06 * a_s)
    canvas.shade(x0, y_mid, bw, 1, factor=1.0 - 0.62 * a_s, tint=tint, tint_amt=0.13 * a_s)
    canvas.shade(x0 + bw, y_mid, 2, 1, factor=1.0 - 0.36 * a_s, tint=tint, tint_amt=0.06 * a_s)

    bulb_glyphs = ("*", "o", "+", "o")
    n_pal = len(_OVERLAY_COLORS)

    def _put_blended(cx: int, cy: int, ch: str, fg_rgb: np.ndarray, alpha_c: float) -> None:
        if not (0 <= cx < canvas.w and 0 <= cy < canvas.h) or alpha_c <= 0.02:
            return
        bg_c = canvas.bg[cy, cx]
        col = np.clip(fg_rgb * F32(alpha_c) + bg_c * F32(1.0 - alpha_c), F32(0.0), F32(1.0))
        canvas.put(cx, cy, ch, col)

    # Top (row 4) & Bottom (row 6) twinkling multicolored fairy-light wire garlands!
    for row_idx, ry in ((0, y_top), (1, y_bot)):
        for i in range(bw):
            cx = x0 + i
            if (i + row_idx) % 3 == 0:
                bi = (i // 3) + row_idx * 2
                ch = bulb_glyphs[(bi + int(t * 1.4)) % len(bulb_glyphs)]
                base_c = _OVERLAY_COLORS[(bi + int(t * 0.9)) % n_pal]
                tw = 0.68 + 0.32 * math.sin(t * 4.4 - i * 0.55 + row_idx * 1.7)
                glow = min(1.18, tw * (0.94 + 0.28 * bt))
                col = np.clip(base_c * F32(glow) + F32(0.24 * max(0.0, glow - 0.85)), F32(0.0), F32(1.0))
                _put_blended(cx, ry, ch, col, a_s)
            else:
                wire_ch = "~" if ((i + row_idx) % 2 == 0) else "-"
                w_col = _WIRE_DIM * F32(0.75 + 0.25 * math.sin(t * 2.0 + i * 0.3))
                _put_blended(cx, ry, wire_ch, w_col, a_s * 0.85)

    # Center (row 5): flanking bulbs + glowing `"Merry Christmas /lmg/!"` Christmas-light text!
    msg_start = len(left_pad)
    msg_end = msg_start + len(msg)
    lmg_start = msg_start + msg.index("/lmg/!")

    for i, ch in enumerate(mid_line):
        cx = x0 + i
        if ch == " ":
            continue
        if i < msg_start or i >= msg_end:
            if ch in ("*", "o", "+"):
                base_c = _OVERLAY_COLORS[(i + int(t * 1.1)) % n_pal]
                tw = 0.72 + 0.28 * math.sin(t * 4.8 + i * 0.8)
                col = np.clip(base_c * F32(tw * (0.95 + 0.25 * bt)) + F32(0.18), F32(0.0), F32(1.0))
                _put_blended(cx, y_mid, ch, col, a_s)
            else:
                _put_blended(cx, y_mid, ch, _WIRE_DIM, a_s * 0.85)
        else:
            wave = 0.5 + 0.5 * math.sin(t * 3.6 - i * 0.42)
            pulse = min(1.0, 0.86 + 0.14 * wave + 0.16 * bt)
            if i >= lmg_start:
                base = _TEXT_GOLD if ch in ("/", "!") else (_TEXT_CYAN * F32(0.55) + _TEXT_WHITE * F32(0.45))
            elif i < msg_start + 5:
                base = _TEXT_GOLD * F32(0.72) + _TEXT_WHITE * F32(0.28)
            else:
                ci = (i - msg_start) % 3
                if ci == 0:
                    base = _TEXT_CRIMSON * F32(0.72) + _TEXT_WHITE * F32(0.28)
                elif ci == 1:
                    base = _TEXT_WHITE
                else:
                    base = _TEXT_EMERALD * F32(0.70) + _TEXT_WHITE * F32(0.30)
            col = np.clip(base * F32(pulse) + _TEXT_WHITE * F32(0.14 * wave), F32(0.0), F32(1.0))
            _put_blended(cx, y_mid, ch, col, a_s)


__all__ = [
    "draw_holy_spirit_dove_3d",
    "draw_christmas_tree_3d",
    "draw_nativity_set_3d",
    "draw_hearth_and_stockings_3d",
    "draw_gift_box_3d",
    "draw_step_ladder_3d",
    "draw_cocoa_mug_3d",
    "draw_cocoa_mugs_batch_3d",
    "draw_tangled_lights_3d",
    "draw_festive_garland_3d",
    "draw_hearts_batch_3d",
    "draw_lmg_lights_3d",
    "draw_lmg_lights_overlay",
]
