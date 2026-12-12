# SPDX-License-Identifier: AGPL-3.0-or-later
"""3D Pac-Man-ified chibi girls, sculpted bakery sweets, cakes & glowing 3D hearts for Chibi Pac-Party.

Every Pac-girl is rendered as a plump, glossy, bouncy 3D Pac-orb featuring a real
analytic CSG wedge-chomp mouth (opening and snapping shut to the beat & while eating),
expressive anime eyes (`smug`, `sparkle`, `happy`, `hug`, `blink`), rosy blushes,
stubby animated hug-arms, and each girl's unmistakable custom 3D hair & accessories:
  - Pac-Gemma: sky-cyan wavy hair, tilted navy beret + white-rimmed 4-color `G` pin, navy bow
  - Pac-Neon: midnight-indigo hair, glowing electric-cyan & hot-magenta hair ribbons
  - Pac-Mini: crisp 50/50 split jet-black / snowy-white bob, emerald-green eyes, teal accent
  - Pac-Dipsy: dark twin Chinese buns, royal-blue & white hair flowers, gold tassels, round glasses
  - Pac-Kimi: flowing platinum silver-white hair trailing in motion, monochrome black/white K-bow
  - Pac-Chonk: fiery ginger-orange messy tufts, fluffy cat ears, golden-amber eyes, red collar + gold bell, mosaic orb
  - Pac-Inky: glossy jet-black hair, luminous amethyst eyes, lavender-grey body + dripping black-ink wisps

Performance architecture:
  - `MeshBatch` merges prebuilt sculpted 3D meshes for ALL treats, macarons, 3D hearts,
    and Pac-girls' hair/accessories/feet/hug-arms into ONE single `rasterize_triangles` call
    per frame (replacing ~240 individual analytic ellipsoid/capsule calls!).
  - `draw_pac_orb_3d` keeps exact per-pixel analytic CSG chomping mouth & crisp anime eyes,
    with wedge math masked strictly to `in_wedge` pixels and pre-resolved girl palettes.
"""

from __future__ import annotations

import math
import numpy as np

from . import _characters as _ch
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_FOLIAGE,
    MAT_GLOW,
    MAT_METAL,
    Camera3D,
    FrameBuffer3D,
    _parse_point_lights,
    _shade_points_and_dir,
    draw_ellipsoid_3d,
    hex_rgb,
    normalize3,
    rasterize_triangles,
    v3,
)

# -----------------------------------------------------------------------------
# Character palettes (resolved once at import time -> zero per-frame dict lookups!)
# -----------------------------------------------------------------------------
_FALLBACK_MINI = {
    "accent": hex_rgb("#26d9cf"),
    "hair_l": hex_rgb("#141822"),
    "hair_l_hi": hex_rgb("#3c445c"),
    "hair_r": hex_rgb("#f4f7ff"),
    "hair_r_sh": hex_rgb("#c4d0e6"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#ebd0c4"),
    "blush": hex_rgb("#ffa5ba"),
    "eye_hi": hex_rgb("#48e672"),
    "eye_lo": hex_rgb("#178c44"),
    "eye_dark": hex_rgb("#121a20"),
    "white": hex_rgb("#ffffff"),
    "black": hex_rgb("#161a24"),
    "teal": hex_rgb("#26d9cf"),
}

_FALLBACK_INKY = {
    "accent": hex_rgb("#9b59ff"),
    "hair": hex_rgb("#12131c"),
    "hair_hi": hex_rgb("#4b466a"),
    "ink": hex_rgb("#0d0d14"),
    "ink_hi": hex_rgb("#3e3a58"),
    "body": hex_rgb("#c8cadc"),
    "body_sh": hex_rgb("#9496b2"),
    "violet": hex_rgb("#9b59ff"),
    "skin": hex_rgb("#fff2ee"),
    "skin_sh": hex_rgb("#e9cdd0"),
    "blush": hex_rgb("#ffa4c8"),
    "eye_hi": hex_rgb("#b478ff"),
    "eye_lo": hex_rgb("#5e24b8"),
    "eye_dark": hex_rgb("#141026"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_CHONK = {
    "accent": hex_rgb("#f47a20"),
    "hair": hex_rgb("#f4761e"),
    "hair_hi": hex_rgb("#ffb852"),
    "hair_sh": hex_rgb("#b53c12"),
    "ear_in": hex_rgb("#ffe7cf"),
    "mosaic_a": hex_rgb("#ff9d28"),
    "mosaic_b": hex_rgb("#ffcb38"),
    "mosaic_c": hex_rgb("#dd3828"),
    "collar": hex_rgb("#dc242a"),
    "bell": hex_rgb("#ffe04c"),
    "skin": hex_rgb("#fff2e8"),
    "skin_sh": hex_rgb("#ecc8b6"),
    "blush": hex_rgb("#ff9aa6"),
    "eye_hi": hex_rgb("#ffcb3c"),
    "eye_lo": hex_rgb("#b86610"),
    "eye_dark": hex_rgb("#26160e"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_KIMI = {
    "accent": hex_rgb("#e8edf8"),
    "hair": hex_rgb("#dce2f0"),
    "hair_hi": hex_rgb("#ffffff"),
    "hair_sh": hex_rgb("#9aa4bc"),
    "black": hex_rgb("#161822"),
    "pearl": hex_rgb("#f4f6fc"),
    "skin": hex_rgb("#fff4ee"),
    "skin_sh": hex_rgb("#ebd0c6"),
    "blush": hex_rgb("#ffa6b8"),
    "eye_hi": hex_rgb("#d69a68"),
    "eye_lo": hex_rgb("#5c3a2a"),
    "eye_dark": hex_rgb("#1c1518"),
    "white": hex_rgb("#ffffff"),
}

_FALLBACK_DIPSY = {
    "accent": hex_rgb("#2460e8"),
    "hair": hex_rgb("#1e1a22"),
    "hair_hi": hex_rgb("#484256"),
    "blue": hex_rgb("#1e52d8"),
    "blue_hi": hex_rgb("#5c98ff"),
    "blue_dark": hex_rgb("#12308a"),
    "gold": hex_rgb("#f8cb46"),
    "flower_w": hex_rgb("#f8fbff"),
    "glasses": hex_rgb("#2e2624"),
    "skin": hex_rgb("#fff3ec"),
    "skin_sh": hex_rgb("#edd0c2"),
    "blush": hex_rgb("#ffa2b4"),
    "eye_hi": hex_rgb("#8c6244"),
    "eye_lo": hex_rgb("#3e2416"),
    "eye_dark": hex_rgb("#1a1210"),
    "white": hex_rgb("#ffffff"),
}


def _pal_color(pal_name: str, fallback_dict: dict, *keys: str) -> np.ndarray:
    ext = getattr(_ch, pal_name, None)
    if isinstance(ext, dict):
        for k in keys:
            if k in ext:
                return v3(ext[k])
    for k in keys:
        if k in fallback_dict:
            return fallback_dict[k]
    return fallback_dict["accent"]


# Pre-resolve all 7 girl palettes once at module load
_P_MINI = {
    "accent": _pal_color("MINI", _FALLBACK_MINI, "accent"),
    "hair_l": _pal_color("MINI", _FALLBACK_MINI, "hair_l", "hair_black", "black"),
    "hair_l_hi": _pal_color("MINI", _FALLBACK_MINI, "hair_l_hi", "black_hi"),
    "hair_r": _pal_color("MINI", _FALLBACK_MINI, "hair_r", "hair_white", "white"),
    "hair_r_sh": _pal_color("MINI", _FALLBACK_MINI, "hair_r_sh", "collar_sh"),
    "teal": _pal_color("MINI", _FALLBACK_MINI, "teal", "accent"),
    "skin": _pal_color("MINI", _FALLBACK_MINI, "skin"),
    "blush": _pal_color("MINI", _FALLBACK_MINI, "blush"),
    "eye_hi": _pal_color("MINI", _FALLBACK_MINI, "eye_hi", "eye"),
    "eye_lo": _pal_color("MINI", _FALLBACK_MINI, "eye_lo"),
    "eye_dark": _pal_color("MINI", _FALLBACK_MINI, "eye_dark"),
    "white": _FALLBACK_MINI["white"],
}
_P_DIPSY = {
    "accent": _pal_color("DIPSY", _FALLBACK_DIPSY, "accent"),
    "hair": _pal_color("DIPSY", _FALLBACK_DIPSY, "hair"),
    "hair_hi": _pal_color("DIPSY", _FALLBACK_DIPSY, "hair_hi"),
    "blue": _pal_color("DIPSY", _FALLBACK_DIPSY, "blue", "qipao", "accent"),
    "blue_hi": _pal_color("DIPSY", _FALLBACK_DIPSY, "blue_hi"),
    "gold": _pal_color("DIPSY", _FALLBACK_DIPSY, "gold"),
    "flower_w": _FALLBACK_DIPSY["flower_w"],
    "glasses": _FALLBACK_DIPSY["glasses"],
    "skin": _pal_color("DIPSY", _FALLBACK_DIPSY, "skin"),
    "blush": _pal_color("DIPSY", _FALLBACK_DIPSY, "blush"),
    "eye_hi": _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_hi"),
    "eye_lo": _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_lo"),
    "eye_dark": _pal_color("DIPSY", _FALLBACK_DIPSY, "eye_dark"),
    "white": _FALLBACK_DIPSY["white"],
}
_P_KIMI = {
    "accent": _pal_color("KIMI", _FALLBACK_KIMI, "accent"),
    "hair": _pal_color("KIMI", _FALLBACK_KIMI, "hair"),
    "hair_hi": _pal_color("KIMI", _FALLBACK_KIMI, "hair_hi"),
    "hair_sh": _pal_color("KIMI", _FALLBACK_KIMI, "hair_sh"),
    "black": _pal_color("KIMI", _FALLBACK_KIMI, "black", "outfit"),
    "pearl": _FALLBACK_KIMI["pearl"],
    "skin": _pal_color("KIMI", _FALLBACK_KIMI, "skin"),
    "blush": _pal_color("KIMI", _FALLBACK_KIMI, "blush"),
    "eye_hi": _pal_color("KIMI", _FALLBACK_KIMI, "eye_hi"),
    "eye_lo": _pal_color("KIMI", _FALLBACK_KIMI, "eye_lo"),
    "eye_dark": _pal_color("KIMI", _FALLBACK_KIMI, "eye_dark"),
    "white": _FALLBACK_KIMI["white"],
}
_P_CHONK = {
    "accent": _pal_color("CHONK", _FALLBACK_CHONK, "accent"),
    "hair": _pal_color("CHONK", _FALLBACK_CHONK, "hair", "accent"),
    "hair_hi": _pal_color("CHONK", _FALLBACK_CHONK, "hair_hi"),
    "ear_in": _FALLBACK_CHONK["ear_in"],
    "mosaic_a": _FALLBACK_CHONK["mosaic_a"],
    "mosaic_b": _FALLBACK_CHONK["mosaic_b"],
    "mosaic_c": _FALLBACK_CHONK["mosaic_c"],
    "collar": _pal_color("CHONK", _FALLBACK_CHONK, "collar"),
    "bell": _FALLBACK_CHONK["bell"],
    "skin": _pal_color("CHONK", _FALLBACK_CHONK, "skin"),
    "blush": _pal_color("CHONK", _FALLBACK_CHONK, "blush"),
    "eye_hi": _pal_color("CHONK", _FALLBACK_CHONK, "eye_hi"),
    "eye_lo": _pal_color("CHONK", _FALLBACK_CHONK, "eye_lo"),
    "eye_dark": _pal_color("CHONK", _FALLBACK_CHONK, "eye_dark"),
    "white": _FALLBACK_CHONK["white"],
}
_P_INKY = {
    "accent": _pal_color("INKY", _FALLBACK_INKY, "accent"),
    "hair": _pal_color("INKY", _FALLBACK_INKY, "hair"),
    "hair_hi": _pal_color("INKY", _FALLBACK_INKY, "hair_hi"),
    "ink": _FALLBACK_INKY["ink"],
    "ink_hi": _FALLBACK_INKY["ink_hi"],
    "body": _pal_color("INKY", _FALLBACK_INKY, "body", "top"),
    "violet": _pal_color("INKY", _FALLBACK_INKY, "violet", "accent"),
    "skin": _pal_color("INKY", _FALLBACK_INKY, "skin"),
    "blush": _pal_color("INKY", _FALLBACK_INKY, "blush"),
    "eye_hi": _pal_color("INKY", _FALLBACK_INKY, "eye_hi"),
    "eye_lo": _pal_color("INKY", _FALLBACK_INKY, "eye_lo"),
    "eye_dark": _pal_color("INKY", _FALLBACK_INKY, "eye_dark"),
    "white": _FALLBACK_INKY["white"],
}

_GIRL_ACCENTS = {
    "gemma": _ch.GEMMA["accent"],
    "neon": _ch.NEON["accent"],
    "mini": _P_MINI["accent"],
    "inky": _P_INKY["accent"],
    "chonk": _P_CHONK["accent"],
    "kimi": _P_KIMI["accent"],
    "dipsy": _P_DIPSY["accent"],
}
_GIRL_FOOT_COLS = {
    "gemma": _ch.GEMMA["navy_mid"],
    "neon": _ch.NEON["pink"],
    "mini": _P_MINI["teal"],
    "dipsy": _P_DIPSY["blue"],
    "kimi": _P_KIMI["black"],
    "chonk": _P_CHONK["collar"],
    "inky": _P_INKY["ink"],
}
_GIRL_RIM_COLS = {
    k: (col * F32(0.88) + np.array([0.26, 0.26, 0.26], F32)).astype(F32)
    for k, col in _GIRL_ACCENTS.items()
}
_GIRL_ARM_COLS = {
    k: (col * F32(0.70) + _ch.GEMMA["skin"] * F32(0.30)).astype(F32)
    for k, col in _GIRL_ACCENTS.items()
}
_SKIN_SHARED = _ch.GEMMA["skin"]


def get_girl_accent(name: str) -> np.ndarray:
    """Return signature UI/particle accent RGB for a Pac-girl."""
    return _GIRL_ACCENTS.get(name.lower(), _P_MINI["accent"])


def rot_ypr(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Fast scalar right-handed rotation matrix Ry @ Rx @ Rz (zero intermediate arrays!)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cr + sy * sp * sr, -cy * sr + sy * sp * cr, sy * cp],
            [cp * sr,                 cp * cr,                -sp],
            [-sy * cr + cy * sp * sr, sy * sr + cy * sp * cr, cy * cp],
        ],
        F32,
    )


def _xform_fast(pos: np.ndarray, R: np.ndarray, scale: float, lx: float, ly: float, lz: float) -> np.ndarray:
    sx, sy, sz = lx * scale, ly * scale, lz * scale
    return np.array(
        [
            float(pos[0]) + float(R[0, 0]) * sx + float(R[0, 1]) * sy + float(R[0, 2]) * sz,
            float(pos[1]) + float(R[1, 0]) * sx + float(R[1, 1]) * sy + float(R[1, 2]) * sz,
            float(pos[2]) + float(R[2, 0]) * sx + float(R[2, 1]) * sy + float(R[2, 2]) * sz,
        ],
        F32,
    )


# -----------------------------------------------------------------------------
# Fast Dynamic Mesh Batcher (1 rasterize_triangles call for ALL treats, hearts & hair!)
# -----------------------------------------------------------------------------
class _LocalMesh:
    __slots__ = ("verts", "tris", "cols", "nrms", "ems", "mats")

    def __init__(self, verts, tris, cols, nrms, ems, mats):
        self.verts = verts.astype(F32)
        self.tris = tris.astype(I32)
        self.cols = cols.astype(F32)
        self.nrms = nrms.astype(F32)
        self.ems = ems.astype(F32)
        self.mats = mats.astype(U8)


class MeshBatch:
    """Accumulates transformed 3D triangle submeshes and flushes in 1 rasterize_triangles call."""

    __slots__ = ("_v", "_t", "_c", "_n", "_e", "_m", "_voff")

    def __init__(self):
        self._v: list[np.ndarray] = []
        self._t: list[np.ndarray] = []
        self._c: list[np.ndarray] = []
        self._n: list[np.ndarray] = []
        self._e: list[np.ndarray] = []
        self._m: list[np.ndarray] = []
        self._voff = 0

    def clear(self) -> None:
        self._v.clear()
        self._t.clear()
        self._c.clear()
        self._n.clear()
        self._e.clear()
        self._m.clear()
        self._voff = 0

    def add_mesh(
        self,
        mesh: _LocalMesh,
        pos: np.ndarray,
        scale: float = 1.0,
        rot: np.ndarray | None = None,
        color_mul: np.ndarray | None = None,
        em_override: np.ndarray | None = None,
    ) -> None:
        if rot is None:
            v = mesh.verts * F32(scale) + pos[None, :]
            n = mesh.nrms
        else:
            Rt = rot.T
            v = (mesh.verts @ (Rt * F32(scale))) + pos[None, :]
            n = mesh.nrms @ Rt
        self._v.append(v)
        self._t.append(mesh.tris + I32(self._voff))
        c = mesh.cols if color_mul is None else (mesh.cols * color_mul[None, :])
        self._c.append(c)
        self._n.append(n)
        self._e.append(mesh.ems if em_override is None else em_override)
        self._m.append(mesh.mats)
        self._voff += len(v)

    def add_raw(
        self,
        verts: np.ndarray,
        tris: np.ndarray,
        cols: np.ndarray,
        nrms: np.ndarray,
        ems: np.ndarray,
        mats: np.ndarray,
    ) -> None:
        self._v.append(verts)
        self._t.append(tris + I32(self._voff))
        self._c.append(cols)
        self._n.append(nrms)
        self._e.append(ems)
        self._m.append(mats)
        self._voff += len(verts)

    def flush(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        *,
        light_dir,
        light_col,
        amb_sky,
        amb_gnd,
        point_lights=(),
        fog_col=None,
        fog_dist: float = 44.0,
        spec_strength: float = 0.26,
        spec_power: float = 26.0,
    ) -> int:
        if not self._v:
            return 0
        verts = np.concatenate(self._v, axis=0)
        tris = np.concatenate(self._t, axis=0)
        cols = np.concatenate(self._c, axis=0)
        nrms = np.concatenate(self._n, axis=0)
        ems = np.concatenate(self._e, axis=0)
        mats = np.concatenate(self._m, axis=0)
        res = rasterize_triangles(
            fb, cam, verts, tris, cols,
            normals=nrms, mat_ids=mats, emissive=ems,
            light_dir=light_dir, light_col=light_col,
            amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, fog_col=fog_col, fog_dist=fog_dist,
            cull_back=True, spec_strength=spec_strength, spec_power=spec_power,
        )
        self.clear()
        return res


# -----------------------------------------------------------------------------
# Local-Space Low-Poly Mesh Primitives (run ONCE at import -> < 3 ms startup!)
# -----------------------------------------------------------------------------
class _MeshAcc:
    """Tiny helper to merge sculpted sub-primitives into one _LocalMesh."""

    def __init__(self):
        self.v: list[np.ndarray] = []
        self.t: list[np.ndarray] = []
        self.c: list[np.ndarray] = []
        self.n: list[np.ndarray] = []
        self.e: list[np.ndarray] = []
        self.m: list[np.ndarray] = []
        self.voff = 0

    def add(self, v, t, c, n, mat_id=MAT_CHAR, em=0.0):
        nt = len(t)
        v_a = v.astype(F32)
        t_a = t.astype(I32)
        c_a = c.astype(F32)
        n_a = n.astype(F32)
        if np.ndim(em) == 0:
            em_a = c_a * F32(em) if float(em) > 0.0 else np.zeros((nt, 3), F32)
        elif np.ndim(em) == 1:
            em_a = np.broadcast_to(v3(em).reshape(1, 3), (nt, 3)).copy()
        else:
            em_a = em.astype(F32)
        self.v.append(v_a)
        self.t.append(t_a + I32(self.voff))
        self.c.append(c_a)
        self.n.append(n_a)
        self.e.append(em_a)
        self.m.append(np.full(nt, mat_id, U8))
        self.voff += len(v_a)

    def add_ellipsoid(self, center, radii, col, rot=None, segs=8, rings=2, mat_id=MAT_CHAR, em=0.0, stripe_col=None, bot_col=None):
        cen = v3(center)
        rad = np.full(3, float(radii), F32) if np.ndim(radii) == 0 else v3(radii)
        rx, ry, rz = float(rad[0]), float(rad[1]), float(rad[2])
        angs = np.linspace(0.0, math.tau, segs, endpoint=False, dtype=F32)
        ca, sa = np.cos(angs), np.sin(angs)

        if rings <= 2:
            lats = (-0.42, 0.42)
        else:
            lats = (-0.58, 0.0, 0.58)
        v_rings = []
        for ly in lats:
            r_lat = math.sqrt(max(0.05, 1.0 - ly * ly))
            v_rings.append(np.stack([ca * F32(r_lat * rx), np.full(segs, F32(ly * ry), F32), sa * F32(r_lat * rz)], axis=1))
        v_top = np.array([[0.0, ry, 0.0]], F32)
        v_bot = np.array([[0.0, -ry, 0.0]], F32)
        vl = np.concatenate(v_rings + [v_top, v_bot], axis=0)
        if rot is not None:
            verts = (vl @ np.asarray(rot, F32).T) + cen[None, :]
        else:
            verts = vl + cen[None, :]
        n_r = len(lats)
        idx_top = n_r * segs
        idx_bot = n_r * segs + 1

        tris = []
        for r in range(n_r - 1):
            b0 = r * segs
            b1 = (r + 1) * segs
            for j in range(segs):
                jn = (j + 1) % segs
                tris.append((b0 + j, b0 + jn, b1 + jn))
                tris.append((b0 + j, b1 + jn, b1 + j))
        top_b = (n_r - 1) * segs
        for j in range(segs):
            jn = (j + 1) % segs
            tris.append((top_b + j, top_b + jn, idx_top))
            tris.append((idx_bot, jn, j))
        tris_a = np.asarray(tris, I32)
        v0, v1, v2 = verts[tris_a[:, 0]], verts[tris_a[:, 1]], verts[tris_a[:, 2]]
        tc = (v0 + v1 + v2) * F32(1.0 / 3.0)
        cr = np.cross(v1 - v0, v2 - v0)
        flip = np.sum(cr * (tc - cen[None, :]), axis=-1) < F32(0.0)
        if flip.any():
            tris_a[flip, 1], tris_a[flip, 2] = tris_a[flip, 2].copy(), tris_a[flip, 1].copy()
            cr[flip] = -cr[flip]
        nl = np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), F32(1e-6))
        nrms = (cr / nl).astype(F32)

        c0 = v3(col)
        cols = np.broadcast_to(c0.reshape(1, 3), (len(tris_a), 3)).copy()
        if stripe_col is not None:
            sc = v3(stripe_col)
            bc = c0 if bot_col is None else v3(bot_col)
            ly_tc = (tc[:, 1] - cen[1]) / max(ry, 1e-4)
            is_mid = np.abs(ly_tc) < F32(0.24)
            is_bot = ly_tc <= F32(-0.24)
            cols[is_mid] = sc
            cols[is_bot] = bc
        self.add(verts, tris_a, cols, nrms, mat_id=mat_id, em=em)

    def add_capsule(self, p0, p1, r0, r1, col0, col1=None, sides=6, mat_id=MAT_CHAR, em=0.0):
        a = v3(p0)
        b = v3(p1)
        c0 = v3(col0)
        c1 = c0 if col1 is None else v3(col1)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-4:
            self.add_ellipsoid(a, max(r0, r1), c0, segs=sides, mat_id=mat_id, em=em)
            return
        dn = d / F32(ln)
        ref = v3(1.0, 0.0, 0.0) if abs(float(dn[0])) < 0.8 else v3(0.0, 0.0, 1.0)
        u = np.cross(dn, ref)
        u = u / F32(max(float(np.linalg.norm(u)), 1e-5))
        w = np.cross(dn, u)
        angs = np.linspace(0.0, math.tau, sides, endpoint=False, dtype=F32)
        ring = np.cos(angs)[:, None] * u[None, :] + np.sin(angs)[:, None] * w[None, :]
        v_bot = a[None, :] + ring * F32(r0)
        v_top = b[None, :] + ring * F32(r1)
        v_c0 = (a - dn * F32(r0 * 0.65)).reshape(1, 3)
        v_c1 = (b + dn * F32(r1 * 0.65)).reshape(1, 3)
        verts = np.concatenate((v_bot, v_top, v_c0, v_c1), axis=0)
        i_c0 = 2 * sides
        i_c1 = 2 * sides + 1
        mid_pt = (a + b) * F32(0.5)

        tris = []
        cols = []
        for j in range(sides):
            jn = (j + 1) % sides
            tris.append((j, jn, sides + jn))
            cols.append(c0 * F32(0.65) + c1 * F32(0.35))
            tris.append((j, sides + jn, sides + j))
            cols.append(c0 * F32(0.35) + c1 * F32(0.65))
            tris.append((i_c0, jn, j))
            cols.append(c0)
            tris.append((i_c1, sides + j, sides + jn))
            cols.append(c1)
        tris_a = np.asarray(tris, I32)
        v0, v1, v2 = verts[tris_a[:, 0]], verts[tris_a[:, 1]], verts[tris_a[:, 2]]
        tc = (v0 + v1 + v2) * F32(1.0 / 3.0)
        cr = np.cross(v1 - v0, v2 - v0)
        flip = np.sum(cr * (tc - mid_pt[None, :]), axis=-1) < F32(0.0)
        if flip.any():
            tris_a[flip, 1], tris_a[flip, 2] = tris_a[flip, 2].copy(), tris_a[flip, 1].copy()
            cr[flip] = -cr[flip]
        nl = np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), F32(1e-6))
        self.add(verts, tris_a, np.asarray(cols, F32), (cr / nl).astype(F32), mat_id=mat_id, em=em)

    def add_torus(self, center, ring_r, tube_r, dough_col, glaze_col, n_ring=12, n_tube=6, mat_id=MAT_CHAR, em=0.10):
        """Real sculpted 3D glazed donut torus (144 tris instead of 23 draw_ellipsoid_3d calls!!)."""
        cen = v3(center)
        verts = []
        for i in range(n_ring):
            th = i * (math.tau / n_ring)
            ct, st = math.cos(th), math.sin(th)
            for j in range(n_tube):
                ph = j * (math.tau / n_tube)
                cp, sp = math.cos(ph), math.sin(ph)
                rr = ring_r + tube_r * cp
                verts.append([cen[0] + rr * ct, cen[1] + tube_r * sp, cen[2] + rr * st])
        verts_a = np.asarray(verts, F32)
        tris = []
        cols = []
        ems = []
        dc = v3(dough_col)
        gc = v3(glaze_col)
        for i in range(n_ring):
            inxt = (i + 1) % n_ring
            for j in range(n_tube):
                jnxt = (j + 1) % n_tube
                a = i * n_tube + j
                b = inxt * n_tube + j
                c = inxt * n_tube + jnxt
                d = i * n_tube + jnxt
                # Upper half (sin(ph) > -0.10) gets glossy frosting glaze, lower half warm golden dough!
                ph_mid = (j + 0.5) * (math.tau / n_tube)
                is_glaze = math.sin(ph_mid) > -0.10
                fc = gc if is_glaze else dc
                fe = fc * F32(em) if is_glaze else np.zeros(3, F32)
                tris.append((a, b, c))
                tris.append((a, c, d))
                cols.append(fc)
                cols.append(fc)
                ems.append(fe)
                ems.append(fe)
        tris_a = np.asarray(tris, I32)
        v0, v1, v2 = verts_a[tris_a[:, 0]], verts_a[tris_a[:, 1]], verts_a[tris_a[:, 2]]
        tc = (v0 + v1 + v2) * F32(1.0 / 3.0)
        # Tube axis point at same ring angle for outward normal check
        ang_tc = np.arctan2(tc[:, 2] - cen[2], tc[:, 0] - cen[0])
        ax_pt = np.stack([cen[0] + np.cos(ang_tc) * F32(ring_r), np.full(len(tc), cen[1], F32), cen[2] + np.sin(ang_tc) * F32(ring_r)], axis=1)
        cr = np.cross(v1 - v0, v2 - v0)
        flip = np.sum(cr * (tc - ax_pt), axis=-1) < F32(0.0)
        if flip.any():
            tris_a[flip, 1], tris_a[flip, 2] = tris_a[flip, 2].copy(), tris_a[flip, 1].copy()
            cr[flip] = -cr[flip]
        nl = np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), F32(1e-6))
        self.add(verts_a, tris_a, np.asarray(cols, F32), (cr / nl).astype(F32), mat_id=mat_id, em=np.asarray(ems, F32))

    def build(self) -> _LocalMesh:
        return _LocalMesh(
            np.concatenate(self.v, axis=0),
            np.concatenate(self.t, axis=0),
            np.concatenate(self.c, axis=0),
            np.concatenate(self.n, axis=0),
            np.concatenate(self.e, axis=0),
            np.concatenate(self.m, axis=0),
        )


# -----------------------------------------------------------------------------
# Prebuilt Sculpted 3D Bakery Treats & Heart Meshes (built ONCE at startup!)
# -----------------------------------------------------------------------------
_CREAM = hex_rgb("#fff9f0")
_CREAM_SH = hex_rgb("#f0dcc8")
_BERRY_PINK = hex_rgb("#ff6ea0")
_BERRY_RED = hex_rgb("#f02848")
_LEAF_GREEN = hex_rgb("#34c85a")
_CHOCO = hex_rgb("#542c1c")
_DOUGH = hex_rgb("#e8a85c")
_MATCHA = hex_rgb("#4cb85a")
_MATCHA_DARK = hex_rgb("#2e7a3c")
_PLATE_W = hex_rgb("#f4f6fc")
_GOLD_CAKE = hex_rgb("#ffd64e")
_CANDLE_FLAME = hex_rgb("#ffbe3c")
_CUP_BLUE = hex_rgb("#78c8ff")
_SPRINKLE_COLS = (
    hex_rgb("#4ef0ff"),
    hex_rgb("#ffeb48"),
    hex_rgb("#ff5cb0"),
    hex_rgb("#68ff8a"),
    hex_rgb("#ffffff"),
)
_MAC_COLS = {
    "macaron_pink": hex_rgb("#ff8cc4"),
    "macaron_mint": hex_rgb("#76f0ba"),
    "macaron_lemon": hex_rgb("#ffe668"),
    "macaron_sky": hex_rgb("#78d8ff"),
}


def _build_treat_meshes() -> dict[str, _LocalMesh]:
    out: dict[str, _LocalMesh] = {}

    # 1. Strawberry Shortcake (plate + striped cream tier + 3 ruby berries + leaves + candle)
    m = _MeshAcc()
    m.add_ellipsoid((0.0, 0.04, 0.0), (0.64, 0.055, 0.64), _PLATE_W, segs=10, rings=2)
    m.add_ellipsoid((0.0, 0.30, 0.0), (0.48, 0.26, 0.48), _CREAM, segs=10, rings=3, stripe_col=_BERRY_PINK, bot_col=_CREAM_SH)
    for k in range(3):
        ang = k * (math.tau / 3.0) + 0.4
        sx, sz = math.cos(ang) * 0.24, math.sin(ang) * 0.24
        m.add_ellipsoid((sx, 0.58, sz), (0.11, 0.13, 0.11), _BERRY_RED, segs=6, rings=2, em=0.18)
        m.add_ellipsoid((sx, 0.69, sz), (0.075, 0.038, 0.075), _LEAF_GREEN, segs=5, rings=2, mat_id=MAT_FOLIAGE)
    m.add_capsule((0.0, 0.52, 0.0), (0.0, 0.86, 0.0), 0.045, 0.042, _BERRY_PINK, _CREAM, sides=5)
    out["shortcake"] = m.build()

    # 2. Giant 3-Tier Celebration Cake!
    m = _MeshAcc()
    m.add_ellipsoid((0.0, 0.06, 0.0), (0.94, 0.08, 0.94), _GOLD_CAKE, segs=10, rings=2, mat_id=MAT_METAL, em=0.12)
    m.add_ellipsoid((0.0, 0.34, 0.0), (0.76, 0.28, 0.76), _CREAM, segs=10, rings=3, stripe_col=_BERRY_PINK, bot_col=_CREAM_SH)
    m.add_ellipsoid((0.0, 0.72, 0.0), (0.54, 0.23, 0.54), _BERRY_PINK, segs=10, rings=3, stripe_col=_CREAM, bot_col=_BERRY_PINK * F32(0.85))
    m.add_ellipsoid((0.0, 1.02, 0.0), (0.34, 0.17, 0.34), _CREAM, segs=8, rings=2, em=0.14)
    for k in range(4):
        ang = k * (math.tau / 4.0) + 0.4
        m.add_ellipsoid((math.cos(ang) * 0.56, 0.62, math.sin(ang) * 0.56), (0.11, 0.13, 0.11), _BERRY_RED, segs=6, rings=2, em=0.22)
    for k in range(3):
        ang = k * (math.tau / 3.0) + 0.3
        cx, cz = math.cos(ang) * 0.15, math.sin(ang) * 0.15
        m.add_capsule((cx, 1.14, cz), (cx, 1.48, cz), 0.040, 0.038, _SPRINKLE_COLS[k], _CREAM, sides=5)
    out["giant_cake"] = m.build()

    # 3. Glazed Pink & Chocolate Donuts (TRUE 3D Torus + Rainbow Sprinkles!)
    for dkind, glaze in (("donut_pink", _BERRY_PINK), ("donut_choco", _CHOCO)):
        m = _MeshAcc()
        m.add_torus((0.0, 0.0, 0.0), 0.34, 0.165, _DOUGH, glaze, n_ring=12, n_tube=6, em=0.14)
        for i in range(6):
            ang = i * (math.tau / 6.0) + 0.25
            sp = (math.cos(ang) * 0.34, 0.165, math.sin(ang) * 0.34)
            m.add_ellipsoid(sp, (0.055, 0.042, 0.055), _SPRINKLE_COLS[i % len(_SPRINKLE_COLS)], segs=5, rings=2, mat_id=MAT_GLOW, em=0.60)
        out[dkind] = m.build()

    # 4. Swirl Frosted Cupcake with Ruby Cherry on Top!
    m = _MeshAcc()
    m.add_capsule((0.0, 0.04, 0.0), (0.0, 0.36, 0.0), 0.26, 0.36, _CUP_BLUE * F32(0.85), _CUP_BLUE, sides=8)
    m.add_ellipsoid((0.0, 0.44, 0.0), (0.42, 0.16, 0.42), _BERRY_PINK, segs=9, rings=2, em=0.14)
    m.add_ellipsoid((0.0, 0.60, 0.0), (0.30, 0.14, 0.30), _CREAM, segs=8, rings=2, em=0.08)
    m.add_ellipsoid((0.0, 0.74, 0.0), (0.17, 0.11, 0.17), _BERRY_PINK, segs=7, rings=2, em=0.14)
    m.add_ellipsoid((0.0, 0.88, 0.0), 0.11, _BERRY_RED, segs=6, rings=2, em=0.25)
    out["cupcake"] = m.build()

    # 5. Matcha Swiss Roll with Snowy Cream Spiral End-Cap + Strawberry!
    m = _MeshAcc()
    m.add_capsule((-0.34, 0.32, 0.0), (0.34, 0.32, 0.0), 0.30, 0.30, _MATCHA, _MATCHA_DARK, sides=8)
    m.add_ellipsoid((0.38, 0.32, 0.0), (0.12, 0.22, 0.22), _CREAM, segs=8, rings=2, em=0.08)
    m.add_ellipsoid((0.44, 0.32, 0.0), (0.07, 0.11, 0.11), _MATCHA, segs=6, rings=2)
    m.add_ellipsoid((0.0, 0.66, 0.0), 0.11, _BERRY_RED, segs=6, rings=2, em=0.20)
    out["matcha_roll"] = m.build()

    # 6. Pastel Macarons (double domed cookie shells + bright cream filling!)
    for mkind, mcol in _MAC_COLS.items():
        m = _MeshAcc()
        m.add_ellipsoid((0.0, 0.13, 0.0), (0.31, 0.10, 0.31), mcol, segs=8, rings=2, em=0.18)
        m.add_ellipsoid((0.0, 0.20, 0.0), (0.29, 0.06, 0.29), _CREAM, segs=8, rings=2, em=0.22)
        m.add_ellipsoid((0.0, 0.27, 0.0), (0.31, 0.10, 0.31), mcol, segs=8, rings=2, em=0.22)
        out[mkind] = m.build()

    return out


def _build_heart_mesh() -> _LocalMesh:
    """Sculpted plump 3D floating heart (unit white, tinted per instance!)."""
    m = _MeshAcc()
    w = np.array([1.0, 1.0, 1.0], F32)
    tip = (0.0, -0.44, 0.0)
    for sx in (-1.0, 1.0):
        lobe = (sx * 0.25, 0.16, 0.0)
        m.add_ellipsoid(lobe, (0.30, 0.30, 0.22), w, segs=7, rings=2, mat_id=MAT_GLOW, em=0.80)
        m.add_capsule(lobe, tip, 0.23, 0.07, w, w, sides=6, mat_id=MAT_GLOW, em=0.80)
    return m.build()


def _build_unit_foot_mesh() -> _LocalMesh:
    m = _MeshAcc()
    m.add_ellipsoid((0.0, 0.0, 0.0), (0.13, 0.085, 0.16), np.array([1.0, 1.0, 1.0], F32), segs=6, rings=2)
    return m.build()


def _build_girl_rig_meshes() -> dict[str, _LocalMesh]:
    """Prebuild each Pac-girl's 3D hair & signature accessories in orb-local space (1 batched draw!)."""
    rigs: dict[str, _LocalMesh] = {}

    # 1. Pac-Gemma: wavy sky-cyan cheek-locks + sleek back hair curtain + tilted navy beret + navy bow!
    m = _MeshAcc()
    for sx in (-1.0, 1.0):
        m.add_capsule((sx * 0.49, 0.26, 0.10), (sx * 0.62, -0.22, 0.04), 0.132, 0.092, _ch.GEMMA["hair"], _ch.GEMMA["hair_sh"], sides=6)
    for sx in (-0.32, -0.16, 0.0, 0.16, 0.32):
        zb = -0.34 - 0.10 * (1.0 - sx * sx * 4.0)
        m.add_capsule((sx, 0.28, zb), (sx * 1.12, -0.26, zb - 0.09), 0.145, 0.115, _ch.GEMMA["hair"], _ch.GEMMA["hair_sh"], sides=5)
    R_beret = rot_ypr(0.0, -0.24, -0.22)
    m.add_ellipsoid((0.06, 0.56, -0.04), (0.56, 0.21, 0.54), _ch.GEMMA["beret"], rot=R_beret, segs=10, rings=2)
    m.add_ellipsoid((0.0, -0.46, 0.44), 0.075, _ch.GEMMA["navy_dark"], segs=6, rings=2)
    for sx in (-1.0, 1.0):
        m.add_ellipsoid((sx * 0.16, -0.49, 0.42), (0.13, 0.08, 0.06), _ch.GEMMA["navy_mid"], segs=6, rings=2)
    rigs["gemma"] = m.build()

    # 2. Pac-Neon: sweeping twin glowing electric-cyan & hot-magenta hair ribbons + cyber clips!
    m = _MeshAcc()
    for sx, col_s in ((-1.0, _ch.NEON["cyan"]), (1.0, _ch.NEON["pink"])):
        p0 = (sx * 0.46, 0.36, 0.02)
        p1 = (sx * 0.68, 0.10, -0.34)
        p2 = (sx * 0.78, -0.18, -0.72)
        m.add_capsule(p0, p1, 0.115, 0.095, _ch.NEON["hair"], col_s, sides=6, mat_id=MAT_GLOW, em=0.45)
        m.add_capsule(p1, p2, 0.092, 0.055, col_s, col_s, sides=6, mat_id=MAT_GLOW, em=0.75)
        m.add_ellipsoid((sx * 0.50, 0.38, 0.14), 0.095, col_s, segs=6, rings=2, mat_id=MAT_GLOW, em=0.85)
    rigs["neon"] = m.build()

    # 3. Pac-Mini: 50/50 split jet-black / snowy-white short bob + glowing teal hair-barrette!
    m = _MeshAcc()
    m.add_capsule((-0.44, 0.34, 0.08), (-0.58, -0.22, 0.05), 0.16, 0.14, _P_MINI["hair_l"], _P_MINI["hair_l"], sides=6)
    m.add_capsule(( 0.44, 0.34, 0.08), ( 0.58, -0.22, 0.05), 0.16, 0.14, _P_MINI["hair_r"], _P_MINI["hair_r"], sides=6)
    m.add_capsule((-0.22, 0.52, 0.30), (-0.04, 0.54, 0.34), 0.052, 0.052, _P_MINI["teal"], _P_MINI["teal"], sides=5, mat_id=MAT_GLOW, em=0.75)
    rigs["mini"] = m.build()

    # 4. Pac-Dipsy: twin Chinese odango buns + royal-blue/white hair flowers + hanging gold tassels!
    m = _MeshAcc()
    for sx in (-1.0, 1.0):
        m.add_ellipsoid((sx * 0.48, 0.52, -0.02), (0.21, 0.21, 0.19), _P_DIPSY["hair"], segs=8, rings=2)
        m.add_ellipsoid((sx * 0.44, 0.52, 0.17), (0.115, 0.115, 0.065), _P_DIPSY["blue"], segs=7, rings=2, em=0.22)
        m.add_ellipsoid((sx * 0.44, 0.52, 0.22), 0.055, _P_DIPSY["flower_w"], segs=6, rings=2, em=0.28)
        m.add_capsule((sx * 0.56, 0.36, 0.08), (sx * 0.65, 0.04, 0.02), 0.042, 0.058, _P_DIPSY["gold"], _P_DIPSY["blue"], sides=5, em=0.30)
    rigs["dipsy"] = m.build()

    # 5. Pac-Kimi: sweeping platinum silver-white hair trail + sleek monochrome crown bow!
    m = _MeshAcc()
    for sx in (-1.0, 0.0, 1.0):
        p0 = (sx * 0.36, 0.34, -0.22)
        p1 = (sx * 0.46, 0.04, -0.66)
        p2 = (sx * 0.44, -0.20, -1.04)
        m.add_capsule(p0, p1, 0.17, 0.14, _P_KIMI["hair_hi"], _P_KIMI["hair"], sides=6)
        m.add_capsule(p1, p2, 0.135, 0.075, _P_KIMI["hair"], _P_KIMI["hair_hi"], sides=6)
    m.add_ellipsoid((0.34, 0.52, 0.16), (0.21, 0.12, 0.095), _P_KIMI["black"], segs=7, rings=2)
    m.add_ellipsoid((0.34, 0.52, 0.24), 0.065, _P_KIMI["hair_hi"], segs=6, rings=2, em=0.32)
    rigs["kimi"] = m.build()

    # 6. Pac-Chonk: fluffy pointed fiery-orange cat ears + cream inner ear + gleaming gold bell!
    m = _MeshAcc()
    for sx in (-1.0, 1.0):
        m.add_capsule((sx * 0.34, 0.44, 0.02), (sx * 0.54, 0.86, 0.05), 0.16, 0.048, _P_CHONK["hair"], _P_CHONK["hair_hi"], sides=6)
        m.add_capsule((sx * 0.35, 0.48, 0.12), (sx * 0.48, 0.75, 0.10), 0.088, 0.028, _P_CHONK["ear_in"], _P_CHONK["ear_in"], sides=5)
    m.add_ellipsoid((0.0, -0.47, 0.48), 0.115, _P_CHONK["bell"], segs=7, rings=2, mat_id=MAT_METAL, em=0.38)
    rigs["chonk"] = m.build()

    # 7. Pac-Inky: glossy jet-black side hair locks + dripping black-ink tendrils + ink puddle!
    m = _MeshAcc()
    for sx in (-1.0, 1.0):
        m.add_capsule((sx * 0.46, 0.32, 0.08), (sx * 0.58, -0.26, 0.02), 0.145, 0.095, _P_INKY["hair"], _P_INKY["hair"], sides=6)
        m.add_capsule((sx * 0.28, -0.32, -0.36), (sx * 0.36, -0.52, -0.66), 0.090, 0.048, _P_INKY["ink"], _P_INKY["ink"], sides=5)
    m.add_ellipsoid((0.0, -0.52, -0.42), (0.30, 0.05, 0.28), _P_INKY["ink"], segs=8, rings=2)
    rigs["inky"] = m.build()

    return rigs


def _build_hug_arms_mesh() -> _LocalMesh:
    """Stubby wrapping chibi hug arms (unit white, tinted per girl!)."""
    m = _MeshAcc()
    w = np.array([1.0, 1.0, 1.0], F32)
    for sx in (-1.0, 1.0):
        m.add_capsule((sx * 0.54, -0.14, 0.08), (sx * 0.35, -0.06, 0.40), 0.088, 0.078, w, _SKIN_SHARED, sides=5)
    return m.build()


_TREAT_MESHES = _build_treat_meshes()
_HEART_MESH = _build_heart_mesh()
_UNIT_FOOT_MESH = _build_unit_foot_mesh()
_GIRL_RIGS = _build_girl_rig_meshes()
_HUG_ARMS_MESH = _build_hug_arms_mesh()
_G_BADGE_SHADER = _ch._make_g_badge_shader()


# -----------------------------------------------------------------------------
# Analytic 3D Chomping Pac-Orb Primitive (Exact CSG Sphere \ Pac-Man Wedge!)
# -----------------------------------------------------------------------------
_MOUTH_INNER = hex_rgb("#c42b52")
_MOUTH_DEEP = hex_rgb("#681028")
_TONGUE_PINK = hex_rgb("#ff82aa")
_LIP_TINT = hex_rgb("#ffa2bc")


def draw_pac_orb_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center,
    radii,
    rot: np.ndarray,
    mouth_open: float,
    surface_fn,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
    spec: float = 0.28,
    spec_power: float = 28.0,
    rim_color=None,
    rim_strength: float = 0.26,
    mat_id: int = MAT_CHAR,
) -> bool:
    """Analytic ray-traced 3D plump Pac-Man orb with a crisp carved wedge-chomp mouth!"""
    cen = v3(center)
    rad = np.full(3, float(radii), F32) if np.ndim(radii) == 0 else v3(radii)
    rad = np.maximum(rad, F32(1e-4))
    rmax = float(np.max(rad))

    xc, yc, zc = cam.world_to_cam(cen)
    zcf = float(zc)
    if zcf + rmax <= cam.near:
        return False

    W, H = fb.W, fb.H
    z_safe = max(zcf - rmax, cam.near * 0.5)
    rp = rmax * float(cam.f) / z_safe + 1.5
    sx = float(cam.cx) + float(cam.f) * float(xc) / max(zcf, cam.near)
    sy = float(cam.cy) - float(cam.f) * float(yc) / max(zcf, cam.near)
    x0 = max(0, int(math.floor(sx - rp)))
    x1 = min(W - 1, int(math.ceil(sx + rp)))
    y0 = max(0, int(math.floor(sy - rp)))
    y1 = min(H - 1, int(math.ceil(sy + rp)))
    if x1 < x0 or y1 < y0:
        return False

    ux, uy, uz = cam.unnorm_rays()
    dx = ux[y0 : y1 + 1, x0 : x1 + 1]
    dy = uy[y0 : y1 + 1, x0 : x1 + 1]
    dz = uz[y0 : y1 + 1, x0 : x1 + 1]

    R = np.asarray(rot, F32)
    oc = cam.pos - cen
    ox = float(oc[0] * R[0, 0] + oc[1] * R[1, 0] + oc[2] * R[2, 0])
    oy = float(oc[0] * R[0, 1] + oc[1] * R[1, 1] + oc[2] * R[2, 1])
    oz = float(oc[0] * R[0, 2] + oc[1] * R[1, 2] + oc[2] * R[2, 2])
    rdx = dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0]
    rdy = dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1]
    rdz = dx * R[0, 2] + dy * R[1, 2] + dz * R[2, 2]

    irx, iry, irz = F32(1.0) / rad[0], F32(1.0) / rad[1], F32(1.0) / rad[2]
    sox, soy, soz = F32(ox) * irx, F32(oy) * iry, F32(oz) * irz
    sdx, sdy, sdz = rdx * irx, rdy * iry, rdz * irz

    a = sdx * sdx + sdy * sdy + sdz * sdz
    b = sox * sdx + soy * sdy + soz * sdz
    c = sox * sox + soy * soy + soz * soz - F32(1.0)
    disc = b * b - a * c
    hit = disc >= F32(0.0)
    if not hit.any():
        return False

    inv_a = F32(1.0) / np.maximum(a, F32(1e-7))
    sdisc = np.sqrt(np.maximum(disc, F32(0.0)))
    t_near = (-b - sdisc) * inv_a
    t_far = (-b + sdisc) * inv_a

    t_hit = t_near.copy()
    kind = np.where(hit & (t_near > F32(cam.near)), U8(1), U8(0))

    # Real 3D CSG Pac-Man wedge carving (evaluated ONLY on `in_wedge` subset pixels -> faster & crisper!)
    ha = float(max(0.0, min(0.46, mouth_open)))
    if ha > 0.045:
        y_h = F32(-0.18)
        ch = F32(math.cos(ha))
        sh = F32(math.sin(ha))

        lx_n = sox + t_near * sdx
        ly_n = soy + t_near * sdy
        lz_n = soz + t_near * sdz
        z_h_n = F32(-0.04) + F32(0.38) * (lx_n * lx_n)
        sup_n = (ly_n - y_h) * ch - (lz_n - z_h_n) * sh
        slo_n = -(ly_n - y_h) * ch - (lz_n - z_h_n) * sh
        in_wedge = (kind == U8(1)) & (sup_n < F32(0.0)) & (slo_n < F32(0.0))

        if in_wedge.any():
            wy, wx = np.nonzero(in_wedge)
            sdy_w = sdy[wy, wx]
            sdz_w = sdz[wy, wx]
            zh_w = z_h_n[wy, wx]
            tn_w = t_near[wy, wx]
            tf_w = t_far[wy, wx]

            sup_o = (soy - y_h) * ch - (soz - zh_w) * sh
            slo_o = -(soy - y_h) * ch - (soz - zh_w) * sh
            dup = sdy_w * ch - sdz_w * sh
            dlo = -sdy_w * ch - sdz_w * sh

            t_up = np.where(dup > F32(1e-5), -sup_o / np.where(dup > F32(1e-5), dup, F32(1.0)), F32(1e9))
            t_lo = np.where(dlo > F32(1e-5), -slo_o / np.where(dlo > F32(1e-5), dlo, F32(1.0)), F32(1e9))

            ly_u = soy + t_up * sdy_w
            lz_u = soz + t_up * sdz_w
            ok_up = (t_up > tn_w) & (t_up < tf_w) & (t_up > F32(cam.near)) & (-(ly_u - y_h) * ch - (lz_u - zh_w) * sh <= F32(0.015))

            ly_l = soy + t_lo * sdy_w
            lz_l = soz + t_lo * sdz_w
            ok_lo = (t_lo > tn_w) & (t_lo < tf_w) & (t_lo > F32(cam.near)) & ((ly_l - y_h) * ch - (lz_l - zh_w) * sh <= F32(0.015))

            t_u_eff = np.where(ok_up, t_up, F32(1e9))
            t_l_eff = np.where(ok_lo, t_lo, F32(1e9))
            pick_up = ok_up & (t_u_eff <= t_l_eff)
            pick_lo = ok_lo & (t_l_eff < t_u_eff)

            t_hit[wy, wx] = np.where(pick_up, t_up, np.where(pick_lo, t_lo, tn_w))
            kind[wy, wx] = np.where(pick_up, U8(2), np.where(pick_lo, U8(3), U8(0)))

    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = (kind > U8(0)) & (t_hit > F32(cam.near)) & (t_hit < z_sub)
    if not vis.any():
        return False

    vy, vx = np.nonzero(vis)
    tv = t_hit[vy, vx]
    kv = kind[vy, vx]

    lx = sox + tv * sdx[vy, vx]
    ly = soy + tv * sdy[vy, vx]
    lz = soz + tv * sdz[vy, vx]

    nlx = lx * irx
    nly = ly * iry
    nlz = lz * irz
    if ha > 0.045:
        ch_f = F32(math.cos(ha))
        sh_f = F32(math.sin(ha))
        is_up = kv == U8(2)
        is_lo = kv == U8(3)
        if is_up.any():
            nlx = np.where(is_up, F32(0.0), nlx)
            nly = np.where(is_up, -ch_f * iry, nly)
            nlz = np.where(is_up, sh_f * irz, nlz)
        if is_lo.any():
            nlx = np.where(is_lo, F32(0.0), nlx)
            nly = np.where(is_lo, ch_f * iry, nly)
            nlz = np.where(is_lo, sh_f * irz, nlz)

    inv_n = F32(1.0) / np.maximum(np.sqrt(nlx * nlx + nly * nly + nlz * nlz), F32(1e-6))
    nlx, nly, nlz = nlx * inv_n, nly * inv_n, nlz * inv_n
    nwx = nlx * R[0, 0] + nly * R[0, 1] + nlz * R[0, 2]
    nwy = nlx * R[1, 0] + nly * R[1, 1] + nlz * R[1, 2]
    nwz = nlx * R[2, 0] + nly * R[2, 1] + nlz * R[2, 2]
    nrm = np.stack((nwx, nwy, nwz), axis=-1)

    pts = np.stack(
        (cam.pos[0] + tv * dx[vy, vx], cam.pos[1] + tv * dy[vy, vx], cam.pos[2] + tv * dz[vy, vx]),
        axis=-1,
    )

    n_pix = len(tv)
    base_col = np.empty((n_pix, 3), F32)
    em_arr = np.zeros((n_pix, 3), F32)

    is_outer = kv == U8(1)
    if is_outer.any():
        o_col, o_em = surface_fn(lx[is_outer], ly[is_outer], lz[is_outer])
        base_col[is_outer] = o_col
        if o_em is not None:
            em_arr[is_outer] = o_em

    is_mouth = ~is_outer
    if is_mouth.any():
        mx = lx[is_mouth]
        mz = lz[is_mouth]
        mk = kv[is_mouth]
        depth_t = np.clip((mz - F32(0.02)) * F32(1.15), F32(0.0), F32(1.0))
        mc = _MOUTH_DEEP * (F32(1.0) - depth_t[:, None]) + _MOUTH_INNER * depth_t[:, None]
        is_lo_m = mk == U8(3)
        tongue = is_lo_m & (((mx / F32(0.46)) ** 2 + ((mz - F32(0.56)) / F32(0.34)) ** 2) < F32(1.0))
        if tongue.any():
            mc[tongue] = _TONGUE_PINK
        r_m = np.sqrt(mx * mx + ly[is_mouth] ** 2 + mz * mz)
        lip = r_m > F32(0.89)
        if lip.any():
            mc[lip] = mc[lip] * F32(0.50) + _LIP_TINT * F32(0.50)
        base_col[is_mouth] = mc
        em_arr[is_mouth] = mc * F32(0.24)

    lit = _shade_points_and_dir(
        pts, nrm, base_col, cam.pos,
        normalize3(light_dir), v3(light_col), v3(amb_sky), v3(amb_gnd),
        _parse_point_lights(point_lights),
        spec, spec_power, em_arr,
    )

    if rim_strength > 0.0:
        vd = normalize3(cam.pos - pts)
        ndv = np.clip(np.sum(nrm * vd, axis=-1, keepdims=True), F32(0.0), F32(1.0))
        inv_v = F32(1.0) - ndv
        rim = (inv_v * inv_v * np.sqrt(np.maximum(inv_v, F32(0.0)))) * F32(rim_strength) * is_outer[:, None].astype(F32)
        rc = v3(rim_color) if rim_color is not None else v3(amb_sky) * F32(1.9)
        lit = lit + rc * rim

    gy, gx = vy + y0, vx + x0
    fb.rgb[gy, gx] = lit
    fb.zbuf[gy, gx] = tv
    fb.matbuf[gy, gx] = U8(mat_id)
    return True


# -----------------------------------------------------------------------------
# Shared Chibi Pac-Face Painter (Big Expressive Anime Eyes + Blushes + Hair)
# -----------------------------------------------------------------------------
def _paint_pac_face(
    lx: np.ndarray,
    ly: np.ndarray,
    lz: np.ndarray,
    out: np.ndarray,
    em: np.ndarray,
    face_mask: np.ndarray,
    *,
    eye_hi: np.ndarray,
    eye_lo: np.ndarray,
    eye_dark: np.ndarray,
    blush_col: np.ndarray,
    white: np.ndarray,
    expr: str = "idle",
    smug_default: bool = False,
    eye_glow: float = 0.28,
    glasses_col: np.ndarray | None = None,
    mouth_closed_smile: bool = False,
) -> None:
    if not face_mask.any():
        return
    ex_k = (expr or "idle").lower()

    # Rosy cheek blushes sitting cutely beneath outer eyes
    blush_gain = F32(0.88) if ex_k in ("hug", "happy", "hype") else F32(0.64)
    b_l = ((lx + F32(0.46)) * F32(1.0 / 0.18)) ** 2 + ((ly - F32(0.06)) * F32(1.0 / 0.10)) ** 2
    b_r = ((lx - F32(0.46)) * F32(1.0 / 0.18)) ** 2 + ((ly - F32(0.06)) * F32(1.0 / 0.10)) ** 2
    bw = np.exp(-np.minimum(b_l, b_r) * F32(1.45)) * blush_gain * face_mask
    out[:] = out * (F32(1.0) - bw[:, None]) + blush_col * bw[:, None]
    if ex_k in ("hug", "happy"):
        em[:] += blush_col * (bw[:, None] * F32(0.24))

    is_smug = (ex_k == "smug") or (smug_default and ex_k == "idle")
    for sx in (-0.29, 0.29):
        ex = lx - F32(sx)
        ey = ly - F32(0.26)

        if ex_k == "blink":
            arc = face_mask & (np.abs(ex) < F32(0.17)) & (np.abs(ey - (F32(-0.02) + F32(1.8) * ex * ex)) < F32(0.044))
            out[arc] = eye_dark
            continue
        if ex_k in ("happy", "hug", "hype") or (ex_k == "wink" and sx > 0.0):
            arc = face_mask & (np.abs(ex) < F32(0.18)) & (np.abs(ey - (F32(0.055) - F32(2.4) * ex * ex)) < F32(0.050))
            out[arc] = eye_dark
            continue

        ew = F32(0.20)
        eh = F32(0.15) if is_smug else F32(0.18)
        lid_y = F32(0.058) if is_smug else F32(0.122)

        r2_e = (ex / ew) ** 2 + (ey / eh) ** 2
        in_eye = face_mask & (r2_e < F32(1.06)) & (ey < lid_y)
        if in_eye.any():
            out[in_eye] = white
            ir2 = (ex * F32(1.0 / 0.135)) ** 2 + ((ey + F32(0.01)) * F32(1.0 / 0.142)) ** 2
            iris = in_eye & (ir2 < F32(1.0))
            if iris.any():
                gt = np.clip((ey[iris] + F32(0.13)) * F32(1.0 / 0.24), F32(0.0), F32(1.0))[:, None]
                ic = eye_hi * (F32(1.0) - gt * F32(0.72)) + eye_lo * (gt * F32(0.72))
                pupil = iris & (((ex * F32(1.0 / 0.060)) ** 2 + ((ey + F32(0.005)) * F32(1.0 / 0.064)) ** 2) < F32(1.0))
                out[iris] = ic
                out[pupil] = eye_dark
                em[iris] = eye_hi * F32(eye_glow)

            sp_r = F32(0.058) if ex_k == "sparkle" else F32(0.050)
            spark = in_eye & (((ex + F32(0.052)) ** 2 + (ey - F32(0.025)) ** 2) < (sp_r * sp_r))
            out[spark] = white
            em[spark] = white * F32(0.50)
            if ex_k == "sparkle":
                sp2 = in_eye & (((ex - F32(0.050)) ** 2 + (ey + F32(0.055)) ** 2) < F32(0.034 * 0.034))
                out[sp2] = white
                em[sp2] = white * F32(0.45)

        lash = face_mask & (np.abs(ex) < F32(0.22)) & (ey >= lid_y - F32(0.028)) & (ey <= lid_y + F32(0.054))
        out[lash] = eye_dark

        if glasses_col is not None:
            gr = np.hypot(ex, ey + F32(0.015))
            ring = face_mask & (gr >= F32(0.195)) & (gr <= F32(0.242))
            out[ring] = glasses_col

    if glasses_col is not None:
        bridge = face_mask & (np.abs(lx) <= F32(0.095)) & (np.abs(ly - F32(0.27)) <= F32(0.025))
        out[bridge] = glasses_col

    if mouth_closed_smile:
        mx = lx
        my = ly + F32(0.12)
        if ex_k in ("hug", "happy", "hype"):
            sc = F32(0.050) * (mx * F32(1.0 / 0.16)) ** 2 - F32(0.025)
            ml = face_mask & (np.abs(mx) < F32(0.18)) & (np.abs(my - sc) < F32(0.036))
            out[ml] = eye_dark
        else:
            sc = F32(0.035) * (mx * F32(1.0 / 0.14)) ** 2 - F32(0.015)
            ml = face_mask & (np.abs(mx) < F32(0.15)) & (np.abs(my - sc) < F32(0.030))
            out[ml] = eye_dark


def _make_pac_orb_shader(girl: str, expr: str, mouth_open: float):
    """Per-girl Pac-orb surface shader using pre-resolved palettes (zero dict overhead!)."""
    g = girl.lower()
    closed_smile = mouth_open <= 0.055

    if g == "gemma":
        G = _ch.GEMMA
        body_col, body_sh, hair_hi = G["hair"], G["hair_sh"], G["hair_hi"]
        skin, skin_sh, blush = G["skin"], G["skin_sh"], G["blush"]
        eye_hi, eye_lo, eye_dark, white, navy = G["eye_hi"], G["eye_lo"], G["eye_dark"], G["white"], G["navy_mid"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            low = np.clip((-ly - F32(0.15)) * F32(1.2), F32(0.0), F32(0.55))
            out[:] = body_col * (F32(1.0) - low[:, None]) + body_sh * low[:, None]
            out[(ly < F32(-0.56)) & (ly > F32(-0.72))] = white
            out[ly <= F32(-0.72)] = navy
            bangs_y = F32(0.45) + F32(0.05) * np.cos(lx * F32(10.0)) + F32(0.04) * np.exp(-np.square(lx * F32(6.5)))
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.68)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                chin = np.clip((-ly[face_win] - F32(0.20)) * F32(1.2), F32(0.0), F32(0.35))
                out[face_win] = skin * (F32(1.0) - chin[:, None]) + skin_sh * chin[:, None]
            is_hair = (~face_win) & (ly > F32(-0.56))
            if is_hair.any():
                ring = np.exp(-np.square((ly[is_hair] - F32(0.56)) * F32(4.2))) * F32(0.58)
                out[is_hair] = out[is_hair] * (F32(1.0) - ring[:, None]) + hair_hi * ring[:, None]
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=True,
                mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    if g == "neon":
        N = _ch.NEON
        hair, hair_hi, hair_dark = N["hair"], N["hair_hi"], N["hair_dark"]
        cyan, pink, skin, blush = N["cyan"], N["pink"], N["skin"], N["blush"]
        eye_hi, eye_lo, eye_dark, white = N["eye_hi"], N["eye_lo"], N["eye_dark"], N["white"]

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            low = np.clip((-ly - F32(0.10)) * F32(1.2), F32(0.0), F32(0.60))
            out[:] = hair * (F32(1.0) - low[:, None]) + hair_dark * low[:, None]
            c_band = (lx < F32(-0.48)) & (ly < F32(0.45)) & (ly > F32(-0.55))
            p_band = (lx > F32(0.48)) & (ly < F32(0.45)) & (ly > F32(-0.55))
            out[c_band] = cyan
            em[c_band] = cyan * F32(0.44)
            out[p_band] = pink
            em[p_band] = pink * F32(0.44)
            bangs_y = F32(0.46) + F32(0.07) * np.cos((np.abs(lx) - F32(0.28)) * F32(5.5))
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.65)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = skin
                em[face_win] = F32(0.0)
            is_top = (~face_win) & (~c_band) & (~p_band)
            if is_top.any():
                ring = np.exp(-np.square((ly[is_top] - F32(0.55)) * F32(4.4))) * F32(0.55)
                out[is_top] = out[is_top] * (F32(1.0) - ring[:, None]) + hair_hi * ring[:, None]
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=eye_hi, eye_lo=eye_lo, eye_dark=eye_dark,
                blush_col=blush, white=white, expr=expr, smug_default=False,
                eye_glow=0.40, mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    if g == "mini":
        P = _P_MINI

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            is_left = lx < F32(0.0)
            out[is_left] = P["hair_l"]
            out[~is_left] = P["hair_r"]
            out[is_left & (np.abs(ly - F32(0.55)) < F32(0.14))] = P["hair_l_hi"]
            out[(~is_left) & (ly < F32(-0.35))] = P["hair_r_sh"]
            stripe = (np.abs(ly + F32(0.58)) < F32(0.09)) | ((lz < F32(0.25)) & (np.abs(lx) < F32(0.075)))
            out[stripe] = P["teal"]
            em[stripe] = P["teal"] * F32(0.45)
            bangs_y = F32(0.45) + F32(0.05) * np.cos(lx * F32(8.5))
            face_win = (lz > F32(0.30)) & (np.abs(lx) < F32(0.64)) & (ly < bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = P["skin"]
                em[face_win] = F32(0.0)
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=P["eye_hi"], eye_lo=P["eye_lo"], eye_dark=P["eye_dark"],
                blush_col=P["blush"], white=P["white"], expr=expr, smug_default=False,
                eye_glow=0.34, mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    if g == "dipsy":
        P = _P_DIPSY

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            out[:] = P["blue"]
            wave_y = F32(-0.46) + F32(0.07) * np.sin(np.arctan2(lx, lz) * F32(7.0))
            out[ly < wave_y] = P["flower_w"]
            gold_trim = np.abs(ly - wave_y - F32(0.08)) < F32(0.055)
            out[gold_trim] = P["gold"]
            em[gold_trim] = P["gold"] * F32(0.25)
            bangs_y = F32(0.46) + F32(0.045) * np.cos(lx * F32(11.0))
            is_crown = (ly > bangs_y) | ((lz < F32(0.18)) & (ly > F32(0.05)))
            out[is_crown] = P["hair"]
            out[is_crown & (np.abs(ly - F32(0.62)) < F32(0.13))] = P["hair_hi"]
            em[is_crown] = F32(0.0)
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.52))
            if face_win.any():
                out[face_win] = P["skin"]
                em[face_win] = F32(0.0)
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=P["eye_hi"], eye_lo=P["eye_lo"], eye_dark=P["eye_dark"],
                blush_col=P["blush"], white=P["white"], expr=expr, smug_default=False,
                eye_glow=0.20, glasses_col=P["glasses"], mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    if g == "kimi":
        P = _P_KIMI

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            low = np.clip((-ly - F32(0.05)), F32(0.0), F32(0.45))
            out[:] = P["hair"] * (F32(1.0) - low[:, None]) + P["hair_sh"] * low[:, None]
            band = ly < F32(-0.46)
            stripe = band & (np.sin((lx + lz) * F32(14.0)) > F32(0.35))
            out[band] = P["black"]
            out[stripe] = P["pearl"]
            ring = (~band) & (np.abs(ly - F32(0.58)) < F32(0.16))
            out[ring] = P["hair_hi"]
            em[ring] = P["hair_hi"] * F32(0.16)
            bangs_y = F32(0.45) + F32(0.055) * np.cos(lx * F32(9.0))
            face_win = (lz > F32(0.30)) & (np.abs(lx) < F32(0.65)) & (ly < bangs_y) & (ly > F32(-0.50))
            if face_win.any():
                out[face_win] = P["skin"]
                em[face_win] = F32(0.0)
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=P["eye_hi"], eye_lo=P["eye_lo"], eye_dark=P["eye_dark"],
                blush_col=P["blush"], white=P["white"], expr=expr, smug_default=False,
                eye_glow=0.24, mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    if g == "chonk":
        P = _P_CHONK

        def fn(lx, ly, lz):
            n = len(lx)
            out = np.empty((n, 3), F32)
            em = np.zeros((n, 3), F32)
            ang = np.arctan2(lx, lz)
            pat = (np.floor(ang * F32(5.0)).astype(I32) * 3 + np.floor(ly * F32(7.0)).astype(I32) * 5) % 3
            out[:] = np.where((pat == 0)[:, None], P["mosaic_a"], np.where((pat == 1)[:, None], P["mosaic_b"], P["mosaic_c"]))
            bangs_y = F32(0.44) + F32(0.07) * np.sin(lx * F32(13.0))
            is_top = ly > bangs_y
            out[is_top] = P["hair"]
            out[is_top & (ly > F32(0.62))] = P["hair_hi"]
            out[(ly < F32(-0.56)) & (ly > F32(-0.74))] = P["collar"]
            face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.54))
            if face_win.any():
                out[face_win] = P["skin"]
            _paint_pac_face(
                lx, ly, lz, out, em, face_win,
                eye_hi=P["eye_hi"], eye_lo=P["eye_lo"], eye_dark=P["eye_dark"],
                blush_col=P["blush"], white=P["white"], expr=expr, smug_default=False,
                eye_glow=0.32, mouth_closed_smile=closed_smile,
            )
            return out, em
        return fn

    P = _P_INKY

    def fn_inky(lx, ly, lz):
        n = len(lx)
        out = np.empty((n, 3), F32)
        em = np.zeros((n, 3), F32)
        out[:] = P["body"]
        drip_y = F32(-0.36) + F32(0.11) * np.sin(np.arctan2(lx, lz) * F32(7.0) + F32(0.8))
        out[ly < drip_y] = P["ink"]
        v_stripe = np.abs(ly - drip_y - F32(0.06)) < F32(0.05)
        out[v_stripe] = P["violet"]
        em[v_stripe] = P["violet"] * F32(0.38)
        bangs_y = F32(0.46) + F32(0.04) * np.cos(lx * F32(12.0))
        is_hair = (ly > bangs_y) | ((lz < F32(0.20)) & (ly > F32(-0.20)))
        out[is_hair] = P["hair"]
        out[is_hair & (np.abs(ly - F32(0.58)) < F32(0.13))] = P["hair_hi"]
        em[is_hair] = F32(0.0)
        face_win = (lz > F32(0.28)) & (np.abs(lx) < F32(0.66)) & (ly <= bangs_y) & (ly > F32(-0.50))
        if face_win.any():
            out[face_win] = P["skin"]
            em[face_win] = F32(0.0)
        _paint_pac_face(
            lx, ly, lz, out, em, face_win,
            eye_hi=P["eye_hi"], eye_lo=P["eye_lo"], eye_dark=P["eye_dark"],
            blush_col=P["blush"], white=P["white"], expr=expr, smug_default=False,
            eye_glow=0.40, mouth_closed_smile=closed_smile,
        )
        return out, em

    return fn_inky


# -----------------------------------------------------------------------------
# Master Pac-Girl 3D Builder (Analytic CSG Orb + Fast Batched Hair/Accessories!)
# -----------------------------------------------------------------------------
def draw_pac_girl_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    name: str,
    pos,
    yaw: float = 0.0,
    scale: float = 1.0,
    mouth_open: float = 0.24,
    expr: str = "idle",
    squash: float = 0.0,
    hop_y: float = 0.0,
    hug_amt: float = 0.0,
    sway: float = 0.0,
    t: float = 0.0,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
    mesh_batch: MeshBatch | None = None,
) -> bool:
    """Render a Pac-Man-ified 3D chibi girl onto `fb` (pushing hair/accessories into `mesh_batch`)."""
    g = name.lower()
    sc = float(scale)
    base_r = 0.56 * sc
    sq = float(max(-0.22, min(0.25, squash)))
    rx = base_r * (1.06 + 0.55 * sq)
    ry = base_r * (0.96 - 0.65 * sq)
    rz = base_r * (1.04 + 0.35 * sq)

    p_ground = v3(pos)
    orb_c = np.array([p_ground[0], p_ground[1] + ry + 0.06 * sc + hop_y * sc, p_ground[2]], F32)
    roll = 0.09 * math.sin(t * 7.5 + sway) * (1.0 - 0.7 * hug_amt)
    pitch = -0.05 * mouth_open + 0.06 * hug_amt
    R = rot_ypr(yaw, pitch, roll)

    # 1) Main plump glossy analytic CSG chomping Pac-orb! (Early frustum cull!)
    rim_col = _GIRL_RIM_COLS.get(g, _GIRL_RIM_COLS["gemma"])
    shader = _make_pac_orb_shader(g, expr, mouth_open)
    drawn = draw_pac_orb_3d(
        fb, cam, orb_c, (rx, ry, rz), R, mouth_open, shader,
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights, spec=0.30, spec_power=28.0,
        rim_color=rim_col, rim_strength=0.26,
    )
    if not drawn:
        return False

    own_batch = mesh_batch is None
    batch = MeshBatch() if own_batch else mesh_batch

    # 2) Signature 3D hair & accessories rig pushed straight into MeshBatch!
    rig = _GIRL_RIGS.get(g, _GIRL_RIGS["inky"])
    # Subtle joyful hair-bob sway on rig rotation
    R_rig = R @ rot_ypr(0.05 * math.sin(t * 5.2 + sway), 0.0, 0.0)
    batch.add_mesh(rig, orb_c, scale=sc, rot=R_rig)

    # 3) Tiny cute bouncing chibi feet underneath orb
    foot_col = _GIRL_FOOT_COLS.get(g, _ch.GEMMA["navy_mid"])
    step = math.sin(t * 11.5 + sway) * 0.10 * (1.0 - hug_amt)
    for sx in (-0.23, 0.23):
        f_off = step if sx < 0 else -step
        fc = _xform_fast(orb_c, R, sc, sx, -0.50 + max(0.0, f_off * 0.45), 0.08 + f_off)
        batch.add_mesh(_UNIT_FOOT_MESH, fc, scale=sc, rot=R, color_mul=foot_col)

    # 4) Adorable stubby chibi hugging arms when hugging!
    if hug_amt > 0.05:
        a_col = _GIRL_ARM_COLS.get(g, _GIRL_ARM_COLS["gemma"])
        batch.add_mesh(_HUG_ARMS_MESH, orb_c, scale=sc * (0.75 + 0.25 * min(1.0, hug_amt)), rot=R, color_mul=a_col)

    # 5) Pac-Gemma's signature crisp 4-color `G` pin (1 tiny analytic ellipsoid when front-facing!)
    if g == "gemma":
        pin_c = _xform_fast(orb_c, R, sc, -0.28, 0.54, 0.37)
        R_pin = R @ rot_ypr(-0.36, -0.18, 0.0)
        draw_ellipsoid_3d(
            fb, cam, pin_c, (0.145 * sc, 0.145 * sc, 0.048 * sc), _ch.GEMMA["white"], rot=R_pin,
            surface_fn=_G_BADGE_SHADER,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=(), spec=0.30,
        )

    if own_batch:
        batch.flush(
            fb, cam,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights,
        )
    return True


# -----------------------------------------------------------------------------
# Fast Batched Bakery Treats & 3D Floating Hearts (with standalone fallback!)
# -----------------------------------------------------------------------------
def collect_treat_mesh(
    batch: MeshBatch,
    kind: str,
    pos,
    scale: float = 1.0,
    t: float = 0.0,
    bite_frac: float = 0.0,
    flame_pts: list | None = None,
    flame_rads: list | None = None,
) -> None:
    """Push a sculpted 3D bakery treat into `batch` + record lit candle flames for splatting."""
    sc = float(scale) * max(0.35, 1.0 - 0.55 * float(bite_frac))
    p = v3(pos)
    bob = 0.03 * math.sin(t * 3.8 + float(p[0]) * 0.7) * sc
    mesh = _TREAT_MESHES.get(kind, _TREAT_MESHES["macaron_pink"])

    if kind in ("donut_pink", "donut_choco"):
        R_d = rot_ypr(t * 0.9, 0.42, 0.14)
        batch.add_mesh(mesh, p + v3(0.0, 0.44 * sc + bob, 0.0), scale=sc, rot=R_d)
    elif kind == "matcha_roll":
        R_m = rot_ypr(0.35 + 0.2 * math.sin(t * 0.6), 0.0, 0.0)
        batch.add_mesh(mesh, p + v3(0.0, bob, 0.0), scale=sc, rot=R_m)
    elif kind == "shortcake":
        R_s = rot_ypr(t * 0.35, 0.0, 0.0)
        batch.add_mesh(mesh, p + v3(0.0, bob, 0.0), scale=sc, rot=R_s)
        if flame_pts is not None:
            flame_pts.append((float(p[0]), float(p[1]) + 0.96 * sc + bob, float(p[2])))
            flame_rads.append(0.11 * sc * (0.92 + 0.16 * math.sin(t * 17.0)))
    elif kind == "giant_cake":
        R_g = rot_ypr(t * 0.40, 0.0, 0.0)
        batch.add_mesh(mesh, p, scale=sc, rot=R_g)
        if flame_pts is not None:
            for k in range(3):
                ang = k * (math.tau / 3.0) + 0.3 + t * 0.40
                cx = math.cos(ang) * 0.15 * sc
                cz = math.sin(ang) * 0.15 * sc
                flame_pts.append((float(p[0]) + cx, float(p[1]) + 1.58 * sc, float(p[2]) + cz))
                flame_rads.append(0.12 * sc * (0.90 + 0.18 * math.sin(t * 16.0 + k * 2.1)))
    else:
        batch.add_mesh(mesh, p + v3(0.0, bob, 0.0), scale=sc, rot=None)


def draw_treat_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    kind: str,
    pos,
    scale: float = 1.0,
    t: float = 0.0,
    bite_frac: float = 0.0,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.34, 0.36, 0.46),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
) -> None:
    """Standalone wrapper for drawing one 3D bakery treat."""
    batch = MeshBatch()
    fl_p: list = []
    fl_r: list = []
    collect_treat_mesh(batch, kind, pos, scale=scale, t=t, bite_frac=bite_frac, flame_pts=fl_p, flame_rads=fl_r)
    batch.flush(
        fb, cam,
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights,
    )
    if fl_p:
        fp = np.asarray(fl_p, F32)
        fr = np.asarray(fl_r, F32)
        sx, sy, sd, ok = cam.project(fp)
        if ok.any():
            oi = np.flatnonzero(ok)
            fb.get_stamper().soft_splat(
                fb, sx[oi], sy[oi], sd[oi] - F32(0.04),
                np.clip(cam.pixel_radius(fr[oi] * F32(1.4), sd[oi]), F32(0.8), F32(2.6)),
                _CANDLE_FLAME * F32(1.45), additive=True, mat_id=MAT_FLAME,
            )


def collect_heart_mesh(
    batch: MeshBatch,
    center,
    scale: float = 0.35,
    yaw: float = 0.0,
    color=None,
    emissive: float = 0.78,
) -> None:
    """Push a plump glowing sculpted 3D floating heart into `batch`."""
    c = v3(center)
    col = _BERRY_PINK if color is None else v3(color)
    R = rot_ypr(yaw, 0.0, 0.0)
    em_arr = np.broadcast_to((col * F32(emissive)).reshape(1, 3), (len(_HEART_MESH.tris), 3))
    batch.add_mesh(_HEART_MESH, c, scale=float(scale), rot=R, color_mul=col, em_override=em_arr)


def draw_heart_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center,
    scale: float = 0.35,
    yaw: float = 0.0,
    color=None,
    emissive: float = 0.78,
    light_dir=(0.38, 0.80, 0.46),
    light_col=(1.0, 0.96, 0.92),
    amb_sky=(0.36, 0.34, 0.44),
    amb_gnd=(0.18, 0.14, 0.20),
    point_lights=(),
) -> None:
    """Standalone wrapper for drawing one 3D floating heart."""
    batch = MeshBatch()
    collect_heart_mesh(batch, center, scale=scale, yaw=yaw, color=color, emissive=emissive)
    batch.flush(
        fb, cam,
        light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
        point_lights=point_lights, spec_strength=0.45,
    )
