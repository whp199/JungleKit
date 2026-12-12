# SPDX-License-Identifier: AGPL-3.0-or-later
"""Landed Space Ark, batched static campsite meshes & activity props for Moonlit Campfire.

Keeps `campfire.py` clean and modular while providing:
  - `SplatCollector`: batches additive glowing splats across the entire frame into
    at most 3 vectorized `soft_splat` calls (grouped by material ID) with radius-tier
    quantization, eliminating 20+ redundant per-frame `soft_splat` passes.
  - `StaticCampProps`: bakes all static 3D wooden/stone/metal campsite props per
    variant (pine/palm trunks, sculpted campfire ring boulders with warm inner ember
    bounce, crossed charred campfire logs with pulsing ember tips, sitting logs + cut
    endcaps, firewood stack, boombox stump + chassis, craft workbench, tea stump/tray,
    and beach surfboard + tiki torches) into ONE single world-space triangle mesh
    rasterized in 1 fast `rasterize_triangles` call (~0.5 ms instead of ~12 ms!).
  - `LandedArk`: pre-transformed monumental StasisKit Space Ark resting on 4 extended
    hydraulic landing struts along the far moonlit shore/plateau, with pulsing
    emerald-gold Hydroponics Dome, warm stasis-bay windows, portholes, and beacons.
  - `CraftStation`, `TeaCorner`, `draw_teacup_in_hand`, `draw_sparkler_in_hand`,
    and `draw_swim_ripples`: vectorized dynamic campsite activity props!
"""

from __future__ import annotations

import math
import numpy as np

from .ark_mesh import ark_rotation_matrix, build_ark_mesh, transform_points
from ._gfx3d import (
    F32,
    I32,
    U8,
    MAT_CHAR,
    MAT_FLAME,
    MAT_GLOW,
    MAT_METAL,
    MAT_TERRAIN,
    MAT_WATER,
    MAT_WOOD,
    Camera3D,
    FrameBuffer3D,
    draw_ellipsoid_3d,
    draw_line_3d,
    rasterize_triangles,
    v3,
)

# Precomputed constants to avoid per-frame array allocations
_COL_DOME_AURA = np.array([0.24, 0.90, 0.58], F32)
_COL_PAD_AURA = np.array([0.96, 0.68, 0.28], F32)
_COL_LAMP = np.array([1.00, 0.84, 0.40], F32)
_COL_LAMP_GLOW = np.array([1.00, 0.72, 0.24], F32)
_COL_PROJ_A = np.array([0.32, 0.98, 0.86], F32)
_COL_PROJ_B = np.array([1.00, 0.64, 0.76], F32)
_COL_CORD = np.array([0.14, 0.14, 0.16], F32)
_COL_SPARK_A = np.array([0.45, 1.00, 0.90], F32)
_COL_SPARK_B = np.array([1.00, 0.92, 0.42], F32)
_COL_POT = np.array([0.48, 0.92, 0.86], F32)
_COL_POT_LID = np.array([0.98, 0.88, 0.56], F32)
_COL_STEAM = np.array([0.96, 0.98, 1.00], F32)
_COL_WARMER = np.array([1.00, 0.72, 0.30], F32)
_COL_CUP_EM = np.array([0.36, 0.32, 0.24], F32)
_COL_SPARKLER_STICK = np.array([0.55, 0.48, 0.42], F32)
_COL_SPARKLER_HALO = np.array([1.00, 0.70, 0.22], F32)
_COL_SPARKLER_CORE = np.array([1.00, 0.98, 0.86], F32)
_COL_SPARKLER_RAY = np.array([1.00, 0.88, 0.40], F32)
_COL_SWIM_AQUA = np.array([0.42, 0.84, 1.00], F32)
_COL_SWIM_DROP = np.array([0.74, 0.94, 1.00], F32)

# Precomputed unit trig rings for ripples, sparks, and steam
_RIPPLE_SEG = 16
_RIPPLE_ANG = np.linspace(0.0, 2.0 * math.pi, _RIPPLE_SEG + 1, dtype=F32)
_RIPPLE_CA = np.cos(_RIPPLE_ANG)
_RIPPLE_SA = np.sin(_RIPPLE_ANG)
_SPARKLER_IDX = np.arange(9, dtype=F32)
_CRAFT_SP_IDX = np.arange(9, dtype=F32)
_CRAFT_SP_COL = np.where((np.arange(9) % 2 == 0)[:, None], _COL_SPARK_A, _COL_SPARK_B).astype(F32)
_SWIM_DR_IDX = np.arange(8, dtype=F32)
_SWIM_DR_SIDE = np.where((np.arange(8) % 2 == 0), F32(-1.0), F32(1.0))

# Radius quantization ladder for large Gaussian soft_splats (>1.2px) to collapse stencil tier loops
_R_QUANT_CUTS = np.array([1.7, 2.4, 3.4, 4.8, 6.8, 9.8], F32)
_R_QUANT_VALS = np.array([1.45, 2.05, 2.85, 4.05, 5.75, 8.20, 12.0], F32)


def _rot_y(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], F32)


# -----------------------------------------------------------------------------
# Batched Additive Splat Collector (collapses ~25 soft_splat calls into 2-3!)
# -----------------------------------------------------------------------------
class SplatCollector:
    """Collects world-space additive glow splats and flushes them in 1-3 vectorized calls."""

    __slots__ = ("_buckets",)

    def __init__(self):
        # keyed by mat_id (MAT_GLOW, MAT_FLAME, or None) -> list of tuples
        self._buckets: dict[int | None, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
            MAT_GLOW: [],
            MAT_FLAME: [],
            None: [],
        }

    def clear(self) -> None:
        for b in self._buckets.values():
            b.clear()

    def add(
        self,
        pts: np.ndarray,
        world_r: np.ndarray | float,
        cols: np.ndarray,
        *,
        min_px: float = 0.55,
        max_px: float = 16.0,
        z_bias: float = 0.05,
        mat_id: int | None = MAT_GLOW,
    ) -> None:
        p = np.asarray(pts, F32)
        if p.ndim == 1:
            p = p.reshape(1, 3)
        n = len(p)
        if n == 0:
            return
        if np.ndim(world_r) == 0:
            r = np.full(n, float(world_r), F32)
        else:
            r = np.asarray(world_r, F32).ravel()
        c = np.asarray(cols, F32)
        if c.ndim == 1:
            c = np.broadcast_to(c.reshape(1, 3), (n, 3))
        lo = np.full(n, float(min_px), F32)
        hi = np.full(n, float(max_px), F32)
        zb = np.full(n, float(z_bias), F32)
        self._buckets[mat_id].append((p, r, c, lo, hi, zb))

    def flush(self, fb: FrameBuffer3D, cam: Camera3D) -> None:
        st = fb.get_stamper()
        W, H = fb.W, fb.H
        for mat_id, items in self._buckets.items():
            if not items:
                continue
            if len(items) == 1:
                pts, wr, cols, lo, hi, zb = items[0]
            else:
                pts = np.concatenate([it[0] for it in items], axis=0)
                wr = np.concatenate([it[1] for it in items], axis=0)
                cols = np.concatenate([it[2] for it in items], axis=0)
                lo = np.concatenate([it[3] for it in items], axis=0)
                hi = np.concatenate([it[4] for it in items], axis=0)
                zb = np.concatenate([it[5] for it in items], axis=0)
            sx, sy, dep, ok = cam.project(pts)
            if not ok.any():
                items.clear()
                continue
            vi = np.flatnonzero(ok)
            sx_v, sy_v, dep_v = sx[vi], sy[vi], dep[vi]
            rpx = np.clip(cam.pixel_radius(wr[vi], dep_v), lo[vi], hi[vi])
            # Early screen-bounds cull before tiering
            margin = rpx * F32(2.0)
            in_scr = (sx_v + margin >= F32(0.0)) & (sx_v - margin < F32(W)) & (sy_v + margin >= F32(0.0)) & (sy_v - margin < F32(H))
            if in_scr.any():
                if not in_scr.all():
                    si = np.flatnonzero(in_scr)
                    vi = vi[si]
                    sx_v, sy_v, dep_v, rpx = sx_v[si], sy_v[si], dep_v[si], rpx[si]
                # Quantize large radii (>1.2px) to collapse Gaussian stencil tiers in soft_splat
                large = rpx > F32(1.2)
                if large.any():
                    q_idx = np.searchsorted(_R_QUANT_CUTS, rpx[large])
                    rpx = rpx.copy()
                    rpx[large] = _R_QUANT_VALS[q_idx]
                st.soft_splat(
                    fb,
                    sx_v,
                    sy_v,
                    dep_v - zb[vi],
                    rpx,
                    cols[vi],
                    additive=True,
                    mat_id=mat_id,
                    depth_test=True,
                )
            items.clear()


# -----------------------------------------------------------------------------
# Procedural Static 3D Mesh Builders (run once at init -> single batched draw!)
# -----------------------------------------------------------------------------
def _box_mesh(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    yaw: float,
    face_colors: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hx, hy, hz = half_extents
    vl = np.array(
        [
            [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        ],
        F32,
    )
    R = _rot_y(yaw)
    verts = (vl @ R.T) + v3(center)
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [5, 4, 7], [5, 7, 6],
            [4, 0, 3], [4, 3, 7],
            [1, 5, 6], [1, 6, 2],
            [3, 2, 6], [3, 6, 7],
            [4, 5, 1], [4, 1, 0],
        ],
        I32,
    )
    n_local = np.array(
        [
            [0, 0, 1], [0, 0, -1], [-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0],
        ],
        F32,
    )
    nrms = np.repeat((n_local @ R.T).astype(F32), 2, axis=0)
    cols = np.repeat(np.asarray(face_colors, F32), 2, axis=0)
    return verts, tris, cols, nrms


def _tapered_prism_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    col0: np.ndarray,
    col1: np.ndarray | None = None,
    sides: int = 6,
    cap0_col: np.ndarray | None = None,
    cap1_col: np.ndarray | None = None,
    em0: np.ndarray | None = None,
    em1: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp N-sided tapered cylinder/trunk/log mesh with outward normals & optional endcaps."""
    c0 = v3(col0)
    c1 = c0 if col1 is None else v3(col1)
    c_mid = (c0 + c1) * F32(0.5)
    e0 = np.zeros(3, F32) if em0 is None else v3(em0)
    e1 = e0 if em1 is None else v3(em1)
    e_mid = (e0 + e1) * F32(0.5)

    d = p1 - p0
    ln = float(np.linalg.norm(d))
    if ln < 1e-4:
        d = v3(0.0, 1.0, 0.0)
    else:
        d = d / F32(ln)
    ref = v3(1.0, 0.0, 0.0) if abs(float(d[0])) < 0.8 else v3(0.0, 0.0, 1.0)
    u = np.cross(d, ref)
    u = u / F32(max(float(np.linalg.norm(u)), 1e-5))
    w = np.cross(d, u)

    angs = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False, dtype=F32)
    ca = np.cos(angs)
    sa = np.sin(angs)
    ring_dir = ca[:, None] * u[None, :] + sa[:, None] * w[None, :]

    v_bot = p0[None, :] + ring_dir * F32(r0)
    v_top = p1[None, :] + ring_dir * F32(r1)
    verts_l = [v_bot, v_top]
    tris = []
    cols = []
    nrms = []
    ems = []

    for j in range(sides):
        jn = (j + 1) % sides
        # Winding: outward normal along (ring_dir[j] + ring_dir[jn])
        n = ring_dir[j] + ring_dir[jn]
        nl = max(float(np.linalg.norm(n)), 1e-5)
        n = n / F32(nl)
        # Check cross product orientation once against n
        va, vb, vc = v_bot[j], v_bot[jn], v_top[jn]
        cr = np.cross(vb - va, vc - va)
        if float(np.dot(cr, n)) >= 0.0:
            tris.append((j, jn, sides + jn))
            tris.append((j, sides + jn, sides + j))
        else:
            tris.append((j, sides + jn, jn))
            tris.append((j, sides + j, sides + jn))
        cols.append(c0 * F32(0.62) + c1 * F32(0.38))
        cols.append(c0 * F32(0.35) + c1 * F32(0.65))
        nrms.append(n)
        nrms.append(n)
        ems.append(e0 * F32(0.65) + e1 * F32(0.35))
        ems.append(e0 * F32(0.30) + e1 * F32(0.70))

    cur_v = 2 * sides
    if cap0_col is not None:
        verts_l.append(p0.reshape(1, 3))
        c_cap = v3(cap0_col)
        n_cap = -d
        for j in range(sides):
            jn = (j + 1) % sides
            cr = np.cross(v_bot[jn] - p0, v_bot[j] - p0)
            if float(np.dot(cr, n_cap)) >= 0.0:
                tris.append((cur_v, jn, j))
            else:
                tris.append((cur_v, j, jn))
            cols.append(c_cap)
            nrms.append(n_cap)
            ems.append(e0)
        cur_v += 1

    if cap1_col is not None:
        verts_l.append(p1.reshape(1, 3))
        c_cap = v3(cap1_col)
        n_cap = d
        for j in range(sides):
            jn = (j + 1) % sides
            cr = np.cross(v_top[j] - p1, v_top[jn] - p1)
            if float(np.dot(cr, n_cap)) >= 0.0:
                tris.append((cur_v, sides + j, sides + jn))
            else:
                tris.append((cur_v, sides + jn, sides + j))
            cols.append(c_cap)
            nrms.append(n_cap)
            ems.append(e1)

    return (
        np.concatenate(verts_l, axis=0).astype(F32),
        np.asarray(tris, I32),
        np.asarray(cols, F32),
        np.asarray(nrms, F32),
        np.asarray(ems, F32),
    )


def _faceted_ellipsoid_mesh(
    center: np.ndarray,
    radii: tuple[float, float, float],
    rot: np.ndarray,
    col: np.ndarray,
    *,
    segs: int = 7,
    em_inner_hearth: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Low-poly sculpted 3D boulder/ellipsoid (3*segs tris) with outward normals & optional hearth glow."""
    rx, ry, rz = float(radii[0]), float(radii[1]), float(radii[2])
    angs = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False, dtype=F32)
    ca, sa = np.cos(angs), np.sin(angs)
    # 2 latitude rings (equator-low & shoulder-high) + top & bottom poles -> plump river stone!
    lat_lo, r_lo = -0.35, 0.94
    lat_hi, r_hi = 0.42, 0.86
    v_lo = np.stack([ca * F32(r_lo * rx), np.full(segs, F32(lat_lo * ry), F32), sa * F32(r_lo * rz)], axis=1)
    v_hi = np.stack([ca * F32(r_hi * rx), np.full(segs, F32(lat_hi * ry), F32), sa * F32(r_hi * rz)], axis=1)
    v_top = np.array([[0.0, ry, 0.0]], F32)
    v_bot = np.array([[0.0, -ry * 0.72, 0.0]], F32)
    vl = np.concatenate([v_lo, v_hi, v_top, v_bot], axis=0)
    verts = (vl @ rot.T) + center[None, :]
    idx_top = 2 * segs
    idx_bot = 2 * segs + 1

    tris = []
    for j in range(segs):
        jn = (j + 1) % segs
        tris.append((j, jn, segs + jn))
        tris.append((j, segs + jn, segs + j))
        tris.append((segs + j, segs + jn, idx_top))
        tris.append((idx_bot, jn, j))
    tris_a = np.asarray(tris, I32)
    # Enforce outward winding from center
    v0 = verts[tris_a[:, 0]]
    v1 = verts[tris_a[:, 1]]
    v2 = verts[tris_a[:, 2]]
    tc = (v0 + v1 + v2) * F32(1.0 / 3.0)
    cr = np.cross(v1 - v0, v2 - v0)
    flip = np.sum(cr * (tc - center[None, :]), axis=-1) < F32(0.0)
    if flip.any():
        tris_a[flip, 1], tris_a[flip, 2] = tris_a[flip, 2].copy(), tris_a[flip, 1].copy()
        cr[flip] = -cr[flip]
    nl = np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), F32(1e-6))
    nrms = (cr / nl).astype(F32)

    nt = len(tris_a)
    cols = np.broadcast_to(v3(col).reshape(1, 3), (nt, 3)).copy()
    # Slight natural top/bottom shading variation on river boulders
    cols *= np.clip(F32(0.86) + F32(0.24) * nrms[:, 1:2], F32(0.72), F32(1.12))
    ems = np.zeros((nt, 3), F32)
    if em_inner_hearth:
        # Warm glowing orange bounce on fire-facing faces + subtle rim catch so stones never look flat black!
        to_fire = np.array([0.0, 0.35, 0.0], F32)[None, :] - tc
        tfl = np.maximum(np.linalg.norm(to_fire, axis=-1, keepdims=True), F32(1e-4))
        ndf = np.maximum(np.sum(nrms * (to_fire / tfl), axis=-1, keepdims=True), F32(0.0))
        # Subtle warm ground-bounce on outer sides + rich amber glow on inner hearth faces
        ems = (
            np.array([0.96, 0.42, 0.10], F32)[None, :] * (ndf * F32(0.62) + F32(0.08))
            + np.array([0.14, 0.20, 0.34], F32)[None, :] * np.maximum(nrms[:, 1:2], F32(0.0)) * F32(0.22)
        ).astype(F32)
    return verts.astype(F32), tris_a, cols.astype(F32), nrms, ems


class StaticCampProps:
    """All static 3D wooden/stone/metal campsite props baked into ONE fast batched mesh."""

    def __init__(
        self,
        trunks: list[tuple[np.ndarray, np.ndarray, float, float]],
        is_beach: bool,
        stones: list[tuple[np.ndarray, tuple[float, float, float], np.ndarray, np.ndarray]],
        fire_logs: list[tuple[np.ndarray, np.ndarray, float, float]],
        boom_stump_pos: np.ndarray,
        boom_center: np.ndarray,
        boom_yaw: float,
        craft_center: tuple[float, float, float],
        craft_yaw: float,
        tea_center: tuple[float, float, float],
        tiki_posts: list[np.ndarray] | None = None,
    ):
        v_list: list[np.ndarray] = []
        t_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        n_list: list[np.ndarray] = []
        m_list: list[np.ndarray] = []
        e_list: list[np.ndarray] = []
        ember_mask_list: list[np.ndarray] = []
        v_off = 0

        def add_part(v, t, c, n, mat_id, em=None, is_ember=False):
            nonlocal v_off
            nt = len(t)
            v_list.append(v.astype(F32))
            t_list.append(t.astype(I32) + I32(v_off))
            c_list.append(c.astype(F32))
            n_list.append(n.astype(F32))
            m_list.append(np.full(nt, mat_id, U8))
            e_list.append(np.zeros((nt, 3), F32) if em is None else em.astype(F32))
            ember_mask_list.append(np.full(nt, bool(is_ember), dtype=bool))
            v_off += len(v)

        bark_a = np.array([0.24, 0.15, 0.095], F32)
        bark_b = np.array([0.16, 0.10, 0.07], F32)
        palm_bark = np.array([0.30, 0.21, 0.14], F32)
        wood_cut = np.array([0.55, 0.39, 0.23], F32)
        log_bark = np.array([0.30, 0.19, 0.115], F32)
        log_dark = np.array([0.20, 0.125, 0.08], F32)

        # 1. Tree trunks (pines or curved beach palms)
        c0_tr = palm_bark if is_beach else bark_a
        c1_tr = bark_a if is_beach else bark_b
        for p0, p1, r0, r1 in trunks:
            v, t, c, n, e = _tapered_prism_mesh(p0, p1, r0, r1, c0_tr, c1_tr, sides=5)
            add_part(v, t, c, n, MAT_WOOD, e)

        # 2. Sitting logs (left under Gemma, right under Neon) + firewood stack
        l0, l1 = v3(-2.62, 0.23, 0.78), v3(-1.44, 0.23, -0.32)
        v, t, c, n, e = _tapered_prism_mesh(l0, l1, 0.23, 0.22, log_bark, log_dark, sides=7, cap0_col=wood_cut, cap1_col=wood_cut)
        add_part(v, t, c, n, MAT_WOOD, e)

        r0, r1 = v3(1.46, 0.23, -0.24), v3(2.66, 0.23, 0.82)
        v, t, c, n, e = _tapered_prism_mesh(r0, r1, 0.22, 0.23, log_dark, log_bark, sides=7, cap0_col=wood_cut, cap1_col=wood_cut)
        add_part(v, t, c, n, MAT_WOOD, e)

        for fy_off, fx_off in ((0.09, -0.10), (0.20, -0.02)):
            v, t, c, n, e = _tapered_prism_mesh(
                v3(-1.45 + fx_off, fy_off, -1.65),
                v3(-0.92 + fx_off, fy_off, -1.95),
                0.095, 0.095, log_bark, log_dark, sides=5, cap0_col=wood_cut, cap1_col=wood_cut,
            )
            add_part(v, t, c, n, MAT_WOOD, e)

        # 3. Boombox rustic tree stump + retro boombox chassis + twin recessed speaker cones
        stump_top = boom_stump_pos + v3(0.0, 0.52, 0.0)
        v, t, c, n, e = _tapered_prism_mesh(
            boom_stump_pos, stump_top, 0.29, 0.26, bark_a, bark_b, sides=7, cap1_col=wood_cut,
        )
        add_part(v, t, c, n, MAT_WOOD, e)
        bv, bt, bc, bn = _box_mesh(
            tuple(boom_center),
            (0.44, 0.20, 0.14),
            boom_yaw,
            [
                np.array([0.22, 0.25, 0.34], F32),
                np.array([0.14, 0.16, 0.22], F32),
                np.array([0.18, 0.20, 0.26], F32),
                np.array([0.18, 0.20, 0.26], F32),
                np.array([0.32, 0.36, 0.44], F32),
                np.array([0.12, 0.13, 0.16], F32),
            ],
        )
        add_part(bv, bt, bc, bn, MAT_METAL)
        R_bm = _rot_y(boom_yaw)
        spkr_c = np.array([0.06, 0.07, 0.11], F32)
        for sx_sp in (-0.27, 0.27):
            sc_p = boom_center + R_bm @ v3(sx_sp, -0.01, 0.148)
            v, t, c, n, e = _faceted_ellipsoid_mesh(sc_p, (0.125, 0.125, 0.042), R_bm, spkr_c, segs=6)
            add_part(v, t, c, n, MAT_METAL, e)

        # 4. Craft workbench (tabletop + 4 wooden legs)
        craft_c = v3(craft_center)
        R_cr = _rot_y(craft_yaw)
        wood_top = np.array([0.48, 0.33, 0.19], F32)
        wood_side = np.array([0.34, 0.22, 0.125], F32)
        wood_dark = np.array([0.22, 0.14, 0.09], F32)
        tv, tt, tc, tn = _box_mesh(
            (craft_center[0], 0.56, craft_center[2]),
            (0.46, 0.045, 0.26),
            craft_yaw,
            [wood_side, wood_dark, wood_side, wood_side, wood_top, wood_dark],
        )
        add_part(tv, tt, tc, tn, MAT_WOOD)
        leg_cols = [wood_dark] * 6
        for lx in (-0.36, 0.36):
            for lz in (-0.18, 0.18):
                lc = craft_c + R_cr @ v3(lx, 0.27, lz)
                lv, lt, lcol, ln = _box_mesh(tuple(lc), (0.042, 0.27, 0.042), craft_yaw, leg_cols)
                add_part(lv, lt, lcol, ln, MAT_WOOD)

        # 5. Tea corner rustic wooden stump + wooden serving tray + glazed celadon teapot & lid
        tea_c = v3(tea_center)
        tea_top = tea_c + v3(0.0, 0.36, 0.0)
        v, t, c, n, e = _tapered_prism_mesh(
            tea_c, tea_top, 0.25, 0.25, np.array([0.27, 0.17, 0.105], F32), sides=7, cap1_col=wood_cut,
        )
        add_part(v, t, c, n, MAT_WOOD, e)
        v, t, c, n, e = _tapered_prism_mesh(
            tea_top, tea_top + v3(0.0, 0.045, 0.0), 0.30, 0.29,
            np.array([0.52, 0.37, 0.22], F32), sides=7, cap1_col=np.array([0.56, 0.41, 0.25], F32),
        )
        add_part(v, t, c, n, MAT_WOOD, e)
        pot_pos = tea_top + v3(-0.02, 0.14, 0.0)
        I3 = np.eye(3, dtype=F32)
        v, t, c, n, e = _faceted_ellipsoid_mesh(pot_pos, (0.14, 0.11, 0.14), I3, _COL_POT, segs=7)
        add_part(v, t, c, n, MAT_CHAR, np.broadcast_to((_COL_POT * F32(0.28)).reshape(1, 3), (len(t), 3)).copy())
        v, t, c, n, e = _faceted_ellipsoid_mesh(pot_pos + v3(0.0, 0.11, 0.0), (0.04, 0.04, 0.04), I3, _COL_POT_LID, segs=5)
        add_part(v, t, c, n, MAT_GLOW, np.broadcast_to((_COL_POT_LID * F32(0.40)).reshape(1, 3), (len(t), 3)).copy())

        # 6. Beach variant extras: striped surfboard + 4 bamboo tiki poles & torch cups
        if is_beach and tiki_posts:
            # Surfboard cleanly framed to left-rear of craft table (no overlap!)
            sb_c = v3(-4.58, 0.96, -2.05)
            R_sb = _rot_y(0.58)
            v, t, c, n, e = _faceted_ellipsoid_mesh(
                sb_c, (0.31, 1.08, 0.08), R_sb, np.array([0.22, 0.80, 0.92], F32), segs=8,
            )
            add_part(v, t, c, n, MAT_METAL, e)
            # Coral center racing stripe on surfboard
            v, t, c, n, e = _tapered_prism_mesh(
                sb_c + R_sb @ v3(0.0, -0.82, 0.065),
                sb_c + R_sb @ v3(0.0, 0.88, 0.065),
                0.068, 0.052, np.array([0.98, 0.56, 0.24], F32), sides=5,
            )
            add_part(v, t, c, n, MAT_CHAR, e)

            bamboo = np.array([0.48, 0.35, 0.19], F32)
            cup_c = np.array([0.34, 0.23, 0.12], F32)
            for tp in tiki_posts:
                top = tp + v3(0.0, 1.88, 0.0)
                v, t, c, n, e = _tapered_prism_mesh(tp, top, 0.046, 0.040, bamboo, sides=5)
                add_part(v, t, c, n, MAT_WOOD, e)
                v, t, c, n, e = _tapered_prism_mesh(
                    top - v3(0.0, 0.05, 0.0), top + v3(0.0, 0.16, 0.0),
                    0.075, 0.115, cup_c, sides=6, cap1_col=np.array([0.75, 0.32, 0.08], F32),
                    em1=np.array([0.65, 0.26, 0.05], F32),
                )
                add_part(v, t, c, n, MAT_WOOD, e)

        # 7. Sculpted river campfire ring boulders (with warm inner ember bounce!)
        for cen, rad, rot, col in stones:
            v, t, c, n, e = _faceted_ellipsoid_mesh(cen, rad, rot, col, segs=7, em_inner_hearth=True)
            add_part(v, t, c, n, MAT_TERRAIN, e, is_ember=True)

        # 8. Crossed charred campfire timber logs with pulsing glowing ember tips!
        char_col = np.array([0.14, 0.085, 0.06], F32)
        ember_tip = np.array([1.05, 0.42, 0.07], F32)
        for p0, p1, r0, r1 in fire_logs:
            v, t, c, n, e = _tapered_prism_mesh(
                p0, p1, r0, r1, char_col, ember_tip, sides=6,
                cap1_col=ember_tip,
                em0=np.array([0.08, 0.03, 0.01], F32),
                em1=np.array([1.00, 0.38, 0.06], F32),
            )
            add_part(v, t, c, n, MAT_WOOD, e, is_ember=True)

        self.verts = np.concatenate(v_list, axis=0).astype(F32)
        self.tris = np.concatenate(t_list, axis=0).astype(I32)
        self.colors = np.concatenate(c_list, axis=0).astype(F32)
        self.normals = np.concatenate(n_list, axis=0).astype(F32)
        self.mat_ids = np.concatenate(m_list, axis=0).astype(U8)
        self.base_em = np.concatenate(e_list, axis=0).astype(F32)
        self._em_buf = self.base_em.copy()
        self.ember_mask = np.concatenate(ember_mask_list, axis=0)
        self._ember_base = self.base_em[self.ember_mask].copy()

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        point_lights: list,
        ember_gain: float,
        moon_vis: float = 1.0,
    ) -> None:
        self._em_buf[self.ember_mask] = self._ember_base * F32(ember_gain)
        rasterize_triangles(
            fb,
            cam,
            self.verts,
            self.tris,
            self.colors,
            normals=self.normals,
            mat_ids=self.mat_ids,
            light_dir=look["moon_dir"],
            light_col=look["moon_light"] * F32(moon_vis),
            amb_sky=look["amb_sky"],
            amb_gnd=look["amb_gnd"],
            point_lights=point_lights,
            fog_col=look["fog_col"],
            fog_dist=56.0,
            cull_back=True,
            emissive=self._em_buf,
            spec_strength=0.14,
            spec_power=22.0,
        )


def _prism_strut_mesh(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    col: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp 4-sided tapered hydraulic strut prism (8 tris) for single-call batching."""
    v, t, c, n, _ = _tapered_prism_mesh(p0, p1, r0, r1, col, col, sides=4)
    return v, t, c, n


# -----------------------------------------------------------------------------
# Landed StasisKit Space Ark (pre-transformed once per variant -> <0.6 ms/frame!)
# -----------------------------------------------------------------------------
class LandedArk:
    """Monumental landed StasisKit Space Ark resting on extended landing struts."""

    def __init__(
        self,
        mesh,
        pos: tuple[float, float, float],
        yaw: float,
        scale: float = 0.28,
        pitch: float = 0.02,
        roll: float = 0.0,
    ):
        self.pos = v3(pos)
        self.scale = float(scale)
        rot = ark_rotation_matrix(yaw, pitch, roll)

        hull_v = transform_points(mesh.verts, self.pos, rot, scale)
        hull_n = (mesh.normals @ rot.T).astype(F32)

        base_em = np.zeros_like(mesh.colors)
        dm = mesh.dome_mask
        wm = mesh.window_mask
        em = mesh.engine_mask
        base_em[dm] = mesh.colors[dm] * F32(0.95)
        base_em[wm] = mesh.colors[wm] * F32(1.02)
        base_em[em] = mesh.colors[em] * F32(0.32)
        hull_m = ~(dm | wm | em)
        base_em[hull_m] = mesh.colors[hull_m] * F32(0.11)

        strut_roots_l = np.array(
            [
                [-4.6, -2.5,  8.5],
                [ 4.6, -2.5,  8.5],
                [-5.2, -2.6, -10.5],
                [ 5.2, -2.6, -10.5],
            ],
            F32,
        )
        strut_feet_l = np.array(
            [
                [-6.8, -6.8,  9.5],
                [ 6.8, -6.8,  9.5],
                [-7.5, -6.8, -11.5],
                [ 7.5, -6.8, -11.5],
            ],
            F32,
        )
        roots_w = transform_points(strut_roots_l, self.pos, rot, scale)
        feet_w = transform_points(strut_feet_l, self.pos, rot, scale)
        feet_w[:, 1] = F32(0.0)
        strut_col = np.array([0.36, 0.42, 0.54], F32)

        v_list = [hull_v]
        t_list = [mesh.tris]
        c_list = [mesh.colors]
        n_list = [hull_n]
        m_list = [mesh.mat_ids]
        e_list = [base_em.astype(F32)]
        dm_list = [dm]
        v_off = len(hull_v)
        for p0, p1 in zip(roots_w, feet_w):
            sv, st_i, sc, sn = _prism_strut_mesh(
                p0, p1, 0.22 * self.scale * 4.2, 0.30 * self.scale * 4.2, strut_col
            )
            v_list.append(sv)
            t_list.append(st_i + I32(v_off))
            c_list.append(sc)
            n_list.append(sn)
            m_list.append(np.full(len(st_i), MAT_METAL, dtype=mesh.mat_ids.dtype))
            e_list.append(np.broadcast_to((strut_col * F32(0.12)).reshape(1, 3), (len(st_i), 3)).copy())
            dm_list.append(np.zeros(len(st_i), dtype=bool))
            v_off += len(sv)

        self.verts = np.concatenate(v_list, axis=0).astype(F32)
        self.tris = np.concatenate(t_list, axis=0).astype(I32)
        self.colors = np.concatenate(c_list, axis=0).astype(F32)
        self.normals = np.concatenate(n_list, axis=0).astype(F32)
        self.mat_ids = np.concatenate(m_list, axis=0)
        self.base_em = np.concatenate(e_list, axis=0).astype(F32)
        self._em_buf = self.base_em.copy()
        self.dome_mask = np.concatenate(dm_list, axis=0)
        self._dome_base = self.base_em[self.dome_mask].copy()

        ph_local = mesh.portholes[::2, :3]
        self.ph_pos = transform_points(ph_local, self.pos, rot, scale)
        self.ph_rad = (mesh.portholes[::2, 3] * F32(scale * 1.4)).astype(F32)
        self.ph_col = (mesh.porthole_cols[::2] * F32(0.72)).astype(F32)

        self.beacon_pos = np.asarray(
            [transform_points(np.array([[bx, by, bz]], F32), self.pos, rot, scale)[0] for bx, by, bz, _, _ in mesh.beacons],
            F32,
        )
        self.beacon_col = np.asarray([v3(bcol) for _, _, _, bcol, _ in mesh.beacons], F32)
        self.beacon_ph = np.asarray([float(bph) * 6.283 for _, _, _, _, bph in mesh.beacons], F32)

        self.dome_center = transform_points(np.array([[0.0, 4.8, 1.5]], F32), self.pos, rot, scale)[0]
        self.belly_pad = v3(float(self.pos[0]), 0.12, float(self.pos[2]))
        self._aura_pts = np.stack((self.dome_center, self.belly_pad), axis=0).astype(F32)
        self._aura_r = np.array([2.35, 2.45], F32)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        t: float,
        pad_env: float,
        moon_vis: float = 1.0,
        splats: SplatCollector | None = None,
    ) -> None:
        mdir = look["moon_dir"]
        lcol = look["moon_light"] * F32(1.50 * moon_vis)
        asky = look["amb_sky"] * F32(1.60)
        agnd = look["amb_gnd"] * F32(1.15)
        fcol = look["fog_col"]

        dome_pulse = F32(0.90 + 0.14 * math.sin(t * 1.1) + 0.24 * pad_env)
        self._em_buf[self.dome_mask] = self._dome_base * dome_pulse
        rasterize_triangles(
            fb,
            cam,
            self.verts,
            self.tris,
            self.colors,
            normals=self.normals,
            mat_ids=self.mat_ids,
            light_dir=mdir,
            light_col=lcol,
            amb_sky=asky,
            amb_gnd=agnd,
            fog_col=fcol,
            fog_dist=92.0,
            cull_back=True,
            emissive=self._em_buf,
            spec_strength=0.28,
            spec_power=26.0,
        )

        # Queue portholes, Hydroponics Dome aura & blinking beacons into shared SplatCollector!
        acols = np.stack(
            (_COL_DOME_AURA * F32(0.32 * float(dome_pulse)), _COL_PAD_AURA * F32(0.22)),
            axis=0,
        )
        if splats is not None:
            splats.add(self.ph_pos, self.ph_rad, self.ph_col, min_px=0.45, max_px=1.10, z_bias=0.25, mat_id=MAT_GLOW)
            splats.add(self._aura_pts, self._aura_r, acols, min_px=2.0, max_px=6.5, z_bias=0.20, mat_id=None)
            if len(self.beacon_pos):
                s = np.maximum(F32(0.0), np.sin(F32(t * 2.4) + self.beacon_ph))
                s2 = s * s
                blink = F32(0.22) + F32(0.78) * (s2 * s2)
                splats.add(
                    self.beacon_pos, 0.34, self.beacon_col * (blink * F32(0.98))[:, None],
                    min_px=0.75, max_px=1.9, z_bias=0.30, mat_id=MAT_GLOW,
                )
            return

        # Standalone fallback
        st = fb.get_stamper()
        psx, psy, pdep, pok = cam.project(self.ph_pos)
        if pok.any():
            pi = np.flatnonzero(pok)
            st.soft_splat(
                fb, psx[pi], psy[pi], pdep[pi] - F32(0.25),
                np.clip(cam.pixel_radius(self.ph_rad[pi], pdep[pi]), F32(0.45), F32(1.10)),
                self.ph_col[pi], additive=True, mat_id=MAT_GLOW, depth_test=True,
            )


def build_landed_arks() -> dict[str, LandedArk]:
    """Build one pre-transformed LandedArk per variant (shared source mesh, <40 KB RAM)."""
    src = build_ark_mesh()
    return {
        "lakeside": LandedArk(src, pos=(-5.8, 1.90, -24.5), yaw=1.08, scale=0.28, pitch=0.015),
        "pine_meadow": LandedArk(src, pos=(6.0, 2.02, -25.5), yaw=-1.10, scale=0.285, pitch=0.02),
        "beach_bonfire": LandedArk(src, pos=(-6.2, 1.85, -26.2), yaw=1.04, scale=0.285, pitch=0.01),
    }


# -----------------------------------------------------------------------------
# Activity 1: Cozy Craft Workbench Dynamics + Hanging Handmade Paper Lanterns
# -----------------------------------------------------------------------------
class CraftStation:
    """Dynamic lantern cords, glowing work-lamp, glowing lantern project & tinkering sparks."""

    def __init__(self, center=(-3.22, 0.0, 0.56), yaw=0.42):
        self.center = v3(center)
        self.yaw = float(yaw)
        self.R = _rot_y(self.yaw)
        self.lamp_pos = self.center + self.R @ v3(-0.30, 0.72, -0.06)
        self.proj_pos = self.center + self.R @ v3(0.08, 0.70, 0.04)

        self.lantern_anchors = np.array(
            [
                [-3.25, 2.55, -1.55],
                [-3.65, 2.68, -0.45],
                [ 3.22, 2.52, -1.55],
                [ 2.68, 2.74, -2.35],
            ],
            F32,
        )
        self.lantern_cols = np.array(
            [
                [1.00, 0.74, 0.32],  # warm amber
                [0.38, 0.98, 0.84],  # celadon-jade
                [1.00, 0.60, 0.72],  # blossom rose
                [1.00, 0.88, 0.46],  # honey gold
            ],
            F32,
        )
        self._l_idx = np.arange(4, dtype=F32)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        fire_only: list,
        t: float,
        active: bool,
        craft_count: int,
        wind_x: float,
        splats: SplatCollector | None = None,
    ) -> None:
        pcol = _COL_PROJ_A if (craft_count % 2 == 0) else _COL_PROJ_B

        # Vectorized hanging handmade paper lanterns + bench lamp & glowing lantern project!
        n_show = min(4, max(2, craft_count))
        anc = self.lantern_anchors[:n_show]
        l_col = self.lantern_cols[:n_show]
        sw = F32(0.08) * np.sin(F32(t * 1.8) + self._l_idx[:n_show] * F32(1.5)) + F32(0.10 * wind_x)
        c_top = anc.copy()
        c_top[:, 1] += F32(0.44)
        c_bot = anc.copy()
        c_bot[:, 0] += sw
        c_bot[:, 2] += sw * F32(0.35)
        draw_line_3d(fb, cam, c_top, c_bot, _COL_CORD, width_px=0.8, mat_id=MAT_WOOD, alpha=0.65)

        glow_pts = np.concatenate((c_bot, self.lamp_pos[None, :], self.proj_pos[None, :]), axis=0)
        glow_cols = np.concatenate(
            (
                l_col,
                (_COL_LAMP * F32(1.05 if active else 0.72))[None, :],
                (pcol * F32(1.12 if active else 0.68))[None, :],
            ),
            axis=0,
        )
        glow_r = np.array([0.13] * n_show + [0.11, 0.145 if active else 0.125], F32)
        halo_r = np.array([0.28] * n_show + [0.34, 0.42 if active else 0.24], F32)

        # Crisp lantern, lamp & project cores via fast Z-buffered disc stamp + warm halos in SplatCollector!
        st = fb.get_stamper()
        gx, gy, gd, gok = cam.project(glow_pts)
        if gok.any():
            gi = np.flatnonzero(gok)
            st.stamp_discs(
                fb, gx[gi], gy[gi], gd[gi] - F32(0.09),
                np.clip(cam.pixel_radius(glow_r[gi], gd[gi]), F32(0.95), F32(2.6)),
                glow_cols[gi], mat_id=MAT_GLOW, dome=0.22,
            )

        if splats is not None:
            splats.add(glow_pts, halo_r, glow_cols * F32(0.36), min_px=1.4, max_px=3.8, z_bias=0.05, mat_id=MAT_GLOW)
            if active:
                u = (F32(t * 2.1) + _CRAFT_SP_IDX * F32(1.0 / 9.0)) % F32(1.0)
                ang = _CRAFT_SP_IDX * F32(2.3) + F32(t * 1.6)
                s_pts = self.proj_pos[None, :] + np.stack(
                    (
                        np.cos(ang) * (F32(0.28) * u),
                        F32(0.08) + F32(0.48) * u - F32(0.26) * u * u,
                        np.sin(ang) * (F32(0.22) * u),
                    ),
                    axis=1,
                )
                fade = np.sin(F32(math.pi) * u)
                s_col = _CRAFT_SP_COL * (F32(1.38) * fade)[:, None]
                splats.add(s_pts, 0.072, s_col, min_px=0.75, max_px=1.7, z_bias=0.06, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Activity 2: Moonlit Tea Corner (Steaming Ceramic Teapot & Porcelain Teacups)
# -----------------------------------------------------------------------------
class TeaCorner:
    """Glossy celadon ceramic teapot on rustic tea stump with vectorized steam wisps."""

    def __init__(self, center=(2.74, 0.0, 0.24)):
        self.center = v3(center)
        self.top = self.center + v3(0.0, 0.36, 0.0)
        self.pot_pos = self.top + v3(-0.02, 0.14, 0.0)
        self._st_idx6 = np.arange(6, dtype=F32) / F32(6.0)
        self._st_idx3 = np.arange(3, dtype=F32) / F32(3.0)

    def draw(
        self,
        fb: FrameBuffer3D,
        cam: Camera3D,
        look: dict,
        fire_only: list,
        t: float,
        active: bool,
        wind_x: float,
        splats: SplatCollector | None = None,
    ) -> None:
        # Teapot, lid, stump & tray are baked into StaticCampProps! Here we emit vectorized steam + candle glow.
        idx_arr = self._st_idx6 if active else self._st_idx3
        u = (F32(t * 0.55) + idx_arr) % F32(1.0)
        s_pts = self.pot_pos[None, :] + np.stack(
            (
                F32(0.045) * np.sin(F32(t * 2.4) + u * F32(6.0)) + F32(0.10 * wind_x) * u,
                F32(0.13) + F32(0.54) * u,
                F32(0.03) * np.cos(F32(t * 2.0) + u * F32(5.0)),
            ),
            axis=1,
        )
        s_rad = F32(0.055) + F32(0.065) * u
        env = np.sin(F32(math.pi) * u) * F32(0.50 if active else 0.28)
        s_col = _COL_STEAM[None, :] * env[:, None]

        warmer_p = (self.pot_pos + v3(0.0, -0.04, 0.05))[None, :]
        warmer_c = (_COL_WARMER * F32(0.38 if active else 0.18))[None, :]
        if splats is not None:
            splats.add(s_pts, s_rad, s_col, min_px=0.85, max_px=2.8, z_bias=0.05, mat_id=None)
            splats.add(warmer_p, 0.30, warmer_c, min_px=1.2, max_px=3.2, z_bias=0.05, mat_id=None)


def draw_teacup_in_hand(
    fb: FrameBuffer3D,
    cam: Camera3D,
    hand_pos: np.ndarray,
    mdir: np.ndarray,
    char_lights: list,
    t: float,
    cup_col=(0.98, 0.95, 0.88),
    splats: SplatCollector | None = None,
) -> None:
    """Porcelain teacup held warmly in hand with bright curling steam wisp."""
    cp = hand_pos + v3(0.0, 0.045, 0.03)
    draw_ellipsoid_3d(
        fb, cam, cp, (0.072, 0.060, 0.072), v3(cup_col),
        mat_id=MAT_GLOW, light_dir=mdir, point_lights=char_lights,
        emissive=_COL_CUP_EM, spec=0.35,
    )
    u = np.array([(t * 0.75) % 1.0, (t * 0.75 + 0.5) % 1.0], F32)
    k_ph = np.array([0.0, 2.2], F32)
    s_pts = cp[None, :] + np.stack(
        (F32(0.035) * np.sin(F32(t * 3.0) + k_ph), F32(0.08) + F32(0.24) * u, np.full(2, F32(0.02), F32)),
        axis=1,
    )
    s_rad = F32(0.052) + F32(0.040) * u
    s_col = _COL_STEAM[None, :] * (F32(0.55) * np.sin(F32(math.pi) * u))[:, None]
    if splats is not None:
        splats.add(s_pts, s_rad, s_col, min_px=0.80, max_px=2.2, z_bias=0.05, mat_id=None)


def draw_sparkler_in_hand(
    fb: FrameBuffer3D,
    cam: Camera3D,
    hand_pos: np.ndarray,
    R: np.ndarray,
    scale: float,
    t: float,
    side: int = -1,
    splats: SplatCollector | None = None,
) -> None:
    """Fizzing summer golden hand-held sparkler with blazing star core & flying micro-sparks!"""
    # Playful lively figure-8 flourish on the sparkler tip!
    fl_x = 0.06 * math.sin(t * 5.2 + side)
    fl_y = 0.05 * math.cos(t * 10.4 + side)
    tip = hand_pos + F32(scale) * (R @ v3(side * 0.14 + fl_x, 0.34 + fl_y, 0.14))
    draw_line_3d(fb, cam, hand_pos, tip, _COL_SPARKLER_STICK, width_px=0.95, mat_id=MAT_WOOD)

    flk = F32(0.92 + 0.24 * math.sin(t * 28.0 + side * 1.7))
    # Vectorized fizzing golden spark rays popping outward in 3D from the sparkler tip!
    u = (F32(t * 4.4) + _SPARKLER_IDX * F32(0.37) + F32(0.2 * side)) % F32(1.0)
    a1 = _SPARKLER_IDX * F32(2.399) + F32(t * 5.2)
    a2 = np.sin(_SPARKLER_IDX * F32(1.7) + F32(t * 3.1))
    ca2 = np.cos(a2)
    rad = F32(0.06) + F32(0.30) * u
    f_pts = tip[None, :] + np.stack(
        (np.cos(a1) * ca2 * rad, np.sin(a2) * rad - F32(0.14) * u * u, np.sin(a1) * ca2 * rad),
        axis=1,
    )
    f_col = _COL_SPARKLER_RAY[None, :] * (F32(1.30) * (F32(1.0) - u))[:, None]

    if splats is not None:
        tip_2d = tip.reshape(1, 3)
        splats.add(tip_2d, 0.28, (_COL_SPARKLER_HALO * (F32(0.68) * flk))[None, :], min_px=1.6, max_px=4.4, z_bias=0.05, mat_id=MAT_GLOW)
        splats.add(tip_2d, 0.11, (_COL_SPARKLER_CORE * (F32(1.42) * flk))[None, :], min_px=0.85, max_px=2.1, z_bias=0.08, mat_id=MAT_GLOW)
        splats.add(f_pts, 0.050, f_col, min_px=0.55, max_px=1.25, z_bias=0.06, mat_id=MAT_GLOW)


# -----------------------------------------------------------------------------
# Activity 5: Concentric Glowing Silver Moonlit Swimming Ripples & Water Splashes
# -----------------------------------------------------------------------------
def draw_swim_ripples(
    fb: FrameBuffer3D,
    cam: Camera3D,
    swim_x: float,
    swim_z: float,
    t: float,
    moon_col: np.ndarray,
    fire_col: np.ndarray,
    splats: SplatCollector | None = None,
) -> None:
    """Expanding concentric aqua-silver water ripple rings + splashing droplets around swimmer!"""
    ring_col_base = moon_col * F32(0.45) + _COL_SWIM_AQUA * F32(0.55)

    p0_list, p1_list, c_list = [], [], []
    y_ring = np.full(_RIPPLE_SEG + 1, F32(0.04), F32)
    for r_i in range(3):
        u = (t * 0.62 + r_i / 3.0) % 1.0
        rad = 0.40 + 1.18 * u
        fade = math.sin(math.pi * u) * (1.0 - 0.35 * u)
        pts = np.stack(
            (F32(swim_x) + _RIPPLE_CA * F32(rad), y_ring, F32(swim_z) + _RIPPLE_SA * F32(rad * 0.84)),
            axis=1,
        )
        col = ring_col_base * F32(0.48 * fade) + fire_col * F32(0.06 * fade)
        p0_list.append(pts[:-1])
        p1_list.append(pts[1:])
        c_list.append(np.broadcast_to(col.reshape(1, 3), (_RIPPLE_SEG, 3)))
    draw_line_3d(
        fb, cam,
        np.concatenate(p0_list, axis=0),
        np.concatenate(p1_list, axis=0),
        np.concatenate(c_list, axis=0),
        width_px=0.85, mat_id=MAT_WATER, additive=True, alpha=0.58,
    )

    # Vectorized sparkling silver water splash droplets arcing upward around paddling arms!
    u = (F32(t * 2.4) + _SWIM_DR_IDX * F32(1.0 / 8.0)) % F32(1.0)
    ang = _SWIM_DR_IDX * F32(1.15) + F32(t * 1.6)
    r_out = F32(0.28) + F32(0.44) * u
    d_pts = np.stack(
        (
            F32(swim_x) + _SWIM_DR_SIDE * (F32(0.24) + F32(0.36) * u) + F32(0.14) * np.cos(ang),
            F32(0.08) + F32(0.60) * u - F32(0.54) * u * u,
            F32(swim_z) + F32(0.18) * np.sin(ang) * r_out,
        ),
        axis=1,
    )
    d_col = _COL_SWIM_DROP[None, :] * (F32(0.92) * np.sin(F32(math.pi) * u))[:, None]
    if splats is not None:
        splats.add(d_pts, 0.062, d_col, min_px=0.60, max_px=1.35, z_bias=0.08, mat_id=MAT_GLOW)
