# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared vectorized float32/int32 3D rendering engine for JungleKit scenes.

Designed for StasisKit-grade visual craft at 30+ FPS in terminal ASCII and
half-block modes while keeping memory overhead ultra-lean (<4 MB module base).

Core building blocks:
  - Camera3D: right-handed Y-up perspective camera with roll, projection, and
    cached world-space ray directions.
  - FrameBuffer3D: reusable float32 rgb / zbuf + uint8 matbuf (material IDs
    for semantic ASCII blitting) with `.release()` for clean RAM teardown.
  - rasterize_triangles: vectorized Z-buffered flat/lit 3D triangle rasterizer
    with near-plane clipping, hemisphere + directional + point lighting,
    specular highlights, and per-pixel fog.
  - DiscStamper: precomputed disc stencils + packed int32 `(depth_key << 14) | id`
    stamping via `np.minimum.at`, plus smooth sub-pixel `soft_splat` for embers,
    stars, fireflies, snow, and glowing particles.
  - Analytic 3D primitives: `draw_ellipsoid_3d`, `draw_capsule_3d`,
    `draw_line_3d`, and `draw_volumetric_beam_3d`.
  - Post-processing: `fast_blur`, `add_bloom`, `tonemap_soft`,
    `apply_vignette`, and `apply_height_fog`.
  - Semantic blitter: `blit_semantic` with material-aware ASCII ramps,
    depth/material silhouette strokes, ink-compensated background dimming, and
    temporal hysteresis to eliminate ASCII shimmer.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np

F32 = np.float32
I32 = np.int32
U8 = np.uint8

# -----------------------------------------------------------------------------
# Material IDs for semantic ASCII rendering
# -----------------------------------------------------------------------------
MAT_SKY = 0
MAT_TERRAIN = 1
MAT_WATER = 2
MAT_FOLIAGE = 3
MAT_WOOD = 4
MAT_METAL = 5
MAT_SNOW = 6
MAT_ROAD = 7
MAT_CHAR = 8
MAT_GLOW = 9
MAT_FLAME = 10
MAT_STAR = 11
_NUM_MATS = 12

_LUMA = np.array([0.2126, 0.7152, 0.0722], F32)
_Z_FAR = F32(1e6)

# -----------------------------------------------------------------------------
# Vector math helpers (lightweight, float32)
# -----------------------------------------------------------------------------
def v3(x, y=None, z=None) -> np.ndarray:
    """Return a float32 (3,) vector from a sequence or three scalars."""
    if y is None:
        return np.asarray(x, F32).reshape(3)
    return np.array([x, y, z], F32)


def normalize3(v) -> np.ndarray:
    """Normalize a (3,) or (..., 3) float32 vector safely."""
    a = np.asarray(v, F32)
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    return np.where(n > F32(1e-7), a / np.maximum(n, F32(1e-7)), F32(0.0)).astype(F32)


def hex_rgb(s: str) -> np.ndarray:
    """Convert '#rrggbb' or '#rgb' to float32 (3,) in [0, 1]."""
    h = s.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return np.array(
        [int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0],
        F32,
    )


# -----------------------------------------------------------------------------
# Camera3D
# -----------------------------------------------------------------------------
class Camera3D:
    """Right-handed Y-up perspective camera.

    Screen coordinates have pixel centers at `(x + 0.5, y + 0.5)` with +x right
    and +y down (`W` columns by `H = 2 * rows` vertical pixels).
    """

    __slots__ = (
        "pos",
        "target",
        "world_up",
        "fov_deg",
        "roll",
        "W",
        "H",
        "near",
        "right",
        "up",
        "fwd",
        "f",
        "cx",
        "cy",
        "_rays",
        "_urays",
    )

    def __init__(
        self,
        pos=(0.0, 2.0, 6.0),
        target=(0.0, 1.0, 0.0),
        up=(0.0, 1.0, 0.0),
        fov_deg: float = 55.0,
        roll: float = 0.0,
        W: int = 140,
        H: int = 88,
        near: float = 0.15,
    ):
        self.W = max(1, int(W))
        self.H = max(2, int(H))
        self.near = float(max(1e-3, near))
        self._rays = None
        self._urays = None
        self.update(pos=pos, target=target, up=up, fov_deg=fov_deg, roll=roll, W=self.W, H=self.H)

    def update(
        self,
        pos=None,
        target=None,
        up=None,
        fov_deg=None,
        roll=None,
        W=None,
        H=None,
    ) -> "Camera3D":
        if pos is not None:
            self.pos = v3(pos)
        if target is not None:
            self.target = v3(target)
        if up is not None:
            self.world_up = v3(up)
        if fov_deg is not None:
            self.fov_deg = float(max(10.0, min(145.0, fov_deg)))
        if roll is not None:
            self.roll = float(roll)
        if W is not None:
            self.W = max(1, int(W))
        if H is not None:
            self.H = max(2, int(H))

        diff = self.target - self.pos
        dn = float(np.linalg.norm(diff))
        fwd = diff / dn if dn > 1e-6 else np.array([0.0, 0.0, -1.0], F32)
        ref_up = self.world_up
        r = np.cross(fwd, ref_up)
        rn = float(np.linalg.norm(r))
        if rn < 1e-5:
            alt = np.array([0.0, 0.0, 1.0], F32) if abs(float(fwd[2])) < 0.9 else np.array([1.0, 0.0, 0.0], F32)
            r = np.cross(fwd, alt)
            rn = float(np.linalg.norm(r))
        right = (r / max(rn, 1e-6)).astype(F32)
        cam_up = np.cross(right, fwd).astype(F32)
        un = float(np.linalg.norm(cam_up))
        if un > 1e-6:
            cam_up /= un

        if abs(self.roll) > 1e-6:
            cr = F32(math.cos(self.roll))
            sr = F32(math.sin(self.roll))
            r2 = right * cr + cam_up * sr
            u2 = -right * sr + cam_up * cr
            right, cam_up = r2, u2

        self.fwd = fwd.astype(F32)
        self.right = right.astype(F32)
        self.up = cam_up.astype(F32)
        half_rad = math.radians(self.fov_deg) * 0.5
        self.f = F32((0.5 * self.H) / max(math.tan(half_rad), 1e-4))
        self.cx = F32(0.5 * self.W)
        self.cy = F32(0.5 * self.H)
        self._rays = None
        self._urays = None
        return self

    def world_to_cam(self, pts3d) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform `(..., 3)` world points into `(xc, yc, zc)` camera space."""
        p = np.asarray(pts3d, F32)
        d = p - self.pos
        xc = d[..., 0] * self.right[0] + d[..., 1] * self.right[1] + d[..., 2] * self.right[2]
        yc = d[..., 0] * self.up[0] + d[..., 1] * self.up[1] + d[..., 2] * self.up[2]
        zc = d[..., 0] * self.fwd[0] + d[..., 1] * self.fwd[1] + d[..., 2] * self.fwd[2]
        return xc, yc, zc

    def project(self, pts3d, near: float | None = None):
        """Project `(..., 3)` world points -> `(sx, sy, depth, valid)`."""
        xc, yc, zc = self.world_to_cam(pts3d)
        nr = F32(self.near if near is None else near)
        valid = zc > nr
        inv_z = F32(1.0) / np.maximum(zc, nr)
        sx = self.cx + self.f * xc * inv_z
        sy = self.cy - self.f * yc * inv_z
        return sx, sy, zc, valid

    def pixel_radius(self, world_r, depth):
        """Convert world radius at given depth to screen pixel radius."""
        return np.asarray(world_r, F32) * self.f / np.maximum(np.asarray(depth, F32), F32(self.near))

    def unnorm_rays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached unnormalized world-space rays `(dx, dy, dz)` where `t = depth_z`."""
        if self._urays is not None:
            return self._urays
        inv_f = F32(1.0 / float(self.f))
        xs = (np.arange(self.W, dtype=F32) + F32(0.5) - self.cx) * inv_f
        ys = (self.cy - (np.arange(self.H, dtype=F32) + F32(0.5))) * inv_f
        x2 = xs[None, :]
        y2 = ys[:, None]
        dx = x2 * self.right[0] + y2 * self.up[0] + self.fwd[0]
        dy = x2 * self.right[1] + y2 * self.up[1] + self.fwd[1]
        dz = x2 * self.right[2] + y2 * self.up[2] + self.fwd[2]
        self._urays = (dx, dy, dz)
        return self._urays

    def ray_dirs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cached unit world-space ray directions `(rx, ry, rz)` of shape `(H, W)`."""
        if self._rays is not None:
            return self._rays
        rx, ry, rz = self.unnorm_rays()
        inv_len = F32(1.0) / np.sqrt(rx * rx + ry * ry + rz * rz)
        self._rays = (rx * inv_len, ry * inv_len, rz * inv_len)
        return self._rays


# -----------------------------------------------------------------------------
# FrameBuffer3D
# -----------------------------------------------------------------------------
class FrameBuffer3D:
    """Reusable float32 color + depth + uint8 material framebuffer."""

    __slots__ = ("H", "W", "rgb", "zbuf", "matbuf", "_stamper", "_win64")

    def __init__(self, H: int, W: int):
        self.H = 0
        self.W = 0
        self.rgb: np.ndarray | None = None
        self.zbuf: np.ndarray | None = None
        self.matbuf: np.ndarray | None = None
        self._stamper: DiscStamper | None = None
        self._win64: np.ndarray | None = None
        self.resize(H, W)

    def resize(self, H: int, W: int) -> "FrameBuffer3D":
        H = max(2, int(H))
        W = max(1, int(W))
        if self.rgb is not None and self.H == H and self.W == W:
            return self
        self.H = H
        self.W = W
        self.rgb = np.zeros((H, W, 3), F32)
        self.zbuf = np.full((H, W), _Z_FAR, F32)
        self.matbuf = np.zeros((H, W), U8)
        self._win64 = None
        if self._stamper is not None:
            self._stamper.resize(H, W)
        return self

    def ensure(self, H: int, W: int) -> "FrameBuffer3D":
        return self.resize(H, W)

    def clear(self, sky_rgb=None, mat: int = MAT_SKY, z_far: float = 1e6) -> None:
        if self.rgb is None:
            self.resize(max(2, self.H), max(1, self.W))
        if sky_rgb is None:
            self.rgb.fill(F32(0.0))
        else:
            self.rgb[:] = np.asarray(sky_rgb, F32)
        self.zbuf.fill(F32(z_far))
        self.matbuf.fill(U8(mat))

    def get_stamper(self) -> "DiscStamper":
        if self._stamper is None:
            self._stamper = DiscStamper(self.H, self.W)
        elif self._stamper.H != self.H or self._stamper.W != self.W:
            self._stamper.resize(self.H, self.W)
        return self._stamper

    def release(self) -> None:
        """Free pixel arrays (call from Scene.on_exit() to keep RAM minimal)."""
        self.rgb = None
        self.zbuf = None
        self.matbuf = None
        self._win64 = None
        if self._stamper is not None:
            self._stamper.release()
            self._stamper = None


# -----------------------------------------------------------------------------
# Near-plane triangle clipping + vectorized Z-buffered triangle rasterizer
# -----------------------------------------------------------------------------
def _parse_point_lights(point_lights):
    """Normalize point light descriptors to list of (pos3, col3, rad)."""
    if not point_lights:
        return ()
    out = []
    for pl in point_lights:
        if (
            isinstance(pl, tuple)
            and len(pl) == 3
            and isinstance(pl[0], np.ndarray)
            and isinstance(pl[1], np.ndarray)
            and isinstance(pl[2], float)
        ):
            out.append(pl)
        elif isinstance(pl, dict):
            out.append((v3(pl["pos"]), v3(pl["color"]), max(float(pl.get("radius", 12.0)), 1e-3)))
        else:
            out.append((v3(pl[0]), v3(pl[1]), max(float(pl[2]) if len(pl) >= 3 else 12.0, 1e-3)))
    return out


def _shade_points_and_dir(
    centers: np.ndarray,
    normals: np.ndarray,
    albedo: np.ndarray,
    cam_pos: np.ndarray,
    light_dir: np.ndarray,
    light_col: np.ndarray,
    amb_sky: np.ndarray,
    amb_gnd: np.ndarray,
    point_lights,
    spec_strength: float,
    spec_power: float,
    emissive,
) -> np.ndarray:
    """Compute lit RGB for `(N, 3)` surfaces (hemisphere + dir + spec + point lights)."""
    ny = normals[..., 1:2]
    hemi = F32(0.5) * (ny + F32(1.0))
    amb = amb_gnd * (F32(1.0) - hemi) + amb_sky * hemi

    ndl = np.maximum(np.sum(normals * light_dir, axis=-1, keepdims=True), F32(0.0))
    lit = albedo * (amb + light_col * ndl)

    if spec_strength > 0.0:
        vd = cam_pos - centers
        vn = np.maximum(np.linalg.norm(vd, axis=-1, keepdims=True), F32(1e-6))
        vd = vd / vn
        hh = vd + light_dir
        hn = np.maximum(np.linalg.norm(hh, axis=-1, keepdims=True), F32(1e-6))
        hh = hh / hn
        ndh = np.maximum(np.sum(normals * hh, axis=-1, keepdims=True), F32(0.0))
        sp = (ndh ** F32(spec_power)) * F32(spec_strength) * (ndl > F32(0.0))
        lit = lit + light_col * sp

    for lp, lc, lr in point_lights:
        dv = lp - centers
        d2 = np.sum(dv * dv, axis=-1, keepdims=True)
        d = np.sqrt(np.maximum(d2, F32(1e-6)))
        lvec = dv / d
        ndp = np.maximum(np.sum(normals * lvec, axis=-1, keepdims=True), F32(0.0))
        wrap = F32(0.18) + F32(0.82) * ndp
        att = (F32(1.0) / (F32(1.0) + d2 / F32(lr * lr))) * np.clip(F32(1.0) - d / F32(lr * 3.0), F32(0.0), F32(1.0))
        lit = lit + albedo * lc * (wrap * att)

    if emissive is not None:
        lit = lit + emissive
    return lit.astype(F32)


def _clip_tris_near(
    c0: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    col: np.ndarray,
    mat: np.ndarray,
    near: float,
):
    """Clip camera-space triangles `(N, 3)` against `zc >= near`."""
    z0, z1, z2 = c0[:, 2], c1[:, 2], c2[:, 2]
    i0, i1, i2 = z0 >= near, z1 >= near, z2 >= near
    cnt = i0.astype(I32) + i1.astype(I32) + i2.astype(I32)

    keep_all = cnt == 3
    one_in = cnt == 1
    two_in = cnt == 2

    parts_c0 = [c0[keep_all]] if keep_all.any() else []
    parts_c1 = [c1[keep_all]] if keep_all.any() else []
    parts_c2 = [c2[keep_all]] if keep_all.any() else []
    parts_col = [col[keep_all]] if keep_all.any() else []
    parts_mat = [mat[keep_all]] if keep_all.any() else []

    nr = F32(near)

    if one_in.any():
        idx = np.flatnonzero(one_in)
        a0, a1, a2 = c0[idx], c1[idx], c2[idx]
        m0, m1 = i0[idx], i1[idx]
        # Rotate each triangle so `va` is the single vertex inside (`z >= near`)
        va = np.where(m0[:, None], a0, np.where(m1[:, None], a1, a2))
        vb = np.where(m0[:, None], a1, np.where(m1[:, None], a2, a0))
        vc = np.where(m0[:, None], a2, np.where(m1[:, None], a0, a1))
        tb = (nr - va[:, 2]) / np.minimum(vb[:, 2] - va[:, 2], F32(-1e-6))
        tc = (nr - va[:, 2]) / np.minimum(vc[:, 2] - va[:, 2], F32(-1e-6))
        vb_n = va + tb[:, None] * (vb - va)
        vc_n = va + tc[:, None] * (vc - va)
        parts_c0.append(va)
        parts_c1.append(vb_n)
        parts_c2.append(vc_n)
        parts_col.append(col[idx])
        parts_mat.append(mat[idx])

    if two_in.any():
        idx = np.flatnonzero(two_in)
        a0, a1, a2 = c0[idx], c1[idx], c2[idx]
        o0, o1 = ~i0[idx], ~i1[idx]
        # Rotate so `vc` is the single vertex behind (`z < near`)
        va = np.where(o0[:, None], a1, np.where(o1[:, None], a2, a0))
        vb = np.where(o0[:, None], a2, np.where(o1[:, None], a0, a1))
        vc = np.where(o0[:, None], a0, np.where(o1[:, None], a1, a2))
        ta = (nr - va[:, 2]) / np.minimum(vc[:, 2] - va[:, 2], F32(-1e-6))
        tb = (nr - vb[:, 2]) / np.minimum(vc[:, 2] - vb[:, 2], F32(-1e-6))
        p_ac = va + ta[:, None] * (vc - va)
        p_bc = vb + tb[:, None] * (vc - vb)
        c_sub = col[idx]
        m_sub = mat[idx]
        # Quad (va, vb, p_bc, p_ac) split into two triangles preserving winding
        parts_c0.extend((va, va))
        parts_c1.extend((vb, p_bc))
        parts_c2.extend((p_bc, p_ac))
        parts_col.extend((c_sub, c_sub))
        parts_mat.extend((m_sub, m_sub))

    if not parts_c0:
        return None
    if len(parts_c0) == 1:
        return parts_c0[0], parts_c1[0], parts_c2[0], parts_col[0], parts_mat[0]
    return (
        np.concatenate(parts_c0, axis=0),
        np.concatenate(parts_c1, axis=0),
        np.concatenate(parts_c2, axis=0),
        np.concatenate(parts_col, axis=0),
        np.concatenate(parts_mat, axis=0),
    )


def rasterize_triangles(
    fb: FrameBuffer3D,
    cam: Camera3D,
    verts,
    tris,
    colors,
    normals=None,
    mat_ids=MAT_METAL,
    light_dir=(0.45, 0.78, 0.43),
    amb_sky=(0.24, 0.28, 0.38),
    amb_gnd=(0.10, 0.08, 0.12),
    point_lights=(),
    fog_col=None,
    fog_dist: float = 80.0,
    cull_back: bool = True,
    emissive=None,
    light_col=(1.0, 0.96, 0.90),
    spec_strength: float = 0.18,
    spec_power: float = 24.0,
    alpha: float = 1.0,
) -> int:
    """Vectorized Z-buffered flat/lit 3D triangle rasterizer.

    Conventions:
      - `verts`: `(V, 3)` world coordinates.
      - `tris`: `(T, 3)` int vertex indices (CCW winding is front-facing).
      - `colors`: `(T, 3)` per-triangle, `(V, 3)` per-vertex, or `(3,)` uniform.
      - `normals`: optional `(T, 3)` world normals; computed from edges if None.
      - `mat_ids`: scalar material ID or `(T,)` uint8 array.
      - `emissive`: None, float factor on `colors`, `(3,)`, `(T,)`, or `(T, 3)` RGB.
      - `point_lights`: iterable of `(pos3, color3, radius)`.
    Returns number of shaded pixels written.
    """
    verts_a = np.asarray(verts, F32)
    tris_a = np.asarray(tris, I32)
    if verts_a.size == 0 or tris_a.size == 0:
        return 0
    if tris_a.ndim == 1:
        tris_a = tris_a.reshape(-1, 3)
    T = len(tris_a)
    V = len(verts_a)

    i0, i1, i2 = tris_a[:, 0], tris_a[:, 1], tris_a[:, 2]
    v0, v1, v2 = verts_a[i0], verts_a[i1], verts_a[i2]

    # Colors: (3,) or (T, 3) or (V, 3)
    col_a = np.asarray(colors, F32)
    if col_a.ndim == 1:
        albedo = np.broadcast_to(col_a.reshape(1, 3), (T, 3)).copy()
    elif len(col_a) == T:
        albedo = col_a
    elif len(col_a) == V:
        albedo = (col_a[i0] + col_a[i1] + col_a[i2]) * F32(1.0 / 3.0)
    else:
        albedo = np.broadcast_to(col_a[:1], (T, 3)).copy()

    # Materials
    if np.ndim(mat_ids) == 0:
        mat_a = np.full(T, int(mat_ids), U8)
    else:
        mat_a = np.asarray(mat_ids, U8)
        if len(mat_a) != T:
            mat_a = np.resize(mat_a, T)

    # Emissive
    em_a = None
    if emissive is not None:
        ea = np.asarray(emissive, F32)
        if ea.ndim == 0:
            em_a = albedo * ea
        elif ea.ndim == 1 and ea.shape[0] == 3 and T != 3:
            em_a = np.broadcast_to(ea.reshape(1, 3), (T, 3))
        elif ea.ndim == 1 and ea.shape[0] == T:
            em_a = albedo * ea[:, None]
        elif ea.ndim == 2 and ea.shape == (T, 3):
            em_a = ea
        else:
            em_a = np.broadcast_to(ea.reshape(1, 3), (T, 3))

    # Transform vertices to camera space once (O(V))
    vxc, vyc, vzc = cam.world_to_cam(verts_a)
    cam_v = np.stack((vxc, vyc, vzc), axis=-1)
    c0, c1, c2 = cam_v[i0], cam_v[i1], cam_v[i2]

    # Quick reject triangles completely behind near plane
    nr = F32(cam.near)
    any_in = (c0[:, 2] > nr) | (c1[:, 2] > nr) | (c2[:, 2] > nr)
    if not any_in.any():
        return 0

    # Normals & world-space lighting before clipping (only for triangles with any_in)
    sel = np.flatnonzero(any_in)
    v0s, v1s, v2s = v0[sel], v1[sel], v2[sel]
    c0s, c1s, c2s = c0[sel], c1[sel], c2[sel]
    albedo_s = albedo[sel]
    mat_s = mat_a[sel]
    em_s = em_a[sel] if em_a is not None else None

    if normals is None:
        nrm = normalize3(np.cross(v1s - v0s, v2s - v0s))
    else:
        na = np.asarray(normals, F32)
        nrm = normalize3(na[sel] if len(na) == T else np.broadcast_to(na.reshape(1, 3), (len(sel), 3)))

    centers = (v0s + v1s + v2s) * F32(1.0 / 3.0)
    to_cam = cam.pos - centers
    facing = np.sum(nrm * to_cam, axis=-1)
    if cull_back:
        front = facing > F32(-1e-4)
        if not front.any():
            return 0
        v0s, v1s, v2s = v0s[front], v1s[front], v2s[front]
        c0s, c1s, c2s = c0s[front], c1s[front], c2s[front]
        nrm = nrm[front]
        centers = centers[front]
        albedo_s = albedo_s[front]
        mat_s = mat_s[front]
        if em_s is not None:
            em_s = em_s[front]
    else:
        # Flip normal toward camera for proper double-sided shading
        nrm = np.where(facing[:, None] < F32(0.0), -nrm, nrm)

    ldir = normalize3(light_dir)
    lcol = v3(light_col)
    asky = v3(amb_sky)
    agnd = v3(amb_gnd)
    pls = _parse_point_lights(point_lights)
    lit_col = _shade_points_and_dir(
        centers, nrm, albedo_s, cam.pos, ldir, lcol, asky, agnd, pls, spec_strength, spec_power, em_s
    )

    # Near-plane clipping
    clipped = _clip_tris_near(c0s, c1s, c2s, lit_col, mat_s, float(nr))
    if clipped is None:
        return 0
    c0c, c1c, c2c, col_c, mat_c = clipped

    # Project clipped camera-space triangles to screen space
    W, H = fb.W, fb.H
    f, cx, cy = cam.f, cam.cx, cam.cy
    iz0 = F32(1.0) / c0c[:, 2]
    iz1 = F32(1.0) / c1c[:, 2]
    iz2 = F32(1.0) / c2c[:, 2]
    x0 = cx + f * c0c[:, 0] * iz0
    y0 = cy - f * c0c[:, 1] * iz0
    x1 = cx + f * c1c[:, 0] * iz1
    y1 = cy - f * c1c[:, 1] * iz1
    x2 = cx + f * c2c[:, 0] * iz2
    y2 = cy - f * c2c[:, 1] * iz2

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    # Screen-space bbox clamped to framebuffer
    bx0 = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)), 0, W).astype(I32)
    bx1 = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)) - 1, -1, W - 1).astype(I32)
    by0 = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)), 0, H).astype(I32)
    by1 = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)) - 1, -1, H - 1).astype(I32)

    vis = (np.abs(area2) > F32(1e-3)) & (bx1 >= bx0) & (by1 >= by0)
    if not vis.any():
        return 0

    idx = np.flatnonzero(vis)
    x0, y0, iz0 = x0[idx], y0[idx], iz0[idx]
    x1, y1, iz1 = x1[idx], y1[idx], iz1[idx]
    x2, y2, iz2 = x2[idx], y2[idx], iz2[idx]
    inv_a = F32(1.0) / area2[idx]
    bx0, bx1, by0, by1 = bx0[idx], bx1[idx], by0[idx], by1[idx]
    col_c, mat_c = col_c[idx], mat_c[idx]

    nh = by1 - by0 + 1
    nw = bx1 - bx0 + 1
    areas = nh.astype(np.int64) * nw.astype(np.int64)

    HW = H * W
    zflat = fb.zbuf.reshape(-1)
    rgb_flat = fb.rgb.reshape(-1, 3)
    mat_flat = fb.matbuf.reshape(-1)
    use_fog = fog_col is not None and fog_dist > 0.0
    fcol = v3(fog_col) if use_fog else None
    inv_fdist = F32(1.0 / max(fog_dist, 1e-3)) if use_fog else F32(0.0)
    al = F32(np.clip(alpha, 0.0, 1.0))

    if fb._win64 is None or fb._win64.size != HW:
        fb._win64 = np.empty(HW, np.uint64)
    win64 = fb._win64
    EMPTY64 = np.uint64(0xFFFFFFFFFFFFFFFF)

    # Chunk triangles so candidate pixel count stays bounded (~200k max per batch -> <4MB RAM)
    cum = np.cumsum(areas)
    total_cand = int(cum[-1])
    budget = 220000
    written = 0
    start = 0
    n_vis = len(idx)

    while start < n_vis:
        if total_cand - (int(cum[start - 1]) if start > 0 else 0) <= budget:
            end = n_vis
        else:
            target_c = (int(cum[start - 1]) if start > 0 else 0) + budget
            end = int(np.searchsorted(cum, target_c, side="right"))
            if end <= start:
                end = start + 1

        s = slice(start, end)
        nh_s = nh[s]
        nw_s = nw[s]
        bx0_s = bx0[s]
        by0_s = by0[s]
        n_sub = end - start

        # Build flat (tri_local_id, px, py) pairs vectorized
        row_tot = int(nh_s.sum())
        r_tid = np.repeat(np.arange(n_sub, dtype=I32), nh_s)
        r_off = np.arange(row_tot, dtype=I32) - np.repeat(np.cumsum(nh_s, dtype=I32) - nh_s, nh_s)
        r_y = r_off + np.repeat(by0_s, nh_s)
        r_nw = nw_s[r_tid]
        pix_tot = int(r_nw.sum())
        if pix_tot > 0:
            p_rid = np.repeat(np.arange(row_tot, dtype=I32), r_nw)
            p_off = np.arange(pix_tot, dtype=I32) - np.repeat(np.cumsum(r_nw, dtype=I32) - r_nw, r_nw)
            tid = r_tid[p_rid]
            px_i = p_off + bx0_s[tid]
            py_i = r_y[p_rid]

            px = px_i.astype(F32) + F32(0.5)
            py = py_i.astype(F32) + F32(0.5)

            tx0, ty0 = x0[s][tid], y0[s][tid]
            tx1, ty1 = x1[s][tid], y1[s][tid]
            tx2, ty2 = x2[s][tid], y2[s][tid]
            tia = inv_a[s][tid]

            w0 = ((tx1 - px) * (ty2 - py) - (ty1 - py) * (tx2 - px)) * tia
            w1 = ((tx2 - px) * (ty0 - py) - (ty2 - py) * (tx0 - px)) * tia
            w2 = F32(1.0) - w0 - w1

            inside = (w0 >= F32(-1e-3)) & (w1 >= F32(-1e-3)) & (w2 >= F32(-1e-3))
            if inside.any():
                hit = np.flatnonzero(inside)
                tid_h = tid[hit]
                lin = py_i[hit] * W + px_i[hit]
                inv_z = w0[hit] * iz0[s][tid_h] + w1[hit] * iz1[s][tid_h] + w2[hit] * iz2[s][tid_h]
                z = F32(1.0) / np.maximum(inv_z, F32(1e-6))

                front_z = z < zflat[lin]
                if front_z.any():
                    fz = np.flatnonzero(front_z)
                    lin = lin[fz]
                    z = z[fz]
                    tid_h = tid_h[fz]

                    # Resolve nearest triangle per pixel inside this batch
                    # IEEE-754 float32 bits for z > 0 preserve exact numeric ordering!
                    n_h = len(lin)
                    key = (z.view(np.uint32).astype(np.uint64) << np.uint64(24)) | np.arange(n_h, dtype=np.uint64)
                    win64.fill(EMPTY64)
                    np.minimum.at(win64, lin, key)
                    touched = np.flatnonzero(win64 != EMPTY64)
                    w_idx = (win64[touched] & np.uint64(0xFFFFFF)).astype(I32)

                    z_win = z[w_idx]
                    c_win = col_c[s][tid_h[w_idx]]
                    if use_fog:
                        ft = F32(1.0) - np.exp(-np.power(z_win * inv_fdist, F32(1.45)))
                        c_win = c_win + (fcol - c_win) * ft[:, None]

                    if al >= F32(0.999):
                        rgb_flat[touched] = c_win
                        zflat[touched] = z_win
                        mat_flat[touched] = mat_c[s][tid_h[w_idx]]
                    else:
                        rgb_flat[touched] = rgb_flat[touched] * (F32(1.0) - al) + c_win * al
                        if al >= F32(0.5):
                            zflat[touched] = z_win
                            mat_flat[touched] = mat_c[s][tid_h[w_idx]]
                    written += len(touched)

        start = end

    return written


# -----------------------------------------------------------------------------
# DiscStamper: StasisKit-style precomputed stencils + packed int32 np.minimum.at
# -----------------------------------------------------------------------------
def _build_stencils():
    """Precompute disc pixel offsets `(dx, dy)` and normalized `r^2` per radius tier."""
    levels: list[tuple[float, np.ndarray, np.ndarray]] = [
        (0.56, np.zeros((1, 2), I32), np.zeros(1, F32)),
        (1.13, np.array([(0, 0), (1, 0), (0, 1), (1, 1)], I32), np.array([0.2, 0.2, 0.2, 0.2], F32)),
    ]
    radii = (1.25, 1.6, 2.0, 2.5, 3.0, 3.6, 4.3, 5.1, 6.0, 7.0, 8.2, 9.6, 11.2, 13.0, 15.2, 18.0, 21.5)
    for r in radii:
        R = int(math.ceil(r))
        r2 = r * r + 0.32
        pts = [(dx, dy) for dy in range(-R, R + 1) for dx in range(-R, R + 1) if dx * dx + dy * dy <= r2]
        arr = np.array(pts, I32)
        d2 = (arr[:, 0].astype(F32) ** 2 + arr[:, 1].astype(F32) ** 2) / F32(max(r * r, 1e-4))
        eff = math.sqrt(len(pts) / math.pi)
        levels.append((eff, arr, np.clip(d2, F32(0.0), F32(1.0))))
    effs = np.array([e for e, _, _ in levels], F32)
    cuts = ((effs[:-1] + effs[1:]) * F32(0.5)).astype(F32)
    offs = [o for _, o, _ in levels]
    r2s = [d for _, _, d in levels]
    return cuts, offs, r2s


_STENCIL_CUTS, _STENCIL_OFFS, _STENCIL_R2 = _build_stencils()
_DISC_IDBITS = 14
_DISC_MAX_BATCH = (1 << _DISC_IDBITS) - 1   # 16,383 discs per batch
_DISC_IDMASK = _DISC_MAX_BATCH
_DISC_EMPTY = I32(0x7FFFFFFF)


def _depth_to_key(depth: np.ndarray) -> np.ndarray:
    """Map positive depth to monotonic 17-bit int32 key (0..131070) using log2."""
    # Covers 0.05 .. ~3000+ units with fine near-field precision
    k = np.log2(np.maximum(depth, F32(0.05)) * F32(20.0)) * F32(8000.0)
    return np.clip(k, F32(0.0), F32(131070.0)).astype(I32)


class DiscStamper:
    """Fast Z-buffered disc stamper + sub-pixel soft particle splatter.

    Uses StasisKit's precomputed circular stencils and packed int32
    `(depth_key << 14) | disc_idx` with `np.minimum.at` for stamping thousands
    of 3D spheres/discs/leaves/snowflakes/embers/crowd at 30+ FPS.
    """

    __slots__ = ("H", "W", "_pad", "_Hp", "_Wp", "_idbuf")

    def __init__(self, H: int, W: int):
        self.H = 0
        self.W = 0
        self._pad = 24
        self._Hp = 0
        self._Wp = 0
        self._idbuf: np.ndarray | None = None
        self.resize(H, W)

    def resize(self, H: int, W: int) -> "DiscStamper":
        H = max(2, int(H))
        W = max(1, int(W))
        if self._idbuf is not None and self.H == H and self.W == W:
            return self
        self.H = H
        self.W = W
        self._Hp = H + 2 * self._pad
        self._Wp = W + 2 * self._pad
        self._idbuf = np.full(self._Hp * self._Wp, _DISC_EMPTY, I32)
        return self

    def release(self) -> None:
        self._idbuf = None

    def stamp_discs(
        self,
        fb: FrameBuffer3D,
        sx,
        sy,
        depth,
        rad_px,
        rgb_per_disc,
        mat_id=MAT_TERRAIN,
        alpha=1.0,
        additive: bool = False,
        dome: float = 0.0,
    ) -> int:
        """Stamp Z-buffered circular discs into `fb`.

        Args:
            sx, sy, depth, rad_px: 1D float32 arrays of length N (or scalars).
            rgb_per_disc: `(N, 3)` or `(3,)` float32 RGB.
            mat_id: scalar material ID or `(N,)` uint8 array.
            alpha: scalar or `(N,)` float32 in (0, 1].
            additive: if True, add `rgb * alpha` where `depth < fb.zbuf` (no zbuf write).
            dome: 0..1 optional StasisKit dome darkening near disc rim for 3D volume.
        """
        if self._idbuf is None or self.H != fb.H or self.W != fb.W:
            self.resize(fb.H, fb.W)

        sx_a = np.atleast_1d(np.asarray(sx, F32)).ravel()
        sy_a = np.atleast_1d(np.asarray(sy, F32)).ravel()
        d_a = np.atleast_1d(np.asarray(depth, F32)).ravel()
        r_a = np.atleast_1d(np.asarray(rad_px, F32)).ravel()
        N = len(sx_a)
        if N == 0:
            return 0

        col_a = np.asarray(rgb_per_disc, F32)
        if col_a.ndim == 1:
            col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

        if np.ndim(mat_id) == 0:
            mat_a = np.full(N, int(mat_id), U8)
        else:
            mat_a = np.asarray(mat_id, U8).ravel()

        if np.ndim(alpha) == 0:
            al_scalar = float(np.clip(alpha, 0.0, 1.0))
            al_a = None
        else:
            al_a = np.clip(np.asarray(alpha, F32).ravel(), F32(0.0), F32(1.0))
            al_scalar = -1.0

        H, W, pad, Wp = self.H, self.W, self._pad, self._Wp
        # Cull off-screen / invalid / tiny discs
        r_clamped = np.minimum(r_a, F32(pad - 2))
        ok = (
            np.isfinite(sx_a)
            & np.isfinite(sy_a)
            & np.isfinite(d_a)
            & (d_a > F32(0.05))
            & (r_clamped > F32(0.12))
            & (sx_a + r_clamped >= F32(0.0))
            & (sx_a - r_clamped < F32(W))
            & (sy_a + r_clamped >= F32(0.0))
            & (sy_a - r_clamped < F32(H))
        )
        if al_a is not None:
            ok &= al_a > F32(0.01)
        elif al_scalar <= 0.01:
            return 0
        if not ok.any():
            return 0

        idx = np.flatnonzero(ok)
        sx_a, sy_a, d_a, r_a = sx_a[idx], sy_a[idx], d_a[idx], r_clamped[idx]
        col_a = col_a[idx]
        mat_a = mat_a[idx]
        if al_a is not None:
            al_a = al_a[idx]

        # Fast additive path: scatter-add directly using stencils with depth test
        if additive:
            return self._stamp_additive(fb, sx_a, sy_a, d_a, r_a, col_a, mat_a, al_a, al_scalar, dome)

        # Standard Z-buffered opaque / alpha-blended path using packed int32 minimum.at
        written = 0
        n_tot = len(sx_a)
        for b0 in range(0, n_tot, _DISC_MAX_BATCH):
            b1 = min(n_tot, b0 + _DISC_MAX_BATCH)
            bsx = sx_a[b0:b1]
            bsy = sy_a[b0:b1]
            bd = d_a[b0:b1]
            br = r_a[b0:b1]
            bcol = col_a[b0:b1]
            bmat = mat_a[b0:b1]
            bal = al_a[b0:b1] if al_a is not None else None
            nb = b1 - b0

            ix = np.rint(bsx - F32(0.5)).astype(I32)
            iy = np.rint(bsy - F32(0.5)).astype(I32)
            # Keep centers safely inside padded buffer
            in_pad = (ix >= -pad + 22) & (ix < W + pad - 22) & (iy >= -pad + 22) & (iy < H + pad - 22)
            # Clip very edge discs whose centers sit outside [-2, W+2]
            cx_p = np.clip(ix, -pad + 22, W + pad - 23) + pad
            cy_p = np.clip(iy, -pad + 22, H + pad - 23) + pad
            valid_c = in_pad
            if not valid_c.all():
                # Still include partially visible edge discs by clamping radius to fit pad
                valid_c = (ix >= -pad) & (ix < W + pad) & (iy >= -pad) & (iy < H + pad)

            tiers = np.searchsorted(_STENCIL_CUTS, br).astype(I32)
            dkeys = (_depth_to_key(bd) << I32(_DISC_IDBITS)) | np.arange(nb, dtype=I32)

            idbuf = self._idbuf
            idbuf.fill(_DISC_EMPTY)

            # Stamp each occupied tier in one vectorized minimum.at call
            for t_idx in np.unique(tiers).tolist():
                sel = np.flatnonzero((tiers == t_idx) & valid_c)
                if len(sel) == 0:
                    continue
                off = _STENCIL_OFFS[t_idx]
                px = (ix[sel, None] + pad) + off[None, :, 0]
                py = (iy[sel, None] + pad) + off[None, :, 1]
                # Guard extreme edge offsets
                inb = (px >= 0) & (px < Wp) & (py >= 0) & (py < self._Hp)
                if inb.all():
                    p = (py * Wp + px).ravel()
                    k = np.repeat(dkeys[sel], len(off))
                else:
                    yy, xx = np.nonzero(inb)
                    p = py[yy, xx] * Wp + px[yy, xx]
                    k = dkeys[sel[yy]]
                np.minimum.at(idbuf, p, k)

            idv = idbuf.reshape(self._Hp, Wp)[pad : pad + H, pad : pad + W]
            hy, hx = np.nonzero(idv != _DISC_EMPTY)
            if len(hy) == 0:
                continue
            pid = idv[hy, hx] & _DISC_IDMASK
            z_hit = bd[pid]
            front = z_hit < fb.zbuf[hy, hx]
            if not front.any():
                continue
            fidx = np.flatnonzero(front)
            hy, hx, pid, z_hit = hy[fidx], hx[fidx], pid[fidx], z_hit[fidx]

            c_hit = bcol[pid]
            if dome > 0.0:
                r_hit = np.maximum(br[pid], F32(1.0))
                q = ((hx.astype(F32) + F32(0.5) - bsx[pid]) ** 2 + (hy.astype(F32) + F32(0.5) - bsy[pid]) ** 2) / (
                    r_hit * r_hit
                )
                c_hit = c_hit * (F32(1.0) - F32(dome) * np.minimum(q, F32(1.0)))[:, None]

            if bal is None and al_scalar >= 0.999:
                fb.rgb[hy, hx] = c_hit
                fb.zbuf[hy, hx] = z_hit
                fb.matbuf[hy, hx] = bmat[pid]
            else:
                a_hit = bal[pid] if bal is not None else np.full(len(pid), F32(al_scalar), F32)
                a3 = a_hit[:, None]
                fb.rgb[hy, hx] = fb.rgb[hy, hx] * (F32(1.0) - a3) + c_hit * a3
                solid = a_hit >= F32(0.5)
                if solid.any():
                    s_i = np.flatnonzero(solid)
                    fb.zbuf[hy[s_i], hx[s_i]] = z_hit[s_i]
                    fb.matbuf[hy[s_i], hx[s_i]] = bmat[pid[s_i]]
            written += len(hy)

        return written

    def _stamp_additive(self, fb, sx, sy, depth, rad, col, mat, al_a, al_scalar, dome) -> int:
        H, W = fb.H, fb.W
        ix = np.rint(sx - F32(0.5)).astype(I32)
        iy = np.rint(sy - F32(0.5)).astype(I32)
        tiers = np.searchsorted(_STENCIL_CUTS, rad).astype(I32)
        rgb_flat = fb.rgb.reshape(-1, 3)
        zflat = fb.zbuf.reshape(-1)
        mat_flat = fb.matbuf.reshape(-1)
        written = 0

        for t_idx in np.unique(tiers).tolist():
            sel = np.flatnonzero(tiers == t_idx)
            off = _STENCIL_OFFS[t_idx]
            r2 = _STENCIL_R2[t_idx]
            px = ix[sel, None] + off[None, :, 0]
            py = iy[sel, None] + off[None, :, 1]
            inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
            if not inb.any():
                continue
            di, oi = np.nonzero(inb)
            s_di = sel[di]
            lin = py[di, oi] * W + px[di, oi]
            front = depth[s_di] < zflat[lin]
            if not front.any():
                continue
            f_i = np.flatnonzero(front)
            lin = lin[f_i]
            s_di = s_di[f_i]
            oi_f = oi[f_i]

            w = (F32(1.0) - F32(dome) * r2[oi_f]) if dome > 0.0 else F32(1.0)
            if al_a is not None:
                w = w * al_a[s_di]
            elif al_scalar < 0.999:
                w = w * F32(al_scalar)
            add_c = col[s_di] * (w[:, None] if np.ndim(w) > 0 else F32(w))
            np.add.at(rgb_flat, lin, add_c)
            if mat is not None:
                bright = add_c.max(axis=-1) > F32(0.18)
                if bright.any():
                    b_i = np.flatnonzero(bright)
                    mat_flat[lin[b_i]] = mat[s_di[b_i]]
            written += len(lin)
        return written

    def soft_splat(
        self,
        fb: FrameBuffer3D,
        sx,
        sy,
        depth,
        rad_px,
        rgb_per_disc,
        additive: bool = True,
        mat_id: int | None = MAT_GLOW,
        depth_test: bool = True,
    ) -> int:
        """Smooth Gaussian / bilinear sub-pixel splatting for glowing embers, stars, fireflies."""
        sx_a = np.atleast_1d(np.asarray(sx, F32)).ravel()
        sy_a = np.atleast_1d(np.asarray(sy, F32)).ravel()
        d_a = np.atleast_1d(np.asarray(depth, F32)).ravel()
        r_a = np.atleast_1d(np.asarray(rad_px, F32)).ravel()
        N = len(sx_a)
        if N == 0:
            return 0

        col_a = np.asarray(rgb_per_disc, F32)
        if col_a.ndim == 1:
            col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

        H, W = fb.H, fb.W
        r_clamped = np.clip(r_a, F32(0.15), F32(16.0))
        ok = (
            np.isfinite(sx_a)
            & np.isfinite(sy_a)
            & np.isfinite(d_a)
            & (d_a > F32(0.05))
            & (sx_a + r_clamped * F32(2.0) >= F32(0.0))
            & (sx_a - r_clamped * F32(2.0) < F32(W))
            & (sy_a + r_clamped * F32(2.0) >= F32(0.0))
            & (sy_a - r_clamped * F32(2.0) < F32(H))
        )
        if not ok.any():
            return 0
        idx = np.flatnonzero(ok)
        sx_a, sy_a, d_a, r_a, col_a = sx_a[idx], sy_a[idx], d_a[idx], r_clamped[idx], col_a[idx]

        rgb_flat = fb.rgb.reshape(-1, 3)
        zflat = fb.zbuf.reshape(-1)
        mat_flat = fb.matbuf.reshape(-1)
        written = 0

        # Small particles (r <= 1.2): ultra-smooth 2x2 bilinear splat (zero pixel-pop!)
        small = r_a <= F32(1.2)
        if small.any():
            si = np.flatnonzero(small)
            x = sx_a[si] - F32(0.5)
            y = sy_a[si] - F32(0.5)
            x0 = np.floor(x).astype(I32)
            y0 = np.floor(y).astype(I32)
            fx = x - x0.astype(F32)
            fy = y - y0.astype(F32)
            area_gain = np.minimum(r_a[si] * r_a[si] * F32(1.4), F32(1.0))
            wx = np.stack((F32(1.0) - fx, fx), axis=1)
            wy = np.stack((F32(1.0) - fy, fy), axis=1) * area_gain[:, None]
            for dy in (0, 1):
                yy = y0 + dy
                vy = (yy >= 0) & (yy < H)
                for dx in (0, 1):
                    xx = x0 + dx
                    m = vy & (xx >= 0) & (xx < W)
                    if not m.any():
                        continue
                    mi = np.flatnonzero(m)
                    lin = yy[mi] * W + xx[mi]
                    if depth_test:
                        ft = d_a[si[mi]] < zflat[lin] + F32(0.15)
                        if not ft.any():
                            continue
                        fi = np.flatnonzero(ft)
                        mi = mi[fi]
                        lin = lin[fi]
                    wt = (wy[mi, dy] * wx[mi, dx])[:, None]
                    c_add = col_a[si[mi]] * wt
                    if additive:
                        np.add.at(rgb_flat, lin, c_add)
                    else:
                        a = np.clip(wt, F32(0.0), F32(1.0))
                        rgb_flat[lin] = rgb_flat[lin] * (F32(1.0) - a) + c_add
                    if mat_id is not None:
                        hi = c_add.max(axis=-1) > F32(0.16)
                        if hi.any():
                            mat_flat[lin[hi]] = U8(mat_id)
                    written += len(lin)

        # Larger soft glows (r > 1.2): smooth Gaussian falloff stencil
        large = ~small
        if large.any():
            li = np.flatnonzero(large)
            ix = np.rint(sx_a[li] - F32(0.5)).astype(I32)
            iy = np.rint(sy_a[li] - F32(0.5)).astype(I32)
            r_eff = np.minimum(r_a[li] * F32(1.8), F32(21.0))
            tiers = np.searchsorted(_STENCIL_CUTS, r_eff).astype(I32)
            for t_idx in np.unique(tiers).tolist():
                sel = np.flatnonzero(tiers == t_idx)
                off = _STENCIL_OFFS[t_idx]
                px = ix[sel, None] + off[None, :, 0]
                py = iy[sel, None] + off[None, :, 1]
                inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not inb.any():
                    continue
                di, oi = np.nonzero(inb)
                s_li = li[sel[di]]
                lin = py[di, oi] * W + px[di, oi]
                if depth_test:
                    ft = d_a[s_li] < zflat[lin] + F32(0.25)
                    if not ft.any():
                        continue
                    fi = np.flatnonzero(ft)
                    lin = lin[fi]
                    s_li = s_li[fi]
                    px_f = px[di[fi], oi[fi]].astype(F32) + F32(0.5)
                    py_f = py[di[fi], oi[fi]].astype(F32) + F32(0.5)
                else:
                    px_f = px[di, oi].astype(F32) + F32(0.5)
                    py_f = py[di, oi].astype(F32) + F32(0.5)

                dist2 = (px_f - sx_a[s_li]) ** 2 + (py_f - sy_a[s_li]) ** 2
                re_loc = r_eff[sel[di[fi]]] if depth_test else r_eff[sel[di]]
                edge_t = np.clip(F32(1.0) - dist2 / np.maximum(re_loc * re_loc, F32(1.0)), F32(0.0), F32(1.0))
                sig2 = np.maximum(r_a[s_li] * r_a[s_li] * F32(0.68), F32(0.25))
                wt = np.exp(-dist2 / sig2) * edge_t
                keep = wt > F32(0.025)
                if not keep.any():
                    continue
                ki = np.flatnonzero(keep)
                lin = lin[ki]
                wt_k = wt[ki][:, None]
                c_add = col_a[s_li[ki]] * wt_k
                if additive:
                    np.add.at(rgb_flat, lin, c_add)
                else:
                    a = np.clip(wt_k, F32(0.0), F32(1.0))
                    rgb_flat[lin] = rgb_flat[lin] * (F32(1.0) - a) + c_add
                if mat_id is not None:
                    hi = c_add.max(axis=-1) > F32(0.22)
                    if hi.any():
                        mat_flat[lin[hi]] = U8(mat_id)
                written += len(lin)

        return written


# -----------------------------------------------------------------------------
# Analytic 3D Primitives: Ellipsoids, Capsules, Lines, Volumetric Beams
# -----------------------------------------------------------------------------
def draw_ellipsoid_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    center,
    radii,
    color,
    rot=None,
    mat_id: int = MAT_CHAR,
    light_dir=(0.45, 0.78, 0.43),
    light_col=(1.0, 0.96, 0.90),
    amb_sky=(0.28, 0.32, 0.42),
    amb_gnd=(0.14, 0.12, 0.16),
    point_lights=(),
    spec: float = 0.14,
    spec_power: float = 24.0,
    emissive=0.0,
    alpha: float = 1.0,
    surface_fn: Callable | None = None,
    rim_color=None,
    rim_strength: float = 0.0,
) -> bool:
    """Analytic ray-ellipsoid intersection in tight screen bbox with true 3D normals.

    Args:
        center: `(3,)` world center.
        radii: scalar or `(3,)` semi-axes `(rx, ry, rz)` in local space.
        rot: optional `(3, 3)` orthonormal rotation matrix (columns = local X, Y, Z in world).
        surface_fn: optional callback `(lx, ly, lz, albedo_array) -> (albedo_array, emissive_or_None)`
            where `(lx, ly, lz)` are unit-sphere local surface coordinates on the ellipsoid!
            Ideal for painting crisp 3D-mapped anime facial features, emblems, or patterns.
    """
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

    oc = cam.pos - cen
    if rot is None:
        ox, oy, oz = oc[0], oc[1], oc[2]
        rdx, rdy, rdz = dx, dy, dz
    else:
        R = np.asarray(rot, F32)
        # Local = R.T @ world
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

    t = (-b - np.sqrt(np.maximum(disc, F32(0.0)))) / np.maximum(a, F32(1e-7))
    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = hit & (t > F32(cam.near)) & (t < z_sub)
    if not vis.any():
        return False

    vy, vx = np.nonzero(vis)
    tv = t[vy, vx]
    # Unit-sphere local coordinates (lx, ly, lz)
    lx = sox + tv * sdx[vy, vx]
    ly = soy + tv * sdy[vy, vx]
    lz = soz + tv * sdz[vy, vx]
    # True surface normal in local space is (lx/rx, ly/ry, lz/rz), normalized
    nlx, nly, nlz = lx * irx, ly * iry, lz * irz
    nlen = np.maximum(np.sqrt(nlx * nlx + nly * nly + nlz * nlz), F32(1e-6))
    nlx, nly, nlz = nlx / nlen, nly / nlen, nlz / nlen
    if rot is None:
        nrm = np.stack((nlx, nly, nlz), axis=-1)
    else:
        R = np.asarray(rot, F32)
        nwx = nlx * R[0, 0] + nly * R[0, 1] + nlz * R[0, 2]
        nwy = nlx * R[1, 0] + nly * R[1, 1] + nlz * R[1, 2]
        nwz = nlx * R[2, 0] + nly * R[2, 1] + nlz * R[2, 2]
        nrm = np.stack((nwx, nwy, nwz), axis=-1)

    pts = np.stack(
        (cam.pos[0] + tv * dx[vy, vx], cam.pos[1] + tv * dy[vy, vx], cam.pos[2] + tv * dz[vy, vx]),
        axis=-1,
    )
    base_col = np.broadcast_to(v3(color).reshape(1, 3), (len(tv), 3)).copy()
    em_extra = None
    if surface_fn is not None:
        res = surface_fn(lx, ly, lz, base_col)
        if isinstance(res, tuple):
            base_col, em_extra = res
        elif res is not None:
            base_col = res

    em_arr = None
    if np.ndim(emissive) == 0:
        if float(emissive) > 0.0:
            em_arr = base_col * F32(emissive)
    else:
        em_arr = np.broadcast_to(v3(emissive).reshape(1, 3), (len(tv), 3))
    if em_extra is not None:
        em_arr = em_extra if em_arr is None else (em_arr + em_extra)

    lit = _shade_points_and_dir(
        pts,
        nrm,
        base_col,
        cam.pos,
        normalize3(light_dir),
        v3(light_col),
        v3(amb_sky),
        v3(amb_gnd),
        _parse_point_lights(point_lights),
        spec,
        spec_power,
        em_arr,
    )

    if rim_strength > 0.0:
        vd = normalize3(cam.pos - pts)
        ndv = np.clip(np.sum(nrm * vd, axis=-1, keepdims=True), F32(0.0), F32(1.0))
        rim = np.power(F32(1.0) - ndv, F32(2.2)) * F32(rim_strength)
        rc = v3(rim_color) if rim_color is not None else v3(amb_sky) * F32(2.2)
        lit = lit + rc * rim

    gy, gx = vy + y0, vx + x0
    al = F32(np.clip(alpha, 0.0, 1.0))
    if al >= F32(0.999):
        fb.rgb[gy, gx] = lit
        fb.zbuf[gy, gx] = tv
        fb.matbuf[gy, gx] = U8(mat_id)
    else:
        fb.rgb[gy, gx] = fb.rgb[gy, gx] * (F32(1.0) - al) + lit * al
        if al >= F32(0.5):
            fb.zbuf[gy, gx] = tv
            fb.matbuf[gy, gx] = U8(mat_id)
    return True


def draw_capsule_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    p0,
    p1,
    radius: float,
    color,
    r1: float | None = None,
    mat_id: int = MAT_CHAR,
    light_dir=(0.45, 0.78, 0.43),
    light_col=(1.0, 0.96, 0.90),
    amb_sky=(0.28, 0.32, 0.42),
    amb_gnd=(0.14, 0.12, 0.16),
    point_lights=(),
    spec: float = 0.14,
    spec_power: float = 22.0,
    emissive=0.0,
    alpha: float = 1.0,
    color_b=None,
    surface_fn: Callable | None = None,
) -> bool:
    """Analytic 3D (optionally tapered) capsule with exact perspective Z & normals.

    If `r1` is given and differs from `radius`, smoothly interpolates radius
    along the capsule axis (approximated analytically via local sphere radius
    at closest axis parameter — ultra-fast and clean for limbs, hair, trees!).
    """
    a = v3(p0)
    b = v3(p1)
    r0 = max(float(radius), 1e-4)
    rb = r0 if r1 is None else max(float(r1), 1e-4)
    ba = b - a
    baba = float(np.dot(ba, ba))
    if baba < 1e-7:
        return draw_ellipsoid_3d(
            fb, cam, a, max(r0, rb), color, mat_id=mat_id,
            light_dir=light_dir, light_col=light_col, amb_sky=amb_sky, amb_gnd=amb_gnd,
            point_lights=point_lights, spec=spec, spec_power=spec_power, emissive=emissive, alpha=alpha,
        )

    axc, ayc, azc = cam.world_to_cam(a)
    bxc, byc, bzc = cam.world_to_cam(b)
    azf, bzf = float(azc), float(bzc)
    rmax = max(r0, rb)
    if max(azf, bzf) + rmax <= cam.near:
        return False

    W, H = fb.W, fb.H
    f = float(cam.f)
    # Anti-aliasing min screen radius so thin tubes fade instead of vanishing/shimmering
    zmid = max(0.5 * (azf + bzf), cam.near)
    r_min_w = 0.48 * zmid / max(f, 1.0)
    r0_eff = max(r0, r_min_w)
    rb_eff = max(rb, r_min_w)
    thin_fade = min(1.0, max(r0, rb) / max(r0_eff, rb_eff))

    za_s = max(azf, cam.near)
    zb_s = max(bzf, cam.near)
    sxa = float(cam.cx) + f * float(axc) / za_s
    sya = float(cam.cy) - f * float(ayc) / za_s
    sxb = float(cam.cx) + f * float(bxc) / zb_s
    syb = float(cam.cy) - f * float(byc) / zb_s
    rpa = r0_eff * f / max(azf - r0_eff, cam.near * 0.5) + 1.5
    rpb = rb_eff * f / max(bzf - rb_eff, cam.near * 0.5) + 1.5

    if min(azf, bzf) - max(r0_eff, rb_eff) < cam.near:
        x0, x1, y0, y1 = 0, W - 1, 0, H - 1
    else:
        x0 = max(0, int(math.floor(min(sxa - rpa, sxb - rpb))))
        x1 = min(W - 1, int(math.ceil(max(sxa + rpa, sxb + rpb))))
        y0 = max(0, int(math.floor(min(sya - rpa, syb - rpb))))
        y1 = min(H - 1, int(math.ceil(max(sya + rpa, syb + rpb))))
    if x1 < x0 or y1 < y0:
        return False

    ux, uy, uz = cam.unnorm_rays()
    dx = ux[y0 : y1 + 1, x0 : x1 + 1]
    dy = uy[y0 : y1 + 1, x0 : x1 + 1]
    dz = uz[y0 : y1 + 1, x0 : x1 + 1]
    dd = dx * dx + dy * dy + dz * dz

    oa = cam.pos - a
    oaoa = F32(np.dot(oa, oa))
    baoa = F32(np.dot(ba, oa))
    baba_f = F32(baba)
    bard = ba[0] * dx + ba[1] * dy + ba[2] * dz
    da = oa[0] * dx + oa[1] * dy + oa[2] * dz

    # Closest point on ray to segment (gives axis parameter h in [0, 1] for tapered radius!)
    denom = np.maximum(baba_f * dd - bard * bard, F32(1e-7))
    h_est = np.clip((baoa * dd - da * bard) / denom, F32(0.0), F32(1.0))
    rr = F32(r0_eff) + F32(rb_eff - r0_eff) * h_est

    # Exact cylinder + endcap analytic solve using local radius rr
    r2 = rr * rr
    k2 = baba_f * dd - bard * bard
    k1 = baba_f * da - baoa * bard
    k0 = baba_f * (oaoa - r2) - baoa * baoa
    h_disc = k1 * k1 - k2 * k0

    # Body root
    tb = (-k1 - np.sqrt(np.maximum(h_disc, F32(0.0)))) / np.maximum(k2, F32(1e-7))
    yb = baoa + tb * bard
    body = (h_disc >= F32(0.0)) & (yb >= F32(0.0)) & (yb <= baba_f)

    # Endcap sphere root (nearer end)
    end_sel = (yb > F32(0.5) * baba_f).astype(F32)
    r_end = np.where(end_sel > F32(0.5), F32(rb_eff), F32(r0_eff))
    b2 = da - end_sel * bard
    c2 = oaoa - r_end * r_end + end_sel * (baba_f - F32(2.0) * baoa)
    h2 = b2 * b2 - dd * c2
    tc = (-b2 - np.sqrt(np.maximum(h2, F32(0.0)))) / np.maximum(dd, F32(1e-7))

    t = np.where(body, tb, np.where(h2 >= F32(0.0), tc, F32(1e9)))
    hpar = np.where(body, yb / baba_f, end_sel)

    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
    vis = (t > F32(cam.near)) & (t < z_sub) & (t < F32(1e8))
    if not vis.any():
        return False

    vy, vx = np.nonzero(vis)
    tv = t[vy, vx]
    hv = np.clip(hpar[vy, vx], F32(0.0), F32(1.0))
    px = cam.pos[0] + tv * dx[vy, vx]
    py = cam.pos[1] + tv * dy[vy, vx]
    pz = cam.pos[2] + tv * dz[vy, vx]
    pts = np.stack((px, py, pz), axis=-1)

    ax_pt = a[None, :] + hv[:, None] * ba[None, :]
    nrm = normalize3(pts - ax_pt)

    ca = v3(color)
    if color_b is not None:
        cb = v3(color_b)
        albedo = ca * (F32(1.0) - hv[:, None]) + cb * hv[:, None]
    else:
        albedo = np.broadcast_to(ca.reshape(1, 3), (len(tv), 3)).copy()

    em_extra = None
    if surface_fn is not None:
        res = surface_fn(hv, nrm, albedo)
        if isinstance(res, tuple):
            albedo, em_extra = res
        elif res is not None:
            albedo = res

    em_arr = None
    if np.ndim(emissive) == 0:
        if float(emissive) > 0.0:
            em_arr = albedo * F32(emissive)
    else:
        em_arr = np.broadcast_to(v3(emissive).reshape(1, 3), (len(tv), 3))
    if em_extra is not None:
        em_arr = em_extra if em_arr is None else (em_arr + em_extra)

    lit = _shade_points_and_dir(
        pts,
        nrm,
        albedo,
        cam.pos,
        normalize3(light_dir),
        v3(light_col),
        v3(amb_sky),
        v3(amb_gnd),
        _parse_point_lights(point_lights),
        spec,
        spec_power,
        em_arr,
    )

    gy, gx = vy + y0, vx + x0
    al = F32(np.clip(alpha * thin_fade, 0.0, 1.0))
    if al >= F32(0.999):
        fb.rgb[gy, gx] = lit
        fb.zbuf[gy, gx] = tv
        fb.matbuf[gy, gx] = U8(mat_id)
    else:
        fb.rgb[gy, gx] = fb.rgb[gy, gx] * (F32(1.0) - al) + lit * al
        if al >= F32(0.5):
            fb.zbuf[gy, gx] = tv
            fb.matbuf[gy, gx] = U8(mat_id)
    return True


def draw_line_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    p0,
    p1,
    color,
    width_px: float = 1.2,
    mat_id: int = MAT_GLOW,
    additive: bool = False,
    alpha: float = 1.0,
    glow: float = 0.0,
) -> int:
    """Projected, near-clipped, anti-aliased 3D line segment(s) with depth test.

    Accepts either a single segment `(3,), (3,)` or batched `(N, 3), (N, 3)`.
    """
    a = np.asarray(p0, F32)
    b = np.asarray(p1, F32)
    if a.ndim == 1:
        a = a.reshape(1, 3)
        b = b.reshape(1, 3)
    N = len(a)
    if N == 0:
        return 0
    col_a = np.asarray(color, F32)
    if col_a.ndim == 1:
        col_a = np.broadcast_to(col_a.reshape(1, 3), (N, 3))

    ax, ay, az = cam.world_to_cam(a)
    bx, by, bz = cam.world_to_cam(b)
    nr = F32(cam.near)

    W, H = fb.W, fb.H
    f, cx, cy = float(cam.f), float(cam.cx), float(cam.cy)
    hw = max(float(width_px) * 0.5, 0.35)
    pad = hw + (max(float(glow) * 2.5, 1.5) if glow > 0.0 else 1.2)
    al = F32(np.clip(alpha, 0.0, 1.0))
    written = 0

    for i in range(N):
        za, zb = float(az[i]), float(bz[i])
        if za <= nr and zb <= nr:
            continue
        xa, ya = float(ax[i]), float(ay[i])
        xb, yb = float(bx[i]), float(by[i])
        if za < nr:
            t = (float(nr) - za) / max(zb - za, 1e-6)
            xa, ya, za = xa + t * (xb - xa), ya + t * (yb - ya), float(nr)
        elif zb < nr:
            t = (float(nr) - zb) / max(za - zb, 1e-6)
            xb, yb, zb = xb + t * (xa - xb), yb + t * (ya - yb), float(nr)

        sxa, sya = cx + f * xa / za, cy - f * ya / za
        sxb, syb = cx + f * xb / zb, cy - f * yb / zb

        x0 = max(0, int(math.floor(min(sxa, sxb) - pad)))
        x1 = min(W - 1, int(math.ceil(max(sxa, sxb) + pad)))
        y0 = max(0, int(math.floor(min(sya, syb) - pad)))
        y1 = min(H - 1, int(math.ceil(max(sya, syb) + pad)))
        if x1 < x0 or y1 < y0:
            continue

        xs = np.arange(x0, x1 + 1, dtype=F32)[None, :] + F32(0.5)
        ys = np.arange(y0, y1 + 1, dtype=F32)[:, None] + F32(0.5)
        dx, dy = F32(sxb - sxa), F32(syb - sya)
        len2 = max(float(dx * dx + dy * dy), 1e-5)
        u = np.clip(((xs - F32(sxa)) * dx + (ys - F32(sya)) * dy) / F32(len2), F32(0.0), F32(1.0))
        dist = np.hypot(xs - (F32(sxa) + u * dx), ys - (F32(sya) + u * dy))

        core = np.clip(F32(1.0) - np.maximum(dist - F32(hw - 0.5), F32(0.0)), F32(0.0), F32(1.0))
        if glow > 0.0:
            halo = np.exp(-(dist * dist) / F32(max((hw + glow * 1.4) ** 2, 0.5))) * F32(min(glow, 1.0))
            cov = np.maximum(core, halo)
        else:
            cov = core

        if not (cov > F32(0.02)).any():
            continue

        iz = (F32(1.0) - u) * F32(1.0 / za) + u * F32(1.0 / zb)
        z = F32(1.0) / np.maximum(iz, F32(1e-6))
        z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]
        vis = (cov > F32(0.02)) & (z < z_sub + F32(0.15))
        if not vis.any():
            continue

        vy, vx = np.nonzero(vis)
        gy, gx = vy + y0, vx + x0
        w = cov[vy, vx] * al
        c = col_a[i]
        if additive:
            fb.rgb[gy, gx] += c * w[:, None]
            bright = w > F32(0.25)
            if bright.any():
                fb.matbuf[gy[bright], gx[bright]] = U8(mat_id)
        else:
            fb.rgb[gy, gx] = fb.rgb[gy, gx] * (F32(1.0) - w[:, None]) + c * w[:, None]
            solid = w >= F32(0.5)
            if solid.any():
                fb.zbuf[gy[solid], gx[solid]] = z[vy[solid], vx[solid]]
                fb.matbuf[gy[solid], gx[solid]] = U8(mat_id)
        written += len(gy)
    return written


def draw_volumetric_beam_3d(
    fb: FrameBuffer3D,
    cam: Camera3D,
    origin,
    target,
    r_start: float,
    r_end: float,
    color,
    intensity: float = 0.55,
    mat_id: int = MAT_GLOW,
    depth_fade: bool = True,
) -> int:
    """Additive volumetric light cone/beam (rave lasers, Ark scanner cone, headlights)."""
    o = v3(origin)
    t = v3(target)
    ax, ay, az = cam.world_to_cam(o)
    bx, by, bz = cam.world_to_cam(t)
    za, zb = float(az), float(bz)
    nr = float(cam.near)
    if za <= nr and zb <= nr:
        return 0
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
    rpa = min(ra * f / za, float(max(W, H)))
    rpb = min(rb * f / zb, float(max(W, H)))

    x0 = max(0, int(math.floor(min(sxa - rpa, sxb - rpb))))
    x1 = min(W - 1, int(math.ceil(max(sxa + rpa, sxb + rpb))))
    y0 = max(0, int(math.floor(min(sya - rpa, syb - rpb))))
    y1 = min(H - 1, int(math.ceil(max(sya + rpa, syb + rpb))))
    if x1 < x0 or y1 < y0:
        return 0

    xs = np.arange(x0, x1 + 1, dtype=F32)[None, :] + F32(0.5)
    ys = np.arange(y0, y1 + 1, dtype=F32)[:, None] + F32(0.5)
    dx, dy = F32(sxb - sxa), F32(syb - sya)
    len2 = max(float(dx * dx + dy * dy), 1e-4)
    u = ((xs - F32(sxa)) * dx + (ys - F32(sya)) * dy) / F32(len2)
    in_seg = (u >= F32(0.0)) & (u <= F32(1.0))
    if not in_seg.any():
        return 0

    u_c = np.clip(u, F32(0.0), F32(1.0))
    dist = np.hypot(xs - (F32(sxa) + u_c * dx), ys - (F32(sya) + u_c * dy))
    r_loc = np.maximum(F32(rpa) + u_c * F32(rpb - rpa), F32(0.7))
    rn = dist / r_loc
    mask = in_seg & (rn < F32(1.0))
    if not mask.any():
        return 0

    iz = (F32(1.0) - u_c) * F32(1.0 / za) + u_c * F32(1.0 / zb)
    z = F32(1.0) / np.maximum(iz, F32(1e-6))
    z_sub = fb.zbuf[y0 : y1 + 1, x0 : x1 + 1]

    if depth_fade:
        # Smoothly attenuate beam where geometry intersects it
        r_world = F32(ra) + u_c * F32(rb - ra)
        df = np.clip((z_sub - (z - r_world * F32(0.6))) / np.maximum(r_world * F32(1.6), F32(0.35)), F32(0.0), F32(1.0))
    else:
        df = (z < z_sub).astype(F32)

    radial = np.power(np.maximum(F32(1.0) - rn * rn, F32(0.0)), F32(1.6))
    u_orig = F32(u0) + u_c * F32(u1 - u0)
    axial = (F32(1.0) - F32(0.65) * u_orig) * np.minimum(u_orig * F32(8.0) + F32(0.25), F32(1.0))
    w = radial * axial * df * F32(intensity) * mask

    active = w > F32(0.012)
    if not active.any():
        return 0
    vy, vx = np.nonzero(active)
    gy, gx = vy + y0, vx + x0
    wv = w[vy, vx]
    fb.rgb[gy, gx] += v3(color) * wv[:, None]
    bright = wv > F32(0.26)
    if bright.any():
        fb.matbuf[gy[bright], gx[bright]] = U8(mat_id)
    return len(gy)


# -----------------------------------------------------------------------------
# Post-processing: Blur, Bloom, Filmic Tonemapping, Vignette, Height Fog
# -----------------------------------------------------------------------------
def _soften3x3(a: np.ndarray) -> np.ndarray:
    """Fast 3x3 box blur by shifted adds (edge-replicated)."""
    b = a.copy()
    b[1:] += a[:-1]
    b[:-1] += a[1:]
    b[0] += a[0]
    b[-1] += a[-1]
    c = b.copy()
    c[:, 1:] += b[:, :-1]
    c[:, :-1] += b[:, 1:]
    c[:, 0] += b[:, 0]
    c[:, -1] += b[:, -1]
    c *= F32(1.0 / 9.0)
    return c


def _box_1d(arr: np.ndarray, r: int, axis: int) -> np.ndarray:
    """O(N) 1D sliding box blur along `axis` with edge padding."""
    n = arr.shape[axis]
    if r < 1 or n <= 1:
        return arr
    pad_w = [(0, 0)] * arr.ndim
    pad_w[axis] = (r, r)
    p = np.pad(arr, pad_w, mode="edge")
    cs = np.cumsum(p, axis=axis, dtype=F32)
    k = 2 * r + 1
    inv_k = F32(1.0 / k)
    if axis == 0:
        out = np.empty_like(arr, dtype=F32)
        out[0] = cs[k - 1] * inv_k
        out[1:] = (cs[k:] - cs[:-k]) * inv_k
    else:
        out = np.empty_like(arr, dtype=F32)
        out[:, 0] = cs[:, k - 1] * inv_k
        out[:, 1:] = (cs[:, k:] - cs[:, :-k]) * inv_k
    return out


def fast_blur(img: np.ndarray, radius: int = 2) -> np.ndarray:
    """Fast separable ~Gaussian blur (2-pass box blur) on (H, W) or (H, W, C)."""
    a = np.asarray(img, F32)
    r = int(radius)
    if r < 1 or a.shape[0] < 2 or a.shape[1] < 2:
        return a.copy()
    if r == 1:
        return _soften3x3(a)
    # Two separable passes approximate a smooth triangle/Gaussian kernel cheaply
    out = _box_1d(_box_1d(a, r, axis=0), r, axis=1)
    r2 = max(1, r // 2)
    return _box_1d(_box_1d(out, r2, axis=0), r2, axis=1)


def add_bloom(
    rgb: np.ndarray,
    threshold: float = 0.68,
    strength: float = 0.38,
    radius: int = 2,
) -> np.ndarray:
    """Half-res silky bloom around bright/emissive regions."""
    a = np.asarray(rgb, F32)
    if strength <= 0.0 or a.shape[0] < 4 or a.shape[1] < 4:
        return a
    H, W = a.shape[:2]
    # Soft threshold using max channel so saturated neons bloom cleanly
    mx = np.max(a, axis=-1, keepdims=True)
    th = F32(threshold)
    excess = np.maximum(mx - th, F32(0.0))
    scale = excess / np.maximum(mx, F32(1e-5))
    bright = a * scale

    # 2x2 downsample (handle odd dimensions cleanly)
    h2, w2 = H // 2, W // 2
    sub = bright[: h2 * 2, : w2 * 2]
    small = (sub[0::2, 0::2] + sub[0::2, 1::2] + sub[1::2, 0::2] + sub[1::2, 1::2]) * F32(0.25)
    blurred = fast_blur(small, max(1, int(radius)))

    # Smooth upsample: repeat + light 3x3 soften
    up = np.empty((H, W, 3), F32)
    up[: h2 * 2 : 2, : w2 * 2 : 2] = blurred
    up[1 : h2 * 2 : 2, : w2 * 2 : 2] = blurred
    up[: h2 * 2 : 2, 1 : w2 * 2 : 2] = blurred
    up[1 : h2 * 2 : 2, 1 : w2 * 2 : 2] = blurred
    if H > h2 * 2:
        up[-1] = up[-2]
    if W > w2 * 2:
        up[:, -1] = up[:, -2]
    up = _soften3x3(up)
    return (a + up * F32(strength)).astype(F32)


def tonemap_soft(rgb: np.ndarray, exposure: float = 1.0) -> np.ndarray:
    """Smooth filmic shoulder that keeps darks/midtones true and brights creamy.

    Strictly finite and bounded in `[0.0, 1.0]`.
    """
    x = np.nan_to_num(np.asarray(rgb, F32), nan=0.0, posinf=4.0, neginf=0.0)
    if exposure != 1.0:
        x = x * F32(exposure)
    x = np.maximum(x, F32(0.0))
    # Preserve exact tones below knee 0.56, then C2-smooth tanh filmic shoulder to 1.0
    knee = F32(0.56)
    span = F32(1.0) - knee
    mapped = np.where(x <= knee, x, knee + span * np.tanh((x - knee) / span))
    # Gentle creamy highlight desaturation on very hot emissives (like film/AgX)
    mx = np.max(x, axis=-1, keepdims=True)
    hot = np.clip((mx - F32(0.95)) * F32(0.18), F32(0.0), F32(0.32))
    if hot.any():
        lum = np.sum(mapped * _LUMA, axis=-1, keepdims=True)
        mapped = mapped + (np.maximum(lum, mapped.max(axis=-1, keepdims=True)) - mapped) * hot
    return np.clip(mapped, F32(0.0), F32(1.0)).astype(F32)


_VIG_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def apply_vignette(rgb: np.ndarray, strength: float = 0.22) -> np.ndarray:
    """Gentle elliptical corner vignette."""
    a = np.asarray(rgb, F32)
    if strength <= 0.0:
        return a
    H, W = a.shape[:2]
    key = (H, W, int(round(strength * 1000)))
    mask = _VIG_CACHE.get(key)
    if mask is None:
        if len(_VIG_CACHE) > 16:
            _VIG_CACHE.clear()
        ny = np.linspace(-1.0, 1.0, H, dtype=F32)[:, None]
        nx = np.linspace(-1.0, 1.0, W, dtype=F32)[None, :]
        r2 = (nx * nx + ny * ny) * F32(0.5)
        mask = np.clip(F32(1.0) - F32(strength) * r2, F32(0.25), F32(1.0))[..., None]
        _VIG_CACHE[key] = mask
    return (a * mask).astype(F32)


def apply_height_fog(
    rgb: np.ndarray,
    zbuf: np.ndarray,
    cam: Camera3D,
    fog_col,
    density: float = 0.02,
    height_falloff: float = 0.18,
    far_dist: float = 120.0,
    skip_sky: bool = True,
) -> np.ndarray:
    """StasisKit-style exponential height-attenuated ground mist + far atmospheric haze."""
    a = np.asarray(rgb, F32)
    z = np.asarray(zbuf, F32)
    fcol = v3(fog_col)
    _, ry, _ = cam.ray_dirs()

    sky = z >= F32(1e5)
    z_eff = np.where(sky, F32(far_dist * 2.0), np.maximum(z, F32(0.0)))
    yw = cam.pos[1] + ry * z_eff
    h_att = np.exp(-np.maximum(yw, F32(0.0)) * F32(height_falloff))
    tm = np.exp(-F32(density) * z_eff * h_att)
    tu = np.exp(-np.square(z_eff * F32(1.0 / max(far_dist, 1.0))))
    trans = tm * tu
    if skip_sky:
        trans = np.where(sky, F32(1.0), trans)
    return (a * trans[..., None] + fcol * (F32(1.0) - trans)[..., None]).astype(F32)


# -----------------------------------------------------------------------------
# Semantic StasisKit-grade ASCII & Half-Block Blitter + Temporal Hysteresis
# -----------------------------------------------------------------------------
# Per-material ASCII ramps (all length 8 for uniform O(1) lookup, organic stipple
# forms with zero horizontal scanline '---===' artifacts on 3D geometry).
_MAT_RAMPS_STR = {
    MAT_SKY:     " .·:+***",
    MAT_TERRAIN: " .,:+*o#",
    MAT_WATER:   "  -~≈≈*#",
    MAT_FOLIAGE: " .,:;;%&",
    MAT_WOOD:    " .,:+*O#",
    MAT_METAL:   " .,:+*O@",
    MAT_SNOW:    "  .,:;*o",
    MAT_ROAD:    "  .,:;*#",
    MAT_CHAR:    " .,:+*O@",
    MAT_GLOW:    " .·:+*#@",
    MAT_FLAME:   " .:*#%@@",
    MAT_STAR:    " .·:+**#",
}
_RAMP_LEN = 8
_MAT_GLYPHS = np.array(
    [[ord(c) for c in _MAT_RAMPS_STR[m]] for m in range(_NUM_MATS)],
    dtype=np.uint32,
)
# Priority when merging top & bottom pixel material IDs into one terminal cell
_MAT_PRI = np.array(
    [0, 2, 3, 4, 5, 6, 3, 4, 8, 9, 10, 11],  # SKY..STAR
    dtype=U8,
)
# Materials allowed to receive clean silhouette edge strokes (/ \ | -)
_MAT_EDGE_OK = np.array(
    [False, False, False, False, True, True, False, True, True, False, False, False],
    dtype=bool,
)
# Calm surface materials that prefer blank truecolor cells when smooth/dark
_MAT_CALM = np.array(
    [True, False, True, False, False, False, True, True, False, False, False, False],
    dtype=bool,
)

# Glyph visual ink coverage fraction (inspired by StasisKit garden.py _INK)
_INK_LUT = np.full(0x2740, F32(0.16), F32)
_INK_LUT[ord(" ")] = F32(0.0)
for _ch, _val in {
    ".": 0.04, "·": 0.04, ",": 0.06, "'": 0.04, ":": 0.08, ";": 0.11,
    "-": 0.07, "_": 0.07, "~": 0.09, "|": 0.12, "/": 0.12, "\\": 0.12,
    "+": 0.12, "=": 0.14, "*": 0.17, "o": 0.18, "x": 0.16, "O": 0.24,
    "%": 0.25, "#": 0.30, "&": 0.30, "@": 0.38, "≈": 0.15, "✦": 0.22,
}.items():
    _INK_LUT[ord(_ch)] = F32(_val)

_ORD_SPACE = np.uint32(ord(" "))
_ORD_BAR = np.uint32(ord("|"))
_ORD_DASH = np.uint32(ord("-"))
_ORD_SLASH = np.uint32(ord("/"))
_ORD_BACK = np.uint32(ord("\\"))


def blit_semantic(
    cv,
    fb,
    mode: str = "ascii",
    held=None,
    edge_strength: float = 0.35,
    ramp_override: str | None = None,
    gamma: float = 0.92,
    floor: float = 0.06,
    bgfill: float = 0.30,
    hold_tol: float = 0.020,
    hold_fg_tol: float = 0.032,
):
    """Blit a FrameBuffer3D (or raw RGB array) onto Canvas `cv` with semantic ASCII
    material glyphs, silhouette edge strokes, ink-balanced dimming, and temporal
    anti-flicker hysteresis.

    Returns the updated `held` state to pass into the next frame's `blit_semantic`
    call (pass `held=None` after camera cuts, scene switches, or resizes).
    """
    if isinstance(fb, FrameBuffer3D):
        rgb = fb.rgb
        zbuf = fb.zbuf
        matbuf = fb.matbuf
    else:
        rgb = np.asarray(fb, F32)
        zbuf = None
        matbuf = None

    if rgb is None or rgb.ndim != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 1:
        return None

    img = np.clip(np.nan_to_num(rgb, nan=0.0, posinf=1.0, neginf=0.0), F32(0.0), F32(1.0))
    rows = min(cv.h, img.shape[0] // 2)
    cols = min(cv.w, img.shape[1])
    if rows <= 0 or cols <= 0:
        return None

    sub = img[: rows * 2, :cols, :3]
    top = sub[0::2]
    bot = sub[1::2]

    dch = cv.ch[:rows, :cols]
    dfg = cv.fg[:rows, :cols]
    dbg = cv.bg[:rows, :cols]

    # --- Half-block mode ---
    if mode == "blocks":
        same = np.abs(top - bot).max(axis=-1) < F32(0.012)
        ch_out = np.where(same, " ", "▀")
        fg_out = top
        bg_out = np.where(same[..., None], (top + bot) * F32(0.5), bot)

        if (
            hold_tol > 0.0
            and held is not None
            and held[0] == "blocks"
            and held[1].shape == ch_out.shape
        ):
            _, hch, hfg, hbg, _ = held
            ctop = np.where((ch_out == "▀")[..., None], fg_out, bg_out)
            htop = np.where((hch == "▀")[..., None], hfg, hbg)
            changed = (
                (np.abs(ctop - htop).max(axis=-1) > F32(hold_tol))
                | (np.abs(bg_out - hbg).max(axis=-1) > F32(hold_tol))
            )
            hch[changed] = ch_out[changed]
            hfg[changed] = fg_out[changed]
            hbg[changed] = bg_out[changed]
            dch[:] = hch
            dfg[:] = hfg
            dbg[:] = hbg
            return ("blocks", hch, hfg, hbg, None)

        dch[:] = ch_out
        dfg[:] = fg_out
        dbg[:] = bg_out
        return ("blocks", ch_out.copy(), fg_out.copy(), bg_out.copy(), None)

    # --- Semantic ASCII mode ---
    c = (top + bot) * F32(0.5)
    m = c.max(axis=-1)
    lum = c @ _LUMA
    raw = np.clip(F32(0.55) * lum + F32(0.45) * m, F32(0.0), F32(1.0))

    if matbuf is not None:
        mt = np.minimum(matbuf[: rows * 2 : 2, :cols], U8(_NUM_MATS - 1))
        mb = np.minimum(matbuf[1 : rows * 2 : 2, :cols], U8(_NUM_MATS - 1))
        cm = np.where(_MAT_PRI[mt] >= _MAT_PRI[mb], mt, mb)
    else:
        cm = np.full((rows, cols), U8(MAT_TERRAIN), U8)

    fl = F32(max(0.0, min(0.92, float(floor))))
    v = np.power(np.clip((raw - fl) / max(F32(1e-5), F32(1.0) - fl), F32(0.0), F32(1.0)), F32(gamma))

    # Calm sky: keep smooth gradients blank, only mark genuine local bright stars/peaks
    is_sky = cm == U8(MAT_SKY)
    if is_sky.any() and rows > 2 and cols > 2:
        P = np.pad(raw, 1, mode="edge")
        around = np.maximum(np.maximum(P[:-2, 1:-1], P[2:, 1:-1]), np.maximum(P[1:-1, :-2], P[1:-1, 2:]))
        peak = np.clip((raw - around * F32(1.05)) * F32(4.2), F32(0.0), F32(1.0))
        v = np.where(is_sky, peak, v)
    elif is_sky.any():
        v = np.where(is_sky, F32(0.0), v)

    # Calm water/snow/road: raise glyph floor slightly so smooth regions stay serene truecolor
    is_calm = _MAT_CALM[cm] & (~is_sky)
    if is_calm.any():
        # Highlight ripples, glints, lane markings, shadows
        if rows > 2 and cols > 2:
            sm = _soften3x3(raw)
            local_pop = np.clip((raw - sm) * F32(2.8), F32(0.0), F32(0.65))
        else:
            local_pop = F32(0.0)
        v_calm = np.clip((v - F32(0.14)) * F32(1.12) + local_pop, F32(0.0), F32(1.0))
        v = np.where(is_calm, v_calm, v)

    # Level hysteresis (eliminates ASCII glyph shimmer while remaining responsive to motion)
    if ramp_override:
        ra = np.array([ord(ch) for ch in str(ramp_override)], dtype=np.uint32)
        n_lvl = len(ra)
    else:
        ra = None
        n_lvl = _RAMP_LEN

    x_lvl = v * F32(n_lvl - 1)
    can_hold = (
        held is not None
        and held[0] == "ascii"
        and held[1].shape == (rows, cols)
        and held[4] is not None
        and held[4][0].shape == (rows, cols)
    )
    if can_hold:
        prev_lvl, prev_cm, prev_raw = held[4]
        # Update immediately on material change or strong brightness jump; otherwise require >0.60 level move
        move = (cm != prev_cm) | (np.abs(raw - prev_raw) > F32(0.13)) | (np.abs(x_lvl - prev_lvl) > F32(0.60))
        lvl = np.where(move, np.rint(x_lvl), prev_lvl)
    else:
        lvl = np.rint(x_lvl)
    li = np.clip(lvl.astype(I32), 0, n_lvl - 1)

    if ra is not None:
        # Respect calm sky even with ramp_override
        glyphs = np.where(is_sky & (li == 0), _ORD_SPACE, ra[li])
    else:
        glyphs = _MAT_GLYPHS[cm, li]

    # Clean silhouette edge strokes (/ \ | -) ONLY on strong depth/material edges of architectural/char mats
    es = float(edge_strength)
    if es > 0.0 and rows > 2 and cols > 2:
        edge_ok = _MAT_EDGE_OK[cm]
        if edge_ok.any():
            # Combine log-depth gradient + luma gradient for crisp 3D silhouettes
            if zbuf is not None:
                zc = np.minimum(zbuf[: rows * 2 : 2, :cols], zbuf[1 : rows * 2 : 2, :cols])
                lz = np.log1p(np.minimum(np.maximum(zc, F32(0.0)), F32(180.0)))
                Pz = np.pad(lz, 1, mode="edge")
                dzx = (Pz[1:-1, 2:] - Pz[1:-1, :-2]) * F32(0.5)
                dzy = (Pz[2:, 1:-1] - Pz[:-2, 1:-1]) * F32(0.5)
                zmag = np.hypot(dzx, dzy)
            else:
                dzx = dzy = zmag = np.zeros((rows, cols), F32)

            Pv = np.pad(v, 1, mode="edge")
            gvx = (Pv[1:-1, 2:] - Pv[1:-1, :-2]) * F32(0.5)
            gvy = (Pv[2:, 1:-1] - Pv[:-2, 1:-1]) * F32(0.5)
            vmag = np.hypot(gvx, gvy)

            # Use depth gradient direction when depth edge dominates, else luma gradient
            use_z = zmag * F32(0.9) >= vmag
            gx = np.where(use_z, dzx, gvx)
            gy = np.where(use_z, dzy, gvy) * F32(0.55)  # account for 1:2 cell aspect
            mag = np.maximum(zmag * F32(0.95), vmag * F32(0.85))

            thresh = F32(0.42 / max(es, 0.08))
            thresh = max(F32(0.28), min(F32(1.4), thresh))
            is_edge = edge_ok & (mag > thresh) & (raw > fl * F32(1.2)) & (raw < F32(0.93))
            if is_edge.any():
                ax, ay = np.abs(gx), np.abs(gy)
                # Edge tangent is perpendicular to gradient (gx, gy)
                eg = np.where(
                    ay > ax * F32(1.9),
                    _ORD_DASH,
                    np.where(
                        ax > ay * F32(1.9),
                        _ORD_BAR,
                        np.where(gx * gy > F32(0.0), _ORD_SLASH, _ORD_BACK),
                    ),
                )
                glyphs = np.where(is_edge, eg, glyphs)

    ch_out = glyphs.astype(np.uint32, copy=False).view("<U1")

    # Ink-compensated foreground & background colors (luminance matches blocks mode!)
    boost = np.where(m > F32(1e-4), np.power(np.maximum(m, F32(1e-4)), F32(-0.38)), F32(0.0))
    fg_out = np.clip(c * boost[..., None], F32(0.0), F32(1.0))

    ink = _INK_LUT[np.minimum(glyphs, len(_INK_LUT) - 1)]
    dim = np.where(
        glyphs == _ORD_SPACE,
        F32(1.0),
        np.clip((F32(1.0) - ink * boost) / np.maximum(F32(1.0) - ink, F32(0.2)), F32(bgfill), F32(1.0)),
    )
    bg_out = np.clip(c * dim[..., None], F32(0.0), F32(1.0))

    state = (lvl.astype(F32), cm.copy(), raw.copy())

    if can_hold and hold_tol > 0.0:
        _, hch, hfg, hbg, _ = held
        changed = (
            (ch_out != hch)
            | (np.abs(bg_out - hbg).max(axis=-1) > F32(hold_tol))
            | ((np.abs(fg_out - hfg).max(axis=-1) > F32(hold_fg_tol)) & (ch_out != " "))
        )
        hch[changed] = ch_out[changed]
        hfg[changed] = fg_out[changed]
        hbg[changed] = bg_out[changed]
        dch[:] = hch
        dfg[:] = hfg
        dbg[:] = hbg
        return ("ascii", hch, hfg, hbg, state)

    dch[:] = ch_out
    dfg[:] = fg_out
    dbg[:] = bg_out
    return ("ascii", ch_out.copy(), fg_out.copy(), bg_out.copy(), state)


__all__ = [
    "MAT_SKY",
    "MAT_TERRAIN",
    "MAT_WATER",
    "MAT_FOLIAGE",
    "MAT_WOOD",
    "MAT_METAL",
    "MAT_SNOW",
    "MAT_ROAD",
    "MAT_CHAR",
    "MAT_GLOW",
    "MAT_FLAME",
    "MAT_STAR",
    "v3",
    "normalize3",
    "hex_rgb",
    "Camera3D",
    "FrameBuffer3D",
    "DiscStamper",
    "rasterize_triangles",
    "draw_ellipsoid_3d",
    "draw_capsule_3d",
    "draw_line_3d",
    "draw_volumetric_beam_3d",
    "fast_blur",
    "add_bloom",
    "tonemap_soft",
    "apply_vignette",
    "apply_height_fog",
    "blit_semantic",
]
